"""Lots: estate lots, pie-shaped lots around cul-de-sacs, flag lots in deep block interiors, and
street-front strips along every road.

A piece of land is only a lot if a minimum house fits on it (`buildable`, the same fit
House Placement uses, at the deepest setback). A piece that can't hold a house joins the
neighbouring lot it shares the longest edge with (a deeper or wider yard), or stays open
land (woods and fields later) if none can take it.

Cul-de-sac lots are cut first, as pie slices fanned around each turnaround, so several
houses face every bulb (Bryn Mawr: median 4 lots touch a turnaround; Dec 4 check).

Every lot records its access path: the driveway route from the road centreline to the
lot. Nothing downstream may assume a lot touches its street: flag lots don't.

Flag lots (Streets v1) take the land deeper than any street-front lot reaches: each interior
piece, split into parts of about FLAG_TARGET_AREA, owns a FLAG_POLE-wide strip (its "pole",
carrying the private drive) on the shortest straight line to a road, clear of every other lot and
of junction mouths. Street-front strips are cut around the poles afterwards. Like estates, flag
lots are reached by a private drive (Lot.private_drive): houses face the drive's end.

Street-front lots are cut along each side of each road at random frontages, extruded
to a random depth with a one-sided buffer, then clipped against the road reserve
(road surface + verge), lots already placed, green and estate blocks, and the map.
Local streets claim land first, then collectors, then the arterial.

All polygon overlay operations run on a fixed 1 mm grid (GRID). In plain floating
point, GEOS can return wrong results for lots that share nearly coincident edges
(measured: the union of two disjoint lots came out smaller than one of them), which
let later lots overlap earlier ones. Snap-rounded overlay on a fixed grid is robust.
Two consequences: neighbouring lots may disagree about a shared edge by up to half a
grid step, so checks count an overlap only if it is thicker than GRID; and snapping can
leave stray line pieces, so every overlay result is reduced to its polygon parts.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import shapely
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import split, substring
from shapely.strtree import STRtree

from .fit import Frame, house_fits, house_spots, ray_entry, street_frame, unit
from .geom import Pt
from .params import LayoutParams
from .rng import stream
from .streets import CURB_RETURN, StreetNetwork, curb_returns, junctions, map_box, surface_points

CLAIM_ORDER = ("local", "collector", "arterial")
GRID = 1e-3                 # metres: precision of every overlay operation (see module doc)
SHARE_SNAP = 1e-6           # metres: a curb return's point this close to a road edge lies on it
SLIVER = 5 * GRID   # metres: overlay residue narrower than this is noise, not ground
CULDESAC_LOTS = (3, 7)      # fewest and most lots fanned around one turnaround
FRONT_TOL = 0.25            # metres: a lot line this close to the road reserve is street frontage (curves are chords)
ARC_STEPS = 12              # points along each curved edge of a pie lot
MERGE_MIN_EDGE = 2.0        # an unbuildable piece joins a neighbour only along at least this much shared edge, metres
# Flag lots. A flag lot's access strip is commonly required to be 20-25 ft wide (6-7.5 m); 6 m
# carries the 3.5 m drive with planting either side. The target size is near Bryn Mawr's median
# single-family lot (1,780 m², RESEARCH §11) and above our largest street-front lots, which is
# where our spread falls short.
FLAG_POLE = 6.0             # m
FLAG_TARGET_AREA = 2500.0   # m²: an interior piece is split into parts of about this
FLAG_REACH_SLACK = 2.0      # m past the deepest street-front reach before land counts as interior
FLAG_POLE_MAX = 150.0       # m: longer poles are dropped (Bryn Mawr driveways p90 110 m)
FLAG_MOUTH_CLEAR = 10.0     # m: a pole lands at least this far past a junction's curb returns


def _polys(geom):
    """Keep only the polygon parts of an overlay result (snapping can leave lines or points)."""
    parts = [g for g in shapely.get_parts(geom) if isinstance(g, Polygon) and not g.is_empty]
    if not parts:
        return Polygon()
    return parts[0] if len(parts) == 1 else MultiPolygon(parts)


def _union(parts):
    return _polys(shapely.union_all(list(parts), grid_size=GRID))


def _diff(a, b):
    return _polys(shapely.difference(a, b, grid_size=GRID))


def _inter(a, b):
    return _polys(shapely.intersection(a, b, grid_size=GRID))


def _open(g, width=SLIVER):
    """g without parts narrower than `width`: a mitred open (erode then dilate by width/2), gridded,
    empties dropped. For masks and single zones: the area removed goes to no neighbour, so zones
    that tile a lot keep gaps narrower than `width`."""
    # Buffered in floating point and gridded once, by the union: a geometry carrying a fixed
    # precision (set_precision) is buffered on that grid, and each half-SLIVER step rounds a
    # whole edge by a grid cell (a 4 x 3 m rectangle came back 1 mm off).
    g = g.buffer(-width / 2, join_style="mitre").buffer(width / 2, join_style="mitre")
    return _union(shapely.get_parts(g))


def without_holes(geom) -> list[Polygon]:
    """Polygons with holes are cut in two by a vertical line through the first hole, until
    none has holes (USD meshes from SOP polygons can't carry holes)."""
    out, todo = [], [g for g in shapely.get_parts(geom) if isinstance(g, Polygon) and not g.is_empty]
    while todo:
        g = todo.pop()
        if not g.interiors:
            out.append(g)
            continue
        x = Polygon(g.interiors[0]).representative_point().x
        y0, y1 = g.bounds[1] - 1, g.bounds[3] + 1
        todo += [p for p in split(g, LineString([(x, y0), (x, y1)])).geoms if isinstance(p, Polygon)]
    return sorted(out, key=lambda p: (round(p.bounds[0], 3), round(p.bounds[1], 3)))


def overlap_area(a, b) -> float:
    """Area of overlap thicker than the precision grid (slivers along shared edges don't count)."""
    return _inter(a, b).buffer(-GRID).area


@dataclass
class Lot:
    id: int
    kind: str                      # street_front | culdesac | estate | flag
    block: int | None
    road: int                      # road the access path starts on
    polygon: list[Pt]              # counter-clockwise, not closed
    area: float
    frontage: float                # length of lot line along the road reserve (0 for estates)
    access: list[Pt]               # driveway route: road centreline → lot

    @property
    def private_drive(self) -> bool:
        """Reached by its own drive rather than from a street frontage: the house faces the
        drive's end, and the yard has no street edge."""
        return self.kind in ("estate", "flag")


BULB_SIDES = 32   # the Streets HDA's unit_disc: a 32-sided polygon, a corner at angle 0, corners on the circle


def bulb_disc(center: Pt, radius: float) -> Polygon:
    """A cul-de-sac's paved disc exactly as Houdini draws it (a true circle left ~3 cm
    slivers along every bulb edge that no mesh covered: measured, 6-15 m² per map)."""
    return Polygon([(center[0] + radius * math.cos(2 * math.pi * k / BULB_SIDES),
                     center[1] + radius * math.sin(2 * math.pi * k / BULB_SIDES)) for k in range(BULB_SIDES)])


def road_surface(net: StreetNetwork) -> Polygon | MultiPolygon:
    """The paved road as Houdini builds it: each centreline swept to its width with square
    ends, plus the cul-de-sac discs and the curb returns (streets.curb_returns: inside corners, and
    the outer corner where two road ends meet). Measured against the exported road meshes: round ends
    here left ~350 m² per map that no mesh covers; square ends match to ~1 m²."""
    fills = curb_returns(net)          # rounded corners at junctions and bends
    # A fill meets a road edge part way along it; give the road a vertex there too, so the two
    # share that point and their common side exactly (gridded apart, they left 1 mm needles).
    meet = shapely.MultiPoint([q for f in fills for q in f.exterior.coords])
    parts = [shapely.snap(LineString(surface_points(net, rd, rd.width / 2)).buffer(rd.width / 2, cap_style="flat"), meet, SHARE_SNAP)
             for rd in net.roads]
    parts += [bulb_disc(b, net.bulb_radius) for b in net.bulbs]
    return _inter(_union(parts + fills), map_box(net))   # a road leaving the map meets its edge flush


def road_reserve(net: StreetNetwork, verge: float) -> Polygon | MultiPolygon:
    """Road surfaces, cul-de-sac bulbs and the verge around them: land no lot may use."""
    # Round ends: at a map-edge exit they reach past the road's flush end (surface_points) for
    # any exit under ~50 degrees, so the road never meets a lot. Not run on past the edge like
    # the road: lots are placed in sequence, and moving this line re-lays whole plans.
    parts = [LineString(rd.points).buffer(rd.width / 2 + verge) for rd in net.roads]
    parts += [Point(b).buffer(net.bulb_radius + verge) for b in net.bulbs]
    parts += [f.buffer(verge) for f in curb_returns(net)]   # the verge follows the rounded corners
    return _union(parts)


def _ccw(poly: Polygon) -> list[Pt]:
    from shapely.geometry.polygon import orient
    return [tuple(map(float, c)) for c in orient(poly, 1.0).exterior.coords[:-1]]


def _largest(geom) -> Polygon | None:
    if geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        return geom
    polys = [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon)]
    return max(polys, key=lambda g: g.area) if polys else None


def plan_lots(net: StreetNetwork, params: LayoutParams) -> list[Lot]:
    r = stream(params.seed, "lots")
    W, D = net.width, net.depth
    reserve = road_reserve(net, params.verge)
    no_lots = _union([Polygon(b.polygon) for b in net.blocks if b.pattern in ("green", "estate")])
    world = map_box(net)
    placed: list[Polygon] = []
    lots: list[Lot] = []

    def free(geom):
        geom = _diff(_inter(geom, world), reserve)
        near = [p for p in placed if p.intersects(geom)]
        return _diff(geom, _union(near)) if near else geom

    # Estates first: the lot Streets planned around each estate's house site.
    for d in net.estate_drives:
        pts = d["points"]
        bx, by = pts[-1]
        block_poly = Polygon(net.blocks[d["block"]].polygon)
        lot = _largest(free(_inter(Polygon(d["lot"]), block_poly)))
        if lot is None or lot.area < params.min_lot_area or not lot.contains(Point(bx, by)):
            continue
        placed.append(lot)
        start = next(rd for rd in net.roads if LineString(rd.points).distance(Point(pts[0])) < 1e-6).id
        lots.append(Lot(0, "estate", d["block"], start, _ccw(lot), lot.area, 0.0, [tuple(p) for p in pts]))

    # Cul-de-sac lots: pie slices around each turnaround, before the strips claim the land.
    for c in net.bulbs:
        road = next(rd for rd in net.roads if min(math.dist(rd.points[0], c), math.dist(rd.points[-1], c)) < 1e-6)
        nxt = road.points[-2] if math.dist(road.points[-1], c) < 1e-6 else road.points[1]
        spine = math.atan2(nxt[1] - c[1], nxt[0] - c[0])
        r_front = net.bulb_radius + params.verge
        gap = math.asin(min(1.0, (road.width / 2 + params.verge) / r_front))   # the spine's own reserve
        span = 2 * math.pi - 2 * gap
        depth = r.uniform(params.lot_depth_min, params.lot_depth_max)
        frontage = r.uniform(params.lot_frontage_min, params.lot_frontage_max) / params.home_density
        lo, hi = CULDESAC_LOTS
        # Lot width is measured at the building line (as zoning does): the arc at the mean setback.
        building_line = r_front + (params.setback_min + params.setback_max) / 2
        k = max(lo, min(hi, round(span * building_line / frontage)))
        for j in range(k):
            a0, a1 = spine + gap + span * j / k, spine + gap + span * (j + 1) / k
            angles = [a0 + (a1 - a0) * t / ARC_STEPS for t in range(ARC_STEPS + 1)]
            ring = [(c[0] + rad * math.cos(a), c[1] + rad * math.sin(a))
                    for rad, seq in ((r_front - 1.0, angles), (r_front + depth, angles[::-1])) for a in seq]
            lot = _largest(free(_diff(Polygon(ring), no_lots)))
            block, lot = _clip_to_block(net, lot)
            if lot is None or lot.area < params.min_lot_area:
                continue
            front_arc = lot.boundary.intersection(Point(c).buffer(r_front + 0.25)).length
            to_lot = lot.exterior.interpolate(lot.exterior.project(Point(c)))
            placed.append(lot)
            lots.append(Lot(0, "culdesac", block, road.id, _ccw(lot), lot.area, front_arc,
                            [tuple(c), (to_lot.x, to_lot.y)]))

    # Flag lots: the land deeper than any street-front lot reaches, each part with its own pole.
    lots += _flag_lots(net, params, reserve, no_lots, free, placed)

    # Street-front strips, local streets first.
    density = params.home_density
    for cls in CLAIM_ORDER:
        for rd in (x for x in net.roads if x.cls == cls):
            line = LineString(rd.points)
            front = rd.width / 2 + params.verge
            for side in (1, -1):
                s = r.uniform(0, 6)
                while s < line.length:
                    width = r.uniform(params.lot_frontage_min, params.lot_frontage_max) / density
                    depth = r.uniform(params.lot_depth_min, params.lot_depth_max)
                    s1 = min(s + width, line.length)
                    seg = substring(line, s, s1)
                    s = s1
                    if seg.length < width * 0.5:
                        break
                    strip = seg.buffer(side * (front + depth), single_sided=True)
                    lot = _largest(free(_diff(strip, no_lots)))
                    block, lot = _clip_to_block(net, lot)
                    if lot is None or lot.area < params.min_lot_area:
                        continue
                    frontage = lot.boundary.intersection(line.buffer(front + FRONT_TOL)).length
                    if frontage < params.lot_frontage_min * 0.5 / density:
                        continue
                    centre = lot.representative_point()
                    on_road = line.interpolate(line.project(centre))
                    to_lot = lot.exterior.interpolate(lot.exterior.project(on_road))
                    placed.append(lot)
                    lots.append(Lot(0, "street_front", block, rd.id, _ccw(lot), lot.area,
                                    frontage, [(on_road.x, on_road.y), (to_lot.x, to_lot.y)]))

    lots = _merge_unbuildable(net, lots, params)
    for i, lot in enumerate(lots, 1):
        lot.id = i
    return lots


def lot_frame(net: StreetNetwork, lot: Lot, poly: Polygon) -> tuple[Frame | None, int, float]:
    """The lot's frame (see fit.Frame), street side and where the lot begins along the frame.

    Street-front lots look from the nearest road point; cul-de-sac lots look out from the
    turnaround centre (side 0: houses around one bulb share a setback); estates and flag lots
    look along the end of their drive (side 0, b from the drive end).
    """
    if lot.private_drive:
        (ax, ay), (bx, by) = lot.access[-2], lot.access[-1]
        v = unit(bx - ax, by - ay)
        return (Frame((bx, by), (-v[0], -v[1])), 0, 0.0) if v else (None, 0, 0.0)
    if lot.kind == "culdesac":
        c = lot.access[0]
        into = unit(poly.centroid.x - c[0], poly.centroid.y - c[1])
        if into is None:
            return None, 0, 0.0
        f = Frame(c, (-into[0], -into[1]))
        b_front = ray_entry(poly, f, 0.0)
        return (f, 0, b_front) if b_front is not None else (None, 0, 0.0)
    return street_frame(net.roads[lot.road].points, poly)


def private_drive(access: list[Pt], f: Frame, a_d: float, b0: float, drive_width: float) -> tuple[list[Pt], Polygon]:
    """A private drive (estate or flag lot): its centreline and surface. It follows the access
    path to its end, turns PRIVATE_DRIVE_TURN before the house front, and meets the garage door
    at a_d (frame of lot_frame). The one route: Lots tests it, Placement builds it."""
    line = [tuple(p) for p in access] + [f.pt(a_d, b0 - PRIVATE_DRIVE_TURN), f.pt(a_d, b0)]
    return line, LineString(line).buffer(drive_width / 2, cap_style="flat", join_style="round")


def flag_house(lot: Lot, poly: Polygon, f: Frame, sizes, garage: str, params: LayoutParams, drive_ok):
    """The first house spot on a flag or estate lot whose private drive passes `drive_ok`:
    (garage side, width, depth, a0, a1, drive line, drive surface), or None. Lots and Placement
    both call this, each with its own drive test (see buildable)."""
    inner = poly.buffer(-params.side_yard)
    if inner.is_empty:
        return None
    b0 = FLAG_FORECOURT if lot.kind == "flag" else ESTATE_FORECOURT
    rear_extra = max(params.rear_yard - params.side_yard, 0.0)
    for g, w, d, a0, a1, a_d in house_spots(f.local(inner), b0, 0.0, sizes, rear_extra, garage):
        line, drive = private_drive(lot.access, f, a_d, b0, params.drive_width)
        if drive_ok(drive):
            return g, w, d, a0, a1, line, drive
    return None


def buildable(net: StreetNetwork, lot: Lot, poly: Polygon, params: LayoutParams, reserve=None) -> bool:
    """Does the smallest house fit with the deepest setback and both yards clear?

    A flag lot also needs a drive to that house that stays on its own land and the road reserve.
    No other lot can be there, so Placement's own test (the drive overlaps no other lot) passes
    at that same spot, and Placement tries it last (see placement._place): every flag lot Lots
    makes gets a house."""
    if lot.kind == "estate":
        return True   # estate lots are cut around a house site
    if lot.kind == "flag":
        f, _, _ = lot_frame(net, lot, poly)
        if f is None:
            return False
        own = _union([poly, road_reserve(net, params.verge) if reserve is None else reserve])
        w, d = params.house_width_min, params.house_depth_min
        return flag_house(lot, poly, f, (w, w, d, d), "left", params,
                          lambda drive: overlap_area(drive, _diff(drive, own)) == 0) is not None
    f, _, b_front = lot_frame(net, lot, poly)
    if f is None:
        return False
    b0 = b_front + params.setback_max + params.setback_jitter
    return house_fits(poly, f, b0, params.house_width_min, params.house_depth_min, params.side_yard,
                      params.rear_yard)


def _merge_unbuildable(net: StreetNetwork, lots: list[Lot], params: LayoutParams) -> list[Lot]:
    """Fold pieces that can't hold a house into the neighbour they share the most edge with."""
    polys = [Polygon(l.polygon) for l in lots]
    reserve = road_reserve(net, params.verge)
    ok = [buildable(net, l, p, params, reserve) for l, p in zip(lots, polys)]
    tree = STRtree(polys)
    for i in [i for i, good in enumerate(ok) if not good]:
        edge = polys[i].buffer(2 * GRID)
        # only within the block: on the map neighbours across a block edge are across a road, but the
        # ring's back-lot lines and corner diagonals are block edges lots share (seed 42: a lot over two blocks)
        shared = sorted(((edge.intersection(polys[j].exterior).length, j) for j in tree.query(edge)
                         if j != i and ok[j] and lots[j].block == lots[i].block), reverse=True)
        for length, j in shared:
            if length < MERGE_MIN_EDGE:
                break
            merged = _union([polys[i], polys[j]])
            if not isinstance(merged, Polygon):
                continue
            grown = Lot(lots[j].id, lots[j].kind, lots[j].block, lots[j].road, _ccw(merged), merged.area,
                        lots[j].frontage, lots[j].access)
            if buildable(net, grown, merged, params, reserve):
                lots[j], polys[j] = grown, merged
                break
    return [l for l, good in zip(lots, ok) if good]


FLAG_FORECOURT = 6.0        # m from the pole's end to the house front
ESTATE_FORECOURT = 8.0      # m from an estate drive's end to the house front
PRIVATE_DRIVE_TURN = ESTATE_FORECOURT / 2   # m before the house front where a private drive turns to the garage


def _flag_lots(net: StreetNetwork, params: LayoutParams, reserve, no_lots, free, placed: list[Polygon]) -> list[Lot]:
    """Flag lots in each block's interior. Appends each lot's polygon to `placed` as it goes."""
    reach = reserve.buffer(params.lot_depth_max + FLAG_REACH_SLACK)
    opening = params.house_width_min / 2
    min_area = max(params.min_lot_area, FLAG_TARGET_AREA / 3)
    mouths = [Point(m.point).buffer((m.a.width + m.b.width) / 2 + max(CURB_RETURN.values()) + FLAG_MOUTH_CLEAR)
              for m in junctions(net)]
    lines = {rd.id: LineString(rd.points) for rd in net.roads}
    out = []
    for b in sorted(net.blocks, key=lambda b: b.id):
        if b.pattern in ("green", "estate"):
            continue
        block = Polygon(b.polygon)
        interior = _diff(_diff(free(block), reach), no_lots)
        k = 0                                        # candidate parts in this block, in their stable order
        for piece in sorted(without_holes(interior.buffer(-opening).buffer(opening)), key=lambda g: g.bounds):
            piece = _inter(piece, interior)
            if piece.area < min_area:
                continue
            for part in _split_long(piece, max(1, round(piece.area / FLAG_TARGET_AREA))):
                if part.area < min_area:
                    continue
                k += 1
                # flag_lot_share: a dropped part stays open interior, as parts with no room for a pole
                # do. Drawn only below 1, so the default makes no draw and every layout is unchanged.
                if params.flag_lot_share < 1 and stream(params.seed, f"flag:{b.id}:{k}").random() >= params.flag_lot_share:
                    continue
                found = _flag_pole(part, block, net, lines, reserve, mouths, placed, free)
                if found is None:
                    continue
                lot_poly, road_id, access = found
                lot = _with_drive(net, Lot(0, "flag", b.id, road_id, _ccw(lot_poly), lot_poly.area, FLAG_POLE, access),
                                  lot_poly, free(block), free, reserve, params)
                if lot is None:
                    continue
                lot_poly = Polygon(lot.polygon)
                placed.append(lot_poly)
                out.append(lot)
    return out


def _with_drive(net, lot: Lot, poly: Polygon, open_land, free, reserve, params: LayoutParams) -> Lot | None:
    """The flag lot with its drive: the smallest house's drive (lots.flag_house) may cross land in
    the block no lot owns yet; the lot takes that land, so the street lots cut later can't. None
    if no drive stays on the lot, the road reserve and that open land, or the grown lot fails
    buildable (whose stricter test then holds for the lot as made)."""
    f, _, _ = lot_frame(net, lot, poly)
    if f is None:
        return None
    usable = _union([poly, reserve, open_land])
    w, d = params.house_width_min, params.house_depth_min
    found = flag_house(lot, poly, f, (w, w, d, d), "left", params,
                       lambda drive: overlap_area(drive, _diff(drive, usable)) == 0)
    if found is None:
        return None
    grown = _union([poly, free(found[-1])])
    if not isinstance(grown, Polygon):
        return None
    grown = Polygon(grown.exterior)
    lot = Lot(0, "flag", lot.block, lot.road, _ccw(grown), grown.area, lot.frontage, lot.access)
    return lot if buildable(net, lot, grown, params, reserve) else None


def _long_axis(piece: Polygon) -> tuple[Pt, Pt, float, float, float]:
    """The minimum-area bounding rectangle (one side lies along a convex-hull edge): its long
    axis unit u, the normal n, and the extents along u (lo, hi) and n (lo, hi) as (u, n, u_lo,
    u_hi, n_lo, n_hi). Computed here because shapely 2.1's minimum_rotated_rectangle emits numpy
    divide-by-zero warnings even on an axis-aligned box."""
    hull = list(piece.convex_hull.exterior.coords)[:-1]
    best = None
    for (ax, ay), (bx, by) in zip(hull, hull[1:] + hull[:1]):
        length = math.hypot(bx - ax, by - ay)
        if length < GRID:
            continue
        u = ((bx - ax) / length, (by - ay) / length)
        n = (-u[1], u[0])
        us = [x * u[0] + y * u[1] for x, y in hull]
        ns = [x * n[0] + y * n[1] for x, y in hull]
        area = (max(us) - min(us)) * (max(ns) - min(ns))
        if best is None or area < best[0]:
            best = (area, u, n, min(us), max(us), min(ns), max(ns))
    _, u, n, u0, u1, n0, n1 = best
    return (u, n, u0, u1, n0, n1) if u1 - u0 >= n1 - n0 else (n, (-u[0], -u[1]), n0, n1, -u1, -u0)


def _split_long(piece: Polygon, k: int) -> list[Polygon]:
    """`piece` cut into k parts of equal length along its long axis."""
    if k <= 1:
        return [piece]
    u, n, u0, u1, n0, n1 = _long_axis(piece)
    def at(a, b):
        return (u[0] * a + n[0] * b, u[1] * a + n[1] * b)
    parts = []
    for i in range(k):
        s0, s1 = u0 + (u1 - u0) * i / k, u0 + (u1 - u0) * (i + 1) / k
        slab = Polygon([at(s0, n0 - 1), at(s1, n0 - 1), at(s1, n1 + 1), at(s0, n1 + 1)])
        part = _largest(_inter(piece, slab))
        if part is not None:
            parts.append(part)
    return parts


def _flag_pole(part: Polygon, block: Polygon, net: StreetNetwork, lines, reserve, mouths, placed, free):
    """The shortest straight pole from `part` to a road: (lot polygon, road id, access path), or None.

    The pole runs from the part's nearest point to the road centreline. It must stay in the block,
    cross no placed lot, and land clear of junction mouths; the lot is the part plus the pole up
    to the road reserve."""
    from shapely.ops import nearest_points
    best = None
    for rd in sorted(net.roads, key=lambda r: r.id):
        p_part, p_road = nearest_points(part, lines[rd.id])
        length = p_part.distance(p_road)
        if length > FLAG_POLE_MAX or (best is not None and length >= best[0]):
            continue
        if any(m.contains(p_road) for m in mouths):
            continue
        dx, dy = p_road.x - p_part.x, p_road.y - p_part.y
        if length < 1e-6:
            continue
        ux, uy = dx / length, dy / length
        start = (p_part.x - ux * 1.0, p_part.y - uy * 1.0)            # 1 m into the part, so they join
        corridor = LineString([start, (p_road.x, p_road.y)]).buffer(FLAG_POLE / 2, cap_style="flat")
        pole = _diff(corridor, reserve)
        if _diff(pole, block).area > FLAG_POLE * 1.0:                 # leaves the block: crosses another road's land
            continue
        if any(overlap_area(pole, q) > 0 for q in placed):
            continue
        lot_poly = _largest(free(_union([part, pole])))
        if lot_poly is None or not isinstance(_union([part, pole]), Polygon):
            continue
        best = (length, lot_poly, rd.id, [(p_road.x, p_road.y), (p_part.x, p_part.y)])
    return None if best is None else best[1:]


def _clip_to_block(net: StreetNetwork, lot: Polygon | None) -> tuple[int | None, Polygon | None]:
    """The lot's block, and the lot cut to that block's outline (its largest piece). On the map every
    block edge is a road or the map edge, so a lot never crosses one and comes back as it was. The
    ring past the map (streets.plan_ring_streets) also has block edges with no road (back-lot lines,
    corner diagonals), and street-front strips ran across them onto the next block's ground
    (2,400-4,700 m² of lots per plan, seeds 7/1/42). The caller's size and frontage checks then
    apply to what is left. A lot whose representative point is in no block (in the ring, the map's
    own ground, which isn't a ring block: a turnaround's pie lot there, seed 7) belongs to the block
    it overlaps most."""
    if lot is None:
        return None, None
    b = _block_of(net, lot)
    if b is None:
        shares = [(lot.intersection(Polygon(x.polygon)).area, x.id) for x in net.blocks]
        area, b = max(shares, default=(0.0, None))
        if area <= 0:
            return None, lot
    outline = Polygon(net.blocks[b].polygon)
    if outline.buffer(GRID).contains(lot):            # inside to overlay precision: untouched
        return b, lot
    return b, _largest(_inter(lot, outline))


def _block_of(net: StreetNetwork, lot: Polygon) -> int | None:
    p = lot.representative_point()
    for b in net.blocks:
        if Polygon(b.polygon).contains(p):
            return b.id
    return None


def check_lots(net: StreetNetwork, lots: list[Lot], params: LayoutParams, tol: float = 1e-6) -> list[str]:
    """Problems that must fail the build."""
    problems = []
    n_estates = sum(l.kind == "estate" for l in lots)
    if n_estates != len(net.estate_drives):
        problems.append(f"{len(net.estate_drives)} estate drives but {n_estates} estate lots: every drive needs its lot")
    polys = [Polygon(l.polygon) for l in lots]
    reserve = road_reserve(net, params.verge)
    tree = STRtree(polys)
    for i, (lot, p) in enumerate(zip(lots, polys)):
        if not p.is_valid:
            problems.append(f"lot {lot.id}: invalid polygon")
        for j in tree.query(p):
            if j > i and overlap_area(p, polys[j]) > 0:
                problems.append(f"lots {lot.id} and {lots[j].id} overlap")
        if overlap_area(p, reserve) > 0:
            problems.append(f"lot {lot.id}: overlaps the road reserve")
        road = LineString(net.roads[lot.road].points)
        if road.distance(Point(lot.access[0])) > tol:
            problems.append(f"lot {lot.id}: access path doesn't start on road {lot.road}")
        if p.distance(Point(lot.access[-1])) > 1e-3:
            problems.append(f"lot {lot.id}: access path doesn't reach the lot")
        if lot.kind == "flag":
            # The pole carries the drive from the road reserve to the flag: the lot reaches the
            # reserve, and the access path outside the reserve runs inside the lot.
            if p.distance(reserve) > FRONT_TOL:
                problems.append(f"lot {lot.id}: flag lot's pole doesn't reach the road")
            outside = _diff(LineString(lot.access).buffer(0.5), reserve)
            if _diff(outside, p.buffer(GRID)).area > 0.5:
                problems.append(f"lot {lot.id}: flag lot's drive leaves its pole")
    return problems


def lot_corners(lot: Polygon, max_angle: float = 135.0) -> list[tuple[float, float]]:
    """The convex corners of a lot's outline whose inside angle is under `max_angle` degrees, in
    ring order (shared by the garden's corner shrubs and the back-yard props)."""
    ring = lot.exterior
    pts = list(ring.coords)[:-1]
    out = []
    for i in range(len(pts)):
        a, b, c = pts[i - 1], pts[i], pts[(i + 1) % len(pts)]
        u, v = (a[0] - b[0], a[1] - b[1]), (c[0] - b[0], c[1] - b[1])
        nu, nv = math.hypot(*u), math.hypot(*v)
        if nu < 1e-6 or nv < 1e-6:
            continue
        cross = u[0] * v[1] - u[1] * v[0]          # convex: cross < 0 on a counter-clockwise ring
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (u[0] * v[0] + u[1] * v[1]) / (nu * nv)))))
        if (cross < 0 if ring.is_ccw else cross > 0) and ang < max_angle:
            out.append(b)
    return out
