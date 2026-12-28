"""Grade: how high the ground is everywhere, the one source of truth for heights (v2 road).

The road sits a curb's reveal below everything else, as real streets do: lots, houses, yards,
verges and sidewalks stay at z = 0, and the road surface is ROAD_Z = -CURB_REVEAL. Between the
two:

- curbs: their top at the verge's level (0), their face dropping CURB_REVEAL to the road;
- depressed curbs at drives: DROP_REVEAL above the road. The drive's apron slopes from the back
  of the curb up to 0 across the grass strip (the sidewalk stays level across a drive, as on
  real streets), or across the whole verge where the side has no sidewalk;
- curb ramps (`ramp_sites`): a paved slope from the road edge (flush, RAMP_REVEAL) up to the
  sidewalk, at each end of a crossing on a sidewalk side and where a sidewalk ends at a corner.
  The curb is cut at each (the curb cut). Placed from the street network alone, so trees,
  mailboxes and walkers (mobility) all take them as given;
- curbless lanes: a SHOULDER_WIDTH grass shoulder slopes from the road up to 0 (a drive on such
  a lane slopes the same way across it);
- the map edge: the last EDGE_RAMP metres of each road rise to RING_ROAD_Z, the height of the
  ring roads (surroundings' road extensions read it here), which run on outside the map over flat ground.

Everything that needs a height asks here: the Streets SOP (road and markings), the curb sweeps,
the yard SOP (aprons, ramps) and the agents (agents_usd, every sample). Plans stay 2D.
`surface_z` and `road_z` take numpy arrays (one call for every sample).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points

from .geom import Pt
from .lots import _diff, _inter, _union, road_surface
from .params import LayoutParams
from .road_graph import JUNCTION_CLEAR, pose_on, road_graph
from .driveways import RETURN_RADIUS
from .placement import Placement, drive_swept
from .street_edge import (CURB_HEIGHT, CURB_WIDTH, RAMP_WIDTH, SHOULDER_WIDTH, SIDEWALK_WIDTH, StreetEdge,
                          has_sidewalk, verge_bands)
from .streets import StreetNetwork

CURB_REVEAL = CURB_HEIGHT  # metres: road surface below the verge (a standard 6 in curb face)
ROAD_Z = -CURB_REVEAL
RING_ROAD_Z = 0.0          # metres: map level. Where a road leaves the map it meets the ring's road extensions
                           # here; surroundings builds them at this height, so the two can't drift apart
DROP_REVEAL = 0.04         # metres: a depressed curb's lip at a drive (1-2 in; PennDOT RC-64M style, unverified)
RAMP_REVEAL = 0.0          # metres: a curb ramp meets the road flush (ADA: a lip of at most 6 mm)
DROP_TRANSITION = 1.0      # metres along the curb from full height down to a drive's drop (unverified)
EDGE_RAMP = 10.0           # metres: the road rises to the ring roads over this, inside the map edge
RAMP_INTO_ROAD = 0.5       # metres: a ramp's outline starts this far inside the road, then the road is
                           # cut away, so its road edge follows a curved curb exactly
END_TOL = 0.05             # metres: an outline point this close to a sidewalk's inner or outer line lies on it
CORNER_REACH = 15.0        # metres past a junction's road edge and verge a sidewalk end still counts as at
                           # that corner (curb returns are 6-12 m: streets.CURB_RETURN)
MAP_EDGE_TOL = 1.0         # metres: sidewalk ends this close to the map edge get no ramp (it runs on)
RAMP_DRIVE_CLEAR = DROP_TRANSITION   # metres: a ramp keeps this clear of a drive (the curb there is
                           # still dropping to the drive's lip, not flush)
CROSSING_SLIDE = 3.0       # metres: a crossing blocked by a drive slides out along its arm up to this
SLIDE_STEP = 0.25          # metres between the crossing stations tried


@dataclass(frozen=True)
class Ramp:
    road: int                  # the road it steps down to
    side: int                  # +1 left / -1 right of that road's point order
    kind: str                  # crossing | corner (where a sidewalk ends at a junction)
    centre: Pt                 # on the road edge
    across: Pt                 # unit, pointing into the road
    polygon: list[Pt]          # paved, from the road edge to the sidewalk (counter-clockwise)
    width: float = RAMP_WIDTH


@dataclass(frozen=True)
class Slope:
    """A paved patch that slopes with distance d from the road surface: z = road + rise at d0,
    0 at d1 (linear between, clamped)."""
    polygon: object            # shapely geometry
    d0: float
    d1: float
    rise: float                # above the road at d0


@dataclass
class Grade:
    half: tuple[float, float]  # the map's half width and depth
    pavement: object           # the road surface (shapely, prepared)
    shoulders: object          # curbless lanes' shoulder band
    drops: object              # curbs lowered in front of drives (their top, DROP_REVEAL above the road)
    slopes: list[Slope]        # drive aprons and ramps
    _tree: object = None
    _edges: object = None
    _edge_geoms: object = None

    def __post_init__(self):
        for g in (self.pavement, self.shoulders, self.drops):
            shapely.prepare(g)
        self._tree = shapely.STRtree([s.polygon for s in self.slopes]) if self.slopes else None
        rings = [c for part in shapely.get_parts(self.pavement) if isinstance(part, Polygon)
                 for c in [part.exterior, *part.interiors]]
        segs = [LineString([a, b]) for ring in rings for a, b in zip(ring.coords, list(ring.coords)[1:])]
        self._edge_geoms = np.array(segs, dtype=object)
        self._edges = shapely.STRtree(self._edge_geoms)


# --- heights ---------------------------------------------------------------------------

def edge_distance(x, y, half: tuple[float, float]):
    """Distance in from the map edge (0 on it), for arrays."""
    return np.minimum(half[0] - np.abs(x), half[1] - np.abs(y))


def road_z(g: Grade | tuple[float, float], x, y):
    """The road surface's height at (x, y) (wherever the road would be): ROAD_Z, rising over the
    last EDGE_RAMP metres to the ring roads' height at the map edge. `g` may be the map's half
    size alone (the Streets SOP knows no Grade)."""
    half = g.half if isinstance(g, Grade) else g
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    t = np.clip(1.0 - edge_distance(x, y, half) / EDGE_RAMP, 0.0, 1.0)
    return ROAD_Z + (RING_ROAD_Z - ROAD_Z) * t


def _ramp_line(half: tuple[float, float]) -> LineString:
    """Where the road starts rising to the map edge: the map outline EDGE_RAMP inside."""
    hx, hy = half[0] - EDGE_RAMP, half[1] - EDGE_RAMP
    return LineString([(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy), (-hx, -hy)])


def with_ramp_points(points: list[Pt], half: tuple[float, float]) -> list[Pt]:
    """A centreline with a vertex added wherever it crosses the start of the edge ramp, so a
    surface swept from it (heights at its vertices) follows road_z exactly."""
    line = LineString(points)
    hits = [g for g in shapely.get_parts(line.intersection(_ramp_line(half))) if g.geom_type == "Point"]
    if not hits:
        return list(points)
    at = [line.project(Point(p)) for p in points]
    extra = [(line.project(h), (h.x, h.y)) for h in hits]
    merged = sorted([(a, tuple(p)) for a, p in zip(at, points)] + extra, key=lambda t: t[0])
    out = []
    for _, p in merged:
        if not out or math.dist(out[-1], p) > 1e-6:
            out.append(p)
    return out


def _half_plane(p, d, big):
    """The half-plane left of the line through p along d, as a polygon `big` across."""
    n = (-d[1], d[0])
    return Polygon([(p[0] - big * d[0], p[1] - big * d[1]), (p[0] + big * d[0], p[1] + big * d[1]),
                    (p[0] + big * (d[0] + n[0]), p[1] + big * (d[1] + n[1])),
                    (p[0] + big * (n[0] - d[0]), p[1] + big * (n[1] - d[1]))])


def split_at_edge_ramp(poly: Polygon, half: tuple[float, float]) -> list[Polygon]:
    """A flat piece of road (a painted line) cut wherever road_z bends, so each part's vertex
    heights describe it exactly. road_z rises with the distance in from the nearer map edge, so it
    bends where the edge ramp starts (EDGE_RAMP in from each edge), at the map's edge, and across
    each corner's diagonal (where the two edges are equally near). Cutting along the ramp's start
    only (an inner rectangle) left a piece running along one edge's ramp line and into the next
    edge's ramp unbent: a 21 m marking triangle tilted 16 degrees (wooded_lanes_morning)."""
    X, Y = half
    hx, hy = X - EDGE_RAMP, Y - EDGE_RAMP
    inner = Polygon([(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)])
    if inner.contains(poly):
        return [poly]
    big = 10.0 * (X + Y)
    cuts = ([_half_plane((k, 0.0), (0.0, 1.0), big) for k in (-X, -hx, hx, X)]
            + [_half_plane((0.0, k), (1.0, 0.0), big) for k in (-Y, -hy, hy, Y)]
            + [_half_plane((sx * X, sy * Y), (1.0, sx * sy), big) for sx in (-1, 1) for sy in (-1, 1)])
    parts = [q for q in shapely.get_parts(_diff(poly, inner)) if isinstance(q, Polygon)]
    for h in cuts:
        parts = [q for p in parts for cut in (_inter(p, h), _diff(p, h))
                 for q in shapely.get_parts(cut) if isinstance(q, Polygon)]
    return [q for q in shapely.get_parts(_inter(poly, inner)) if isinstance(q, Polygon) and q.area > 1e-9] \
        + [q for q in parts if q.area > 1e-9]


def curb_reveal(g: Grade | tuple[float, float], x, y):
    """A full curb's height above the road at (x, y): CURB_REVEAL, shrinking where the road
    rises to the map edge (the top stays level with the verge)."""
    return np.maximum(-road_z(g, x, y), 0.0)


def surface_z(g: Grade, x, y):
    """The height of whatever stands at (x, y): the road, a curb top, a sloped apron, ramp or
    shoulder, or 0 (lots, verges, sidewalks). Arrays in, an array out."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    shape = np.broadcast(x, y).shape
    x, y = np.broadcast_to(x, shape).ravel(), np.broadcast_to(y, shape).ravel()
    rz = road_z(g, x, y)
    z = np.zeros_like(x)
    # Distances to the road only where a height depends on them (shoulders, aprons, ramps):
    # most points are on lots or the road, and a distance to the whole pavement is slow.
    sh = shapely.contains_xy(g.shoulders, x, y)
    z[sh] = rz[sh] * (1.0 - np.clip(_road_distance(g, x[sh], y[sh]) / SHOULDER_WIDTH, 0.0, 1.0))
    dr = shapely.contains_xy(g.drops, x, y)
    z[dr] = rz[dr] + DROP_REVEAL
    if g._tree is not None:
        p_idx, s_idx = g._tree.query(shapely.points(x, y), predicate="intersects")
        if len(p_idx):
            d = _road_distance(g, x[p_idx], y[p_idx])
            d0 = np.array([g.slopes[k].d0 for k in s_idx])
            d1 = np.array([g.slopes[k].d1 for k in s_idx])
            rise = np.array([g.slopes[k].rise for k in s_idx])
            t = np.clip((d - d0) / np.maximum(d1 - d0, 1e-6), 0.0, 1.0)
            z[p_idx] = (rz[p_idx] + rise) * (1.0 - t)       # slopes only abut: a point on a shared edge gets either, equal
    on_road = shapely.intersects_xy(g.pavement, x, y)        # its edge counts as road
    on_road |= edge_distance(x, y, g.half) < 0.0              # past the map edge: only the ring roads are driven or walked
    z[on_road] = rz[on_road]
    return z.reshape(shape)


def slope_z(g: Grade, piece):
    """Heights for every corner of a piece that lies on a slope (a ramp): all on the slope that
    holds most of the piece. surface_z decides per point, and a corner made by cutting a slope can
    land a hair outside it and read the verge's 0: once triangulated, a facet tilts (seed 7,
    Road_001's ramp: a corner 0.02 mm outside, a 17 degree facet). Where two ramps' slopes overlap
    (seed 7: 2 pairs of 140) the piece is their union and takes the larger one's slope, still no
    steeper than either. Returns z_of(xs, ys); surface_z where no slope meets the piece."""
    hits = sorted(((g.slopes[int(k)].polygon.intersection(piece).area, -int(k)) for k in
                   (g._tree.query(piece, predicate="intersects") if g._tree is not None else [])), reverse=True)
    if not hits or hits[0][0] <= 0.0:
        return lambda xs, ys: surface_z(g, xs, ys)
    sl = g.slopes[-hits[0][1]]

    def z_of(xs, ys):
        xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
        t = np.clip((_road_distance(g, xs, ys) - sl.d0) / max(sl.d1 - sl.d0, 1e-6), 0.0, 1.0)
        return (road_z(g, xs, ys) + sl.rise) * (1.0 - t)
    return z_of


def _road_distance(g: Grade, x, y):
    """Distance from the road surface for points off it, through the road edge's segments in an
    STRtree (a distance to the whole pavement polygon is slow)."""
    if len(x) == 0:
        return np.zeros(0)
    pts = shapely.points(x, y)
    i, k = g._edges.query_nearest(pts, return_distance=False, all_matches=False)
    out = np.empty(len(x))
    out[i] = shapely.distance(pts[i], g._edge_geoms[k])
    return out


# --- ramps -----------------------------------------------------------------------------

def _unit(v) -> Pt:
    n = math.hypot(*v) or 1.0
    return (v[0] / n, v[1] / n)


def _ramp_at(edge_pt: Pt, out: Pt, depth: float, pavement, sidewalks, road: int, side: int, kind: str) -> Ramp | None:
    """A ramp RAMP_WIDTH wide from the road edge at `edge_pt` straight out (`out`, away from the
    road) to the sidewalk `depth` metres away; None if it doesn't reach a sidewalk."""
    t = (-out[1], out[0])
    w, a, b = RAMP_WIDTH / 2, -RAMP_INTO_ROAD, depth
    corners = [(edge_pt[0] + t[0] * s * w + out[0] * u, edge_pt[1] + t[1] * s * w + out[1] * u)
               for s, u in ((-1, a), (1, a), (1, b), (-1, b))]
    rect = Polygon(corners)
    paved = _diff(_diff(rect, pavement), sidewalks)
    parts = [p for p in shapely.get_parts(paved) if isinstance(p, Polygon)]
    if not parts:
        return None
    poly = max(parts, key=lambda p: p.area)
    if poly.distance(sidewalks) > 0.05 or poly.distance(pavement) > 0.05:
        return None
    from shapely.geometry.polygon import orient
    ring = [(round(x, 4), round(y, 4)) for x, y in orient(poly, 1.0).exterior.coords[:-1]]
    return Ramp(road, side, kind, (round(edge_pt[0], 4), round(edge_pt[1], 4)),
                (round(-out[0], 6), round(-out[1], 6)), ring)


def _edge_point(c: Pt, n: Pt, reach: float, pavement) -> Pt | None:
    """Where a ray from c (on a centreline) along n first leaves the road surface."""
    ray = LineString([c, (c[0] + n[0] * reach, c[1] + n[1] * reach)])
    hits = [g for g in shapely.get_parts(ray.intersection(pavement.boundary)) if g.geom_type == "Point"]
    if not hits:
        return None
    p = min(hits, key=lambda q: q.distance(Point(c)))
    return (p.x, p.y)


def ramp_sites(net: StreetNetwork, edges: list[StreetEdge], placements: list[Placement],
               params: LayoutParams) -> list[Ramp]:
    """Every curb ramp, from the street network alone (docstring above): at both ends of each
    junction arm's crossing (where mobility puts it: the junction's half width + verge +
    JUNCTION_CLEAR out along the arm) on a side with a sidewalk, and at each end of a sidewalk
    at a junction (where the next street side has none), except at the map edge. Sorted by
    road, kind and position, so the order is stable."""
    pavement = road_surface(net)
    drives = _union([drive_swept(pl, params.drive_width) for pl in placements if pl.drive_line])
    bands = verge_bands(net, edges, params.verge, pavement, _union([pavement, drives]))   # as ground cuts them
    world = Polygon([(-net.width / 2, -net.depth / 2), (net.width / 2, -net.depth / 2),
                     (net.width / 2, net.depth / 2), (-net.width / 2, net.depth / 2)])
    sidewalks = _inter(_union([b.sidewalk for b in bands]), world)
    depth = max(params.verge - SIDEWALK_WIDTH, CURB_WIDTH) + 0.05     # reaches just into the sidewalk
    g = road_graph(net)
    # A ramp never shares the curb with a drive (it was clipped to a sliver and tilted the drive's
    # faces: 24 ramps on 17 of 30 plans). A crossing slides out along its arm, both sides together so
    # they still face each other, until both clear; failing that, the blocked side has none.
    # the drive's radius returns (driveways.returns) flare up to RETURN_RADIUS past its body at the curb
    keep_out = drives.buffer(RETURN_RADIUS + RAMP_DRIVE_CLEAR) if not drives.is_empty else Polygon()
    def clear(r: Ramp | None) -> bool:
        return r is not None and Polygon(r.polygon).intersection(keep_out).area < 1e-6
    out: list[Ramp] = []
    for sid, rd, piece, a, b in g.segments:
        for node_id, at_end in ((a, False), (b, True)):
            if g.nodes[node_id].kind != "junction":
                continue
            d = g.width_at[node_id] / 2 + params.verge + JUNCTION_CLEAR
            if piece.length <= 2 * d:
                continue
            sides = [sd for sd in (1, -1) if has_sidewalk(edges[rd.id], sd)]
            def at(shift: float) -> list[Ramp | None]:
                s_ = d + shift
                if s_ >= piece.length / 2:
                    return [None] * len(sides)
                x, y, h = pose_on(piece, piece.length - s_ if at_end else s_)
                nx, ny = -math.sin(math.radians(h)), math.cos(math.radians(h))     # left of the road's order
                found = []
                for side in sides:
                    n = (nx * side, ny * side)
                    e = _edge_point((x, y), n, rd.width / 2 + params.verge, pavement)
                    found.append(None if e is None else _ramp_at(e, n, depth, pavement, sidewalks, rd.id, side, "crossing"))
                return found
            here = at(0.0)
            if not all(clear(r) for r in here if r is not None):
                for k in range(1, int(CROSSING_SLIDE / SLIDE_STEP) + 1):
                    moved = at(k * SLIDE_STEP)
                    if all(clear(r) for r in moved) and len([r for r in moved if r]) == len([r for r in here if r]):
                        here = moved
                        break
            out += [r for r in here if clear(r)]
    out += [r for r in _corner_ramps(net, edges, params, pavement, sidewalks, g, out) if clear(r)]
    return sorted(out, key=lambda r: (r.road, r.kind, r.centre))


def _sidewalk_ends(poly: Polygon, pavement, verge: float) -> list[Pt]:
    """Where a sidewalk piece ends: the stretches of its outline that are neither its inner edge
    (verge - SIDEWALK_WIDTH from the road) nor its outer edge (the lot line, verge from the road),
    each as its middle point. A straight cut or an arc of many short edges both count."""
    ring = list(poly.exterior.coords)[:-1]
    d = shapely.distance(pavement, shapely.points(np.array(ring)))
    inner = np.abs(d - max(verge - SIDEWALK_WIDTH, CURB_WIDTH)) < END_TOL
    outer = np.abs(d - verge) < END_TOL
    n = len(ring)
    along = [bool((inner[i] and inner[(i + 1) % n]) or (outer[i] and outer[(i + 1) % n])) for i in range(n)]
    if all(along) or not any(along):
        return []
    start = next(i for i in range(n) if along[i])
    ends, cur = [], []
    for k in range(1, n + 1):
        i = (start + k) % n
        if not along[i]:
            cur += [ring[i], ring[(i + 1) % n]]
        elif cur:
            ends.append(cur)
            cur = []
    if cur:
        ends.append(cur)
    return [((c[0][0] + c[-1][0]) / 2, (c[0][1] + c[-1][1]) / 2) for c in ends]


def _corner_ramps(net, edges, params, pavement, sidewalks, g, crossing: list[Ramp]) -> list[Ramp]:
    """A ramp where a sidewalk ends at a junction (the next street side has none): from the
    nearest road edge out to the sidewalk's end. Ends at the map edge, or away from junctions
    (a one-sided sidewalk's start along a straight road), get none."""
    if sidewalks.is_empty:
        return []
    junctions = [(n.position, g.width_at[n.id]) for n in g.nodes if n.kind == "junction"]
    half = (net.width / 2, net.depth / 2)
    taken = _union([Polygon(r.polygon) for r in crossing])
    lines = {rd.id: LineString(rd.points) for rd in net.roads}
    out = []
    for poly in sorted(shapely.get_parts(sidewalks), key=lambda p: (round(p.centroid.x, 3), round(p.centroid.y, 3))):
        if not isinstance(poly, Polygon):
            continue
        for m in _sidewalk_ends(poly, pavement, params.verge):
            if float(edge_distance(np.array(m[0]), np.array(m[1]), half)) < MAP_EDGE_TOL:
                continue
            if not any(math.dist(m, j) < w / 2 + params.verge + CORNER_REACH for j, w in junctions):
                continue
            near = nearest_points(pavement.boundary, Point(m))[0]
            e = (near.x, near.y)
            out_dir = _unit((m[0] - e[0], m[1] - e[1]))
            rd = min(net.roads, key=lambda r: lines[r.id].distance(Point(e)))
            foot = lines[rd.id].interpolate(lines[rd.id].project(Point(e)))
            tan = _tangent(lines[rd.id], e)
            side = 1 if tan[0] * (e[1] - foot.y) - tan[1] * (e[0] - foot.x) > 0 else -1
            depth = math.dist(m, e) + 0.05
            r = _ramp_at(e, out_dir, depth, pavement, sidewalks, rd.id, side, "corner")
            if r is None or overlap(Polygon(r.polygon), taken) > 0.5 * Polygon(r.polygon).area:
                continue
            out.append(r)
            taken = _union([taken, Polygon(r.polygon)])
    return out


def _tangent(line: LineString, p: Pt) -> Pt:
    s = line.project(Point(p))
    a, b = line.interpolate(max(s - 0.5, 0.0)), line.interpolate(min(s + 0.5, line.length))
    return _unit((b.x - a.x, b.y - a.y))


def overlap(a, b) -> float:
    return _inter(a, b).area


# --- the grade -------------------------------------------------------------------------

def plan_grade(net: StreetNetwork, edges: list[StreetEdge], yards: list, ramps: list[Ramp],
               params: LayoutParams) -> Grade:
    """The sloped and lowered places, from the roads, the drives and the ramps."""
    pavement = road_surface(net)
    bands = verge_bands(net, edges, params.verge, pavement, pavement)
    curbs = _union([b.curb for b in bands])
    shoulders = _union([b.shoulder for b in bands])
    grass = _union([b.grass for b in bands])
    drives = [shapely.union_all([Polygon(p) for p in z.polygons]) for y in yards for z in y.zones if z.name == "Drive"]
    slopes, drops = [], []
    # A drive's apron is all of it in the verge except the sidewalk it crosses (that stays level).
    # Taken from the verge bands it missed two parts, both tilted faces after the merge with main's
    # radius returns: ~1 mm seams between the bands' edges and the cuts yards makes (street_edge.
    # curb_band, the road edge), slivers beside the lowered apron (seed 8 lots 5 and 34, mainline 7
    # lot 8), and a curbless lane's shoulder, where a flared drive took the grass's 1:4 slope
    # (older 8 lot 9).
    verge_land = pavement.buffer(params.verge)
    walks = _union([b.sidewalk for b in bands])
    for dr in drives:
        apron = _diff(_inter(dr, verge_land), walks)
        if apron.is_empty or apron.area < 0.01:
            continue
        d1 = max(pavement.distance(Point(c)) for part in shapely.get_parts(apron) if isinstance(part, Polygon)
                 for c in part.exterior.coords)
        drop = _inter(curbs, dr.buffer(CURB_WIDTH + 0.05))
        if drop.is_empty:      # a curbless lane: the drive meets the road flush and rises over the shoulder
            slopes.append(Slope(apron, 0.0, d1, 0.0))
        else:                  # from the lowered curb's lip (DROP_REVEAL) up to the verge
            slopes.append(Slope(apron, CURB_WIDTH, d1, DROP_REVEAL))
            drops.append(drop)
    for r in ramps:
        poly = Polygon(r.polygon)
        d1 = max(pavement.distance(Point(c)) for c in r.polygon)
        slopes.append(Slope(poly, 0.0, d1, RAMP_REVEAL))
    return Grade((net.width / 2, net.depth / 2), pavement, shoulders, _union(drops), slopes)


def split_graded(polygon, g: Grade) -> list:
    """`polygon` cut where the ground's slope changes (along each slope's d0 and d1 lines and
    its outline), so heights given at the vertices are exact on straight road edges."""
    pieces = [polygon]
    for s in g.slopes:
        if not s.polygon.intersects(polygon):
            continue
        nxt = []
        for p in pieces:
            for cut in (_inter(p, s.polygon), _diff(p, s.polygon)):
                nxt += [q for q in shapely.get_parts(cut) if isinstance(q, Polygon) and q.area > 1e-6]
        pieces = nxt
    return pieces
