"""Ground v0: the land no road or lot owns, so every square metre of the map has one surface.

Like CityEngine's street shapes and block remainders, the map is split into pieces with
one owner each, never a catch-all plane under everything (that would overlap every road
and lawn: z-fighting, and no single semantic label per point):

- Verge/Road_NNN/{Curb, GrassStrip, Sidewalk}: the strip between the road surface and the
  lot lines, per road, split across its width by street_edge.verge_bands: a CURB_WIDTH curb on
  the road edge, a SIDEWALK_WIDTH sidewalk along the lot line where the street has one, grass
  between (all grass where it hasn't). Driveway aprons cross the grass strip and sidewalk and
  are cut out of them; they stop at the back of the curb, which runs on past each drive, lowered.
- OpenSpace/Block_NNN: land in a block that no lot, verge or drive uses (green and estate
  blocks, leftovers between lots); OpenSpace/Margin: the rest of the map.

OpenSpace is computed last, as the map minus everything else, so a gap can't appear by
construction; check_ground still measures coverage. Pieces are flat 2D outlines without
holes (a piece with holes is cut in two through each hole), ready to drape on terrain later.
"""
from __future__ import annotations

from dataclasses import dataclass

import shapely
from shapely.geometry import Polygon, box

from .geom import Pt
from .lots import GRID, SLIVER, Lot, _ccw, _diff, _inter, _open, _union, overlap_area, road_surface, without_holes
from .params import LayoutParams
from .street_edge import CURB_WIDTH, SHOULDER_WIDTH, StreetEdge, VergeBands, verge_bands
from .streets import StreetNetwork
from .yards import Yard

RGB = tuple[float, float, float]
SPIKE_ARM = 0.10           # metres: a stretch narrower than SLIVER and longer than this is an overlay sliver;
                           # a sharp corner of real ground opens to a shorter stub (measured <= 4.2 cm)
GAP_TOL = 5.0              # m² per map: uncovered area allowed (curve facets vs Houdini's sweeps; measured 1.2-2.1 m² in USD)
# Piece kind → semantic label.
LABELS = {"Curb": "curb", "Gutter": "curb", "Shoulder": "lawn", "GrassStrip": "lawn", "Sidewalk": "sidewalk", "Ramp": "sidewalk",
          "OpenSpace": "terrain"}
# Piece kind (the last name of a verge piece, else the first) → (surface, colour).
KINDS: dict[str, tuple[str, RGB]] = {
    # Verge grass is the township's mown strip: drier and yellower than the lawns, so the street
    # edge reads apart from the yards. Concrete is light against the road's dark asphalt.
    "Curb": ("granite", (0.50, 0.50, 0.49)),      # low grey granite curbs (Street View, Dec 5); concrete on some streets
    "Shoulder": ("verge_grass", (0.45, 0.50, 0.26)),   # a curbless lane's grass edge, sloping to the road
    "GrassStrip": ("verge_grass", (0.45, 0.50, 0.26)),
    "Sidewalk": ("concrete", (0.72, 0.71, 0.67)),
    "Ramp": ("concrete", (0.72, 0.71, 0.67)),         # curb ramps (grade.ramp_sites)
    "Gutter": ("concrete", (0.72, 0.71, 0.67)),       # a concrete curb's gutter pan (curbs.py: a run, never a piece)
    "OpenSpace": ("grass", (0.29, 0.44, 0.19)),
}


@dataclass
class Piece:
    name: str                      # Verge/Road_007/Curb, OpenSpace/Block_003, OpenSpace/Margin
    kind: str                      # surface: grass | concrete
    color: RGB
    polygons: list[list[Pt]]       # counter-clockwise, no holes

    @property
    def area(self) -> float:
        return sum(Polygon(p).area for p in self.polygons)

    @property
    def zone(self) -> str:
        """What the piece is: Curb, GrassStrip, Sidewalk or OpenSpace (a key of KINDS)."""
        parts = self.name.split("/")
        return parts[-1] if parts[0] == "Verge" else parts[0]


def world(net: StreetNetwork):
    return box(-net.width / 2, -net.depth / 2, net.width / 2, net.depth / 2)


def plan_ground(net: StreetNetwork, lots: list[Lot], yards: list[Yard], edges: list[StreetEdge],
                ramps: list, params: LayoutParams) -> list[Piece]:
    w = world(net)
    pavement = road_surface(net)
    lot_land = _union([Polygon(l.polygon) for l in lots])
    drives = _union([Polygon(p) for y in yards for z in y.zones if z.name == "Drive" for p in z.polygons])
    used = _union([pavement, lot_land, drives])

    pieces = []
    bands = verge_bands(net, edges, params.verge, pavement, used, w)
    walks = _union([b.sidewalk for b in bands])
    # Curb ramps: each paves what no drive, sidewalk or earlier ramp has, in grade's order.
    ramp_land, taken = {}, Polygon()
    for r in ramps:
        geom = _diff(_diff(_inter(Polygon(r.polygon), w), _union([used, walks])), taken)
        taken = _union([taken, geom])
        ramp_land[r.road] = _union([ramp_land.get(r.road, Polygon()), geom])
    bands = verge_bands(net, edges, params.verge, pavement, used, w, taken) if ramps else bands
    for b in bands:
        curb_surface = "concrete" if edges[b.road].curb_style == "concrete" else None
        # A curb or shoulder is swept along its road edge with a square end; where its band ends at a
        # slant (a drive crossing the verge at an angle) the plan piece ran past the sweep (a 0.27 m²
        # triangle at postwar 4). Each is its runs' band; the rest is grass strip.
        curb, shoulder = _swept_band(b.curb, CURB_WIDTH, pavement), _swept_band(b.shoulder, SHOULDER_WIDTH, pavement)
        grass = _union([b.grass, _diff(b.curb, curb), _diff(b.shoulder, shoulder)])
        b = VergeBands(b.road, curb, grass, b.sidewalk, shoulder)
        for kind, geom in (("Curb", b.curb), ("Shoulder", b.shoulder), ("GrassStrip", b.grass),
                           ("Sidewalk", b.sidewalk), ("Ramp", ramp_land.get(b.road, Polygon()))):
            pieces.append(_piece(f"Verge/Road_{b.road:03d}/{kind}", kind, geom,
                                 curb_surface if kind == "Curb" else None))

    open_left = _diff(w, _union([used, *[_shape(p) for p in pieces]]))
    for b in sorted(net.blocks, key=lambda b: b.id):
        mine = _inter(open_left, Polygon(b.polygon))
        open_left = _diff(open_left, mine)
        pieces.append(_piece(f"OpenSpace/Block_{b.id:03d}", "OpenSpace", mine))
    pieces.append(_piece("OpenSpace/Margin", "OpenSpace", open_left))
    return [p for p in pieces if p.polygons]


SQUARE_STEP = 0.02   # metres: how finely a swept band's ends are trimmed back to full width


def _swept_band(geom, width: float, pavement):
    """What a section `width` wide swept along the geometry's road-edge stretches covers, within the
    geometry: each stretch trimmed back at both ends to where the full section still lies inside
    (a slanted end, a drive crossing the verge at an angle, would leave a triangle the sweep misses
    or overshoots), then its left side out to `width`, square at the ends."""
    from shapely.geometry import LineString, Point
    from shapely.geometry.polygon import orient
    from shapely.ops import substring
    from .curbs import road_edge_runs        # curbs reads the ground; the run rule is its own
    parts = [g for g in shapely.get_parts(geom) if isinstance(g, Polygon) and not g.is_empty]
    if not parts:
        return geom
    inside = geom.buffer(1e-3)
    bands = []
    for g in parts:
        for run in road_edge_runs(list(orient(g, 1.0).exterior.coords)[:-1], pavement):
            line = LineString(run)
            def full(t: float) -> bool:
                q = line.interpolate(t); d = 1e-3
                a, b = line.interpolate(max(t - d, 0.0)), line.interpolate(min(t + d, line.length))
                tx, ty = b.x - a.x, b.y - a.y; n = (tx * tx + ty * ty) ** 0.5 or 1.0
                tip = Point(q.x - ty / n * width, q.y + tx / n * width)      # left of the run
                return inside.contains(LineString([q, tip]))
            t0, t1 = 0.0, line.length
            while t0 < t1 and not full(t0):
                t0 += SQUARE_STEP
            while t1 > t0 and not full(t1):
                t1 -= SQUARE_STEP
            if t1 - t0 > SQUARE_STEP:
                bands.append(substring(line, t0, t1).buffer(width + 1e-3, single_sided=True, cap_style="flat"))
    return _inter(geom, _union(bands)) if bands else Polygon()


def _piece(name: str, kind: str, geom, surface: str | None = None) -> Piece:
    default, color = KINDS[kind]
    surface = surface or default
    # Without overlay slivers: grid-snapped booleans leave ~1 mm tongues where two boundaries
    # should meet; drawn (and raised, or swept along as curb) they stand as thin fins (HURDLES).
    # Crumbs are judged by width, not area: a small part wider than SLIVER is real ground (a lens
    # where two roads' verges meet, a curb stub beside a ramp) and dropping it leaves a hole.
    parts = without_holes(_open(geom))
    return Piece(name, surface, color, [_ccw(g) for g in parts])


def spikes(ring: list[Pt]) -> list[Pt]:
    """Where an outline has a stretch narrower than SLIVER and longer than SPIKE_ARM: a tongue
    left by an overlay. Judged by width (what a sliver open removes), not by angle: a ramp's
    tapered flare or a long thin tip of open space is a sharp corner but real ground."""
    g = Polygon(ring)
    return [(p.x, p.y) for p in (r.representative_point() for r in shapely.get_parts(_diff(g, _open(g)))
                                 if not r.is_empty and r.length / 2 > SPIKE_ARM)]


def _shape(piece: Piece):
    return _union([Polygon(p) for p in piece.polygons])


def check_ground(net: StreetNetwork, lots: list[Lot], yards: list[Yard], ground: list[Piece],
                 params: LayoutParams) -> list[str]:
    """Every point of the map is road, lot, drive or a ground piece, with no overlaps."""
    problems = []
    pavement = road_surface(net)
    lot_land = _union([Polygon(l.polygon) for l in lots])
    drives = _union([Polygon(p) for y in yards for z in y.zones if z.name == "Drive" for p in z.polygons])
    others = {"road": pavement, "lots": lot_land, "drives": drives}
    shapes = {p.name: _shape(p) for p in ground}
    for p in ground:
        if any(not Polygon(q).is_valid or Polygon(q).interiors for q in p.polygons):
            problems.append(f"{p.name}: an invalid piece or a hole")
        for q in p.polygons:
            for at in spikes(q):
                problems.append(f"{p.name}: a sliver spike at ({at[0]:.1f}, {at[1]:.1f})")
        for what, geom in others.items():
            if overlap_area(shapes[p.name], geom) > 0:
                problems.append(f"{p.name} overlaps the {what}")
    names = list(shapes)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if shapes[a].intersects(shapes[b]) and overlap_area(shapes[a], shapes[b]) > 0:
                problems.append(f"{a} and {b} overlap")
    if overlap_area(drives, pavement) > 0:
        problems.append("a drive is on the road")
    lands = {l.id: Polygon(l.polygon) for l in lots}
    for y in yards:
        for z in y.zones:
            if z.name != "Drive":
                continue
            d = _union([Polygon(q) for q in z.polygons])
            for lot_id, land in lands.items():
                if lot_id != y.lot and d.intersects(land) and overlap_area(d, land) > 0:
                    problems.append(f"lot {y.lot}'s drive crosses lot {lot_id}")
    uncovered = _diff(world(net), _union([pavement, lot_land, drives, *shapes.values()]))
    if uncovered.area > GAP_TOL:
        problems.append(f"{uncovered.area:.1f} m² of the map has no surface")
    # Opening each piece shaves less than SLIVER off it, but where pieces meet at a point two
    # neighbours' sharp tips can be shaved side by side: a gap the opens left is under 2 x SLIVER.
    wide = _open(uncovered, 2 * SLIVER)
    if not wide.is_empty:
        c = wide.representative_point()
        problems.append(f"a gap wider than {2 * SLIVER * 1000:.0f} mm in the ground near ({c.x:.1f}, {c.y:.1f})")
    return problems
