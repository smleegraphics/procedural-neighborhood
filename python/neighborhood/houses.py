"""Houses: what each placed house is, and what it hands to Yard Layout (docs/PLAN.md §4.2, §4.3).

A house is a few boxes (`parts`) inside the rectangle House Placement reserved: a main block,
plus by style a garage, front gable, porch, side or rear wing. Each walled part has its own eave
height and its own gable, hip or shed roof; the porch is a deck with posts under a shed roof.
The composition is decided here, per lot, from the lot's own seed stream and its style's rules
(`STYLE_RULES`, `_compose`). Houdini extrudes the walls of each part; everything above the
eaves (roof slabs, gable ends, posts) is built by `house_shells` (house_geometry.py).

The hand-off to Yard Layout (and Cameras, Trees, Cars & People). Each House carries:
- `footprint`: the ground the house body covers (main, wings, porch, an attached garage);
  the union of its `parts`, one polygon without holes, inside Placement's rectangle;
- `parts`: the boxes it is made of (main, side_wing, rear_wing, garage, porch, front_gable);
- `front_door`, `back_door` and `garage.door`: each a `Door` with a centre on its part's wall,
  an outward facing, a width and a `landing`, the ground point where paving meets the building
  (under a porch: the front edge of the porch). Walks start at the front landing, patios at the
  back landing, the driveway ends at the garage door;
- `garage`: attached (inside `footprint`) or detached (its own building, inside the garage
  rectangle Placement reserves), or None;
- `eave_overhang`: how far the roof reaches past the walls; beds may go under it, trees and sheds not.
Helpers: `built(house)` is everything on the ground (what Yard Layout subtracts from the lot);
`house_walls(house, pl)` gives the outline's walls tagged front / back / left / right, door
openings cut out.

Promises, checked by `check_houses`:
1. `footprint` = union of the parts: valid, no holes, inside Placement's rectangle.
2. The garage door is centred on the driveway's end (`Placement.drive_line[-1]`) and faces back
   along it; it fits its garage wall.
3. The front door faces the access, its landing is outside everything built with a clear line
   straight out, and it is clear of the garage door.
4. The back door faces away from the access, its landing is outside everything built, and it is
   not on the garage.
5. Everything touching the ground is in a footprint (porch included). The ground is flat (z = 0).
6. Deterministic per lot.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import shapely
from shapely.geometry import LineString, Point, Polygon

from . import house_geometry as hg
from .house_materials import Look, pick_looks
from .geom import Pt
from .lots import _ccw
from .params import LayoutParams
from .placement import GARAGE_DEPTH, GARAGE_INSET, STYLES, Placement
from .rng import stream

RGB = tuple[float, float, float]
GARAGE_BAY = 2 * GARAGE_INSET   # width of the garage along the front; the driveway is centred on it
FRONT_DOOR_WIDTH = 1.0          # metres
BACK_DOOR_WIDTH = 0.9
GARAGE_DOOR_WIDTH = 4.8         # a two-car door (16 ft)
ROOF_THICKNESS = 0.2            # slab: rafters, sheathing and covering; shows as the fascia
PORCH_DECK = 0.45               # porch floor above the ground
PORCH_DEPTH = 2.4
PORCH_PITCH = 14.0
POST = 0.2                      # porch post side, metres
POST_SPACING = 3.0              # most metres between porch posts
CLEAR_OUT = 1.0                 # metres straight out from a door's landing that must be free of buildings
FACING_MIN = 0.7                # cos of the largest angle between a wall's facing and its side's direction
PART_KINDS = ("main", "side_wing", "rear_wing", "garage", "porch", "front_gable")
ROOF_KINDS = ("gable", "hip", "shed")
GARAGE_KINDS = ("attached", "detached")
TOL = 1e-6


@dataclass(frozen=True)
class Style:
    storeys: int
    roof_pitch_deg: float          # the main roof's slope
    overhang: float                # eaves past the walls, metres


# Finishes (textures and colours of walls, roofs and trim) are picked per house in house_materials.


# Bryn Mawr styles (PLAN §4.2). Pitches: colonials ~30°, Tudor steep, ranch low with deep eaves.
STYLE_RULES: dict[str, Style] = {
    "stone_colonial": Style(2, 32.0, 0.35),
    "tudor_revival": Style(2, 45.0, 0.3),
    "clapboard_colonial": Style(2, 33.0, 0.4),
    "stone_ranch": Style(1, 22.0, 0.6),
}
assert set(STYLE_RULES) == set(STYLES)
TUDOR_GABLE_PITCH = 55.0
ROOF_COLOR: RGB = (0.12, 0.12, 0.13)   # distant ring houses (surroundings)


@dataclass(frozen=True)
class Door:
    center: Pt      # middle of the opening, on its part's wall line, at ground level
    facing: Pt      # unit outward normal of its wall
    width: float    # metres
    landing: Pt     # ground point just outside, where the walk, patio or drive meets the building


@dataclass(frozen=True)
class Part:
    kind: str                     # one of PART_KINDS
    footprint: list[Pt]           # counter-clockwise rectangle
    eave_height: float = 0.0      # ground to the top of its walls (porch: to the roof's low edge)
    roof: str = ""                # gable | hip | shed
    roof_axis: Pt = (0.0, 0.0)    # gable: along the ridge; hip: chosen along the long side; shed: downhill
    pitch_deg: float = 0.0


@dataclass(frozen=True)
class Garage:
    kind: str             # attached | detached
    footprint: list[Pt]   # counter-clockwise; an attached garage's lies inside the house footprint
    door: Door


@dataclass(frozen=True)
class Wall:
    side: str             # front | back | left | right (left/right seen from the street, looking at the house)
    a: Pt
    b: Pt                 # a → b runs counter-clockwise around the building


@dataclass
class House:
    lot: int
    style: str
    footprint: list[Pt]            # ground the house body covers: the union of `parts`
    parts: list[Part]
    storeys: int
    eave_height: float             # the main block's eaves, metres
    height: float                  # ground to the highest ridge, metres
    eave_overhang: float           # how far the roofs reach past the walls, metres
    look: Look | None              # finishes of walls, roof and trim (house_materials); set by plan_houses
    front_door: Door
    back_door: Door
    garage: Garage | None
    outbuildings: list[Part]       # buildings apart from the house: a detached garage
    dormers: int = 0               # dormers wanted on the main roof's front slope (house_dormers: how many fit)

    # Each surface's average colour: the viewport preview and the USD's displayColor.
    @property
    def wall_color(self) -> RGB:
        return self.look.walls.color

    @property
    def roof_color(self) -> RGB:
        return self.look.roof.color

    @property
    def trim_color(self) -> RGB:
        return self.look.trim.color


def plan_houses(placements: list[Placement], params: LayoutParams) -> list[House]:
    """One House per placed footprint, in lot order. Lots without a footprint get none."""
    out = []
    placed = [pl for pl in placements if pl.footprint is not None]
    looks = pick_looks(params.seed, [(pl.lot, pl.style, tuple(Polygon(pl.footprint).centroid.coords[0])) for pl in placed],
                       params.house_tone)
    for pl in placed:
        rule = STYLE_RULES[pl.style]
        r = stream(params.seed, f"house:{pl.lot}")
        frame = _Local(pl)                    # one frame builds the parts and unions them
        parts, front, back, garage, outbuildings = _compose(pl, frame, rule, params.storey_height, r)
        house = House(
            lot=pl.lot, style=pl.style, footprint=frame.outline(parts),
            parts=parts, storeys=rule.storeys, eave_height=rule.storeys * params.storey_height, height=0.0,
            eave_overhang=rule.overhang, look=looks[pl.lot],
            front_door=front, back_door=back, garage=garage, outbuildings=outbuildings)
        from .house_details import built_shells          # details build on houses: imported here
        from .house_dormers import want_dormers
        house.dormers = want_dormers(pl.style, stream(params.seed, f"house_dormers:{pl.lot}"))
        house.height = max(p[2] for _, _, _, shell in built_shells(house, params.storey_height, params.seed)
                           for f in shell for p in f)
        out.append(house)
    return out


# --- composition ----------------------------------------------------------------------

class _Local:
    """The house rectangle's own frame: x along the front from the garage end, y back into the lot."""

    def __init__(self, pl: Placement):
        p0, p1 = _garage_end_first(pl)
        self.o = p0
        self.x = _unit((p1[0] - p0[0], p1[1] - p0[1]))
        self.y = (-pl.facing[0], -pl.facing[1])
        self.w = math.dist(p0, p1)
        self.d = pl.depth
        self.facing = pl.facing
        self._exact: dict[Pt, Pt] = {}      # world corner -> the local (x, y) it was made from

    def pt(self, x: float, y: float) -> Pt:
        return (self.o[0] + self.x[0] * x + self.y[0] * y, self.o[1] + self.x[1] * x + self.y[1] * y)

    def rect(self, x0, x1, y0, y1) -> list[Pt]:
        out = _ccw(Polygon([self.pt(x0, y0), self.pt(x1, y0), self.pt(x1, y1), self.pt(x0, y1)]))
        for q, xy in zip([self.pt(x0, y0), self.pt(x1, y0), self.pt(x1, y1), self.pt(x0, y1)],
                         [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]):
            self._exact[q] = xy
        return out

    def local(self, p: Pt) -> Pt:
        """Local coordinates of a world point: exact for corners this frame made (rect), so parts
        that share an edge share it exactly; otherwise rounded."""
        if tuple(p) in self._exact:
            return self._exact[tuple(p)]
        dx, dy = p[0] - self.o[0], p[1] - self.o[1]
        return (round(dx * self.x[0] + dy * self.x[1], 9), round(dx * self.y[0] + dy * self.y[1], 9))

    def outline(self, parts: list[Part]) -> list[Pt]:
        """The union of the parts. Unioned in this frame from the exact local corners the parts
        were made from: in world coordinates, or converted back with rounding, a shared edge can
        come out a hair apart on its two sides and leave a sliver (measured: 1e-9 m on a 900 m map)."""
        u = shapely.union_all([Polygon([self.local(q) for q in p.footprint]) for p in parts])
        return _ccw(Polygon([self.pt(*q) for q in shapely.simplify(u, 0).exterior.coords[:-1]]))


def _compose(pl: Placement, L: _Local, s: Style, storey: float, r) -> tuple[list[Part], Door, Door, Garage, list[Part]]:
    """The style's boxes inside Placement's rectangle, the doors they fix, and any outbuildings.

    An attached garage: one storey, two cars, at the garage end, flush with the front so its door
    meets the driveway. A detached one: the same building on Placement's garage rectangle, its door
    facing down the drive; the house then has the whole rectangle. The rest is the style's own (PLAN §4.2)."""
    attached = pl.garage_kind == "attached"
    W, D, G = L.w, L.d, (GARAGE_BAY if attached else 0.0)
    M = W - G                                   # width left for the house itself
    eave = s.storeys * storey
    gd = min(D, GARAGE_DEPTH)
    along, into = L.x, L.y
    part = lambda kind, x0, x1, y0, y1, e, roof, axis, pitch: Part(kind, L.rect(x0, x1, y0, y1), e, roof, axis, pitch)
    garage_roof = r.choice(("gable", "hip"))
    parts = [part("garage", 0, G, 0, gd, storey, garage_roof, along, s.roof_pitch_deg)] if attached else []
    landing = None

    if pl.style == "tudor_revival":
        sb = 2.0 if D - 2.0 >= 8.0 else 1.0     # the main block sits back; the front gable comes forward
        gw = min(max(0.4 * M, 3.5), 5.5, M - FRONT_DOOR_WIDTH - 0.6)
        far = r.random() < 0.6
        gx = W - gw - 0.4 if far else G + 0.4
        parts += [part("main", G, W, sb, D, eave, "gable", along, s.roof_pitch_deg),
                  part("front_gable", gx, gx + gw, 0, min(sb + 4.0, D), eave, "gable", into, TUDOR_GABLE_PITCH)]
        span = (G, gx) if far else (gx + gw, W)
        door_x, door_y = (span[0] + span[1]) / 2, sb
        if span[1] - span[0] < FRONT_DOOR_WIDTH + 0.6:  # no room beside the gable: the door goes in it
            door_x, door_y = gx + gw / 2, 0.0
        back_part = (G, W)
    elif pl.style == "clapboard_colonial":
        pd = PORCH_DEPTH
        parts += [part("main", G, W, pd, D, eave, "gable", along, s.roof_pitch_deg),
                  part("porch", G + 0.3, W - 0.3, 0, pd, storey - 0.2, "shed", L.facing, PORCH_PITCH)]
        door_x, door_y = G + M / 2, pd
        landing = L.pt(door_x, 0.0)
        back_part = (G, W)
    elif pl.style == "stone_ranch":
        ws = 0.4 * M                            # a lower bedroom wing, set back: the stepped roofline
        parts += [part("side_wing", G, G + ws, 1.2, D, eave, "gable", into, s.roof_pitch_deg),
                  part("main", G + ws, W, 0, D, eave, "hip", along, s.roof_pitch_deg)]
        door_x, door_y = G + ws + (W - G - ws) * 0.35, 0.0
        back_part = (G + ws, W)
    else:                                       # stone colonial: symmetric main block, centre door
        parts += [part("main", G, W, 0, D, eave, "gable", along, s.roof_pitch_deg)]
        door_x, door_y = G + M / 2, 0.0
        back_part = (G, W)

    rear_wing = pl.style in ("stone_colonial", "clapboard_colonial") and D >= 10.5 and r.random() < 0.5
    if rear_wing:                               # a one-storey kitchen wing out the back
        main = next(i for i, p in enumerate(parts) if p.kind == "main")
        y0 = PORCH_DEPTH if pl.style == "clapboard_colonial" else 0.0
        dm = D - 3.5
        parts[main] = part("main", G, W, y0, dm, eave, "gable", along, s.roof_pitch_deg)
        wx0, wx1 = G + 0.2 * M, G + 0.8 * M
        parts.append(part("rear_wing", wx0, wx1, dm - 0.5, D, storey, "gable", into, s.roof_pitch_deg))
        back_part = (wx0, wx1)

    f, back = L.facing, (-L.facing[0], -L.facing[1])
    fc = L.pt(door_x, door_y)
    front = Door(fc, f, FRONT_DOOR_WIDTH, landing or fc)
    bc = L.pt((back_part[0] + back_part[1]) / 2, D)
    back_door = Door(bc, back, BACK_DOOR_WIDTH, bc)
    gc = tuple(pl.drive_line[-1])
    if attached:
        return parts, front, back_door, Garage("attached", parts[0].footprint, Door(gc, f, GARAGE_DOOR_WIDTH, gc)), []
    shed = Part("garage", list(pl.garage), storey, garage_roof, along, s.roof_pitch_deg)
    return parts, front, back_door, Garage("detached", shed.footprint, Door(gc, f, GARAGE_DOOR_WIDTH, gc)), [shed]


def front_edge(pl: Placement) -> tuple[Pt, Pt]:
    """The edge of Placement's rectangle that faces the house's access (the street, or the estate drive)."""
    pts = pl.footprint
    cx, cy = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
    edges = list(zip(pts, pts[1:] + pts[:1]))
    return max(edges, key=lambda e: ((e[0][0] + e[1][0]) / 2 - cx) * pl.facing[0]
                                    + ((e[0][1] + e[1][1]) / 2 - cy) * pl.facing[1])


def _garage_end_first(pl: Placement) -> tuple[Pt, Pt]:
    """The front edge, starting at the corner nearest the driveway's end (the garage end)."""
    p0, p1 = front_edge(pl)
    g = pl.drive_line[-1]
    return (p1, p0) if math.dist(p1, g) < math.dist(p0, g) else (p0, p1)


# --- geometry above the walls ------------------------------------------------------------

def house_shells(house: House) -> list[tuple[str, str | tuple[str, ...], RGB, hg.Shell]]:
    """Everything Houdini doesn't extrude, as closed shells: (USD mesh name, surface, colour, shell);
    surface is one for the whole shell or one per face. Roof slabs → Roof: the top roof, the
    soffit underneath and the fascia and rake boards round the edges trim; gable ends → Walls
    (wall); porch posts → Walls (trim)."""
    t, o = ROOF_THICKNESS, house.eave_overhang
    out = []
    for p in house.parts + house.outbuildings:
        if p.kind == "porch":
            top = hg.roof_faces(p.footprint, "shed", p.roof_axis, p.pitch_deg, p.eave_height, o, t)
            out.append(_roof(house, top, t))
            post_top = p.eave_height + POST * math.tan(math.radians(p.pitch_deg))   # into the sloping slab
            out += [("Walls", "trim", house.trim_color, shell) for post in _posts(house, p) for shell in _column(post, post_top)]
            out += [("Walls", "trim", house.trim_color, shell) for shell in _porch_rails(house, p)]
            continue
        top = hg.roof_faces(p.footprint, p.roof, p.roof_axis, p.pitch_deg, p.eave_height, o, t)
        out.append(_roof(house, top, t))
        if p.roof == "gable":
            out.append(("Walls", "wall", house.wall_color, hg.gable_prism(p.footprint, p.roof_axis, p.pitch_deg, p.eave_height, t)))
    return out


def _roof(house: House, top: list[hg.Face], thickness: float):
    """A roof slab: its top faces roof, the rest (soffit, fascia and rake boards) trim (hg.slab
    puts the top faces first)."""
    shell = hg.slab(top, thickness)
    return "Roof", ("roof",) * len(top) + ("trim",) * (len(shell) - len(top)), house.roof_color, shell


def wall_boxes(house: House) -> list[tuple[list[Pt], float, str, RGB]]:
    """What Houdini extrudes: (footprint, height, surface, colour) per part; a porch is its deck (trim)."""
    return [(p.footprint, PORCH_DECK, "trim", house.trim_color) if p.kind == "porch"
            else (p.footprint, p.eave_height, "wall", house.wall_color) for p in house.parts + house.outbuildings]


COLUMN_R = 0.085         # porch column's round shaft (an octagon), metres
PLINTH = 0.15            # square base and capital heights
CAPITAL = 0.12
RAIL = 0.06              # rail section
RAIL_LOW, RAIL_HIGH = 0.06, 0.82    # rails' bottoms above the deck
BALUSTER = 0.04
BALUSTER_SPACING = 0.15
RAIL_DOOR_GAP = 0.75     # half the opening left in the front railing for the walk


def _column(post: list[Pt], top: float) -> list[hg.Shell]:
    """A round porch column on the post's square: plinth, octagonal shaft, capital."""
    cx, cy = sum(p[0] for p in post) / 4, sum(p[1] for p in post) / 4
    ang = math.atan2(post[1][1] - post[0][1], post[1][0] - post[0][0])
    shaft = [(cx + COLUMN_R * math.cos(ang + math.pi / 8 + k * math.pi / 4),
              cy + COLUMN_R * math.sin(ang + math.pi / 8 + k * math.pi / 4)) for k in range(8)]
    return [hg.box(post, PORCH_DECK, PORCH_DECK + PLINTH), hg.box(shaft, PORCH_DECK + PLINTH, top - CAPITAL),
            hg.box(post, top - CAPITAL, top)]


RAIL_TOP = PORCH_DECK + RAIL_HIGH + RAIL       # top of the top rail above the ground


def porch_rail_runs(house: House) -> list[tuple[Pt, Pt]]:
    """The centre lines of every porch's railing (ground plan, world metres): post to post along
    the front and from the house wall to the front posts at the ends, with an opening in front of
    the door for the walk. Their top is RAIL_TOP. Shared by the railing's geometry and the beds
    (plants in front of a railing stay below it)."""
    return [run for p in house.parts if p.kind == "porch" for run in _rail_runs(house, p)]


def _rail_runs(house: House, porch: Part) -> list[tuple[Pt, Pt]]:
    """One porch's railing centre lines (porch_rail_runs): along the front from post face to post
    face, stopping at the posts that frame the door bay, and back to the house at the ends."""
    out = []
    a, c = hg.frame(porch.roof_axis)                # a: towards the front; c: along it
    a0, a1, c0, c1 = hg.extents(porch.footprint, a, c)
    w = lambda u, v: (a[0] * u + c[0] * v, a[1] * u + c[1] * v)
    s = a1 - POST / 2                               # the posts' centre line
    lo, hi = _door_bay(house, porch)
    for r0, r1 in ((c0 + POST, lo - POST), (hi + POST, c1 - POST)):
        if r1 - r0 > 0.3:
            out.append((w(s, r0), w(s, r1)))
    for v in (c0 + POST / 2, c1 - POST / 2):
        out.append((w(a0, v), w(s - POST / 2, v)))
    return out


def _door_bay(house: House, porch: Part) -> tuple[float, float]:
    """The clear opening in the porch front for the walk to the door, along the porch (its c
    coordinate, hg.frame(porch.roof_axis)): RAIL_DOOR_GAP either side of the door's landing.
    The railing stops at it and a post stands either side of it (_posts), never in it."""
    _, c = hg.frame(porch.roof_axis)
    land = house.front_door.landing
    gap = land[0] * c[0] + land[1] * c[1]
    return gap - RAIL_DOOR_GAP, gap + RAIL_DOOR_GAP


def _porch_rails(house: House, porch: Part) -> list[hg.Shell]:
    """A railing (bottom rail, top rail, balusters) along each of the porch's _rail_runs."""
    out = []
    for (x0, y0), (x1, y1) in _rail_runs(house, porch):
        length = math.hypot(x1 - x0, y1 - y0)
        dx, dy = (x1 - x0) / length, (y1 - y0) / length
        nx, ny = -dy, dx

        def bar(t0, t1, half, z0, z1):
            q = [(x0 + dx * t + nx * k, y0 + dy * t + ny * k) for t, k in ((t0, -half), (t1, -half), (t1, half), (t0, half))]
            return hg.box(_ccw(Polygon(q)), z0, z1)

        out += [bar(0, length, RAIL / 2, PORCH_DECK + RAIL_LOW, PORCH_DECK + RAIL_LOW + RAIL),
                bar(0, length, RAIL / 2, PORCH_DECK + RAIL_HIGH, RAIL_TOP)]
        k = max(1, round(length / BALUSTER_SPACING))
        for i in range(1, k):
            t = length * i / k
            out.append(bar(t - BALUSTER / 2, t + BALUSTER / 2, BALUSTER / 2,
                           PORCH_DECK + RAIL_LOW + RAIL, PORCH_DECK + RAIL_HIGH))
    return out


def _posts(house: House, porch: Part) -> list[list[Pt]]:
    """Square posts along the porch's front edge: one at each end, one either side of the door bay
    (_door_bay) so none stands in front of the door, and more between, at most POST_SPACING apart
    centre to centre."""
    a, c = hg.frame(porch.roof_axis)            # a: downhill (towards the front)
    a0, a1, c0, c1 = hg.extents(porch.footprint, a, c)
    lo, hi = _door_bay(house, porch)
    s = a1 - POST                               # just inside the front edge
    starts = []                                 # each post's low edge along c
    for end, bay in ((c0, lo - POST), (c1 - POST, hi)):  # each side: from the end post to the bay post
        span = abs(bay - end)
        n = math.ceil(span / POST_SPACING) if span >= POST else 0   # 0: no room for both, the end post alone
        starts += [end + (bay - end) * i / n for i in range(n + 1)] if n else [end]
    return [_ccw(Polygon([(a[0] * u + c[0] * v, a[1] * u + c[1] * v)
                          for u, v in ((s, t), (s + POST, t), (s + POST, t + POST), (s, t + POST))]))
            for t in starts]


# --- hand-off helpers ---------------------------------------------------------------------

def built(house: House):
    """Everything the house puts on the ground: its footprint plus a detached garage (shapely)."""
    shapes = [Polygon(house.footprint)]
    if house.garage is not None and house.garage.kind == "detached":
        shapes.append(Polygon(house.garage.footprint))
    return shapes[0] if len(shapes) == 1 else shapely.union_all(shapes)


def walled(house: House):
    """The ground under walls and a roof (everything built but an open porch): where nothing else may stand."""
    shapes = [Polygon(p.footprint) for p in house.parts if p.kind != "porch"]
    if house.garage is not None and house.garage.kind == "detached":
        shapes.append(Polygon(house.garage.footprint))
    return shapely.union_all(shapes)


def doors(house: House) -> list[Door]:
    return [house.front_door, house.back_door] + ([house.garage.door] if house.garage else [])


def house_walls(house: House, pl: Placement) -> list[Wall]:
    """Every outside wall of the house (and a detached garage), tagged by the way it faces,
    with door openings cut out. Left and right are as seen from the street, looking at the house."""
    f = pl.facing
    right = (-f[1], f[0])           # the viewer's right, looking at the house (Frame.u)
    outlines = [house.footprint]
    if house.garage is not None and house.garage.kind == "detached":
        outlines.append(house.garage.footprint)
    out = []
    for pts in outlines:
        for a, b in zip(pts, pts[1:] + pts[:1]):
            length = math.dist(a, b)
            if length < TOL:
                continue
            d = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
            n = (d[1], -d[0])                          # outward normal of a counter-clockwise ring
            dot = n[0] * f[0] + n[1] * f[1]
            side = ("front" if dot > FACING_MIN else "back" if dot < -FACING_MIN
                    else "right" if n[0] * right[0] + n[1] * right[1] > 0 else "left")
            cuts = []
            for door in doors(house):
                c = door.center
                s = (c[0] - a[0]) * d[0] + (c[1] - a[1]) * d[1]
                off = abs((c[0] - a[0]) * n[0] + (c[1] - a[1]) * n[1])
                if off < TOL and -TOL <= s <= length + TOL:
                    cuts.append((s - door.width / 2, s + door.width / 2))
            s0 = 0.0
            for lo, hi in sorted(cuts) + [(length, length)]:
                if lo - s0 > TOL:
                    out.append(Wall(side, _add(a, d, s0), _add(a, d, min(lo, length))))
                s0 = max(s0, hi)
    return out


# --- checks -------------------------------------------------------------------------------

def check_houses(placements: list[Placement], houses: list[House]) -> list[str]:
    """Houses match the placed footprints, follow their style's rules, and keep the hand-off promises."""
    problems = []
    placed = {pl.lot: pl for pl in placements if pl.footprint is not None}
    if [h.lot for h in houses] != sorted(placed):
        problems.append(f"houses on lots {[h.lot for h in houses]}, placed on {sorted(placed)}")
    for h in houses:
        pl = placed.get(h.lot)
        if pl is None:
            continue
        problems += [f"house on lot {h.lot}: {m}" for m in _check_house(h, pl)]
    return problems


def _check_house(h: House, pl: Placement) -> list[str]:
    problems = []
    rule = STYLE_RULES[h.style]
    if h.storeys != rule.storeys:
        problems.append(f"{h.storeys} storeys, {h.style} has {rule.storeys}")
    for p in h.parts:
        if p.kind not in PART_KINDS or p.roof not in ROOF_KINDS:
            problems.append(f"unknown part {p.kind} or roof {p.roof}")
        if p.eave_height <= 0 or not 0 < p.pitch_deg < 75:
            problems.append(f"{p.kind}: bad eave height {p.eave_height:.2f} or pitch {p.pitch_deg:.1f}°")
    main = [p for p in h.parts if p.kind == "main"]
    if len(main) != 1 or not math.isclose(main[0].eave_height, h.eave_height) \
            or not math.isclose(main[0].pitch_deg, rule.roof_pitch_deg):
        problems.append(f"main block doesn't follow {h.style}")
    if h.eave_overhang < 0 or h.height <= h.eave_height:
        problems.append("bad overhang or height")
    for p in h.parts + h.outbuildings:     # seen from above, each part is under its own roof
        if p.roof not in ROOF_KINDS:
            continue
        top = hg.roof_faces(p.footprint, p.roof, p.roof_axis, p.pitch_deg, p.eave_height, h.eave_overhang,
                            ROOF_THICKNESS)
        cover = shapely.union_all([Polygon([q[:2] for q in f]).buffer(0) for f in top])
        if Polygon(p.footprint).difference(cover).area > 1e-3:
            problems.append(f"{p.kind}: its roof doesn't cover it")

    # 1. footprint = union of the parts, inside Placement's rectangle.
    fp = Polygon(h.footprint)
    if not fp.is_valid or fp.interiors or not h.parts:
        return problems + ["invalid footprint"]
    union = shapely.union_all([Polygon(p.footprint) for p in h.parts])
    if union.symmetric_difference(fp).area > 1e-4:
        problems.append("parts don't make up the footprint")
    if fp.difference(Polygon(pl.footprint)).area > 1e-4:
        problems.append("footprint outside the placed rectangle")
    every = built(h)
    walls = [Polygon(p.footprint) for p in h.parts if p.kind != "porch"]

    # 2. The garage door ends the driveway and faces back along it.
    g = h.garage
    if g is not None:
        if g.kind not in GARAGE_KINDS:
            problems.append(f"unknown garage kind {g.kind}")
        gfp = Polygon(g.footprint)
        if g.kind == "attached" and gfp.difference(fp).area > 1e-4:
            problems.append("attached garage outside the house")
        if math.dist(g.door.center, pl.drive_line[-1]) > TOL:
            problems.append("garage door isn't at the end of the driveway")
        last = pl.drive_line[-2]
        back_along = _unit((last[0] - g.door.center[0], last[1] - g.door.center[1]))
        if back_along is None or _dot(g.door.facing, back_along) < FACING_MIN:
            problems.append("garage door doesn't face the driveway")
        if not _door_on(g.door, [gfp]):
            problems.append("garage door doesn't fit its garage wall")

    # 3. Front door: faces the access, free landing, clear of the garage door.
    fd = h.front_door
    if _dot(fd.facing, pl.facing) < FACING_MIN:
        problems.append("front door doesn't face the access")
    if not _door_on(fd, walls) or not _landing_free(fd, every):
        problems.append("front door isn't on a wall with a free landing")
    if g is not None and math.dist(fd.center, g.door.center) < (fd.width + g.door.width) / 2:
        problems.append("front door runs into the garage door")
    for p in h.parts:
        if p.kind == "porch" and any(Polygon(q).intersects(_door_opening(fd, p)) for q in _posts(h, p)):
            problems.append("a porch post stands in front of the front door")

    # 4. Back door: faces away, free landing, not on the garage.
    bd = h.back_door
    if _dot(bd.facing, pl.facing) > -FACING_MIN:
        problems.append("back door doesn't face away from the access")
    if not _door_on(bd, walls) or not _landing_free(bd, every):
        problems.append("back door isn't on a wall with a free landing")
    if g is not None and Polygon(g.footprint).buffer(TOL).contains(LineString(_door_span(bd))):
        problems.append("back door is on the garage")
    return problems


def _door_on(door: Door, parts: list[Polygon]) -> bool:
    """The whole opening lies on one part's wall, and the facing points out of that part."""
    span = LineString(_door_span(door))
    out = Point(_add(door.center, door.facing, 0.01))
    return any(p.boundary.buffer(TOL).contains(span) and not p.contains(out) for p in parts)


def _landing_free(door: Door, shape) -> bool:
    """The landing isn't inside anything built, nor is the line straight out from it."""
    inner = shape.buffer(-TOL)      # a landing on the wall line may round a hair inside
    ray = LineString([door.landing, _add(door.landing, door.facing, CLEAR_OUT)])
    return not inner.contains(Point(door.landing)) and not ray.intersects(inner)


def _door_opening(door: Door, porch: Part) -> Polygon:
    """The door's width swept straight out along its facing to the porch's far edge: what a post
    must not stand in."""
    far = max(_dot((q[0] - door.center[0], q[1] - door.center[1]), door.facing) for q in porch.footprint)
    a, b = _door_span(door)
    return Polygon([a, b, _add(b, door.facing, far), _add(a, door.facing, far)])


def _door_span(door: Door) -> tuple[Pt, Pt]:
    t = (-door.facing[1], door.facing[0])
    return _add(door.center, t, -door.width / 2), _add(door.center, t, door.width / 2)


def _unit(v) -> Pt | None:
    n = math.hypot(*v)
    return (v[0] / n, v[1] / n) if n > 1e-9 else None


def _dot(a: Pt, b: Pt) -> float:
    return a[0] * b[0] + a[1] * b[1]


def _add(p: Pt, d: Pt, s: float) -> Pt:
    return (p[0] + d[0] * s, p[1] + d[1] * s)
