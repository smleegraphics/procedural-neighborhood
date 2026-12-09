"""Yard Layout v1: each lot's ground split into zones around the built house, plus what people
build in yards (docs/PLAN.md §4.3).

How a lot's yard is decided, in layers (each may override the one before):
1. The house style's yard style (YARD_STYLES) gives the odds: front edge, drive surface, walk,
   beds, back-yard boundary.
2. The street overrides it: a street with stone walls (street_edge.py) gives every lot on it a
   stone frontage wall.
3. The lot's shape limits it: a boundary piece too short to build is dropped; a shared side lot
   line is fenced once (by the lower lot id), not twice.
Every lot draws its program from its own seed stream (`yard:<lot>`), and each choice is a
separate draw in a fixed order, so the lot's other choices don't move when one odds table changes.

Zones (one ground surface each) tile the lot with the house exactly:
- Drive: House Placement's driveway from the road surface to the garage, crossing the verge
  (outside the lot) to meet the road. An estate drive also runs through open land.
- Walk: WALK_WIDTH wide, from the front door's landing to where visitors arrive: the nearest
  point of the lot's street frontage (kept clear of its corners), or, on an estate, of its
  drive before the forecourt. A walk that meets the driveway on the way stops there.
  A Tudor's walk curves (a quadratic bend) where the curve stays on the lot; otherwise straight.
- Patio: a paved rectangle off the back door's landing, with a table, four chairs and a grill.
- PoolSurround and Pool: a pool behind the patio, its paved surround, and a safety fence round it.
- Beds: mulch strips along the house walls the yard style plants.
- FrontLawn, SideYard, BackLawn: the rest, split by the house's own parts.
A lot without a house is one Lawn.

Paved-area check (layer 3): house, drive, walk, patio and pool with its surround stay under
`max_paved_share` of the lot; over it, the pool goes first, then the patio, and the yard records why.

Boundaries (walls, fences, hedges) and props (mailbox, patio furniture, grill) stand on the zones
as lines and points; Houdini builds them.
"""
from __future__ import annotations

import dataclasses
import math

from dataclasses import dataclass, field

import shapely
import shapely.affinity
import shapely.ops
from shapely.geometry import LineString, MultiLineString, MultiPoint, Point, Polygon
from shapely.ops import nearest_points

from .driveways import RETURN_RADIUS, returns
from .fit import FAR, Frame
from .geom import Pt, qbez
from .houses import House, built, house_walls
from .lots import (FRONT_TOL, GRID, SLIVER, Lot, _ccw, _long_axis, _diff, _inter, _open, _union, overlap_area, road_reserve, road_surface,
                   without_holes)
from .params import LayoutParams
from .placement import Placement, drive_swept
from .rng import stream
from .street_edge import CURB_WIDTH, StreetEdge, curb_band, verge_bands
from .streets import StreetNetwork

RGB = tuple[float, float, float]
WALK_WIDTH = 1.2          # metres
WALK_SAMPLE = 0.5         # metres between frontage points tried as the walk's end
WALK_MEETS = 0.05         # metres: a walk to the street ends this close to the sidewalk itself
MIN_PIECE = 0.05          # m²: overlay crumbs smaller than this are dropped, not drawn
# Beds (Dec 7, Sam: "too square, not dense, slivers, only along the house"). Main Line foundation
# beds run deep with gentle curves and bulge at the front corners and beside the steps.
BED_DEPTH = (1.2, 2.0)    # metres out from the wall, seeded per house (scaled down for styles with shallower beds)
BED_SWELL = (0.5, 0.9)    # metres the bed bulges past its depth at the house's front corners
BED_STOOP_SWELL = 0.4     # metres it bulges beside the front steps
BED_STOOP_AT = 0.9        # metres along the wall from the door's edge to that bulge's centre
BED_WAVE = (4.0, 7.0)     # metres between the gentle swells along a wall (seeded)
BED_WAVE_DEPTH = (0.85, 1.2)   # each swell's radius, as a share of the depth
BED_SMOOTH = 0.45         # share of the depth: the lawn edge is closed then opened by this, so it's one smooth curve
                          # (a fixed 0.8 m erased every shallow ranch bed, Dec 7)
BED_MIN_WIDTH = 0.6       # metres: narrower bed is lawn (front-row perennials are planted as clumps this wide)
BED_MIN_LENGTH = 1.2      # metres: a shorter piece is lawn
BED_SEGMENTS = 6          # segments per quarter circle on bed curves
WALK_STRIP = (0.5, 0.8)   # metres wide: a planting strip along the front walk
WALK_STRIP_SHARE = {"stone_colonial": 0.4, "tudor_revival": 0.45, "clapboard_colonial": 0.3, "stone_ranch": 0.15}
WALK_STRIP_BOTH = 0.5     # of those, both sides of the walk
TILE_TOL = 0.5            # m²: zones + house may differ from the lot area by this much (precision grid)
GATE = 0.4                # metres a boundary keeps clear of a drive or walk it would cross
MIN_RUN = 1.0             # metres: boundary pieces shorter than this aren't built
LOT_LINE_INSET = 0.05     # metres between a boundary's outer face and the lot line
MAILBOX_FROM_CURB = 0.45  # metres from the road edge to the mailbox post
MAILBOX_BESIDE = (0.9, 1.6, 2.5)   # metres from the drive's edge to the post, tried in turn
MAILBOX_CLEAR = 0.3       # metres a mailbox keeps from every drive

# Front walks leave the door square, then turn or curve to where they end (Dec 7, Sam; design
# guides: a straight run from the door, then a curve or turn to the drive). A landing at the door:
# IRC asks >= 36 in deep and as wide as the door; front stoops run 5-8 ft (Petaluma code).
STOOP = (1.5, 1.2)        # metres across, out from the wall: the paved landing at the front door
SQUARE_RUN = (1.5, 3.0)   # metres the walk runs straight out from the door before it turns
TURN_RADIUS = 1.0         # metres: the turn after the square run is rounded, never a kink
WOBBLE = 0.15             # metres the centreline drifts either side at most (laid by hand, not a ruler)
WOBBLE_WAVE = (6.0, 10.0)  # metres: the drift's wavelength
WIDTH_JITTER = 0.05       # metres the width varies either side along the walk
PATIO_SIZE = ((4.0, 6.0), (3.0, 4.5))   # metres: width along the back wall, depth out from it
PATIO_EDGE = 1.0          # metres a patio or pool fence keeps from the lot line
POOL_SIZE = ((8.0, 10.0), (4.0, 5.0))   # metres: length (along the back wall), width (16x32 ft is typical)
POOL_SURROUND = 1.2       # metres of paving round the water
POOL_FENCE_GAP = 0.8      # metres from the surround's edge to the safety fence
POOL_CLEAR = 2.0          # metres between the pool fence and the house or patio
POOL_STEP = 1.0           # metres between pool positions tried
POOL_GATE = 1.0           # metres: the gap in the pool fence, on the side facing the house
GATE_CLEAR = 0.03         # metres of hinge and latch gap each side of the gate leaf
FIT_SCALES = (1.0, 0.85, 0.7)   # patio sizes tried, as shares of the drawn size
FURNITURE_GAP = 0.2       # metres between pieces of patio furniture, and from the patio edge

# Zone name → semantic label (what a camera model should call it).
LABELS: dict[str, str] = {"Drive": "driveway", "Walk": "walkway", "Patio": "patio", "PoolSurround": "pool_deck",
                          "Pool": "pool", "Beds": "garden_bed", "FrontLawn": "lawn", "SideYard": "lawn",
                          "BackLawn": "lawn", "Lawn": "lawn"}


@dataclass(frozen=True)
class PropKind:
    size: tuple[float, float, float]   # metres: depth (along its heading), width, height; a box at v1
    label: str
    color: RGB
    base: float = 0.0                  # metres above the ground its solid starts (an umbrella's canopy)
    disc: bool = False                 # a round footprint `size[0]` across, not a box


PROPS: dict[str, PropKind] = {
    # Curbside post mailboxes, black or white (Street View, Dec 5: Wakefield Rd, Hoffman Dr).
    "mailbox": PropKind((0.5, 0.25, 1.15), "mailbox", (0.10, 0.10, 0.11)),
    "mailbox_white": PropKind((0.5, 0.25, 1.15), "mailbox", (0.85, 0.85, 0.83)),
    # Beside the drive: a black lantern post (Hoffman Dr); a basketball hoop's pole (Bethel Rd).
    "lamp_post": PropKind((0.3, 0.3, 2.1), "lamp_post", (0.05, 0.05, 0.05)),
    "hoop": PropKind((0.3, 0.3, 3.05), "basketball_hoop", (0.15, 0.15, 0.16)),
    "table": PropKind((1.0, 1.0, 0.75), "furniture", (0.30, 0.22, 0.15)),
    "chair": PropKind((0.55, 0.55, 0.85), "furniture", (0.30, 0.22, 0.15)),
    "grill": PropKind((0.6, 1.2, 1.1), "grill", (0.08, 0.08, 0.09)),
    # The pool fence's gate leaf: as thick and tall as the fence, the gap less the clearances.
    # Light aluminium against the black fence, so the way in reads from any camera.
    "pool_gate": PropKind((0.05, POOL_GATE - 2 * GATE_CLEAR, 1.22), "fence", (0.80, 0.80, 0.78)),
    # Patio sets (boxes at v1, rule 12c; colour from the lot's furniture finish).
    "table_long": PropKind((0.95, 1.9, 0.75), "furniture", (0.30, 0.22, 0.15)),
    "bistro_table": PropKind((0.7, 0.7, 0.72), "furniture", (0.30, 0.22, 0.15)),
    "lounger": PropKind((2.0, 0.7, 0.45), "furniture", (0.30, 0.22, 0.15)),
    "side_table": PropKind((0.45, 0.45, 0.5), "furniture", (0.30, 0.22, 0.15)),
    "umbrella_pole": PropKind((0.08, 0.08, 2.35), "umbrella", (0.20, 0.20, 0.20)),
    "umbrella_canopy": PropKind((2.6, 2.6, 0.25), "umbrella", (0.88, 0.84, 0.74), base=2.05, disc=True),
    # Larger back yards (_back_props): a garden shed in a back corner, door toward the house, and
    # a wooden play set. Sizes are the models' (prop_models: sf_garden_shed, sf_play_set).
    "shed": PropKind((3.2, 3.1, 3.2), "shed", (0.45, 0.33, 0.22)),
    "play_set": PropKind((4.2, 4.0, 3.0), "play_set", (0.40, 0.28, 0.17)),
}
# Finishes a prop can take instead of its kind's colour: surface → (label, colour). The surface
# names the material, so a teak set and a white set get different looks.
FINISHES: dict[str, tuple[str, RGB]] = {
    "furniture_teak": ("furniture", (0.45, 0.30, 0.18)),
    "furniture_iron": ("furniture", (0.07, 0.07, 0.07)),
    "furniture_white": ("furniture", (0.85, 0.85, 0.82)),
    "canvas_cream": ("umbrella", (0.88, 0.84, 0.74)),
    "canvas_green": ("umbrella", (0.15, 0.35, 0.22)),
    "canvas_navy": ("umbrella", (0.12, 0.16, 0.32)),
}

# --- Patio variety (Sam, Dec 5: "the patios all look way too identical") ---
# One pick per patio from the shared variety module: a layout (shape x furniture set) and a
# paving, weighted by house style, with neighbours within PATIO_REPEAT never matching while
# another pair is left. A second pick sets the umbrella canvas, the grill and the furniture finish.
PATIO_SHAPES = {"rect": 0.3, "L": 0.2, "wrap": 0.15, "round": 0.15, "stepping": 0.2}
PATIO_SETS = {"dining4": 0.3, "dining6": 0.15, "bistro": 0.2, "lounge": 0.2, "bare": 0.15}
PAVINGS = ("bluestone", "flagstone", "brick", "pavers", "concrete")
# Bluestone is the Main Line standard for patios and walks (local contractors; unverified by survey).
PAVING_WEIGHTS = {
    "tudor_revival": (0.4, 0.5, 0.1, 0.0, 0.0),
    "stone_colonial": (0.5, 0.2, 0.3, 0.0, 0.0),
    "clapboard_colonial": (0.3, 0.0, 0.4, 0.3, 0.0),
    "stone_ranch": (0.3, 0.0, 0.0, 0.3, 0.4),
}
CANOPIES = (None, "canvas_cream", "canvas_green", "canvas_navy")
FURNITURE_FINISHES = ("furniture_teak", "furniture_iron", "furniture_white")
PATIO_REPEAT = 45.0       # metres between back doors inside which patios don't repeat
STEP_PAD, STEP_GAP = 0.6, 0.3   # stepping stones: square pads and the lawn between them
STEP_END = 1.6            # radius of the small round patio the stones lead to
WRAP_MAX = 14.0           # metres: longest wrap-around patio along the wall
PATIO_PROPS = ("table", "chair", "grill", "table_long", "bistro_table", "lounger", "side_table", "umbrella_pole")
DRIVE_PROPS = ("lamp_post", "hoop")       # stand on the lawn beside the drive
MAILBOX_FINISH = {"mailbox": 0.7, "mailbox_white": 0.3}
POOL_SHAPES = {"rect": 0.65, "freeform": 0.35}   # one kidney among ~3 pools on a Wakefield Rd block (satellite, Dec 5)
PROP_CLEAR = 0.3          # metres a drive-side prop keeps from the drive, walk and boundaries
LAMP_IN = 1.5             # metres in from the lot line along the drive
HOOP_BACK = 4.0           # metres from the garage door back along the drive
SHED_MIN_LAWN = 120.0     # m²: back lawns smaller than this get no shed
SHED_EDGE = 1.0           # metres a shed keeps from the lot line and any boundary
SHED_CLEAR = 3.0          # metres a shed keeps from the house, patio and pool enclosure
SHED_STEP = 0.25          # metres between the spots tried round a back corner
SHED_REACH = 3.0          # metres past its clearances a shed may sit from its corner before the fallback
PLAY_EDGE = 2.0           # metres a play set keeps from the lot line, boundaries and the shed
PLAY_CLEAR = 3.0          # metres a play set keeps from the house, patio and pool enclosure
BACK_STREET = 5.0         # metres a shed or play set keeps from the road reserve (a through lot's back street)
BACK_REACH = 20.0         # metres round the lot the reserve is clipped to (more than BACK_STREET + a play set's diagonal)
BACK_PROPS = {"shed": (SHED_EDGE, SHED_CLEAR), "play_set": (PLAY_EDGE, PLAY_CLEAR)}   # on the back lawn: (edge, clear)
# Zone name → default surface. Names are the USD prim names under the lot's Ground.
ZONES: dict[str, str] = {
    "Drive": "asphalt",
    "Walk": "concrete",
    "Patio": "pavers",
    "PoolSurround": "concrete",
    "Pool": "water",
    "Beds": "mulch",
    "FrontLawn": "lawn",
    "SideYard": "lawn",
    "BackLawn": "lawn",
    "Lawn": "lawn",
}
# Surface → flat colour (linear RGB) until textures; each surface is one material in the USD.
SURFACES: dict[str, RGB] = {
    "lawn": (0.30, 0.50, 0.20),
    "asphalt": (0.20, 0.20, 0.21),
    "gravel": (0.55, 0.52, 0.46),
    "concrete": (0.72, 0.71, 0.67),
    "brick": (0.45, 0.22, 0.16),
    "flagstone": (0.50, 0.48, 0.44),
    "mulch": (0.22, 0.13, 0.08),
    "pavers": (0.52, 0.45, 0.38),
    "bluestone": (0.42, 0.45, 0.50),
    "water": (0.10, 0.35, 0.45),
}


@dataclass(frozen=True)
class BoundaryKind:
    height: float             # metres
    width: float              # metres, across the line
    label: str                # semantic class: wall | fence | hedge
    color: RGB


# Frontage stone wall: a low garden wall of 3 ft, under Lower Merion's 4 ft (1.22 m) cap on walls
# and fences in a residential front yard (docs/RESEARCH.md, Dec 6). Sam: 0.6 m read too short.
STONE_WALL_HEIGHT = 0.9   # metres

BOUNDARIES: dict[str, BoundaryKind] = {
    "stone_wall": BoundaryKind(STONE_WALL_HEIGHT, 0.45, "wall", (0.33, 0.30, 0.26)),
    "low_hedge": BoundaryKind(0.9, 0.7, "hedge", (0.07, 0.20, 0.05)),
    "picket_fence": BoundaryKind(0.9, 0.08, "fence", (0.85, 0.85, 0.82)),
    "privacy_fence": BoundaryKind(1.8, 0.10, "fence", (0.42, 0.30, 0.20)),
    "chain_link": BoundaryKind(1.2, 0.05, "fence", (0.45, 0.46, 0.47)),
    "iron_fence": BoundaryKind(1.2, 0.05, "fence", (0.04, 0.04, 0.04)),   # black iron picket (Wakefield Rd)
    "tall_hedge": BoundaryKind(1.8, 1.0, "hedge", (0.06, 0.18, 0.05)),
    "pool_fence": BoundaryKind(1.22, 0.05, "fence", (0.05, 0.05, 0.05)),   # 48 in, the usual barrier height
}


@dataclass(frozen=True)
class YardStyle:
    frontage: dict[str, float]       # front edge along the street → odds ("none" = open)
    drive: dict[str, float]          # drive surface → odds
    walk_shape: str                  # straight | curved
    walk_surface: dict[str, float]   # front walk surface → odds
    bed_depth: float                 # metres out from the wall; 0 = no beds
    bed_reach: float | None          # front beds only this far either side of the door (None = whole front)
    back_beds: bool
    back_boundary: dict[str, float]  # boundary round the back yard → odds


# PLAN §4.3 step 6: colonial → gravel drive and boxwood; Tudor → hedge and curved flagstone walk;
# clapboard → picket fence; ranch → open lawn. Odds, not certainties, so a street isn't uniform.
# Street View, Dec 5: black iron picket fences on older streets (Wakefield Rd, Montgomery Ave);
# no chain-link seen, so it stays only as a rare ranch back fence.
# Walk surfaces (v2, Dec 6): bluestone and brick are the old Main Line walks, poured concrete the
# postwar one. The odds are my estimates from that pattern, not counted.
YARD_STYLES: dict[str, YardStyle] = {
    "stone_colonial": YardStyle({"low_hedge": .4, "iron_fence": .25, "none": .35},
                                {"gravel": .6, "asphalt": .4},
                                "straight", {"brick": .45, "bluestone": .4, "flagstone": .15}, 1.5, None, True,
                                {"privacy_fence": .3, "tall_hedge": .2, "none": .5}),
    "tudor_revival": YardStyle({"low_hedge": .55, "iron_fence": .15, "none": .3}, {"asphalt": 1.0},
                               "curved", {"flagstone": .5, "bluestone": .3, "brick": .2}, 1.2, None, True,
                               {"tall_hedge": .4, "privacy_fence": .2, "none": .4}),
    "clapboard_colonial": YardStyle({"picket_fence": .55, "iron_fence": .1, "none": .35}, {"asphalt": 1.0},
                                    "straight", {"concrete": .45, "brick": .3, "bluestone": .25}, 1.0, None, False,
                                    {"picket_fence": .2, "privacy_fence": .2, "none": .6}),
    "stone_ranch": YardStyle({"none": .85, "low_hedge": .15}, {"asphalt": 1.0},
                             "straight", {"concrete": .7, "bluestone": .2, "brick": .1}, 0.9, 3.0, False,
                             {"privacy_fence": .2, "chain_link": .1, "none": .7}),
}


@dataclass(frozen=True)
class Program:
    """What one lot's yard has, decided before any geometry (recorded in the manifest)."""
    yard_style: str
    frontage: str                    # a BOUNDARIES key or "none"
    drive: str                       # drive surface
    walk_shape: str
    walk_surface: str
    beds: bool
    back_boundary: str               # a BOUNDARIES key or "none"
    patio: bool                      # wanted; the yard may still drop it (Yard.dropped)
    pool: bool

@dataclass
class Zone:
    name: str                      # a key of ZONES
    kind: str                      # surface, a key of SURFACES
    color: RGB
    polygons: list[list[Pt]]       # counter-clockwise pieces, no holes
    heading: float = 0.0           # degrees from world X of the tile rows (the texture's u axis):
                                   # 0 = world axes; a patio's runs along its house wall

    @property
    def area(self) -> float:
        return sum(Polygon(p).area for p in self.polygons)


@dataclass
class Boundary:
    name: str                      # Frontage | BackBoundary
    kind: str                      # a key of BOUNDARIES
    lines: list[list[Pt]]          # centrelines, each at least MIN_RUN long


@dataclass
class Prop:
    name: str                      # Mailbox, Table, Chair_0..3, Grill (the USD prim name)
    kind: str                      # a key of PROPS
    position: Pt
    heading: Pt                    # unit vector the prop faces (a mailbox faces the road)
    finish: str | None = None      # a FINISHES key, else the kind's own colour


@dataclass
class Yard:
    lot: int
    zones: list[Zone]              # in ZONES order; absent zones are left out
    program: Program | None = None
    boundaries: list[Boundary] = field(default_factory=list)
    props: list[Prop] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)   # what the program wanted and the lot couldn't take, and why
    walk_line: list[Pt] = field(default_factory=list)   # front walk's centreline, front door landing → its end
    walk_end: str = ""             # where the walk ends: "sidewalk" | "drive" ("" with no walk)


def plan_yards(net: StreetNetwork, lots: list[Lot], placements: list[Placement], houses: list[House],
               edges: list[StreetEdge], ramps: list, params: LayoutParams) -> list[Yard]:
    """One Yard per lot, in lot order."""
    by_lot = {h.lot: h for h in houses}
    reserve = road_reserve(net, params.verge)
    pavement = road_surface(net)
    all_lots = _union([Polygon(l.polygon) for l in lots])
    programs = {lot.id: draw_program(params, lot, pl.style, edges[lot.road] if not lot.private_drive else None)
                for lot, pl in zip(lots, placements) if lot.id in by_lot}
    patios = pick_patios(params.seed, [(lot.id, pl.style, by_lot[lot.id].back_door.landing)
                                       for lot, pl in zip(lots, placements)
                                       if lot.id in programs and programs[lot.id].patio])
    walled = walled_reserve(net, edges, params.verge)
    sidewalk = sidewalks(net, edges, params.verge, pavement, all_lots)    # once, not per lot
    walked = sidewalk.buffer(FRONT_TOL)
    # A drive stops at the back of the curb, which runs on past it, lowered (curbs.py); on a
    # curbless lane it runs on to the asphalt.
    kerbed = _union([pavement, curb_band(net, edges, params.verge)])
    yards = [_yard(lot, pl, by_lot.get(lot.id), programs.get(lot.id), patios.get(lot.id), reserve, pavement, kerbed,
                   all_lots, walled, walked, params, sidewalk)
             for lot, pl in zip(lots, placements)]
    _share_lot_lines(lots, yards)
    _place_mailboxes(lots, placements, by_lot, yards, pavement, ramps, params)
    return yards


def sidewalks(net: StreetNetwork, edges: list[StreetEdge], verge: float, pavement, all_lots):
    """The verge's sidewalks, cut as ground.py cuts them (street_edge.verge_bands), before any drive
    crosses them: where a front walk may meet the street. Callers grow it by FRONT_TOL to meet
    the lot lines."""
    return _union([b.sidewalk for b in verge_bands(net, edges, verge, pavement, _union([pavement, all_lots]))])


def draw_program(params: LayoutParams, lot: Lot, style: str, edge: StreetEdge | None) -> Program:
    """The lot's yard program: yard style odds (layer 1), then the street (layer 2)."""
    r = stream(params.seed, f"yard:{lot.id}")
    ys = YARD_STYLES[style]
    frontage = _pick(r, ys.frontage)
    drive = _pick(r, ys.drive)
    back = _pick(r, ys.back_boundary)
    patio = r.random() < params.patio_share
    pool = r.random() < params.pool_share
    if lot.private_drive:
        frontage = "none"            # an estate's or flag lot's house stands far from any street
    walk = _pick(stream(params.seed, f"walk_surface:{lot.id}"), ys.walk_surface)   # own stream: the draws above keep their values
    return Program(style, frontage, drive, ys.walk_shape, walk, ys.bed_depth > 0, back, patio, pool)


@dataclass(frozen=True)
class PatioPick:
    shape: str                       # a PATIO_SHAPES key
    furniture: str                   # a PATIO_SETS key
    paving: str                      # a PAVINGS entry
    canopy: str | None               # a CANOPIES entry
    grill: bool
    finish: str                      # a FURNITURE_FINISHES entry


def pick_patios(seed: int, wanted: list[tuple[int, str, Pt]]) -> dict[int, PatioPick]:
    """(lot, house style, back door landing) in lot order → each lot's patio pick."""
    from .variety import Item, Spec, assign
    shapes, sets = list(PATIO_SHAPES), list(PATIO_SETS)
    specs = {
        "patio": Spec(variants=len(shapes) * len(sets), finishes=len(PAVINGS), yaw_jitter_deg=0.0,
                      repeat_radius=PATIO_REPEAT,
                      variant_weights={"": [PATIO_SHAPES[a] * PATIO_SETS[b] for a in shapes for b in sets]},
                      finish_weights=PAVING_WEIGHTS),
        "patio_furniture": Spec(variants=len(CANOPIES) * 2, finishes=len(FURNITURE_FINISHES), yaw_jitter_deg=0.0,
                                repeat_radius=PATIO_REPEAT),
    }
    lay = assign(seed, "patio", [Item(f"Lot_{lot:04d}/Patio", "patio", at, context=style)
                                 for lot, style, at in wanted], specs)
    kit = assign(seed, "patio_furniture", [Item(f"Lot_{lot:04d}/PatioFurniture", "patio_furniture", at, context=style)
                                           for lot, style, at in wanted], specs)
    return {lot: PatioPick(shapes[a.variant // len(sets)], sets[a.variant % len(sets)], PAVINGS[a.finish],
                           CANOPIES[b.variant // 2], b.variant % 2 == 1, FURNITURE_FINISHES[b.finish])
            for (lot, _, _), a, b in zip(wanted, lay, kit)}


def _pick(r, odds: dict[str, float]) -> str:
    """One draw, always consumed, so later draws don't shift when a table has one entry."""
    x = r.random() * sum(odds.values())
    for k, w in odds.items():   # dict order is the table's order: deterministic
        x -= w
        if x < 0:
            return k
    return next(reversed(odds))


def _yard(lot: Lot, pl: Placement, house: House | None, program: Program | None, pick: PatioPick | None,
          reserve, pavement, kerbed, all_lots, walled, walked, params: LayoutParams, sidewalk=None) -> Yard:
    """`kerbed`: the road surface and the curbs along it, where a drive (returns and all) stops."""
    land = Polygon(lot.polygon)
    wall = _street_wall(land, walled)
    if house is None:
        # A walled street's wall runs on across an empty lot.
        runs = _runs(wall)
        return Yard(lot.id, _zones({"Lawn": land}, {}),
                    boundaries=[Boundary("StreetWall", "stone_wall", runs)] if runs else [])
    house_area = built(house)
    # House Placement's drive surface stops at the lot line on street lots. The whole
    # centreline (road → lot line → garage), swept with round bends as estate drives are,
    # adds the apron across the verge with no wedge where it turns at the lot line. A drive
    # paves only its own lot and land no lot owns (never a neighbour's lot), and stops at the curb.
    swept = drive_swept(pl, params.drive_width)
    allowed = _union([land, _diff(swept, all_lots)])
    drive = _diff(_inter(_union([Polygon(pl.drive), swept]), allowed), pavement)
    mouth_reach = math.dist(pl.drive_line[0], pl.drive_line[1]) + params.drive_width
    verge = _union([land, _diff(swept.buffer(3 * RETURN_RADIUS), all_lots)])   # the returns flare onto verge no lot owns
    cross = LineString(pl.drive_line[:2]).intersection(pavement.boundary)
    cross = min(shapely.get_parts(cross), key=Point(pl.drive_line[1]).distance) if not cross.is_empty else None
    drive = _union([drive, returns(drive, pavement, verge, pl.drive_line[1], mouth_reach,
                                   (cross.x, cross.y) if cross is not None else None, params.drive_width)])
    drive = _diff(drive, kerbed)        # the returns are shaped on the road edge, then stop behind the curb
    walk, walk_line, walk_end = _walk(lot, pl, house, land, drive, reserve, walked, program.walk_shape, params.seed,
                                      sidewalk)
    walk = _diff(walk, house_area)
    ahead, behind = _split(house, pl)
    r = stream(params.seed, f"yard_fit:{lot.id}")   # sizes and spots: their own stream, so the program never shifts
    dropped: list[str] = []
    # Patio and pool stay PATIO_EDGE clear of whatever boundary the lot has along its lines.
    edge = PATIO_EDGE + max([BOUNDARIES[k].width + LOT_LINE_INSET for k in (program.frontage, program.back_boundary)
                             if k != "none"] + ([BOUNDARIES["stone_wall"].width + LOT_LINE_INSET] if not wall.is_empty else []),
                            default=0.0)
    patio = _patio(r, house, land, drive, walk, edge, pick) if pick is not None else None
    if program.patio and patio is None:
        dropped.append("patio: no room at the back door")
    shape = _pick(stream(params.seed, f"pool_shape:{lot.id}"), POOL_SHAPES)
    # The back boundary is laid out first and the pool sited clear of its whole body plus GATE.
    # `edge` only keeps the pool off the lot-line runs; the run closing the back yard beside the
    # house can lie anywhere behind it (lot 54, postwar seed 6 on calibrated lots: 0.9 m² overlap).
    # The street never faces a back-yard fence or hedge (Sam, Dec 6): on a corner or through lot
    # the back boundary stops short of the street line; the house side closes the yard.
    back = (_diff_line(_back_lines(land, house_area, house, pl, behind, program.back_boundary),
                       _frontage_reach(land, reserve, program.back_boundary))
            if program.back_boundary != "none" else LineString())
    back_body = back.buffer(BOUNDARIES[program.back_boundary].width / 2 + GATE) if not back.is_empty else Polygon()
    pool = _pool(r, house, pl, land, behind, drive, house_area, patio, edge, shape, back_body) if program.pool else None
    if program.pool and pool is None:
        dropped.append("pool: back yard too small")
    # Paved-area check (layer 3): the pool goes first, then the patio.
    for what in ("pool", "patio"):
        paved = _paved(land, house_area, drive, walk, patio, pool)
        if paved <= params.max_paved_share * land.area:
            break
        if what == "pool" and pool is not None:
            pool = None
            dropped.append(f"pool: paved share {paved / land.area:.0%} over {params.max_paved_share:.0%}")
        elif what == "patio" and patio is not None:
            patio = None
            dropped.append(f"patio: paved share {paved / land.area:.0%} over {params.max_paved_share:.0%}")
    patio_area = patio[0] if patio else Polygon()
    water, surround = (Polygon(pool[0]), _diff(Polygon(pool[1]), Polygon(pool[0]))) if pool else (Polygon(), Polygon())
    paving = _union([patio_area, water, surround])
    beds = _union([_beds(house, pl, program, YARD_STYLES[pl.style], land, params.seed),
                   _walk_strips(walk_line, pl, land, params.seed) if program.beds else Polygon()])
    beds = _diff(_diff(_diff(_diff(beds, drive), walk), paving), house_area)
    # Slivers go back to lawn: an opening by half the planting width removes strips too narrow to
    # plant (and narrow tails), then pieces shorter than BED_MIN_LENGTH go (Dec 7: tiny empty beds).
    h = BED_MIN_WIDTH / 2
    q = dict(quad_segs=BED_SEGMENTS)
    beds = _inter(beds.buffer(-h, **q).buffer(h, **q), beds)
    beds = _union([g for g in shapely.get_parts(beds) if isinstance(g, Polygon) and _long_side(g) >= BED_MIN_LENGTH])
    rest = _diff(_diff(_diff(_diff(_diff(land, house_area), drive), walk), beds), paving)
    shapes = {"Drive": drive, "Walk": walk, "Patio": patio_area, "PoolSurround": surround, "Pool": water,
              "Beds": beds, "FrontLawn": _inter(rest, ahead),
              "SideYard": _diff(_diff(rest, ahead), behind), "BackLawn": _inter(rest, behind)}
    surfaces = {"Drive": program.drive, "Walk": program.walk_surface, "Patio": pick.paving if pick else "pavers"}
    # Kept straight: round the house and door landing, where paving meets paving (a walk joining
    # the drive) or the lot line (where the walk reaches the street), and under patio furniture.
    seats = [Polygon(prop_box(q)) for q in patio[1]] if patio else []
    joins = [shapes[a].intersection(shapes[b]) for a in CREEP_PAVING for b in CREEP_PAVING if a < b]
    _creep(shapes, stream(params.seed, f"grass_creep:{lot.id}"), params.grass_creep, inside=land,
           keep_out=_union([g.buffer(CREEP_CLEAR) for g in (house_area, Point(house.front_door.landing), land.exterior, *joins)]
                           + [q.buffer(SEAT_CLEAR) for q in seats]))
    # Tiles square to what the paving is built against (Sam, Dec 6): a patio is laid out from its
    # back door, so its rows run along that wall; a pool and its surround are square to the house.
    door = house.back_door.facing
    headings = {"Patio": tile_heading((-door[1], door[0])), "PoolSurround": tile_heading((-pl.facing[1], pl.facing[0]))}
    yard = Yard(lot.id, _zones(shapes, surfaces, headings), program, dropped=dropped,
                walk_line=[(round(x, 4), round(y, 4)) for x, y in walk_line.coords], walk_end=walk_end)
    # Walls, fences and hedges stop short of everything built on the lot: drive, walk, patio and
    # the pool's fenced area (the house is outside the lines by construction).
    enclosure = Polygon(pool[2]).buffer(BOUNDARIES["pool_fence"].width / 2) if pool else Polygon()
    keep_clear = _union([drive, walk, patio_area, enclosure]).buffer(GATE)
    if program.frontage != "none":
        # Not along a walled street: its wall stands there.
        lines = _diff_line(_frontage_lines(land, reserve, behind, program.frontage),
                           _frontage_reach(land, walled, program.frontage))
        yard.boundaries.append(Boundary("Frontage", program.frontage,
                                        _runs(_clear_body(lines, keep_clear, BOUNDARIES[program.frontage].width / 2))))
    if not wall.is_empty:
        yard.boundaries.append(Boundary("StreetWall", "stone_wall",
                                        _runs(_clear_body(wall, keep_clear, BOUNDARIES["stone_wall"].width / 2))))
    if program.back_boundary != "none":
        yard.boundaries.append(Boundary("BackBoundary", program.back_boundary,
                                        _runs(_clear_body(back, keep_clear, BOUNDARIES[program.back_boundary].width / 2))))
    if pool:
        yard.boundaries.append(Boundary("PoolFence", "pool_fence", [pool[2]]))
        yard.props.append(pool[3])
    yard.boundaries = [b for b in yard.boundaries if b.lines]
    if patio:
        yard.props += patio[1]
    yard.props += _drive_props(stream(params.seed, f"yard_props:{lot.id}"), lot, pl, house, params, shapes,
                               yard.boundaries)
    yard.props += _back_props(stream(params.seed, f"back_props:{lot.id}"), land, pl, params, shapes.get("BackLawn"),
                              yard.boundaries, yard.props, _union([house_area, patio_area, enclosure]), reserve)
    return yard


def _drive_props(r, lot: Lot, pl: Placement, house: House, params: LayoutParams, shapes: dict,
                 boundaries: list[Boundary]) -> list[Prop]:
    """A lantern post beside the drive near the street, and a basketball hoop near the garage,
    on the lot's own lawn, clear of the drive, walk and boundaries; each where it fits."""
    want_lamp = r.random() < params.drive_lamp_share
    want_hoop = r.random() < params.hoop_share
    side0 = 1 if r.random() < 0.5 else -1
    lawn = _union([shapes[n] for n in ("FrontLawn", "SideYard", "BackLawn") if n in shapes])
    keep = _union([shapes[n] for n in ("Drive", "Walk") if n in shapes]
                  + [LineString(l).buffer(BOUNDARIES[b.kind].width / 2) for b in boundaries for l in b.lines])
    line = LineString(pl.drive_line)
    land = Polygon(lot.polygon)
    inside = line.intersection(land)
    if inside.is_empty or lawn.is_empty:
        return []
    start = line.project(Point(inside.coords[0]) if isinstance(inside, LineString) else Point(pl.drive_line[-1]))
    out = []
    for name, kind, want, at in (("LampPost", "lamp_post", want_lamp, start + LAMP_IN),
                                 ("Hoop", "hoop", want_hoop, line.length - HOOP_BACK)):
        if not want or not 0 < at < line.length:
            continue
        p0, p1 = line.interpolate(at), line.interpolate(min(at + 0.5, line.length))
        d = ((p1.x - p0.x), (p1.y - p0.y))
        n = (d[0] ** 2 + d[1] ** 2) ** 0.5 or 1.0
        t = (d[0] / n, d[1] / n)
        off = params.drive_width / 2 + PROP_CLEAR + PROPS[kind].size[1] / 2 + 0.2
        for side in (side0, -side0):
            nx, ny = -t[1] * side, t[0] * side
            q = (round(p0.x + nx * off, 4), round(p0.y + ny * off, 4))
            prop = Prop(name, kind, q, (round(-nx, 6), round(-ny, 6)))   # faces the drive
            box = Polygon(prop_box(prop))
            if box.difference(lawn).area <= GRID and box.distance(keep) >= PROP_CLEAR - GRID:
                out.append(prop)
                break
    return out


def _back_props(r, land: Polygon, pl: Placement, params: LayoutParams, lawn, boundaries: list[Boundary],
                props: list[Prop], built, reserve) -> list[Prop]:
    """A garden shed in a back corner of a large back lawn, door toward the house, and a play
    set where the back lawn has room: each square to the house, on the lawn, its clearances
    kept from the lot line and boundaries (SHED_EDGE, PLAY_EDGE), from `built` (house, patio,
    pool enclosure: SHED_CLEAR, PLAY_CLEAR), BACK_STREET from the road reserve (a through
    lot's back yard meets a second street: no shed on the sidewalk) and from the props already placed. A centre is
    taken from the lawn shrunk by the footprint's half-diagonal plus its clearances (any
    heading fits; a little conservative), then the footprint itself is checked."""
    want_shed = r.random() < params.shed_share
    want_play = r.random() < params.play_set_share
    if lawn is None or lawn.is_empty or not (want_shed or want_play):
        return []
    fenced = _union([LineString(l).buffer(BOUNDARIES[b.kind].width / 2) for b in boundaries for l in b.lines]
                    + [Polygon(prop_box(q)) for q in props])
    reserve = _inter(reserve, land.buffer(BACK_REACH))           # the map's whole reserve is large: only what's near
    heading = (round(pl.facing[0], 6), round(pl.facing[1], 6))    # door and front toward the house
    out: list[Prop] = []

    def region(kind: str, edge: float, clear: float):
        d, w, _ = PROPS[kind].size
        half = math.hypot(d, w) / 2
        taken = _union([fenced] + [Polygon(prop_box(q)).buffer(PLAY_EDGE) for q in out])
        return _diff(_diff(_diff(lawn.buffer(-(half + edge)), taken.buffer(half + edge)), built.buffer(half + clear)),
                     reserve.buffer(half + BACK_STREET))

    def fits(prop: Prop, edge: float, clear: float) -> bool:
        box = Polygon(prop_box(prop))
        return (box.difference(lawn).area <= GRID and box.distance(fenced) >= edge - GRID
                and box.distance(built) >= clear - GRID and land.exterior.distance(box) >= edge - GRID
                and box.distance(reserve) >= BACK_STREET - GRID)

    if want_shed and lawn.area >= SHED_MIN_LAWN:
        ok = region("shed", SHED_EDGE, SHED_CLEAR)
        # Back corners: the lot's corners on the lawn, farthest from the house first; one of the two farthest.
        corners = sorted({(round(x, 4), round(y, 4)) for x, y in land.exterior.coords[:-1]
                          if lawn.distance(Point(x, y)) < SHED_EDGE and reserve.distance(Point(x, y)) >= BACK_STREET},
                         key=lambda c: (-built.distance(Point(c)), c))[:2]
        if not ok.is_empty and corners:
            corner = Point(corners[0] if len(corners) == 1 or r.random() < 0.5 else corners[1])
            # Exact footprints on a grid round the corner, nearest first (the region is a disc's
            # worth conservative, up to ~1.7 m off the lot line); else the region's nearest point.
            d, w, _ = PROPS["shed"].size
            (hx, hy), steps = heading, [i * SHED_STEP for i in range(int(SHED_REACH / SHED_STEP) + 1)]
            near = sorted(((a + d / 2 + SHED_EDGE) * su, (b + w / 2 + SHED_EDGE) * sv)
                          for a in steps for b in steps for su in (1, -1) for sv in (1, -1))
            near.sort(key=lambda ab: math.hypot(*ab))
            q = nearest_points(ok, corner)[0]
            spots = [(corner.x + a * hx - b * hy, corner.y + a * hy + b * hx) for a, b in near] + [(q.x, q.y)]
            for x, y in spots:
                shed = Prop("Shed", "shed", (round(x, 4), round(y, 4)), heading)
                if fits(shed, SHED_EDGE, SHED_CLEAR):
                    out.append(shed)
                    break
    if want_play:
        ok = region("play_set", PLAY_EDGE, PLAY_CLEAR)
        if not ok.is_empty:
            q = nearest_points(ok, lawn.centroid)[0]
            play = Prop("PlaySet", "play_set", (round(q.x, 4), round(q.y, 4)), heading)
            if fits(play, PLAY_EDGE, PLAY_CLEAR) and all(Polygon(prop_box(play)).distance(Polygon(prop_box(o))) >= PLAY_EDGE - GRID
                                                         for o in out):
                out.append(play)
    return out


def _paved(land: Polygon, house_area, drive, walk, patio, pool) -> float:
    """Built and paved area on the lot: house, drive (its part on the lot), walk, patio, pool + surround."""
    extra = [patio[0]] if patio else []
    extra += [Polygon(pool[1])] if pool else []
    return _inter(_union([house_area, drive, walk, *extra]), land).area


def _patio(r, house: House, land: Polygon, drive, walk, edge: float, pick: PatioPick):
    """The lot's patio off the back door's landing, in the picked shape (rect, L, wrap round the
    back wall, a round terrace, or stepping stones to a small round patio), at the drawn size or
    smaller (FIT_SCALES), `edge` in from the lot line and off the house, drive and walk; a plain
    rectangle when the picked shape doesn't fit. Returns (geometry, props) or None."""
    door = house.back_door
    f = Frame(door.center, (-door.facing[0], -door.facing[1]))   # b runs out from the wall
    w0, d0 = r.uniform(*PATIO_SIZE[0]), r.uniform(*PATIO_SIZE[1])
    shift = r.uniform(-1.0, 1.0)          # where along the patio the door falls (-1 .. 1 = end to end)
    left = r.random() < 0.5               # which way an L turns
    wall = _wall_span(f, built(house))
    # The patio's back edge lies on the house wall: obstacles are tested with overlap_area, which
    # ignores slivers along a shared edge (a snapped overlay leaves ~0.5 mm there).
    inner = land.buffer(-edge, join_style="mitre")
    blocked = _union([built(house), drive, walk])
    for shape in (pick.shape, "rect") if pick.shape != "rect" else ("rect",):
        for k in FIT_SCALES:
            geom, seat = _patio_shape(f, shape, w0 * k, d0 * k, shift, left, wall)
            if geom.difference(inner).area <= GRID and overlap_area(geom, blocked) == 0:
                return geom, _furniture(f, geom, seat, pick, built(house))
    return None


def _wall_span(f: Frame, house_area) -> tuple[float, float]:
    """Where the back wall through the door runs, along it (a from the door)."""
    a_s = [f.coords(q)[0] for g in shapely.get_parts(house_area) for q in g.exterior.coords
           if abs(f.coords(q)[1]) < 0.05]
    return (min(a_s), max(a_s)) if len(a_s) >= 2 else (-1.0, 1.0)


def _patio_shape(f: Frame, shape: str, w: float, d: float, shift: float, left: bool, wall):
    """The patio's outline in the door frame (a along the wall, b out from it), and the part
    furniture goes on. Every shape touches the door's landing at (0, 0)."""
    s = shift * max(w / 2 - 0.6, 0.0)     # the door stays at least 0.6 m in from either end
    if shape == "L":
        strip = f.rect(s - w / 2, s + w / 2, 0.0, 0.55 * d)
        leg = f.rect(s - w / 2, s, 0.0, d) if left else f.rect(s, s + w / 2, 0.0, d)
        geom = strip.union(leg)
        return geom, geom
    if shape == "wrap":
        a0, a1 = max(wall[0], -WRAP_MAX / 2), min(wall[1], WRAP_MAX / 2)
        geom = f.rect(min(a0, -0.6), max(a1, 0.6), 0.0, min(d, 3.2))
        return geom, geom
    if shape == "round":
        rad = 0.6 * max(w, d)
        disc = Point(f.pt(s / 2, 0.35 * rad)).buffer(rad, quad_segs=8)
        geom = disc.intersection(f.rect(-FAR, FAR, 0.0, FAR))
        return geom, geom
    if shape == "stepping":
        pads, b = [], 0.0
        while b + STEP_PAD < d:
            pads.append(f.rect(-STEP_PAD / 2, STEP_PAD / 2, b, b + STEP_PAD))
            b += STEP_PAD + STEP_GAP
        end = Point(f.pt(0.0, b + STEP_END)).buffer(STEP_END, quad_segs=8)
        return shapely.union_all([*pads, end]), end
    geom = f.rect(s - w / 2, s + w / 2, 0.0, d)
    return geom, geom


def _furniture(f: Frame, patio, seat, pick: PatioPick, house_area) -> list[Prop]:
    """The picked set round the seat's middle (the point furthest inside it), an umbrella over a
    table, and the grill where it fits furthest from the table; each piece only if it fits on the
    patio clear of the others, so a small patio loses chairs first."""
    from shapely.ops import polylabel
    body = max(shapely.get_parts(seat), key=lambda g: g.area)
    c = polylabel(body, tolerance=0.05)
    ca, cb = f.coords((c.x, c.y))
    fin = pick.finish
    out_ = f.v

    def piece(name, kind, da, db, face=None):
        p = f.pt(ca + da, cb + db)
        if face is None:   # face the middle
            n = math.hypot(da, db) or 1.0
            face = (-(da * f.u[0] + db * f.v[0]) / n, -(da * f.u[1] + db * f.v[1]) / n)
        return Prop(name, kind, p, face, fin)

    gap = FURNITURE_GAP
    chair = PROPS["chair"].size[0]
    wanted, table = [], None
    if pick.furniture == "dining4":
        table = "table"
        reach = (PROPS["table"].size[0] + chair) / 2 + gap
        wanted = [piece("Table", "table", 0, 0, out_)] + [
            piece(f"Chair_{i}", "chair", da, db) for i, (da, db) in
            enumerate(((-reach, 0.0), (reach, 0.0), (0.0, -reach), (0.0, reach)))]
    elif pick.furniture == "dining6":
        table = "table_long"
        td, tw, _ = PROPS["table_long"].size        # depth along b, width along a
        side, end = (td + chair) / 2 + gap, (tw + chair) / 2 + gap
        spots = [(-0.5, -side), (0.5, -side), (-0.5, side), (0.5, side), (-end, 0.0), (end, 0.0)]
        wanted = [piece("Table", "table_long", 0, 0, out_)] + [
            piece(f"Chair_{i}", "chair", da, db) for i, (da, db) in enumerate(spots)]
    elif pick.furniture == "bistro":
        table = "bistro_table"
        reach = (PROPS["bistro_table"].size[0] + chair) / 2 + gap
        wanted = [piece("Table", "bistro_table", 0, 0, out_),
                  piece("Chair_0", "chair", -reach, 0.0), piece("Chair_1", "chair", reach, 0.0)]
    elif pick.furniture == "lounge":
        lw = PROPS["lounger"].size[1]
        st = PROPS["side_table"].size[1]
        off = (lw + st) / 2 + gap
        wanted = [piece("Lounger_0", "lounger", -off, 0.0, out_), piece("SideTable", "side_table", 0.0, 0.0, out_),
                  piece("Lounger_1", "lounger", off, 0.0, out_)]
    placed, taken = [], Polygon()
    for p in wanted:
        p = _rounded(p)
        box = Polygon(prop_box(p))
        if box.difference(patio).area <= SEAT_OVERHANG and overlap_area(box, taken) == 0:
            placed.append(p)
            taken = taken.union(box)
    if table and pick.canopy and any(p.name == "Table" for p in placed):
        canopy = _rounded(Prop("UmbrellaCanopy", "umbrella_canopy", f.pt(ca, cb), out_, pick.canopy))
        if Polygon(prop_box(canopy)).distance(house_area) >= gap:   # clear of the wall it hangs beside
            placed += [_rounded(Prop("UmbrellaPole", "umbrella_pole", f.pt(ca, cb), out_)), canopy]
    if pick.grill:
        gd, gw, _ = PROPS["grill"].size
        room = patio.buffer(-(max(gd, gw) / 2 + gap))
        spots = [q for g in shapely.get_parts(room) if isinstance(g, Polygon) for q in g.exterior.coords]
        spots.sort(key=lambda q: (-round(math.dist(q, (c.x, c.y)), 3), q))
        for q in spots:
            n = math.dist(q, (c.x, c.y)) or 1.0
            g = _rounded(Prop("Grill", "grill", q, ((c.x - q[0]) / n, (c.y - q[1]) / n)))
            box = Polygon(prop_box(g))
            if box.difference(patio).area <= SEAT_OVERHANG and overlap_area(box, taken) == 0:
                placed.append(g)
                break
    return placed


def _rounded(p: Prop) -> Prop:
    return dataclasses.replace(p, position=(round(p.position[0], 4), round(p.position[1], 4)),
                               heading=(round(p.heading[0], 6), round(p.heading[1], 6)))


def _pool(r, house: House, pl: Placement, land: Polygon, behind, drive, house_area, patio, edge: float,
          shape: str = "rect", avoid=None):
    """A pool square to the house, behind it: the spot nearest the house and the lot's middle
    where the water, its surround and the safety fence all fit in the back yard, PATIO_EDGE in from
    the lot line, POOL_CLEAR from the house and patio, and off `avoid` (the back boundary's body
    plus GATE). Returns (water, water + surround, fence
    line, gate) or None. The fence runs all round from one side of the gate to the other: an
    open line, so it raises to one closed solid (a ring would need a seam), and the gate leaf
    hangs in the gap, facing the house."""
    f = Frame(pl.origin, pl.facing)
    length, width = r.uniform(*POOL_SIZE[0]), r.uniform(*POOL_SIZE[1])
    out = POOL_SURROUND + POOL_FENCE_GAP
    blocked = _union([house_area.buffer(POOL_CLEAR), drive.buffer(POOL_CLEAR)]
                     + ([patio[0].buffer(POOL_CLEAR)] if patio else [])
                     + ([avoid] if avoid is not None and not avoid.is_empty else []))
    room = _diff(_inter(land.buffer(-edge, join_style="mitre"), behind), blocked)
    if room.is_empty:
        return None
    lo_a, lo_b, hi_a, hi_b = f.local(room).bounds
    a_mid = f.coords((land.centroid.x, land.centroid.y))[0]
    spots = [(a, b) for b in _steps(lo_b + width / 2 + out, hi_b - width / 2 - out)
             for a in _steps(lo_a + length / 2 + out, hi_a - length / 2 - out)]
    spots.sort(key=lambda ab: (round(ab[1] - lo_b, 3), round(abs(ab[0] - a_mid), 3)))
    for a, b in spots:
        fence = f.rect(a - length / 2 - out, a + length / 2 + out, b - width / 2 - out, b + width / 2 + out)
        if fence.difference(room).area <= GRID:
            if shape == "freeform":
                water = _kidney(f, a, b, length, width)
                deck = water.buffer(POOL_SURROUND, quad_segs=8)
            else:
                water = f.rect(a - length / 2, a + length / 2, b - width / 2, b + width / 2)
                deck = f.rect(a - length / 2 - POOL_SURROUND, a + length / 2 + POOL_SURROUND,
                              b - width / 2 - POOL_SURROUND, b + width / 2 + POOL_SURROUND)
            a0, a1 = a - length / 2 - out, a + length / 2 + out
            b0, b1 = b - width / 2 - out, b + width / 2 + out
            line = [f.pt(a + POOL_GATE / 2, b0), f.pt(a1, b0), f.pt(a1, b1), f.pt(a0, b1), f.pt(a0, b0),
                    f.pt(a - POOL_GATE / 2, b0)]
            gate = Prop("PoolGate", "pool_gate", tuple(round(c, 4) for c in f.pt(a, b0)),
                        (round(f.facing[0], 6), round(f.facing[1], 6)))
            return _ccw(water), _ccw(deck), [tuple(round(c, 4) for c in q) for q in line], gate
    return None


def _kidney(f: Frame, a: float, b: float, length: float, width: float) -> Polygon:
    """A free-form (kidney) pool inside the length x width rectangle centred on (a, b): a big
    round end, a smaller one, and a bite out of the far side."""
    r1, r2 = width / 2, 0.4 * width
    ends = [Point(f.pt(a - length / 2 + r1, b)).buffer(r1, quad_segs=8),
            Point(f.pt(a + length / 2 - r2, b + (r1 - r2))).buffer(r2, quad_segs=8)]
    body = shapely.union_all(ends).convex_hull
    bite = Point(f.pt(a + 0.1 * length, b + width / 2 + 0.2 * width)).buffer(0.35 * width, quad_segs=8)
    return body.difference(bite).simplify(0.01)


def _steps(lo: float, hi: float) -> list[float]:
    if hi < lo:
        return []
    n = int((hi - lo) / POOL_STEP)
    return [lo + i * POOL_STEP for i in range(n + 1)]


@dataclass
class Solid:
    """Something standing on the yard, as Houdini builds it: flat outlines raised `height`."""
    name: str                      # a Boundary's or Prop's name
    kind: str                      # a BOUNDARIES or PROPS key
    label: str
    height: float
    color: RGB
    outlines: list[list[Pt]]       # counter-clockwise
    base: float = 0.0              # metres above the ground the solid starts


def solids(yard: Yard, modelled: frozenset[str] = frozenset()) -> list[Solid]:
    """The yard's boundaries and props as outlines to raise: each boundary run widened to its
    width with square ends and mitred corners; a mailbox as a box facing the road. Props and
    boundaries whose kind is in `modelled` are left out: real geometry stands there instead
    (prop_models, boundary_geometry)."""
    out = []
    for b in yard.boundaries:
        if b.kind in modelled:
            continue
        k = BOUNDARIES[b.kind]
        pieces = []
        for line in b.lines:
            body = LineString(line).buffer(k.width / 2, cap_style="flat", join_style="mitre")
            # A closed line (the pool fence) buffers to a ring with a hole; outlines carry no holes,
            # so cut through it, or the hole would be filled in.
            pieces += [_ccw(g) for g in shapely.get_parts(without_holes(body)) if isinstance(g, Polygon) and g.area >= MIN_PIECE]
        out.append(Solid(b.name, b.kind, k.label, k.height, k.color, pieces))
    for p in yard.props:
        if p.kind in modelled:
            continue
        k = PROPS[p.kind]
        surface, color = (p.finish, FINISHES[p.finish][1]) if p.finish else (p.kind, k.color)
        out.append(Solid(p.name, surface, k.label, k.size[2], color, [prop_box(p)], k.base))
    return out


def prop_box(p: Prop) -> list[Pt]:
    """The prop's footprint: a box `size` deep along its heading and wide across it."""
    (x, y), (hx, hy) = p.position, p.heading
    d, w, _ = PROPS[p.kind].size
    if PROPS[p.kind].disc:
        return _ccw(Point(x, y).buffer(d / 2, quad_segs=4))
    sx, sy = -hy * w / 2, hx * w / 2       # half-width across the heading
    fx, fy = hx * d / 2, hy * d / 2        # half-depth along it
    return _ccw(Polygon([(x - fx - sx, y - fy - sy), (x + fx - sx, y + fy - sy),
                         (x + fx + sx, y + fy + sy), (x - fx + sx, y - fy + sy)]))


def _split(house: House, pl: Placement) -> tuple[Polygon, Polygon]:
    """Front and back of the house, from its own parts (an L, a projecting gable or a porch moves
    the line): ahead = everything in front of the front-most wall line, plus everything straight
    in front of any part; behind = everything behind the back-most wall line, plus everything
    straight behind any part, unless it is already ahead. What lies beside the house is neither:
    the side yards. A detached garage takes no part, so the land between house and garage stays
    back yard."""
    f = Frame(pl.origin, pl.facing)
    parts = [Polygon(p.footprint) for p in house.parts]
    bs = [f.coords(q)[1] for p in house.parts for q in p.footprint]
    fwd = (pl.facing[0] * FAR, pl.facing[1] * FAR)

    def swept(sign: float):   # each part (a convex box) swept towards the street (+1) or away (-1)
        return [shapely.convex_hull(shapely.union(g, shapely.affinity.translate(g, sign * fwd[0], sign * fwd[1])))
                for g in parts]

    ahead = _union([f.rect(-FAR, FAR, -FAR, min(bs)), *swept(1.0)])
    behind = _diff(_union([f.rect(-FAR, FAR, max(bs), FAR), *swept(-1.0)]), ahead)
    return ahead, behind


def _beds(house: House, pl: Placement, program: Program, ys: YardStyle, land: Polygon, seed: int = 0):
    """Foundation beds along the front walls (and back walls where the style plants them), door
    openings left to the walk; ranch beds reach only bed_reach either side of the door. Each house
    draws a depth in BED_DEPTH (scaled by its style's bed_depth); the bed is a strip of most of that
    depth with gentle seeded swells along the wall, bulges at the front corners and beside the
    steps, all closed then opened by BED_SMOOTH of the depth so the lawn edge is one smooth curve."""
    if not program.beds:
        return Polygon()
    r = stream(seed, f"beds:{pl.lot}")
    depth = r.uniform(*BED_DEPTH) * min(1.0, ys.bed_depth / BED_DEPTH[0])
    sides = ("front", "back") if ys.back_beds else ("front",)
    door = Point(house.front_door.center)
    q = dict(quad_segs=BED_SEGMENTS)
    corners = MultiPoint(house.footprint)
    parts = []
    for w in house_walls(house, pl):
        if w.side not in sides:
            continue
        line = LineString([w.a, w.b])
        if w.side == "front" and ys.bed_reach is not None:
            # A line clip: _inter keeps only polygons, and with it every ranch bed came out empty (Dec 7).
            line = line.intersection(door.buffer(ys.bed_reach + house.front_door.width / 2))
            if line.is_empty or line.length < GRID or line.geom_type != "LineString":
                continue
        parts.append(line.buffer(0.75 * depth, cap_style="flat"))
        wave = r.uniform(*BED_WAVE)
        at = r.uniform(0, wave)
        while at < line.length:                                  # gentle swells along the wall
            parts.append(line.interpolate(at).buffer(depth * r.uniform(*BED_WAVE_DEPTH), **q))
            at += wave
        if w.side == "front":
            if ys.bed_reach is None:                             # bulges at the house's front corners
                for end in (Point(line.coords[0]), Point(line.coords[-1])):
                    if corners.distance(end) < 1e-3:             # not a door's edge, not the garage
                        parts.append(end.buffer(depth + r.uniform(*BED_SWELL), **q))
            if line.distance(door) < house.front_door.width / 2 + 0.1:   # and either side of the steps
                along = line.project(door)
                for sign in (-1, 1):
                    d = along + sign * (house.front_door.width / 2 + BED_STOOP_AT)
                    if 0 <= d <= line.length:
                        parts.append(line.interpolate(d).buffer(depth * 0.75 + BED_STOOP_SWELL, **q))
    shape = _union(parts)
    k = BED_SMOOTH * depth
    shape = shape.buffer(k, **q).buffer(-2 * k, **q).buffer(k, **q)
    return _diff(_inter(shape, land), built(house))


def _walk_strips(walk_line, pl: Placement, land: Polygon, seed: int = 0):
    """On WALK_STRIP_SHARE of houses (by style), a planting strip WALK_STRIP wide along one or
    both sides of the front walk (Dec 7, Sam: plants only along the house)."""
    r = stream(seed, f"beds:walk:{pl.lot}")
    if len(walk_line.coords) < 2 or r.random() >= WALK_STRIP_SHARE.get(pl.style, 0.0):
        return Polygon()
    w = r.uniform(*WALK_STRIP)
    reach = WALK_WIDTH / 2 + w
    sides = (-1, 1) if r.random() < WALK_STRIP_BOTH else (r.choice((-1, 1)),)
    strips = [walk_line.buffer(sign * reach, single_sided=True, cap_style="flat", quad_segs=BED_SEGMENTS) for sign in sides]
    return _inter(_union(strips), land)


def _long_side(g: Polygon) -> float:
    """The longer side of a polygon's minimum-area bounding rectangle (lots._long_axis: shapely
    2.1's minimum_rotated_rectangle warns even on a clean box)."""
    _, _, u0, u1, _, _ = _long_axis(g)
    return u1 - u0


def _frontage_lines(land: Polygon, reserve, behind: Polygon, kind: str):
    """The street lot lines in front of the back wall line, moved in so the boundary stands
    inside the lot."""
    inner = land.buffer(-(BOUNDARIES[kind].width / 2 + LOT_LINE_INSET), join_style="mitre")
    if inner.is_empty:
        return LineString()
    return _diff_line(_rings(inner).intersection(_frontage_reach(land, reserve, kind)), behind)


def walled_reserve(net: StreetNetwork, edges: list[StreetEdge], verge: float):
    """The road reserve of the streets whose lots share a stone frontage wall (StreetEdge.stone_wall),
    a cul-de-sac bulb at a walled street's end included."""
    walled = [rd for rd in net.roads if edges[rd.id].stone_wall]
    parts = [LineString(rd.points).buffer(rd.width / 2 + verge) for rd in walled]
    parts += [Point(b).buffer(net.bulb_radius + verge) for b in net.bulbs
              if any(Point(b).distance(Point(rd.points[-1])) <= net.bulb_radius for rd in walled)]
    return _union(parts) if parts else Polygon()


def _street_wall(land: Polygon, walled) -> LineString:
    """The stone wall along the lot's lines on walled streets: STONE_WALL's half width plus the
    inset inside them, run out to the side lot lines (no return), so neighbours' walls meet end to
    end and a walled street reads as one wall, not one per house (Sam, Dec 6)."""
    if walled.is_empty:
        return LineString()
    d = BOUNDARIES["stone_wall"].width / 2 + LOT_LINE_INSET
    street = land.exterior.intersection(walled.buffer(FRONT_TOL))
    out = []
    for g in _parts(street):
        if g.length < MIN_RUN:
            continue
        for side in (d, -d):
            o = g.offset_curve(side, join_style="mitre")
            if isinstance(o, LineString) and not o.is_empty and land.contains(o.interpolate(0.5, normalized=True)):
                break
        else:
            continue
        # Run each end on past the corner, then keep the stretch on the lot: it ends on the side lines.
        c = list(o.coords)
        def past(a, b):
            l = ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
            return (b[0] + (b[0] - a[0]) / l * 2 * d, b[1] + (b[1] - a[1]) / l * 2 * d)
        run = LineString([past(c[1], c[0]), *c, past(c[-2], c[-1])])
        mid = o.interpolate(0.5, normalized=True)
        on_lot = [p for p in _parts(run.intersection(land)) if p.distance(mid) < GRID]
        out += on_lot
    return shapely.union_all(out) if out else LineString()


def _frontage_reach(land: Polygon, reserve, kind: str):
    """Where a frontage boundary of `kind` may stand: within its inset of the lot's street lines,
    so it turns a short return onto a side lot line at each end and no further."""
    street = land.exterior.intersection(reserve.buffer(FRONT_TOL))
    return street.buffer(BOUNDARIES[kind].width / 2 + LOT_LINE_INSET + FRONT_TOL)


def _back_lines(land: Polygon, house_area, house: House, pl: Placement, behind: Polygon, kind: str):
    """Round the back yard: the lot lines behind the back wall line, plus a run along that line
    from each side of the house out to the side lot line, so the back yard is closed."""
    inset = BOUNDARIES[kind].width / 2 + LOT_LINE_INSET
    inner = land.buffer(-inset, join_style="mitre")
    if inner.is_empty:
        return LineString()
    ring = _rings(inner).intersection(behind)
    f = Frame(pl.origin, pl.facing)
    b_back = max(f.coords(q)[1] for p in house.parts for q in p.footprint)
    across = LineString([f.pt(-FAR, b_back + inset), f.pt(FAR, b_back + inset)]).intersection(inner)
    # Only beside the house, never behind it: cut the house's whole width (every part, plus the
    # inset). Cutting the house buffered by `inset` left the stretch behind the back wall lying
    # exactly on the cut's edge, where rounding kept it (a hedge between the back door and patio).
    a_s = [f.coords(q)[0] for p in house.parts for q in p.footprint]
    across = _diff_line(across, f.rect(min(a_s) - inset, max(a_s) + inset, -FAR, FAR))
    # Only the stretches that touch the house: a run that doesn't reach the house closes nothing.
    near_house = house_area.buffer(inset + 2 * BOUNDARIES[kind].width + GRID)
    closing = [g for g in _parts(across) if g.intersects(near_house)]
    return shapely.line_merge(shapely.union_all([ring, *closing]))


def _rings(poly):
    return shapely.union_all([LineString(g.exterior.coords) for g in shapely.get_parts(poly)
                              if isinstance(g, Polygon)])


def _parts(geom) -> list[LineString]:
    return [g for g in shapely.get_parts(shapely.line_merge(geom) if not geom.is_empty
                                         and geom.geom_type == "MultiLineString" else geom)
            if isinstance(g, LineString) and not g.is_empty]


def _diff_line(lines, area):
    return lines.difference(area) if not lines.is_empty else lines


def _clear_body(lines, keep_clear, half: float):
    """`lines` cut so a boundary's body (`half` each side of the centreline), not only its
    centreline, stays out of `keep_clear`. The centreline cut is exact where a run crosses
    something square-on (its flat end stops at the edge); where a run passes alongside, within
    `half`, the body would still reach in, so those stretches are cut too."""
    lines = _diff_line(lines, keep_clear)
    if lines.is_empty:
        return lines
    reach = lines.buffer(half, cap_style="flat").intersection(keep_clear)
    hits = [g for g in shapely.get_parts(reach) if isinstance(g, Polygon) and g.area > GRID * GRID]
    return _diff_line(lines, _union([g.buffer(half) for g in hits])) if hits else lines


def _runs(lines) -> list[list[Pt]]:
    """Merged centrelines at least MIN_RUN long, in a stable order."""
    if lines.is_empty:
        return []
    merged = shapely.line_merge(shapely.union_all(_parts(lines))) if not isinstance(lines, LineString) else lines
    runs = [g for g in _parts(merged) if g.length >= MIN_RUN]
    runs.sort(key=lambda g: (round(g.coords[0][0], 3), round(g.coords[0][1], 3)))
    return [_run_points(g.coords) for g in runs]


def _run_points(coords) -> list[Pt]:
    """A polyline's points rounded to 0.1 mm, a point that rounds onto the one before dropped: a
    segment shorter than the rounding (an offset curve's mitre leaves some of a few micrometres)
    would become zero length, and a swept boundary has no direction along it (NaN normals)."""
    out: list[Pt] = []
    for x, y in coords:
        q = (round(x, 4), round(y, 4))
        if not out or q != out[-1]:
            out.append(q)
    return out


def _share_lot_lines(lots: list[Lot], yards: list[Yard]) -> None:
    """A side or rear lot line two back yards share is fenced once, by the lower lot id: the
    higher lot drops its run along that line (layer 3)."""
    lands = [Polygon(l.polygon) for l in lots]
    enclosed = {y.lot: b for y in yards for b in y.boundaries if b.name == "BackBoundary"}
    if not enclosed:
        return
    tree = shapely.STRtree(lands)
    for i, (lot, yard) in enumerate(zip(lots, yards)):
        mine = enclosed.get(lot.id)
        if mine is None:
            continue
        reach = 2 * (BOUNDARIES[mine.kind].width + LOT_LINE_INSET) + 0.5
        shared = [lands[j].buffer(reach) for j in tree.query(lands[i].buffer(reach))
                  if j != i and lots[j].id < lot.id and lots[j].id in enclosed]
        if not shared:
            continue
        kept = _runs(_diff_line(MultiLineString(mine.lines), _union(shared)))
        mine.lines = kept
    for y in yards:
        y.boundaries = [b for b in y.boundaries if b.lines]


def _place_mailboxes(lots: list[Lot], placements: list[Placement], houses: dict, yards: list[Yard],
                     pavement, ramps: list, params: LayoutParams) -> None:
    """Once every drive is known: each street lot's mailbox on the grass strip beside its drive,
    exactly MAILBOX_FROM_CURB from the road edge, facing the road. The front door's side of the
    drive is tried first, then the other side, then each a little further out; the first spot clear
    of every drive and curb ramp (grade.ramp_sites) wins. Round a cul-de-sac bulb drives fan in
    close together and don't cross the verge square, so spots are measured from the real road edge."""
    drives = _union([Polygon(p) for y in yards for z in y.zones if z.name == "Drive" for p in z.polygons]
                    + [Polygon(r.polygon) for r in ramps])
    for lot, pl, yard in zip(lots, placements, yards):
        house = houses.get(lot.id)
        if house is None or lot.private_drive:
            continue
        finish = _pick(stream(params.seed, f"mailbox:{lot.id}"), MAILBOX_FINISH)
        for spot in _mailbox_spots(pl, house, pavement, params, finish):
            if drives.distance(Point(spot.position)) >= MAILBOX_CLEAR:
                yard.props.append(spot)
                break


def _mailbox_spots(pl: Placement, house: House, pavement, params: LayoutParams, finish: str = "mailbox"):
    road, lot_line = pl.drive_line[0], pl.drive_line[1]
    seg = LineString([lot_line, road])
    d = ((road[0] - lot_line[0]) / seg.length, (road[1] - lot_line[1]) / seg.length)
    hits = [g for g in shapely.get_parts(seg.intersection(pavement.boundary)) if isinstance(g, Point)]
    edge = min(hits, key=Point(lot_line).distance) if hits else Point(road)   # where the drive meets the road
    side = (-d[1], d[0])
    door = house.front_door.landing
    if (door[0] - lot_line[0]) * side[0] + (door[1] - lot_line[1]) * side[1] < 0:
        side = (-side[0], -side[1])
    for beside in MAILBOX_BESIDE:
        for sgn in (1, -1):
            off = sgn * (params.drive_width / 2 + beside)
            c = Point(edge.x - d[0] * MAILBOX_FROM_CURB + side[0] * off,
                      edge.y - d[1] * MAILBOX_FROM_CURB + side[1] * off)
            # Out from the nearest road edge point (away from the road even if the guess is on it).
            n = nearest_points(pavement.boundary, c)[0]
            away = (c.x - n.x, c.y - n.y)
            if pavement.contains(c):
                away = (-away[0], -away[1])
            length = (away[0] ** 2 + away[1] ** 2) ** 0.5
            u = (away[0] / length, away[1] / length) if length > GRID else (-d[0], -d[1])
            q = (round(n.x + u[0] * MAILBOX_FROM_CURB, 4), round(n.y + u[1] * MAILBOX_FROM_CURB, 4))
            yield Prop("Mailbox", finish, q, (round(-u[0], 6), round(-u[1], 6)))


def _walk(lot: Lot, pl: Placement, house: House, land: Polygon, drive, reserve, walked,
          shape: str = "straight", seed: int = 0, sidewalk=None) -> tuple[Polygon, LineString, str]:
    """Path from the front door's landing to where visitors arrive, clipped to the lot: the
    sidewalk where the street has one along the lot line in front of the house (`walked`: the
    verge's sidewalks), else the drive, never the verge grass of a street without one (62% of
    walks ended there before Dec 6: _frontage took every street lot line as a way in). A stoop
    at the door, then square out from it SQUARE_RUN metres and a rounded turn (or, where the yard
    style asks, a curve) to the end, drifting a little and varying a little in width (_square_walk,
    _walk_body); straight from the door where no square walk fits (seeds 1-7: none). The seed
    picks the run, drift and width per lot. Every candidate also stays off the house beyond the door: a path drawn across it was cut in
    two by the house (21 walks in 36 plans, 163 clipped; Dec 6), leaving a stray piece past it.
    Returns the walk, its centreline from the landing to where it ends (what walkers follow), and
    which it ends at: "sidewalk" or "drive"."""
    door = Point(house.front_door.landing)
    house_area = built(house)
    at_door = door.buffer(WALK_WIDTH)          # where the walk meets the landing, against the wall

    def off_house(body) -> bool:
        return overlap_area(body.difference(at_door), house_area) == 0
    if lot.private_drive:
        # The drive up to the forecourt; its last leg runs to the garage door along the house.
        # Nearest first, then along its stretch on the lot (a private drive also crosses other
        # land), so a walk that would cross the house meets it further on.
        line = LineString(pl.drive_line[:-1])
        targets = [nearest_points(line, door)[0]] + _along(line.intersection(land), door)
    else:
        # The nearest point on a sidewalk-fronted stretch that a straight walk reaches without
        # leaving the lot (pie lots aren't convex); failing that, the walk joins the driveway.
        # Sorted by distance from the door, stable over the stretches' order: deterministic on a
        # corner lot that fronts two sidewalks.
        # Only points on the sidewalk itself (within WALK_MEETS): a frontage chord on a curved
        # street stands up to FRONT_TOL off the sidewalk mid-chord, and a walk ending there left
        # a strip of grass before the sidewalk (seed 7 lot 30: 0.13 m; Dec 7).
        targets = []
        for front in _frontage(land, reserve, _split(house, pl)[0], walked):
            n = max(int(front.length / WALK_SAMPLE), 1)
            targets += [p for p in (front.interpolate(k / n, normalized=True) for k in range(n + 1))
                        if sidewalk is None or sidewalk.distance(p) <= WALK_MEETS]
        targets.sort(key=door.distance)
        # Failing that, the drive: nearest first, then along its edge on the lot, as a private
        # drive's walk does (the nearest point can sit against the house, by the garage).
        targets.append(nearest_points(drive, door)[0])
        targets += _along(drive.boundary.intersection(land), door)
    inside = land.buffer(GRID)
    facing = house.front_door.facing
    r = stream(seed, f"walk:{lot.id}")
    run = r.uniform(*SQUARE_RUN)
    wave = (r.uniform(*WOBBLE_WAVE), r.uniform(0, 2 * math.pi))
    line = None
    for end in targets:
        # Square off the door, then turned (or curved, by the yard style) to the end; inside the lot
        # all the way, apart from where it meets the (possibly slanted) lot line. Like the straight
        # walk it may meet the drive before its end: it stops there (the drive is the way in).
        cand = _square_walk(door, facing, end, run, shape == "curved", wave)
        if cand is None:
            continue
        body = _walk_body(LineString(cand.coords[:-1])).difference(end.buffer(WALK_WIDTH))   # less the run-on
        if inside.contains(body) and off_house(body):
            line = cand
            break
    if line is None:
        # No square walk fits (a short yard, or a target beside the door): straight from the door
        # to the first target clear of the house, else round a corner of the house.
        for end in targets:
            body = LineString([door, end]).buffer(WALK_WIDTH / 2, cap_style="flat").difference(end.buffer(WALK_WIDTH))
            if inside.contains(body) and off_house(body):
                line = _path(door, end)
                break
        else:
            # Shortest way round a corner of the house (mainline seed 8, lot 13: door 10 m from the
            # drive, behind it).
            line = _round_house(door, house.front_door.facing, targets, house_area, inside, off_house)
            if line is None:
                line = _path(door, targets[0])      # nothing fits: the checks will say so
    stoop = _stoop(door, facing)
    path = _diff(_inter(_union([_walk_body(line, r), stoop]), land), drive)
    # Keep the stretch from the door; past a crossing driveway the drive is the way in.
    pieces = [g for g in shapely.get_parts(path) if isinstance(g, Polygon)]
    if not pieces:
        return Polygon(), LineString(), ""
    walk = min(pieces, key=door.distance)
    # The centreline over that stretch: from the landing to where the walk stops.
    kept = [g for g in shapely.get_parts(shapely.line_merge(line.intersection(walk.buffer(GRID))))
            if isinstance(g, LineString)]
    centre = min(kept, key=door.distance) if kept else LineString()
    ends_at_drive = not centre.is_empty and Point(centre.coords[-1]).distance(drive) <= WALK_WIDTH / 2 + 10 * GRID
    return walk, centre, "drive" if ends_at_drive else "sidewalk"


def _along(lines, door: Point) -> list[Point]:
    """Points every WALK_SAMPLE along the line parts of `lines`, nearest the door first."""
    parts = [g for g in shapely.get_parts(lines) if isinstance(g, LineString)]
    return sorted((g.interpolate(k / n, normalized=True) for g in parts
                   for n in [max(int(g.length / WALK_SAMPLE), 1)] for k in range(n + 1)), key=door.distance)


def _round_house(door: Point, facing, targets, house_area, inside, off_house):
    """The shortest walk that steps straight out from the door, then turns, rounding at most one
    corner of the house, to a target, on the lot and off the house; None if there is none. The step
    and the corners sit CLEAR (3/4 of a walk width) off the walls, so the walk's inner edge clears
    them: a line from the door itself to a point just off its own wall would run along that wall.
    Runs on past the target like _path."""
    clear = 0.75 * WALK_WIDTH
    out = Point(door.x + facing[0] * clear, door.y + facing[1] * clear)
    corners = [Point(c) for g in shapely.get_parts(house_area.buffer(clear, join_style="mitre"))
               if isinstance(g, Polygon) for c in g.exterior.coords[:-1]]
    width = dict(distance=WALK_WIDTH / 2, cap_style="flat", join_style="round")
    best = None
    for via in [[out]] + [[out, c] for c in corners]:
        for end in targets:
            pts = [door, *via, end]
            length = LineString(pts).length
            if best is not None and length >= best[0]:
                continue
            body = LineString(pts).buffer(**width).difference(end.buffer(WALK_WIDTH))
            if inside.contains(body) and off_house(body):
                best = (length, pts)
    if best is None:
        return None
    pts = best[1]
    (ax, ay), (bx, by) = pts[-2].coords[0], pts[-1].coords[0]
    d = max(((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5, 1e-9)
    past = (bx + (bx - ax) / d * WALK_WIDTH, by + (by - ay) / d * WALK_WIDTH)
    return LineString([*pts[:-1], past])


def _path(door: Point, end: Point) -> LineString:
    """The centreline from the door, run on past the end so clipping leaves the walk flush with a
    slanted lot line (_walk_body makes it WALK_WIDTH wide)."""
    d = door.distance(end)
    ux, uy = (end.x - door.x) / d, (end.y - door.y) / d
    return LineString([door, (end.x + ux * WALK_WIDTH, end.y + uy * WALK_WIDTH)])


def _walk_body(line: LineString, r=None) -> Polygon:
    """The walk's paving: WALK_WIDTH about its centreline; with a stream `r`, its width varying by
    up to WIDTH_JITTER either side, slowly along it (pieces a metre or two long, blended)."""
    if r is None or line.length < 2.0:
        return line.buffer(WALK_WIDTH / 2, cap_style="flat", join_style="round")
    n = max(int(line.length / 1.5), 1)
    parts = []
    for k in range(n):
        piece = shapely.ops.substring(line, k / n * line.length, (k + 1) / n * line.length)
        half = WALK_WIDTH / 2 + r.uniform(-WIDTH_JITTER, WIDTH_JITTER)
        parts.append(piece.buffer(half, cap_style="round", join_style="round"))
    body = _union(parts)
    ends = line.buffer(WALK_WIDTH, cap_style="flat")          # flat at both ends, as before
    return body.intersection(ends)


def _stoop(door: Point, facing) -> Polygon:
    """The paved landing at the front door: STOOP across, out from the wall along `facing`."""
    w, d = STOOP
    fx, fy = facing
    sx, sy = -fy * w / 2, fx * w / 2
    return Polygon([(door.x - sx, door.y - sy), (door.x + sx, door.y + sy),
                    (door.x + sx + fx * d, door.y + sy + fy * d), (door.x - sx + fx * d, door.y - sy + fy * d)])


def _square_walk(door: Point, facing, end: Point, run: float, curved: bool, wave) -> LineString | None:
    """Door -> `run` metres straight out along `facing` -> the end: a rounded turn (TURN_RADIUS),
    or with `curved` a quadratic curve leaving the run along its line; then a gentle drift either
    side (WOBBLE, its wavelength and phase `wave`), none on the square run. Run on past the end
    like _path. The run is at least SQUARE_RUN[0], and the end lies ahead of the turn's corner, so
    the turn is at most 90 degrees; None for an end nearer the wall (beside the door: a walk that
    turned back there ran along the wall into the house, mainline-4 lot 31; the drive is then
    met further along). The turn is a quadratic rounding of the corner TURN_RADIUS past the run,
    so the run itself stays straight."""
    fx, fy = facing
    along = (end.x - door.x) * fx + (end.y - door.y) * fy
    if along < SQUARE_RUN[0] + TURN_RADIUS:
        return None          # beside or behind the door: the turn would double back along the wall
    run = max(SQUARE_RUN[0], min(run, along - TURN_RADIUS))
    out = (door.x + fx * run, door.y + fy * run)               # the square run ends here; the turn starts here
    if curved:
        lead = max(0.5 * (along - run), TURN_RADIUS)          # the curve leaves the run along its line
        tail = qbez(out, (out[0] + fx * lead, out[1] + fy * lead), (end.x, end.y), 16)
    else:
        corner = (out[0] + fx * TURN_RADIUS, out[1] + fy * TURN_RADIUS)
        dx, dy = end.x - corner[0], end.y - corner[1]
        dl = max(math.hypot(dx, dy), 1e-9)
        if dl > TURN_RADIUS:
            tail = qbez(out, corner, (corner[0] + dx / dl * TURN_RADIUS, corner[1] + dy / dl * TURN_RADIUS), 6) + [(end.x, end.y)]
        else:
            tail = [out, (end.x, end.y)]
    pts = [(door.x, door.y)] + [p for p in tail if math.dist(p, (door.x, door.y)) > 1e-6]
    pts = _drift(pts, run, wave)
    (ax, ay), (bx, by) = pts[-2], pts[-1]
    d = max(math.hypot(bx - ax, by - ay), 1e-9)
    return LineString(pts + [(bx + (bx - ax) / d * WALK_WIDTH, by + (by - ay) / d * WALK_WIDTH)])


def _drift(pts: list[Pt], start: float, wave) -> list[Pt]:
    """`pts` resampled (every half metre, keeping its vertices) and moved sideways by WOBBLE * sin, eased in from 0 at
    `start` metres (the square run stays square) and out to 0 at the end (the end stays put)."""
    line = LineString(pts)
    L = line.length
    lam, phase = wave
    out = []
    n = max(int(L / 0.5), 2)
    # Every half metre, plus the line's own vertices and the run's end, so the turn keeps its shape
    # and the run stays exactly straight.
    at = sorted({round(k / n * L, 6) for k in range(n + 1)} | {round(line.project(Point(q)), 6) for q in pts}
                | {round(min(start, L), 6)})
    for s in at:
        p = line.interpolate(s)
        q = line.interpolate(min(s + 0.05, L)) if s < L else line.interpolate(L)
        o = line.interpolate(max(s - 0.05, 0))
        tx, ty = q.x - o.x, q.y - o.y
        tl = math.hypot(tx, ty) or 1.0
        ease = min(max((s - start) / 2.0, 0.0), 1.0) * min(max((L - s) / 2.0, 0.0), 1.0)
        off = WOBBLE * ease * math.sin(2 * math.pi * s / lam + phase)
        out.append((p.x - ty / tl * off, p.y + tx / tl * off))
    return out


def _frontage(land: Polygon, reserve, ahead: Polygon, walked) -> list[LineString]:
    """The stretches of street lot line in front of the house with a sidewalk (`walked`, grown by
    FRONT_TOL) directly outside
    (a corner lot may front two), longest first, each less WALK_WIDTH at both ends so a walk
    clears the side lines and its whole width meets the sidewalk. Empty where no sidewalk runs."""
    front = land.exterior.intersection(reserve.buffer(FRONT_TOL)).intersection(ahead).intersection(walked)
    lines = sorted((g for g in shapely.get_parts(shapely.line_merge(front)) if isinstance(g, LineString)),
                   key=lambda g: -g.length)
    return [shapely.ops.substring(g, WALK_WIDTH, g.length - WALK_WIDTH) for g in lines if g.length > 2 * WALK_WIDTH]


# Grass creep: where a lawn meets paving, blades lie over the edge, so the line between them is
# never ruler-straight. The lawn takes a strip of the paving whose reach varies along the edge.
# Reach stays within about a mowing height (lawns are cut 2.5-3.5 in, ~6-9 cm): blades lying flat
# reach no further than they are tall. Edgers cut ~2 in deep along walks and drives, so an edged
# lawn still shows this ragged overhang rather than a clean line.
CREEP_LAWNS = ("FrontLawn", "SideYard", "BackLawn")
CREEP_PAVING = ("Drive", "Walk", "Patio")       # not the pool surround: it must stay 1.2 m all round
CREEP_STEP = 0.03                       # metres between samples along the edge (half the smallest clump)
CREEP_SIMPLIFY = 0.005                  # metres: the sampled edge is simplified to this (see _creep_strip)
# Overhang is ragged at the scale of blade clumps (~5-25 cm) with occasional longer swells, so
# the reach is value noise whose octaves are dominated by the short scales: (spacing m, weight).
CREEP_OCTAVES = ((0.06, 0.40), (0.15, 0.30), (0.5, 0.18), (2.0, 0.12))
JUNCTION_CLEAR = 0.1                    # metres a strip keeps from any third zone (see _creep)
# Creep never changes how many pieces a zone is in, and never pinches a walk or drive narrower than
# it can be walked or driven (nominal 1.2 m walk, 2.5-3 m drive: half of each). Measured Dec 6: with
# creep on, 17% of walks and 19% of drives came out in several pieces; the counts flipped under
# millimetre input changes (921 lots on 36 plans after the 5 mm simplification).
CREEP_NECK = {"Walk": 0.6, "Drive": 1.25}   # metres: narrowest a creep may leave the paving
CREEP_CLEAR = 0.5                       # metres kept straight round the house and the front door landing
# Placement allows half the overhang the check does, so later millimetre edits of the patio's
# outline (grass creep) can't tip a piece placed at the limit over it.
SEAT_OVERHANG = GRID / 2
SEAT_CLEAR = 0.1                        # metres of paving kept round patio furniture (some sits flush at the edge)


def creep_reach(r, n: int, step: float, max_reach: float) -> list[float]:
    """Reach (metres, 0..max_reach) at n samples `step` apart: seeded 1D value noise (random
    values at each octave's spacing, smoothstep between), centred so about a fifth of the edge
    has no overhang (a freshly edged stretch)."""
    import numpy as np
    s = np.arange(n) * step
    w = np.zeros(n)
    for spacing, weight in CREEP_OCTAVES:
        knots = np.array([r.uniform(-1.0, 1.0) for _ in range(int(s[-1] / spacing) + 2)])
        x = s / spacing
        i0 = x.astype(int)
        t = x - i0
        t = t * t * (3 - 2 * t)
        w += weight * (knots[i0] * (1 - t) + knots[i0 + 1] * t)
    return [float(v) for v in max_reach * np.clip(0.55 + 1.3 * w, 0.0, 1.0)]


def _creep_strip(line: LineString, pave, r, max_reach: float):
    """The region between `line` (an edge of the paving), backed off into the lawn, and a copy of
    it pushed into the paving by the reach at each sample: two points per sample, so cheap at
    any edge length. The caller clips it to the paving."""
    import numpy as np
    n = max(2, int(line.length / CREEP_STEP) + 1)
    reach = np.array(creep_reach(r, n, line.length / (n - 1), max_reach))
    xy = shapely.get_coordinates(shapely.line_interpolate_point(line, np.linspace(0.0, line.length, n)))
    t = xy[np.minimum(np.arange(n) + 1, n - 1)] - xy[np.maximum(np.arange(n) - 1, 0)]
    nrm = np.stack([-t[:, 1], t[:, 0]], axis=1) / np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-9)[:, None]
    # point each normal into the paving
    probe = xy + 0.02 * nrm
    nrm[~shapely.contains_xy(pave, probe[:, 0], probe[:, 1])] *= -1
    out = xy + nrm * reach[:, None]
    # The inner side runs back into the lawn, so clipping to the paving gives the strip the paving's
    # exact edge (chords between samples would leave hairline crumbs where the edge bends).
    back = xy - nrm * CREEP_STEP
    # Samples every CREEP_STEP give smooth stretches far more vertices than the wave needs, and every
    # later overlay, the ground, trees and the checks paid for them (creep made seed 7's zones 15x
    # the vertices). Douglas-Peucker to CREEP_SIMPLIFY keeps every bend of the smallest clump.
    out, back = (shapely.get_coordinates(LineString(side).simplify(CREEP_SIMPLIFY, preserve_topology=False))
                 for side in (out, back))
    # Where the edge bends tighter than the offsets, the two sides cross and the ring folds over
    # itself. buffer(0) "repairs" a folded ring by dropping the lobe wound the other way, and its
    # unions then fail ("Ring edge missing", postwar seed 1 with curb returns). make_valid keeps
    # every face the ring encloses; their union is the swept strip.
    return _union(shapely.get_parts(shapely.make_valid(Polygon(np.concatenate([back, out[::-1]])))))


def _creep(shapes: dict, r, max_reach: float, inside=None, keep_out=None) -> None:
    """Moves a seeded, wavy strip of each paving zone into the lawn zone beside it (in place),
    only `inside` (the lot) and away from `keep_out`. The zones still tile the lot exactly:
    each strip leaves one zone as it joins the other, so no two meshes overlap."""
    if max_reach <= 0:
        return
    for lawn_name in CREEP_LAWNS:
        for pave_name in CREEP_PAVING:
            lawn, pave = shapes[lawn_name], shapes[pave_name]
            if lawn.is_empty or pave.is_empty:
                continue
            edge = lawn.boundary.intersection(pave.buffer(1e-3))
            shapely.prepare(pave)                  # many point-in-paving tests below
            strips = [_creep_strip(line, pave, r, max_reach) for line in _parts(edge) if line.length >= 2 * CREEP_STEP]
            if not strips:
                continue
            strip = _inter(_union(strips), pave)
            if strip.is_empty:                     # every strip fell outside the paving: nothing creeps
                continue
            # Clear of every other zone: the overlays below re-node the lawn and the paving, so a
            # strip reaching a corner where a third zone meets them would move that shared corner
            # (seed 8, mainline: two lawn vertices 4 mm apart at a bed's corner merged, and the
            # bed/lawn edge drifted 2 mm along 6 m). Creep only ever changes the lawn/paving edge.
            # Only clearance overlapping the strip matters, so each buffered boundary is cut to the
            # strip's box (grown by JUNCTION_CLEAR, keeping the cut well off the strip) before the
            # gridded union: whole boundaries, wavy from earlier creep, made a union of thousands of
            # vertices around a strip covering ~2% of its box (5.5 s of seed 7's yards). Cut after
            # buffering, not before: buffer simplifies its input line (1% of the distance), and a
            # cut line simplifies differently, moving the clearance by up to a millimetre.
            near = shapely.box(*strip.bounds).buffer(JUNCTION_CLEAR, join_style="mitre").bounds
            others = [g for o in shapes if o not in (lawn_name, pave_name) and not shapes[o].is_empty
                      for g in [shapely.clip_by_rect(shapes[o].boundary.buffer(JUNCTION_CLEAR), *near)]
                      if not g.is_empty]
            if others:
                # Built on the GRID like every overlay input here: a plain union_all left it off-grid,
                # and the gridded difference threw ("side location conflict", older seed 9).
                strip = _diff(strip, _union(others))
            if inside is not None:
                strip = _inter(strip, inside)
            if keep_out is not None:
                strip = _diff(strip, keep_out)
            # only pieces that join the lawn and are big enough to be drawn (an islanded crumb
            # would be dropped as an overlay crumb, leaving a gap)
            touch = lawn.buffer(1e-3)
            strip = _union([g for g in shapely.get_parts(strip) if g.area >= MIN_PIECE and g.intersects(touch)])
            if strip.is_empty:
                continue
            # A strip that cuts a crumb off the paving (next to a seat, in a narrow neck) gives that
            # stretch back, so the crumb stays joined to its paving; any left go to the lawn, since
            # overlay crumbs are dropped, not drawn.
            had = [g for g in shapely.get_parts(pave) if g.area < MIN_PIECE]   # crumbs from before: not ours
            new = lambda geom: [g for g in shapely.get_parts(geom) if g.area < MIN_PIECE
                                and not any(g.intersects(h) for h in had)]
            crumbs = new(_diff(pave, strip))
            if crumbs:
                strip = _diff(strip, _union([g.buffer(2 * max_reach) for g in crumbs]))
            strip = _same_pieces(pave, lawn, strip, CREEP_NECK.get(pave_name, 0.0))
            if strip.is_empty:
                continue
            pave = _diff(pave, strip)
            crumbs = new(pave)
            shapes[pave_name] = _diff(pave, _union(crumbs)) if crumbs else pave
            shapes[lawn_name] = _union([lawn, strip, *crumbs])


def _count(geom) -> tuple[int, int]:
    """(pieces, holes) of `geom`. Crumbs count: one cut off is drawn as a gap."""
    parts = [g for g in shapely.get_parts(geom) if g.area > 0]
    return len(parts), sum(len(g.interiors) for g in parts if isinstance(g, Polygon))


def _same_pieces(pave, lawn, strip, neck: float):
    """The part of `strip` that moves from `pave` to `lawn` without changing how many pieces or
    holes either has (a strip touching the lawn at a point would leave a hole in the paving), nor (neck > 0) how many pieces of the paving are at least `neck` wide (a pinch below it
    splits the paving eroded by neck/2), and leaving paving already narrower than `neck` as it is.
    All of it if that holds, else its pieces one at a time,
    largest first, each kept if it holds with those kept before."""
    core = lambda g: _count(g.buffer(-neck / 2))[0] if neck else 0
    if neck:
        # Where the paving is already narrower than the neck, creep leaves it be: the paving opened
        # by the neck (lots._open: mitred, so rectangular paving keeps its corners). Not the bare
        # buffers: on a creep-waved edge the erosion leaves thin teeth, and GEOS returns their
        # mitred dilation as overlapping shells (one nested in another); _open's gridded union of
        # the parts is the dilation. The bare result made the difference below raise "side
        # location conflict" (mainline seed 70, older seed 45, at 580 x 406 m).
        wide = _open(pave, neck)
        # Opened on the GRID: where `wide` runs along the paving's edge a plain difference left
        # sub-millimetre slivers there (230 on mainline 1). Their buffer below trimmed 1 mm off
        # strips right where they join the lawn, so the topology test rejected them (a fifth of
        # creep lost) and the mitre divided by zero (shapely warnings).
        narrow = _open(_diff(pave, wide))
        if not narrow.is_empty:
            strip = _diff(strip, narrow.buffer(GRID, join_style="mitre"))
            if strip.is_empty:
                return strip
    want = (_count(pave), _count(lawn), core(pave))
    holds = lambda s: (_count(_diff(pave, s)), _count(_union([lawn, s])), core(_diff(pave, s))) == want
    if holds(strip):
        return strip
    kept = []
    for g in sorted(shapely.get_parts(strip), key=lambda g: (-round(g.area, 6), g.centroid.x, g.centroid.y)):
        if holds(_union([*kept, g])):
            kept.append(g)
    return _union(kept) if kept else Polygon()


def tile_heading(direction: Pt) -> float:
    """Degrees from world X of a line along `direction`, folded to [0, 180): tile rows run along it."""
    return round(math.degrees(math.atan2(direction[1], direction[0])) % 180.0, 4)


def _give_crumbs(shapes: dict) -> dict:
    """`shapes` with every crumb (a piece under MIN_PIECE, too small to draw) given to the zone it
    shares the longest edge with, so the zones still tile the lot. Opening the beds rounds each
    bed corner off; where the corner sits against the walk or drive, the lawn left there is an
    isolated crumb (~0.02 m²), and dropping it left a hole in the ground (infill seed 6, Dec 8:
    30.9 m² over 1,694 crumbs). Ties go to the zone first in `shapes`. A crumb that touches no
    other zone (only the house or the lot line) is the only ground dropped; check_yards reports it."""
    crumbs, solid = [], {}
    for name, geom in shapes.items():
        parts = [g for g in shapely.get_parts(geom) if isinstance(g, Polygon) and g.area > 0]
        crumbs += [(name, g) for g in parts if g.area < MIN_PIECE]
        solid[name] = _union([g for g in parts if g.area >= MIN_PIECE])
    if not crumbs:
        return shapes
    given = {name: [] for name in shapes}
    order = list(shapes)
    for name, g in crumbs:
        edge = g.exterior.buffer(GRID)
        # measured unsnapped: the gridded _inter collapses a 1 mm band to nothing (mainline seed 9, lot 11)
        shared = sorted(((shapely.intersection(edge, solid[o]).area, -order.index(o), o) for o in order
                         if o != name and not solid[o].is_empty and solid[o].intersects(edge)), reverse=True)
        # Only a zone the crumb joins: one it meets within the grid but not along a shared edge
        # would hold it as a separate piece (a drive "in 2 pieces", mainline seed 1). Joined: the
        # union's piece holding the crumb is a drawable one. Judged there, not by counting pieces:
        # the gridded union can re-snap a 1 mm cell elsewhere into a piece of its own (mainline 9).
        # (The piece that overlaps the crumb most: a point inside it can land on an edge the grid moved.)
        joins = lambda o: max(shapely.get_parts(_union([solid[o], *given[o], g])),
                              key=lambda q: shapely.intersection(q, g).area).area >= MIN_PIECE
        best = next((o for a, _, o in shared if a > 0 and joins(o)), None)
        if best is not None:
            given[best].append(g)
    return {name: _union([solid[name], *given[name]]) if given[name] else solid[name] for name in shapes}


def _zones(shapes: dict, surfaces: dict[str, str], headings: dict[str, float] | None = None) -> list[Zone]:
    out = []
    shapes = _give_crumbs(shapes)
    for name, geom in shapes.items():
        # A zone can enclose another (lawn round a bed): cut through each hole, since a USD mesh
        # from SOP polygons has none, and dropping the hole would lay one zone over the other.
        # _give_crumbs already dropped the crumbs no zone could take (check_yards reports them):
        # every piece left is ground, however small, a given crumb or a piece a hole cut makes
        # (infill seed 6: dropping those left 0.13 m² in 15 holes).
        pieces = [g for g in without_holes(geom) if g.area > 0]
        if pieces:
            kind = surfaces.get(name, ZONES[name])
            out.append(Zone(name, kind, SURFACES[kind], [_ccw(g) for g in pieces], (headings or {}).get(name, 0.0)))
    return out


def _check_walls_and_backs(lot: Lot, yard: Yard, land: Polygon, shapes: dict, reserve, walled) -> list[str]:
    """Sam, Dec 6: the street never faces a back-yard boundary; stone walls stand only along walled
    streets, as one wall per street broken only at the gates (walled None: those two not checked)."""
    problems = []
    want = _street_wall(land, walled) if walled is not None else None
    for b in yard.boundaries:
        lines = shapely.union_all([LineString(l) for l in b.lines])
        if b.name == "BackBoundary":
            along = lines.intersection(_frontage_reach(land, reserve, b.kind).buffer(-10 * GRID)).length
            if along > 10 * GRID:
                problems.append(f"lot {lot.id}: {along:.2f} m of the back boundary runs along the street")
        if b.kind == "stone_wall" and b.name != "StreetWall":
            problems.append(f"lot {lot.id}: a stone wall stands as its {b.name}, not as a street wall")
        if b.name == "StreetWall" and want is not None:
            off = lines.difference(want.buffer(10 * GRID)).length
            if off > 10 * GRID:
                problems.append(f"lot {lot.id}: {off:.2f} m of street wall stands off a walled street")
    if want is not None:
        if not want.is_empty:
            half = BOUNDARIES["stone_wall"].width / 2
            gates = _union([shapes[n] for n in ("Drive", "Walk", "Patio", "PoolSurround", "Pool") if n in shapes])
            built_ = shapely.union_all([LineString(l) for b in yard.boundaries if b.name == "StreetWall" for l in b.lines])
            gap = want.difference(gates.buffer(GATE + 2 * half + 10 * GRID)).difference(built_.buffer(10 * GRID))
            gaps = [g for g in _parts(gap) if g.length >= MIN_RUN]
            if gaps:
                problems.append(f"lot {lot.id}: the street wall has {len(gaps)} gap(s) away from a gate, "
                                f"longest {max(g.length for g in gaps):.2f} m")
    return problems


def check_yards(net: StreetNetwork, lots: list[Lot], houses: list[House], yards: list[Yard],
                params: LayoutParams, edges: list[StreetEdge] | None = None) -> list[str]:
    """Problems that must fail the build."""
    if [y.lot for y in yards] != [l.id for l in lots]:
        return ["yards don't match the lots one to one"]
    problems = []
    reserve = road_reserve(net, params.verge)
    pavement = road_surface(net)
    walled = walled_reserve(net, edges, params.verge) if edges is not None else None   # None: not checked
    lots_all = _union([Polygon(l.polygon) for l in lots])
    walked = (sidewalks(net, edges, params.verge, pavement, lots_all).buffer(FRONT_TOL)
              if edges is not None else None)                                        # None: not checked
    by_lot = {h.lot: h for h in houses}
    drives_all = _union([Polygon(p) for y in yards for z in y.zones if z.name == "Drive" for p in z.polygons])
    for lot, yard in zip(lots, yards):
        land = Polygon(lot.polygon)
        house = by_lot.get(lot.id)
        house_area = built(house) if house else Polygon()
        shapes = {}
        for z in yard.zones:
            pieces = [Polygon(p) for p in z.polygons]
            if any(not g.is_valid or g.interiors for g in pieces):
                problems.append(f"lot {lot.id}: {z.name} has an invalid piece or a hole")
            shapes[z.name] = shapely.union_all(pieces)
        names = list(shapes)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if overlap_area(shapes[a], shapes[b]) > 0:
                    problems.append(f"lot {lot.id}: {a} and {b} overlap")
            if overlap_area(shapes[a], house_area) > 0:
                problems.append(f"lot {lot.id}: {a} runs under the house")
            if overlap_area(shapes[a], pavement) > 0:
                problems.append(f"lot {lot.id}: {a} is on the road")
            elif a != "Drive" and overlap_area(shapes[a], reserve) > 0:
                problems.append(f"lot {lot.id}: {a} is on the road reserve")
        covered = sum(_inter(s, land).area for s in shapes.values()) + _inter(house_area, land).area
        if abs(covered - land.area) > TILE_TOL:
            problems.append(f"lot {lot.id}: zones and house cover {covered:.1f} m² of a {land.area:.1f} m² lot")
        # The total above hides many small holes (each dropped crumb ~0.02 m²; Dec 8, infill seed 6
        # lost 0.1 m² a lot): the land no zone or the house covers, past overlay residue, is a gap.
        hole = _open(_diff(_diff(land, _union(shapes.values())), house_area))
        if not hole.is_empty:
            c = hole.representative_point()
            problems.append(f"lot {lot.id}: {hole.area:.3f} m² of the lot has no zone, near ({c.x:.1f}, {c.y:.1f})")
        problems += _check_dressing(lot, yard, land, house_area, shapes, pavement, reserve, drives_all)
        problems += _check_walls_and_backs(lot, yard, land, shapes, reserve, walled)
        if house is None:
            continue
        paved = _inter(_union([house_area, *[shapes[n] for n in ("Drive", "Walk", "Patio", "PoolSurround", "Pool")
                                             if n in shapes]]), land).area
        if paved > params.max_paved_share * land.area + TILE_TOL and ("Patio" in shapes or "Pool" in shapes):
            problems.append(f"lot {lot.id}: paved {paved / land.area:.0%} of the lot, over {params.max_paved_share:.0%}, "
                            "with a patio or pool left in")
        # One walk and one drive, as drawn: a walk drawn across the house and cut out of it (Dec 6),
        # or creep cutting a crumb off, left several. On the grid, so the polygons _zones cuts a
        # zone with holes into join up again.
        for name in ("Walk", "Drive"):
            n = len(shapely.get_parts(shapely.union_all([Polygon(q) for z in yard.zones if z.name == name
                                                         for q in z.polygons], grid_size=GRID)))
            if n > 1:
                problems.append(f"lot {lot.id}: the {name.lower()} is in {n} pieces, not one")
        # A drive stops at the back of the curb (CURB_WIDTH from the road), or at the road on a curbless lane.
        if "Drive" in shapes and shapes["Drive"].distance(pavement) > CURB_WIDTH + 10 * GRID:
            problems.append(f"lot {lot.id}: the drive stops {shapes['Drive'].distance(pavement):.2f} m short of the road")
        if "Walk" not in shapes:
            problems.append(f"lot {lot.id}: no front walk")
            continue
        walk, door = shapes["Walk"], Point(house.front_door.landing)
        if walk.distance(door) > 10 * GRID:
            problems.append(f"lot {lot.id}: the walk doesn't start at the front door")
        meets_drive = "Drive" in shapes and walk.distance(shapes["Drive"]) <= 10 * GRID
        if lot.private_drive:
            if not meets_drive:
                problems.append(f"lot {lot.id}: the walk doesn't reach the drive")
            continue
        # Otherwise the walk meets the street lot line (at least half its width: where the lot
        # line bends near the street, one corner follows the bend), or it joins the driveway.
        end = walk.boundary.intersection(land.exterior.buffer(10 * GRID))
        at_street = end.intersection(reserve.buffer(FRONT_TOL))
        if not (at_street.length >= WALK_WIDTH / 2 or meets_drive):
            problems.append(f"lot {lot.id}: the walk doesn't reach the street or the drive")
        elif walked is not None and not meets_drive and at_street.intersection(walked).length < WALK_WIDTH / 2:
            # A walk to the street meets a sidewalk, never the verge grass of a street without one.
            problems.append(f"lot {lot.id}: the walk ends on verge grass, not a sidewalk or the drive")
    return problems


def _check_dressing(lot: Lot, yard: Yard, land: Polygon, house_area, shapes: dict, pavement, reserve,
                    drives_all) -> list[str]:
    """Boundaries stand inside the lot, off the house, and leave the drive and walk open; the
    mailbox stands on the verge, off the road and every drive."""
    problems = []
    open_ways = _union([shapes[n] for n in ("Drive", "Walk") if n in shapes])
    # Built in the back yard: patio, pool and surround, and the whole area the pool fence closes.
    fence = next((b for b in yard.boundaries if b.name == "PoolFence"), None)
    built_ = _union([shapes[n] for n in ("Patio", "PoolSurround", "Pool") if n in shapes]
                    + ([Polygon(fence.lines[0]).buffer(BOUNDARIES["pool_fence"].width / 2)] if fence else []))
    for b in yard.boundaries:
        half = BOUNDARIES[b.kind].width / 2
        body = _union([LineString(l).buffer(half, cap_style="flat") for l in b.lines])
        if _diff(body, land).area > 0.01 * body.area + GRID:
            problems.append(f"lot {lot.id}: {b.name} ({b.kind}) leaves the lot")
        if overlap_area(body, house_area) > 0:
            problems.append(f"lot {lot.id}: {b.name} ({b.kind}) runs into the house")
        if overlap_area(body, open_ways) > 0:
            problems.append(f"lot {lot.id}: {b.name} ({b.kind}) blocks the drive or walk")
        if b.name != "PoolFence" and overlap_area(body, built_) > 0:
            problems.append(f"lot {lot.id}: {b.name} ({b.kind}) runs through the patio or pool")
        if any(LineString(l).length < MIN_RUN - GRID for l in b.lines):
            problems.append(f"lot {lot.id}: {b.name} has a run shorter than {MIN_RUN} m")
    for p in yard.props:
        q = Point(p.position)
        if PROPS[p.kind].label == "mailbox":
            if not reserve.contains(q) or pavement.distance(q) < CURB_WIDTH or drives_all.distance(q) < MAILBOX_CLEAR - GRID:
                problems.append(f"lot {lot.id}: the mailbox isn't on the verge clear of the road and drives")
        elif p.kind in DRIVE_PROPS:
            lawn = _union([shapes[n] for n in ("FrontLawn", "SideYard", "BackLawn") if n in shapes])
            box = Polygon(prop_box(p))
            if box.difference(lawn).area > GRID or overlap_area(box, open_ways) > 0:
                problems.append(f"lot {lot.id}: {p.name} isn't on the lawn clear of the drive and walk")
        elif p.kind in BACK_PROPS:
            edge, clear = BACK_PROPS[p.kind]
            box = Polygon(prop_box(p))
            fences = _union([LineString(l).buffer(BOUNDARIES[b.kind].width / 2) for b in yard.boundaries for l in b.lines])
            near = _union([house_area] + [shapes[n] for n in ("Patio", "PoolSurround", "Pool") if n in shapes])
            if ("BackLawn" not in shapes or box.difference(shapes["BackLawn"]).area > GRID
                    or box.distance(fences) < edge - 2 * GRID or box.distance(near) < clear - 2 * GRID
                    or box.distance(reserve) < BACK_STREET - 2 * GRID):
                problems.append(f"lot {lot.id}: {p.name} isn't on the back lawn clear of the boundaries, house, patio and pool")
        elif p.kind == "umbrella_canopy":
            if overlap_area(Polygon(prop_box(p)), house_area) > 0:
                problems.append(f"lot {lot.id}: {p.name} runs into the house")
        elif p.kind in PATIO_PROPS and ("Patio" not in shapes or
                                        Polygon(prop_box(p)).difference(shapes["Patio"]).area > GRID):
            problems.append(f"lot {lot.id}: {p.name} isn't on the patio")
    if "Pool" in shapes:
        # Fenced all round: the fence line closed through its gap encloses the pool and surround,
        # the gap is the gate's width, and the gate leaf hangs in it.
        fence = next((b for b in yard.boundaries if b.name == "PoolFence"), None)
        gate = next((p for p in yard.props if p.kind == "pool_gate"), None)
        line = fence.lines[0] if fence and len(fence.lines) == 1 else None
        ok = line is not None and gate is not None
        if ok:
            gap = Point(line[0]).distance(Point(line[-1]))
            mid = ((line[0][0] + line[-1][0]) / 2, (line[0][1] + line[-1][1]) / 2)
            ok = (abs(gap - POOL_GATE) < 10 * GRID and Point(mid).distance(Point(gate.position)) < 10 * GRID
                  and Polygon(line).contains(shapes.get("PoolSurround", shapes["Pool"])))
        if not ok:
            problems.append(f"lot {lot.id}: the pool isn't fenced all round")
        others = _union([house_area, *[g for n, g in shapes.items() if n not in ("Pool", "PoolSurround")]])
        if "PoolSurround" not in shapes or shapes["Pool"].distance(others) < POOL_SURROUND - 10 * GRID:
            problems.append(f"lot {lot.id}: the pool's surround isn't {POOL_SURROUND} m all round")
    return problems
