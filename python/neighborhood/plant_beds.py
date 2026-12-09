"""Planting the garden beds Yard Layout draws (the "Beds" zone: mulch along the house walls):
which plants, where. Pure Python, no Houdini or pxr; plant_usd authors the result.

A bed is planted like a real foundation bed: a back row of shrubs against the wall, spaced by
their spread, and a front row of perennials and flowers along the lawn edge, smaller and closer.
Each lot draws its own palette by house style (one shrub kind, one or two front-row kinds), so a
street mixes but a house is consistent, as a gardener plants it. Shrubs are scaled down to fit a
shallow bed and to stay under the ground-floor sills (a foundation shrub is pruned below the
windows), never up: the library variants are already full size.
"""
from __future__ import annotations

import math

import numpy as np
import shapely
from dataclasses import dataclass

from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, polylabel, unary_union

from .house_facades import KIT
from .lots import lot_corners
from . import plant_models as pm
from .plant_models import Library, Variant
from .rng import stream

# Palettes by house style: kind -> odds, per row. Colonial foundations are boxwood-and-hydrangea;
# Tudor cottage beds carry roses and tall perennials; ranch beds are low and tidy.
# (Estimates from Main Line Street View, Dec 5; boxwood joins when the hedge prototype is in.)
BACK_ROW: dict[str, dict[str, float]] = {
    "stone_colonial": {"hydrangea": .45, "euonymus": .35, "rose": .2},
    "tudor_revival": {"rose": .4, "hydrangea": .3, "shrub_02": .3},
    "clapboard_colonial": {"hydrangea": .4, "euonymus": .3, "rose": .3},
    "stone_ranch": {"euonymus": .6, "shrub_02": .4},
}
FRONT_ROW: dict[str, dict[str, float]] = {
    "stone_colonial": {"stachys": .3, "margarita": .25, "calendula": .2, "shrub_03": .25},
    "tudor_revival": {"lupine": .35, "stachys": .25, "margarita": .2, "empodium": .2},
    "clapboard_colonial": {"calendula": .3, "margarita": .3, "gazania": .2, "lupine": .2},
    "stone_ranch": {"gazania": .35, "empodium": .3, "shrub_03": .35},
}
FRONT_KINDS = 2                 # front-row kinds per lot (alternating along the row)
# Dense shrubs carry the bed (Dec 7: beds read empty because most meshes are see-through: bounding
# crowns covered 72% of the beds, the meshes 35%). A kind is dense when its mesh covers at least
# DENSE_FILL of its bounds both from above and from the side (Variant.fill, measured): rose passes
# from above (0.52) but reads see-through from the street (0.38 side), and a formal row of it did. Rounded dense kinds make the
# foundation groups and both mass layers; an upright one stands only at house corners and bed ends,
# at most UPRIGHT_RUN in a row (references: junipers or columns at the corners, Lexington MA).
DENSE_FILL = 0.5
UPRIGHT_RUN = 3
# Texture: one odd group of a see-through kind per bed piece of TEXTURE_MIN_AREA, through the dense
# masses in its own spacing layer, so beds vary without losing cover (by style; drawn per lot).
TEXTURE: dict[str, dict[str, float]] = {
    "stone_colonial": {"searsia": .35, "fern": .35, "shrub_04": .3},
    "tudor_revival": {"rose": .4, "fern": .25, "shrub_02": .2, "searsia": .15},
    "clapboard_colonial": {"searsia": .3, "rose": .3, "shrub_04": .2, "fern": .2},
    "stone_ranch": {"shrub_02": .4, "shrub_04": .35, "searsia": .25},
}
TEXTURE_MIN_AREA = 4.0          # square metres
TEXTURE_GROUP = 3
ACCENT = 0.5                    # share of lots with a third, accent perennial
# Garden care, per house: lush (full), sparse (thinner, the odd gap) or formal (clipped straight rows).
CARE: dict[str, dict[str, float]] = {
    "stone_colonial": {"lush": .55, "sparse": .2, "formal": .25},
    "clapboard_colonial": {"lush": .5, "sparse": .25, "formal": .25},
    "tudor_revival": {"lush": .7, "sparse": .3},
    "stone_ranch": {"lush": .5, "sparse": .5},
}
MASS_HEIGHT = (0.4, 0.65)       # metres, drawn: a mass mound reads over the lawn edge from the street (Dec 7)
MASS_AGE = (1.2, 1.8)           # the mass layer's scale: mature mounds, fewer and larger (instance count, Dec 7)
AGE = (0.6, 1.2)                # per-plant scale: young to mature (then capped by its room and the sill)
OVERLAP = (0.55, 0.75)           # neighbours' centres at least this share of their summed radii apart (seeded per lot)
POISSON_TRIES = 60              # candidate points per square metre of bed in the Poisson-disk fill
CLAIM_MIN = 0.2                 # metres: every plant claims at least this radius when spaced (caps the count:
                                # tiny edging kinds were 2/3 of 15k plants, Dec 7)
DRIFT_MIN_SPREAD = 0.4          # metres: narrower perennials only edge the bed, within EDGING of the lawn
EDGING = 0.35
EDGE_BAND = 0.7                 # metres from the lawn edge where perennial drifts grow (deeper: mass and filler)
DRIFT_CELL = (1.2, 2.2)         # metres: a drift of one perennial kind (seeded per lot)
GROUP = (3, 5)                  # foundation shrubs come in odd groups of these sizes
GROUP_GAP = (0.6, 1.6)          # metres of filler between groups along the wall
SPARSE_KEEP = 0.75              # a sparse garden keeps this share of the fill
SPARSE_GAP = (0.6, 1.0)         # metres: the radius of the bare patch a sparse garden leaves
SILL = 0.9                      # ground-floor sill height (house_facades.SILL): foundation shrubs stay under it
SILL_MARGIN = 0.1               # metres a plant stays under a sill or a porch's top rail
# Only a shrub under a ground-floor window is pruned below its sill: at the house corners, between
# windows, along the walk and at a bed's ends it grows to its own height (Sam, Dec 7: lot 64 read
# thin from the street with every shrub held under 0.8 m).
WINDOW_CLEAR = 0.15             # metres either side of a window (and past the crown) still under it
BACK_FILL = 0.78                # shrub spacing as a share of its spread: touching, overlapping (Dec 7, Sam: not dense)
FRONT_FILL = 0.8
WALL_GAP = 0.05                 # metres between a back-row crown and the wall
ROW_TOUCH = 0.12                # a formal row: neighbouring crowns overlap by this share (continuous, Dec 7)
ROW_OVERLAP = 0.8               # a plant may sit this close (share of both radii) to a neighbour in another row
GRID_CELL = 0.5                 # metres: cell of the index the overlap test looks plants up in
STOOP_PAIR = {"clapboard_colonial": 0.5, "stone_colonial": 0.5, "tudor_revival": 0.3, "stone_ranch": 0.3}
STOOP_PAIR_AT = (0.6, 0.6)      # metres past the door's edge along the wall, and out from it
EDGE_GAP = -0.05                # metres a plant's crown keeps from the bed's lawn edge: negative, it spills
                                # over a little as real plants do (+8 cm left 13% of every bed bare, Dec 7)
SCALE_JITTER = (0.85, 1.05)     # per plant, then capped by the bed and the sill
MIN_SCALE = 0.45                # a shrub smaller than this isn't the kind any more: leave the gap
PAVING_OVERHANG = 0.05          # metres a crown may lean over a walk or drive (keeps the walk clear)


@dataclass(frozen=True)
class Planted:
    variant: Variant
    position: tuple[float, float]
    yaw: float                  # degrees
    scale: float
    z: float = 0.0              # base height (window boxes: the soil in the box)


# Window boxes: a painted planter under the sill of front windows, flowers in it. Share of houses
# that have them by style, and of those, whether the upper floor has them too (Main Line Street
# View, Dec 5: common on clapboard and Tudor fronts, rarer on stone colonials; estimates).
BOX_SHARE = {"clapboard_colonial": 0.45, "tudor_revival": 0.4, "stone_colonial": 0.25, "stone_ranch": 0.2}
BOX_UPPER_SHARE = 0.4
BOX_KINDS = {"calendula": .4, "margarita": .35, "gazania": .25}
BOX_DEPTH = 0.22                # metres out from the wall face
BOX_HEIGHT = 0.18
BOX_OVERHANG = 0.05             # beyond the window each side
BOX_WALL_GAP = 0.06             # clear of the sill board (0.06 proud) and Tudor stone veneer (0.04)
BOX_BELOW_SILL = 0.03           # box top this far under the sill board's bottom
BOX_SOIL = 0.03                 # soil surface below the box's rim
BOX_FLOWER_STEP = 0.24          # metres between flowers along a box
BOX_FLOWER_HEIGHT = 0.28        # flowers scaled to about this tall (a box isn't a bed)
BOX_COLORS = {"clapboard_colonial": (0.85, 0.85, 0.82), "tudor_revival": (0.20, 0.13, 0.08),
              "stone_colonial": (0.10, 0.16, 0.11), "stone_ranch": (0.30, 0.30, 0.28)}


@dataclass(frozen=True)
class WindowBox:
    centre: tuple[float, float, float]   # bottom-centre of the box, world
    facing: tuple[float, float]          # unit outward normal of the wall
    length: float
    color: tuple[float, float, float]


def window_spans(items, storey_height: float) -> list[tuple[float, float, float, float, float]]:
    """The ground-floor windows of a house (`items`: house_facades.kit_items) as (x0, y0, x1, y1,
    sill height): each one's width along its wall, WINDOW_CLEAR wider each side."""
    out = []
    for it in items:
        if it.piece not in ("window", "window_wide") or it.position[2] >= storey_height:
            continue
        f = it.facing
        half = KIT[it.piece].width / 2 + WINDOW_CLEAR
        x, y = it.position[0], it.position[1]
        out.append((x + f[1] * half, y - f[0] * half, x - f[1] * half, y + f[0] * half, float(it.position[2])))
    return out


def height_limits(house, items, storey_height: float) -> list[tuple[float, float, float, float, float]]:
    """Where a plant must stay low, as (x0, y0, x1, y1, top): under each ground-floor window (its
    sill less SILL_MARGIN) and in front of each porch railing (its top rail less SILL_MARGIN). A
    plant whose crown comes within WINDOW_CLEAR of a span is held under its top; elsewhere it grows
    to its own height."""
    from .houses import RAIL_TOP, porch_rail_runs
    return ([(x0, y0, x1, y1, z - SILL_MARGIN) for x0, y0, x1, y1, z in window_spans(items, storey_height)]
            + [(a[0], a[1], b[0], b[1], RAIL_TOP - SILL_MARGIN) for a, b in porch_rail_runs(house)])


def kind_fill(lib: Library, kind: str, view: int = 0) -> float:
    """The mean fill (Variant.fill; view 0: top-down, 1: side) of a kind's variants: 1 where it
    isn't measured."""
    vs = lib.of(kind)
    return sum(v.fill[view] if v.fill else 1.0 for v in vs) / len(vs) if vs else 1.0


def window_boxes(seed: int, house, items, lib: Library) -> tuple[list[WindowBox], list[Planted]]:
    """Boxes under the house's front windows (`items`: house_facades.kit_items(house, storey)),
    and their flowers. A house has boxes on BOX_SHARE[style] of lots (its own stream); then every
    front ground-floor window gets one, and the upper floor's too on BOX_UPPER_SHARE of those."""
    rng = stream(seed, f"plants:boxes:{house.lot}")
    if rng.random() >= BOX_SHARE.get(house.style, 0.0):
        return [], []
    upper = rng.random() < BOX_UPPER_SHARE
    kind = _odds_pick(rng, BOX_KINDS, {v.kind for v in lib.variants})
    fd = house.front_door.facing
    sills = sorted({round(it.position[2], 2) for it in items if it.piece in ("window", "window_wide")})
    boxes, flowers = [], []
    for it in items:
        if it.piece not in ("window", "window_wide"):
            continue
        f = it.facing
        if f[0] * fd[0] + f[1] * fd[1] < 0.99:
            continue                                         # front facade only
        if sills and round(it.position[2], 2) > sills[0] and not upper:
            continue
        length = KIT[it.piece].width + 2 * BOX_OVERHANG
        out = BOX_WALL_GAP + BOX_DEPTH / 2
        cx, cy = it.position[0] + f[0] * out, it.position[1] + f[1] * out
        z0 = it.position[2] - BOX_BELOW_SILL - BOX_HEIGHT
        boxes.append(WindowBox((cx, cy, z0), (f[0], f[1]), length, BOX_COLORS.get(house.style, (0.8, 0.8, 0.8))))
        if kind is None:
            continue
        vs = lib.of(kind)
        along = (-f[1], f[0])
        n = max(1, int((length - 0.1) // BOX_FLOWER_STEP))
        for i in range(n):
            t = (i - (n - 1) / 2) * BOX_FLOWER_STEP
            v = vs[rng.randrange(len(vs))]
            s = BOX_FLOWER_HEIGHT / max(v.height, 1e-3) * rng.uniform(0.85, 1.1)
            s = min(s, 0.9 * BOX_DEPTH / max(v.spread, 1e-3) * 1.6)     # may spill a little over the rim
            flowers.append(Planted(v, (cx + along[0] * t, cy + along[1] * t), float(rng.uniform(0, 360)),
                                   _down(s), round(z0 + BOX_HEIGHT - BOX_SOIL, 3)))
    return boxes, flowers


def _down(s: float) -> float:
    """A scale stored to 3 decimals, rounded down: rounding up could push a capped crown past its cap."""
    return math.floor(s * 1000) / 1000


def _odds_pick(rng, odds: dict[str, float], available) -> str | None:
    kinds = [k for k in sorted(odds) if k in available]
    if not kinds:
        return None
    return rng.choices(kinds, weights=[odds[k] for k in kinds])[0]


def palette(seed: int, lot: int, style: str, lib: Library) -> tuple[str | None, list[str]]:
    """The lot's back-row shrub kind and front-row kinds (drawn from the lot's own stream)."""
    rng = stream(seed, f"plants:palette:{lot}")
    have = {v.kind for v in lib.variants}
    back = _odds_pick(rng, BACK_ROW.get(style, {}), have)
    front: list[str] = []
    odds = dict(FRONT_ROW.get(style, {}))
    for _ in range(FRONT_KINDS):
        k = _odds_pick(rng, odds, have)
        if k is None:
            break
        front.append(k)
        odds.pop(k)
    return back, front


def _wall_lines(bed: Polygon, wall) -> list[LineString]:
    """The stretches of a bed piece's outline against the house wall."""
    edge = bed.exterior.intersection(wall.buffer(0.05))
    return [g for g in getattr(edge, "geoms", [edge]) if isinstance(g, LineString) and g.length > 0.3]


def _offset_inside(line: LineString, bed: Polygon, d: float) -> list[LineString]:
    """`line` offset `d` into the bed (either side; the one that lies inside)."""
    out = []
    for side in (d, -d):
        try:
            o = line.offset_curve(side)
        except Exception:                      # degenerate input
            continue
        if o.is_empty:
            continue
        inside = o.intersection(bed.buffer(-0.02))
        parts = [g for g in getattr(inside, "geoms", [inside]) if isinstance(g, LineString) and g.length > 0]
        if sum(p.length for p in parts) > 0.5 * o.length:
            out += parts
    return out


def _along(line: LineString, step: float, rng) -> list[Point]:
    """Points every `step` along a line, centred on it (equal margins), the start nudged a little."""
    n = int(line.length // step)
    if n < 1:
        return [line.interpolate(0.5, normalized=True)] if line.length >= 0.5 * step else []
    margin = (line.length - n * step) / 2 + step / 2
    jitter = rng.uniform(-0.1, 0.1) * step
    return [line.interpolate(min(max(margin + i * step + jitter, 0.0), line.length)) for i in range(n)]


def _rings(poly, d: float) -> list[LineString]:
    """The outline of `poly` shrunk by `d`, as lines (empty where it's narrower than 2d)."""
    inset = poly.buffer(-d, quad_segs=4)
    rings = []
    for g in getattr(inset, "geoms", [inset]):
        if isinstance(g, Polygon) and not g.is_empty:
            rings.append(LineString(g.exterior.coords))
    return rings


def bed_palette(seed: int, lot: int, style: str, lib: Library) -> dict:
    """The lot's planting: its garden care, its foundation and mass shrubs (rounded dense kinds),
    its corner anchor (an upright dense kind) and its perennials (1-2 dominant, sometimes an
    accent): 3-5 kinds, drawn from the lot's own stream."""
    rng = stream(seed, f"plants:palette2:{lot}")
    have = {v.kind for v in lib.variants}
    care = _odds_pick(rng, CARE.get(style, {"lush": 1.0}), {"lush", "sparse", "formal"}) or "lush"
    back, front = palette(seed, lot, style, lib)
    dense = [k for k in sorted(have) if pm.KIND_BY_NAME[k].role == pm.SHRUB
             and min(kind_fill(lib, k, 0), kind_fill(lib, k, 1)) >= DENSE_FILL]
    rounded = {k for k in dense if pm.KIND_BY_NAME[k].form == pm.ROUNDED}
    upright = {k for k in dense if pm.KIND_BY_NAME[k].form == pm.UPRIGHT}
    odds = BACK_ROW.get(style, {})
    if back not in rounded:
        back = _odds_pick(rng, {k: odds.get(k, 0.2) for k in rounded}, rounded) or back
    mass = _odds_pick(rng, {k: odds.get(k, 0.2) for k in rounded if k != back}, rounded) or back
    anchor = _odds_pick(rng, {k: odds.get(k, 0.2) for k in upright}, upright) or back
    texture = _odds_pick(rng, {k: w for k, w in TEXTURE.get(style, {}).items() if k not in dense}, have)
    if len({back, mass, anchor, texture, *front} - {None}) > 5:
        mass = back                                # the palette stays 3-5 kinds: one rounded kind masses
    if len({back, mass, anchor, texture, *front} - {None}) > 5:
        texture = None
    accent = None
    if len({back, mass, anchor, texture, *front} - {None}) < 5 and rng.random() < ACCENT:
        accent = _odds_pick(rng, {k: w for k, w in FRONT_ROW.get(style, {}).items() if k not in front}, have)
    return {"care": care, "back": back, "mass": mass, "anchor": anchor, "texture": texture, "front": front, "accent": accent,
            "overlap": rng.uniform(*OVERLAP), "drift": rng.uniform(*DRIFT_CELL)}


def plant_bed(seed: int, lot: int, style: str, beds: list[list[tuple[float, float]]],
              footprint: list[tuple[float, float]], lib: Library,
              paved: list[list[tuple[float, float]]] = (), door=None, limits=()) -> list[Planted]:
    """Plants for one lot's bed pieces (counter-clockwise polygons) against its house footprint.
    Layered as a gardener plants (Dec 7): upright anchors at the house's corners and the beds' ends
    (and a matched pair by the steps on some houses), rounded foundation shrubs in odd groups of 3
    or 5 along the wall, then a seeded variable-radius Poisson-disk fill: perennials in drifts near
    the lawn edge and a mass layer deeper in, then a second, overlapping mass layer (its own
    spacing) so the see-through meshes add up to a full bed. Plants are spaced by their effective
    crown (radius x sqrt(fill)); each draws an age scale; plants stay under any height limit they
    stand at (`limits`: height_limits: windows, porch rails) and grow to their own height
    elsewhere. A "formal" garden is clipped straight rows instead; a "sparse" one is thinner
    with a bare patch. Every piece gets at least one plant. `paved`: the lot's walk and drive
    pieces; no crown reaches more than PAVING_OVERHANG over them."""
    pal = bed_palette(seed, lot, style, lib)
    care, back_kind, front_kinds = pal["care"], pal["back"], pal["front"]
    wall = Polygon(footprint).exterior
    corners = [Point(q) for q in footprint]
    paving = unary_union([Polygon(q) for q in paved]) if paved else None
    rng = stream(seed, f"plants:place:{lot}")
    # Less the house: overlays snapped to the grid leave a bed overlapping a wall by up to a
    # millimetre, and the dense fill's darts found it (a plant inside the wall, Dec 7).
    house = Polygon(footprint)
    pieces = [g for b in (Polygon(q) for q in beds) if b.is_valid
              for g in shapely.get_parts(b.difference(house)) if isinstance(g, Polygon) and g.area >= 0.05]
    out: list[Planted] = []
    grid: dict[tuple[int, int], list[tuple[float, float, float]]] = {}      # (x, y, crown radius) by cell
    max_r = [0.0]
    overlap = pal["overlap"]

    def cell(pt: Point) -> tuple[int, int]:
        return int(math.floor(pt.x / GRID_CELL)), int(math.floor(pt.y / GRID_CELL))

    def room(pt: Point, lawn) -> float:
        """The largest crown radius at `pt`: inside the bed's lawn edge, (nearly) off the paving."""
        r = (pt.distance(lawn) - EDGE_GAP) if lawn is not None and not lawn.is_empty else 1e9
        if paving is not None and not paving.is_empty:
            r = min(r, pt.distance(paving) + PAVING_OVERHANG)
        return r

    def free(pt: Point, r: float, ov: float, grid: dict) -> bool:
        reach = int(math.ceil(ov * (r + max_r[0]) / GRID_CELL))
        ci, cj = cell(pt)
        x, y = pt.x, pt.y
        for i in range(ci - reach, ci + reach + 1):
            for j in range(cj - reach, cj + reach + 1):
                for qx, qy, rq in grid.get((i, j), ()):
                    if math.hypot(x - qx, y - qy) < ov * (r + rq):
                        return False
        return True

    def limit(pt: Point, r: float) -> float | None:
        """The height a crown of radius r at pt must stay under: the lowest limit it reaches, or None."""
        cap = None
        if not limits:
            return cap
        px, py = pt.x, pt.y                        # shapely's .x/.y are slow: read them once
        for x0, y0, x1, y1, top in limits:
            dx, dy = x1 - x0, y1 - y0
            t = min(1.0, max(0.0, ((px - x0) * dx + (py - y0) * dy) / (dx * dx + dy * dy or 1.0)))
            if math.hypot(px - x0 - t * dx, py - y0 - t * dy) < r + WINDOW_CLEAR:
                cap = top if cap is None else min(cap, top)
        return cap

    kinds_of: dict[str, list[Variant]] = {}
    fills: dict[str, float] = {}

    def put(kind: str, pt: Point, s: float, lawn, ov: float = overlap, min_height: float = 0.0,
            into: dict | None = None, v: Variant | None = None) -> float:
        """Plant one `kind` at pt (scale s, then capped by its limits and room) if its effective
        crown is free in `into` (the layer's spacing index: the first layer's by default). Returns
        the crown radius planted, 0 if none."""
        into = grid if into is None else into
        if v is None:
            vs = kinds_of.get(kind) or kinds_of.setdefault(kind, lib.of(kind))
            v = vs[int(rng.randrange(len(vs)))]
        fill = fills.get(kind) or fills.setdefault(kind, kind_fill(lib, kind))
        if min_height:                             # a floor in metres, within the kind's own range
            s = max(s, min(min_height, pm.KIND_BY_NAME[kind].height[1]) / max(v.height, 1e-3))
        cap = limit(pt, v.spread * s / 2)
        if cap is not None:
            s = min(s, cap / max(v.height, 1e-3))
        if s < MIN_SCALE or not free(pt, max(v.spread * MIN_SCALE / 2 * math.sqrt(fill), CLAIM_MIN), ov, into):
            return 0.0                             # cheap test first
        s = min(s, 2 * room(pt, lawn) / max(v.spread, 1e-3))
        if s < MIN_SCALE:
            return 0.0
        # Its spacing: its effective crown (a see-through mesh lets its neighbours closer); a tiny
        # kind still claims a clump's room.
        r = max(v.spread * s / 2 * math.sqrt(fill), CLAIM_MIN)
        if not free(pt, r, ov, into):
            return 0.0
        out.append(Planted(v, (pt.x, pt.y), float(rng.uniform(0, 360)), _down(s)))
        into.setdefault(cell(pt), []).append((pt.x, pt.y, r))     # r: its claim (CLAIM_MIN at least)
        max_r[0] = max(max_r[0], r)
        return v.spread * s / 2

    drift_cache: dict[tuple[int, int, bool], str | None] = {}

    def wide(k: str) -> bool:
        return max(v.spread for v in lib.of(k)) >= DRIFT_MIN_SPREAD

    def drift_kind(pt: Point, edging: bool) -> str | None:
        """The perennial of the drift `pt` is in: patches of one kind, the dominant ones most often.
        Kinds narrower than DRIFT_MIN_SPREAD only edge the bed (a tiny plant elsewhere claims a
        spot a wider one would fill: cover fell to 46%)."""
        d = pal["drift"]
        key = (int(math.floor(pt.x / d)), int(math.floor(pt.y / d)), edging)
        if key in drift_cache:
            return drift_cache[key]
        r = stream(seed, f"plants:drift:{lot}:{key[0]}:{key[1]}")
        kinds = {k: (1.0 if i == 0 else 0.7) for i, k in enumerate(front_kinds) if edging or wide(k)}
        if pal["accent"] and (edging or wide(pal["accent"])):
            kinds[pal["accent"]] = 0.25
        drift_cache[key] = _odds_pick(r, kinds, set(kinds)) if kinds else None
        return drift_cache[key]

    # A matched pair of shrubs flanking the stoop (placed first, so the rest fills around them).
    if door is not None and back_kind and rng.random() < STOOP_PAIR.get(style, 0.0):
        v = lib.of(back_kind)[0]
        c, f, w = door.center, door.facing, door.width
        along_, out_ = w / 2 + STOOP_PAIR_AT[0], STOOP_PAIR_AT[1]
        pair = [Point(c[0] + f[0] * out_ + sgn * -f[1] * along_, c[1] + f[1] * out_ + sgn * f[0] * along_) for sgn in (-1, 1)]
        homes = [next((b for b in pieces if b.contains(p)), None) for p in pair]
        if all(homes):
            lawns = [b.exterior.difference(wall.buffer(0.05)) for b in homes]
            s = min(min(AGE[1], 2 * room(p, l) / v.spread) for p, l in zip(pair, lawns))
            for p, l in zip(pair, lawns):                      # one scale for both: they match
                put(back_kind, p, s, l)

    for bed in pieces:
        lines = _wall_lines(bed, wall)
        lawn = bed.exterior.difference(wall.buffer(0.05)) if lines else bed.exterior
        before = len(out)
        if care == "formal":
            # A clipped hedge row: the upright dense kind (a column clipped into a row), else the foundation kind.
            _formal(bed, lines, lawn, pal["anchor"] or back_kind, front_kinds, lib, put, rng)
        else:
            # Anchors: the upright kind at its fullest by each house corner the bed holds, and at
            # both ends of each run along the wall (the bed's ends).
            anchor = pal["anchor"]
            if anchor and lines:
                v0 = lib.of(anchor)[0]
                r0 = v0.spread * AGE[1] / 2
                for c in corners:
                    if bed.buffer(0.05).contains(c):
                        near = bed.buffer(-r0 * 0.6)
                        if not near.is_empty:
                            put(anchor, nearest_points(near, c)[0], AGE[1], lawn)
                for line in lines:
                    for path in _offset_inside(line, bed, r0 * 0.6 + WALL_GAP):
                        for end in (path.interpolate(0.0), path.interpolate(1.0, normalized=True)):
                            put(anchor, end, AGE[1], lawn)
            # Foundation groups of 3 or 5 along the wall, filler between them.
            if back_kind and lines:
                v0 = lib.of(back_kind)[0]
                fit = min(1.0, (SILL - SILL_MARGIN) / v0.height)
                r0 = v0.spread * fit / 2
                for line in lines:
                    for path in _offset_inside(line, bed, r0 + WALL_GAP):
                        at = rng.uniform(0, GROUP_GAP[1])
                        while at < path.length:
                            n = rng.choice(GROUP)
                            for k in range(n):
                                d = at + k * BACK_FILL * 2 * r0
                                if d > path.length:
                                    break
                                put(back_kind, path.interpolate(d), rng.uniform(*AGE), lawn)
                            at += n * BACK_FILL * 2 * r0 + rng.uniform(*GROUP_GAP)
            # Poisson-disk fill: seeded darts, each a kind by where it lands.
            gap = None
            if care == "sparse":
                c = _random_in(bed, rng)
                gap = c.buffer(rng.uniform(*SPARSE_GAP)) if c is not None else None
            edge = lawn if lines else bed.exterior
            band = bed.intersection(edge.buffer(EDGE_BAND, quad_segs=4))      # perennial drifts
            edging = bed.intersection(edge.buffer(EDGING, quad_segs=4))       # tiny kinds too
            # All darts at once, tested against the bed and its bands in one vectorised call each.
            n = max(int(bed.area * POISSON_TRIES), 8)
            x0, y0, x1, y1 = bed.bounds
            xs = np.array([rng.uniform(x0, x1) for _ in range(n)])
            ys = np.array([rng.uniform(y0, y1) for _ in range(n)])
            inside = shapely.contains_xy(bed, xs, ys)
            if gap is not None:
                inside &= ~shapely.contains_xy(gap, xs, ys)
            in_band = shapely.contains_xy(band, xs, ys) if front_kinds else np.zeros(n, bool)
            in_edging = shapely.contains_xy(edging, xs, ys) if front_kinds else np.zeros(n, bool)
            for x, y, b, e in zip(xs[inside], ys[inside], in_band[inside], in_edging[inside]):
                if care == "sparse" and rng.random() > SPARSE_KEEP:
                    continue
                pt = Point(x, y)
                kind = drift_kind(pt, bool(e)) if b else None
                if kind:
                    put(kind, pt, rng.uniform(*AGE), lawn)
                elif pal["mass"] or back_kind:       # the mass layer: fewer, larger, dense instances
                    put(pal["mass"] or back_kind, pt, rng.uniform(*MASS_AGE), lawn, min_height=rng.uniform(*MASS_HEIGHT))
            # The second mass layer: the foundation kind over the same darts, spaced only against
            # itself, so it fills between and through the first (a see-through mesh needs a second
            # layer to hide the mulch; Dec 7 test: 33% -> 79% fill-weighted cover). Off the edging,
            # which stays low.
            if back_kind:
                second: dict = {}
                for x, y, e in zip(xs[inside], ys[inside], in_edging[inside]):
                    if not e:
                        put(back_kind, Point(x, y), rng.uniform(*MASS_AGE), lawn, into=second)
            # A texture group: one odd group of the lot's see-through kind, in its own layer.
            if pal["texture"] and bed.area >= TEXTURE_MIN_AREA:
                deep = bed.difference(edging)
                c = _random_in(deep, rng) if not deep.is_empty else None
                if c is not None:
                    tex: dict = {}
                    v0 = lib.of(pal["texture"])[0]
                    for k in range(TEXTURE_GROUP):
                        a = 2 * math.pi * k / TEXTURE_GROUP + rng.uniform(-0.3, 0.3)
                        d = v0.spread * 0.45
                        q = Point(c.x + d * math.cos(a), c.y + d * math.sin(a))
                        if bed.contains(q):                # the group's edge may fall past the bed's
                            put(pal["texture"], q, rng.uniform(*AGE), lawn, into=tex)
        # Every bed piece holds a plant: failing that, the smallest kind at its widest point.
        if len(out) == before:
            kinds = list(front_kinds) or ([back_kind] if back_kind else [])
            if kinds:
                v = min((v for k in kinds for v in lib.of(k)), key=lambda v: v.spread)
                pt = polylabel(bed, 0.02)
                s = min(1.0, 2 * (bed.exterior.distance(pt) + EDGE_GAP) / max(v.spread, 1e-3))
                out.append(Planted(v, (pt.x, pt.y), float(rng.uniform(0, 360)), _down(max(s, MIN_SCALE))))
    return out


def _random_in(poly: Polygon, rng, tries: int = 20):
    """A seeded uniform point inside `poly` (rejection in its bounds), or None."""
    shapely.prepare(poly)
    x0, y0, x1, y1 = poly.bounds
    for _ in range(tries):
        p = Point(rng.uniform(x0, x1), rng.uniform(y0, y1))
        if poly.contains(p):
            return p
    return None


def _formal(bed, lines, lawn, back_kind, front_kinds, lib, put, rng) -> None:
    """A formal (clipped) bed: a straight touching row of the foundation shrub along the wall and a
    neat row of one perennial along the lawn edge, every plant the same age."""
    if back_kind and lines:
        v0 = lib.of(back_kind)[0]
        r0 = v0.spread / 2
        for line in lines:
            for path in _offset_inside(line, bed, r0 + WALL_GAP):
                # One plant at a time, each where the last one's crown ends (less ROW_TOUCH): a plant
                # held low under a window is smaller, and the row stays continuous (Dec 7: spacing
                # set once for the nominal size left gaps wherever a plant was capped).
                at, last = 0.0, 0.0
                while at <= path.length:
                    r = put(back_kind, path.interpolate(at), 1.0, lawn, ROW_OVERLAP, v=v0)
                    if r:
                        last = r
                        at += 2 * r * (1 - ROW_TOUCH)
                    else:
                        at += max(last, r0) * 0.25          # blocked here: try a little further on
    if front_kinds:
        k = front_kinds[0]
        rf = max(v.spread for v in lib.of(k)) / 2
        for ring in _rings(bed, rf + EDGE_GAP):
            for pt in _along(ring, FRONT_FILL * 2 * rf, rng):
                put(k, pt, 1.0, None, ROW_OVERLAP)


# Corner specimens: a tall flowering shrub (lilac) in a back corner of the lot, where no window
# sill caps its height. On a share of lots, one or both back corners.
CORNER_KINDS = {"lilac": 1.0}
CORNER_SHARE = {"clapboard_colonial": 0.45, "tudor_revival": 0.45, "stone_colonial": 0.4, "stone_ranch": 0.3}
CORNER_BOTH = 0.3               # of those, both back corners
CORNER_GAP = 0.3                # metres the crown keeps inside the lot line and off a boundary's face
CORNER_REACH = 1.5              # the shrub's centre at most this many crown radii from the corner
CORNER_SUN_GAP = 0.3            # metres between the shrub's crown and any tree's crown (lilac wants full sun)
CORNER_ANGLE = 135.0            # a lawn vertex sharper than this (degrees, inside) is a corner


CORNER_ON_LAWN = 0.5            # metres: a lot corner counts if the back lawn reaches this close to it


def _corners(lot: Polygon, lawn, house: Polygon) -> list[tuple[float, float]]:
    """The lot's own corners (lots.lot_corners, inside angle under CORNER_ANGLE) that the back
    lawn reaches, farthest from the house first. The lot's, not the lawn's: a lawn's outline also
    turns around garages, patios and pools, which aren't corners of the yard."""
    out = [b for b in lot_corners(lot, CORNER_ANGLE) if lawn.distance(Point(b)) <= CORNER_ON_LAWN]
    return sorted(out, key=lambda q: (-house.distance(Point(q)), q))


def corner_shrubs(seed: int, yard, house, lib: Library, lot_polygon, crowns=(), obstacles=()) -> list[Planted]:
    """Specimen shrubs in the lot's back corners, away from the house (CORNER_KINDS), on a
    CORNER_SHARE of lots: the crown inside the lawn by CORNER_GAP, out from under every tree's
    crown (`crowns`: (x, y, reach); a gardener plants a lilac in the sun) and clear of `obstacles`
    (shapely geometries: boundary bodies, props). A corner that fails is skipped for the next."""
    rng = stream(seed, f"plants:corner:{yard.lot}")
    if rng.random() >= CORNER_SHARE.get(house.style, 0.0):
        return []
    kind = _odds_pick(rng, CORNER_KINDS, {v.kind for v in lib.variants})
    if kind is None:
        return []
    lawn = unary_union([Polygon(q) for z in yard.zones if z.name == "BackLawn" for q in z.polygons])
    if lawn.is_empty:
        return []
    pieces = getattr(lawn, "geoms", [lawn])
    home = Polygon(house.footprint)
    corners = [(c, min(pieces, key=lambda g: g.distance(Point(c))))
               for c in _corners(Polygon(lot_polygon), lawn, home)]
    want = 2 if rng.random() < CORNER_BOTH else 1
    blocked = unary_union(list(obstacles)) if obstacles else None
    out: list[Planted] = []
    for corner, piece in corners:
        if len(out) >= want:
            break
        v = rng.choice(lib.of(kind))
        s = rng.uniform(*SCALE_JITTER)
        r = v.spread * s / 2
        room = piece.buffer(-(r + CORNER_GAP))
        if room.is_empty:
            continue
        pt = nearest_points(room, Point(corner))[0]
        if pt.distance(Point(corner)) > CORNER_REACH * r + CORNER_GAP:
            continue                          # the lawn is too narrow there to be a corner planting
        if any(math.dist((pt.x, pt.y), (x, y)) < reach + r + CORNER_SUN_GAP for x, y, reach in crowns):
            continue
        if blocked is not None and pt.distance(blocked) < r + CORNER_GAP:
            continue
        if any(math.dist((pt.x, pt.y), q.position) < (r + q.variant.spread * q.scale / 2) for q in out):
            continue
        out.append(Planted(v, (pt.x, pt.y), float(rng.uniform(0, 360)), _down(s)))
    return out


@dataclass(frozen=True)
class Garden:
    """A lot's planting: bed plants and window-box flowers (one instancer), and the boxes."""
    plants: tuple[Planted, ...] = ()
    boxes: tuple[WindowBox, ...] = ()


# Export authors the USD and writes the manifest from the same gardens, in separate steps; each
# asked garden() again, which at 3.4 s a plan was most of the beds' cost (Dec 7). Remembered by a
# content key of the inputs, so an edited parameter or plan never reads a stale garden.
_GARDENS: dict[tuple, "Garden"] = {}
_GARDENS_MAX = 2048


def garden(seed: int, yard, house, storey_height: float, lib: Library, lot_polygon=None, crowns=()) -> Garden:
    """The lot's beds planted, its back-corner shrubs and its window boxes (see _garden); computed
    once per distinct input."""
    key = (seed, repr(yard), repr(house), storey_height, id(lib), repr(lot_polygon), repr(tuple(crowns)))
    g = _GARDENS.get(key)
    if g is None:
        if len(_GARDENS) >= _GARDENS_MAX:
            _GARDENS.clear()
        g = _GARDENS[key] = _garden(seed, yard, house, storey_height, lib, lot_polygon, crowns)
    return g


def _garden(seed: int, yard, house, storey_height: float, lib: Library, lot_polygon=None, crowns=()) -> Garden:
    """The lot's beds planted, its back-corner shrubs and its window boxes, from the yard, the
    house, the tree crowns over the lot (crowns_by_lot) and the library: the one decision both the USD
    (plant_usd) and the manifest (scene) read."""
    if house is None or not lib.variants:
        return Garden()
    from .house_facades import kit_items
    items = kit_items(house, storey_height)
    plants = plant_bed(seed, yard.lot, house.style, bed_pieces(yard), house.footprint, lib, paved_pieces(yard),
                       house.front_door, height_limits(house, items, storey_height))
    corners = corner_shrubs(seed, yard, house, lib, lot_polygon, crowns,
                            _obstacles(yard)) if lot_polygon is not None else []
    boxes, flowers = window_boxes(seed, house, items, lib)
    return Garden(tuple(plants + corners + flowers), tuple(boxes))


def crown_reach(tree) -> float:
    """Metres from a tree's trunk to the edge of its crown's footprint."""
    return tree.crown_reach or tree.crown_diameter / 2


def crowns_by_lot(trees, lots) -> dict[int, list[tuple[float, float, float]]]:
    """Per lot, every tree crown whose footprint reaches over it, whoever's tree it is (street
    trees and a neighbour's yard trees overhang lot lines): (x, y, reach), in tree order."""
    import numpy as np
    if not trees:
        return {}
    xyr = np.array([(t.position[0], t.position[1], crown_reach(t)) for t in trees], float)
    out: dict[int, list[tuple[float, float, float]]] = {}
    for lot in lots:
        poly = Polygon(lot.polygon)
        x0, y0, x1, y1 = poly.bounds
        near = np.nonzero((xyr[:, 0] + xyr[:, 2] >= x0) & (xyr[:, 0] - xyr[:, 2] <= x1)
                          & (xyr[:, 1] + xyr[:, 2] >= y0) & (xyr[:, 1] - xyr[:, 2] <= y1))[0]
        hit = [tuple(map(float, xyr[i])) for i in near if poly.distance(Point(xyr[i, :2])) < xyr[i, 2]]
        if hit:
            out[lot.id] = hit
    return out


def _obstacles(yard) -> list:
    """What a corner shrub keeps off: boundary bodies (line buffered by half its width) and every
    yard prop's real footprint (yards.prop_box: a shed's 3 m box, not its centre point)."""
    from .yards import BOUNDARIES, prop_box
    out = [LineString(l).buffer(BOUNDARIES[b.kind].width / 2) for b in yard.boundaries for l in b.lines
           if len(l) >= 2]
    out += [Polygon(prop_box(p)) for p in yard.props]
    return out


def bed_pieces(yard) -> list[list[tuple[float, float]]]:
    return [p for z in yard.zones if z.name == "Beds" for p in z.polygons]


def paved_pieces(yard) -> list[list[tuple[float, float]]]:
    """The lot's walk and drive pieces: plants keep their crowns off them."""
    return [p for z in yard.zones if z.name in ("Walk", "Drive") for p in z.polygons]
