"""Trees v0: placeholder trees placed into zones, not scattered (docs/PLAN.md §4.4).

- Street trees: down the middle of each road's grass strip (between curb and sidewalk, or
  curb and lot line where there is no sidewalk), both sides, about STREET_SPACING apart,
  skipping driveway aprons; a share of spots is left empty.
- Yard trees: up to `yard_trees_max` each in the front and back lawns (or a lot's Lawn).
- Woods: open space at least WOODS_MIN_WIDTH wide, back from the road behind a mown edge
  (WOODS_EDGE), and back lawn more than `back_woods_depth` behind the house, at about
  `woods_spacing` between trunks. Lower Merion's open land is mostly wooded stream valleys
  and nature parks, and deep Main Line lots run back into woods (docs/RESEARCH.md).
- Parkland: open land too narrow for woods, or in the mown edge, with scattered trees at
  about `parkland_spacing`.

Every trunk keeps clear of roads, drives, walks and other trunks, and every crown clears
the houses. v1: each tree is a model from the tree library (assets/trees): broadleaf spots
get a broadleaf species, conifer spots a conifer. The variety module picks the variant
(neighbours rarely match), a turn and a slight lean; the model is scaled uniformly to the
spot's height, so its crown keeps the model's proportions. Placement reserves room for the
widest variant, so whichever variant is picked clears the houses.

Random numbers come from one stream per road side, lawn and open-space piece (and variety
draws per tree), so a change in one lot only moves trees in and right next to that lot.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from shapely.geometry import LineString, Point, Polygon
from shapely.strtree import STRtree

from .geom import Pt
from .ground import Piece
from .houses import House, built as built_area
from .lots import _union, road_surface
from .params import LayoutParams
from .rng import stream
from .street_edge import CURB_WIDTH, SIDEWALK_WIDTH
from .streets import StreetNetwork
from .tree_library import LIBRARY_DIR, SPECIES as LIBRARY_SPECIES, Prototype, leaf_scale, load_manifest
from .variety import Item, Spec, assign
from .yards import Yard, prop_box

SHAPES = ("Broadleaf", "Conifer")   # tree forms the zones ask for
SPECIES_FOR = {"Broadleaf": "Oak", "Conifer": "Spruce"}   # v1: one library species per form
LIBRARY = Path(__file__).resolve().parents[2] / LIBRARY_DIR
REPEAT_RADIUS = 25.0       # metres: the same variant rarely repeats this close (variety neighbour rule)
LEAN_MAX = 2.0             # degrees
# Leaf tint per tree: the species' calibration (tree_library.leaf_scale: the photo's mean onto
# the real leaf's colour) times a variety of brightness and a warm-cool shift, so neighbouring
# trees differ around the real colour. A look knob for Sam (Dec 6): 0.9-1.1 keeps every tree
# within 10% of its leaf albedo; it was 1.05-1.45, which brightened the old island_tree_01
# photo (it read dark) before the leaves were calibrated.
TINT_BRIGHTNESS = (0.9, 1.1)
TINT_WARMTH = 0.08         # ± share moved between red and blue
TINT_STEPS = 2             # levels per axis (brightness, warmth): each tree's draw snaps to the centre of
                           # its bin, so a model has TINT_STEPS**2 looks. Isaac (Dec 8 probe): a tint on each
                           # instance root stops RTX sharing the model (26 MB per oak copy, 16.5 GB on seed 7);
                           # a few tinted classes keep it shared (usd_author.author_tree_refs)
MEAN_TINT = (sum(TINT_BRIGHTNESS) / 2,) * 3   # the variety's mean (warmth averages out): stand-ins bake it
STREET_SPACING = 12.0      # metres between street trees along a verge
STREET_JITTER = 1.5        # ± metres along the verge
TRUNK_GAP = 2.0            # metres: least distance between two trunks
EDGE_CLEAR = 0.75          # metres: trunk to paving (road, drive, walk)
PROP_CLEAR = 1.0           # metres: trunk to anything standing in a yard (a shed, a play set, a lamp post)
# metres: trunk to the edge of its zone. Street trees stand in narrow grass strips, so they
# keep EDGE_CLEAR; lawns and open space keep the rest of a trunk gap, so a lawn or open-space
# tree can never be too close to a tree in another zone, and each lot's trees are placed
# without depending on any other zone. (Street trees can only meet other street trees, which
# depend on the streets alone.)
VERGE_INSET = EDGE_CLEAR
ZONE_INSET = TRUNK_GAP - VERGE_INSET
DRIVE_CLEAR = 2.0          # metres: street trees keep this far from driveways
TRIES = 25                 # random spots tried per yard tree
WOODS_MIN_WIDTH = 20.0     # metres: open land narrower than this is a strip, not woods
WOODS_EDGE = 5.0           # metres of mown grass between road and woods
# kind → (height range m, conifer share); crown width comes from the model
SIZES = {"street": ((8.0, 14.0), 0.0),
         "yard": ((7.0, 16.0), 0.3),
         "woods": ((12.0, 22.0), 0.4),
         "parkland": ((10.0, 20.0), 0.15)}


@dataclass(frozen=True)
class Tree:
    kind: str                  # street | yard | woods | parkland
    shape: str                 # one of SHAPES
    position: Pt               # trunk base, plan metres
    height: float
    crown_diameter: float      # metres across the crown (model width x scale)
    zone: str                  # where it stands: Terrain/Verge/Road_007/GrassStrip, Lots/Lot_0042/Ground/FrontLawn, ...
    species: str = ""          # library species ("" = blockout, e.g. the surroundings)
    variant: int = 0
    scale: float = 1.0         # uniform: height / model height
    yaw_deg: float = 0.0
    lean_deg: float = 0.0
    lean_dir_deg: float = 0.0
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)   # multiplies the leaf texture
    crown_reach: float = 0.0   # metres from the trunk to the furthest leaf or branch, lean included


@lru_cache(maxsize=None)
def library(folder: Path = LIBRARY) -> dict[str, tuple[Prototype, ...]]:
    """Library prototypes by species, in variant order."""
    out: dict[str, list[Prototype]] = {}
    for p in sorted(load_manifest(folder), key=lambda p: (p.species, p.variant)):
        out.setdefault(p.species, []).append(p)
    return {k: tuple(v) for k, v in out.items()}


def reach_ratio(species: str) -> float:
    """Furthest crown reach from the trunk / height over the species' variants, plus what the
    largest lean adds: the room to reserve for any variant, turned and leaned any way."""
    return max(p.crown_reach / p.height for p in library()[species]) + math.sin(math.radians(LEAN_MAX))


def plan_trees(net: StreetNetwork, yards: list[Yard], ground: list[Piece], houses: list[House],
               params: LayoutParams) -> list[Tree]:
    pavement = road_surface(net)
    paved = _union([pavement] + [Polygon(p) for y in yards for z in y.zones if z.name in ("Drive", "Walk")
                                 for p in z.polygons])
    drives = _union([Polygon(p) for y in yards for z in y.zones if z.name == "Drive" for p in z.polygons])
    built = [built_area(h) for h in houses]
    house_tree = STRtree(built)
    standing = _union([Polygon(prop_box(p)) for y in yards for p in y.props])
    trees: list[Tree] = []
    keys: list[str] = []                           # one stable id per tree, for the variety picks
    counts: dict[str, int] = {}                    # trees placed so far per entity
    trunks: dict[tuple[int, int], list[Pt]] = {}   # grid hash of placed trunks
    own: dict[str, dict[tuple[int, int], list[Pt]]] = {}   # the same, per entity (woods spacing)

    def clear(p: Pt, diameter: float) -> bool:
        gx, gy = int(p[0] // TRUNK_GAP), int(p[1] // TRUNK_GAP)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if any(math.dist(p, q) < TRUNK_GAP for q in trunks.get((gx + dx, gy + dy), ())):
                    return False
        pt = Point(p)
        if pt.distance(paved) < EDGE_CLEAR or pt.distance(standing) < PROP_CLEAR:
            return False
        near = house_tree.query(pt.buffer(diameter / 2))
        return not any(pt.distance(built[i]) < diameter / 2 for i in near)

    def add(r, entity: str, kind: str, p: Pt, zone: str, size=None) -> bool:
        shape, height, diameter = size or _size(r, kind)
        if not clear(p, diameter):
            return False
        cell = (int(p[0] // TRUNK_GAP), int(p[1] // TRUNK_GAP))
        trunks.setdefault(cell, []).append(p)
        own.setdefault(entity, {}).setdefault(cell, []).append(p)
        trees.append(Tree(kind, shape, (round(p[0], 3), round(p[1], 3)), round(height, 3), round(diameter, 3), zone))
        counts[entity] = counts.get(entity, 0) + 1
        keys.append(f"{entity}/{counts[entity]}")
        return True

    # Street trees: down the middle of each grass strip, both sides of the road.
    verges = {p.name: p for p in ground if p.name.startswith("Verge/")}
    for rd in sorted(net.roads, key=lambda rd: rd.id):
        piece = verges.get(f"Verge/Road_{rd.id:03d}/GrassStrip")
        if piece is None:
            continue
        area = _offset(_union([Polygon(q) for q in piece.polygons]), -VERGE_INSET)
        outer = params.verge - (SIDEWALK_WIDTH if f"Verge/Road_{rd.id:03d}/Sidewalk" in verges else 0.0)
        for side in (1, -1):
            entity = f"street/Road_{rd.id:03d}/{'left' if side > 0 else 'right'}"
            r = stream(params.seed, f"trees/{entity}")
            line = LineString(rd.points).offset_curve(side * (rd.width / 2 + (CURB_WIDTH + outer) / 2))
            if line.is_empty or line.geom_type != "LineString":
                continue
            s = r.uniform(0, STREET_SPACING)
            while s < line.length:
                along = min(max(s + r.uniform(-STREET_JITTER, STREET_JITTER), 0.0), line.length)
                plant = r.random() < params.street_tree_share
                size = _size(r, "street")
                q = line.interpolate(along)
                if plant and area.contains(q) and q.distance(drives) >= DRIVE_CLEAR:
                    add(r, entity, "street", (q.x, q.y), f"Terrain/{piece.name}", size)
                s += STREET_SPACING

    def fill(r, entity: str, kind: str, area, spacing: float, zone: str) -> None:
        """Dart throwing: random spots, kept if no trunk of the same entity is within `spacing`
        (other entities' trunks are ZONE_INSET-separated already)."""
        if area.is_empty:
            return
        for _ in range(int(2 * area.area / spacing ** 2)):
            q = _random_point(r, area)
            if q is not None and not _near(own.get(entity, {}), q, spacing):
                add(r, entity, kind, q, zone)

    houses_by_lot = {h.lot: built_area(h) for h in houses}
    pave_edge = _offset(pavement, WOODS_EDGE)

    # Yard trees: a few in each lawn; deep back lawns run back into woods.
    for y in sorted(yards, key=lambda y: y.lot):
        for z in y.zones:
            if z.name not in ("FrontLawn", "BackLawn", "Lawn"):
                continue
            zone = f"Lots/Lot_{y.lot:04d}/Ground/{z.name}"
            entity = f"yard/Lot_{y.lot:04d}/{z.name}"
            r = stream(params.seed, f"trees/{entity}")
            area = _offset(_union([Polygon(q) for q in z.polygons]), -ZONE_INSET)
            house = houses_by_lot.get(y.lot)
            woods = area.difference(_offset(house, params.back_woods_depth)) \
                if z.name == "BackLawn" and house is not None else Polygon()
            lawn = area.difference(woods)
            for _ in range(r.randint(0, params.yard_trees_max)):
                size = _size(r, "yard")
                for _ in range(TRIES):
                    q = _random_point(r, lawn)
                    if q is not None and add(r, entity, "yard", q, zone, size):
                        break
            fill(r, entity, "woods", woods, params.woods_spacing, zone)

    # Open space: woods where it is wide enough and back from the road; parkland elsewhere.
    for piece in sorted((p for p in ground if p.name.startswith("OpenSpace/")), key=lambda p: p.name):
        area = _offset(_union([Polygon(q) for q in piece.polygons]), -ZONE_INSET)
        wide = area.buffer(-WOODS_MIN_WIDTH / 2).buffer(WOODS_MIN_WIDTH / 2)   # opening: drops strips
        woods = wide.intersection(area).difference(pave_edge)
        zone = f"Terrain/{piece.name}"
        entity = f"open/{piece.name}"
        r = stream(params.seed, f"trees/{entity}")
        fill(r, entity, "woods", woods, params.woods_spacing, zone)
        fill(r, entity, "parkland", area.difference(woods), params.parkland_spacing, zone)
    return _models(params.seed, trees, keys)


def _models(seed: int, trees: list[Tree], keys: list[str]) -> list[Tree]:
    """Give each placed tree a library model: variant, uniform scale to its height, turn and
    lean. The crown becomes the model's, never wider than the room reserved at placement."""
    lib = library()
    specs = {sp: Spec(variants=len(lib[sp]), lean_max_deg=LEAN_MAX, repeat_radius=REPEAT_RADIUS)
             for sp in sorted(set(SPECIES_FOR.values()))}
    items = [Item(k, SPECIES_FOR[t.shape], t.position, context=t.kind) for k, t in zip(keys, trees)]
    out = []
    for key, t, pick in zip(keys, trees, assign(seed, "trees/models", items, specs)):
        proto = lib[pick.kind][pick.variant]
        scale = t.height / proto.height
        r = stream(seed, f"trees/tint/{key}")
        b, w = _step(r.uniform(*TINT_BRIGHTNESS), *TINT_BRIGHTNESS), _step(r.uniform(-TINT_WARMTH, TINT_WARMTH), -TINT_WARMTH, TINT_WARMTH)
        kr, kg, kb = leaf_scale(LIBRARY_SPECIES[pick.kind])
        reach = proto.crown_reach * scale + t.height * math.sin(math.radians(pick.lean_deg))
        out.append(replace(t, crown_diameter=round(proto.crown_diameter * scale, 3), crown_reach=round(reach, 3),
                           species=pick.kind,
                           variant=pick.variant, scale=round(scale, 4), yaw_deg=round(pick.yaw_deg, 3),
                           lean_deg=round(pick.lean_deg, 3), lean_dir_deg=round(pick.lean_dir_deg, 3),
                           tint=(round(kr * b * (1 + w), 4), round(kg * b, 4), round(kb * b * (1 - w), 4))))
    return out


def _step(x: float, lo: float, hi: float) -> float:
    """x in [lo, hi] snapped to the centre of its bin, one of TINT_STEPS equal bins."""
    width = (hi - lo) / TINT_STEPS
    return lo + (min(int((x - lo) / width), TINT_STEPS - 1) + 0.5) * width


BUFFER_SEGS = 16           # shapely's default segments per quarter circle


def _offset(geom, distance: float):
    """geom grown (or, negative, shrunk) by at least |distance| everywhere. Shapely draws a
    buffer's round parts as chords inside the true circle, up to d * (1 - cos(pi / 4n))
    short (3 cm at 25 m), which let back-lot woods start 2 cm inside back_woods_depth.
    Scaling the distance by 1 / cos(pi / 4n) puts the chords on or outside the circle."""
    return geom.buffer(distance / math.cos(math.pi / (4 * BUFFER_SEGS)), quad_segs=BUFFER_SEGS)


def _size(r, kind: str) -> tuple[str, float, float]:
    """Form, height and the crown room to reserve (as a diameter): the species' furthest-
    reaching variant at this height, leaned as far as it may be."""
    (h0, h1), conifer = SIZES[kind]
    height = r.uniform(h0, h1)
    shape = "Conifer" if r.random() < conifer else "Broadleaf"
    return shape, height, 2 * reach_ratio(SPECIES_FOR[shape]) * height


def _random_point(r, area) -> Pt | None:
    if area.is_empty:
        return None
    x0, y0, x1, y1 = area.bounds
    for _ in range(20):
        p = (r.uniform(x0, x1), r.uniform(y0, y1))
        if area.contains(Point(p)):
            return p
    return None


def _near(trunks, p: Pt, d: float) -> bool:
    k = int(math.ceil(d / TRUNK_GAP))
    gx, gy = int(p[0] // TRUNK_GAP), int(p[1] // TRUNK_GAP)
    return any(math.dist(p, q) < d for dx in range(-k, k + 1) for dy in range(-k, k + 1)
               for q in trunks.get((gx + dx, gy + dy), ()))


def check_trees(net: StreetNetwork, yards: list[Yard], ground: list[Piece], houses: list[House],
                trees: list[Tree]) -> list[str]:
    """Each trunk stands in its zone, off paving, apart from other trunks; crowns clear houses."""
    problems = []
    zones = {f"Lots/Lot_{y.lot:04d}/Ground/{z.name}": _union([Polygon(q) for q in z.polygons])
             for y in yards for z in y.zones}
    zones.update({f"Terrain/{p.name}": _union([Polygon(q) for q in p.polygons]) for p in ground})
    paved = _union([road_surface(net)] + [Polygon(p) for y in yards for z in y.zones if z.name in ("Drive", "Walk")
                                          for p in z.polygons])
    built = [built_area(h) for h in houses]
    house_tree = STRtree(built)
    pts = [Point(t.position) for t in trees]
    trunk_tree = STRtree(pts)
    for i, (t, pt) in enumerate(zip(trees, pts)):
        where = f"{t.kind} tree at ({t.position[0]:.1f}, {t.position[1]:.1f})"
        if t.shape not in SHAPES or t.height <= 0 or t.crown_diameter <= 0:
            problems.append(f"{where}: bad shape or size")
        if t.species not in library() or not 0 <= t.variant < len(library()[t.species]):
            problems.append(f"{where}: no library model {t.species} v{t.variant}")
        if t.zone not in zones or not zones[t.zone].contains(pt):
            problems.append(f"{where}: not inside {t.zone}")
        if pt.distance(paved) < EDGE_CLEAR - 1e-6:
            problems.append(f"{where}: on or next to paving")
        reach = t.crown_reach or t.crown_diameter / 2           # blockouts have no measured reach
        if any(pt.distance(built[j]) < reach - 1e-6 for j in house_tree.query(pt.buffer(reach))):
            problems.append(f"{where}: crown runs into a house")
        if any(j != i and pt.distance(pts[j]) < TRUNK_GAP - 1e-6 for j in trunk_tree.query(pt.buffer(TRUNK_GAP))):
            problems.append(f"{where}: trunk within {TRUNK_GAP} m of another")
    return problems
