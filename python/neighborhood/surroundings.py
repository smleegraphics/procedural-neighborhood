"""Surroundings v0: what lies past the map edge, so no camera ever sees the world end
(docs/PLAN.md §4.4).

Three rings around the generated map, measured as distance d from the map rectangle:

- **Mid ring** (0 < d < TREE_LINE): flat ground in the map's own lawn material (`split_ground`,
  `ground_look`: the textured grass the map's open space uses, same st density), the map's roads running on past the edge,
  each with a cul-de-sac-sized turning circle `net.exit_turnaround` past the edge (where through
  traffic turns round, `turning_circle`; past the near ring of full trees, so they hide it), a few
  simple houses along them, and trees thickening into a solid tree line. The extensions are
  pavement: `road_extensions` and `extension_markings` are authored with the map's roads (layout
  layer, /World/Roads/Extensions) so they get the same asphalt look and painted lines.
- **Tree line** at d = TREE_LINE: a closed band, taller than any camera, standing just
  behind the densest trees. With the ground continuous up to it, every line of sight
  that starts below the horizon ends on ground, a tree or the band (`check_surroundings`).
- **Far ring** (TREE_LINE < d < FAR): ground rising into low rolling hills, wooded.

Ring trees are tree-library models: real ones within `surroundings_near` of the map edge
(parallax, depth and LiDAR, shadows onto the map), low-detail stand-ins (each library model's /Lowpoly) behind
them, so the ring's cost does not grow with the library's detail (§4.4, Sam Dec 5).

Distance haze: every surface past the tree line, and the band, carries its own un-hazed colour (displayColor) and a haze weight
(0..1, from the distance); one material blends the colour towards a haze colour that the
environment layer sets, so a time-of-day change never rewrites the surroundings. Trees are
not hazed (weight under 0.08 inside the tree line).

Coordinates: plan metres, x east, y north, z up, origin at the map centre.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from shapely.prepared import prep

from .grade import RING_ROAD_Z
from .ground import KINDS as GROUND_KINDS
from .house_materials import wall_colors
from .params import LayoutParams
from .rng import stream
from .streets import DOUBLE_GAP, EDGE_INSET, LINE_WIDTH, MARKED, MARKING_SURFACE, StreetNetwork, _SIDES, _edge_side, map_box
from .tree_library import SPECIES as LIBRARY_SPECIES, leaf_color, leaf_scale
from .trees import LEAN_MAX, REPEAT_RADIUS, SPECIES_FOR, TINT_BRIGHTNESS, TINT_WARMTH, Tree, library
from .variety import Item, Spec, assign
from .yard_textures import Look, pick_looks

RGB = tuple[float, float, float]
Vec = tuple[float, float, float]

TREE_LINE = 400.0          # m past the map edge: the closed tree-line band
TREE_LINE_BEHIND = 8.0     # m: the band stands this far behind the last row of trees
FAR = 5000.0               # m past the map edge: where the ground ends
HILLS_START = 450.0        # m: ground flat up to here (just past the tree line), then rising
HILLS_FULL = 1600.0        # m: hills at full height from here out
RINGS = (0.0, 25.0, 60.0, 120.0, 200.0, 300.0, TREE_LINE, HILLS_START, 700.0, 1000.0, 1400.0,
         2000.0, 2800.0, 3800.0, FAR)          # ground mesh rings, m past the edge
ANGLES = 192               # ground and band vertices per ring (plus the four map corners)
BAND_TOP = (13.0, 20.0)    # m: tree-line band height range (lumpy top)
GROUND_DROP = 0.02         # m: the ring's ground sits this far below map level, so the road extensions,
                           # at map level and flush with the map's roads (no step at the edge), lie above it
ROAD_RUN = TREE_LINE + 30  # m: roads run on this far past the edge, ending inside the tree line
EXT_OVERLAP = 0.5          # m: an extension starts this far inside the map before the box cut, so float error at the slant can't open a gap
VERGE = 4.0                # m: no trees or houses this close to a road extension's edge
TURN_ARC_POINTS = 24       # segments per side arc of a turning circle
HOUSE_STEP = (30.0, 42.0)  # m between ring houses along a road
HOUSE_SETBACK = (8.0, 16.0)  # m from the road edge to the house front
HOUSE_SIZE = ((9.0, 13.0), (8.0, 11.0), (6.5, 9.0))   # width, depth, height ranges, m
HOUSE_GAP = 4.0            # m between ring houses
TREE_SPACING = 10.0        # m: mid-ring tree grid
BAND_TREE_SPACING = 6.0    # m: grid in the last BAND_DEPTH before the tree line (crowns overlap)
BAND_DEPTH = 35.0
TREE_HEIGHT = (13.0, 24.0)
CONIFER_SHARE = 0.25
RING_SPECIES: tuple[str, ...] = tuple(sorted(set(SPECIES_FOR.values())))   # library species the ring uses
# The tree line (the canopy seen from afar) is the ring trees' leaves at their calibrated colour,
# mixed as the ring plants them (CONIFER_SHARE). v0's flat (0.20, 0.33, 0.14) was 2.3x their
# luminance (Dec 7).
FOREST_COLOR: RGB = tuple(round((1 - CONIFER_SHARE) * b + CONIFER_SHARE * c, 4) for b, c in zip(
    leaf_color(LIBRARY_SPECIES[SPECIES_FOR["Broadleaf"]]), leaf_color(LIBRARY_SPECIES[SPECIES_FOR["Conifer"]])))
GRASS_COLOR: RGB = GROUND_KINDS["OpenSpace"][1]   # the SOP preview's flat colour; the USD uses the lawn material
# The mid ring's ground is the map's open-space grass: its zone and surface pick the same
# material, tint and label the map's open space gets (usd_looks.dress_ring_ground).
GROUND_ZONE = "OpenSpace"
GROUND_SURFACE = GROUND_KINDS[GROUND_ZONE][0]
GROUND_OWNER = "Surroundings"   # its own look owner (tint and texture offset), like a lot or a verge
WALL_COLORS: tuple[RGB, ...] = wall_colors()      # the near houses' wall finishes, on average


@dataclass(frozen=True)
class Surface:
    """A mesh: points (x, y, z), faces as point indices counter-clockwise seen from above
    (from the map side, for the band), and colours per face ("uniform") or per point
    ("vertex": blends smoothly across faces, for the haze gradient on the ground)."""
    name: str                       # under Surroundings/: Ground, TreeLine, Roads/Road_007_End
    points: list[Vec]
    faces: list[tuple[int, ...]]
    colors: list[RGB] | None        # None: no colour of its own (roads, like the map's); never hazed
    interpolation: str = "uniform"  # uniform (per face) | vertex (per point)
    haze: list[float] | None = None  # haze weight 0..1, same interpolation as colors

    def face_color(self, k: int) -> RGB | None:
        if self.colors is None:
            return None
        if self.interpolation == "uniform":
            return self.colors[k]
        cs = [self.colors[i] for i in self.faces[k]]
        return tuple(sum(c[j] for c in cs) / len(cs) for j in range(3))


@dataclass(frozen=True)
class RingHouse:
    position: tuple[float, float]   # footprint centre
    heading: float                  # degrees, counter-clockwise from +x: the way the front faces
    width: float                    # along the front
    depth: float
    height: float                   # ridge
    wall_color: RGB


@dataclass(frozen=True)
class Surroundings:
    ground: Surface
    tree_line: Surface
    roads: list[Surface]
    houses: list[RingHouse]
    trees: list[Tree]               # library models; near_trees / deep_trees split them
    band_tops: list[float]          # tree-line height at each band angle (for checks)
    angles: list[float]             # the shared ring angles, radians
    half_size: tuple[float, float]  # map half width, half depth
    near: float                     # m past the edge: real models up to here, proxies behind
    house_haze: float               # haze weight of the ring houses (one value: they stand 0-370 m out)
    ground_look: Look               # the mid ring's lawn: variant, tint, texture offset (yard_textures)


def near_trees(s: Surroundings) -> list[Tree]:
    return [t for t in s.trees if edge_distance(*t.position, s.half_size) <= s.near]


def deep_trees(s: Surroundings) -> list[Tree]:
    return [t for t in s.trees if edge_distance(*t.position, s.half_size) > s.near]


def scene_files(s: Surroundings) -> dict[str, str]:
    """{scene path: repo path under assets/} for every file the ring trees reference: the library
    models (and their textures), the whole tree for the near trees and its LOWPOLY stand-in for
    the deep ones. The export records these (scene_assets.record_assets) so write() copies them
    and makes paths relative."""
    from . import tree_library
    return tree_library.scene_files((t.species, t.variant) for t in s.trees)


# --- the rings ------------------------------------------------------------------------------

def edge_distance(x: float, y: float, half: tuple[float, float]) -> float:
    """Distance from the map rectangle (0 inside)."""
    return math.hypot(max(abs(x) - half[0], 0.0), max(abs(y) - half[1], 0.0))


def ring_point(theta: float, d: float, half: tuple[float, float]) -> tuple[float, float]:
    """Where the ray from the map centre at angle theta is d metres past the map edge.
    The offset rectangle is convex, so the ray crosses it exactly once."""
    c, s = math.cos(theta), math.sin(theta)
    r0 = min(half[0] / abs(c) if abs(c) > 1e-12 else math.inf, half[1] / abs(s) if abs(s) > 1e-12 else math.inf)
    if d == 0.0:
        return r0 * c, r0 * s
    lo, hi = r0, r0 + 2 * d + 1
    for _ in range(60):
        mid = (lo + hi) / 2
        if edge_distance(mid * c, mid * s, half) < d:
            lo = mid
        else:
            hi = mid
    r = (lo + hi) / 2
    return r * c, r * s


def ring_angles(half: tuple[float, float]) -> list[float]:
    """ANGLES even steps plus the four map corners, so ring 0 is exactly the map outline."""
    corner = math.atan2(half[1], half[0])
    extra = [corner, math.pi - corner, math.pi + corner, 2 * math.pi - corner]
    return sorted(set([2 * math.pi * i / ANGLES for i in range(ANGLES)] + extra))


def _wave(theta: float, phases: list[float], terms) -> float:
    """0..1, periodic in theta (whole-number frequencies)."""
    total = sum(w for _, w in terms)
    return 0.5 + 0.5 * sum(w * math.sin(f * theta + phases[i]) for i, (f, w) in enumerate(terms)) / total


def _smooth(a: float, b: float, x: float) -> float:
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)


def haze_weight(d: float, params: LayoutParams, half: tuple[float, float]) -> float:
    """How far a colour d metres past the map edge blends towards the haze colour, seen from a
    viewer midway into the map: 1 - exp(-distance / haze_distance)."""
    return round(1.0 - math.exp(-(d + min(half) / 2) / params.haze_distance), 4)


def _quads(rings: list[list[int]], close: bool = True) -> list[tuple[int, ...]]:
    """Quads between consecutive rings of point indices, counter-clockwise seen from above."""
    faces = []
    for inner, outer in zip(rings, rings[1:]):
        n = len(inner)
        for i in range(n if close else n - 1):
            j = (i + 1) % n
            faces.append((inner[i], outer[i], outer[j], inner[j]))
    return faces


def _ground(half, angles, params, phases) -> Surface:
    points, rings = [], []
    for d in RINGS:
        ring = []
        for th in angles:
            x, y = ring_point(th, d, half)
            h = params.hill_height * _smooth(HILLS_START, HILLS_FULL, d) * (
                0.6 + 0.4 * _wave(th + d / 900, phases, ((3, 0.5), (7, 0.3), (13, 0.2))))
            ring.append(len(points))
            points.append((round(x, 3), round(y, 3), round(h - GROUND_DROP, 3)))
        rings.append(ring)
    colors = [GRASS_COLOR if d <= TREE_LINE else FOREST_COLOR for d in RINGS for _ in angles]
    weights = [haze_weight(d, params, half) for d in RINGS for _ in angles]
    return Surface("Ground", points, _quads(rings), colors, "vertex", weights)


def split_ground(g: Surface, n: int) -> tuple[Surface, Surface]:
    """The ground in two meshes at the tree line (ring TREE_LINE of RINGS; `n` points per ring):
    `Ground`, the flat mid ring inside it, which takes the map's lawn material (no colour or haze
    of its own), and `FarGround`, the hills behind it, coloured and hazed. They share the tree-line
    ring's points, so the join has no gap; the band and its trees stand on it."""
    k = RINGS.index(TREE_LINE)
    near_faces, cut = g.faces[:k * n], k * n           # _quads: n faces per pair of rings, ring by ring
    near = Surface("Ground", g.points[:(k + 1) * n], near_faces, None)
    far = Surface("FarGround", g.points[cut:], [tuple(i - cut for i in f) for f in g.faces[k * n:]],
                  g.colors[cut:] if g.colors else None, g.interpolation, g.haze[cut:] if g.haze else None)
    return near, far


def _tree_line(half, angles, params, phases) -> tuple[Surface, list[float]]:
    d = TREE_LINE + TREE_LINE_BEHIND
    lo, hi = BAND_TOP
    tops = [round(lo + (hi - lo) * _wave(th, phases, ((60, 0.5), (110, 0.3), (23, 0.2))), 3) for th in angles]
    points, base, top = [], [], []
    for th, h in zip(angles, tops):
        x, y = ring_point(th, d, half)
        base.append(len(points)); points.append((round(x, 3), round(y, 3), -0.5))   # into the ground: no gap
        top.append(len(points)); points.append((round(x, 3), round(y, 3), h))
    faces = [(base[i], top[i], top[(i + 1) % len(angles)], base[(i + 1) % len(angles)])   # facing the map
             for i in range(len(angles))]
    return Surface("TreeLine", points, faces, [FOREST_COLOR] * len(faces), "uniform",
                   [haze_weight(d, params, half)] * len(faces)), tops


def road_ends(net: StreetNetwork, half) -> list[tuple[int, str, tuple[float, float], tuple[float, float], float]]:
    """Map roads ending on the map edge: (road id, Start|End, end point, outward direction, width)."""
    out = []
    for rd in net.roads:
        if rd.closed or len(rd.points) < 2:
            continue
        for tag, end, prev in (("Start", rd.points[0], rd.points[1]), ("End", rd.points[-1], rd.points[-2])):
            on_edge = abs(abs(end[0]) - half[0]) < 0.5 or abs(abs(end[1]) - half[1]) < 0.5
            if not on_edge:
                continue
            dx, dy = end[0] - prev[0], end[1] - prev[1]
            n = math.hypot(dx, dy)
            out.append((rd.id, tag, (end[0], end[1]), (dx / n, dy / n), rd.width))
    return out


def turning_circle(end, u, net: StreetNetwork) -> tuple[float, float]:
    """Centre of the turning circle on a road extension: a paved disc the size of an in-map
    cul-de-sac bulb, centred on the road's axis `net.exit_turnaround` past the edge. Through
    traffic leaving the map turns round in it (mobility.build_mobility)."""
    d = net.exit_turnaround
    return (end[0] + u[0] * d, end[1] + u[1] * d)


def turnaround_problems(net: StreetNetwork) -> list[str]:
    """The turning circle must lie wholly past the map edge and before the road's end."""
    r, d = net.bulb_radius, net.exit_turnaround
    if d - r < 0 or d + r > ROAD_RUN:
        return [f"exit turnaround {d:g} m: its {r:g} m disc must lie between the map edge and the road's end ({ROAD_RUN:g} m)"]
    return []


def turnaround_warnings(net: StreetNetwork, near: float) -> list[str]:
    """Not an error, a look: the turning circle should lie wholly inside the band of full ring
    trees (`near`, params.surroundings_near); past it only low-detail proxies stand round the disc."""
    r, d = net.bulb_radius, net.exit_turnaround
    if d + r > near:
        return [f"exit turnaround {d:g} m reaches past the full ring trees ({near:g} m): low-detail proxies "
                f"stand round its disc; set Exit Turnaround to at most {near - r:g} m or Near Ring to at least {d + r:g} m"]
    return []


def _road(rid, tag, end, u, width, net: StreetNetwork) -> tuple[Surface, Polygon]:
    """The road running on past the edge with its turning circle: a piece up to the circle, the
    disc (cut square across where it meets the road, so no two faces overlap), a quad on. The
    map's own road (lots.road_surface) ends exactly on the map edge however slanted the exit
    (streets.run_past_edge, cut by the map box), so the first piece is the road carried on from far
    enough inside the map to cover its whole width at the edge (EXT_OVERLAP past the slant), cut
    by the same box: the two share the edge line, with neither a gap nor an overlap. (Cut by the
    road's outline instead, their coinciding sides left zero-width tongues that broke unions.)
    Returns the surface and its outline."""
    bulb_radius = net.bulb_radius
    vx, vy = -u[1] * width / 2, u[0] * width / 2
    c = turning_circle(end, u, net)
    d = math.dist(end, c)
    a = math.sqrt(bulb_radius ** 2 - (width / 2) ** 2)     # where the road's edges meet the circle
    stations = [0.0, d - a, d + a, ROAD_RUN]
    at = lambda t, side: (end[0] + u[0] * t + side * vx, end[1] + u[1] * t + side * vy)
    pts, faces = [], []

    def face(poly):
        faces.append(tuple(range(len(pts), len(pts) + len(poly))))
        pts.extend((round(x, 3), round(y, 3), RING_ROAD_Z) for x, y in poly)

    n = _SIDES[_edge_side(net, end)][0]                 # the edge's outward normal
    cos = abs(u[0] * n[0] + u[1] * n[1])
    back = width / 2 * math.sqrt(max(1.0 - cos * cos, 0.0)) / cos + EXT_OVERLAP     # the slant, then a margin
    first = Polygon([at(-back, -1), at(stations[1], -1), at(stations[1], 1), at(-back, 1)]).difference(map_box(net))
    for piece in getattr(first, "geoms", [first]):
        if piece.area > 1e-3:                               # not the slivers along the shared end line
            face(list(orient(piece, 1.0).exterior.coords)[:-1])
    # The disc minus the two caps the quads cover: counter-clockwise, the far chord, the left
    # arc, the near chord, the right arc; the chord ends are the quads' own corners.
    b = math.asin(width / 2 / bulb_radius)
    n_arc = TURN_ARC_POINTS

    def arc(a0, a1):
        return [(c[0] + bulb_radius * (math.cos(t) * u[0] - math.sin(t) * u[1]),
                 c[1] + bulb_radius * (math.cos(t) * u[1] + math.sin(t) * u[0]))
                for t in (a0 + (a1 - a0) * k / n_arc for k in range(1, n_arc))]
    face([at(stations[2], -1), at(stations[2], 1)] + arc(b, math.pi - b)
         + [at(stations[1], 1), at(stations[1], -1)] + arc(math.pi + b, 2 * math.pi - b))
    face([at(stations[2], -1), at(stations[3], -1), at(stations[3], 1), at(stations[2], 1)])
    outline = unary_union([LineString([end, at(ROAD_RUN, 0)]).buffer(width / 2, cap_style=2),
                           Point(c).buffer(bulb_radius, 32)])
    return Surface(extension_name(rid, tag), pts, faces, None), outline


def extension_name(rid: int, tag: str) -> str:
    """A road extension's mesh, under /World/Roads (layout layer, with the map's roads)."""
    return f"Extensions/Road_{rid:03d}_{tag}"


def road_extensions(net: StreetNetwork) -> list[tuple[Surface, Polygon]]:
    """Every map road that meets the map edge, run on past it with its turning circle: (surface,
    outline), in road order. A pure function of the network, so the layout layer (its pavement)
    and the surroundings plan (houses and trees kept off it, traffic) build the same thing."""
    return [_road(rid, tag, end, u, width, net) for rid, tag, end, u, width in road_ends(net, (net.width / 2, net.depth / 2))]


def extension_markings(net: StreetNetwork) -> list[tuple[str, str, list[Polygon]]]:
    """The painted lines of each marked road carried on along its extension, as the map paints
    them (streets.road_markings: same kinds per road class, offsets, width), from the edge up to
    the turning circle: (name under /World/Roads, surface, pieces)."""
    roads = {rd.id: rd for rd in net.roads}
    out = []
    for rid, tag, end, u, width in road_ends(net, (net.width / 2, net.depth / 2)):
        stop = net.exit_turnaround - net.bulb_radius - LINE_WIDTH     # the lines end before the disc begins
        if stop <= 0:
            continue
        line = LineString([end, (end[0] + u[0] * stop, end[1] + u[1] * stop)])
        half = DOUBLE_GAP / 2 + LINE_WIDTH / 2
        offsets = {"centre": (half, -half), "edge": (width / 2 - EDGE_INSET, -(width / 2 - EDGE_INSET))}
        for kind in MARKED[roads[rid].cls]:
            pieces = [line.offset_curve(d).buffer(LINE_WIDTH / 2, cap_style="flat") for d in offsets[kind]]
            out.append((f"Extensions/Markings/Road_{rid:03d}_{tag}_{kind.capitalize()}", MARKING_SURFACE[kind], pieces))
    return out


def house_footprint(h: RingHouse) -> Polygon:
    a = math.radians(h.heading)
    fx, fy, sx, sy = math.cos(a), math.sin(a), -math.sin(a), math.cos(a)    # front normal, along the front
    hd, hw = h.depth / 2, h.width / 2
    c = h.position
    return Polygon([(c[0] + i * hd * fx + j * hw * sx, c[1] + i * hd * fy + j * hw * sy)
                    for i, j in ((1, 1), (-1, 1), (-1, -1), (1, -1))])


def plan_surroundings(net: StreetNetwork, params: LayoutParams) -> Surroundings:
    half = (params.map_width / 2, params.map_depth / 2)
    r = stream(params.seed, "surroundings")
    phases = [r.uniform(0, 2 * math.pi) for _ in range(6)]
    angles = ring_angles(half)
    ground = _ground(half, angles, params, phases[:3])
    tree_line, tops = _tree_line(half, angles, params, phases[3:])
    map_area = Polygon([(-half[0], -half[1]), (half[0], -half[1]), (half[0], half[1]), (-half[0], half[1])])

    roads, corridors = [], []
    for surf, outline in road_extensions(net):
        roads.append(surf)
        corridors.append(outline.buffer(VERGE, join_style=2))
    blocked = unary_union(corridors + [map_area.buffer(3.0, join_style=2)]) if corridors else map_area.buffer(3.0, join_style=2)

    houses, footprints = [], []
    for rid, tag, end, u, width in road_ends(net, half):
        for side in (1, -1):
            hr = stream(params.seed, f"surroundings/houses/Road_{rid:03d}_{tag}/{side}")   # own stream per road side (12d)
            s = hr.uniform(*HOUSE_STEP) / 2
            while s < ROAD_RUN - 60:
                w, dpt, ht = (hr.uniform(*rng_) for rng_ in HOUSE_SIZE)
                off = width / 2 + hr.uniform(*HOUSE_SETBACK) + dpt / 2
                nx, ny = -u[1] * side, u[0] * side                 # away from the road on this side
                c = (end[0] + u[0] * s + nx * off, end[1] + u[1] * s + ny * off)
                h = RingHouse((round(c[0], 3), round(c[1], 3)), round(math.degrees(math.atan2(-ny, -nx)), 3),
                              round(w, 3), round(dpt, 3), round(ht, 3), hr.choice(WALL_COLORS))
                fp = house_footprint(h)
                if not fp.intersects(blocked) and all(fp.distance(o) >= HOUSE_GAP for o in footprints):
                    houses.append(h)
                    footprints.append(fp)
                s += hr.uniform(*HOUSE_STEP)
    no_trees = prep(unary_union([blocked] + [f.buffer(3.0) for f in footprints]))

    spots: list[tuple[str, str, str, tuple[float, float], float]] = []    # key, kind, shape, position, height
    lim = (half[0] + TREE_LINE, half[1] + TREE_LINE)

    def grid(spacing, keep, d_lo, d_hi, kind, zone):
        ny_, nx_ = int(2 * lim[1] / spacing), int(2 * lim[0] / spacing)
        for j in range(ny_ + 1):
            rr = stream(params.seed, f"surroundings/{zone}/row{j:03d}")   # own stream per grid row (12d)
            for i in range(nx_ + 1):
                # rounded before the tests, so the stored position is the one tested
                x = round(-lim[0] + i * spacing + rr.uniform(-0.4, 0.4) * spacing, 3)
                y = round(-lim[1] + j * spacing + rr.uniform(-0.4, 0.4) * spacing, 3)
                d = edge_distance(x, y, half)
                roll, shape_roll, hroll = rr.random(), rr.random(), rr.uniform(*TREE_HEIGHT)
                if not (d_lo < d <= d_hi) or roll > keep or no_trees.contains(Point(x, y)):
                    continue
                spots.append((f"{zone}/{j:03d}_{i:03d}", kind, "Conifer" if shape_roll < CONIFER_SHARE else "Broadleaf",
                              (x, y), round(hroll, 3)))

    grid(TREE_SPACING, params.ring_tree_cover, 0.0, TREE_LINE - BAND_DEPTH, "ring", "RingTrees")
    grid(BAND_TREE_SPACING, 1.0, TREE_LINE - BAND_DEPTH, TREE_LINE, "tree_line", "TreeLineTrees")
    trees = _models(params.seed, spots)
    look = pick_looks(params.seed, [(GROUND_OWNER, GROUND_SURFACE, (0.0, 0.0))])[f"{GROUND_OWNER}/{GROUND_SURFACE}"]
    return Surroundings(ground, tree_line, roads, houses, trees, tops, angles, half, params.surroundings_near,
                        haze_weight(ROAD_RUN / 2, params, half), look)


def _models(seed: int, spots) -> list[Tree]:
    """A library model per ring tree, as trees.py gives the map's trees: the variety module
    picks variant, turn and lean (same specs, own stream); uniform scale to the tree's height;
    a leaf tint = the species' calibration (leaf_scale) x the same brightness and warmth
    ranges, drawn from the tree's own stream."""
    lib = library()
    specs = {sp: Spec(variants=len(lib[sp]), lean_max_deg=LEAN_MAX, repeat_radius=REPEAT_RADIUS) for sp in RING_SPECIES}
    items = [Item(key, SPECIES_FOR[shape], pos) for key, _, shape, pos, _ in spots]
    out = []
    for (key, kind, shape, pos, height), pick in zip(spots, assign(seed, "surroundings/models", items, specs)):
        proto = lib[pick.kind][pick.variant]
        scale = height / proto.height
        tr = stream(seed, f"surroundings/tint/{key}")
        b, w = tr.uniform(*TINT_BRIGHTNESS), tr.uniform(-TINT_WARMTH, TINT_WARMTH)
        kr, kg, kb = leaf_scale(LIBRARY_SPECIES[pick.kind])
        out.append(Tree(kind, shape, pos, height, round(proto.crown_diameter * scale, 3), f"Surroundings/{key}",
                        species=pick.kind, variant=pick.variant, scale=round(scale, 4), yaw_deg=round(pick.yaw_deg, 3),
                        lean_deg=round(pick.lean_deg, 3), lean_dir_deg=round(pick.lean_dir_deg, 3),
                        tint=(round(kr * b * (1 + w), 4), round(kg * b, 4), round(kb * b * (1 - w), 4)),
                        crown_reach=round(proto.crown_reach * scale + height * math.sin(math.radians(pick.lean_deg)), 3)))
    return out


# --- checks ----------------------------------------------------------------------------------

def edge_view_share(camera, s: Surroundings | None, half: tuple[float, float], samples: int = 24) -> float:
    """Share of a camera's rays that go below the horizon and reach nothing: past the map
    with no surroundings, or over the tree line. A grid of samples x samples rays, plus, in
    each column, the ray just under the horizon: the sliver where an edge shows, far too
    thin for any grid. Ignores houses and trees, so it is an upper bound."""
    m = camera.matrix
    X, Y, Z, T = m[0:3], m[4:7], m[8:11], m[12:15]
    a = camera.aperture_mm[0] / 2 / camera.focal_length_mm
    b = camera.aperture_mm[1] / 2 / camera.focal_length_mm
    rays = []
    for i in range(samples):
        u = (i + 0.5) / samples * 2 - 1
        rays += [(u, (j + 0.5) / samples * 2 - 1) for j in range(samples)]
        if abs(Y[2]) > 1e-12:                               # where this column crosses the horizon
            v = (Z[2] - u * a * X[2]) / (b * Y[2])
            v -= 1e-4 * math.copysign(1.0, b * Y[2])       # just below it
            if -1 <= v <= 1:
                rays.append((u, v))
    void = sum(_ray_escapes(T, [-Z[k] + u * a * X[k] + v * b * Y[k] for k in range(3)], s, half) for u, v in rays)
    return void / len(rays)


def _ray_escapes(T, d, s: Surroundings | None, half) -> bool:
    if d[2] >= 0:
        return False                                        # sky
    t = -T[2] / d[2]
    band_d = TREE_LINE + TREE_LINE_BEHIND
    if edge_distance(T[0] + t * d[0], T[1] + t * d[1], half) <= (0.0 if s is None else band_d):
        return False                                        # lands on the map or the flat mid ring
    if s is None:
        return True
    lo, hi = 0.0, t                                         # where the ray crosses the band
    for _ in range(50):
        mid = (lo + hi) / 2
        if edge_distance(T[0] + mid * d[0], T[1] + mid * d[1], half) < band_d:
            lo = mid
        else:
            hi = mid
    th = math.atan2(T[1] + lo * d[1], T[0] + lo * d[0]) % (2 * math.pi)
    return T[2] + lo * d[2] > band_top_at(s, th)


def band_top_at(s: Surroundings, theta: float) -> float:
    """Tree-line height at angle theta: the lower of the two neighbouring band vertices."""
    a = s.angles
    k = next((i for i in range(len(a)) if a[i] > theta), 0)
    return min(s.band_tops[k - 1], s.band_tops[k])


def check_surroundings(net: StreetNetwork, s: Surroundings, cameras, params: LayoutParams) -> list[str]:
    problems = []
    half = s.half_size
    g = s.ground
    n = len(s.angles)
    # Ground: ring 0 is the map outline (corners included); every ring lies outside the last; reaches FAR.
    for i in range(n):
        x, y, _ = g.points[i]
        if abs(edge_distance(x, y, half)) > 1e-3 or (abs(abs(x) - half[0]) > 1e-3 and abs(abs(y) - half[1]) > 1e-3):
            problems.append(f"ground ring 0 point {i} is not on the map edge")
            break
    for corner in ((half[0], half[1]), (-half[0], half[1]), (-half[0], -half[1]), (half[0], -half[1])):
        if not any(math.dist(corner, p[:2]) < 1e-3 for p in g.points[:n]):
            problems.append(f"ground misses the map corner {corner}")
    for k in range(1, len(RINGS)):
        for i in range(n):
            a, b = g.points[(k - 1) * n + i], g.points[k * n + i]
            if edge_distance(b[0], b[1], half) <= edge_distance(a[0], a[1], half):
                problems.append(f"ground ring {k} doesn't lie outside ring {k - 1} at angle {i}")
                break
    if min(edge_distance(p[0], p[1], half) for p in g.points[-n:]) < FAR - 1:
        problems.append("ground stops short of the far distance")
    want = len(g.faces) if g.interpolation == "uniform" else len(g.points)
    if len(g.faces) != (len(RINGS) - 1) * n or len(g.colors or []) != want:
        problems.append("ground faces or colours missing")
    # Tree line: closed, and taller than every camera.
    if len(s.tree_line.faces) != n:
        problems.append("tree line isn't closed")
    top = min(s.band_tops)
    high = max((c.matrix[14] for c in cameras), default=0.0)
    if top <= high + 1.0:
        problems.append(f"tree line {top:.1f} m isn't taller than the highest camera ({high:.1f} m)")
    # Roads: one extension per map road end on the edge, starting there and heading outwards,
    # its turning circle wholly past the edge (and, as a look, inside the full ring trees: turnaround_warnings).
    problems += turnaround_problems(net)
    ends = road_ends(net, half)
    names = {r.name for r in s.roads}
    for rid, tag, end, u, _ in ends:
        if extension_name(rid, tag) not in names:
            problems.append(f"road {rid} meets the map edge at its {tag.lower()} but doesn't run on")
        if edge_distance(end[0] + u[0], end[1] + u[1], half) <= 0:
            problems.append(f"road {rid} {tag.lower()} runs back into the map")
    corridors = [LineString([e, (e[0] + u[0] * ROAD_RUN, e[1] + u[1] * ROAD_RUN)]).buffer(w / 2, cap_style=2)
                 for _, _, e, u, w in ends]
    roads = unary_union(corridors) if corridors else Polygon()
    # Houses and trees: outside the map, off the roads, inside the tree line, apart.
    fps = [house_footprint(h) for h in s.houses]
    map_area = Polygon([(-half[0], -half[1]), (half[0], -half[1]), (half[0], half[1]), (-half[0], half[1])])
    for h, fp in zip(s.houses, fps):
        if fp.intersects(map_area) or fp.intersects(roads):
            problems.append(f"ring house at {h.position} is on the map or a road")
    for i, a in enumerate(fps):
        if any(a.distance(b) < HOUSE_GAP - 1e-6 for b in fps[i + 1:]):
            problems.append(f"ring houses closer than {HOUSE_GAP} m at {s.houses[i].position}")
    blocked = prep(unary_union([roads] + fps))
    lib = library()
    for t in s.trees:
        if t.species not in RING_SPECIES or not 0 <= t.variant < len(lib[t.species]):
            problems.append(f"ring tree at {t.position} has no library model ({t.species} v{t.variant})")
            break
    for surf in [s.ground, s.tree_line]:
        n = len(surf.faces) if surf.interpolation == "uniform" else len(surf.points)
        if surf.haze is None or len(surf.haze) != n or not all(0.0 <= w <= 1.0 for w in surf.haze):
            problems.append(f"{surf.name}: haze weights missing or outside 0..1")
    for t in s.trees:
        d = edge_distance(*t.position, half)
        if not 0 < d <= TREE_LINE or blocked.contains(Point(t.position)):
            problems.append(f"ring tree at {t.position} is on the map, a road, a house or past the tree line")
            break
    # Every camera: nothing below the horizon reaches empty space.
    seen = [(c.lot, c.name) for c in cameras if edge_view_share(c, s, half, samples=12) > 0]
    if seen:
        problems.append(f"{len(seen)} cameras see past the surroundings, e.g. lot {seen[0][0]} {seen[0][1]}")
    return problems
