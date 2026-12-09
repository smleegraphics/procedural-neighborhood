"""Curbs, gutters and shoulders as swept profiles along the road edge (v2 road).

Each Curb or Shoulder verge piece (ground.py) touches the road along one or more stretches of
its outline; each stretch becomes a run: a line along the road edge, walked with the road on
its right, so the verge lies to its left. Houdini sweeps a cross-section (PROFILES) along every
run (nbhd::yard_layout, scripts/edits/yard_curbs.py). Per point, the run carries the road's
height there and the profile's scale:

- height: the curb's face rises from the road (grade.road_z) to the verge (0): CURB_REVEAL, less
  where the road climbs to the map edge; DROP_REVEAL in front of a drive, easing over
  DROP_TRANSITION either side (a depressed curb); ramps have no curb (the curb cut, ground.py);
- joints: a shallow groove every JOINT[style] metres (granite pieces ~2 m, concrete 10 ft);
- a concrete curb's gutter pan: GUTTER_WIDTH of concrete on the road along the curb, a few mm
  up, darker towards the curb (where water runs);
- a curbless lane's shoulder: grass sloping from the road up to the verge.

`grime` on the profile points (1 clean, lower darker) multiplies the material's tint (usd_looks).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

from .geom import Pt
from .grade import CURB_REVEAL, DROP_REVEAL, DROP_TRANSITION, Grade, curb_reveal, road_z
from .lots import road_surface
from .street_edge import CURB_WIDTH, SHOULDER_WIDTH, StreetEdge
from .streets import StreetNetwork

ON_EDGE = 1e-3             # metres: an outline vertex this close to the road surface lies on its edge
BELOW = 0.05               # metres: a curb's face starts this far below the road, so no gap shows at the road edge
GUTTER_WIDTH = 0.45        # metres of concrete gutter pan along a concrete curb (12-24 in typical)
GUTTER_LIFT = 0.003        # metres above the road: no z-fighting with the asphalt at street-camera distances
JOINT = {"granite": 2.0, "concrete": 3.05}   # metres between joints (granite pieces; 10 ft contraction joints)
GROOVE = 0.008             # metres: a joint's groove width along the curb
# A section swept round a run vertex turning by theta overshoots it on the inside by u x tan(theta / 2),
# u its reach across the run (the gutter pan's 0.45 m: 22 mm at a return's 5.6-degree arc step). A
# segment shorter than that folds the faces back (flipped faces, seed 8 / postwar 4: groove and
# merged stations a few mm from a return's arc vertices). So a turning vertex keeps every other
# station that far off (_fold_free drops the lesser of two turns too close together; the run moves
# a few mm at most), and a joint's groove slides along the run, up to JOINT_SHIFT, to stay clear.
RUN_MIN_STEP = 0.001       # metres: no two stations closer (a zero-length segment has no direction)
JOINT_SHIFT = 0.1          # metres a joint may slide off its spacing to clear a turning vertex
GROOVE_SCALE = 0.96        # a joint's section, shrunk towards the curb's foot (a ~6 mm dip on top)
DROP_TOL = 0.05            # metres: how far into a drive's drop zone a run point must lie to count
# Cross-sections: (u across, metres back from the road edge; v up, metres above the road at a
# full CURB_REVEAL; grime). Run left = +u. Heights scale with the point's reveal / CURB_REVEAL.
# Curbs and shoulders are closed (the sweep caps them where a run ends, at a ramp's curb cut);
# their back and foot lie under the verge, whose skirt (sops.cook_yards) shows where the curb
# is lowered. The gutter is an open strip.
PROFILES: dict[str, list[tuple[float, float, float]]] = {
    # Granite: a sawn top, near-vertical face with a small arris (Street View, Dec 5).
    "granite": [(0.0, -BELOW, 0.55), (0.0, 0.0, 0.6), (0.002, 0.142, 0.9), (0.008, 0.15, 1.0), (CURB_WIDTH, 0.15, 1.0),
                (CURB_WIDTH, -BELOW, 1.0)],
    # Concrete: a battered face (25 mm over the reveal) and a rounded nose (PennDOT-style plain curb).
    "concrete": [(0.0, -BELOW, 0.55), (0.0, 0.0, 0.6), (0.020, 0.125, 0.85), (0.026, 0.141, 0.95),
                 (0.034, 0.148, 1.0), (0.046, 0.15, 1.0), (CURB_WIDTH, 0.15, 1.0), (CURB_WIDTH, -BELOW, 1.0)],
    # The gutter pan, on the road (negative u): darkest at the curb, where the water line runs.
    "gutter": [(-GUTTER_WIDTH, 0.0, 0.9), (-0.15, 0.0, 0.8), (-0.03, 0.0, 0.62), (0.0, 0.0, 0.55)],
    # A curbless lane's shoulder: the road edge up to the verge (scaled by the full reveal).
    "shoulder": [(0.0, -BELOW, 0.8), (0.0, 0.0, 0.85), (SHOULDER_WIDTH, 0.15, 1.0), (SHOULDER_WIDTH, -BELOW, 1.0)],
}
CLOSED = {"granite", "concrete", "shoulder"}
SOLID_ZONES = ("Curb", "Shoulder")   # run meshes swept from a CLOSED profile: solids standing on the ground (a Gutter is an open pan, ground)
RUN_ZONES = SOLID_ZONES + ("Gutter",)   # every mesh swept along runs
PROFILE_IDS = {name: i for i, name in enumerate(PROFILES)}


@dataclass(frozen=True)
class Run:
    name: str                  # the mesh it joins: Verge/Road_007/Curb, .../Gutter, .../Shoulder
    zone: str                  # Curb | Gutter | Shoulder
    surface: str               # granite | concrete | verge_grass
    profile: str               # a PROFILES key
    points: list[tuple[float, float, float]]   # x, y, the road's height there
    scale: list[tuple[float, float]]           # the section's (across, up) scale at each point
    lift: float = 0.0          # metres the whole section sits above the road (the gutter)


def plan_curbs(net: StreetNetwork, edges: list[StreetEdge], ground: list, grade: Grade, params=None) -> list[Run]:
    """Every curb, gutter and shoulder run, in piece then outline order (deterministic)."""
    pavement = road_surface(net)
    runs: list[Run] = []
    for piece in ground:
        zone = piece.zone
        if zone not in ("Curb", "Shoulder"):
            continue
        road = int(piece.name.split("/")[1].split("_")[1])
        style = "shoulder" if zone == "Shoulder" else edges[road].curb_style
        for poly in piece.polygons:
            for line in road_edge_runs(poly, pavement):
                runs += _runs_along(piece.name, zone, piece.kind, style, line, grade)
    return runs


def road_edge_runs(polygon: list[Pt], pavement) -> list[list[Pt]]:
    """The stretches of a counter-clockwise outline that lie on the road's edge, each in outline
    order (the verge piece on the left, the road on the right)."""
    ring = list(polygon)
    n = len(ring)
    on = shapely.distance(pavement, shapely.points(np.array(ring))) < ON_EDGE
    edge = [bool(on[i] and on[(i + 1) % n]) for i in range(n)]       # edge i: ring[i] → ring[i+1]
    if all(edge):
        return [ring + [ring[0]]]
    start = next(i for i in range(n) if not edge[i])                # begin just after a non-road edge
    out, cur = [], []
    for k in range(1, n + 1):
        i = (start + k) % n
        if edge[i]:
            if not cur:
                cur = [ring[i]]
            cur.append(ring[(i + 1) % n])
        elif cur:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return [r for r in out if LineString(r).length > 0.05]


def _drop_spans(line: LineString, grade: Grade) -> list[tuple[float, float]]:
    """Stretches of the run (from, to, in metres along it) in front of a drive."""
    if grade.drops.is_empty or not line.intersects(grade.drops.buffer(DROP_TOL)):
        return []
    spans = []
    for part in shapely.get_parts(line.intersection(grade.drops.buffer(DROP_TOL))):
        if part.length < DROP_TOL:
            continue
        s = sorted(line.project(Point(c)) for c in part.coords)
        spans.append((s[0], s[-1]))
    return sorted(spans)


def _turn(a: Pt, v: Pt, b: Pt) -> float:
    h0 = math.atan2(v[1] - a[1], v[0] - a[0]); h1 = math.atan2(b[1] - v[1], b[0] - v[0])
    return abs((h1 - h0 + math.pi) % (2 * math.pi) - math.pi)


def _fold_free(pts: list[Pt], reach: float) -> list[Pt]:
    """The run's vertices, less those too close to a neighbour for a section reaching `reach`
    across to turn round both (each needs reach x tan(turn / 2) of segment): of two such, the
    smaller turn goes (the line moves by under a segment's length x sin(turn), a few mm)."""
    v = [tuple(p) for p in pts]
    v = [p for i, p in enumerate(v) if i == 0 or math.dist(p, v[i - 1]) >= RUN_MIN_STEP]
    while len(v) > 2:
        need = [0.0] + [reach * math.tan(_turn(v[i - 1], v[i], v[i + 1]) / 2) for i in range(1, len(v) - 1)] + [0.0]
        bad = next((i for i in range(len(v) - 1) if math.dist(v[i], v[i + 1]) < need[i] + need[i + 1]), None)
        if bad is None:
            break
        inner = [k for k in (bad, bad + 1) if 0 < k < len(v) - 1]
        del v[min(inner, key=lambda k: need[k])]
    return v


def _runs_along(piece_name: str, zone: str, surface: str, style: str, pts: list[Pt], grade: Grade) -> list[Run]:
    reach = max(abs(u) for name in ((style, "gutter") if style == "concrete" else (style,)) for u, *_ in PROFILES[name])
    pts = _fold_free(pts, reach)
    line = LineString(pts)
    L = line.length
    spans = _drop_spans(line, grade) if zone == "Curb" else []
    joint = JOINT.get(style)
    verts = [round(line.project(Point(p)), 6) for p in pts]
    # each vertex's clearance: its own overshoot (no other station closer)
    clear = [0.0] + [reach * math.tan(_turn(pts[i - 1], pts[i], pts[i + 1]) / 2) for i in range(1, len(pts) - 1)] + [0.0]
    def free(t: float, pad: float = 0.0) -> bool:
        return all(abs(t - tv) >= max(c, RUN_MIN_STEP) + pad for tv, c in zip(verts, clear))
    extra = sorted({round(min(max(t, 0.0), L), 6) for a, b in spans for t in (a - DROP_TRANSITION, a, b, b + DROP_TRANSITION)})
    kept = sorted(set(verts))
    for t in extra:                                # drive drops: a vertex near one stands for it
        if free(t) and all(abs(t - k) >= RUN_MIN_STEP for k in kept):
            kept.append(t)
            kept.sort()
    grooves = []
    if joint:
        for k in range(1, int(L / joint) + 1):
            for d in sorted(np.arange(-JOINT_SHIFT, JOINT_SHIFT + 1e-9, 0.001), key=abs):
                g = round(joint * k + float(d), 6)
                if GROOVE / 2 + RUN_MIN_STEP < g < L - GROOVE / 2 - RUN_MIN_STEP and free(g, GROOVE / 2) and \
                        all(abs(g - t) >= GROOVE / 2 + RUN_MIN_STEP for t in kept):
                    grooves.append(g)
                    break
    s = np.array(sorted(kept + [round(g + d, 6) for g in grooves for d in (-GROOVE / 2, 0.0, GROOVE / 2)]))
    xy = np.array([line.interpolate(t).coords[0] for t in s])
    rz = road_z(grade, xy[:, 0], xy[:, 1])
    if zone == "Shoulder":
        up = np.maximum(-rz, 0.0) / CURB_REVEAL                      # from the road up to the verge
    else:
        full = curb_reveal(grade, xy[:, 0], xy[:, 1])
        reveal = full.copy()
        for a, b in spans:
            gap = np.maximum(np.maximum(a - s, s - b), 0.0)           # metres outside the drive's span
            w = np.clip(1.0 - gap / DROP_TRANSITION, 0.0, 1.0)
            reveal = np.minimum(reveal, full + (DROP_REVEAL - full) * w)
        up = reveal / CURB_REVEAL
    across = np.ones_like(s)
    if grooves:
        g = np.array(grooves)
        on_groove = np.min(np.abs(s[:, None] - g[None, :]), axis=1) < 1e-6
        across[on_groove] = GROOVE_SCALE
        up = up * across
    points = [(float(x), float(y), float(z)) for (x, y), z in zip(xy, rz)]
    scale = [(round(float(a), 5), round(float(u), 5)) for a, u in zip(across, up)]
    road = piece_name.rsplit("/", 1)[0]
    out = [Run(piece_name, zone, surface, style, points, scale)]
    if style == "concrete":
        out.append(Run(f"{road}/Gutter", "Gutter", "concrete", "gutter", points, [(1.0, 1.0)] * len(points), GUTTER_LIFT))
    return out


def check_curbs(runs: list[Run], grade: Grade) -> list[str]:
    """Every curb point sits on the road edge at the road's height, and no reveal is negative
    or taller than a full curb."""
    problems = []
    for r in runs:
        xy = np.array([p[:2] for p in r.points])
        d = shapely.distance(grade.pavement, shapely.points(xy))
        if np.max(d) > 0.01:
            problems.append(f"{r.name}: {np.max(d):.3f} m off the road edge")
        if any(u < 0 or u > 1.0 + 1e-6 for _, u in r.scale):
            problems.append(f"{r.name}: a reveal outside 0..{CURB_REVEAL} m")
        if not all(math.isfinite(z) for _, _, z in r.points):
            problems.append(f"{r.name}: a height that isn't a number")
    return problems


def gutter_areas(runs: list[Run]) -> dict[str, float]:
    """Each Gutter mesh's plan area (m², by mesh name): its pan, GUTTER_WIDTH on the road side
    (the right) of its runs. Gutters are swept from runs only, so no ground piece lists them."""
    out: dict[str, float] = {}
    for r in runs:
        if r.zone == "Gutter":
            pan = LineString([p[:2] for p in r.points]).buffer(-GUTTER_WIDTH, single_sided=True, join_style="mitre")
            out[r.name] = out.get(r.name, 0.0) + pan.area
    return out
