"""Cars and people v1 (docs/PLAN.md §4.5, layer 2): who is where, and their motion over the loop.

- Households: each house lot owns 1-3 cars and 1-4 people (seeded). A share of the cars is
  home, parked in the lot's driveway slots, nearest the garage first; the rest are away.
- Kerbside: a share of the legal kerb spaces (mobility) holds a parked car (visitors, no owner).
- Car classes with real sizes (vehicles.py), weighted by the car_mix_* settings; a driveway
  car is one that fits its slot.
- Driving cars: away household cars first, then through traffic. Each gets a closed route in
  the lane graph and a speed profile whose lap divides `loop_seconds`; the timetable picks its
  phase so it never comes within another car's safety gap (motion.py).
- Walkers: household members walking out from their door along the walk graph and back, waiting
  at crossings for the cars (motion.py).

Every household, car and walker draws from its own random stream (rule 12d). Placement of movers
is in a seeded order that is stable per item, so adding or removing one leaves the others' draws
alone; only a mover that would have met the changed one can move to another phase.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString
from shapely.ops import substring, Point
from shapely.strtree import STRtree

from .yards import WALK_WIDTH
from . import motion as mo
from .geom import Pt
from .lots import road_surface
from .mobility import CAR_LENGTH, CAR_WIDTH, PAVEMENT_TOL, Mobility, car_footprint, pose_on, standing  # noqa: F401 (standing: re-exported)
from .params import LayoutParams
from .rng import stream, sub_seed
from .streets import StreetNetwork
from .surroundings import house_footprint
from .trees import EDGE_CLEAR
from .vehicles import CAR_CLASSES, CarClass, class_weights, pick_class

CARS_PER_HOUSEHOLD = {1: 0.30, 2: 0.55, 3: 0.15}
PEOPLE_PER_HOUSEHOLD = {1: 0.25, 2: 0.35, 3: 0.20, 4: 0.20}
CAR_SPEED_BAND = mo.CAR_SPEED_BAND
WALK_BAND = mo.WALK_BAND
PERSON_RADIUS = mo.PERSON_RADIUS
CLEAR_TOL = 0.01           # metres: a walker's body may touch something standing by this much (sampling, rounding)
ROUTE_TRIES = 300
FACING_TOL = 25.0          # degrees between heading and direction of travel (a car's nose swings out of a tight turn)
CAR_CANDIDATES = 4         # route attempts per driving car before it gives way to the next candidate
CLASS_RANK = {"local": 0, "collector": 1, "arterial": 2}
# Car paint: neutrals (white, black, grey, silver) then colours, as US car colour surveys show.
NEUTRAL_PAINT = ((0.85, 0.85, 0.83), (0.05, 0.05, 0.06), (0.45, 0.46, 0.48), (0.62, 0.63, 0.65))
COLOR_PAINT = ((0.45, 0.05, 0.05), (0.08, 0.15, 0.35), (0.20, 0.25, 0.22), (0.30, 0.22, 0.15))
CAR_COLORS = NEUTRAL_PAINT + COLOR_PAINT
PERSON_COLORS = ((0.80, 0.18, 0.15), (0.20, 0.40, 0.85), (0.95, 0.80, 0.20), (0.92, 0.92, 0.90),
                 (0.95, 0.50, 0.15), (0.15, 0.65, 0.65), (0.90, 0.45, 0.60))   # shirts: bright, to read against lawns


@dataclass(frozen=True)
class Route:
    kind: str                      # cycle (cars) | outback (walkers)
    edges: tuple[int, ...]         # lane-graph edges (cycle) or walk edges out from the start (outback)
    reversed_: tuple[bool, ...]    # walk edges: travelled end → start
    length: float                  # metres moved per lap (outback: there and back)
    lap_s: float                   # seconds per lap; divides loop_seconds
    speed: float                   # m/s: mean speed while moving on the map
    wait_s: float = 0.0            # cycle: extra seconds per lap waited at stop lines (fits the loop)
    factor: float = 1.0            # cycle: desired speed / limit
    stops: int = 0                 # cycle: stop signs per lap; outback: crossings waited at


@dataclass(frozen=True)
class Samples:
    """Motion over the loop, one entry per key (time k / sample_hz, k = 0 .. loop x hz)."""
    x: tuple[float, ...]
    y: tuple[float, ...]
    heading: tuple[float, ...]     # degrees, unwrapped
    spin: dict[str, tuple[float, ...]] | None = None   # cars: spin per wheel (FL FR RL RR), degrees
    steer_left: tuple[float, ...] = ()
    steer_right: tuple[float, ...] = ()
    speed: tuple[float, ...] = ()  # m/s


@dataclass(frozen=True)
class Agent:
    name: str                      # scene-relative prim name
    kind: str                      # car | person
    state: str                     # parked | driving | walking
    owner: int | None              # household lot; None = through traffic or kerbside visitor
    position: Pt                   # at time 0
    heading: float                 # degrees, counter-clockwise from +x, at time 0
    slot: int | None = None        # parked: the parking slot
    color: tuple[float, float, float] = (0.5, 0.5, 0.5)
    route: Route | None = None
    distance: float = 0.0          # where on the route at time 0, metres from its start
    car_class: str | None = None
    size: tuple[float, float] = (CAR_LENGTH, CAR_WIDTH)   # footprint length, width
    phase: float = 0.0             # movers: seconds into the lap at time 0
    motion: Samples | None = None


@dataclass(frozen=True)
class Household:
    lot: int
    cars: int
    people: int
    cars_home: int


def _pick(r, weights: dict[int, float]) -> int:
    u, acc = r.random(), 0.0
    for k, w in weights.items():
        acc += w
        if u < acc:
            return k
    return list(weights)[-1]


def _rng(seed: int, *key):
    """The stream for one entity and purpose, e.g. ("lot", 88) or ("walker", 88, 1, "route")."""
    return stream(seed, "/".join(("traffic",) + tuple(str(k) for k in key)))


def _order(seed: int, kind: str, items):
    """`items` in a seeded order that is stable per item: adding or removing one item leaves
    the relative order of all the others unchanged (unlike shuffling the whole list)."""
    return sorted(items, key=lambda it: (sub_seed(seed, f"traffic/{kind}/" + "/".join(map(str, it))), it))


def _household(seed: int, lot: int, cars_home_share: float) -> tuple[int, int, int]:
    r = _rng(seed, "lot", lot)
    cars, people = _pick(r, CARS_PER_HOUSEHOLD), _pick(r, PEOPLE_PER_HOUSEHOLD)
    home = sum(r.random() < cars_home_share for _ in range(cars))
    return cars, people, home


def _paint(r, params: LayoutParams):
    return r.choice(NEUTRAL_PAINT) if r.random() < params.car_paint_neutral_share else r.choice(COLOR_PAINT)


def _times(params: LayoutParams) -> np.ndarray:
    n = round(params.loop_seconds * params.sample_hz)
    return np.arange(n + 1) / params.sample_hz


def _tup(a, nd=4):
    return tuple(round(float(v), nd) for v in a)


def stop_lines(net: StreetNetwork, m: Mobility) -> dict[int, float]:
    """Lane -> distance along it of its stop line, for lanes that end at a stop sign.

    Also every off-map turnaround, at the end of its turning circle: the car gives way before
    rejoining the road. A car may wait longer at any stop line if its lap needs it (motion.fit_profile).

    Rule: at a junction, an approach stops if its road class is below the highest class there
    (minor road meets major road), or if every road there is the same class and it isn't an
    arterial (all-way stop, usual on local and collector streets here). The line is CROSSWALK_HALF
    before the crosswalk over the lane, or at the lane's end if there's no crosswalk.
    """
    cls = {rd.id: rd.cls for rd in net.roads}
    lanes = m.lanes()
    at: dict[int, list] = {}
    for e in lanes:
        at.setdefault(e.end_node, []).append(e)
        at.setdefault(e.start_node, []).append(e)
    crossings = [w.line for w in m.walks if w.kind == "crossing"]
    tree = STRtree(crossings) if crossings else None
    out = {}
    for n in m.nodes:
        if n.kind != "junction" or n.id not in at:
            continue
        ranks = [CLASS_RANK[cls[e.road]] for e in at[n.id]]
        top = max(ranks)
        for e in at[n.id]:
            if e.end_node != n.id:
                continue
            r = CLASS_RANK[cls[e.road]]
            if not (r < top or (r == top and top < CLASS_RANK["arterial"])):
                continue
            line = e.line
            s = line.length - 0.5
            if tree is not None:
                for j in tree.query(line):
                    hit = line.intersection(crossings[j])
                    if hit.is_empty:
                        continue
                    pts = [hit] if hit.geom_type == "Point" else [g for g in getattr(hit, "geoms", []) if g.geom_type == "Point"]
                    for p in pts:
                        s = min(s, line.project(p) - mo.CROSSWALK_HALF)
            out[e.id] = max(s, 0.5)
    # Off-map turnarounds stop where they rejoin the road, at the end of the turning circle
    # (mobility._lollipop: the last point is the entry lane's start, the one before it the fillet's end).
    for e in m.edges:
        if e.kind == "offmap":
            out[e.id] = LineString(e.points[:-1]).length
    return out


def plan_traffic(net: StreetNetwork, houses, m: Mobility, params: LayoutParams) -> tuple[list[Household], list[Agent]]:
    from .scene import car_name, kerb_car_name, parked_car_name, person_name
    seed = params.seed
    weights = class_weights(params)
    slots_by_lot: dict[int, list] = {}
    for s in m.slots:
        if s.kind == "drive":
            slots_by_lot.setdefault(s.lot, []).append(s)
    households, agents = [], []
    away: list[tuple[int, int]] = []               # (lot, car index in the household)
    for h in sorted(houses, key=lambda h: h.lot):
        cars, people, home = _household(seed, h.lot, params.cars_home_share)
        slots = sorted(slots_by_lot.get(h.lot, []), key=lambda s: s.index)
        parked = 0
        for k in range(min(home, len(slots))):
            s = slots[k]
            c = pick_class(_rng(seed, "parked", h.lot, k, "class"), weights, lambda c, s=s: c.length <= s.length)
            if c is None:
                break
            agents.append(Agent(parked_car_name(h.lot, k), "car", "parked", h.lot, s.position, s.heading, slot=s.id,
                                color=_paint(_rng(seed, "parked", h.lot, k, "color"), params),
                                car_class=c.name, size=(c.length, c.width)))
            parked += 1
        away += [(h.lot, k) for k in range(parked, cars)]   # cars with no free slot are away too
        households.append(Household(h.lot, cars, people, parked))

    kerb = [s for s in m.slots if s.kind == "kerb"]
    for s in sorted(kerb, key=lambda s: (s.road, s.index)):
        r = _rng(seed, "kerb", s.road, s.index)
        if r.random() >= params.kerb_parked_share:
            continue
        c = pick_class(r, weights, lambda c, s=s: c.length <= s.length)
        if c is None:
            continue
        agents.append(Agent(kerb_car_name(s.road, s.index), "car", "parked", None, s.position, s.heading, slot=s.id,
                            color=_paint(r, params), car_class=c.name, size=(c.length, c.width)))
    parked_shapes = [(a.position, a.heading, a.size[0], a.size[1]) for a in agents]

    times = _times(params)
    loop = params.loop_seconds
    stops = stop_lines(net, m)
    bodies: list[mo.Body] = []

    # Driving cars: away household cars first, then through traffic.
    away = _order(seed, "away", away)
    lanes = [e for e in m.lanes() if e.line.length > 3 * CAR_LENGTH]
    route_times = _RouteTimes(m, stops, params.car_speed_scale)
    placed = 0
    cand = 0
    while lanes and placed < params.moving_cars and cand < params.moving_cars * CAR_CANDIDATES:
        i = cand
        cand += 1
        owner = away[placed][0] if placed < len(away) else None
        r = _rng(seed, "car", i)
        c = pick_class(_rng(seed, "car", i, "class"), weights)
        fit = _car_route(r, m, lanes, stops, route_times, c, params)
        if fit is None:
            continue
        route, tr, pr = fit
        pr_r = _rng(seed, "car", i, "phase")
        for _ in range(mo.PHASE_TRIES):
            phase = pr_r.uniform(0, pr.lap)
            smp = mo.car_samples(tr, pr, c, phase, times, loop)
            zone, mask = mo.zone_points(tr, smp["s"] % tr.length, smp["v"], nose(c))
            body = mo.Body(np.stack([smp["x"], smp["y"]], -1), np.radians(smp["h"]), c.length, c.width,
                           zone, mask)
            if mo.static_conflict(body, parked_shapes) or any(mo.conflicts(body, b) for b in bodies):
                continue
            bodies.append(body)
            d = float(smp["s"][0] % tr.length)
            agents.append(Agent(car_name(placed), "car", "driving", owner,
                                (round(float(smp["x"][0]), 3), round(float(smp["y"][0]), 3)), round(float(smp["h"][0]), 3),
                                color=_paint(_rng(seed, "car", i, "color"), params), route=route, distance=round(d, 3),
                                car_class=c.name, size=(c.length, c.width), phase=round(phase, 4),
                                motion=Samples(_tup(smp["x"]), _tup(smp["y"]), _tup(smp["h"], 3),
                                               {w: _tup(a_, 2) for w, a_ in smp["spin"].items()}, _tup(smp["steer_l"], 3),
                                               _tup(smp["steer_r"], 3), _tup(smp["v"], 3))))
            placed += 1
            break
    car_bodies = list(bodies)

    # Walkers: household members, out from their door and back, waiting at crossings.
    doors = {w.lot: w for w in m.walks if w.kind == "frontwalk"}
    walkers_from = _order(seed, "walker", [(hh.lot, k) for hh in households for k in range(hh.people)
                                            if hh.lot in doors])
    nb = m.walk_neighbours()
    reach = _walk_reach(m, nb)
    busy = _crossing_busy(m, car_bodies, params)
    placed = 0
    for lot, k in walkers_from:
        if placed >= params.walkers:
            break
        route = _walk_route(_rng(seed, "walker", lot, k, "route"), m, nb, reach, doors[lot], params)
        if route is None:
            continue
        wp = mo.walk_path(m, route)
        r = _rng(seed, "walker", lot, k, "phase")
        for _ in range(mo.PHASE_TRIES):
            phase = r.uniform(0, loop)
            tl = mo.walk_timeline(wp, loop, phase, busy, params.sample_hz)
            if tl is None:
                continue
            speed, waits, knots = tl
            if not (1 - WALK_BAND) * params.walk_speed <= speed <= (1 + WALK_BAND) * params.walk_speed:
                continue
            smp = mo.walk_samples(wp, knots, phase, times, loop)
            body = mo.Body(np.stack([smp["x"], smp["y"]], -1), np.radians(smp["h"]), 2 * PERSON_RADIUS,
                           2 * PERSON_RADIUS)
            if mo.static_conflict(body, parked_shapes) or any(mo.conflicts(body, b) for b in bodies):
                continue
            bodies.append(body)
            rt = Route("outback", route.edges, route.reversed_, round(2 * wp.length, 3), float(loop), round(speed, 4),
                       stops=sum(w > 0 for w in waits))
            agents.append(Agent(person_name(placed), "person", "walking", lot,
                                (round(float(smp["x"][0]), 3), round(float(smp["y"][0]), 3)), round(float(smp["h"][0]), 3),
                                color=_rng(seed, "walker", lot, k, "color").choice(PERSON_COLORS),
                                route=rt, distance=round(float(smp["d"][0]), 3), size=(2 * PERSON_RADIUS, 2 * PERSON_RADIUS),
                                phase=round(phase, 4),
                                motion=Samples(_tup(smp["x"]), _tup(smp["y"]), _tup(smp["h"], 3))))
            placed += 1
            break
    return households, agents


def _crossing_busy(m: Mobility, cars: list, params: LayoutParams):
    """busy(walk edge, global start time, duration): is any car in that crosswalk (± CROSS_CLEAR)
    at any key in the window? Cached per crossing as a boolean per key over the loop."""
    n = round(params.loop_seconds * params.sample_hz)
    cache: dict[int, np.ndarray] = {}

    def table(e: int) -> np.ndarray:
        if e not in cache:
            w = m.walks[e]
            (x0, y0), (x1, y1) = w.points[0], w.points[-1]
            c = np.tile([(x0 + x1) / 2, (y0 + y1) / 2], (n, 1))
            h = np.full(n, math.atan2(y1 - y0, x1 - x0))
            L = math.hypot(x1 - x0, y1 - y0)
            occ = np.zeros(n, bool)
            for b in cars:
                occ |= mo._obb_overlap(b.c[:n], b.h[:n], b.length, b.width, c, h,
                                             L, 2 * (mo.CROSSWALK_HALF + mo.CROSS_CLEAR))
            cache[e] = occ
        return cache[e]

    def busy(e: int, t0: float, dur: float) -> bool:
        occ = table(e)
        k0 = math.floor(t0 * params.sample_hz)
        k1 = math.ceil((t0 + dur) * params.sample_hz)
        return bool(occ[np.arange(k0, k1 + 1) % n].any())
    return busy


# --- car routes --------------------------------------------------------------------------

def nose(c: CarClass) -> float:
    """Rear axle to front bumper: the route is the rear axle's path (motion: bicycle model) and
    the axles sit wheelbase / 2 either side of the body centre (agents_usd.wheel_position)."""
    return c.wheelbase / 2 + c.length / 2


ROUTE_WANDER = (0.1, 0.6)  # share of the loop's time a route wanders before it may head back
LAP_MARGIN = 0.05          # the lap estimate's error (motion.EST_*: within 5 % on 94 % of routes), kept off each end of the band


class _RouteTimes:
    """Estimated drive times on the lane graph at the limit (motion.edge_seconds, stop_seconds),
    for sizing routes before their tracks are built. A step is an edge entered from the one
    before it (a turn from a standstill at a stop loses nothing more), its stop included, as
    [seconds, stops]."""

    def __init__(self, m: Mobility, stops: dict[int, float], scale: float):
        self.m, self.stops = m, stops
        self.drive = {}
        for e in m.edges:
            lim = e.speed_limit * scale
            halt = mo.stop_seconds(lim, e.line.length) if e.id in stops else 0.0
            for from_stop in (False, True):
                self.drive[e.id, from_stop] = np.array([mo.edge_seconds(e.points, lim, from_stop) + halt, float(e.id in stops)])
        self.pred: dict[int, list[int]] = {}
        for e in m.edges:
            for n in e.next:
                self.pred.setdefault(n, []).append(e.id)
        self._back: dict[int, tuple[dict[int, np.ndarray], dict[int, int]]] = {}
        self.unfit: set[frozenset[int]] = set()   # loops fit_profile turned down: not built again

    def step(self, prev: int, e: int) -> np.ndarray:
        return self.drive[e, prev in self.stops]

    def back(self, start: int) -> tuple[dict[int, np.ndarray], dict[int, int]]:
        """Per edge, the quickest estimated way from its end round to `start` (start's own step
        included) and the next edge on it: one search on the reversed graph."""
        if start not in self._back:
            best: dict[int, np.ndarray] = {}
            via: dict[int, int] = {}
            heap = []
            for x in self.pred.get(start, []):
                if x != start:
                    v = self.step(x, start)
                    heapq.heappush(heap, (v[0], x, start, v))
            while heap:
                _, x, nxt, v = heapq.heappop(heap)
                if x in best:
                    continue
                best[x], via[x] = v, nxt
                for w in self.pred.get(x, []):
                    if w != start and w not in best:
                        u = v + self.step(w, x)
                        heapq.heappush(heap, (u[0], w, x, u))
            self._back[start] = (best, via)
        return self._back[start]


def _fits_loop(lap: np.ndarray, loop: float) -> bool:
    """Can a route with this estimated lap ([seconds at the limit, stops]) divide the loop, less
    the estimate's error: tuned within the speed band, or waiting up to STOP_WAIT_MAX at each
    stop (motion.fit_profile)? Speed tuning is assumed to scale the lap; where it hardly does
    (short lanes between stops) fit_profile rejects the route and _car_route doesn't build it again."""
    t, n = lap
    lo, hi = t * (1 - CAR_SPEED_BAND + LAP_MARGIN), max(t * (1 + CAR_SPEED_BAND - LAP_MARGIN), (t + n * mo.STOP_WAIT_MAX) * (1 - LAP_MARGIN))
    k = max(1, math.floor(loop / lo))
    return lo <= loop / k <= hi


def _car_route(r, m: Mobility, lanes, stops: dict[int, float], times: _RouteTimes, cls: CarClass, params: LayoutParams):
    """A closed route through the lane graph, and its track and speed profile fitted to the
    loop; None if no fit was found in ROUTE_TRIES.

    Routes are sized by estimated drive time (_RouteTimes): a route wanders at random for a
    share of the loop (ROUTE_WANDER), then stops at the first edge from which its time so far
    and the quickest way back make a lap that can divide the loop. Through an exit that counts
    the turnaround by its real time, turning circle and stop included."""
    loop = params.loop_seconds
    for _ in range(ROUTE_TRIES):
        start = r.choice(lanes)
        back, via = times.back(start.id)
        wander = r.uniform(*ROUTE_WANDER) * loop
        path, t, e = [start.id], np.zeros(2), start.id
        while True:
            if t[0] >= wander and e in back and _fits_loop(t + back[e], loop):
                break
            if t[0] * (1 + LAP_MARGIN) > loop or not m.edges[e].next:
                path = None                    # wandered past any lap that fits
                break
            nxt = r.choice(m.edges[e].next)
            if nxt == start.id:                # wandered back already: closed
                if t[0] >= wander and _fits_loop(t + times.step(e, nxt), loop):
                    e = None
                    break
                path = None
                break
            t += times.step(e, nxt)
            path.append(nxt)
            e = nxt
        if path is None:
            continue
        while e is not None and via[e] != start.id:
            e = via[e]
            path.append(e)
        if start.id not in m.edges[path[-1]].next:
            continue
        cycle = tuple(path)
        if frozenset(cycle) in times.unfit:
            continue
        factor = r.uniform(1 - CAR_SPEED_BAND, 1 + CAR_SPEED_BAND)
        tr = mo.build_track(m, cycle, {e: stops[e] for e in cycle if e in stops}, nose(cls))
        if params.car_speed_scale != 1.0:
            tr.limit = tr.limit * params.car_speed_scale
        pr = mo.fit_profile(tr, factor, loop)
        if pr is None:
            times.unfit.add(frozenset(cycle))
            continue
        f = pr.factor
        route = Route("cycle", cycle, tuple(False for _ in cycle), round(tr.length, 3), round(pr.lap, 6),
                      round(tr.length / max(pr.drive - len(tr.stops) * mo.STOP_DWELL, 1e-9), 4),
                      round(pr.wait * len(tr.stops), 4), round(f, 4), len(tr.stops))
        return route, tr, pr
    return None


# --- walk routes -------------------------------------------------------------------------

def _walk_reach(m: Mobility, nb) -> dict[tuple[int, int], float]:
    """(walk edge, node it arrives at) → the longest walk on from there without turning
    back on an edge; inf when the walk can go on for ever (it can reach a loop).

    Finite entries are exactly the dead-end branches. They are peeled off from the dead
    ends inwards: an arrival is finite once every way on from it is.
    """
    succ = {(w, n): [(w2, o2) for w2, o2 in nb[n] if w2 != w]
            for node in sorted(nb) for w, n in nb[node]}
    reach: dict[tuple[int, int], float] = {}
    pending = sorted(succ)
    while True:
        rest = []
        for key in pending:
            nxt = succ[key]
            if all(x in reach for x in nxt):
                reach[key] = max((m.walks[w2].line.length + reach[(w2, o2)] for w2, o2 in nxt), default=0.0)
            else:
                rest.append(key)
        if len(rest) == len(pending):
            break
        pending = rest
    for key in pending:
        reach[key] = math.inf
    return reach


def _turns_back_clear(m: Mobility, edges: list[int], w: int, node: int, need: float) -> bool:
    """Whether walking `need` metres of walk edge w from `node` (then turning round) keeps at
    least two keep-right offsets from every edge walked so far, apart from where it leaves
    `node`: so the keep-right lines either side of the path never meet."""
    gap = 2 * mo.KEEP_RIGHT
    line = m.walks[w].line
    if line.length - need <= gap:
        return False                               # would turn round at (or touching) the node
    if m.walks[w].ends[0] != node:
        line = LineString(line.coords[::-1])
    stretch = substring(line, gap, need)           # past the shared node
    return all(stretch.distance(m.walks[e].line) >= gap for e in edges)


def _walk_route(r, m: Mobility, nb, reach, door, params: LayoutParams) -> Route | None:
    """From the door, along the walk graph for half a lap, then back the same way.

    At each fork it picks at random among only the branches that can still cover the rest
    of the walk (by `reach`), so it never walks into a dead end too short to turn back
    from, and never back through a node it has passed (a path that touches itself has no
    keep-right line: motion._walked). It may head back towards one if it turns round on
    the way, with what it walks of that edge clear of the path so far (_turns_back_clear). `reach` allows revisits, so a draw can still run out
    of ways on; then there's no route and the caller tries the next walker. If no walk from
    the door is long enough for the drawn pace, it takes the longest one when that is still
    within the pace band.
    """
    door_node = door.ends[0]                       # the door end of the front walk

    def ways_on(node, last):
        return [(w, o, m.walks[w].line.length + reach[(w, o)]) for w, o in nb[node] if w != last]

    loop, walk = params.loop_seconds, params.walk_speed
    longest = max((x for _, _, x in ways_on(door_node, None)), default=0.0)
    pace = walk * r.uniform(1 - WALK_BAND, 1 + WALK_BAND)
    want = min(pace * (loop - 2 * mo.TURN_PAUSE) / 2, longest)
    speed = 2 * want / (loop - 2 * mo.TURN_PAUSE)
    if not (1 - WALK_BAND) * walk <= speed <= (1 + WALK_BAND) * walk:
        return None
    edges, rev, length, node, last = [], [], 0.0, door_node, None
    passed = {door_node}
    while want - length > 1e-9:
        need = want - length
        options = [(w, o) for w, o, far in ways_on(node, last) if far >= need - 1e-9
                   and (o not in passed or _turns_back_clear(m, edges, w, node, need))]
        if not options:
            return None
        w, o = r.choice(options)
        passed.add(o)
        edges.append(w)
        rev.append(m.walks[w].ends[0] != node)
        length += m.walks[w].line.length
        node, last = o, w
    return Route("outback", tuple(edges), tuple(rev), round(2 * want, 3), float(loop), round(speed, 4))


# --- checks ------------------------------------------------------------------------------

def check_traffic(net: StreetNetwork, m: Mobility, agents: list[Agent], params: LayoutParams,
                  surroundings, obstacles: list[tuple[str, object]]) -> list[str]:
    """Parked cars in their spaces; movers on closed routes that fit the loop, at plausible
    speeds, seamless at the wrap, cars on the pavement (the map's, and the surroundings' roads
    running on past the edge, turning circles included) and clear of the surroundings' trees
    (EDGE_CLEAR from a trunk) and houses, walkers on their walks (on the road only in
    crosswalks) and PERSON_RADIUS clear of everything standing (`obstacles`: standing());
    and nobody overlapping anybody at any key. Every key counts: nothing is
    ever hidden."""
    import shapely
    from shapely.geometry import Polygon
    problems = []
    slots = {s.id: s for s in m.slots}
    pavement = road_surface(net)
    n = round(params.loop_seconds * params.sample_hz) + 1
    beyond = [Polygon([r.points[i][:2] for i in f]) for r in surroundings.roads for f in r.faces]
    on_road = shapely.union_all([pavement] + beyond).buffer(PAVEMENT_TOL)
    shapely.prepare(on_road)
    ring_houses = shapely.union_all([house_footprint(h) for h in surroundings.houses] or [Point(1e9, 1e9)])
    shapely.prepare(ring_houses)
    trunks = np.array([t.position for t in surroundings.trees] or [(1e9, 1e9)], float)
    crossings = shapely.union_all([m.walks[w].line.buffer(mo.CROSSWALK_HALF) for w in range(len(m.walks))
                                   if m.walks[w].kind == "crossing"] or [Point(1e9, 1e9)])
    off_crossings = pavement.difference(crossings).buffer(-0.05)
    shapely.prepare(off_crossings)
    tracks = []                                   # (agent, centres (n,2), headings rad) for the overlap test
    obstacle_tree = STRtree([g for _, g in obstacles])
    for a in agents:
        where = f"{a.name} ({a.state})"
        L, W = a.size
        if a.state == "parked":
            s = slots.get(a.slot)
            if s is None or math.dist(s.position, a.position) > 1e-3 or s.lot != a.owner:
                problems.append(f"{where}: not in its parking space")
            elif L > s.length + 1e-6:
                problems.append(f"{where}: {L:.2f} m car in a {s.length:.2f} m space")
            c = np.tile(a.position, (n, 1)).astype(float)
            tracks.append((a, c, np.full(n, math.radians(a.heading))))
            continue
        rt, mt = a.route, a.motion
        if rt is None or mt is None:
            problems.append(f"{where}: no route or motion")
            continue
        if len(mt.x) != n:
            problems.append(f"{where}: {len(mt.x)} keys, want {n}")
            continue
        laps = params.loop_seconds / rt.lap_s
        if abs(laps - round(laps)) > 1e-6:
            problems.append(f"{where}: lap {rt.lap_s:.3f} s doesn't divide the {params.loop_seconds} s loop")
        x, y, h = np.array(mt.x), np.array(mt.y), np.array(mt.heading)
        dx, dy = np.diff(x), np.diff(y)
        moving = (np.hypot(dx, dy) > (0.5 if a.kind == "car" else 0.08))
        mid = np.radians((h[:-1] + h[1:]) / 2)
        off_dir = np.abs((np.degrees(np.arctan2(dy, dx) - mid) + 180) % 360 - 180)
        if (moving & (off_dir > FACING_TOL)).any():
            k = int(np.nonzero(moving & (off_dir > FACING_TOL))[0][0])
            problems.append(f"{where}: not facing where it goes at {k / params.sample_hz:.1f} s ({off_dir[k]:.0f} degrees off)")
        turn = (h[-1] - h[0]) / 360.0
        if math.hypot(x[-1] - x[0], y[-1] - y[0]) > 1e-2 or abs(turn - round(turn)) > 1e-3:
            problems.append(f"{where}: pose at the end of the loop isn't the pose at the start")
        if a.kind == "car":
            if rt.kind != "cycle" or rt.edges[0] not in m.edges[rt.edges[-1]].next:
                problems.append(f"{where}: route doesn't close")
            if any(b not in m.edges[a_].next for a_, b in zip(rt.edges, rt.edges[1:])):
                problems.append(f"{where}: route jumps between unconnected edges")
            if not 1 - CAR_SPEED_BAND - 1e-6 <= rt.factor <= 1 + CAR_SPEED_BAND + 1e-6:
                problems.append(f"{where}: desired speed {rt.factor:.3f} x the limit, outside the band")
            vmax = (1 + CAR_SPEED_BAND) * max(e.speed_limit for e in m.edges) * params.car_speed_scale
            if max(mt.speed) > vmax + 1e-3:
                problems.append(f"{where}: {max(mt.speed):.1f} m/s, above any limit")
            for w, sp in mt.spin.items():
                turns = (sp[-1] - sp[0]) / 360.0
                if abs(turns - round(turns)) > 1e-3:
                    problems.append(f"{where}: wheel {w} ends the loop {(turns % 1) * 360:.1f} degrees off")
            hr = np.radians(h)
            ux, uy = np.cos(hr), np.sin(hr)
            corners = [(x + sx * L / 2 * ux - sy * W / 2 * uy, y + sx * L / 2 * uy + sy * W / 2 * ux)
                       for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
            off = np.zeros(n, bool)
            for cx, cy in corners:
                off |= ~shapely.contains_xy(on_road, cx, cy)
            if off.any():
                k = int(np.nonzero(off)[0][0])
                problems.append(f"{where}: off the pavement at {k / params.sample_hz:.1f} s")
            hit = np.zeros(n, bool)
            for cx, cy in corners + [(x, y)]:
                hit |= shapely.contains_xy(ring_houses, cx, cy)
            near = np.hypot(x[:, None] - trunks[None, :, 0], y[:, None] - trunks[None, :, 1]) < L / 2 + W + EDGE_CLEAR
            for k, j in zip(*np.nonzero(near)):
                t = trunks[j][None, None, :]
                hit[k] |= bool(mo._points_in_obb(t, np.array([[x[k], y[k]]]), np.array([hr[k]]),
                                                 L + 2 * EDGE_CLEAR, W + 2 * EDGE_CLEAR).any())
            if hit.any():
                k = int(np.nonzero(hit)[0][0])
                problems.append(f"{where}: into a surroundings tree or house at {k / params.sample_hz:.1f} s")
            tracks.append((a, np.stack([x, y], -1), hr))
        else:
            if rt.kind != "outback" or abs(rt.lap_s - params.loop_seconds) > 1e-6:
                problems.append(f"{where}: there-and-back doesn't take exactly the loop")
            band = (1 - WALK_BAND) * params.walk_speed - 1e-3, (1 + WALK_BAND) * params.walk_speed + 1e-3
            if not band[0] <= rt.speed <= band[1]:
                problems.append(f"{where}: walking at {rt.speed:.2f} m/s")
            lines = shapely.union_all([m.walks[w].line for w in rt.edges])
            d = shapely.distance(shapely.points(x, y), lines)
            if d.max() > WALK_WIDTH / 2:              # on the narrowest walk: keeping right, corners rounded
                problems.append(f"{where}: {d.max():.2f} m off its walk")
            road = shapely.contains_xy(off_crossings, x, y)
            if road.any():
                k = int(np.nonzero(road)[0][0])
                problems.append(f"{where}: in the road outside a crosswalk at {k / params.sample_hz:.1f} s")
            pts = shapely.points(x, y)
            for i in obstacle_tree.query(shapely.multipoints(pts).buffer(PERSON_RADIUS), predicate="intersects"):
                name, g = obstacles[i]
                d = shapely.distance(pts, g)
                if d.min() < PERSON_RADIUS - CLEAR_TOL:
                    k = int(np.argmin(d))
                    problems.append(f"{where}: {d[k]:.2f} m from the {name} at {k / params.sample_hz:.1f} s "
                                    f"(its body is {PERSON_RADIUS} m round)")
            tracks.append((a, np.stack([x, y], -1), np.radians(h)))
    for i, (a, ca, ha) in enumerate(tracks):
        for b, cb, hb in tracks[i + 1:]:
            if a.state == "parked" and b.state == "parked":
                if car_footprint(a.position, a.heading, *a.size).intersects(car_footprint(b.position, b.heading, *b.size)):
                    problems.append(f"{a.name} and {b.name} overlap")
                continue
            near = (np.hypot(*(ca - cb).T) < (a.size[0] + b.size[0]) / 2 + 0.5)
            if not near.any():
                continue
            k = np.nonzero(near)[0]
            hit = mo._obb_overlap(ca[k], ha[k], a.size[0], a.size[1], cb[k], hb[k], b.size[0], b.size[1])
            if hit.any():
                problems.append(f"{a.name} and {b.name} overlap at {k[np.argmax(hit)] / params.sample_hz:.1f} s")
    return problems
