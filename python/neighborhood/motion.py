"""Motion v1 (docs/PLAN.md §4.5): the clock for cars and walkers, baked into samples over one seamless loop.

Cars
- Speed along a route comes from the Intelligent Driver Model's free-road law,
  dv/dt = a (1 - (v / v0)^4), with Treiber's city parameters (a = 1.0 m/s², comfortable braking
  b = 1.5 m/s², s0 = 2 m, T = 1.5 s; traffic-simulation.de/info/info_IDM.html). v0 is the car's own
  desired speed: the lane's limit times a per-car factor within ±CAR_SPEED_BAND. On top of that:
  - curves: v <= sqrt(A_LAT / curvature) (comfortable lateral acceleration);
  - stop signs: a full stop of STOP_DWELL seconds behind the crosswalk on every approach to a
    junction of local or collector streets that isn't the major road there (all-way stops where
    all approaches are the same class; arterials don't stop: their junctions would be signals,
    which v1 doesn't model);
  - braking at b ahead of every curve and stop, so cars slow down before them, not in them.
- Following distance: IDM's in-loop interaction would make every car's lap depend on the others,
  and the loop would no longer close. Instead each car keeps its own periodic profile, and the
  timetable (PLAN §4.5) picks each car's phase so that, at every sample, no car is inside another's
  IDM safety zone: its path ahead for s0 + v T. The same zone test catches crossing paths in
  junctions. Cars are placed in a seeded order; a car that can't be placed after PHASE_TRIES is
  dropped and the next candidate tried.
- The loop: each lap time divides loop_seconds. A route first tunes its speed factor (within the
  band) so a whole number of laps fits. That rarely works (stops and curves dominate the lap, so
  the band moves it ~1-2 %), so instead the car keeps its drawn speed and waits out the remainder
  at its stop lines, spread evenly (at most STOP_WAIT_MAX extra at each: waiting for cross
  traffic); routes that would wait longer are redrawn. Every route through the map edge has
  at least one stop: the give-way line where its off-map turnaround rejoins the road. Off the map a car is real
  motion on the road extension and round its turning circle (mobility `offmap` edges): it is
  never hidden and never jumps, so it is correct for any camera and any physics reader.
- Pose and wheels (bicycle model): the route is the path of the middle of the rear axle, the
  car points along it, and the body centre is wheelbase / 2 ahead, so the tail tracks inside a
  turn instead of swinging out. Lanes never turn tighter than mobility.TURN_RADIUS, which every
  class can follow with the inner front wheel within MAX_STEER. Each wheel rolls the distance
  its own contact point travels (measured along the poses, so it matches what the samples
  show), over a rolling radius nudged (< 0.5 %, within real tyre
  variation) so the loop holds whole turns; front wheels steer with Ackermann geometry.

Walkers
- Out from the door along the walk graph and back, as in v0, keeping KEEP_RIGHT to the right of
  the walk line (so people meeting each other pass). Pace is constant; at each crossing a walker
  waits at the curb until no car is in the crosswalk for the whole time it takes to cross (+ a
  margin); a short pause turning round at each end. The pace is solved so waits + pauses + walking
  fill the loop exactly; it must stay within the walking band.
- Walkers are placed like cars: a phase per walker from its own stream, rejected while it would
  come within 2 * PERSON_RADIUS of another walker or touch a car at any sample.

Samples: every 1 / sample_hz seconds from 0 to loop_seconds inclusive (10 Hz: a car at 35 mph moves
1.6 m between keys, and on the tightest 6 m turn the straight line between keys strays < 6 cm from
the arc). Each agent's random numbers come from its own stream (rule 12d).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .geom import Pt
from .vehicles import MAX_STEER, CarClass

# IDM (Treiber, city traffic) and road behaviour.
IDM_A = 1.4                # m/s², acceleration: passenger cars leaving a stop average 1.37-1.44 m/s²
                           # (1996 Michigan ICC field test, 0.14 g; Long 2000, 0-40 km/h)
IDM_B = 1.5                # m/s², comfortable deceleration
IDM_S0 = 2.0               # m, minimum gap
IDM_T = 1.5                # s, safe time headway
IDM_DELTA = 4.0
A_LAT = 2.4                # m/s², most lateral acceleration in a turn: right turns at unsignalised
                           # intersections peak at 2.4 m/s², mean 1.47 (Virginia Tech gap-acceptance study)
STOP_DWELL = 1.5           # s standing at a stop sign
STOP_GAP = 1.0             # m between the stop line and the car's nose
CROSSWALK_HALF = 1.5       # m: half the width of a marked crosswalk
CAR_SPEED_BAND = 0.15      # desired speed within ±15 % of the limit
STOP_WAIT_MAX = 12.0       # s: longest extra wait at a stop line (absorbs the loop's slack)
DS = 0.5                   # m, profile grid
PATH_SMOOTH = 2.5          # m, moving average over the route before heading and curvature
PHASE_TRIES = 40
GAP_MARGIN = 0.1           # m added round every body in the overlap tests
# Walkers.
WALK_SPEED = 1.4           # m/s, design walking pace
WALK_BAND = 0.15
KEEP_RIGHT = 0.4           # m right of the walk line, where walkers may meet (sidewalks, crossings)
KEEP_RIGHT_RAMP = 2.0      # m over which a walker leaving a front walk moves over to keep right (and back)
PERSON_RADIUS = 0.3
YAW_MAX = 2.0              # rad/s: a walker turns no faster (slows through tight corners; people turn
                           # ~1.5-2.5 rad/s walking). The walk clip strides straight, so turning faster
                           # swings the planted foot round the hips (test_skinned_feet_keep_pace_in_a_scene)
TURN_PAUSE = math.pi / YAW_MAX   # s turning round at the door and at the far end: half a turn at YAW_MAX
TURN_STEP = 0.025          # m walked between pacing grid points: finer than a rounded corner turns (_walked_xy
                           # reads heading over 0.1 m), so a step's turn is near uniform within it
CROSS_MARGIN = 1.0         # s extra clear time a walker wants at a crossing
CROSS_CLEAR = 1.0          # m: a car this close to the crosswalk blocks it


# --- geometry helpers ---------------------------------------------------------------------

def _resample(points, cum, s):
    """x, y at distances s along a polyline with cumulative lengths cum (s within [0, cum[-1]])."""
    p = np.asarray(points, float)
    return np.interp(s, cum, p[:, 0]), np.interp(s, cum, p[:, 1])


def _cum(points) -> np.ndarray:
    p = np.asarray(points, float)
    d = np.hypot(*np.diff(p, axis=0).T) if len(p) > 1 else np.zeros(0)
    return np.concatenate([[0.0], np.cumsum(d)])


def _obb_overlap(c1, h1, l1, w1, c2, h2, l2, w2) -> np.ndarray:
    """Do oriented rectangles overlap? Vectorised over samples: c (n, 2), h radians (n,)."""
    d = c2 - c1
    axes = []
    for h in (h1, h2):
        axes.append(np.stack([np.cos(h), np.sin(h)], -1))
        axes.append(np.stack([-np.sin(h), np.cos(h)], -1))
    u1, v1, u2, v2 = axes
    sep = np.zeros(len(d), bool)
    for ax in axes:
        r1 = l1 / 2 * np.abs((u1 * ax).sum(-1)) + w1 / 2 * np.abs((v1 * ax).sum(-1))
        r2 = l2 / 2 * np.abs((u2 * ax).sum(-1)) + w2 / 2 * np.abs((v2 * ax).sum(-1))
        sep |= np.abs((d * ax).sum(-1)) > r1 + r2
    return ~sep


def _points_in_obb(p, c, h, l, w) -> np.ndarray:
    """p (n, k, 2) points; rectangle per sample c (n, 2), h (n,). Returns (n,) any point inside."""
    d = p - c[:, None, :]
    u = np.stack([np.cos(h), np.sin(h)], -1)[:, None, :]
    v = np.stack([-np.sin(h), np.cos(h)], -1)[:, None, :]
    a, b = (d * u).sum(-1), (d * v).sum(-1)
    return ((np.abs(a) <= l / 2) & (np.abs(b) <= w / 2)).any(-1)


# --- tracks: a route as geometry ----------------------------------------------------------

@dataclass
class Track:
    """A car route laid out on a DS grid over one lap: s, x, y, heading (radians, unwrapped over
    the lap), curvature, the lane limit, and where the stops are."""
    length: float
    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    h: np.ndarray
    k: np.ndarray
    limit: np.ndarray
    stops: list[int]              # grid index of each stop (car centre)

    @property
    def ds(self) -> float:
        """Grid spacing: the lap length over the point count (about DS)."""
        return self.length / len(self.s)

    def turns(self) -> int:
        """Whole turns the heading makes over a lap (closed routes end facing as they began)."""
        return round((self.h[-1] - self.h[0]) / (2 * math.pi))


def build_track(m, edges: tuple[int, ...], stops_at: dict[int, float], nose: float) -> Track:
    """Geometry of a closed route through lane-graph edges, as the path of the rear axle.
    `stops_at`: lane edge -> distance along that edge of its stop line (only edges that end at
    a stop); `nose`: rear axle to front bumper, so the car stops with its nose STOP_GAP short."""
    pts, cum_s, lim, stops_s = [], [], [], []
    s = 0.0
    for e_id in edges:
        e = m.edges[e_id]
        c = _cum(e.points)
        for i, (p, ci) in enumerate(zip(e.points, c)):
            if pts and i == 0 and math.dist(p, pts[-1]) < 1e-6:
                continue
            pts.append(p)
            cum_s.append(s + ci)
            lim.append(e.speed_limit)
        if e_id in stops_at:
            stops_s.append(s + stops_at[e_id] - STOP_GAP - nose)
        s += c[-1]
    L = s
    n = max(int(math.ceil(L / DS)), 8)
    grid = np.linspace(0.0, L, n + 1)[:-1]
    cum_s = np.array(cum_s)
    x, y = _resample(pts, cum_s, grid)
    # The path is smoothed once (a moving average round the closed loop) and heading and
    # curvature both come from it, so the pose, the steering and each wheel's roll describe
    # one path: polyline vertices would otherwise step the heading, and swing the nose, at
    # every corner.
    win = max(1, int(round(PATH_SMOOTH / (L / n))))
    if win > 1:
        kern = np.ones(win) / win
        x = np.convolve(np.concatenate([x[-win:], x, x[:win]]), kern, "same")[win:-win]
        y = np.convolve(np.concatenate([y[-win:], y, y[:win]]), kern, "same")[win:-win]
    limit = np.interp(grid, cum_s, np.array(lim))
    if win > 1:
        # Smoothing pulls curves in, so the smoothed loop is a little shorter: measure it and
        # resample evenly, carrying the limits and stop lines across by where they were.
        old = np.concatenate([grid, [L]])
        new = _cum(np.concatenate([np.stack([x, y], -1), [[x[0], y[0]]]]))
        L = float(new[-1])
        grid = np.linspace(0.0, L, n + 1)[:-1]
        x, y = np.interp(grid, new, np.append(x, x[0])), np.interp(grid, new, np.append(y, y[0]))
        limit = np.interp(np.interp(grid, new, old), old[:-1], limit)
        stops_s = [float(np.interp(st % old[-1], old, new)) for st in stops_s]
    # Heading from neighbours on the closed grid.
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    xp, yp = np.roll(x, 1), np.roll(y, 1)
    h = np.unwrap(np.arctan2(yn - yp, xn - xp))
    dh = np.diff(np.concatenate([h, [h[0] + (h[-1] - h[0]) + (h[1] - h[0]) if n > 1 else h[0]]]))
    dh = (dh + math.pi) % (2 * math.pi) - math.pi
    k = dh / (L / n)
    return Track(L, grid, x, y, h, k, limit, sorted({int(round(st / (L / n))) % n for st in stops_s}))


# --- lap time estimates -------------------------------------------------------------------
# Routes are sized by how long they take to drive (traffic._car_route) before a track and profile
# are built for them. The estimate follows _speeds' physics edge by edge: cruise at the limit,
# capped in curves by A_LAT; the time lost slowing for each edge's tightest point (not for a turn
# taken from a standstill at a stop: the car is pulling away anyway); and at each stop the dwell
# and the slowdown, short lanes never getting back up to the limit. EST_CRUISE and EST_SLOW
# were fitted to _profile's laps at factor 1 on 1,200 routes over the 30 test plans: 94 % within
# 5 %, p5 -3.4 %, p95 +5.6 % (tests/test_motion.py: test_the_lap_estimate_matches_real_laps).
EST_CRUISE = 0.957         # IDM cruise and the smoothed track's shortening, against the limit
EST_SLOW = 0.901           # braking and pulling away, against constant IDM_B and IDM_A


def slow_loss(v0: float, v: float) -> float:
    """Seconds lost slowing from v0 to v and back up, against driving through at v0: braking at
    IDM_B and pulling away at IDM_A, each (v0 - v)² / (2 a v0)."""
    if v >= v0:
        return 0.0
    return EST_SLOW * (v0 - v) ** 2 / (2 * v0) * (1 / IDM_A + 1 / IDM_B)


def stop_seconds(limit: float, length: float) -> float:
    """Estimated seconds a stop costs at the end of a lane: the dwell and the slowdown. A lane too
    short to get back up to the limit loses the time of its peak speed instead."""
    if length >= limit * limit / 2 * (1 / IDM_A + 1 / IDM_B):
        return STOP_DWELL + slow_loss(limit, 0.0)
    peak = math.sqrt(2 * length * IDM_A * IDM_B / (IDM_A + IDM_B))
    return STOP_DWELL + EST_SLOW * (peak / IDM_A + peak / IDM_B - length / limit)


def edge_seconds(points: list[Pt], limit: float, from_stop: bool = False) -> float:
    """Estimated seconds to drive a lane-graph edge at its limit (factor 1), without its stop:
    cruise at min(limit, curve speed), and the loss at its tightest point unless the car comes
    from a standstill (`from_stop`)."""
    cruise, v_min = edge_cruise(points, limit)
    return EST_CRUISE * cruise + (0.0 if from_stop else slow_loss(limit, v_min))


def edge_cruise(points: list[Pt], limit: float) -> tuple[float, float]:
    """(seconds at min(limit, curve speed) along the edge, the lowest such speed): the edge
    resampled and smoothed as build_track smooths a route."""
    pts = np.asarray(points, float)
    c = _cum(points)
    L = float(c[-1])
    if L <= 0:
        return 0.0, limit
    n = max(int(math.ceil(L / DS)), 2)
    grid = np.linspace(0.0, L, n + 1)
    x, y = np.interp(grid, c, pts[:, 0]), np.interp(grid, c, pts[:, 1])
    win = max(1, int(round(PATH_SMOOTH / (L / n))))
    if win > 1 and n > 2 * win:
        kern = np.ones(win) / win
        x = np.concatenate([x[:win], np.convolve(x, kern, "same")[win:-win], x[-win:]])
        y = np.concatenate([y[:win], np.convolve(y, kern, "same")[win:-win], y[-win:]])
    h = np.unwrap(np.arctan2(np.diff(y), np.diff(x)))
    k = np.abs(np.diff(h)) / (L / n) if len(h) > 1 else np.zeros(1)
    with np.errstate(divide="ignore"):
        vc = np.minimum(limit, np.sqrt(A_LAT / np.maximum(k, 1e-9)))
    v = np.concatenate([[vc[0]], vc]) if len(vc) < n else vc[:n]
    return float(np.sum((L / n) / np.maximum(v, 1e-6))), float(vc.min())


# --- speed profiles -----------------------------------------------------------------------

@dataclass
class Profile:
    """One lap: speed on the grid, and time at each grid point (stops add time)."""
    v: np.ndarray
    t: np.ndarray                  # time when the car reaches grid point i
    leave: np.ndarray              # time when it leaves grid point i (= t except at stops)
    lap: float
    drive: float                   # seconds per lap without the extra waits
    wait: float                    # extra seconds at each stop (on top of STOP_DWELL)
    factor: float = 1.0            # desired speed / limit


def _speeds(tr: Track, factor: float) -> np.ndarray:
    v0 = factor * tr.limit
    with np.errstate(divide="ignore"):
        vc = np.sqrt(A_LAT / np.maximum(np.abs(tr.k), 1e-9))
    vlim = np.minimum(v0, vc)
    vlim[tr.stops] = 0.0
    n = len(vlim)
    # Plain Python floats: these passes run sample by sample, where numpy indexing is slow.
    v = vlim.tolist()
    v0l = np.maximum(v0, 1e-6).tolist()
    ds = tr.ds
    b2 = 2 * IDM_B * ds
    sqrt = math.sqrt
    for _ in range(2):                                      # forward: IDM free-road acceleration, wrapping
        for i in range(n):
            j = i + 1 if i + 1 < n else 0
            vi = v[i]
            acc = IDM_A * (1 - (vi / v0l[i]) ** IDM_DELTA)
            if acc > 0:
                reach = sqrt(vi * vi + 2 * acc * ds)
                if reach < v[j]:
                    v[j] = reach
            elif vi < v[j]:
                v[j] = vi
    for _ in range(2):                                      # backward: braking at b ahead of limits
        for i in range(n - 1, -1, -1):
            j = i + 1 if i + 1 < n else 0
            cap = sqrt(v[j] * v[j] + b2)
            if v[i] > cap:
                v[i] = cap
    return np.array(v)


def _profile(tr: Track, factor: float, wait: float = 0.0) -> Profile:
    v = _speeds(tr, factor)
    n = len(v)
    seg = 2 * tr.ds / np.maximum(v + np.roll(v, -1), 1e-6)      # time from i to i + 1
    extra = np.zeros(n)
    extra[tr.stops] += STOP_DWELL
    extra[tr.stops] += wait
    t = np.zeros(n)
    leave = np.zeros(n)
    acc = 0.0
    for i in range(n):
        t[i] = acc
        acc += extra[i]
        leave[i] = acc
        acc += seg[i]
    lap = acc
    return Profile(v, t, leave, lap, lap - wait * len(tr.stops), wait, factor)


FACTOR_TOL = 1e-12         # factor precision when fitting a lap (the rest is scaled out exactly)


def _solve_factor(tr: Track, target: float, a: float, lap_a: float, b: float, lap_b: float) -> float:
    """The factor in [a, b] whose lap is `target` (lap falls as the factor rises): the Illinois
    method, regula falsi that halves a stale end's weight, so it converges like the secant
    method (a handful of profiles) and keeps the root bracketed."""
    fa, fb = lap_a - target, lap_b - target
    if abs(fa) <= 1e-12:
        return a
    if abs(fb) <= 1e-12:
        return b
    side = 0
    for _ in range(100):
        c = (a * fb - b * fa) / (fb - fa)
        fc = _profile(tr, c).lap - target
        if abs(fc) <= 1e-12 or abs(b - a) <= FACTOR_TOL:
            return c
        if fc * fb > 0:
            b, fb = c, fc
            if side == -1:
                fa /= 2
            side = -1
        else:
            a, fa = c, fc
            if side == 1:
                fb /= 2
            side = 1
    return c


def fit_profile(tr: Track, factor: float, loop: float) -> Profile | None:
    """A profile whose lap divides the loop, or None. First the factor is tuned within the band
    (nearest the drawn one); failing that, a route with stops keeps the drawn factor and waits
    the remainder at them, split evenly, at most STOP_WAIT_MAX extra at each."""
    lo, hi = 1 - CAR_SPEED_BAND, 1 + CAR_SPEED_BAND
    drawn = _profile(tr, factor)
    base = drawn.lap
    lap_lo, lap_hi = _profile(tr, lo).lap, _profile(tr, hi).lap   # lap falls as the factor rises
    best = None
    for k in sorted({max(1, math.floor(loop / base)), max(1, math.ceil(loop / base))}):
        target = loop / k
        if not (lap_hi - 1e-9 <= target <= lap_lo + 1e-9):
            continue
        f = _solve_factor(tr, target, lo, lap_lo, hi, lap_hi)
        if best is None or abs(f - factor) < abs(best[0] - factor):
            best = (f, k)
    if best is None:
        if not tr.stops:
            return None
        k = int(loop // drawn.lap)
        wait = (loop / k - drawn.lap) / len(tr.stops) if k >= 1 else math.inf
        return _profile(tr, factor, wait) if wait <= STOP_WAIT_MAX else None
    p = _profile(tr, best[0])
    # Remove the last bisection residue exactly: spread it over the lap as a time scale.
    target = loop / best[1]
    scale = target / p.lap
    return Profile(p.v / scale, p.t * scale, p.leave * scale, target, target, 0.0, best[0] / scale)


# --- car samples --------------------------------------------------------------------------

@dataclass(frozen=True)
class CarMotion:
    factor: float                  # desired speed / limit
    lap: float
    wait: float                    # extra seconds at each stop
    phase: float                   # seconds into the lap at time 0
    rolling_radius: float
    stops: int                     # stop signs per lap


def car_samples(tr: Track, pr: Profile, cls: CarClass, phase: float, times: np.ndarray, loop: float):
    """Per-sample arrays: x, y (body centre), heading (deg, unwrapped), s (rear-axle route
    distance, unwrapped), v, steer left/right (deg), spin per wheel (deg, keyed FL FR RL RR).
    Each wheel's rolling radius fits the loop. `times` must span the loop end to end (the last
    key repeats the first pose), as traffic's are."""
    if abs(times[-1] - times[0] - loop) > 1e-9:
        raise ValueError(f"car_samples needs keys spanning the loop ({loop} s), got {times[-1] - times[0]} s")
    n = len(tr.s)
    L = tr.length
    u = (times + phase) % pr.lap                            # time into the lap
    lap_no = np.floor((times + phase) / pr.lap)
    # Grid timeline: arrive t[i], leave leave[i], reach i+1 at t[i+1] (lap at the end).
    t_arr = np.concatenate([pr.t, [pr.lap]])
    t_lv = np.concatenate([pr.leave, [pr.lap]])
    idx = np.searchsorted(t_arr, u, side="right") - 1
    idx = np.clip(idx, 0, n - 1)
    waiting = u < t_lv[idx]                                 # standing at a stop
    frac = np.where(waiting, 0.0, (u - t_lv[idx]) / np.maximum(t_arr[idx + 1] - t_lv[idx], 1e-9))
    s_lap = (idx + np.clip(frac, 0, 1)) * tr.ds
    s_abs = s_lap + lap_no * L
    s_abs -= s_abs[0] - s_lap[0]                            # unwrapped from the first sample
    # Pose on the grid, closed: interpolate with the first point appended at s = L.
    gs = np.concatenate([tr.s, [L]])
    gx, gy = np.concatenate([tr.x, [tr.x[0]]]), np.concatenate([tr.y, [tr.y[0]]])
    gh = np.concatenate([tr.h, [tr.h[0] + 2 * math.pi * tr.turns()]])
    gk = np.concatenate([tr.k, [tr.k[0]]])
    gv = np.concatenate([pr.v, [pr.v[0]]])
    xr, yr = np.interp(s_lap, gs, gx), np.interp(s_lap, gs, gy)          # rear axle
    h = np.unwrap(np.interp(s_lap, gs, gh) + 2 * math.pi * tr.turns() * lap_no)
    k = np.interp(s_lap, gs, gk)
    v = np.where(waiting, 0.0, np.interp(s_lap, gs, gv))
    wb, half = cls.wheelbase, cls.track / 2
    x, y = xr + wb / 2 * np.cos(h), yr + wb / 2 * np.sin(h)               # body centre
    # Each wheel turns by how far its contact point moves from key to key, as the keys place it
    # (rear axle + heading, interpolated like the pose): what a viewer of the keys sees. Rolling
    # along the grid's wheel polyline instead disagrees inside a cell in a turn (an offset that
    # rotates while the axle moves doesn't move at a constant rate), ~2 % at creeping keys.
    # `times` spans the loop end to end, so the last key repeats the first: the total is one
    # loop's travel, and the rolling radius is set so the loop is a whole number of turns.
    spin = {}
    for corner, (ax, ay) in {"FL": (wb, half), "FR": (wb, -half), "RL": (0.0, half), "RR": (0.0, -half)}.items():
        px, py = xr + ax * np.cos(h) - ay * np.sin(h), yr + ax * np.sin(h) + ay * np.cos(h)
        d = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(px), np.diff(py)))])
        turns = max(1, round(d[-1] / (2 * math.pi * cls.wheel_radius)))
        spin[corner] = np.degrees(d / (d[-1] / (2 * math.pi * turns))) if d[-1] > 0 else np.zeros_like(d)
    with np.errstate(divide="ignore"):
        R = np.where(np.abs(k) > 1e-6, 1.0 / k, np.inf)
    left = np.degrees(np.arctan(wb / (R - half)))           # left wheel is on the inside of a left turn (k > 0)
    right = np.degrees(np.arctan(wb / (R + half)))
    left, right = np.clip(left, -MAX_STEER, MAX_STEER), np.clip(right, -MAX_STEER, MAX_STEER)
    return dict(x=x, y=y, h=np.degrees(h), s=s_abs, v=v, steer_l=left, steer_r=right, spin=spin)


def zone_points(tr: Track, s_abs: np.ndarray, v: np.ndarray, nose: float) -> tuple[np.ndarray, np.ndarray]:
    """Points every metre along the path ahead of the nose for s0 + v T, padded to a fixed count;
    returns (n, K, 2) points and (n, K) mask. s_abs is the rear axle's; `nose` is rear axle to
    front bumper."""
    K = int(math.ceil(IDM_S0 + v.max(initial=0.0) * IDM_T)) + 2
    ahead = nose + np.arange(K)[None, :] * 1.0
    need = (IDM_S0 + v * IDM_T + nose)[:, None]
    s = (s_abs[:, None] + ahead) % tr.length
    gs = np.concatenate([tr.s, [tr.length]])
    gx, gy = np.concatenate([tr.x, [tr.x[0]]]), np.concatenate([tr.y, [tr.y[0]]])
    p = np.stack([np.interp(s, gs, gx), np.interp(s, gs, gy)], -1)
    return p, ahead <= need


@dataclass
class Body:
    """What the timetable checks one placed mover against: samples of its body (and, for cars,
    its safety-zone points)."""
    c: np.ndarray                  # (n, 2)
    h: np.ndarray                  # radians
    length: float
    width: float
    zone: np.ndarray | None = None
    zone_mask: np.ndarray | None = None


def conflicts(a: Body, b: Body) -> bool:
    """Do two movers touch, or does one enter the other's safety zone, at any sample?"""
    reach = (a.length + b.length) / 2 + IDM_S0 + 25.0
    d = np.hypot(*(a.c - b.c).T)
    near = d < reach
    if not near.any():
        return False
    i = np.nonzero(near)[0]
    m = GAP_MARGIN
    if _obb_overlap(a.c[i], a.h[i], a.length + 2 * m, a.width + 2 * m, b.c[i], b.h[i], b.length, b.width).any():
        return True
    for p, q in ((a, b), (b, a)):
        if p.zone is None:
            continue
        pts = np.where(p.zone_mask[i][..., None], p.zone[i], 1e9)
        if _points_in_obb(pts, q.c[i], q.h[i], q.length + p.width + 2 * m, q.width + p.width + 2 * m).any():
            return True
    return False


def static_conflict(a: Body, others: list[tuple[tuple[float, float], float, float, float]]) -> bool:
    """Does a mover ever touch a parked car? others: (centre, heading deg, length, width)."""
    for (cx, cy), hd, l, w in others:
        d = np.hypot(a.c[:, 0] - cx, a.c[:, 1] - cy)
        near = d < (a.length + l) / 2 + 2
        if not near.any():
            continue
        i = np.nonzero(near)[0]
        c2 = np.tile([cx, cy], (len(i), 1)).astype(float)
        h2 = np.full(len(i), math.radians(hd))
        if _obb_overlap(a.c[i], a.h[i], a.length + 2 * GAP_MARGIN, a.width + 2 * GAP_MARGIN, c2, h2, l, w).any():
            return True
    return False


# --- walkers ------------------------------------------------------------------------------

@dataclass
class WalkPath:
    """An out-and-back walk: the base line (door outwards), where its crossings are, and the two
    lines actually walked, KEEP_RIGHT to the right of the direction of travel (round-joined
    offsets, so an inside corner never folds back on itself) where walkers may meet, and down the
    middle of a front walk, a private path nobody passes on (KEEP_RIGHT_RAMP between). Timing is planned on the base
    line; q_out / q_back map base distance (from the door going out, from the far end coming
    back) to distance along the walked line."""
    points: list
    cum: np.ndarray
    length: float                  # one way, along the base line
    crossings: list[tuple[float, float, int]]   # (start, end) along the out line, walk edge id
    out_line: object               # shapely LineString walked going out
    back_line: object              # walked coming back (door end last)
    s_out: np.ndarray              # base distance at each q sample of the out line
    s_back: np.ndarray
    q_grid_out: np.ndarray
    q_grid_back: np.ndarray
    keep_door: float = 1.0         # share of KEEP_RIGHT kept at the door end (0 on a front walk)
    keep_far: float = 1.0          # ... and at the far end
    _turns: tuple | None = None    # turn_profile's result, built once

    def walked_at(self, d):
        """Distance walked (out line, then on along the back line) at base distance d along the
        out-and-back path (0 .. 2 x length): the first walked distance level with it."""
        d = np.asarray(d, float)
        return np.where(d <= self.length, self.q_out(np.minimum(d, self.length)),
                        self.out_line.length + self.q_back(np.maximum(d - self.length, 0.0)))

    def turn_profile(self):
        """The out-and-back walk every TURN_STEP metres walked: (walked distance, base distance,
        heading in radians, unwrapped). Uniform in distance walked, not base distance: an outside
        corner's arc all sits beside one base point."""
        if self._turns is None:
            lo, lb = self.out_line.length, self.back_line.length
            qo = np.linspace(0.0, lo, max(int(math.ceil(lo / TURN_STEP)), 1) + 1)
            qb = np.linspace(0.0, lb, max(int(math.ceil(lb / TURN_STEP)), 1) + 1)
            Q = np.concatenate([qo, lo + qb])
            d = np.concatenate([np.interp(qo, self.q_grid_out, self.s_out),
                                self.length + np.interp(qb, self.q_grid_back, self.s_back)])
            h = np.concatenate([_walked_xy(self.out_line, qo)[2], _walked_xy(self.back_line, qb)[2]])
            self._turns = (Q, d, np.unwrap(h))
        return self._turns

    def q_out(self, s):
        return _base_to_walked(np.asarray(s, float), self.s_out, self.q_grid_out)

    def q_back(self, r):
        return _base_to_walked(np.asarray(r, float), self.s_back, self.q_grid_back)


CORNER_REACH = 0.5         # metres before and after a corner over which a walker turns
WALK_MAP_STEP = 0.1            # metres between samples of the base-to-walked distance map
WALK_SIMPLIFY = 0.01           # metres: walk-line vertices closer than this to the line are dropped before offsetting


def _round_corners(line, reach=CORNER_REACH, step=WALK_MAP_STEP):
    """People don't pivot on the spot at a corner: resample the line every `step` metres and
    smooth it with a Gaussian over about `reach` metres either side. The ends are padded by
    point reflection, so they stay put and straight runs stay straight; how sharp or close
    together the corners are doesn't matter."""
    import shapely
    from shapely.geometry import LineString
    n = max(int(math.ceil(line.length / step)), 2)
    p = shapely.get_coordinates(shapely.line_interpolate_point(line, np.linspace(0, line.length, n + 1)))
    sigma = reach / 2 / step                                   # samples; +-2 sigma = reach
    k = int(math.ceil(3 * sigma))
    w = np.exp(-0.5 * (np.arange(-k, k + 1) / sigma) ** 2)
    w /= w.sum()
    pad = np.concatenate([2 * p[0] - p[k:0:-1], p, 2 * p[-1] - p[-2:-k - 2:-1]])
    sm = np.stack([np.convolve(pad[:, d], w, mode="valid") for d in (0, 1)], -1)
    return LineString(sm)


def _offsettable_chunks(base) -> list:
    """Split base into consecutive pieces whose keep-right offsets are each one simple line.
    A route can pass within 2 x KEEP_RIGHT of itself (two crossings of the same street, a
    walk round a small block), and an offset of the whole path then splits; but keeping
    right is local, so each piece is offset on its own. Pieces meet at the middle of a
    straight segment, where their offsets meet exactly."""
    import shapely
    from shapely.geometry import LineString
    # Vertices that don't change the shape (a 2 cm stub where walk pieces join) are dropped
    # first: GEOS splits the offset of a straight line ending in a stub that short.
    c = list(base.simplify(WALK_SIMPLIFY).coords)

    def ok(pts):
        off = LineString(pts).offset_curve(-KEEP_RIGHT, join_style="round", quad_segs=4)
        return off.geom_type == "LineString" and shapely.remove_repeated_points(off, 1e-6).is_simple
    chunks, pts = [], [c[0]]
    for i in range(1, len(c)):
        if ok(pts + [c[i]]) or len(pts) < 2:
            pts.append(c[i])
            continue
        a, b = pts[-2], pts[-1]                     # end this piece halfway along its last segment
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        chunks.append(LineString(pts[:-1] + [mid]))
        pts = [mid, b, c[i]]
        if not ok(pts):
            raise ValueError(f"keep-right offset of a single corner isn't simple: {pts}")
    chunks.append(LineString(pts))
    return chunks


LOCATE_REACH = KEEP_RIGHT + CORNER_REACH   # m: a walked sample sits at most this far from the base beside it


def _locate_along(base, pts: np.ndarray) -> np.ndarray:
    """Base distance beside each of pts, a walked line's samples in order: the nearest point of
    base on from the previous sample's, looked for first within 2 x LOCATE_REACH (+ the samples'
    spacing) along base and further only when nothing there is within LOCATE_REACH (an inside
    hairpin skips more base). The nearest point of all base is wrong where a route comes back
    within a metre or two of itself: the later pass captured the samples and, kept
    non-decreasing, held a walker still for the whole stretch between (seed 1, Dec 8: 63 m)."""
    c = np.asarray(base.coords)[:, :2]
    a, d = c[:-1], np.diff(c, axis=0)
    seg = np.hypot(d[:, 0], d[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.clip(((pts[:, None, :] - a[None]) * d[None]).sum(-1) / np.maximum(seg * seg, 1e-12)[None], 0.0, 1.0)
    dist = np.hypot(*(a[None] + t[..., None] * d[None] - pts[:, None, :]).transpose(2, 0, 1))
    along = cum[:-1][None] + t * seg[None]                   # samples x segments
    gap = np.concatenate([[0.0], np.hypot(*np.diff(pts, axis=0).T)])
    out = np.zeros(len(pts))
    prev = 0.0
    for i in range(len(pts)):
        ahead = along[i] >= prev - 1e-9
        window = gap[i] + 2 * LOCATE_REACH
        while True:
            near = ahead & (along[i] <= prev + window)
            if (near.any() and dist[i][near].min() <= LOCATE_REACH) or window >= cum[-1]:
                break
            window *= 2
        pick = near if near.any() else ahead
        j = np.flatnonzero(pick)[np.argmin(dist[i][pick])]
        prev = out[i] = max(prev, float(along[i, j]))
    return out


def _walked(base, keep=None, step=WALK_MAP_STEP):
    """The line walked KEEP_RIGHT to the right of base, corners rounded, and for samples q
    along it the base distance they sit beside (projected onto its own piece of base, kept
    non-decreasing). keep(s) in [0, 1] scales the offset at base distance s (None: 1 throughout):
    each walked sample sits that share of the way from base to the keep-right line."""
    import shapely
    from shapely.geometry import LineString
    pts_all, s_all = [], []
    s0 = 0.0
    for piece in _offsettable_chunks(base):
        line = _round_corners(piece.offset_curve(-KEEP_RIGHT, join_style="round", quad_segs=4))
        q = np.linspace(0.0, line.length, max(int(line.length / step), 2) + 1)
        s = _locate_along(piece, shapely.get_coordinates(shapely.line_interpolate_point(line, q)))
        s[0], s[-1] = 0.0, piece.length
        off = shapely.get_coordinates(shapely.line_interpolate_point(line, q))
        if keep is not None:
            on = shapely.get_coordinates(shapely.line_interpolate_point(piece, s))
            off = on + np.asarray(keep(s + s0), float)[:, None] * (off - on)
        if pts_all:                                 # the pieces share their joining point
            off, s = off[1:], s[1:]
        pts_all.append(off)
        s_all.append(s + s0)
        s0 += piece.length
    pts, s = np.concatenate(pts_all), np.concatenate(s_all)
    q = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    if keep is not None:
        # Where the offset shrinks the walk follows base itself, whose corners are sharp (a front
        # walk meeting the sidewalk): round the line walked, as the keep-right line already is, and
        # carry the base distances across by arc length.
        moved = np.concatenate([[True], np.diff(q) > 1e-9])
        pts, s, q = pts[moved], s[moved], q[moved]
        rounded = _round_corners(LineString(pts))
        rp = shapely.get_coordinates(rounded)
        rq = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(rp, axis=0).T))])
        s = np.interp(rq * (q[-1] / rq[-1]), q, s)
        pts, q = rp, rq
    s[-1] = base.length
    return LineString(pts), np.maximum.accumulate(s), q


def _base_to_walked(s, s_grid, q_grid):
    """First walked distance level with base distance s (an outside corner's arc all sits beside
    one base point; the arc is walked after reaching it)."""
    i = np.clip(np.searchsorted(s_grid, s, side="left"), 1, len(s_grid) - 1)
    s0, s1 = s_grid[i - 1], s_grid[i]
    f = np.where(s1 > s0, (s - s0) / np.where(s1 > s0, s1 - s0, 1.0), 1.0)
    return q_grid[i - 1] + np.clip(f, 0, 1) * (q_grid[i] - q_grid[i - 1])


def walk_path(m, route) -> WalkPath:
    from shapely.geometry import LineString
    pts, cross, fronts = [], [], []
    s = 0.0
    for w_id, rev in zip(route.edges, route.reversed_):
        w = m.walks[w_id]
        p = w.points[::-1] if rev else w.points
        L = w.line.length
        if w.kind == "crossing":
            cross.append((s, s + L, w_id))
        if w.kind == "frontwalk":
            fronts.append((s, s + L))
        for q in p:
            if not pts or math.dist(q, pts[-1]) > 1e-6:
                pts.append(q)
        s += L
    c = _cum(pts)
    base = LineString(pts)
    L = float(c[-1])

    def keep(sv):                                   # 0 on a front walk, up to 1 a ramp away from one
        sv = np.asarray(sv, float)
        d = np.full(sv.shape, np.inf)
        for a, b in fronts:
            d = np.minimum(d, np.maximum(np.maximum(a - sv, sv - b), 0.0))
        return np.clip(d / KEEP_RIGHT_RAMP, 0.0, 1.0)
    out, s_out, q_out = _walked(base, keep)
    back, s_back, q_back = _walked(LineString(pts[::-1]), lambda r: keep(L - np.asarray(r, float)))
    return WalkPath(pts, c, L, cross, out, back, s_out, s_back, q_out, q_back,
                    float(keep(0.0)), float(keep(L)))


def _walked_xy(line, q: np.ndarray):
    """Position and heading (radians) at walked distance q."""
    import shapely
    p = shapely.get_coordinates(shapely.line_interpolate_point(line, q))
    a = shapely.get_coordinates(shapely.line_interpolate_point(line, np.clip(q - 0.05, 0, line.length)))
    b = shapely.get_coordinates(shapely.line_interpolate_point(line, np.clip(q + 0.05, 0, line.length)))
    return p[:, 0], p[:, 1], np.arctan2(b[:, 1] - a[:, 1], b[:, 0] - a[:, 0])


def walk_timeline(wp: WalkPath, loop: float, phase: float, busy, hz: float):
    """Pace and crossing waits for one lap: leave the door at lap time 0, walk out (waiting at
    crossings), turn round at the far end (TURN_PAUSE), walk back, turn round at the door
    (TURN_PAUSE) until the lap ends. busy(edge, global start, duration) -> a car is in that
    crosswalk then. Returns (speed, waits, knots) or None: speed is the cruise pace (m/s walked);
    knots are (lap time, base distance along the out-and-back path, distance walked), with flat
    pieces for waits and turns.
    A walker keeps the cruise pace except where the walk turns: there it slows so its heading
    turns no faster than YAW_MAX, and the cruise pace is solved so the lap still fits."""
    L = wp.length
    events = [(a, b, e) for a, b, e in wp.crossings] + [(2 * L - b, 2 * L - a, e) for a, b, e in reversed(wp.crossings)]
    waits = [0.0] * len(events)
    Q, dg, h = wp.turn_profile()
    step_q = np.diff(Q)
    step_turn = np.abs(np.diff(h)) / YAW_MAX        # s each step's heading change takes at YAW_MAX
    step_turn[step_q <= 0.0] = 0.0                  # the out line's end to the back line's start: TURN_PAUSE's turn

    def clock(speed):
        """Walking time from the door to each grid point at cruise `speed`: each step takes its
        distance at that pace, or its turn at YAW_MAX if that is longer."""
        return np.concatenate([[0.0], np.cumsum(np.maximum(step_q / speed, step_turn))])

    def cruise(walk_time):
        """The cruise pace that walks the whole path in walk_time, or None."""
        if walk_time <= 0 or clock(1e9)[-1] >= walk_time:
            return None
        lo, hi = 1e-3, 1e3
        for _ in range(60):
            mid = math.sqrt(lo * hi)
            lo, hi = (mid, hi) if clock(mid)[-1] > walk_time else (lo, mid)
        return hi

    def at(c, d):                                    # clock time at base distance d
        return float(np.interp(wp.walked_at(d), Q, c))

    for _ in range(12):
        speed = cruise(loop - 2 * TURN_PAUSE - sum(waits))
        if speed is None:
            return None
        c = clock(speed)
        t, pos, new = 0.0, 0.0, []
        for a, b, e in events:
            if pos < L <= a:
                t += at(c, L) - at(c, pos) + TURN_PAUSE
                pos = L
            t += at(c, a) - at(c, pos)
            dur = at(c, b) - at(c, a) + CROSS_MARGIN
            w = 0.0
            while busy(e, t + w - phase, dur):
                w += 1.0 / hz
                if w > loop:
                    return None
            new.append(w)
            t += w + at(c, b) - at(c, a)
            pos = b
        if all(abs(x - y) < 1e-9 for x, y in zip(new, waits)):
            break
        waits = new
    else:
        return None
    c = clock(speed)
    slowed = step_turn > step_q / speed
    paced = np.concatenate([slowed, [False]]) | np.concatenate([[False], slowed])   # either end of a slowed step
    knots = [(0.0, 0.0, 0.0)]
    t, pos = 0.0, 0.0

    def walk_to(a):
        """Knots up to base distance a: at every grid point where the pace changes, so moving at
        a constant pace in distance walked between knots (walk_samples) follows the clock."""
        nonlocal t, pos
        q0, q1 = float(wp.walked_at(pos)), float(wp.walked_at(a))
        for j in np.flatnonzero(paced & (Q > q0) & (Q < q1)):
            knots.append((t + float(c[j]) - at(c, pos), float(dg[j]), float(Q[j])))
        t += at(c, a) - at(c, pos)
        knots.append((t, a, q1))
        pos = a
    stops = sorted([(a, w) for (a, _, _), w in zip(events, waits)] + [(L, TURN_PAUSE)])
    for a, w in stops:
        walk_to(a)
        t += w
        knots.append((t, a, knots[-1][2] if a != L else float(wp.walked_at(L + 1e-9))))
    walk_to(2 * L)
    knots.append((loop, 2 * L, knots[-1][2]))
    return speed, tuple(waits), knots


def walk_samples(wp: WalkPath, knots, phase: float, times: np.ndarray, loop: float):
    """Per-sample x, y, heading (deg, unwrapped). Between knots a walker moves at a constant pace
    in distance walked. Turning round at either end is a small semicircle of radius KEEP_RIGHT
    (times the end's keep share) beyond the end, from the right of the line to its left."""
    L = wp.length
    kt, ks, kq = (np.array([k[i] for k in knots]) for i in range(3))
    u = (times + phase) % loop
    d = np.interp(u, kt, ks)
    q = np.interp(u, kt, kq)
    far_t0 = kt[np.nonzero(np.isclose(ks, L))[0][0]]
    door_t0 = kt[-2]
    lo = wp.out_line.length
    back = (d > L) | (u >= far_t0 + TURN_PAUSE)        # turned round: on the way home, even while still waiting at the far end
    x, y, h = np.zeros(len(u)), np.zeros(len(u)), np.zeros(len(u))
    if (~back).any():
        x[~back], y[~back], h[~back] = _walked_xy(wp.out_line, np.minimum(q[~back], lo))
    if back.any():
        x[back], y[back], h[back] = _walked_xy(wp.back_line, np.maximum(q[back] - lo, 0.0))
    for t0, end_s, out_dir in ((far_t0, L, True), (door_t0, 0.0, False)):
        at = (u >= t0) & (u < t0 + TURN_PAUSE)
        if not at.any():
            continue
        end = wp.points[-1] if out_dir else wp.points[0]
        px, py = [end[0]], [end[1]]
        line = wp.out_line if out_dir else wp.back_line     # arriving as the line walked arrives (offset and
        arrive = _walked_xy(line, np.array([line.length]))[2][0]   # rounded: the base's end segment can differ)
        ax, ay = math.cos(arrive), math.sin(arrive)
        rx, ry = ay, -ax                                     # right of arrival
        phi = math.pi * (u[at] - t0) / TURN_PAUSE
        r = KEEP_RIGHT * (wp.keep_far if out_dir else wp.keep_door)   # 0 at a front walk's end: turning on the spot
        x[at] = px[0] + r * (np.cos(phi) * rx + np.sin(phi) * ax)
        y[at] = py[0] + r * (np.cos(phi) * ry + np.sin(phi) * ay)
        h[at] = math.atan2(ay, ax) + phi
    return dict(x=x, y=y, h=np.degrees(np.unwrap(h)), d=d)
