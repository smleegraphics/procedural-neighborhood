"""Cars and people v1: sampled motion. Checked from the samples themselves, not from the planner's
own bookkeeping: gaps, speeds, rolling wheels, steering, pace, per-entity streams."""
import math

import numpy as np
import pytest

from neighborhood import motion as mo
from neighborhood.params import ROAD_NETWORKS, LayoutParams
from neighborhood.plan import build_plan, make_plan
from neighborhood.vehicles import CAR_CLASSES, MAX_STEER

MPH = 0.44704


@pytest.fixture(scope="module", params=[(n, s) for n in ROAD_NETWORKS for s in (3, 8)], ids=lambda p: f"{p[0]}-{p[1]}")
def plan(request):
    net, seed = request.param
    return make_plan(LayoutParams(seed=seed, road_network=net))


def _drivers(p):
    return [a for a in p.agents if a.state == "driving"]


def _walkers(p):
    return [a for a in p.agents if a.state == "walking"]


def _xyh(a):
    mt = a.motion
    return np.array(mt.x), np.array(mt.y), np.radians(np.array(mt.heading)), np.ones(len(mt.x), bool)


def test_cars_keep_at_least_the_standstill_gap_to_the_car_ahead(plan):
    """Same direction (within 30 degrees), in the same lane (centres under 1.5 m apart sideways),
    one ahead of the other: bumper to bumper at least IDM s0."""
    cars = _drivers(plan)
    worst = math.inf
    for a in cars:
        xa, ya, ha, va = _xyh(a)
        for b in cars:
            if b is a:
                continue
            xb, yb, hb, vb = _xyh(b)
            dx, dy = xb - xa, yb - ya
            ahead = dx * np.cos(ha) + dy * np.sin(ha)
            side = -dx * np.sin(ha) + dy * np.cos(ha)
            same = np.abs((hb - ha + np.pi) % (2 * np.pi) - np.pi) < math.radians(30)
            follow = va & vb & same & (np.abs(side) < 1.5) & (ahead > 0)
            if follow.any():
                gap = ahead[follow] - (a.size[0] + b.size[0]) / 2
                worst = min(worst, float(gap.min()))
    assert worst >= mo.IDM_S0 - 0.05, worst


def test_car_speeds_stay_under_the_road_limits(plan):
    top = 35 * MPH * plan.params.car_speed_scale * (1 + mo.CAR_SPEED_BAND) + 1e-6
    for a in _drivers(plan):
        x, y, _, vis = _xyh(a)
        step = np.hypot(np.diff(x), np.diff(y)) * plan.params.sample_hz
        both = vis[:-1] & vis[1:]
        assert step[both].max() <= top, (a.name, step[both].max())
        assert max(a.motion.speed) <= top


def test_every_wheel_rolls_the_distance_its_contact_point_travels(plan):
    """Each wheel's turn x rolling radius = how far that wheel's own contact point moved
    (from the car's samples: centre, heading, wheel offsets), to 1 %, between keys where
    the car moves. Front wheels roll further than rear ones in a turn, outer than inner.
    Spin comes from the keys themselves (motion.car_samples), so what's left is the rolling
    radius fitted to whole turns per loop and the samples' rounding: 0.48 % at worst on 30 plans."""
    for a in _drivers(plan):
        x, y, h, _ = _xyh(a)
        c = CAR_CLASSES[a.car_class]
        for w, (sx, sy, _) in {"FL": (1, 1, 0), "FR": (1, -1, 0), "RL": (-1, 1, 0), "RR": (-1, -1, 0)}.items():
            ax, ay = sx * c.wheelbase / 2, sy * c.track / 2
            wx, wy = x + ax * np.cos(h) - ay * np.sin(h), y + ax * np.sin(h) + ay * np.cos(h)
            dist = np.hypot(np.diff(wx), np.diff(wy))
            rolled = np.radians(np.diff(np.array(a.motion.spin[w]))) * c.wheel_radius
            m = dist > 0.05
            ratio = rolled[m] / dist[m]
            assert np.all(np.abs(ratio - 1) < 0.01), (a.name, w, ratio.min(), ratio.max())


def test_steering_never_reaches_the_lock(plan):
    """Lanes never turn tighter than the least manoeuvrable class can follow (mobility.TURN_RADIUS),
    so no front wheel is ever at MAX_STEER: the car really can drive its path."""
    for a in _drivers(plan):
        worst = max(np.abs(a.motion.steer_left).max(), np.abs(a.motion.steer_right).max())
        assert worst < MAX_STEER - 0.5, (a.name, worst)


def test_front_wheels_steer_into_the_turn_inner_wheel_more(plan):
    for a in _drivers(plan):
        x, y, h, vis = _xyh(a)
        sl, sr = np.array(a.motion.steer_left), np.array(a.motion.steer_right)
        assert np.abs(sl).max() <= MAX_STEER + 1e-6 and np.abs(sr).max() <= MAX_STEER + 1e-6
        turning = vis & (np.abs(sl) > 3)
        assert np.all(np.sign(sl[turning]) == np.sign(sr[turning]))
        left = turning & (sl > 0)                    # turning left: the left wheel is the inner one
        right = turning & (sl < 0)
        assert np.all(sl[left] >= sr[left] - 1e-6) and np.all(np.abs(sr[right]) >= np.abs(sl[right]) - 1e-6)
        dh = np.diff(np.unwrap(h))                   # and the body yaws the way the wheels point
        yaw = turning[:-1] & vis[1:] & (np.abs(dh) > 1e-3)
        assert not yaw.any() or np.mean(np.sign(dh[yaw]) == np.sign(sl[:-1][yaw])) > 0.95, a.name


def test_walkers_walk_at_their_pace_and_stand_still_when_waiting(plan):
    band = (1 - mo.WALK_BAND) * plan.params.walk_speed, (1 + mo.WALK_BAND) * plan.params.walk_speed
    for a in _walkers(plan):
        x, y, _, _ = _xyh(a)
        v = np.hypot(np.diff(x), np.diff(y)) * plan.params.sample_hz
        moving = v > 0.2
        assert band[0] * 0.9 <= np.median(v[moving]) <= band[1] * 1.1, (a.name, np.median(v[moving]))
        assert v.max() <= 2.0, (a.name, v.max())             # brisk walk at most; no jumps


YAW_WINDOW = 3        # keys (0.3 s) yaw is read over: the line walked is a polyline with vertices WALK_MAP_STEP
                     # apart and heading is read across 0.1 m of it, so two keys a few cm apart can read ~2 deg
                     # more or less turn than the curve has (Dec 8: 2.30 rad/s per key, 2.11 over 0.3 s)
YAW_READ_TOL = 0.1   # share over YAW_MAX that reading allows


def test_walkers_turn_no_faster_than_yaw_max_anywhere_in_the_loop(plan):
    """Walkers slow through tight corners and turn round at the ends at YAW_MAX: the walk clip
    strides straight, so a faster turn whips the body round (main had 4-8 rad/s at front-walk
    corners). Every walker, every key of the loop."""
    for a in _walkers(plan):
        _, _, h, _ = _xyh(a)
        yaw = np.abs(h[YAW_WINDOW:] - h[:-YAW_WINDOW]) * plan.params.sample_hz / YAW_WINDOW
        assert yaw.max() <= mo.YAW_MAX * (1 + YAW_READ_TOL), (a.name, float(yaw.max()), int(np.argmax(yaw)))


def test_a_walked_line_is_located_on_the_pass_it_walks_beside():
    """A route coming back within a metre of itself: the walked samples beside its first pass are
    nearer the second (0.4 m against 0.6 m) but sit beside the first. Located on the nearest pass
    they took the second's base distance, and kept non-decreasing the walker then stood still for
    the whole loop round and jumped (seed 1, Dec 8: 63 m)."""
    from shapely.geometry import LineString
    base = LineString([(0, 0), (20, 0), (20, 1.0), (0, 1.0)])
    pts = np.array([(x, 0.6) for x in np.linspace(0.5, 10, 20)] + [(20.4, 0.5)] +
                   [(x, 1.4) for x in np.linspace(19, 1, 19)])
    s = mo._locate_along(base, pts)
    assert np.allclose(s[:20], pts[:20, 0], atol=1e-6)                     # beside the first pass
    assert np.allclose(s[21:], 21 + (20 - pts[21:, 0]), atol=1e-6)         # then the second
    assert np.all(np.diff(s) >= 0)


def test_every_mover_closes_its_loop_seamlessly(plan):
    for a in _drivers(plan) + _walkers(plan):
        x, y, h, _ = _xyh(a)
        assert math.hypot(x[-1] - x[0], y[-1] - y[0]) < 1e-3, a.name
        turns = (h[-1] - h[0]) / (2 * math.pi)
        assert abs(turns - round(turns)) < 1e-3, a.name


def test_same_seed_same_motion():
    a = make_plan(LayoutParams(seed=5, road_network="postwar")).agents
    b = make_plan(LayoutParams(seed=5, road_network="postwar")).agents
    assert a == b


@pytest.mark.parametrize("field", ["moving_cars", "walkers"])
def test_one_more_mover_leaves_every_other_agent_unchanged(field):
    """Rule 12d: each agent draws from its own stream, so adding one doesn't move the rest."""
    base = LayoutParams(seed=6, road_network="older")
    a = {x.name: x for x in make_plan(base).agents}
    b = {x.name: x for x in make_plan(base.replace(**{field: getattr(base, field) + 1})).agents}
    assert set(a) < set(b) and len(b) == len(a) + 1
    # Every other car is identical. Walkers wait for car gaps at crosswalks, so a new car can
    # move when one waits (its phase and pace): that's the walker reacting, not its stream.
    # Its door and its route (drawn from its own stream) stay the same.
    for k, v in a.items():
        if v.kind == "person" and field == "moving_cars":
            assert (b[k].owner, b[k].route.edges, b[k].route.reversed_) == (v.owner, v.route.edges, v.route.reversed_), k
        else:
            assert b[k] == v, k


def test_through_traffic_turns_round_off_the_map_on_pavement_and_never_jumps(plan):
    """Cars leaving the map drive out along the road extension, round its turning circle and
    back: every key is real motion (no hidden keys, so nothing can be in a camera's view while
    it is meant to be gone), no step is longer than the top speed allows, and the whole body
    stays on pavement (the map's, the extensions', the turning circles') and clear of the
    surroundings' trees and houses (traffic.check_traffic)."""
    from neighborhood.traffic import check_traffic, standing
    hw, hd = plan.net.width / 2, plan.net.depth / 2
    top = 35 * MPH * plan.params.car_speed_scale * (1 + mo.CAR_SPEED_BAND)
    left = 0
    for a in _drivers(plan):
        x, y, _, _ = _xyh(a)
        step = np.hypot(np.diff(x), np.diff(y))
        assert step.max() <= top / plan.params.sample_hz + 1e-3, (a.name, step.max())
        left += int(((np.abs(x) > hw) | (np.abs(y) > hd)).any())
    assert left, "no car leaves the map: the off-map turnaround is untested here"
    problems = check_traffic(plan.net, plan.mobility, plan.agents, plan.params, plan.surroundings,
                             standing(plan.houses, plan.yards, plan.trees))
    assert not [q for q in problems if "pavement" in q or "surroundings" in q], problems


def test_the_loop_is_never_fitted_by_slowing_cars_down(plan):
    """A route's lap fits the loop by its choice, the lap count and stop-line waits; the car's
    speed stays its physical profile (IDM, curve and braking limits) at a desired speed within
    the drawn band of the limit. So no car is slowed to fill time: slack is waited at stop
    lines (at most STOP_WAIT_MAX each)."""
    for a in _drivers(plan):
        r = a.route
        assert 1 - mo.CAR_SPEED_BAND - 1e-6 <= r.factor <= 1 + mo.CAR_SPEED_BAND + 1e-6, (a.name, r.factor)
        assert r.wait_s <= mo.STOP_WAIT_MAX * max(r.stops, 1) + 1e-6, (a.name, r.wait_s, r.stops)
        assert r.wait_s == 0 or r.stops, a.name


def _cruise_run_length(v0: float, share: float) -> float:
    """Metres a car needs to reach share x v0 from rest under IDM free-road acceleration
    (a(1 - (v/v0)^delta)), then brake to rest at b: the shortest straight it must cruise on."""
    v = np.linspace(0.0, share * v0, 2001)
    acc = mo.IDM_A * (1 - (v / v0) ** mo.IDM_DELTA)
    accel = float(np.sum(np.diff(v) * (v[1:] / acc[1:] + v[:-1] / acc[:-1]) / 2))   # ds = v dv / a
    return accel + (share * v0) ** 2 / (2 * mo.IDM_B)


def test_cars_reach_cruise_on_every_straight_long_enough(plan):
    """Cars don't crawl: wherever a run is long enough to reach cruise under IDM and brake again
    (no curve tighter than the target speed allows at A_LAT, no stop, one speed limit), the car
    reaches at least CRUISE_SHARE of its own target speed (its drawn factor x the limit) on it.
    Measured from the samples; the limit comes from the route edge nearest each sample."""
    from shapely import STRtree, points
    CRUISE_SHARE = 0.9
    m, hz = plan.mobility, plan.params.sample_hz
    checked = 0
    for a in _drivers(plan):
        x, y, h, _ = _xyh(a)
        v = np.array(a.motion.speed)
        edges = [m.edges[e] for e in a.route.edges]
        near = STRtree([e.line for e in edges]).query_nearest(points(np.stack([x, y], -1)), all_matches=False)[1]
        v0 = np.array([edges[i].speed_limit for i in near]) * plan.params.car_speed_scale * a.route.factor
        step = np.hypot(np.diff(x, append=x[:1]), np.diff(y, append=y[:1]))
        dh = np.abs((np.diff(h, append=h[:1]) + np.pi) % (2 * np.pi) - np.pi)
        k = np.where(step > 1e-3, dh / np.maximum(step, 1e-3), 0.0)
        ok = (k * v0 ** 2 <= mo.A_LAT) & (v > 0.1)               # curve allows the target; not stopped
        n = len(v)
        start = next((i for i in range(n) if not ok[i]), None)
        if start is None:
            continue                                              # never stops or turns: nothing to split
        i = start
        while i < start + n:                                      # walk the loop once, from a break
            if not ok[i % n]:
                i += 1
                continue
            j = i
            while j < start + n and ok[j % n] and v0[j % n] == v0[i % n]:
                j += 1
            idx = np.arange(i, j) % n
            target = v0[i % n]
            if step[idx].sum() >= _cruise_run_length(target, CRUISE_SHARE):
                checked += 1
                assert v[idx].max() >= CRUISE_SHARE * target - 1e-6, (a.name, i / hz, v[idx].max(), target)
            i = j
    assert checked, "no run long enough to cruise: the test checks nothing here"


def test_the_lap_estimate_matches_real_laps(plan):
    """Routes are sized by estimated drive time (traffic._RouteTimes from motion.edge_seconds,
    stop_seconds). On 30 random closed routes per plan (a random wander, then the quickest way
    back: the routes the generator considers, before any are chosen by the estimate) it is near
    the lap their tracks and profiles give at the limit. Calibrated on 1,200 such routes: 94 %
    within 5 %, p95 +5.6 %, worst 10.5 %. (The cars' own loops are a biased sample: they were
    picked because their estimate fitted the loop.) One plan's 30 routes scatter round the
    overall figure (postwar 3: 77 % within 5 %), so this guards against gross drift: 70 %, none
    over 12 %."""
    import random
    from neighborhood import traffic as T
    m, stops = plan.mobility, T.stop_lines(plan.net, plan.mobility)
    times = T._RouteTimes(m, stops, plan.params.car_speed_scale)
    lanes = [e for e in m.lanes() if e.line.length > 3 * T.CAR_LENGTH]
    r, errs = random.Random(0), []
    while len(errs) < 30:
        start = r.choice(lanes)
        back, via = times.back(start.id)
        path, t, wander = [start.id], 0.0, r.uniform(10, 90)
        while t < wander and m.edges[path[-1]].next:
            nxt = r.choice(m.edges[path[-1]].next)
            if nxt == start.id or nxt not in back:
                break
            t += times.step(path[-1], nxt)[0]
            path.append(nxt)
        if path[-1] not in back:
            continue
        while via[path[-1]] != start.id:
            path.append(via[path[-1]])
        cyc = tuple(path)
        est = float(sum(times.step(cyc[i - 1], cyc[i]) for i in range(len(cyc)))[0])
        tr = mo.build_track(m, cyc, {e: stops[e] for e in cyc if e in stops}, T.nose(next(iter(CAR_CLASSES.values()))))   # as calibrated
        tr.limit = tr.limit * plan.params.car_speed_scale
        errs.append(est / mo._profile(tr, 1.0).lap - 1)
    errs = np.abs(errs)
    assert np.mean(errs < 0.05) >= 0.7 and errs.max() < 0.12, sorted(errs.round(3))


def test_routes_sized_by_time_fit_the_loop_first_time(monkeypatch):
    """Postwar 8: sized by distance at top speed, ~95 % of the routes built didn't fit the loop
    (198 fits for 10 cars). Sized by estimated time, nearly every route fits."""
    calls = []
    fit = mo.fit_profile
    monkeypatch.setattr(mo, "fit_profile", lambda *a, **k: calls.append(1) or fit(*a, **k))
    p = build_plan(LayoutParams(seed=8, road_network="postwar"))     # fresh: every stage runs now
    assert len(_drivers(p)) == p.params.moving_cars
    assert len(calls) <= 2 * p.params.moving_cars
