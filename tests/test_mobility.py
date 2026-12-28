"""Cars and people v0: networks (lane graph, parking slots, walk graph) and agents on them."""
import dataclasses
import math
from collections import Counter

import pytest
from shapely.geometry import LineString, Point
from shapely.ops import substring

from neighborhood.lots import road_surface
from neighborhood.houses import walled
from neighborhood.mobility import WALK_CLEAR, WALK_INSET, check_mobility, offset_right, pose_on
from neighborhood.motion import KEEP_RIGHT, PERSON_RADIUS
from neighborhood.street_edge import SIDEWALK_WIDTH
from neighborhood.yards import LOT_LINE_INSET
from neighborhood.params import LayoutParams
from neighborhood.streets import junctions
from neighborhood.traffic import check_traffic, standing
from conftest import fresh_stages, seed_cases, stages

SEEDS = range(1, 11)
MM = 1e-3 * math.sqrt(2)   # a point rounded to the millimetre in x and y moves at most this far


def plan(seed=7, **kw):
    return stages(LayoutParams(seed=seed, **kw), "mobility", "traffic", "surroundings", "yards", "trees")   # check_traffic reads these


@pytest.mark.parametrize("road_network, seed", seed_cases(SEEDS))
def test_networks_and_agents_valid_for_many_seeds(road_network, seed):
    p = plan(seed, road_network=road_network)
    problems = check_mobility(p.net, p.lots, p.placements, p.houses, p.mobility, p.params)
    problems += check_traffic(p.net, p.mobility, p.agents, p.params, p.surroundings, standing(p.houses, p.yards, p.trees))
    assert problems[:3] == []
    states = Counter(a.state for a in p.agents)
    assert states["parked"] and states["driving"] == p.params.moving_cars and states["walking"] == p.params.walkers, states


def test_deterministic():
    assert plan(4).agents == fresh_stages(LayoutParams(seed=4), "traffic").agents


def test_lanes_keep_right_and_every_lane_reaches_every_other():
    p = plan(7)
    assert not check_mobility(p.net, p.lots, p.placements, p.houses, p.mobility, p.params)
    kinds = Counter(e.kind for e in p.mobility.edges)
    assert kinds["lane"] and kinds["turn"] and kinds["offmap"]


def test_offset_keeps_direction_and_point_count():
    from shapely.geometry import LineString
    line = LineString([(0, 0), (10, 0), (10, 5)])            # east then north: right is south, then east
    off = offset_right(line, 2.0)
    assert len(off.coords) == 3
    assert off.coords[0] == pytest.approx((0, -2)) and off.coords[-1] == pytest.approx((12, 5))


def test_bends_round_the_corners_where_road_ends_meet():
    p = plan(7, road_network="older")
    bends = [m for m in junctions(p.net) if m.kind == "bend"]
    assert bends
    surface = road_surface(p.net)
    for m in bends:     # the outer corner is paved round to the wider road's half width
        assert surface.contains(Point(m.point).buffer(max(m.a.width, m.b.width) / 2 * 0.95, 32))


def test_parked_cars_belong_to_households_and_respect_the_share():
    none_home = plan(7, cars_home_share=0.0)
    assert not any(a.state == "parked" and a.owner is not None for a in none_home.agents)   # kerb cars belong to no lot
    all_home = plan(7, cars_home_share=1.0)
    by_lot = Counter(a.owner for a in all_home.agents if a.state == "parked")
    for h in all_home.households:
        assert by_lot.get(h.lot, 0) == h.cars_home <= h.cars


def test_every_mover_fits_the_loop():
    for loop in (30.0, 60.0, 120.0):
        p = plan(7, loop_seconds=loop)
        for a in p.agents:
            if a.route is not None:
                laps = loop / a.route.lap_s
                assert abs(laps - round(laps)) < 1e-6, (a.name, a.route)


def test_counts_follow_the_settings():
    p = plan(7, moving_cars=0, walkers=0)
    assert {a.state for a in p.agents} == {"parked"}


def _check(p, agents):
    return check_traffic(p.net, p.mobility, agents, p.params, p.surroundings, standing(p.houses, p.yards, p.trees))


def _with_motion(agent, **arrays):
    return dataclasses.replace(agent, motion=dataclasses.replace(agent.motion, **arrays))


def test_check_catches_a_car_off_the_road():
    p = plan(7)
    car = next(a for a in p.agents if a.state == "driving")
    moved = _with_motion(car, x=tuple(v + 40 for v in car.motion.x), y=tuple(v + 40 for v in car.motion.y))
    assert any("off the pavement" in m for m in _check(p, [moved if a is car else a for a in p.agents]))


def test_check_catches_a_car_facing_backwards():
    p = plan(7)
    car = next(a for a in p.agents if a.state == "driving")
    turned = _with_motion(car, heading=tuple(v + 180 for v in car.motion.heading))
    assert any("not facing where it goes" in m for m in _check(p, [turned if a is car else a for a in p.agents]))


def test_check_catches_a_route_that_misses_the_loop():
    p = plan(7)
    car = next(a for a in p.agents if a.state == "driving")
    bad = dataclasses.replace(car, route=dataclasses.replace(car.route, lap_s=car.route.lap_s * 0.77))
    assert any("doesn't divide" in m for m in _check(p, [bad if a is car else a for a in p.agents]))


def test_check_catches_overlapping_agents():
    p = plan(7)
    parked = next(a for a in p.agents if a.state == "parked")
    twin = dataclasses.replace(parked, name="Traffic/Car_999", position=(parked.position[0] + 1, parked.position[1]))
    assert any("overlap" in m for m in _check(p, p.agents + [twin]))


def test_check_catches_a_walker_in_the_road():
    p = plan(7)
    w = next(a for a in p.agents if a.kind == "person")
    lane = p.mobility.lanes()[0]
    x, y, h = pose_on(lane.line, lane.line.length / 2)
    n = len(w.motion.x)
    bad = _with_motion(w, x=(x,) * n, y=(y,) * n)
    problems = _check(p, [bad if a is w else a for a in p.agents])
    assert any("in the road" in m for m in problems) and any("off its walk" in m for m in problems)


def test_check_catches_a_walker_brushing_a_wall():
    p = plan(7)
    w = next(a for a in p.agents if a.kind == "person")
    house = p.houses[0]
    near = walled(house).buffer(PERSON_RADIUS / 3).exterior.interpolate(0)   # a third of its radius off the wall
    n = len(w.motion.x)
    bad = _with_motion(w, x=(near.x,) * n, y=(near.y,) * n)
    assert any(f"from the house of lot {house.lot}" in m for m in _check(p, [bad if a is w else a for a in p.agents]))


def test_sidewalk_keeps_walkers_off_boundaries():
    """Two walkers meeting on the sidewalk both stay on it, and the one nearer the lot keeps
    PERSON_RADIUS from a boundary standing LOT_LINE_INSET inside the lot line."""
    assert WALK_INSET + KEEP_RIGHT + PERSON_RADIUS <= SIDEWALK_WIDTH
    assert WALK_INSET - KEEP_RIGHT + LOT_LINE_INSET >= PERSON_RADIUS


def test_front_walks_follow_the_yard_walk_from_clear_of_the_house():
    p = plan(7)
    yards = {y.lot: y for y in p.yards}
    houses = {h.lot: h for h in p.houses}
    fronts = [w for w in p.mobility.walks if w.kind == "frontwalk"]
    assert len(fronts) == sum(1 for y in p.yards if y.walk_line)
    for w in fronts:
        start = Point(w.points[0])
        assert LineString(yards[w.lot].walk_line).distance(start) < MM, w.lot
        assert start.distance(walled(houses[w.lot])) >= WALK_CLEAR - MM, w.lot   # walk points are stored to the mm


def test_check_catches_lanes_crossing_outside_a_junction():
    p = plan(7)
    m = p.mobility
    a, b = [e for e in m.lanes() if e.line.length > 40][:2]
    pa, pb = b.line.interpolate(0.5, normalized=True), b.line.interpolate(0.6, normalized=True)
    dx, dy = pb.y - pa.y, -(pb.x - pa.x)                  # a short line straight across lane b
    saved = a.points
    a.points = [(pa.x - dx * 3, pa.y - dy * 3), (pa.x + dx * 3, pa.y + dy * 3)]
    try:
        problems = check_mobility(p.net, p.lots, p.placements, p.houses, m, p.params)
    finally:
        a.points = saved
    assert any("cross with no junction" in x for x in problems)


def test_roads_crossing_mid_way_get_a_four_way_junction():
    p = plan(7)
    lanes_out = Counter(e.start_node for e in p.mobility.lanes())
    assert any(n.kind == "junction" and lanes_out[n.id] >= 4 for n in p.mobility.nodes)


# --- walker routes and per-entity streams (fix/walk-routes) ------------------------------

class _FirstChoice:
    """An adversarial stream: always takes the first option, paces at the middle of the band.
    The old blind walk with this stream walks into the first branch at every fork."""
    def choice(self, seq):
        return seq[0]

    def uniform(self, a, b):
        return (a + b) / 2


def _dead_end_fork():
    """door 0 —5 m— fork 1; fork → 21 m dead end (listed first); fork → 10 m → a 40 m loop."""
    from neighborhood.mobility import Mobility, WalkEdge
    pts = [(0, 0), (5, 0), (5, 21), (15, 0), (25, 0), (25, 10), (15, 10)]
    links = [("frontwalk", 0, 1), ("verge", 1, 2), ("verge", 1, 3),
             ("verge", 3, 4), ("verge", 4, 5), ("verge", 5, 6), ("verge", 6, 3)]
    walks = [WalkEdge(i, k, [pts[a], pts[b]], lot=1 if k == "frontwalk" else None, ends=(a, b))
             for i, (k, a, b) in enumerate(links)]
    return Mobility(nodes=[], edges=[], slots=[], walks=walks, walk_nodes=pts)


def test_walk_route_never_walks_into_a_dead_end_too_short_to_finish():
    from neighborhood import traffic as T
    m = _dead_end_fork()
    nb = m.walk_neighbours()
    reach = T._walk_reach(m, nb)
    assert reach[(0, 1)] == math.inf and reach[(1, 2)] == 0.0 and reach[(2, 3)] == math.inf
    params = LayoutParams(loop_seconds=60.0)      # wants ~41 m out: more than 5 + 21 m of dead end
    route = T._walk_route(_FirstChoice(), m, nb, reach, m.walks[0], params)
    assert route is not None and 1 not in route.edges
    walking = params.loop_seconds - 2 * T.mo.TURN_PAUSE        # length is kept to the mm, speed to 1e-4 m/s
    assert route.length == pytest.approx(route.speed * walking, abs=0.5e-3 + 0.5e-4 * walking)
    import random
    found = 0
    for i in range(200):                          # never via the dead end; a pace too fast for the
        route = T._walk_route(random.Random(i), m, nb, reach, m.walks[0], params)   # loop without
        assert route is None or 1 not in route.edges, i                             # retracing: none
        found += route is not None
    assert found > 100


def test_walk_route_uses_the_longest_dead_end_walk_when_it_is_within_the_band():
    from neighborhood import traffic as T
    m = _dead_end_fork()
    m.walks = m.walks[:2]                          # only the 26 m dead end is left
    nb = m.walk_neighbours()
    reach = T._walk_reach(m, nb)
    assert T._walk_route(_FirstChoice(), m, nb, reach, m.walks[0], LayoutParams(loop_seconds=60.0)) is None   # 26 m < the slowest pace
    loop = math.ceil((2 * 26 / 1.3 + 2 * T.mo.TURN_PAUSE) * 10) / 10       # a whole number of 10 Hz keys
    exact = LayoutParams(walk_speed=2 * 26 / (loop - 2 * T.mo.TURN_PAUSE), loop_seconds=loop)   # 26 m out at exactly the pace
    route = T._walk_route(_FirstChoice(), m, nb, reach, m.walks[0], exact)
    assert route is not None and route.edges == (0, 1)


def test_one_lots_household_change_leaves_every_other_lot_untouched(monkeypatch):
    from neighborhood import traffic as T
    base = plan(10, road_network="older")
    slots = Counter(s.lot for s in base.mobility.slots)
    lot = next(h.lot for h in base.households if h.cars_home < slots[h.lot] and h.cars == h.cars_home)
    real = T._household

    def one_more_car(seed, lot_id, share):
        cars, people, home = real(seed, lot_id, share)
        return (cars + 1, people, home + 1) if lot_id == lot else (cars, people, home)

    monkeypatch.setattr(T, "_household", one_more_car)
    changed = fresh_stages(LayoutParams(seed=10, road_network="older"), "mobility", "traffic", "surroundings", "yards", "trees")   # fresh: the patched code must run
    parked = lambda p: {a.name: a for a in p.agents if a.state == "parked" and a.owner != lot}
    walks = lambda p: Counter((a.owner, a.route) for a in p.agents if a.kind == "person" and a.owner != lot)
    assert sum(a.state == "parked" and a.owner == lot for a in changed.agents) == \
        sum(a.state == "parked" and a.owner == lot for a in base.agents) + 1
    assert parked(changed) == parked(base)
    assert walks(changed) == walks(base) and walks(base)


def test_walker_count_is_met_when_some_doors_cannot_walk(monkeypatch):
    from neighborhood import traffic as T
    base = plan(10, road_network="older")
    blocked = {a.owner for a in base.agents if a.kind == "person"}        # every door that walked before
    real = T._walk_route
    monkeypatch.setattr(T, "_walk_route", lambda r, m, nb, reach, door, params:
                        None if door.lot in blocked else real(r, m, nb, reach, door, params))
    p = fresh_stages(LayoutParams(seed=10, road_network="older"), "mobility", "traffic", "surroundings", "yards", "trees")   # fresh: the patched code must run
    walkers = [a for a in p.agents if a.kind == "person"]
    assert len(walkers) == p.params.walkers
    assert not {a.owner for a in walkers} & blocked
    assert not _check(p, p.agents)


@pytest.mark.parametrize("road_network, seed", seed_cases(SEEDS))
def test_no_connector_is_tighter_than_every_car_can_turn(road_network, seed):
    """Turns, cul-de-sac turnarounds and off-map turnarounds are arcs of at least the fleet's
    tightest turning radius (rear axle, inner front wheel at full lock), tangent to the lanes
    they join: the bicycle-model path every car class can follow."""
    from neighborhood.mobility import min_radius
    from neighborhood.vehicles import CAR_CLASSES, min_turn_radius
    fleet = max(min_turn_radius(c) for c in CAR_CLASSES.values())
    m = plan(seed, road_network=road_network).mobility
    tight = [(e.kind, e.id, round(min_radius(e.points), 2)) for e in m.edges
             if e.kind != "lane" and min_radius(e.points) < fleet]
    assert tight == []



def test_junctions_closer_than_their_trims_are_one_junction():
    """Offset T junctions 11 m apart on one road (hand-built: generated streets keep junctions
    150 ft apart or coincident since #48, but this guard must hold for any network): the stretch
    between them is shorter than the two junctions' trims, so it is inside one compound junction.
    It gets no lanes, and turns join the lanes entering the pair to those leaving it straight
    across: from the east a car turns right onto the north road at the far T. The network checks
    clean, every lane in has a turn out, and no connector is tighter than every car can turn."""
    from neighborhood.mobility import build_mobility, min_radius
    from neighborhood.streets import Road, StreetNetwork
    from neighborhood.vehicles import CAR_CLASSES, min_turn_radius
    params = LayoutParams(seed=1)
    w_c, w_l = params.collector_width, params.local_width   # side streets off a collector, as in the old seed 7
    net = StreetNetwork(200.0, 200.0, [Road(0, "collector", w_c, [(-100.0, 0.0), (100.0, 0.0)]),
                                       Road(1, "local", w_l, [(0.0, 0.0), (0.0, 100.0)]),     # north T at x = 0
                                       Road(2, "local", w_l, [(11.0, 0.0), (11.0, -100.0)])],  # south T at x = 11
                        [], [], 13.0)
    m = build_mobility(net, [], [], [], [], [], params)
    at = {n.position: n.id for n in m.nodes}
    west_t, east_t = at[(0.0, 0.0)], at[(11.0, 0.0)]
    lanes = [e for e in m.edges if e.kind != "turn"]
    assert not any({e.start_node, e.end_node} == {west_t, east_t} for e in lanes), "the 11 m link got lanes"
    across = [t for t in m.edges if t.kind == "turn"
              and {next(i for i in lanes if t.id in i.next).end_node, m.edges[t.next[0]].start_node} == {west_t, east_t}]
    assert across, "no turn joins the two Ts: the offset pair isn't one junction"
    east_to_north = [t for t in across if next(i for i in lanes if t.id in i.next).end_node == east_t
                     and m.edges[t.next[0]].start_node == west_t and m.edges[t.next[0]].points[-1][1] > 50]
    assert east_to_north, "no right turn from the east road onto the north road"
    for e in lanes:                                   # every lane into the pair has a way out
        if e.end_node in (west_t, east_t):
            assert e.next, e.id
    assert check_mobility(net, [], [], [], m, params) == []
    fleet = max(min_turn_radius(c) for c in CAR_CLASSES.values())
    assert all(min_radius(t.points) >= fleet for t in across)


def test_a_turn_no_car_can_make_is_an_error_naming_its_junction(monkeypatch):
    """No silent dead ends: if every turn out of a lane is dropped (here: no arc is accepted
    when the turns are built), building the network fails, naming the junction."""
    from neighborhood import mobility as M
    monkeypatch.setattr(M, "_pick_turn", lambda i, o, on_road, body, slack, r, land: None)
    with pytest.raises(ValueError, match=r"(junction|bend) node \d+ at .*: no turn out of lane"):
        fresh_stages(LayoutParams(seed=7), "mobility")        # fresh: the patched code must run


def test_unfittable_turns_are_dropped_and_a_lane_left_with_none_names_its_junction(monkeypatch):
    """A turn no arc fits (here: every turn sweeps 0.5 m over the kerb and no wider arc fits) is
    dropped, not raised. Dropping can't leave a lane with no way out: then building the network
    fails naming the junction and the dropped turns, instead of shipping a dead end."""
    from neighborhood import mobility as M
    monkeypatch.setattr(M, "_added_overhang", lambda pts, i, o, on_road, body: 0.5)
    monkeypatch.setattr(M, "_pick_radius", lambda i, o, on_road, body, slack, r=6.43, land=0.0: None)
    with pytest.raises(ValueError, match=r"node \d+ at .*: no turn out of lane \d+ .* turns dropped there: \[\("):
        fresh_stages(LayoutParams(seed=7), "mobility")        # fresh: the patched code must run


def test_a_turn_may_land_inside_its_lane_and_settle_onto_the_lane_line():
    """A left turn landing `land` towards the road centre: its arc ends that far left of the out
    lane's line, heading along it, and a gentle S takes it back onto the lane's first point."""
    from neighborhood.mobility import FIT_TOL, Edge, SETTLE_RADIUS, TURN_RADIUS, _turn, min_radius
    i = Edge(0, "lane", [(-30.0, 0.0), (0.0, 0.0)], 11.2, 0, 0, 0, 1)
    o = Edge(1, "lane", [(10.0, 20.0), (10.0, 60.0)], 11.2, 1, 1, 1, 2)
    plain, *_ = _turn(i, o, TURN_RADIUS)
    pts, more_in, more_out, landed = _turn(i, o, TURN_RADIUS, 0.5)
    assert landed and more_in == more_out == 0.0
    assert pts[0] == pytest.approx(i.points[-1]) and pts[-1] == pytest.approx(o.points[0])
    q = (9.5, 20.0 - math.sqrt(0.5 * (4 * SETTLE_RADIUS - 0.5)) - FIT_TOL)   # 0.5 m left of x = 10, an S before the lane
    assert min(math.dist(p_, q) for p_ in pts) < MM
    settle = [p_ for p_ in pts if p_[1] >= q[1] - MM]
    assert all(9.5 - MM <= x <= 10.0 + MM for x, _ in settle)           # the S stays in the lane
    assert pts[-2][0] == pytest.approx(10.0, abs=0.01)                 # ... and ends heading north
    assert min_radius(pts) >= TURN_RADIUS - 0.05
    assert min_radius(settle) >= SETTLE_RADIUS - 0.5


def test_a_turn_into_a_lane_trimmed_on_a_curve_follows_the_curve():
    """The turns' trims cut a lane back 12 m along a road curving right at 30 m. The turn joins
    the lane's untrimmed line where its arc fits and follows that line to the trimmed start,
    instead of aiming at a straight extension of the trimmed lane (a chord that leaves the lane
    and, on a tight enough curve, the road: postwar 52)."""
    from neighborhood.mobility import Edge, TURN_RADIUS, _dir, _turn, _turn_between, min_radius
    c, R, cut = (40.0, 5.0), 30.0, 12.0
    base = [(c[0] - R * math.cos(t), c[1] + R * math.sin(t)) for t in [k * math.pi / 2 / 200 for k in range(201)]]
    line = LineString(base)
    i = Edge(0, "lane", [(-30.0, 0.0), (0.0, 0.0)], 11.2, 0, 0, 0, 1)
    o = Edge(1, "lane", [tuple(q) for q in substring(line, cut, line.length).coords], 11.2, 1, 1, 1, 2, base=base)
    pts, more_in, more_out, _ = _turn(i, o, TURN_RADIUS)
    assert more_in == more_out == 0.0
    assert pts[0] == pytest.approx(i.points[-1]) and pts[-1] == pytest.approx(o.points[0])
    on_lane = [q for q in pts if line.distance(Point(q)) < 0.01]
    assert LineString(on_lane).length >= cut - 3.0              # it runs the curve, not a chord
    assert min_radius(pts) >= TURN_RADIUS - 0.05
    chord, *_ = _turn_between(i.points[-1], _dir(i.line, True), o.points[0], _dir(o.line, False), TURN_RADIUS)
    assert max(line.distance(Point(q)) for q in chord) > 0.5     # what it used to drive


def test_older_seed_11_builds_a_valid_network():
    """Regression: older 11's T at node 19 is a left turn into a lane against its kerb (parking
    along the far one). No arc on the lane line cleared the kerb; landing inside the lane does."""
    p = plan(11, road_network="older")
    assert check_mobility(p.net, p.lots, p.placements, p.houses, p.mobility, p.params) == []


def test_drive_walk_passes_a_parked_car():
    """Walkers go down a drive drive_walk_offset from its centreline: their checked body (PERSON_RADIUS
    plus motion's GAP_MARGIN) clears the widest car parked on the centreline, and stays on the drive."""
    from neighborhood.mobility import _fleet_envelope, drive_walk_offset
    from neighborhood.motion import GAP_MARGIN
    params = LayoutParams()
    off = drive_walk_offset(params)
    assert off - PERSON_RADIUS - GAP_MARGIN >= _fleet_envelope()[2]
    assert off + PERSON_RADIUS <= params.drive_width / 2


def test_walks_down_a_drive_keep_to_its_edge():
    """A front walk that ends at the drive runs on down it beside the centreline, not on it."""
    from neighborhood.mobility import drive_walk_offset
    p = plan(7)
    yards = {y.lot: y for y in p.yards}
    drives = {pl.lot: LineString(pl.drive_line) for pl in p.placements if pl.drive_line}
    seen = 0
    for w in p.mobility.walks:
        if w.kind != "frontwalk" or yards[w.lot].walk_end != "drive":
            continue
        join = Point(yards[w.lot].walk_line[-1])
        on_drive = w.line.difference(join.buffer(1.0)).intersection(drives[w.lot].buffer(p.params.drive_width / 2 - 0.05))
        if on_drive.is_empty:
            continue
        seen += 1
        assert on_drive.distance(drives[w.lot]) >= drive_walk_offset(p.params) - 0.05, w.lot
    assert seen


SWEEP_SEEDS = range(100)


def test_a_turn_sharpened_by_its_own_lane_trim_keeps_searching():
    """Seed 42 (node 17): landing a turn in its lane trims the out lane ~4 m back along a curving
    road, so the turn gets sharper (102° → 111°) and sweeps further at the same radius. That is
    new geometry, not a failed search: the turn tries on and fits; nothing is dropped."""
    p = plan(42)
    assert not check_mobility(p.net, p.lots, p.placements, p.houses, p.mobility, p.params)
    assert p.mobility.dropped_turns == []


def test_a_turn_no_car_can_make_is_dropped_with_a_reason_and_the_graph_still_connects():
    """Seed 47 (node 11): a 110° turn into a narrow street with a parking strip sweeps ~0.3 m over
    the far kerb at every radius the lanes leave room for. It's left out of the lane graph with
    its reason; cars route another way, and the plan and its manifest still build."""
    from neighborhood.scene import _traffic
    p = plan(47)
    assert not check_mobility(p.net, p.lots, p.placements, p.houses, p.mobility, p.params)
    (d,) = p.mobility.dropped_turns
    assert "over the kerb" in d.reason
    lanes_turned = {(a, b) for e in p.mobility.edges if e.kind == "turn"
                    for a in [x.id for x in p.mobility.edges if e.id in x.next] for b in e.next}
    assert (d.from_lane, d.to_lane) not in lanes_turned
    listed = _traffic(p)["dropped_turns"]
    assert [(t["node"], t["from_lane"], t["to_lane"]) for t in listed] == [(d.node, d.from_lane, d.to_lane)]


# Known failures of the sweep, each a strict xfail: the mark must go the moment its fix lands.
SWEEP_KNOWN = {
    ("postwar", 43): "node 3: lane 41's only turn out sweeps over the kerb at every radius and landing "
                     "(a 95 deg turn into a narrow street); pre-existing on main, follow-up after fix/drive-slot-clearance",
}


def _sweep_cases():
    return [pytest.param(*c.values, id=c.id, marks=[*c.marks, *([pytest.mark.xfail(reason=SWEEP_KNOWN[c.values], strict=True)]
                                                            if c.values in SWEEP_KNOWN else [])])
            for c in seed_cases(SWEEP_SEEDS)]


@pytest.mark.sweep
@pytest.mark.parametrize("road_network, seed", _sweep_cases())
def test_networks_build_and_check_for_seeds_0_to_99(road_network, seed):
    """Every plan builds a valid lane, parking and walk network: the next odd junction is caught
    here, not in an export. Every road network; plan-only (no traffic), ~12 s a plan."""
    p = stages(LayoutParams(seed=seed, road_network=road_network), "mobility")
    assert check_mobility(p.net, p.lots, p.placements, p.houses, p.mobility, p.params)[:3] == []
def test_a_drive_space_is_fitted_as_the_slot_stores_it():
    """Seed 88, lot 58: the last drive space was fitted at its exact pose, flush with the lot's
    0.3 m allowance, then stored to the millimetre, which put the car up to 0.4 mm past it. Spaces are
    now fitted at the stored pose, so every stored car is inside."""
    from shapely.geometry import Polygon
    from neighborhood.mobility import car_footprint
    p = stages(LayoutParams(seed=88), "mobility")
    lot = {l.id: Polygon(l.polygon).buffer(0.3) for l in p.lots}
    for s in p.mobility.slots:
        if s.kind != "kerb":
            assert lot[s.lot].contains(car_footprint(s.position, s.heading, s.length)), (s.id, s.lot)


def test_reading_an_edges_line_leaves_the_plan_pickling_the_same():
    """Edge.line caches its LineString on the edge; the cache is not state. A stage that reads
    lengths (traffic) must leave the shared mobility pickling as built, or the shared plan
    differs from a fresh one after an export (test_plan_cache)."""
    import pickle
    m = fresh_stages(LayoutParams(seed=7), "mobility").mobility
    before = pickle.dumps(m)
    assert sum(e.length for e in m.edges) > 0          # fills every edge's cache
    assert pickle.dumps(m) == before
    e = pickle.loads(pickle.dumps(m.edges[0]))
    assert e.length == m.edges[0].length               # the copy rebuilds its line
