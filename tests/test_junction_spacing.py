"""Junctions along a road are at least streets.JUNCTION_SPACING (150 ft) apart or coincide: Lower Merion's
SALDO (Draft 1.0, Oct 2021) §4.9.M(11)(c). Moved streets still meet their road square (§4.9.M(4))."""
import math

import pytest

from neighborhood.params import ROAD_NETWORKS, LayoutParams
from neighborhood.streets import (APPROACH_MIN_ANGLE, JUNCTION_SPACING, _approach_angle, _nodes, check_network,
                                  plan_streets)

CASES = [(rn, s) for rn in ROAD_NETWORKS for s in (4, 5, 6, 7, 8, 17, 46, 58)]


@pytest.mark.parametrize("network, seed", CASES)
def test_junctions_along_every_road_are_spaced_or_coincide(network, seed):
    net = plan_streets(LayoutParams(seed=seed, road_network=network))
    assert check_network(net) == []
    for P in net.roads:
        nodes = _nodes(P, net.roads, net.bulbs)
        assert all(b.s - a.s >= JUNCTION_SPACING - 1e-3 for a, b in zip(nodes, nodes[1:])), P.id
        assert all(len(n.arms) <= 2 for n in nodes), P.id      # §4.9.M(2): no more than two streets at a point


def test_mainline_7_offset_entries_became_four_ways():
    # v1-agents' case: on main, entries met collector 1 11.4 and 11.7 m apart from opposite sides.
    net = plan_streets(LayoutParams(seed=7, road_network="mainline"))
    nodes = _nodes(net.roads[1], net.roads, net.bulbs)
    fours = [n for n in nodes if len(n.arms) == 2 and n.arms[0][2] * n.arms[1][2] == -1]
    assert len(fours) >= 2


def test_moved_streets_still_meet_their_road_square():
    for network, seed in CASES:
        net = plan_streets(LayoutParams(seed=seed, road_network=network))
        for P in net.roads:
            for n in _nodes(P, net.roads, net.bulbs):
                for rd, e, _ in n.arms:
                    if e is not None and rd.cls == "local" and rd.block is not None and P.cls == "local":
                        assert _approach_angle(rd, e, P) >= APPROACH_MIN_ANGLE - 1, (network, seed, rd.id)


def test_check_catches_offset_junctions():
    net = plan_streets(LayoutParams(seed=7, road_network="mainline"))
    P = net.roads[1]
    rd, e, _ = next(a for n in _nodes(P, net.roads, net.bulbs) for a in n.arms if a[1] is not None)
    i = P.points.index(rd.points[e])
    step = P.points[i + 1] if math.dist(P.points[i + 1], P.points[i]) > 5 else P.points[i + 2]
    q = (P.points[i][0] + (step[0] - P.points[i][0]) * 0.5, P.points[i][1] + (step[1] - P.points[i][1]) * 0.5)
    rd2 = next(o for o in net.roads if o.cls == "local" and not o.closed and o is not rd)
    P.points.insert(i + 1, q)
    rd2.points[0] = q
    assert any("spacing" in m for m in check_network(net))


@pytest.mark.parametrize("network", ["mainline", "postwar"])
def test_no_junction_sits_next_to_a_turnaround(network):
    # Regression (Dec 6, #48): on seed 5 the spacing pass slid a branch to 16.5 m from road 6's bulb
    # centre, leaving no room for a lane between the junction and the turnaround. A turnaround is
    # spaced like a junction now.
    net = plan_streets(LayoutParams(seed=5, road_network=network))
    rd = net.roads[6]
    bulb = next(b for b in net.bulbs if math.dist(b, rd.points[-1]) < 1 or math.dist(b, rd.points[0]) < 1)
    for o in net.roads:
        if o is not rd and not o.closed:
            for q in (o.points[0], o.points[-1]):
                if min(math.dist(q, p) for p in rd.points) < 1e-6:
                    assert math.dist(q, bulb) >= JUNCTION_SPACING - 1e-3, (o.id, math.dist(q, bulb))
    assert check_network(net) == []


def test_check_catches_a_junction_next_to_a_turnaround():
    net = plan_streets(LayoutParams(seed=5, road_network="mainline"))
    rd = net.roads[6]
    e = -1 if any(math.dist(b, rd.points[-1]) < 1 for b in net.bulbs) else 0
    branch = next(o for o in net.roads if o is not rd and not o.closed and o.cls == "local"
                  and min(math.dist(o.points[0], p) for p in rd.points) < 1e-6)
    near = rd.points[e - 3] if e == -1 else rd.points[3]          # a few metres from the bulb centre
    branch.points[0] = near
    assert any("spacing" in m for m in check_network(net))
