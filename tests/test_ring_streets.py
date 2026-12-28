"""Ring streets: the suburb continuing past the map edge (streets.plan_ring_streets).

The map's own net must never change: every plan_streets result is locked to the pickle hash
taken on main 32f204d (scripts/analysis/hash_streets.py), for every road network and seeds 0-49.
"""
import hashlib
import json
import pickle
from pathlib import Path

import pytest

from neighborhood.params import ROAD_NETWORKS, LayoutParams
from neighborhood.streets import plan_streets

LOCK = json.loads((Path(__file__).parent / "data" / "streets_pickle_sha256.json").read_text())


@pytest.mark.parametrize("network", ROAD_NETWORKS)
def test_map_streets_match_the_lock(network):
    changed = [s for s in range(50)
               if hashlib.sha256(pickle.dumps(plan_streets(LayoutParams(seed=s, road_network=network)), protocol=4))
               .hexdigest() != LOCK[f"{network}-{s}"]]
    assert changed == [], f"plan_streets changed for {network} seeds {changed}"


# --- the ring --------------------------------------------------------------------------------

import math  # noqa: E402

from shapely.geometry import LineString, Point, Polygon, box  # noqa: E402
from shapely.ops import substring  # noqa: E402

from conftest import seed_cases  # noqa: E402
from neighborhood.streets import (CONTINUE_STRAIGHT, JUNCTION_SPACING, _nodes, check_network, edge_ends,  # noqa: E402
                                  plan_ring_streets)
from neighborhood.surroundings import road_ends  # noqa: E402

SEEDS = (1, 7, 42)
REACH = 400.0


def _ring(network, seed, reach=REACH):
    params = LayoutParams(seed=seed, road_network=network)
    net = plan_streets(params)
    return params, net, plan_ring_streets(net, params, reach)


@pytest.mark.parametrize("network, seed", seed_cases(SEEDS))
def test_ring_leaves_the_map_net_untouched_and_is_deterministic(network, seed):
    params = LayoutParams(seed=seed, road_network=network)
    net = plan_streets(params)
    before = pickle.dumps(net, protocol=4)
    ring = plan_ring_streets(net, params, REACH)
    assert pickle.dumps(net, protocol=4) == before
    assert pickle.dumps(plan_ring_streets(plan_streets(params), params, REACH), protocol=4) == pickle.dumps(ring, protocol=4)


@pytest.mark.parametrize("network, seed", seed_cases(SEEDS))
def test_continuations_meet_the_map_ends_exactly(network, seed):
    _, net, ring = _ring(network, seed)
    ends = edge_ends(net)
    # the same ends surroundings finds, and on every seed the arterial W/E, collector W/E and N
    assert sorted((e.road, e.end) for e in ends) == sorted((rid, 0 if tag == "Start" else -1)
                                                           for rid, tag, *_ in road_ends(net, (net.width / 2, net.depth / 2)))
    assert sorted((net.roads[e.road].cls, e.side) for e in ends) == [
        ("arterial", 1), ("arterial", 3), ("collector", 1), ("collector", 2), ("collector", 3)]
    for e, rd in zip(ends, ring.roads):
        src = net.roads[e.road]
        assert rd.points[0] == e.point                      # gap 0
        assert (rd.cls, rd.width) == (src.cls, src.width)
        d = (rd.points[1][0] - rd.points[0][0], rd.points[1][1] - rd.points[0][1])
        heading = math.degrees(math.acos(min(1.0, (d[0] * e.out[0] + d[1] * e.out[1]) / math.hypot(*d))))
        assert heading < 1.0, (rd.id, heading)
        hx, hy = ring.width / 2, ring.depth / 2
        assert max(abs(rd.points[-1][0]) - hx, abs(rd.points[-1][1]) - hy) == pytest.approx(0, abs=1e-6)  # on the outer edge
        # spaced across the edge too: the ring's first junction on the continuation and the map's last
        # on its road are JUNCTION_SPACING apart (measured, not enforced: tightest 80 m over 45 plans)
        ring_first = min((n.s for n in _nodes(rd, ring.roads, ring.bulbs)), default=math.inf)
        map_line = LineString(src.points)
        map_last = min(((map_line.length - n.s) if e.end == -1 else n.s for n in _nodes(src, net.roads, net.bulbs)),
                       default=math.inf)
        assert ring_first + map_last >= JUNCTION_SPACING, rd.id


@pytest.mark.parametrize("network, seed", seed_cases(SEEDS))
def test_nothing_of_the_ring_is_inside_the_map(network, seed):
    params, net, ring = _ring(network, seed)
    inside = box(-net.width / 2, -net.depth / 2, net.width / 2, net.depth / 2)
    n_cont = len(edge_ends(net))
    for rd in ring.roads:
        line = LineString(rd.points)
        if rd.id < n_cont:      # a continuation's first metres touch its end point
            line = substring(line, CONTINUE_STRAIGHT, line.length)
        assert line.buffer(rd.width / 2 + params.verge).intersection(inside).area < 1e-6, rd.id
    for b in ring.blocks:
        assert Polygon(b.polygon).intersection(inside).area < 1e-6, b.id
    for c in ring.bulbs:
        assert Point(c).buffer(ring.bulb_radius + params.verge).intersection(inside).area < 1e-6
    for d in ring.estate_drives:
        assert Polygon(d["lot"]).intersection(inside).area < 1e-6


@pytest.mark.parametrize("network, seed", seed_cases(SEEDS))
def test_ring_passes_the_street_checks_with_ids_as_positions(network, seed):
    _, net, ring = _ring(network, seed)
    assert check_network(ring) == []
    assert [rd.id for rd in ring.roads] == list(range(len(ring.roads)))
    assert [b.id for b in ring.blocks] == list(range(len(ring.blocks)))
    assert all(rd.block is None or 0 <= rd.block < len(ring.blocks) for rd in ring.roads)
    assert (ring.width, ring.depth) == (net.width + 2 * REACH, net.depth + 2 * REACH)
    # the ring's blocks tile it: map + blocks + roads cover the whole outer rectangle
    assert sum(Polygon(b.polygon).area for b in ring.blocks) + net.width * net.depth == pytest.approx(
        ring.width * ring.depth, rel=1e-6)


@pytest.mark.parametrize("reach", (250.0, 300.0))
def test_ring_works_at_other_reaches(reach):
    _, net, ring = _ring("mainline", 7, reach)
    assert check_network(ring) == []
    assert len(ring.blocks) >= 8


def test_downstream_stages_take_the_ring_unchanged():
    from neighborhood.lots import plan_lots
    from neighborhood.placement import plan_placement
    from neighborhood.street_edge import plan_street_edges
    params, _, ring = _ring("mainline", 7)
    assert len(plan_street_edges(ring, params)) == len(ring.roads)
    lots = plan_lots(ring, params)
    assert len(lots) > 300
    assert any(pl.footprint is not None for pl in plan_placement(ring, lots, params))


# Plans that failed the 3-network x 50-seed sweep before _pattern_fits measured each cause.
SWEEP_CASES = [("older", 48, 400.0),      # entry held by a four-way 10.3 m from a radial's tee across the loop
               ("postwar", 46, 250.0),    # a loop's ring too tight for its block, thrown 400 m when curved
               ("mainline", 5, 400.0),    # a crescent arm snapped onto the side road
               ("older", 3, 250.0),       # the same, along the block edge
               ("postwar", 26, 400.0),    # a four-way across the loop pulled an arm 38.7 m from its sibling
               ("mainline", 7, 300.0),    # a grid's arms 40.6 m apart on the arterial
               ("mainline", 7, 250.0),    # a branch between a crossing and a turnaround
               ("older", 0, 250.0),       # four-ways across a continuation moved a crescent's arms 41 m apart
               ("older", 16, 250.0)]      # the same


@pytest.mark.parametrize("network, seed, reach", SWEEP_CASES)
def test_sweep_regressions_pass_the_street_checks(network, seed, reach):
    _, _, ring = _ring(network, seed, reach)
    assert check_network(ring) == []
