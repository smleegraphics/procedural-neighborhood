"""Streets v1 item 2: realism numbers against real Bryn Mawr (RESEARCH §10-11).

Guards the measures that already match; the rest (driveways, lot spread, setback spread) are
reported, not enforced, until flag lots and calibration (items 3-4) land."""
from collections import defaultdict

import pytest

from neighborhood import realism as R
from neighborhood.lots import plan_lots
from neighborhood.params import ROAD_NETWORKS, LayoutParams
from neighborhood.placement import plan_placement
from neighborhood.streets import Road, StreetNetwork, plan_streets

SEEDS = range(1, 6)


@pytest.fixture(scope="module")
def pooled():
    j, lots = defaultdict(int), defaultdict(list)
    for rn in ROAD_NETWORKS:
        for seed in SEEDS:
            p = LayoutParams(seed=seed, road_network=rn)
            net = plan_streets(p)
            ls = plan_lots(net, p)
            for k, v in R.junction_counts(net).items():
                j[k] += v
            for k, v in R.lot_measures(net, ls, plan_placement(net, ls, p), p.verge).items():
                lots[k] += v
    return dict(j), lots


def test_mostly_t_junctions_like_bryn_mawr(pooled):
    j, _ = pooled
    share = j["t"] / (j["t"] + j["four_way"])
    assert j["four_way"] > 0                          # the frame's collectors cross
    assert abs(share - R.BRYN_MAWR["t_share"]) < 0.10, share


def test_lots_per_culdesac_match(pooled):
    _, lots = pooled
    assert R.pct(lots["lots_per_culdesac"], (50,)) == [R.BRYN_MAWR["lots_per_culdesac"][2]]


def _net(roads):
    return StreetNetwork(width=200, depth=200, roads=roads, blocks=[], bulbs=[], bulb_radius=13)


def test_junction_counts_on_a_hand_made_network():
    """A through road; a street ending on it (T); a street crossing it (four-way); a street with
    a free end (dead end); a road leaving the map (not a dead end)."""
    through = Road(0, "collector", 11, [(-100, 0), (100, 0)])
    t = Road(1, "local", 8, [(-50, 0), (-50, 40)])
    cross = Road(2, "local", 8, [(20, -40), (20, 40)])
    j = R.junction_counts(_net([through, t, cross]))
    # map-edge ends of road 0 aren't counted; road 1's far end and road 2's two ends are dead ends
    assert j == {"t": 1, "four_way": 1, "dead_end": 3}


def test_winding_of_a_straight_and_a_bent_road():
    straight = Road(0, "local", 8, [(0, 0), (30, 0)])
    bent = Road(1, "local", 8, [(0, 10), (30, 40), (60, 10)])
    w = R.winding(_net([straight, bent]))
    assert w[0] == pytest.approx(1.0) and w[1] == pytest.approx(2 ** 0.5)


def test_measure_shape():
    p = LayoutParams(seed=7, road_network="mainline")
    net = plan_streets(p)
    ls = plan_lots(net, p)
    m = R.measure(net, ls, plan_placement(net, ls, p), p.verge)
    assert set(m) >= {"junctions", "winding", "driveway_m", "lot_area_m2", "frontage_m",
                      "setback_std_per_side_m", "lots_per_culdesac"}
    assert 0 < m["junctions"]["t_share"] <= 1
