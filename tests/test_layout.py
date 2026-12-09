"""Streets and lots: validity over many seeds, determinism, and checks that catch real faults."""
import dataclasses
import functools
import math

import pytest
from shapely.geometry import Point, Polygon
from shapely.affinity import translate

from neighborhood.lots import check_lots, plan_lots
from neighborhood.params import ROAD_NETWORKS, LayoutParams, schema
import neighborhood.streets as streets
from neighborhood.streets import ESTATE_DRIVE_GAP, ESTATE_GAP, PATTERNS, check_network, plan_streets
from conftest import seed_cases

SEEDS = range(1, 61)


def layout(seed=1, **kw):
    p = LayoutParams(seed=seed, **kw)
    net = plan_streets(p)
    return p, net, plan_lots(net, p)


@functools.lru_cache(maxsize=None)
def _shared_layout(seed=1, **kw):
    """layout(), built once per worker for the read-only many-seed checks (the older-network
    ones share their 60 layouts). Determinism and monkeypatched tests use a fresh layout()."""
    return layout(seed, **kw)


# --- validity over many seeds ------------------------------------------------------

@pytest.mark.parametrize("road_network, seed", seed_cases(SEEDS))
def test_streets_and_lots_valid_for_many_seeds(road_network, seed):
    p, net, lots = _shared_layout(seed, road_network=road_network)
    assert lots, "no lots"
    assert (check_network(net) + check_lots(net, lots, p))[:3] == []


def test_every_block_gets_a_known_pattern_and_green_is_capped():
    for seed in SEEDS:
        _, net, _ = _shared_layout(seed, green_blocks_max=0)
        assert all(b.pattern in PATTERNS for b in net.blocks)
        assert not any(b.pattern == "green" for b in net.blocks)


def test_no_lots_in_green_or_estate_blocks_except_estate_lots():
    for seed in SEEDS:
        _, net, lots = _shared_layout(seed)
        for lot in lots:
            if lot.kind != "estate" and lot.block is not None:
                assert net.blocks[lot.block].pattern not in ("green", "estate")


def test_every_estate_lot_is_reached_by_its_drive():
    for seed in SEEDS:
        _, net, lots = _shared_layout(seed, road_network="older")
        for lot in (x for x in lots if x.kind == "estate"):
            assert len(lot.access) > 2, "estate drives are curved paths, not stubs"
            assert Polygon(lot.polygon).contains(Point(lot.access[-1])), "drive must end inside its lot"


def test_estates_are_spread_out_and_each_drive_has_its_own_lot():
    per_block = []
    for seed in SEEDS:
        _, net, lots = _shared_layout(seed, road_network="older")
        estates = [Polygon(l.polygon) for l in lots if l.kind == "estate"]
        assert len(estates) == len(net.estate_drives)
        for i, a in enumerate(estates):
            assert all(a.distance(b) >= ESTATE_GAP - 1e-6 for b in estates[i + 1:])
        per_block += [sum(d["block"] == b.id for d in net.estate_drives) for b in net.blocks if b.pattern == "estate"]
    assert per_block and sum(n >= 2 for n in per_block) >= 0.75 * len(per_block)   # most estate blocks hold 2–3


# --- determinism --------------------------------------------------------------------

def test_same_seed_same_layout():
    a, b = layout(7), layout(7)
    assert a[1] == b[1] and a[2] == b[2]


def test_different_seeds_differ():
    assert layout(7)[1].roads != layout(8)[1].roads


def test_lot_settings_do_not_reshuffle_streets():
    _, net_a, _ = layout(7)
    _, net_b, lots_b = layout(7, lot_frontage_min=30.0, lot_frontage_max=45.0)
    assert net_a == net_b
    assert lots_b


def test_a_change_inside_one_block_does_not_reshuffle_the_others(monkeypatch):
    seed = next(s for s in SEEDS if len({b.pattern for b in layout(s)[1].blocks} - {"green", "estate"}) >= 2)
    before = layout(seed)[1]
    changed = next(b for b in before.blocks if b.pattern not in ("green", "estate"))
    fn = streets.PATTERN_FN[changed.pattern]

    def extra_draws(r):
        r.random(), r.random()          # the pattern now uses more random numbers
        return fn(r)
    monkeypatch.setitem(streets.PATTERN_FN, changed.pattern, extra_draws)
    after = plan_streets(LayoutParams(seed=seed))
    assert [b.pattern for b in after.blocks] == [b.pattern for b in before.blocks]
    for b in before.blocks:
        if b.pattern != changed.pattern:
            assert [r.points for r in after.roads if r.block == b.id] == [r.points for r in before.roads if r.block == b.id]


# --- the checks catch real faults ------------------------------------------------

def test_check_catches_overlapping_lots():
    p, net, lots = layout(7)
    bad = dataclasses.replace(lots[0], id=999, polygon=list(translate(Polygon(lots[0].polygon), 5, 0).exterior.coords)[:-1])
    assert any("overlap" in m for m in check_lots(net, lots + [bad], p))


def test_check_catches_lot_on_the_road():
    p, net, lots = layout(7)
    from shapely.geometry import LineString
    x, y = LineString(net.roads[0].points).interpolate(0.5, normalized=True).coords[0]   # mid-arterial
    on_road = [(x - 5, y - 5), (x + 5, y - 5), (x + 5, y + 5), (x - 5, y + 5)]
    bad = dataclasses.replace(lots[0], id=999, polygon=on_road)
    assert any("road reserve" in m for m in check_lots(net, [bad], p))


def test_check_catches_a_junction_gap():
    _, net, _ = layout(7)
    rd = next(r for r in net.roads if r.cls == "local" and not r.closed)
    x, y = rd.points[0]
    rd.points[0] = (x + 0.5, y + 0.5)
    assert any("misses its junction" in m or "not a vertex" in m for m in check_network(net))


def test_check_catches_blocks_sharing_an_outline():
    _, net, _ = layout(7)
    net.blocks[1].polygon = list(net.blocks[0].polygon)
    assert any("share one outline" in m for m in check_network(net))


# --- parameters ----------------------------------------------------------------

def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        LayoutParams(road_network="manhattan")
    with pytest.raises(ValueError):
        LayoutParams(map_width=50.0)
    with pytest.raises(ValueError):
        LayoutParams.from_dict({"seed": 1, "nonsense": 2})


def test_schema_lists_every_parameter():
    props = schema()["properties"]
    assert set(props) == {f.name for f in dataclasses.fields(LayoutParams)}
    assert props["road_network"]["enum"] == list(ROAD_NETWORKS)


def test_density_changes_lot_count():
    sparse = len(layout(7, home_density=0.6)[2])
    dense = len(layout(7, home_density=1.5)[2])
    assert dense > sparse * 1.3


def _estate_net():
    for seed in SEEDS:
        net = layout(seed, road_network="older")[1]
        if len(net.estate_drives) >= 2:
            return net
    raise AssertionError("no layout with two estates")


def test_check_catches_estates_too_close():
    net = _estate_net()
    a, b = net.estate_drives[:2]
    b["lot"] = [(x + 1.0, y) for x, y in a["lot"]]
    assert any("estate lots" in m and "closer" in m for m in check_network(net))


def test_check_catches_an_estate_drive_brushing_another_lot():
    net = _estate_net()
    a, b = net.estate_drives[:2]
    edge = Polygon(b["lot"]).exterior.coords[0]
    a["points"] = a["points"][:-1] + [(edge[0] - ESTATE_DRIVE_GAP / 2, edge[1])]
    assert any("passes within" in m for m in check_network(net))


def test_check_catches_an_estate_drive_without_a_lot():
    p, net, lots = layout(next(s for s in SEEDS if layout(s, road_network="older")[1].estate_drives), road_network="older")
    lots = [l for l in lots if l.kind != "estate"]
    assert any("every drive needs its lot" in m for m in check_lots(net, lots, p))

