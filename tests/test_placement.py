"""House Placement and lot buildability: validity over many seeds, Bryn Mawr-like counts,
determinism, and checks that catch planted faults."""
import dataclasses
import statistics

import pytest
from shapely.affinity import translate
from shapely.geometry import Point, Polygon

from neighborhood.lots import buildable, plan_lots
from neighborhood.params import ROAD_NETWORKS, LayoutParams
from neighborhood.placement import STYLES, check_placement, plan_placement
from neighborhood.streets import plan_streets

SEEDS = range(1, 21)


def layout(seed=7, **kw):
    p = LayoutParams(seed=seed, **kw)
    net = plan_streets(p)
    lots = plan_lots(net, p)
    return p, net, lots, plan_placement(net, lots, p)


@pytest.mark.parametrize("road_network", ROAD_NETWORKS)
def test_placements_valid_and_nearly_every_lot_gets_a_house(road_network):
    failures, houses, total = {}, 0, 0
    for seed in SEEDS:
        p, net, lots, pl = layout(seed, road_network=road_network)
        problems = check_placement(net, lots, pl, p)
        if problems:
            failures[seed] = problems[:3]
        built = sum(x.footprint is not None for x in pl)
        assert built >= 0.9 * len(lots), (seed, built, len(lots))
        houses, total = houses + built, total + len(lots)
    assert not failures, failures
    assert houses >= 0.97 * total   # Bryn Mawr: 94–99% of residential lots have a house (Dec 4 check)


def test_every_lot_is_buildable():
    for seed in SEEDS:
        p, net, lots, _ = layout(seed)
        assert all(buildable(net, l, Polygon(l.polygon), p) for l in lots)


def test_culdesacs_are_ringed_with_lots():
    counts = []
    for seed in SEEDS:
        p, net, lots, _ = layout(seed, road_network="postwar")
        polys = [Polygon(l.polygon) for l in lots]
        for b in net.bulbs:
            counts.append(sum(g.distance(Point(b)) < net.bulb_radius + p.verge + 2 for g in polys))
    assert counts and 3 <= statistics.median(counts) <= 6   # Bryn Mawr median 4 (Dec 4 check)


def test_same_seed_same_placement_and_styles_are_known():
    assert layout(7)[3] == layout(7)[3]
    assert {x.style for x in layout(7)[3]} <= set(STYLES)


def test_placement_settings_do_not_reshuffle_streets():
    assert layout(7)[1] == layout(7, setback_min=10.0, setback_max=12.0)[1]


# --- the checks catch real faults --------------------------------------------------

def _first_house(pl):
    return next(i for i, x in enumerate(pl) if x.footprint)


def _with(pl, i, **changes):
    out = list(pl)
    out[i] = dataclasses.replace(pl[i], **changes)
    return out


def test_check_catches_a_house_outside_its_lot():
    p, net, lots, pl = layout()
    i = _first_house(pl)
    moved = list(translate(Polygon(pl[i].footprint), 200, 0).exterior.coords)[:-1]
    assert any("outside its lot" in m for m in check_placement(net, lots, _with(pl, i, footprint=moved), p))


def test_check_catches_a_house_facing_away():
    p, net, lots, pl = layout()
    i = next(i for i, x in enumerate(pl) if x.footprint and lots[i].kind == "street_front")
    fx, fy = pl[i].facing
    assert any("doesn't face" in m for m in check_placement(net, lots, _with(pl, i, facing=(-fx, -fy)), p))


def test_check_catches_setbacks_that_dont_match_along_a_street():
    p, net, lots, pl = layout()
    sides = {}
    for i, x in enumerate(pl):
        if x.footprint and x.street_side:
            sides.setdefault(x.street_side, []).append(i)
    i = max(sides.values(), key=len)[0]          # a house with neighbours on its side of the street
    fx, fy = pl[i].facing
    back = list(translate(Polygon(pl[i].footprint), -5 * fx, -5 * fy).exterior.coords)[:-1]   # 5 m deeper
    assert any("don't match" in m for m in check_placement(net, lots, _with(pl, i, footprint=back), p))


def test_check_catches_a_driveway_into_a_house():
    p, net, lots, pl = layout()
    i = _first_house(pl)
    assert any("runs into a house" in m for m in check_placement(net, lots, _with(pl, i, drive=pl[i].footprint), p))


# --- detached garages ----------------------------------------------------------------

def _detached(pl):
    return next(i for i, x in enumerate(pl) if x.garage_kind == "detached")


def test_detached_garages_sit_behind_the_house_with_the_drive_running_past_it():
    p, net, lots, pl = layout()
    detached = [x for x in pl if x.garage_kind == "detached"]
    assert detached and all(x.garage for x in detached)
    assert all(x.garage is None for x in pl if x.garage_kind == "attached")
    for x in detached:
        house, shed, drive = Polygon(x.footprint), Polygon(x.garage), Polygon(x.drive)
        fx, fy = x.facing
        depth = lambda g: -(g.centroid.x * fx + g.centroid.y * fy)      # further into the lot = larger
        assert depth(shed) > depth(house)
        assert drive.distance(house) > 0.5 and Point(x.drive_line[-1]).distance(shed.exterior) < 1e-6
    assert all(not lots[i].private_drive for i, x in enumerate(pl) if x.garage_kind == "detached")


def test_the_garage_draw_moves_nothing_else():
    """Its own seed stream: making every garage attached leaves every attached lot where it was."""
    import neighborhood.placement as P
    p, net, lots, pl = layout()
    saved = dict(P.DETACHED_SHARE)
    try:
        P.DETACHED_SHARE.update({k: 0.0 for k in saved})
        _, _, _, attached_only = layout()
    finally:
        P.DETACHED_SHARE.update(saved)
    for a, b in zip(pl, attached_only):
        if a.garage_kind == "attached":
            assert a == b


def test_check_catches_a_detached_garage_outside_its_lot_or_off_the_drive():
    p, net, lots, pl = layout()
    i = _detached(pl)
    away = list(translate(Polygon(pl[i].garage), 300, 0).exterior.coords)[:-1]
    assert any("outside its lot" in m for m in check_placement(net, lots, _with(pl, i, garage=away), p))
    fx, fy = pl[i].facing
    back = list(translate(Polygon(pl[i].garage), -2 * fx, -2 * fy).exterior.coords)[:-1]   # 2 m deeper
    assert any("doesn't end at the garage" in m for m in check_placement(net, lots, _with(pl, i, garage=back), p))


# --- style mix (LayoutParams.style_weight_<style>) ---------------------------------------------

def test_equal_style_weights_keep_the_uniform_draw():
    """Equal weights, at any scale, make the draw the generator always made: the default mix
    reproduces every earlier layout."""
    from neighborhood.placement import pick_style
    from neighborhood.rng import stream
    for k in range(50):
        old = stream(7, f"placement:{k}")
        expected = STYLES[old.randrange(len(STYLES))]
        assert pick_style(stream(7, f"placement:{k}"), (1.0,) * 4) == expected
        assert pick_style(stream(7, f"placement:{k}"), (3.0,) * 4) == expected
    weights = {f"style_weight_{s}": 3.0 for s in STYLES}
    assert layout(7)[3] == layout(7, **weights)[3]


def test_a_skewed_style_mix_shifts_the_counts():
    """Ranches weighted 10 against 1s: expected share 10/13 ≈ 77%, against ~25% by default."""
    def ranch_share(**kw):
        styles = [pl.style for seed in range(1, 11) for pl in layout(seed, **kw)[3] if pl.footprint is not None]
        return sum(s == "stone_ranch" for s in styles) / len(styles)
    base, skewed = ranch_share(), ranch_share(style_weight_stone_ranch=10.0)
    assert 0.18 < base < 0.32, base
    assert skewed > 0.65, skewed
    none = ranch_share(style_weight_stone_ranch=0.0)
    assert none == 0.0


@pytest.mark.parametrize("kw", [{"style_weight_tudor_revival": -0.1}, {"style_weight_stone_ranch": 10.5},
                                {f"style_weight_{s}": 0.0 for s in STYLES}])
def test_style_weights_out_of_range_or_all_zero_are_refused(kw):
    with pytest.raises(ValueError):
        LayoutParams(**kw)


def test_every_style_has_a_weight():
    names = {f.name for f in dataclasses.fields(LayoutParams) if f.name.startswith("style_weight_")}
    assert names == {f"style_weight_{s}" for s in STYLES}
