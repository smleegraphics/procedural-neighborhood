"""Trees v0: placed into zones, off paving, apart, crowns clear of houses."""
import dataclasses
from collections import Counter

import pytest
from shapely.geometry import LineString, Point, Polygon

from neighborhood.lots import road_surface
from neighborhood.params import LayoutParams
from neighborhood.trees import WOODS_EDGE, check_trees
from conftest import fresh_stages, seed_cases, stages

SEEDS = range(1, 11)


@pytest.mark.parametrize("road_network, seed", seed_cases(SEEDS))
def test_trees_valid_for_many_seeds(road_network, seed):
    plan = stages(LayoutParams(seed=seed, road_network=road_network), "trees")
    assert check_trees(plan.net, plan.yards, plan.ground, plan.houses, plan.trees)[:3] == []
    kinds = Counter(t.kind for t in plan.trees)
    assert kinds["street"] and kinds["yard"] and kinds["woods"], kinds


def test_deterministic():
    assert stages(LayoutParams(seed=4), "trees").trees == fresh_stages(LayoutParams(seed=4), "trees").trees


def test_settings_turn_kinds_off():
    plan = stages(LayoutParams(seed=7, street_tree_share=0.0, yard_trees_max=0), "trees")
    assert {t.kind for t in plan.trees} <= {"woods", "parkland"}


def test_wider_woods_spacing_means_fewer_trees():
    dense = stages(LayoutParams(seed=7, woods_spacing=6.0), "trees").trees
    sparse = stages(LayoutParams(seed=7, woods_spacing=14.0), "trees").trees
    assert sum(t.kind == "woods" for t in sparse) < sum(t.kind == "woods" for t in dense) / 2


def test_open_space_woods_keep_a_mown_edge_along_roads():
    for seed in (1, 7):
        plan = stages(LayoutParams(seed=seed), "trees")
        road = road_surface(plan.net)
        woods = [t for t in plan.trees if t.kind == "woods" and t.zone.startswith("Terrain/OpenSpace")]
        assert woods
        assert min(Point(t.position).distance(road) for t in woods) >= WOODS_EDGE - 1e-6


def test_back_lot_woods_only_far_behind_the_house():
    plan = stages(LayoutParams(seed=1), "trees")
    houses = {h.lot: Polygon(h.footprint) for h in plan.houses}
    lot_woods = [t for t in plan.trees if t.kind == "woods" and t.zone.startswith("Lots/")]
    assert lot_woods, "deep lots should grow woods at the back"
    for t in lot_woods:
        assert t.zone.endswith("/BackLawn")
        lot = int(t.zone.split("/")[1][4:])
        assert Point(t.position).distance(houses[lot]) >= plan.params.back_woods_depth - 1e-6


def test_street_trees_roughly_match_lower_merion():
    """~30,000 street trees on 214 miles of road: one per ~11.5 m of road (docs/RESEARCH.md)."""
    plan = stages(LayoutParams(seed=7), "trees")
    road_m = sum(LineString(rd.points).length for rd in plan.net.roads)
    per_tree = road_m / sum(t.kind == "street" for t in plan.trees)
    assert 8.0 < per_tree < 20.0, per_tree


def _check(plan, trees):
    return check_trees(plan.net, plan.yards, plan.ground, plan.houses, trees)


def test_check_catches_a_tree_on_the_road():
    plan = stages(LayoutParams(seed=7), "trees")
    road = road_surface(plan.net)
    p = (road.geoms[0] if hasattr(road, "geoms") else road).representative_point()
    bad = dataclasses.replace(plan.trees[0], position=(p.x, p.y))
    assert any("paving" in m for m in _check(plan, [bad] + plan.trees[1:]))


def test_check_catches_trunks_too_close():
    plan = stages(LayoutParams(seed=7), "trees")
    t = plan.trees[0]
    twin = dataclasses.replace(t, position=(t.position[0] + 0.5, t.position[1]))
    assert any("of another" in m for m in _check(plan, plan.trees + [twin]))


def test_check_catches_a_crown_in_a_house():
    plan = stages(LayoutParams(seed=7), "trees")
    yard_tree = next(t for t in plan.trees if t.kind == "yard")
    big = dataclasses.replace(yard_tree, crown_reach=100.0)
    assert any("crown" in m for m in _check(plan, [big if t is yard_tree else t for t in plan.trees]))


def test_check_catches_a_tree_outside_its_zone():
    plan = stages(LayoutParams(seed=7), "trees")
    t = next(t for t in plan.trees if t.kind == "street")
    moved = dataclasses.replace(t, zone="Lots/Lot_0001/Ground/BackLawn")
    assert any("not inside" in m for m in _check(plan, [moved if x is t else x for x in plan.trees]))


def test_change_in_one_lot_only_moves_trees_in_it():
    """Placement draws from one stream per road side, lawn and open-space piece, so
    shrinking one lot's back lawn a little only moves trees in that lot: zones keep their
    trunks half a trunk gap from their edges, so no zone's placement depends on another's.
    Which model a tree gets can change further away: variety's neighbour rule follows chains
    of neighbours (see variety.py)."""
    from shapely.ops import unary_union

    from neighborhood.trees import plan_trees
    p = LayoutParams(seed=3)
    plan = stages(p, "trees")
    lot = next(y for y in plan.yards if any(z.name == "BackLawn" and z.area > 400 for z in y.zones))

    def shrink(z):
        if z.name != "BackLawn":
            return z
        return dataclasses.replace(z, polygons=[list(Polygon(q).buffer(-0.3, join_style=2).exterior.coords)[:-1]
                                                for q in z.polygons])

    yards = [dataclasses.replace(y, zones=[shrink(z) for z in y.zones]) if y is lot else y for y in plan.yards]
    after = plan_trees(plan.net, yards, plan.ground, plan.houses, p)
    lot_area = unary_union([Polygon(q) for z in lot.zones for q in z.polygons])

    def outside(trees):
        return sorted((t.position, t.height, t.shape) for t in trees if Point(t.position).distance(lot_area) > 1e-6)

    assert outside(plan.trees) and outside(after) == outside(plan.trees)
    assert after != plan.trees                                   # the lot's own trees did change


def test_trees_use_library_models_scaled_to_height():
    from neighborhood.trees import SPECIES_FOR, library
    plan = stages(LayoutParams(seed=5), "trees")
    lib = library()
    for t in plan.trees:
        proto = lib[t.species][t.variant]
        assert t.species == SPECIES_FOR[t.shape]
        assert abs(t.scale * proto.height - t.height) < 0.01
        assert abs(t.crown_diameter - proto.crown_diameter * t.scale) < 0.01
    oaks = {t.variant for t in plan.trees if t.species == "Oak"}
    assert oaks == set(range(len(lib["Oak"])))                     # every oak variant shows up


def test_each_tree_tint_is_its_species_calibration_times_a_small_variety():
    """tint = leaf_scale(species) x brightness in TINT_BRIGHTNESS, warmth within ±TINT_WARMTH."""
    from neighborhood.tree_library import SPECIES, leaf_scale
    from neighborhood.trees import SPECIES_FOR, TINT_BRIGHTNESS, TINT_STEPS, TINT_WARMTH
    trees = stages(LayoutParams(seed=7), "trees").trees
    assert {t.species for t in trees} == set(SPECIES_FOR.values())   # the azalea isn't placed yet
    for t in trees:
        r, g, b = (c / k for c, k in zip(t.tint, leaf_scale(SPECIES[t.species])))
        assert TINT_BRIGHTNESS[0] - 1e-3 <= g <= TINT_BRIGHTNESS[1] + 1e-3
        assert abs(r / g - 1) <= TINT_WARMTH + 2e-3 and abs(b / g - 1) <= TINT_WARMTH + 2e-3
    # a few looks per model, not one per tree: each look is one shared prototype in Isaac
    looks = {(t.species, t.variant, t.tint) for t in trees}
    assert len(looks) <= len({(t.species, t.variant) for t in trees}) * TINT_STEPS ** 2
