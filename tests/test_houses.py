"""Houses: every placed footprint gets a house that follows its style's rules and keeps the
hand-off promises to Yard Layout (doors, parts, garage, walls)."""
import dataclasses

import math

import pytest
from shapely.geometry import LineString, Point, Polygon

from neighborhood import house_geometry as hg
from neighborhood.house_details import built_shells
from neighborhood.house_materials import ROOF_FINISHES, WALL_FINISHES
from neighborhood.houses import (STYLE_RULES, Garage, check_houses, doors, house_shells, house_walls,
                                  wall_boxes)
from neighborhood.usd_checks import _solid_problems
from neighborhood.params import LayoutParams
from conftest import fresh_stages, seed_cases, stages

SEEDS = range(1, 21)


@pytest.mark.parametrize("road_network, seed", seed_cases(SEEDS))
def test_houses_valid_for_many_seeds(road_network, seed):
    plan = stages(LayoutParams(seed=seed, road_network=road_network), "houses")
    assert check_houses(plan.placements, plan.houses)[:3] == []
    assert len(plan.houses) == sum(pl.footprint is not None for pl in plan.placements)


def test_same_seed_same_houses_and_house_settings_do_not_move_houses():
    a, b = stages(LayoutParams(seed=7), "houses"), fresh_stages(LayoutParams(seed=7), "houses")
    assert a.houses == b.houses
    taller = stages(LayoutParams(seed=7, storey_height=3.6), "houses")
    assert [h.footprint for h in taller.houses] == [h.footprint for h in a.houses]
    assert [h.wall_color for h in taller.houses] == [h.wall_color for h in a.houses]
    assert all(t.eave_height > h.eave_height for t, h in zip(taller.houses, a.houses))


def test_ranches_are_one_storey_and_lower():
    plan = stages(LayoutParams(seed=7), "houses")
    for h in plan.houses:
        assert h.storeys == STYLE_RULES[h.style].storeys
        assert h.look.walls in WALL_FINISHES[h.style][0] and h.look.roof in ROOF_FINISHES[h.style]


# --- the checks catch real faults --------------------------------------------------

def _plan():
    return stages(LayoutParams(seed=7), "houses")


def test_check_catches_a_missing_house():
    plan = _plan()
    assert any("houses on lots" in m for m in check_houses(plan.placements, plan.houses[1:]))


def test_check_catches_wrong_storeys():
    plan = _plan()
    bad = [dataclasses.replace(plan.houses[0], storeys=plan.houses[0].storeys + 1)] + plan.houses[1:]
    assert any("storeys" in m for m in check_houses(plan.placements, bad))


def test_check_catches_a_main_block_off_its_style():
    plan = _plan()
    h = plan.houses[0]
    parts = [dataclasses.replace(p, pitch_deg=p.pitch_deg + 10) if p.kind == "main" else p for p in h.parts]
    assert any("main block doesn't follow" in m for m in check_houses(plan.placements, _replace(plan, h, parts=parts)))


def _replace(plan, h, **kw):
    return [dataclasses.replace(x, **kw) if x is h else x for x in plan.houses]


def test_check_catches_a_garage_door_off_the_drive_end():
    plan = _plan()
    h = plan.houses[0]
    g = h.garage
    moved = (g.door.center[0] + 2.0, g.door.center[1])
    bad = _replace(plan, h, garage=dataclasses.replace(g, door=dataclasses.replace(g.door, center=moved, landing=moved)))
    assert any("end of the driveway" in m for m in check_houses(plan.placements, bad))


def test_check_catches_a_back_door_facing_the_street():
    plan = _plan()
    h = plan.houses[0]
    flipped = dataclasses.replace(h.back_door, facing=h.front_door.facing)
    assert any("back door doesn't face away" in m for m in check_houses(plan.placements, _replace(plan, h, back_door=flipped)))


def test_check_catches_parts_that_do_not_make_the_footprint():
    plan = _plan()
    h = plan.houses[0]
    bad = _replace(plan, h, parts=[p for p in h.parts if p.kind != "garage"])
    assert any("parts don't make up" in m for m in check_houses(plan.placements, bad))


def test_check_catches_a_landing_inside_the_house():
    plan = _plan()
    h = plan.houses[0]
    c = Polygon(h.footprint).centroid
    inside = dataclasses.replace(h.front_door, landing=(c.x, c.y))
    assert any("free landing" in m for m in check_houses(plan.placements, _replace(plan, h, front_door=inside)))


def test_check_catches_a_detached_garage_door_away_from_the_drive():
    plan = _plan()
    h = plan.houses[0]
    g = h.garage
    bad = _replace(plan, h, garage=Garage("detached", g.footprint, dataclasses.replace(g.door, facing=(-g.door.facing[0], -g.door.facing[1]))))
    assert any("doesn't face the driveway" in m for m in check_houses(plan.placements, bad))


# --- composition and the hand-off -----------------------------------------------------

EXPECTED_PARTS = {
    "stone_colonial": ({"garage", "main"}, {"rear_wing"}),
    "tudor_revival": ({"garage", "main", "front_gable"}, set()),
    "clapboard_colonial": ({"garage", "main", "porch"}, {"rear_wing"}),
    "stone_ranch": ({"garage", "main", "side_wing"}, set()),
}


def test_each_style_has_its_parts_and_an_attached_garage_at_the_drive_end():
    plan = _plan()
    by_lot = {pl.lot: pl for pl in plan.placements}
    seen = set()
    for h in plan.houses:
        pl = by_lot[h.lot]
        must, may = EXPECTED_PARTS[h.style]
        kinds = {p.kind for p in h.parts}
        seen.add(h.style)
        assert h.garage.kind == pl.garage_kind and h.garage.door.center == tuple(pl.drive_line[-1])
        if pl.garage_kind == "attached":
            assert h.garage.footprint == next(p.footprint for p in h.parts if p.kind == "garage")
            assert not h.outbuildings
        else:                                      # its own building on Placement's garage rectangle
            assert "garage" not in kinds and h.garage.footprint == pl.garage
            assert [b.kind for b in h.outbuildings] == ["garage"] and h.outbuildings[0].footprint == pl.garage
            kinds.add("garage")
        assert must <= kinds <= must | may, (h.style, kinds)
        assert Polygon(h.footprint).difference(Polygon(pl.footprint)).area < 1e-4
        assert h.eave_overhang == STYLE_RULES[h.style].overhang
    assert seen == set(STYLE_RULES)


def test_a_porch_moves_the_front_landing_to_its_front_edge():
    plan = _plan()
    porches = [h for h in plan.houses if any(p.kind == "porch" for p in h.parts)]
    assert porches
    for h in porches:
        porch = Polygon(next(p.footprint for p in h.parts if p.kind == "porch"))
        assert h.front_door.landing != h.front_door.center
        assert porch.exterior.distance(Point(h.front_door.landing)) < 1e-6
        assert Polygon(h.footprint).exterior.distance(Point(h.front_door.landing)) < 1e-6


def test_every_house_is_closed_shells_under_roofs_and_as_tall_as_it_says():
    plan = _plan()
    for h in plan.houses:
        shells = ([shell for _, _, _, shell in built_shells(h, plan.params.storey_height, plan.params.seed)]
                  + [hg.box(fp, 0, z) for fp, z, _, _ in wall_boxes(h)])
        assert len(wall_boxes(h)) == len(h.parts) + len(h.outbuildings)
        for shell in shells:
            assert not _solid_problems(shell), (h.lot, h.style)
        top = max(p[2] for shell in shells for f in shell for p in f)
        assert math.isclose(top, h.height, abs_tol=1e-9)


def test_walls_go_round_the_house_less_the_door_openings():
    plan = _plan()
    by_lot = {pl.lot: pl for pl in plan.placements}
    for h in plan.houses:
        pl = by_lot[h.lot]
        walls = house_walls(h, pl)
        outlines = [Polygon(h.footprint).exterior] + [Polygon(b.footprint).exterior for b in h.outbuildings]
        on_outline = [d for d in doors(h) if any(o.distance(Point(d.center)) < 1e-6 for o in outlines)]
        total = sum(math.dist(w.a, w.b) for w in walls)
        assert math.isclose(total, sum(o.length for o in outlines) - sum(d.width for d in on_outline), rel_tol=1e-6)
        assert {w.side for w in walls} == {"front", "back", "left", "right"}
        # The garage is on the side Placement chose: its outer side wall is a house side wall.
        if h.garage.kind == "detached":
            continue
        g = Polygon(h.garage.footprint)
        touching = {w.side for w in walls if w.side in ("left", "right") and g.distance(LineString([w.a, w.b])) < 1e-6}
        assert pl.garage_side in touching


def test_house_parts_union_cleanly_on_the_largest_map():
    """Parts sharing an edge must share it exactly: on a 900 m map a round trip through world
    coordinates once left 1e-9 m between a wing and the main block and broke the outline."""
    p = stages(LayoutParams(seed=7, map_width=900, map_depth=700, home_density=1.6), "houses")
    assert len(p.houses) > 200
    assert check_houses(p.placements, p.houses) == []


def test_porch_railings_stay_on_the_porch_and_leave_the_walk_open():
    from neighborhood.houses import RAIL_DOOR_GAP, _porch_rails
    plan = _plan()
    porched = [h for h in plan.houses if any(p.kind == "porch" for p in h.parts)]
    assert porched
    for h in porched:
        porch = next(p for p in h.parts if p.kind == "porch")
        deck = Polygon(porch.footprint).buffer(1e-6)
        rails = _porch_rails(h, porch)
        assert rails, h.lot
        land = Point(h.front_door.landing)
        for shell in rails:
            base = Polygon([p[:2] for p in min(shell, key=lambda f: max(q[2] for q in f))])
            assert deck.contains(base), h.lot
            assert base.distance(land) > RAIL_DOOR_GAP - 0.05, h.lot


def _porched(plan):
    return [(h, p) for h in plan.houses for p in h.parts if p.kind == "porch"]


@pytest.mark.parametrize("road_network, seed", seed_cases(SEEDS))
def test_porch_posts_frame_the_door_and_stay_out_of_its_opening(road_network, seed):
    """No post in front of the door (seed 7 lot 59 had one: posts spaced evenly over the porch put
    the middle one on the centred door), one each end, and none further apart than POST_SPACING."""
    from neighborhood.houses import POST, POST_SPACING, _door_opening, _posts
    plan = stages(LayoutParams(seed=seed, road_network=road_network), "houses")
    for h, porch in _porched(plan):
        posts = [Polygon(q) for q in _posts(h, porch)]
        opening = _door_opening(h.front_door, porch)
        assert not any(q.intersects(opening) for q in posts), h.lot
        a, c = hg.frame(porch.roof_axis)
        _, _, c0, c1 = hg.extents(porch.footprint, a, c)
        along = sorted(q.centroid.x * c[0] + q.centroid.y * c[1] for q in posts)
        assert math.isclose(along[0], c0 + POST / 2) and math.isclose(along[-1], c1 - POST / 2), h.lot
        assert all(POST <= b - a_ <= POST_SPACING + 1e-9 for a_, b in zip(along, along[1:])), h.lot


def test_check_catches_a_post_in_front_of_the_door(monkeypatch):
    from neighborhood import houses
    plan = _plan()
    h, _ = next(iter(_porched(plan)))
    x, y = h.front_door.landing
    on_walk = [(x - 0.1, y - 0.1), (x + 0.1, y - 0.1), (x + 0.1, y + 0.1), (x - 0.1, y + 0.1)]
    monkeypatch.setattr(houses, "_posts", lambda house, porch: [on_walk])
    assert any("porch post stands in front of the front door" in m
               for m in check_houses(plan.placements, plan.houses))
