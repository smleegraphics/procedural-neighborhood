"""House details: chimneys rise through their roofs inside the walls, and the Tudor's stone base and
half-timber stay clear of every window and door; all deterministic per lot."""
import pytest
from shapely.geometry import Point, Polygon

from neighborhood.house_details import (CHIMNEY_ODDS, SPOUT_FOOT, _openings, _walls, chimneys, detail_shells, door_surround,
                                        gutters, half_timber, stone_base)
from neighborhood.house_facades import KIT
from neighborhood.house_facades import kit_items
from neighborhood.houses import house_shells
from neighborhood.params import ROAD_NETWORKS, LayoutParams
from conftest import fresh_stages, stages

SEED = 7


@pytest.fixture(scope="module", params=ROAD_NETWORKS)
def plan(request):
    return stages(LayoutParams(seed=SEED, road_network=request.param), "houses")


def _bounds(shell):
    pts = [p for f in shell for p in f]
    return [min(p[i] for p in pts) for i in range(3)], [max(p[i] for p in pts) for i in range(3)]


def test_chimneys_rise_above_the_ridge_from_inside_the_walls(plan):
    styles = set()
    for h in plan.houses:
        shells = chimneys(h, SEED)
        if not shells:
            continue
        styles.add(h.style)
        stack, cap = shells
        (_, _, z0), (_, _, z1) = _bounds(stack)
        base = Polygon([p[:2] for p in min(stack, key=lambda f: max(q[2] for q in f))])   # its bottom face
        main = next(p for p in h.parts if p.kind == "main")
        assert Polygon(main.footprint).contains(base), h.lot
        assert z0 == pytest.approx(main.eave_height)
        roof_top = max(p[2] for *_, shell in house_shells(h) for f in shell for p in f)
        assert z1 > roof_top if h.style != "tudor_revival" else z1 > main.eave_height + 2, h.lot
        assert h.height >= _bounds(cap)[1][2] - 1e-9, h.lot                     # the house is as tall as its chimney
        assert _bounds(cap)[0][2] == pytest.approx(z1)
    assert styles == {s for s, odds in CHIMNEY_ODDS.items() if odds > 0} & {h.style for h in plan.houses}


def _overlaps(shell, hole, a, d):
    """Does a board cover any of an opening (s0, s1, z0, z1 along the wall from a)?"""
    pts = [p for f in shell for p in f]
    along = [(x - a[0]) * d[0] + (y - a[1]) * d[1] for x, y, _ in pts]
    lo, hi, z0, z1 = min(along), max(along), min(p[2] for p in pts), max(p[2] for p in pts)
    e = 1e-6
    return lo < hole[1] - e and hole[0] + e < hi and z0 < hole[3] - e and hole[2] + e < z1


def test_tudor_stone_and_timber_leave_every_opening_clear(plan):
    sh = plan.params.storey_height
    tudors = [h for h in plan.houses if h.style == "tudor_revival"]
    assert tudors
    for h in tudors:
        items = kit_items(h, sh)
        boards = stone_base(h, sh, items) + half_timber(h, sh, items)
        assert boards
        for _part, a, d, n, length in _walls(h, ("main", "front_gable")):
            holes = _openings(items, a, d, n, length)
            for b in boards:
                bb = _bounds(b)
                centre = Point((bb[0][0] + bb[1][0]) / 2, (bb[0][1] + bb[1][1]) / 2)
                on_wall = abs((centre.x - a[0]) * n[0] + (centre.y - a[1]) * n[1]) < 0.1
                if on_wall:
                    assert not any(_overlaps(b, hole, a, d) for hole in holes), (h.lot, bb)


def test_only_tudors_get_stone_base_and_timber(plan):
    sh = plan.params.storey_height
    for h in plan.houses:
        if h.style != "tudor_revival":
            stone = [x for x in detail_shells(h, sh, SEED) if x[1] == "stone"]
            assert len(stone) == len(chimneys(h, SEED))


def test_gutters_hang_under_the_eaves_and_downspouts_stop_above_the_ground(plan):
    """Every roofed part gets gutters under its eaves; nothing touches the ground (Yard Layout's)
    or stands inside a footprint other than its own wall line."""
    from neighborhood.houses import ROOF_THICKNESS
    for h in plan.houses:
        shells = gutters(h)
        assert len(shells) >= 2, h.lot
        lowest = min(p[2] for sh_ in shells for f in sh_ for p in f)
        assert lowest >= SPOUT_FOOT - 1e-9, h.lot
        highest = max(p[2] for sh_ in shells for f in sh_ for p in f)
        assert highest <= max(p.eave_height for p in h.parts + h.outbuildings) + ROOF_THICKNESS, h.lot
        footprint = Polygon(h.footprint)
        for sh_ in shells:
            pts = [p for f in sh_ for p in f]
            if min(p[2] for p in pts) < 2.0:                      # a downspout's foot: outside the walls
                base = Polygon([p[:2] for p in min(sh_, key=lambda f: max(q[2] for q in f))])
                assert footprint.intersection(base).area < 1e-4, h.lot


def test_door_surround_frames_the_door_and_clears_its_coach_lights(plan):
    sh = plan.params.storey_height
    for h in plan.houses:
        if h.style == "tudor_revival":
            continue
        items = kit_items(h, sh)
        boards = door_surround(h, items)
        door = next(it for it in items if it.piece == "front_door")
        f = door.facing
        d = (-f[1], f[0])
        along = lambda p: (p[0] - door.position[0]) * d[0] + (p[1] - door.position[1]) * d[1]
        half = KIT["front_door"].width / 2
        for b in boards[:2]:                                        # pilasters: beside the casing
            xs = [along(p) for fc in b for p in fc]
            assert min(abs(min(xs)), abs(max(xs))) >= half - 1e-6, h.lot
        for light in (it for it in items if it.piece.startswith("coach_")):
            lo = along(light.position) - KIT[light.piece].width / 2
            hi = lo + KIT[light.piece].width
            for b in boards[:2]:
                xs = [along(p) for fc in b for p in fc]
                assert hi <= min(xs) + 1e-6 or max(xs) <= lo + 1e-6, h.lot


def test_details_are_deterministic(plan):
    sh = plan.params.storey_height
    again = fresh_stages(plan.params, "houses")
    assert [detail_shells(h, sh, SEED) for h in plan.houses[:12]] == [detail_shells(h, sh, SEED) for h in again.houses[:12]]
