"""Dormers: only on colonials' front slopes, closed shells standing on the roof under the main
ridge, spaced symmetrically about the door, each with its window in its face."""
import math

import pytest
from shapely.geometry import Point, Polygon

from neighborhood import house_geometry as hg
from neighborhood.house_dormers import DORMER_GAP, DORMER_ODDS, DORMER_WIDTH, dormer_shells, dormers
from neighborhood.house_facades import KIT, kit_items
from neighborhood.houses import ROOF_THICKNESS
from neighborhood.params import ROAD_NETWORKS, LayoutParams
from neighborhood.usd_checks import _solid_problems
from conftest import fresh_stages, stages

SEED = 7


@pytest.fixture(scope="module", params=ROAD_NETWORKS)
def plan(request):
    return stages(LayoutParams(seed=SEED, road_network=request.param), "houses")


def test_only_colonials_get_dormers_and_some_do(plan):
    assert any(dormers(h) for h in plan.houses)
    for h in plan.houses:
        if h.style not in DORMER_ODDS:
            assert h.dormers == 0 and not dormers(h), h.lot


def test_dormers_stand_on_the_front_slope_under_the_main_ridge(plan):
    for h in plan.houses:
        ds = dormers(h)
        if not ds:
            continue
        main = next(p for p in h.parts if p.kind == "main")
        a, c = hg.frame(main.roof_axis)
        _, _, c0, c1 = hg.extents(main.footprint, a, c)
        ridge = main.eave_height + ROOF_THICKNESS + hg.ridge_height(c1 - c0, main.pitch_deg)
        body = Polygon(main.footprint)
        door = Point(h.front_door.center)
        for d in ds:
            assert body.contains(Point(d.centre)), h.lot                                  # face inside the walls
            assert d.facing[0] * h.front_door.facing[0] + d.facing[1] * h.front_door.facing[1] > 0.99, h.lot
            assert Point(d.centre).distance(door) < (c1 - c0) / 2 + 4 * DORMER_WIDTH, h.lot
        for _mesh, _surface, shell in dormer_shells(h):
            assert not _solid_problems(shell), h.lot
            assert max(p[2] for f in shell for p in f) < ridge, h.lot


def test_dormers_are_spaced_symmetrically_about_the_door(plan):
    for h in plan.houses:
        ds = dormers(h)
        if len(ds) < 2:
            continue
        along = ds[0].along
        s = sorted(d.centre[0] * along[0] + d.centre[1] * along[1] for d in ds)
        door = h.front_door.center[0] * along[0] + h.front_door.center[1] * along[1]
        assert sum(s) / len(s) == pytest.approx(door, abs=1e-6), h.lot
        assert all(b - a >= DORMER_WIDTH + DORMER_GAP - 1e-6 for a, b in zip(s, s[1:])), h.lot


def test_every_dormer_has_its_window_in_its_face(plan):
    sh = plan.params.storey_height
    win = KIT["window_dormer"]
    for h in plan.houses:
        ds = dormers(h)
        windows = [it for it in kit_items(h, sh) if it.piece == "window_dormer"]
        assert len(windows) == len(ds), h.lot
        for d, it in zip(ds, windows):
            assert math.dist(it.position[:2], d.centre) < 1e-6, h.lot
            assert d.base < it.position[2] and it.position[2] + win.height < d.eave, h.lot


def test_dormers_are_deterministic(plan):
    again = fresh_stages(plan.params, "houses")
    assert [dormers(h) for h in plan.houses] == [dormers(h) for h in again.houses]
