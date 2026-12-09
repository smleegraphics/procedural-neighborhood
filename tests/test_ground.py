"""Ground v0: verges and open space fill exactly the land no road or lot owns."""
import dataclasses
import math

import pytest
import shapely
from shapely.geometry import Point, Polygon

from neighborhood.ground import check_ground, spikes
from neighborhood.lots import overlap_area, road_surface
from neighborhood.street_edge import curb_band
from neighborhood.params import LayoutParams
from neighborhood.yards import check_yards
from conftest import fresh_stages, seed_cases, stages

SEEDS = range(1, 21)


@pytest.mark.parametrize("road_network, seed", seed_cases(SEEDS))
def test_ground_covers_the_map_for_many_seeds(road_network, seed):
    plan = stages(LayoutParams(seed=seed, road_network=road_network), "ground")
    assert check_ground(plan.net, plan.lots, plan.yards, plan.ground, plan.params)[:3] == []


@pytest.mark.parametrize("road_network, seed", seed_cases((1, 7)))
def test_every_drive_meets_the_curb_or_the_road(road_network, seed):
    """A drive stops at the back of the curb, which runs on unbroken past it; on a curbless lane
    it reaches the asphalt."""
    plan = stages(LayoutParams(seed=seed, road_network=road_network), "ground")
    pavement = road_surface(plan.net)
    band = curb_band(plan.net, plan.edges, plan.params.verge)
    for y in plan.yards:
        for z in y.zones:
            if z.name == "Drive":
                drive = shapely.union_all([Polygon(p) for p in z.polygons])
                assert drive.distance(shapely.union_all([pavement, band])) < 0.01, (seed, y.lot)
                assert overlap_area(drive, band) == 0, (seed, y.lot)


def test_names_verge_per_road_and_open_space_per_block():
    plan = stages(LayoutParams(seed=7), "ground")
    names = {p.name for p in plan.ground}
    assert {n.split("/")[0] for n in names} == {"Verge", "OpenSpace"}
    road_ids = {r.id for r in plan.net.roads}
    verges = [n.split("/") for n in names if n.startswith("Verge/")]
    assert all(int(road.split("_")[-1]) in road_ids and kind in ("Curb", "Shoulder", "GrassStrip", "Sidewalk", "Ramp")
               for _, road, kind in verges)
    assert all(not Polygon(q).interiors for p in plan.ground for q in p.polygons)


def test_deterministic():
    a, b = stages(LayoutParams(seed=4), "ground"), fresh_stages(LayoutParams(seed=4), "ground")
    assert a.ground == b.ground


def _plan():
    return stages(LayoutParams(seed=7), "ground")


def test_check_catches_a_gap():
    plan = _plan()
    biggest = max(plan.ground, key=lambda p: p.area)
    ground = [p for p in plan.ground if p is not biggest]
    assert any("no surface" in m for m in check_ground(plan.net, plan.lots, plan.yards, ground, plan.params))


def test_check_catches_a_sliver_spike():
    """A 1 mm-wide, 5 m tongue on a curb piece (the Dec 6 Isaac 'fin') is flagged; the plan has none (a
    ramp's tapered flare is a sharp corner, not a sliver)."""
    plan = _plan()

    def fins():   # a curb piece with a tongue run back 5 m along one of its edges, where that stays a simple polygon
        for curb in (p for p in plan.ground if p.name.endswith("/Curb")):
            ring = list(curb.polygons[0])
            for k in range(len(ring)):
                a, b = ring[k], ring[(k + 1) % len(ring)]
                L = math.dist(a, b)
                if L < 1.0:
                    continue
                t = ((b[0] - a[0]) / L, (b[1] - a[1]) / L)
                tip = (a[0] - 5.0 * t[0] + 0.001 * t[1], a[1] - 5.0 * t[1] - 0.001 * t[0])
                new = ring[:k + 1] + [tip] + ring[k + 1:]
                # a real tongue: valid, and out past the piece (not back along a collinear edge of it)
                if Polygon(new).is_valid and not Polygon(ring).buffer(0.01).contains(Point(tip)):
                    yield curb, dataclasses.replace(curb, polygons=[new, *curb.polygons[1:]])

    curb, finned = next(fins())
    ground = [finned if p is curb else p for p in plan.ground]
    assert spikes(finned.polygons[0])
    assert any("sliver spike" in m for m in check_ground(plan.net, plan.lots, plan.yards, ground, plan.params))
    assert not any(spikes(q) for p in plan.ground for q in p.polygons)


def test_check_catches_an_overlap():
    plan = _plan()
    verge = next(p for p in plan.ground if p.name.startswith("Verge/"))
    doubled = dataclasses.replace(verge, name="Verge/Road_999/GrassStrip")
    problems = check_ground(plan.net, plan.lots, plan.yards, plan.ground + [doubled], plan.params)
    assert any("overlap" in m for m in problems)


def test_check_catches_a_drive_that_stops_short_of_the_road():
    plan = _plan()
    pavement = road_surface(plan.net)
    yard = next(y for y in plan.yards if any(z.name == "Drive" for z in y.zones))
    drive = next(z for z in yard.zones if z.name == "Drive")
    short = [list(Polygon(p).difference(pavement.buffer(2.0)).exterior.coords)[:-1] for p in drive.polygons]
    zones = [dataclasses.replace(z, polygons=short) if z is drive else z for z in yard.zones]
    yards = [dataclasses.replace(y, zones=zones) if y is yard else y for y in plan.yards]
    assert any("short of the road" in m for m in check_yards(plan.net, plan.lots, plan.houses, yards, plan.params))


def test_check_catches_a_small_hole():
    """A 3 cm notch is far under GAP_TOL's area but wider than any sliver: flagged. (Area alone
    let real crumbs of ground go missing: a lens where two verges meet, a curb stub by a ramp.)"""
    plan = _plan()
    grass = next(p for p in plan.ground if p.name.endswith("/GrassStrip"))
    ring = Polygon(grass.polygons[0])
    x, y = ring.exterior.coords[0]
    notched = ring.difference(shapely.box(x - 0.015, y - 0.015, x + 0.015, y + 0.015))
    notched = max(shapely.get_parts(notched), key=lambda g: g.area)
    cut = dataclasses.replace(grass, polygons=[list(notched.exterior.coords)[:-1], *grass.polygons[1:]])
    ground = [cut if p is grass else p for p in plan.ground]
    assert any("gap wider" in m for m in check_ground(plan.net, plan.lots, plan.yards, ground, plan.params))
