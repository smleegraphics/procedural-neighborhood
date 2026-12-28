"""Streets v1: painted lines on the arterial and collectors, ending at junction mouths and breaking
across them; stop bars and crosswalks on the minor approaches."""
import itertools
import math

import pytest
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from neighborhood.params import LayoutParams
from neighborhood.lots import road_surface
from neighborhood.streets import (CROSSWALK_SHARE, LINE_WIDTH, MARKED, STOP_BAR, flat_triangles, junction_mouth,
                                  junctions, map_box, plan_streets, road_markings, surface_points, _minor)
from shapely.geometry import Point
from shapely.ops import substring
from conftest import seed_cases

CASES = list(itertools.product(("older", "mainline", "postwar"), (0, 7, 42)))
TOL = 0.01   # m²


@pytest.fixture(scope="module", params=CASES, ids=lambda c: f"{c[0]}-{c[1]}")
def net(request):
    name, seed = request.param
    return plan_streets(LayoutParams(seed=seed, road_network=name))


def _swept(net, rd):
    """The road's own surface: swept to its width, run past the map edge and cut there."""
    return LineString(surface_points(net, rd, rd.width / 2)).buffer(rd.width / 2, cap_style="flat").intersection(map_box(net))


def test_only_main_roads_and_their_kinds(net):
    roads = {rd.id: rd for rd in net.roads}
    marks = road_markings(net)
    assert marks
    for m in marks:
        assert m.kind in MARKED[roads[m.road].cls] or m.kind in ("stop_bar", "crosswalk")
        assert m.surface == {"centre": "paint_yellow"}.get(m.kind, "paint_white")
    # every arterial and collector gets its centre line
    want = {rd.id for rd in net.roads if MARKED[rd.cls]}
    assert want == {m.road for m in marks if m.kind == "centre"}


def test_lines_stay_on_their_road(net):
    roads = {rd.id: rd for rd in net.roads}
    for m in road_markings(net):
        paint = unary_union(m.polygons)
        assert paint.difference(_swept(net, roads[m.road])).area < TOL


def test_lines_stop_and_break_at_junctions(net):
    marks = road_markings(net)
    by = {(m.road, m.kind): unary_union(m.polygons) for m in marks}
    for j in junctions(net):
        if j.kind == "bend":
            continue
        stopping = (j.a, j.b) if j.kind == "t" else ((j.a, j.b), (j.b, j.a))
        for road, at in ([stopping] if j.kind == "t" else stopping):
            for kind in ("centre", "edge"):   # a road ending at, or crossing, another stops at its edge
                if (road.id, kind) in by:
                    assert by[(road.id, kind)].intersection(_swept(net, at)).area < TOL
        if j.kind == "t" and (j.b.id, "edge") in by:   # the through road's edge lines break across the mouth
            mouth = unary_union([_swept(net, j.a), *j.fills])
            assert by[(j.b.id, "edge")].intersection(mouth).area < TOL


def test_double_centre_line_is_two_lines(net):
    for m in road_markings(net):
        if m.kind == "centre":
            assert len(m.polygons) >= 2
            for p in m.polygons:              # each piece is one line wide
                assert 2 * p.area / p.length == pytest.approx(LINE_WIDTH, rel=0.1)


def test_triangles_and_determinism(net):
    marks = road_markings(net)
    for m in marks:
        for p in m.polygons:
            tris = [Polygon(t) for t in flat_triangles(p)]
            assert abs(sum(t.area for t in tris) - p.area) < 1e-6 * max(1.0, p.area)
    assert [(m.road, m.kind, [p.wkt for p in m.polygons]) for m in marks] == \
           [(m.road, m.kind, [p.wkt for p in m.polygons]) for m in road_markings(net)]


def _window(rd, at, reach):
    line = LineString(rd.points)
    t0 = line.project(Point(at))
    return substring(line, max(t0 - reach, 0), min(t0 + reach, line.length)).buffer(rd.width, cap_style="flat")


def test_lines_end_at_the_junction_mouth(net):
    """No centre or edge line runs into a junction past its mouth (the chord between the curb
    returns' tangent points) on an approach that ends or stops there."""
    by = {(m.road, m.kind): unary_union(m.polygons) for m in road_markings(net)}
    for j in junctions(net):
        if j.kind == "bend" or not (MARKED[j.a.cls] or MARKED[j.b.cls]):
            continue
        for rd in {r.id: r for r in ([j.a] if j.kind == "t" else [j.a, j.b]) + _minor(j)}.values():
            inside = _window(rd, j.point, junction_mouth(j, rd) - 0.2)
            for kind in ("centre", "edge"):
                if (rd.id, kind) in by:
                    assert by[(rd.id, kind)].intersection(inside).area < TOL, (j.point, rd.id, kind)


def test_stop_bars_on_minor_approaches_only(net):
    roads = {rd.id: rd for rd in net.roads}
    bars = {m.road: m.polygons for m in road_markings(net) if m.kind == "stop_bar"}
    minor = {r.id for j in junctions(net) if j.kind != "bend" and (MARKED[j.a.cls] or MARKED[j.b.cls]) for r in _minor(j)}
    assert set(bars) <= minor and bars
    for rid, polys in bars.items():
        line = LineString(roads[rid].points)
        for p in polys:
            c = list(p.minimum_rotated_rectangle.exterior.coords)
            short = min(math.dist(c[0], c[1]), math.dist(c[1], c[2]))
            assert short == pytest.approx(STOP_BAR, rel=0.1)                       # one bar wide
            assert line.distance(p.centroid) < roads[rid].width / 2                # across its own lane


def test_crosswalks_at_about_their_share():
    marked = crossed = 0
    for name, seed in CASES:
        n = plan_streets(LayoutParams(seed=seed, road_network=name))
        walks = unary_union([p for m in road_markings(n) if m.kind == "crosswalk" for p in m.polygons])
        for j in junctions(n):
            if j.kind != "bend" and (MARKED[j.a.cls] or MARKED[j.b.cls]):
                marked += 1
                crossed += walks.distance(Point(j.point)) < 30
    assert abs(crossed / marked - CROSSWALK_SHARE) < 0.25


@pytest.mark.parametrize("road_network, seed", seed_cases(range(10)))
def test_paint_stays_on_the_pavement(road_network, seed):
    """30 plans: every marking lies on the road surface."""
    n = plan_streets(LayoutParams(seed=seed, road_network=road_network))
    pave = road_surface(n)
    for m in road_markings(n):
        assert unary_union(m.polygons).difference(pave).area < TOL, (m.road, m.kind)
