"""Streets v1: curb returns round the inside corners where a street meets another road."""
import itertools
import math

import pytest
from shapely.geometry import Point, Polygon

from neighborhood.lots import GRID, road_surface
from neighborhood.params import ROAD_NETWORKS, LayoutParams
from neighborhood.streets import (CURB_RETURN, RETURN_MIN_AREA, flat_triangles, curb_returns, junctions,
                                  plan_streets)

CASES = list(itertools.product(("older", "mainline", "postwar"), (0, 7, 42)))


@pytest.fixture(scope="module", params=CASES, ids=lambda c: f"{c[0]}-{c[1]}")
def net(request):
    name, seed = request.param
    return plan_streets(LayoutParams(seed=seed, road_network=name))


def test_returns_are_local_to_a_junction(net):
    meetings = junctions(net)
    assert curb_returns(net), "every network has junctions"
    widest = max(rd.width for rd in net.roads)
    reach = widest + 2 * max(CURB_RETURN.values())
    for m in meetings:
        for f in m.fills:
            assert Point(m.point).distance(f) < reach


def test_crossings_get_four_corners(net):
    crossings = [m for m in junctions(net) if m.kind == "cross"]
    assert crossings, "the frame's collectors cross"
    for m in crossings:
        assert len(m.fills) == 4


def test_returns_are_clean_and_paved(net):
    pavement = road_surface(net)
    for f in curb_returns(net):
        assert isinstance(f, Polygon) and f.is_valid and not f.interiors
        assert f.difference(pavement.buffer(GRID)).area < 1e-6   # overlays snap to GRID


def test_triangles_cover_each_fill_and_are_not_degenerate(net):
    for f in curb_returns(net):
        tris = [Polygon(t) for t in flat_triangles(f)]
        assert abs(sum(t.area for t in tris) - f.area) < 1e-6 * max(1.0, f.area)
        for t in tris:
            assert t.exterior.is_ccw
            longest = max(Point(a).distance(Point(b)) for a, b in zip(t.exterior.coords, t.exterior.coords[1:]))
            assert 2 * t.area / longest > 5e-4      # height > 0.5 mm: a well-defined up normal


def test_deterministic(net):
    a = [f.wkt for f in curb_returns(net)]
    assert a == [f.wkt for f in curb_returns(net)]


JOG = 0.10            # m: an outline step shorter than this between two sharp turns is a notch
SHARP = 60            # degrees


def _turn(a, b, c):
    h0 = math.atan2(b[1] - a[1], b[0] - a[0]); h1 = math.atan2(c[1] - b[1], c[0] - b[0])
    return abs(math.degrees((h1 - h0 + math.pi) % (2 * math.pi) - math.pi))


def test_returns_meet_the_road_edge_without_a_notch(net):
    """Each fill is built from the roads' own outline, so the paved outline has no step where a fill
    meets a road edge (a few-cm jog there folded the swept gutter, and broke the curb footprint)."""
    pavement = road_surface(net)
    notches = []
    for g in getattr(pavement, "geoms", [pavement]):
        for ring in [g.exterior, *g.interiors]:
            c = list(ring.coords)[:-1]; n = len(c)
            for k in range(n):
                a, b, d, e = c[k - 1], c[k], c[(k + 1) % n], c[(k + 2) % n]
                if math.dist(b, d) < JOG and _turn(a, b, d) > SHARP and _turn(b, d, e) > SHARP:
                    notches.append((round(b[0], 2), round(b[1], 2), round(math.dist(b, d) * 1000, 1)))
    assert not notches, notches[:5]


def test_every_arm_opening_into_a_junction_has_a_mouth_across_it(net):
    """A T's side road and each arm of a crossing get one mouth: a chord between their two curb
    returns' ends, across the road (at least its width; longer where the roads meet skewed)."""
    from neighborhood.streets import mouths
    ms = mouths(net)
    meets = junctions(net)
    assert len(ms) == sum(m.kind == "t" for m in meets) + 4 * sum(m.kind == "cross" for m in meets)
    for m in ms:
        assert math.dist(m.left, m.right) >= net.roads[m.road].width - 1e-3


def _expected_returns(m) -> int | None:
    """How many curb returns a meeting must have, from the network alone: a T rounds its 2 corners,
    a crossing its 4; a bend turning by theta gets an inner fillet of r^2 (tan(theta/2) - theta/2)
    and an outer sector of ~(w/2)^2 theta/2, each kept from RETURN_MIN_AREA up. None when an area
    lies within 20% of that cut (too close to call from the formula)."""
    if m.kind == "t":
        return 2
    if m.kind == "cross":
        return 4
    def heading(rd):
        q = rd.points if math.dist(rd.points[0], m.point) < math.dist(rd.points[-1], m.point) else rd.points[::-1]
        return math.atan2(q[1][1] - q[0][1], q[1][0] - q[0][0])
    th = math.pi - abs((heading(m.a) - heading(m.b) + math.pi) % (2 * math.pi) - math.pi)
    r = min(CURB_RETURN[m.a.cls], CURB_RETURN[m.b.cls])
    w = min(m.a.width, m.b.width) / 2
    areas = (r * r * (math.tan(th / 2) - th / 2), w * w * th / 2)
    if any(0.8 * RETURN_MIN_AREA < x < 1.2 * RETURN_MIN_AREA for x in areas):
        return None
    return sum(x >= RETURN_MIN_AREA for x in areas)


@pytest.mark.parametrize("network", ROAD_NETWORKS)
def test_every_junction_has_its_curb_returns(network):
    """Per junction, the returns the network calls for: a missing fill can't pass silently (a 1 cm
    gate on the fillet's centre guess once dropped 25 corners over 30 plans, mainline 17 among them)."""
    wrong = []
    for seed in (*range(1, 11), 17):
        for m in junctions(plan_streets(LayoutParams(seed=seed, road_network=network))):
            want = _expected_returns(m)
            if want is not None and len(m.fills) != want:
                wrong.append((seed, m.kind, m.a.id, m.b.id, tuple(round(v, 1) for v in m.point), len(m.fills), want))
    assert not wrong, wrong
