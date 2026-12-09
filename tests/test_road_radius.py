"""Every road bends no tighter than its class's design radius (streets.CENTRELINE_RADIUS, Florida
Greenbook Table 16-3), measured as a vehicle sees it: the circle through points 2 m apart."""
import math

import pytest

import neighborhood.streets as streets
from neighborhood.geom import fillet, min_radius, qbez
from neighborhood.params import ROAD_NETWORKS, LayoutParams
from neighborhood.streets import CENTRELINE_RADIUS, RADIUS_TOL, check_network, plan_streets

R = 15.0


def test_a_corner_becomes_a_curve_of_the_radius_with_its_ends_kept():
    pts, merged, straightened = fillet([(0, 0), (40, 0), (40, 40)], R)
    assert pts[0] == (0, 0) and pts[-1] == (40, 40)
    # the largest curve whose tangents take half of each leg: 20 m
    assert min_radius(pts)[0] == pytest.approx(20, rel=RADIUS_TOL)
    assert (merged, straightened) == (0, 0)


def test_a_tight_run_of_corners_turning_one_way_merges_into_one_curve():
    pts, merged, _ = fillet([(0, -40), (0, 0), (2, 1), (3, 3), (3.5, 6), (40, 6)], R)
    assert merged >= 1
    assert min_radius(pts)[0] >= R * (1 - RADIUS_TOL)


def test_a_reverse_curve_without_room_loses_its_smaller_corner_rather_than_tighten():
    pts, _, straightened = fillet([(0, -40), (0, 0), (3, 4), (3, 40)], R)
    assert straightened >= 1
    assert min_radius(pts)[0] >= R * (1 - RADIUS_TOL)
    assert pts[0] == (0, -40) and pts[-1] == (3, 40)


def test_a_gently_sampled_curve_keeps_its_shape():
    # A wide curve is left as it is (within the simplify tolerance): only bends tighter than R open up.
    from shapely.geometry import LineString
    curve = qbez((0, 0), (100, 30), (200, 0), 64)
    pts = fillet(qbez((0, 0), (100, 30), (200, 0), 16), R)[0]
    assert LineString(pts).hausdorff_distance(LineString(curve)) < 0.3
    assert min_radius(pts)[0] >= R


def test_a_ring_stays_closed_and_round():
    ring = [(60 * math.cos(i / 40 * 2 * math.pi), 60 * math.sin(i / 40 * 2 * math.pi)) for i in range(41)]
    ring[-1] = ring[0]
    pts = fillet(ring, R, closed=True)[0]
    assert pts[0] == pts[-1]
    assert max(abs(math.hypot(x, y) - 60) for x, y in pts) < 0.3
    assert min_radius(pts, closed=True)[0] >= R


# The plans v1-agents found undrivable (centreline radius 2.7-6.5 m on main 5702fa3).
REPORTED = [("mainline", 4, 3), ("postwar", 4, 3), ("postwar", 3, 8), ("older", 10, 3), ("mainline", 8, 3)]


@pytest.mark.parametrize("network, seed, road", REPORTED)
def test_reported_kinks_are_curves_now(network, seed, road):
    rd = plan_streets(LayoutParams(seed=seed, road_network=network)).roads[road]
    assert min_radius(rd.points, rd.closed)[0] >= CENTRELINE_RADIUS[rd.cls] * (1 - RADIUS_TOL)


@pytest.mark.parametrize("network", ROAD_NETWORKS)
def test_collectors_still_cross_at_a_shared_vertex(network):
    net = plan_streets(LayoutParams(seed=7, road_network=network))
    a, b = net.roads[1].points, net.roads[2].points
    assert any(math.dist(p, q) < 1e-9 for p in a for q in b)


def test_check_catches_a_kink():
    net = plan_streets(LayoutParams(seed=7))
    rd = next(r for r in net.roads if r.cls == "local" and not r.closed and len(r.points) > 4)
    i = len(rd.points) // 2
    (x0, y0), (x1, y1) = rd.points[i - 1], rd.points[i + 1]
    rd.points.insert(i + 1, ((x0 + x1) / 2 - (y1 - y0) * 2, (y0 + y1) / 2 + (x1 - x0) * 2))   # a spike
    assert any("bends at radius" in m for m in check_network(net))


def test_radius_table_is_ordered_by_class():
    assert CENTRELINE_RADIUS["local"] < CENTRELINE_RADIUS["collector"] < CENTRELINE_RADIUS["arterial"]
    assert set(CENTRELINE_RADIUS) == {r.cls for r in plan_streets(LayoutParams(seed=1)).roads}
    assert streets.RADIUS_TOL < 0.05


def test_check_catches_a_sliver_segment():
    net = plan_streets(LayoutParams(seed=7))
    rd = net.roads[0]
    (x0, y0), (x1, y1) = rd.points[0], rd.points[1]
    d = math.dist(rd.points[0], rd.points[1])
    rd.points.insert(1, (x0 + (x1 - x0) * 0.01 / d, y0 + (y1 - y0) * 0.01 / d))   # 1 cm in
    assert any("segment, under" in m for m in check_network(net))
