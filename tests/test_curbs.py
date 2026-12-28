"""Curbs, gutters and shoulders as runs along the road edge (curbs.py)."""
import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Polygon

from neighborhood.curbs import GUTTER_LIFT, JOINT, JOINT_SHIFT, PROFILES, check_curbs, plan_curbs, road_edge_runs
from neighborhood.grade import CURB_REVEAL, DROP_REVEAL
from neighborhood.lots import road_surface
from neighborhood.params import LayoutParams
from conftest import fresh_stages, seed_cases, stages


def _plan(seed=7, network="mainline"):
    return stages(LayoutParams(seed=seed, road_network=network), "curbs", "grade", "ground")


@pytest.mark.parametrize("road_network, seed", seed_cases((1, 7)))
def test_runs_follow_the_road_edge_at_the_roads_height(road_network, seed):
    plan = _plan(seed, road_network)
    assert plan.curbs
    assert check_curbs(plan.curbs, plan.grade) == []


def test_every_curbed_street_has_a_curb_and_every_curbless_one_a_shoulder():
    plan = _plan()
    zones = {}
    for r in plan.curbs:
        zones.setdefault(int(r.name.split("/")[1].split("_")[1]), set()).add(r.zone)
    for e in plan.edges:
        if e.road in zones:
            assert ("Curb" in zones[e.road]) == e.curb and ("Shoulder" in zones[e.road]) == (not e.curb)
            assert ("Gutter" in zones[e.road]) == (e.curb_style == "concrete")


def test_curbs_drop_in_front_of_drives_and_stand_full_elsewhere():
    plan = _plan()
    curbs = [r for r in plan.curbs if r.zone == "Curb"]
    up = np.array([u for r in curbs for _, u in r.scale])
    assert np.isclose(up.max(), 1.0)
    assert np.isclose(up, DROP_REVEAL / CURB_REVEAL, atol=1e-4).sum() > 0       # some drops
    assert (up > 0.99).mean() > 0.5                                              # mostly full height
    # In front of a drive the curb is lowered.
    pts = np.array([p[:2] for r in curbs for p in r.points])
    in_drop = shapely.contains_xy(plan.grade.drops.buffer(0.01), pts[:, 0], pts[:, 1])
    assert in_drop.any() and np.all(up[in_drop] <= DROP_REVEAL / CURB_REVEAL + 1e-4)


def test_joints_are_spaced_by_style():
    plan = _plan()
    for r in plan.curbs:
        if r.zone != "Curb":
            continue
        line = LineString([p[:2] for p in r.points])
        s = np.array([line.project(shapely.Point(p[:2])) for p, (a, _) in zip(r.points, r.scale) if a < 1.0])
        if len(s) > 1:
            assert np.allclose(np.diff(s), JOINT[r.profile], atol=2 * JOINT_SHIFT + 1e-3)   # a joint slides to clear a turn


def test_gutters_lie_on_the_road():
    plan = _plan()
    for r in plan.curbs:
        if r.zone == "Gutter":
            assert r.lift == GUTTER_LIFT and r.profile == "gutter"
            assert all(u <= 0.0 for u, _, _ in PROFILES["gutter"])


def test_road_edge_runs_keep_the_road_on_the_right():
    pavement = road_surface(stages(LayoutParams(seed=7), "net").net)
    plan = _plan()
    piece = next(p for p in plan.ground if p.zone == "Curb")
    for run in road_edge_runs(piece.polygons[0], pavement):
        a, b = np.array(run[0]), np.array(run[1])
        t = (b - a) / np.linalg.norm(b - a)
        right = (a + b) / 2 + 0.05 * np.array([t[1], -t[0]])
        assert pavement.contains(shapely.Point(right))
        assert Polygon(piece.polygons[0]).buffer(0.01).contains(shapely.Point((a + b) / 2 + 0.05 * np.array([-t[1], t[0]])))


def test_deterministic():
    p = LayoutParams(seed=3)
    s = fresh_stages(p, "curbs")
    assert plan_curbs(s.net, s.edges, s.ground, s.grade) == s.curbs




@pytest.mark.parametrize("network,seed", [("mainline", 7), ("mainline", 8), ("postwar", 4), ("older", 5)])
def test_swept_sections_never_fold(network, seed):
    """Round every run vertex its section's inside edge overshoots by reach x tan(turn / 2); both
    segments there must be longer, or the sweep folds its faces back (seed 8, postwar 4)."""
    import math
    from neighborhood.curbs import RUN_MIN_STEP, _turn
    runs = stages(LayoutParams(seed=seed, road_network=network), "curbs").curbs
    bad = []
    for r in runs:
        reach = max(abs(u) for u, *_ in PROFILES[r.profile])
        p = [q[:2] for q in r.points]
        for k in range(1, len(p) - 1):
            need = reach * math.tan(_turn(p[k - 1], p[k], p[k + 1]) / 2)
            if min(math.dist(p[k - 1], p[k]), math.dist(p[k], p[k + 1])) < max(need, RUN_MIN_STEP) - 1e-6:
                bad.append((r.name, k, round(need, 4)))
    assert not bad, bad[:5]
