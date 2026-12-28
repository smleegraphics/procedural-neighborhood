"""Street edge v1: per-street sidewalk and stone-wall decisions, and the verge cut into curb,
grass strip and sidewalk from them."""
import pytest
from shapely.geometry import Point, Polygon

from neighborhood.lots import _union, overlap_area, road_surface
from neighborhood.params import LayoutParams

FACET_TOL = 0.01   # metres: buffered curves are polylines, so offsets differ by a few mm
from neighborhood.street_edge import SHOULDER_WIDTH, CURB_WIDTH, SIDEWALK_WIDTH, plan_street_edges
from neighborhood.streets import plan_streets
from conftest import stages


def _verge(plan, road_id, kind):
    piece = next((p for p in plan.ground if p.name == f"Verge/Road_{road_id:03d}/{kind}"), None)
    return _union([Polygon(q) for q in piece.polygons]) if piece else Polygon()


def test_one_decision_per_road_and_deterministic():
    p = LayoutParams(seed=3)
    net = plan_streets(p)
    a, b = plan_street_edges(net, p), plan_street_edges(net, p)
    assert a == b and [e.road for e in a] == sorted(r.id for r in net.roads)


def test_a_streets_decision_survives_other_settings():
    """Each road has its own seed stream: changing the stone-wall odds leaves sidewalks alone."""
    p = LayoutParams(seed=5)
    net = plan_streets(p)
    a = plan_street_edges(net, p)
    b = plan_street_edges(net, p.replace(stone_wall_share=0.9))
    assert [e.sidewalk for e in a] == [e.sidewalk for e in b]


@pytest.mark.parametrize("share,expect", [(0.0, False), (1.0, True)])
def test_sidewalk_share_forces_none_or_all(share, expect):
    plan = stages(LayoutParams(seed=2, sidewalk_share=share), "edges", "ground")
    assert all(e.sidewalk is expect for e in plan.edges)
    has = {int(p.name.split("/")[1][5:]) for p in plan.ground if p.name.endswith("/Sidewalk")}
    assert (len(has) > 0) is expect


def test_sidewalks_only_where_decided_and_at_the_lot_line():
    plan = stages(LayoutParams(seed=7), "edges", "ground")
    pavement = road_surface(plan.net)
    for e in plan.edges:
        walk = _verge(plan, e.road, "Sidewalk")
        assert walk.is_empty is not e.sidewalk, e
        if walk.is_empty:
            continue
        # Every point of the sidewalk lies in the outer SIDEWALK_WIDTH of the verge.
        assert walk.distance(pavement) >= plan.params.verge - SIDEWALK_WIDTH - FACET_TOL


def test_curb_runs_along_the_road_and_stops_at_drives():
    plan = stages(LayoutParams(seed=7), "edges", "yards", "ground")
    pavement = road_surface(plan.net)
    drives = _union([Polygon(p) for y in plan.yards for z in y.zones if z.name == "Drive" for p in z.polygons])
    for rd in plan.net.roads:
        curb = _verge(plan, rd.id, "Curb")
        if not plan.edges[rd.id].curb:
            continue          # a curbless lane (test_curbless_lanes_...)
        assert not curb.is_empty, rd.id
        # A band CURB_WIDTH wide; where a drive cuts it at a slant the corner is up to ~2.5 cm wider.
        assert curb.buffer(-(CURB_WIDTH + 0.05) / 2).is_empty
        assert overlap_area(curb, drives) == 0
    assert pavement.buffer(CURB_WIDTH).intersection(drives).area > 0   # drives do cross the curb line


def test_street_trees_stand_on_the_grass_strip():
    plan = stages(LayoutParams(seed=7), "ground", "trees")
    strips = _union([Polygon(q) for p in plan.ground if p.name.endswith("/GrassStrip") for q in p.polygons])
    street = [t for t in plan.trees if t.kind == "street"]
    assert street
    assert all(strips.contains(Point(t.position)) for t in street)


def test_curbless_lanes_are_quiet_streets_without_sidewalks():
    """Street View, Dec 5: lanes like Beechwood Dr have no curb; main roads and sidewalk streets do."""
    plan = stages(LayoutParams(seed=7, curbless_share=1.0), "edges", "ground")
    for e in plan.edges:
        has_curb = not _verge(plan, e.road, "Curb").is_empty
        if e.kind in ("arterial", "collector") or e.sidewalk:
            assert e.curb
        if not e.curb:
            assert not has_curb, e.road
    assert any(not e.curb for e in plan.edges)


def test_one_sided_sidewalks_stay_on_their_side():
    """The side away from the sidewalk, built like the cut (street_edge.side_strip): shapely's
    single-sided buffer of a closed line (a loop road, here road 4) is the loop's whole inside."""
    from neighborhood.street_edge import side_strip
    plan = stages(LayoutParams(seed=7, sidewalk_share=1.0, one_sided_sidewalk_share=1.0), "edges", "ground")
    one = [e for e in plan.edges if e.sidewalk_side in ("left", "right")]
    assert one and any(plan.net.roads[e.road].closed for e in one)
    for e in one:
        rd = plan.net.roads[e.road]
        walk = _verge(plan, e.road, "Sidewalk")
        if walk.is_empty:
            continue
        far = rd.width / 2 + plan.params.verge + 1.0
        other = side_strip(rd.points, -1 if e.sidewalk_side == "left" else 1, far)
        assert overlap_area(walk, other) < 0.05 * walk.area, e.road


def test_grass_band_matches_the_verge_cut():
    from neighborhood.street_edge import StreetEdge, grass_band
    assert grass_band(StreetEdge(0, "loop", False, False, "none", curb=False), 1, 3.5) == (SHOULDER_WIDTH, 3.5)
    assert grass_band(StreetEdge(0, "grid", True, False, "left", True), 1, 3.5) == (CURB_WIDTH, 2.0)
    assert grass_band(StreetEdge(0, "grid", True, False, "left", True), -1, 3.5) == (CURB_WIDTH, 3.5)
