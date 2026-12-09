"""Grade: the road sits a curb below the verge; ramps, aprons and shoulders slope between."""
import math

import numpy as np
import pytest
import shapely
from shapely.geometry import Point, Polygon

from neighborhood.grade import (slope_z, CURB_REVEAL, DROP_REVEAL, EDGE_RAMP, RAMP_REVEAL, RAMP_WIDTH, ROAD_Z, RING_ROAD_Z,
                                has_sidewalk, ramp_sites, road_z, split_at_edge_ramp, surface_z)
from neighborhood.lots import road_surface
from neighborhood.params import LayoutParams
from neighborhood.street_edge import CURB_WIDTH, SHOULDER_WIDTH, verge_bands
from conftest import fresh_stages, seed_cases, stages

TOL = 0.005    # metres


def _plan(seed=7):
    return stages(LayoutParams(seed=seed), "ground", "grade")


def test_road_sits_a_curb_below_the_verge_and_rises_to_the_ring_roads_at_the_map_edge():
    half = (300.0, 210.0)
    assert road_z(half, 0.0, 0.0) == pytest.approx(ROAD_Z) == pytest.approx(-CURB_REVEAL)
    assert road_z(half, 300.0, 0.0) == pytest.approx(RING_ROAD_Z)
    assert road_z(half, 300.0 - EDGE_RAMP, 0.0) == pytest.approx(ROAD_Z)
    assert road_z(half, 0.0, -210.0 + EDGE_RAMP / 2) == pytest.approx((ROAD_Z + RING_ROAD_Z) / 2)


def test_surface_heights_on_road_lots_and_sidewalks():
    plan = _plan()
    g = plan.grade
    pts = np.array([p for rd in plan.net.roads for p in rd.points])       # centreline corners: on the road
    pts = pts[(np.abs(pts[:, 0]) < g.half[0] - 0.1) & (np.abs(pts[:, 1]) < g.half[1] - 0.1)]   # not the map edge's own line
    z = surface_z(g, pts[:, 0], pts[:, 1])
    assert np.allclose(z, road_z(g, pts[:, 0], pts[:, 1]))
    lot = Polygon(plan.lots[0].polygon).representative_point()
    assert surface_z(g, lot.x, lot.y) == pytest.approx(0.0)
    walk = next(p for p in plan.ground if p.name.endswith("/Sidewalk"))
    w = Polygon(walk.polygons[0]).representative_point()
    assert surface_z(g, w.x, w.y) == pytest.approx(0.0)


def test_ramps_run_flush_from_the_road_up_to_the_sidewalk():
    plan = _plan()
    g = plan.grade
    pavement = road_surface(plan.net)
    bands = verge_bands(plan.net, plan.edges, plan.params.verge, pavement, pavement)
    sidewalks = shapely.union_all([b.sidewalk for b in bands])
    assert plan.ramps, "seed 7 has crossings on sidewalk streets"
    for r in plan.ramps:
        poly = Polygon(r.polygon)
        assert poly.is_valid and poly.distance(pavement) < 0.01 and poly.distance(sidewalks) < 0.06, r
        assert poly.area > 0.5 * RAMP_WIDTH * CURB_WIDTH
        foot = Point(r.centre[0] - r.across[0] * 0.02, r.centre[1] - r.across[1] * 0.02)   # just off the road
        z = float(surface_z(g, foot.x, foot.y))
        assert z == pytest.approx(float(road_z(g, foot.x, foot.y)) + RAMP_REVEAL, abs=0.01), r
        if r.kind == "crossing":
            assert has_sidewalk(plan.edges[r.road], r.side), r


def test_aprons_slope_from_the_lowered_curb_to_the_verge():
    plan = _plan()
    g = plan.grade
    pavement = road_surface(plan.net)
    aprons = [s for s in g.slopes if s.rise == DROP_REVEAL]
    assert aprons
    for s in aprons[:20]:
        ring = np.array([c for part in shapely.get_parts(s.polygon) for c in part.exterior.coords])
        d = shapely.distance(pavement, shapely.points(ring))
        z = surface_z(g, ring[:, 0], ring[:, 1])
        inner, outer = d < CURB_WIDTH + 0.01, d > s.d1 - 0.01
        assert np.allclose(z[inner], ROAD_Z + DROP_REVEAL, atol=TOL)
        assert np.allclose(z[outer], 0.0, atol=TOL)
        assert np.all((z >= ROAD_Z + DROP_REVEAL - TOL) & (z <= TOL))


def test_shoulders_slope_from_the_road_to_the_verge():
    plan = _plan()
    g = plan.grade
    if g.shoulders.is_empty:
        pytest.skip("no curbless lane on seed 7")
    pavement = road_surface(plan.net)
    x0, y0, x1, y1 = g.shoulders.bounds
    pts = np.random.default_rng(0).uniform((x0, y0), (x1, y1), (100_000, 2))
    pts = pts[shapely.contains_xy(g.shoulders, pts[:, 0], pts[:, 1])]   # inside, not on an outline
    d = shapely.distance(pavement, shapely.points(pts))
    inside = pts[(d > 0.05) & (d < SHOULDER_WIDTH - 0.05)]
    assert len(inside) > 100
    z = surface_z(g, inside[:, 0], inside[:, 1])
    assert np.all((z > road_z(g, inside[:, 0], inside[:, 1])) & (z < 0.0))


@pytest.mark.parametrize("road_network, seed", seed_cases(range(1, 8)))
def test_ramps_dont_overlap_and_mailboxes_keep_off_them(road_network, seed):
    plan = stages(LayoutParams(seed=seed, road_network=road_network), "yards", "ramps")
    polys = [Polygon(r.polygon) for r in plan.ramps]
    for i, a in enumerate(polys):
        for b in polys[i + 1:]:
            assert a.intersection(b).area < 0.5 * min(a.area, b.area)
    ramps = shapely.union_all(polys) if polys else Polygon()
    for y in plan.yards:
        for prop in y.props:
            if prop.kind.startswith("mailbox"):
                assert ramps.distance(Point(prop.position)) > 0.2, (seed, y.lot)


def test_deterministic():
    p = LayoutParams(seed=3)
    assert ramp_sites(*_args(p)) == fresh_stages(p, "ramps").ramps


def _args(p):
    s = stages(p, "edges", "placements")
    return s.net, s.edges, s.placements, p


@pytest.mark.parametrize("network", ("mainline", "postwar", "older"))
def test_no_ramp_overlaps_a_drive(network):
    """A ramp never shares the curb with a drive: on the drive's lowered curb (or its transition) a
    flush ramp was clipped to a sliver and tilted the drive's faces (seed 8: 24 ramps on 17 of 30
    plans). Crossings slide out along their arm instead; a side with no room has none."""
    from shapely.geometry import Polygon
    from neighborhood.grade import RAMP_DRIVE_CLEAR
    from neighborhood.driveways import RETURN_RADIUS
    from neighborhood.placement import drive_swept
    hits = []
    for seed in range(1, 11):
        p = LayoutParams(seed=seed, road_network=network)
        s = stages(p, "ramps", "placements", "grade")
        keep = [drive_swept(pl, p.drive_width).buffer(RETURN_RADIUS + RAMP_DRIVE_CLEAR) for pl in s.placements if pl.drive_line]
        hits += [(seed, r.kind, r.road, r.centre) for r in s.ramps
                 if any(Polygon(r.polygon).intersection(k).area > 1e-6 for k in keep)]
        hits += [(seed, "drop", r.road, r.centre) for r in s.ramps if Polygon(r.polygon).intersection(s.grade.drops).area > 1e-6]
    assert not hits, hits


@pytest.mark.parametrize("road_network, seed", [("mainline", 7), ("older", 6), ("postwar", 3)])
def test_every_ramp_facet_is_no_steeper_than_the_ramp(road_network, seed):
    """The export lifts a ramp's corners with slope_z: all on the one slope the ramp lies on.
    Lifted per point (surface_z), a corner a hair outside its slope reads the verge's 0, and once
    the face is triangulated a facet tilts (seed 7 Road_001: 17 degrees; older 6: 26). Every corner
    stays between the road's edge and the verge."""
    s = stages(LayoutParams(seed=seed, road_network=road_network), "ground", "grade")
    limit = math.degrees(math.atan(1 / 12)) + 0.5            # ADA 1:12, plus the triangulation's rounding
    n = 0
    for piece in s.ground:
        if piece.zone != "Ramp":
            continue
        for q in piece.polygons:
            poly = Polygon(q)
            z_of = slope_z(s.grade, poly)
            for tri in shapely.get_parts(shapely.constrained_delaunay_triangles(poly)):
                xy = np.array(tri.exterior.coords[:3])
                v = np.c_[xy, z_of(xy[:, 0], xy[:, 1])]
                nrm = np.cross(v[1] - v[0], v[2] - v[0])
                if np.linalg.norm(nrm) < 1e-9:
                    continue
                tilt = math.degrees(math.acos(min(1.0, abs(nrm[2]) / np.linalg.norm(nrm))))
                assert tilt <= limit, (piece.name, round(tilt, 1))
                assert (v[:, 2] <= 1e-9).all() and (v[:, 2] >= ROAD_Z - CURB_REVEAL - 1e-6).all(), piece.name
            n += 1
    assert n


@pytest.mark.parametrize("piece", [
    [(278.9, -200.0), (299.84, -200.0), (299.84, -200.52), (278.9, -200.52)],    # along a ramp line, into the next edge's ramp
    [(285.0, 195.0), (299.0, 195.0), (299.0, 209.0), (285.0, 209.0)],            # across a corner's diagonal
    [(-10.0, -212.0), (10.0, -212.0), (10.0, -205.0), (-10.0, -205.0)],          # across the map edge
])
def test_a_road_piece_split_at_the_edge_ramp_is_flat_between_its_corners(piece):
    """split_at_edge_ramp cuts a painted line wherever road_z bends, so each part, its corners at
    road_z, is one plane matching road_z inside (wooded_lanes_morning: a marking along the south
    ramp's start line into the east ramp drew a triangle tilted 16 degrees)."""
    half = (300.0, 210.0)
    parts = split_at_edge_ramp(Polygon(piece), half)
    assert sum(p.area for p in parts) == pytest.approx(Polygon(piece).area, rel=1e-4)
    for p in parts:
        xy = np.asarray(p.exterior.coords[:-1], float)
        A = np.c_[xy, np.ones(len(xy))]
        coef, *_ = np.linalg.lstsq(A, road_z(half, xy[:, 0], xy[:, 1]), rcond=None)
        assert np.abs(A @ coef - road_z(half, xy[:, 0], xy[:, 1])).max() < 1e-6                    # corners on one plane
        for q in (p.centroid, p.representative_point()):
            assert coef @ (q.x, q.y, 1.0) == pytest.approx(float(road_z(half, q.x, q.y)), abs=1e-6)  # and road_z inside
