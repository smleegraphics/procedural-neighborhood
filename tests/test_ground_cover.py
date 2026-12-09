"""The map-coverage check counts only ground (usd_checks.ground_cover_prims): what stands on the
ground covers nothing. It used to union every mesh on the stage, so 300k fence and hedge
triangles took 11 s of a seed-7 export and could crash GEOS (Dec 6)."""
from __future__ import annotations

import pytest
from pxr import Usd, UsdGeom

from neighborhood.usd_checks import ground_cover_prims, ground_gap

MAP = 10.0      # metres square, centred on the origin
HOLE = 1.0      # metres square the ground leaves uncovered


def _quad(stage, path, x0, y0, x1, y1, z=0.0):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)])
    m.CreateFaceVertexCountsAttr([4])
    m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    return m


def _scene(standing: bool):
    """Terrain on the left half, a lot zone on the right half less a HOLE square, a house roof,
    a road; with `standing`, things over the hole that stand on the ground: a fence, a hedge,
    a prop instance, a person and a car."""
    st = Usd.Stage.CreateInMemory()
    h = MAP / 2
    _quad(st, "/World/Terrain/Verge/V0", -h, -h, 0, h)
    _quad(st, "/World/Lots/Lot_0001/Ground/BackLawn", 0, -h, h, h - HOLE)
    _quad(st, "/World/Lots/Lot_0001/Ground/Drive", 0, h - HOLE, h - HOLE, h)
    _quad(st, "/World/Lots/Lot_0001/House/Roof", 1, 1, 2, 2, z=6)
    _quad(st, "/World/Lots/Lot_0001/House/Walls", h - HOLE, h - HOLE, h, h, z=3)   # walls aren't ground
    _quad(st, "/World/Roads/Road_000", -h, -h, -h + 1, h)
    UsdGeom.Xform.Define(st, "/World/Roads/Markings")
    if standing:
        over = (h - HOLE, h - HOLE, h, h)
        _quad(st, "/World/Lots/Lot_0001/Dressing/Frontage", *over, z=1.2)
        _quad(st, "/World/Lots/Lot_0001/Dressing/BackBoundary", *over, z=1.8)
        proto = _quad(st, "/World/Protos/Chair", *over, z=0.4)
        inst = st.DefinePrim("/World/Lots/Lot_0001/Dressing/Chair_0", "Xform")
        inst.GetReferences().AddInternalReference(proto.GetPath().GetParentPath())
        inst.SetInstanceable(True)
        _quad(st, "/World/Pedestrians/Person_000/Body", *over, z=1.0)
        _quad(st, "/World/Traffic/Car_000/Body", *over, z=0.8)
    manifest = {
        "map": {"width_m": MAP, "depth_m": MAP},
        "terrain": {"Verge/V0": {"prim": "/World/Terrain/Verge/V0"}},
        "lots": [{"prim": "/World/Lots/Lot_0001", "house": {"prim": "/World/Lots/Lot_0001/House"},
                  "ground": {"BackLawn": {"prim": "/World/Lots/Lot_0001/Ground/BackLawn"},
                             "Drive": {"prim": "/World/Lots/Lot_0001/Ground/Drive"}}}],
    }
    return st, manifest


def test_things_standing_on_the_ground_cover_nothing():
    bare, m = _scene(False)
    dressed, _ = _scene(True)
    gap = ground_gap(bare, UsdGeom.XformCache(), m)
    assert gap == pytest.approx(HOLE * HOLE)
    assert ground_gap(dressed, UsdGeom.XformCache(), m) == pytest.approx(gap)


def test_ground_cover_prims_are_named_ground_only():
    st, m = _scene(True)
    got = ground_cover_prims(st, m)
    assert got == sorted(["/World/Terrain/Verge/V0", "/World/Lots/Lot_0001/Ground/BackLawn",
                          "/World/Lots/Lot_0001/Ground/Drive", "/World/Lots/Lot_0001/House/Roof",
                          "/World/Roads/Road_000"])
