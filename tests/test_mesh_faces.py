"""Faces every renderer triangulates alike: mesh_faces finds non-convex / non-planar faces, splits
them into triangles in place, carries per-face data along, and the scene check catches any left."""
import math

import numpy as np
import pytest
from pxr import Sdf, Usd, UsdGeom, Vt

from neighborhood.mesh_faces import (_newell, ear_clip, face_problems, faulty_faces, split_faces, split_layer,
                                     triangulate)


def _area(v) -> float:
    return float(np.linalg.norm(_newell(np.asarray(v, float)[None])[0]) / 2)


def _arc_strip(r0=5.0, r1=5.15, n=150, z=0.0):
    """A curb round a quarter return: the shape Isaac drew 50x too big."""
    a = np.linspace(0, math.pi / 2, n)
    outer = [(r1 * math.cos(t), r1 * math.sin(t), z) for t in a]
    inner = [(r0 * math.cos(t), r0 * math.sin(t), z) for t in a[::-1]]
    return np.array(outer + inner)


SHAPES = {
    "L": [(0, 0, 0), (4, 0, 0), (4, 1, 0), (1, 1, 0), (1, 4, 0), (0, 4, 0)],
    "U": [(0, 0, 0), (3, 0, 0), (3, 3, 0), (2, 3, 0), (2, 1, 0), (1, 1, 0), (1, 3, 0), (0, 3, 0)],
    "comb": [(0, 0, 0), (5, 0, 0), (5, 2, 0), (4, 2, 0), (4, 1, 0), (3, 1, 0), (3, 2, 0), (2, 2, 0), (2, 1, 0),
             (1, 1, 0), (1, 2, 0), (0, 2, 0)],
    "collinear": [(0, 0, 0), (1, 0, 0), (2, 0, 0), (2, 1, 0), (2, 2, 0), (1, 2, 0), (1, 1, 0), (0, 1, 0)],
    "arc": _arc_strip().tolist(),
    "wall": [(0, 0, 0), (4, 0, 0), (4, 0, 3), (2, 0, 1), (0, 0, 3)],          # a concave face standing up
}


@pytest.mark.parametrize("name", sorted(SHAPES))
@pytest.mark.parametrize("fn", [triangulate, ear_clip])
def test_triangles_cover_the_face_once_with_its_winding_and_its_corners(name, fn):
    v = np.array(SHAPES[name], float)
    tris = fn(v)
    assert len(tris) == len(v) - 2
    assert sorted({i for t in tris for i in t}) == list(range(len(v)))            # collinear corners kept
    assert sum(_area(v[list(t)]) for t in tris) == pytest.approx(_area(v), rel=1e-9)
    n = _newell(v[None])[0]
    assert all(np.dot(_newell(v[list(t)][None])[0], n) > 0 for t in tris if _area(v[list(t)]) > 1e-12)


def test_finds_concave_and_non_planar_faces_and_leaves_convex_planar_ones():
    pts = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),                  # 0: convex quad
           (2, 0, 0), (3, 0, 0), (3, 1, 0.3), (2, 1, 0),                # 1: non-planar quad
           *SHAPES["L"],                                                 # 2: concave
           (5, 0, 0), (6, 0, 0), (6.5, 0.5, 0), (6, 1, 0), (5, 1, 0)]  # 3: convex pentagon with a collinear corner? no: convex
    counts = [4, 4, 6, 5]
    indices = list(range(4)) + list(range(4, 8)) + list(range(8, 14)) + list(range(14, 19))
    faces, extra = faulty_faces(pts, counts, indices)
    assert faces.tolist() == [1, 2]          # the L is flagged though its fan from corner 0 happens to fit (star-shaped)


def test_a_curved_strip_fanned_overdraws_and_split_does_not():
    v = _arc_strip()
    faces, extra = faulty_faces(v, [len(v)], list(range(len(v))))
    assert faces.tolist() == [0] and extra[0] > 10 * _area(v)            # the "fat curb"
    c, i, face_of, _ = split_faces(v, [len(v)], list(range(len(v))), faces)
    assert set(c) == {3} and len(c) == len(v) - 2 and set(face_of) == {0}
    assert not len(faulty_faces(v, c, i)[0])


def _layer_with_mesh():
    layer = Sdf.Layer.CreateAnonymous(".usda")
    stage = Usd.Stage.Open(layer)
    m = UsdGeom.Mesh.Define(stage, "/World/Ground")
    quad = [(10, 0, 0), (11, 0, 0), (11, 1, 0), (10, 1, 0)]
    m.CreatePointsAttr(Vt.Vec3fArray([*SHAPES["L"], *quad]))
    m.CreateFaceVertexCountsAttr([6, 4])
    m.CreateFaceVertexIndicesAttr(list(range(10)))
    pv = UsdGeom.PrimvarsAPI(m)
    pv.CreatePrimvar("zone", Sdf.ValueTypeNames.StringArray, UsdGeom.Tokens.uniform).Set(["Lawn", "Drive"])
    col = pv.CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.uniform)
    col.Set([(0, 1, 0), (0.5, 0.5, 0.5)])
    col.SetIndices(Vt.IntArray([1, 0]))
    blocked = pv.CreatePrimvar("lot_id", Sdf.ValueTypeNames.IntArray, UsdGeom.Tokens.uniform)
    blocked.Set([7, 8])
    m.GetPrim().CreateAttribute("primvars:lot_id:indices", Sdf.ValueTypeNames.IntArray).Block()   # as Houdini writes: not indexed
    pv.CreatePrimvar("corner", Sdf.ValueTypeNames.IntArray, UsdGeom.Tokens.faceVarying).Set(list(range(10)))
    pv.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set([(0, 0)] * 10)
    sub = UsdGeom.Subset.Define(stage, "/World/Ground/drive")
    sub.CreateElementTypeAttr("face")
    sub.CreateIndicesAttr([1])
    return layer, stage


def test_split_layer_carries_each_faces_data_to_its_triangles():
    layer, stage = _layer_with_mesh()
    assert split_layer(layer) == {"/World/Ground": 1}
    m = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Ground"))
    counts = list(m.GetFaceVertexCountsAttr().Get())
    assert counts == [3, 3, 3, 3, 4]                                     # the L in place, the quad kept
    pv = UsdGeom.PrimvarsAPI(m)
    assert list(pv.GetPrimvar("zone").Get()) == ["Lawn"] * 4 + ["Drive"]
    assert list(pv.GetPrimvar("displayColor").GetIndices()) == [1, 1, 1, 1, 0]
    assert list(pv.GetPrimvar("lot_id").Get()) == [7, 7, 7, 7, 8]
    idx = list(m.GetFaceVertexIndicesAttr().Get())
    assert list(pv.GetPrimvar("corner").Get()) == idx                    # face-varying follows its corner
    assert len(pv.GetPrimvar("st").Get()) == 10                          # per point: untouched
    assert list(UsdGeom.Subset(stage.GetPrimAtPath("/World/Ground/drive")).GetIndicesAttr().Get()) == [4]


def test_the_scene_check_names_a_concave_mesh_and_passes_once_split():
    layer, stage = _layer_with_mesh()
    problems = face_problems(stage)
    assert len(problems) == 1 and problems[0].startswith("/World/Ground:")
    split_layer(layer)
    assert face_problems(stage) == []


def test_split_is_deterministic():
    a, _ = _layer_with_mesh()
    b, _ = _layer_with_mesh()
    split_layer(a), split_layer(b)
    assert a.ExportToString() == b.ExportToString()


def test_a_self_touching_face_is_covered_exactly():
    # two squares touching at one corner position (two separate points there): an invalid ring for shapely
    v = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (2, 1, 0), (2, 2, 0), (1, 2, 0), (1, 1, 0), (0, 1, 0)], float)
    tris = triangulate(v)
    assert sum(_area(v[list(t)]) for t in tris) == pytest.approx(2.0)


def test_a_split_keeps_a_collinear_triangle_so_a_closed_shell_stays_closed(monkeypatch):
    """Three collinear corners (a curb's top cut by the map's clip line, wooded_lanes_morning: exactly
    collinear in float32) can come out of the triangulation as a zero-area triangle. Dropped, its
    long edge is left unpaired against the neighbours' two short ones and the curb isn't closed.
    Only a triangle with two corners at one point (no edge to share) is dropped."""
    import neighborhood.mesh_faces as mf
    from neighborhood.usd_checks import _solid_problems
    pts = [(0, 0, 1), (1, 0, 1), (2, 0, 1), (1, 1, 1), (1, 1, 1)]          # 1 on 0-2; 3 and 4 coincide
    monkeypatch.setattr(mf, "triangulate", lambda v: [(0, 1, 2), (0, 2, 3), (3, 2, 4)])
    c, idx, face_of, _ = mf.split_faces(pts, [5], [0, 1, 2, 3, 4], [0])
    tris = [tuple(idx[k:k + 3]) for k in range(0, len(idx), 3)]
    assert c == [3, 3] and tris == [(0, 1, 2), (0, 2, 3)]                   # the collinear one kept, the pinched one not
    edges = {(a, b) for t in tris for a, b in zip(t, t[1:] + t[:1])}
    assert {(0, 1), (1, 2)} <= edges                                       # the neighbours' short edges are paired
    # a closed box whose top has a collinear corner on one side stays closed once split
    top = [(0, 0, 1), (2, 0, 1), (2, 1, 1), (2, 2, 1), (1, 1, 1), (0, 2, 1)]
    n = len(top)
    allp = top + [(x, y, 0) for x, y, _ in top]
    counts, indices = [n, n] + [4] * n, list(range(n)) + list(range(2 * n - 1, n - 1, -1))
    for i in range(n):
        indices += [i, n + i, n + (i + 1) % n, (i + 1) % n]
    monkeypatch.setattr(mf, "triangulate", lambda v: [(1, 2, 3), (0, 1, 3), (0, 3, 4), (0, 4, 5)])
    c, idx, _, _ = mf.split_faces(allp, counts, indices, [0])
    shell, k = [], 0
    for m in c:
        shell.append([allp[i] for i in idx[k:k + m]])
        k += m
    assert _solid_problems(shell) == []


def test_a_narrow_twisted_quad_keeps_all_four_corners():
    """Seed 4 postwar, Road_000's curb at the map edge: 2 mm wide at one end, 3 cm out of plane.
    Made valid in its plane it lost a corner and came back as one triangle; the curb wasn't closed."""
    v = np.array([(-300.0, -187.364, 0.0), (-300.0, -187.362, 0.0), (-298.0036, -187.356, -0.0016),
                  (-298.004, -187.358, -0.0299)])
    tris = triangulate(v)
    assert len(tris) == 2 and {i for t in tris for i in t} == {0, 1, 2, 3}
