"""usd_checks transforms each mesh's points in one numpy op (_world_points). These tests pin the
results to the per-point Gf code it replaced (copied below as the reference), bit for bit."""
import numpy as np
from pxr import Gf, Usd, UsdGeom

from neighborhood import usd_checks as uc


# --- the per-point code before vectorising (reference) ---
def _ref_faces(mesh, xf):
    pts = [tuple(xf.Transform(p)) for p in mesh.GetPointsAttr().Get()]
    idx = list(mesh.GetFaceVertexIndicesAttr().Get())
    left = mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded
    out, k = [], 0
    for n in mesh.GetFaceVertexCountsAttr().Get():
        face = [pts[i] for i in idx[k:k + n]]
        k += n
        out.append(face[::-1] if left else face)
    return out


def _ref_normals_z(mesh, xf):
    pts = [xf.Transform(p) for p in mesh.GetPointsAttr().Get()]
    idx = mesh.GetFaceVertexIndicesAttr().Get()
    flip = -1.0 if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded else 1.0
    out, k = [], 0
    for n in mesh.GetFaceVertexCountsAttr().Get():
        face = [pts[i] for i in idx[k:k + n]]
        k += n
        nx = ny = nz = 0.0
        for a, b in zip(face, face[1:] + face[:1]):
            nx += (a[1] - b[1]) * (a[2] + b[2])
            ny += (a[2] - b[2]) * (a[0] + b[0])
            nz += (a[0] - b[0]) * (a[1] + b[1])
        length = (nx * nx + ny * ny + nz * nz) ** 0.5
        out.append(flip * nz / length if length else 0.0)
    return out


def _ref_polygons_xy(mesh, xf):
    pts = [xf.Transform(p) for p in mesh.GetPointsAttr().Get()]
    idx = mesh.GetFaceVertexIndicesAttr().Get()
    out, k = [], 0
    for n in mesh.GetFaceVertexCountsAttr().Get():
        out.append([(pts[j][0], pts[j][1]) for j in idx[k:k + n]])
        k += n
    return out


def _stage():
    """Meshes under translated, rotated, scaled and nested transforms, one left-handed."""
    st = Usd.Stage.CreateInMemory()
    a = UsdGeom.Xform.Define(st, "/W/A")
    a.AddTranslateOp().Set(Gf.Vec3d(123.456, -78.9, 0.25))
    a.AddRotateXYZOp().Set(Gf.Vec3f(3.0, -7.0, 33.3))
    a.AddScaleOp().Set(Gf.Vec3f(1.5, 0.75, 2.0))
    b = UsdGeom.Xform.Define(st, "/W/A/B")
    b.AddRotateZOp().Set(-117.0)
    b.AddTranslateOp().Set(Gf.Vec3d(0.1, 0.2, 0.3))
    rng = np.random.default_rng(7)
    meshes = []
    for i, path in enumerate(["/W/A/m0", "/W/A/B/m1", "/W/m2"]):
        m = UsdGeom.Mesh.Define(st, path)
        pts = rng.uniform(-50, 50, (12, 3)).astype(np.float32)
        m.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in pts])
        m.CreateFaceVertexCountsAttr([4, 3, 5])
        m.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
        if i == 1:
            m.CreateOrientationAttr(UsdGeom.Tokens.leftHanded)
        meshes.append(m)
    return st, meshes


def test_world_points_match_gf_bit_for_bit():
    _, meshes = _stage()
    xfc = UsdGeom.XformCache()
    for m in meshes:
        xf = xfc.GetLocalToWorldTransform(m.GetPrim())
        pts = m.GetPointsAttr().Get()
        new = uc._world_points(pts, xf)
        assert new.dtype == np.float32 and np.array_equal(new, np.array([tuple(xf.Transform(p)) for p in pts]))
        new64 = uc._world_points(np.asarray(pts, dtype=np.float64), xf)       # the trunk check's Vec3d path
        assert new64.dtype == np.float64
        # doubles: Gf and numpy sum the products in a different order, so the last bit can differ
        assert np.allclose(new64, np.array([tuple(xf.Transform(Gf.Vec3d(*p))) for p in pts]), rtol=0, atol=1e-12)
    assert uc._world_points([], Gf.Matrix4d(1)).shape == (0, 3)


def test_faces_normals_and_polygons_match_the_per_point_code():
    _, meshes = _stage()
    xfc = UsdGeom.XformCache()
    for m in meshes:
        xf = xfc.GetLocalToWorldTransform(m.GetPrim())
        assert uc._faces(m, xf) == _ref_faces(m, xf)
        assert uc._face_normals_z(m, xf) == _ref_normals_z(m, xf)
        polys = uc._mesh_polygons(m, xf)
        ref = [uc.Polygon(r).buffer(0) for r in _ref_polygons_xy(m, xf)]
        assert len(polys) == len(ref) and all(p.equals_exact(r, 0) for p, r in zip(polys, ref))


def _walls(st, path, boxes):
    """A Walls mesh: four vertical wall quads around each (x0, y0, x1, y1) box, unwelded."""
    m = UsdGeom.Mesh.Define(st, path)
    pts, counts, idx = [], [], []
    for x0, y0, x1, y1 in boxes:
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
            k = len(pts)
            pts += [Gf.Vec3f(ax, ay, 0), Gf.Vec3f(bx, by, 0), Gf.Vec3f(bx, by, 3), Gf.Vec3f(ax, ay, 3)]
            counts.append(4)
            idx += [k, k + 1, k + 2, k + 3]
    m.CreatePointsAttr(pts)
    m.CreateFaceVertexCountsAttr(counts)
    m.CreateFaceVertexIndicesAttr(idx)


def test_a_tree_between_a_house_and_its_detached_garage_is_not_near_the_house():
    # Regression (Dec 6, seed 7 with junction spacing): one hull over house + detached garage covered
    # the yard between them, so a trunk 5.6 m from both read as within 1 m of the house.
    st = Usd.Stage.CreateInMemory()
    _walls(st, "/World/Lots/Lot_0001/House/Walls", [(0, 0, 12, 10), (20, 0, 26, 7)])   # house, garage
    manifest = {"lots": [{"house": {"prim": "/World/Lots/Lot_0001/House"}}]}
    between, beside_house, inside_garage = (16.0, 5.0), (12.5, 5.0), (23.0, 3.0)
    near = uc._trunks_near_houses(st, manifest, [between, beside_house, inside_garage])
    assert near == [beside_house, inside_garage]
