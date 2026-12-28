"""Faces every renderer reads the same way: convex and planar.

USD leaves a polygon's triangulation to the renderer. Houdini and Karma triangulate a concave
polygon properly; Hydra in Isaac/RTX fans it from its first vertex, so a long curved piece (a curb
round a corner return, a lawn wrapping a house, a drive with radius returns) fills in the area
across its bend: on seed 7 a 90 m² curb face drew as 5,095 m² (Sam saw "fat curbs" and
"wacky sidewalks", Dec 8). A non-planar face has no single triangulation either.

So the export splits every face that isn't convex and planar into triangles (ear clipping in the
face's own plane) and leaves the rest alone. Points don't move: a triangle reuses its face's
vertices, takes its face's per-face (uniform) values and its corners' face-varying values.
`face_problems` is the matching check on a written scene (usd_checks).

Plain pxr + numpy: no Houdini.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from pxr import Sdf, Vt

PLANAR_TOL = 5e-4    # metres a face's corners may sit off its plane (float32 points at ~300 m: ~3e-5 m)
CONVEX_TOL = 1e-4    # metres a corner may sit inside the line of its neighbours and still count as convex (collinear)
AREA_TOL = 1e-4      # relative: fan area over true area beyond 1 + this is a face a fan draws wrongly
USD_SUFFIXES = (".usd", ".usda", ".usdc")


def _newell(v: np.ndarray) -> np.ndarray:
    """Newell normals (m, 3) of faces v (m, n, 3): twice each face's vector area."""
    w = np.roll(v, -1, axis=1)
    return np.stack([((v[..., 1] - w[..., 1]) * (v[..., 2] + w[..., 2])).sum(-1),
                     ((v[..., 2] - w[..., 2]) * (v[..., 0] + w[..., 0])).sum(-1),
                     ((v[..., 0] - w[..., 0]) * (v[..., 1] + w[..., 1])).sum(-1)], axis=-1)


def _group_faults(v: np.ndarray) -> dict[str, np.ndarray]:
    """For faces v (m, n, 3), all with n corners: which are non-planar, non-convex, or drawn
    with more area by a fan from corner 0 than they have; and that extra area."""
    nrm = _newell(v)
    two_area = np.linalg.norm(nrm, axis=-1)
    unit = nrm / np.where(two_area > 0, two_area, 1.0)[:, None]
    off = np.abs(np.einsum("mnk,mk->mn", v - v.mean(axis=1, keepdims=True), unit)).max(axis=1)
    e = np.roll(v, -1, axis=1) - v                                  # edge i: corner i -> i+1
    elen = np.linalg.norm(e, axis=-1)
    turn = np.einsum("mnk,mk->mn", np.cross(e, np.roll(e, -1, axis=1)), unit)
    # how far corner i+2 sits to the inside (+) or outside (-) of edge i's line, in metres
    side = turn / np.where(elen > 0, elen, np.inf)
    fan = np.linalg.norm(np.cross(v[:, 1:-1] - v[:, :1], v[:, 2:] - v[:, :1]), axis=-1).sum(axis=1) / 2
    true = two_area / 2
    return {"nonplanar": off > PLANAR_TOL,
            "nonconvex": (side < -CONVEX_TOL).any(axis=1) | (two_area <= 0),
            "overdrawn": fan > true * (1 + AREA_TOL) + 1e-9,
            "extra": np.maximum(fan - true, 0.0)}


def faulty_faces(points, counts, indices) -> tuple[np.ndarray, np.ndarray]:
    """(face numbers, extra fan area per face) of the faces a fan triangulation gets wrong:
    more than three corners and non-planar, non-convex, or overdrawn (winding more than once).
    Vectorised by corner count, so a 1.4 M-face tree mesh takes a moment."""
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    C = np.asarray(counts, dtype=np.int64)
    I = np.asarray(indices, dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(C)[:-1]])
    bad, extra = [], []
    for n in np.unique(C[C > 3]):
        f = np.nonzero(C == n)[0]
        v = P[I[starts[f][:, None] + np.arange(n)]]
        g = _group_faults(v)
        hit = g["nonplanar"] | g["nonconvex"] | g["overdrawn"]
        bad.append(f[hit])
        extra.append(g["extra"][hit])
    if not bad:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    b, x = np.concatenate(bad), np.concatenate(extra)
    order = np.argsort(b)
    return b[order], x[order]


def ear_clip(v: np.ndarray) -> list[tuple[int, int, int]]:
    """Triangles (corner numbers into v, (n, 3)) covering the polygon v, in v's winding: ear
    clipping in the plane of its Newell normal. Collinear corners are kept (a neighbouring face
    may share them) and clipped last as flat ears; a polygon that touches itself still yields
    n - 2 triangles."""
    n = len(v)
    nrm = _newell(v[None])[0]
    k = int(np.argmax(np.abs(nrm)))
    a, b = [(1, 2), (2, 0), (0, 1)][k]
    xy = v[:, [a, b]].astype(np.float64)
    if nrm[k] < 0:
        xy = xy[:, ::-1]               # counter-clockwise in the projection
    scale = max(float(np.ptp(xy, axis=0).max()), 1e-9)
    eps = (CONVEX_TOL * scale)         # area-like tolerance: a cross product of two edges ~ scale long
    idx = list(range(n))
    tris: list[tuple[int, int, int]] = []

    def cross(o, p, q):
        return (xy[p, 0] - xy[o, 0]) * (xy[q, 1] - xy[o, 1]) - (xy[p, 1] - xy[o, 1]) * (xy[q, 0] - xy[o, 0])

    def empty(i0, i1, i2, rest) -> bool:
        """No other remaining corner lies inside or on the triangle (corners at its own
        positions don't count: a self-touching polygon repeats them)."""
        if not rest:
            return True
        r = np.asarray(rest)
        q = xy[r]
        keep = ~(np.all(np.isclose(q, xy[i0]), axis=1) | np.all(np.isclose(q, xy[i1]), axis=1) | np.all(np.isclose(q, xy[i2]), axis=1))
        q = q[keep]
        if not len(q):
            return True
        def s(o, p):
            return (xy[p, 0] - xy[o, 0]) * (q[:, 1] - xy[o, 1]) - (xy[p, 1] - xy[o, 1]) * (q[:, 0] - xy[o, 0])
        inside = (s(i0, i1) >= -eps) & (s(i1, i2) >= -eps) & (s(i2, i0) >= -eps)
        return not inside.any()

    at = 0                                       # resume where the last ear came off: ears cluster there
    while len(idx) > 3:
        m = len(idx)
        clipped = False
        for strict in (True, False):           # proper ears first; flat (collinear) ones after
            for jj in range(m):
                j = (at + jj) % m
                i0, i1, i2 = idx[j - 1], idx[j], idx[(j + 1) % m]
                c = cross(i0, i1, i2)
                if (c > eps if strict else c >= -eps) and empty(i0, i1, i2, [i for i in idx if i not in (i0, i1, i2)]):
                    tris.append((i0, i1, i2))
                    del idx[j]
                    at = max(j - 1, 0)
                    clipped = True
                    break
            if clipped:
                break
        if not clipped:                          # a degenerate polygon: clip the flattest corner
            j = min(range(m), key=lambda j: abs(cross(idx[j - 1], idx[j], idx[(j + 1) % m])))
            tris.append((idx[j - 1], idx[j], idx[(j + 1) % m]))
            del idx[j]
    tris.append(tuple(idx))
    return tris


def _project(v: np.ndarray) -> np.ndarray:
    """v (n, 3) in its own plane (dropping the Newell normal's largest axis), counter-clockwise."""
    nrm = _newell(v[None])[0]
    k = int(np.argmax(np.abs(nrm)))
    a, b = [(1, 2), (2, 0), (0, 1)][k]
    xy = v[:, [a, b]].astype(np.float64)
    return xy[:, ::-1] if nrm[k] < 0 else xy


def triangulate(v: np.ndarray) -> list[tuple[int, int, int]]:
    """Triangles (corner numbers into v) covering the face v, wound as v is: a constrained
    Delaunay triangulation (GEOS) in the face's plane, its corners mapped back to v's. Every
    corner is a constraint, so collinear ones stay (no T-junction with a neighbour sharing them).
    A face touching itself (an invalid ring) is first split into its simple parts (make_valid), so
    it's covered exactly; a corner the parts share appears once. Ear clipping is the last resort."""
    import shapely
    xy = _project(v)
    poly = shapely.Polygon(xy)
    simple = poly.is_valid
    if not simple:
        poly = shapely.make_valid(poly)
        poly = shapely.union_all([g for g in shapely.get_parts(poly) if g.geom_type == "Polygon"])
    if len(v) > 3 and not poly.is_empty:
        tris = shapely.get_parts(shapely.constrained_delaunay_triangles(poly))
        where = {}
        for i, q in enumerate(map(tuple, xy)):
            where.setdefault(q, i)
        out = []
        for t in tris:
            c = [where.get(q) for q in list(t.exterior.coords)[:3]]
            if None in c:
                break
            p0, p1, p2 = xy[c[0]], xy[c[1]], xy[c[2]]
            if (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]) < 0:
                c = [c[0], c[2], c[1]]
            out.append(tuple(c))
        else:
            # repeated corners (zero-length edges, as the ROP writes some) come back once: fewer than
            # n - 2 triangles, so the covered area is the test, and every corner position must be
            # used (a face made valid can lose one: a narrow twisted curb quad came back as one
            # triangle, its fourth corner's edges unpaired, the curb not closed; seed 4 postwar)
            # (in 3D: two corners can meet in the projection of a face standing nearly on edge)
            used = {tuple(v[i]) for t in out for i in t}
            if abs(sum(t.area for t in tris) - poly.area) <= 1e-9 * max(poly.area, 1.0) \
                    and used == set(map(tuple, v)):
                return out
    return ear_clip(v)


def split_faces(points, counts, indices, faces) -> tuple[list[int], list[int], np.ndarray, np.ndarray]:
    """New (counts, indices) with each face in `faces` replaced by its ear-clipped triangles, in
    place (the face order is otherwise kept), plus for every new face the old face it came from
    and for every new face-vertex the old face-vertex it came from."""
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    C = [int(c) for c in counts]
    I = [int(i) for i in indices]
    split = set(int(f) for f in faces)
    out_c, out_i, face_of, corner_of = [], [], [], []
    o = 0
    for f, n in enumerate(C):
        if f in split:
            v = P[I[o:o + n]]
            for t in triangulate(v):
                if len({I[o + k] for k in t}) < 3 or len({tuple(v[k]) for k in t}) < 3:
                    continue                    # two corners coincide: no area and no edge a neighbour shares
                # A triangle of three collinear corners has no area but is kept: its edges pair the
                # neighbours' (a curb's corners on the map's clip line; dropped, the shell opens).
                out_c.append(3)
                out_i.extend(I[o + k] for k in t)
                corner_of.extend(o + k for k in t)
                face_of.append(f)
        else:
            out_c.append(n)
            out_i.extend(I[o:o + n])
            corner_of.extend(range(o, o + n))
            face_of.append(f)
        o += n
    return out_c, out_i, np.asarray(face_of, dtype=np.int64), np.asarray(corner_of, dtype=np.int64)


def _spec_value(prim: Sdf.PrimSpec, name: str):
    a = prim.attributes.get(name)
    if a is None:
        return None
    if a.HasInfo("timeSamples") and a.GetInfo("timeSamples"):
        raise ValueError(f"{prim.path}.{name} is animated: a face split can't follow a time-sampled topology")
    return None if isinstance(a.default, Sdf.ValueBlock) else a.default


def _remap(prim: Sdf.PrimSpec, name: str, mapping: np.ndarray) -> None:
    a = prim.attributes[name]
    if a.HasInfo("timeSamples") and a.GetInfo("timeSamples"):
        raise ValueError(f"{prim.path}.{name} is per-face and animated: can't split its faces")
    val = a.default
    if val is None or isinstance(val, Sdf.ValueBlock):     # unauthored or blocked: nothing per face to move
        return
    a.default = type(val)([val[int(k)] for k in mapping])


def split_layer(layer: Sdf.Layer) -> dict[str, int]:
    """Split, in `layer`, the faulty faces of every mesh whose topology this layer authors.
    Returns {mesh path: faces split}. Per-face data on the same prim follows its face:
    uniform primvars (or their :indices), face-varying ones by corner, normals by their
    interpolation, holeIndices and GeomSubset face lists. Per-face data a mesh gets from
    another layer can't be kept in step, so it's an error."""
    done: dict[str, int] = {}
    meshes: list[Sdf.PrimSpec] = []
    layer.Traverse(Sdf.Path.absoluteRootPath,
                   lambda p: meshes.append(layer.GetPrimAtPath(p)) if p.IsPrimPath() and layer.GetPrimAtPath(p).typeName == "Mesh" else None)
    for prim in meshes:
        counts, indices, points = (_spec_value(prim, k) for k in ("faceVertexCounts", "faceVertexIndices", "points"))
        if counts is None or indices is None or points is None or not len(counts):
            continue
        faces, _ = faulty_faces(points, counts, indices)
        if not len(faces):
            continue
        nc, ni, face_of, corner_of = split_faces(points, counts, indices, faces)
        n_faces, n_corners = len(counts), len(indices)
        for a in list(prim.attributes):
            name = a.name
            if name in ("faceVertexCounts", "faceVertexIndices", "points"):
                continue
            interp = a.GetInfo("interpolation") if a.HasInfo("interpolation") else None
            if name == "normals":
                interp = interp or "vertex"
            if name.endswith(":indices"):
                base = prim.attributes.get(name[: -len(":indices")])
                interp = base.GetInfo("interpolation") if base is not None and base.HasInfo("interpolation") else None
                if interp in ("uniform", "faceVarying"):        # _remap skips blocked indices (not indexed)
                    _remap(prim, name, face_of if interp == "uniform" else corner_of)
                continue
            ind = prim.attributes.get(name + ":indices")
            indexed = ind is not None and ind.default is not None and not isinstance(ind.default, Sdf.ValueBlock)
            if interp == "uniform" and not indexed:
                _remap(prim, name, face_of)
            elif interp == "faceVarying" and not indexed:
                _remap(prim, name, corner_of)
            elif name == "holeIndices" and a.default and not isinstance(a.default, Sdf.ValueBlock):
                holes = set(int(h) for h in a.default)
                a.default = Vt.IntArray([k for k, f in enumerate(face_of) if f in holes])
        for child in prim.nameChildren:
            if child.typeName == "GeomSubset":
                ind = child.attributes.get("indices")
                if ind is not None and ind.default is not None and not isinstance(ind.default, Sdf.ValueBlock):
                    keep = set(int(i) for i in ind.default)
                    ind.default = Vt.IntArray([k for k, f in enumerate(face_of) if f in keep])
        prim.attributes["faceVertexCounts"].default = Vt.IntArray(nc)
        prim.attributes["faceVertexIndices"].default = Vt.IntArray(ni)
        done[str(prim.path)] = len(faces)
        assert len(nc) >= n_faces and len(ni) >= n_corners
    return done


def split_folder(folder: Path) -> dict[str, dict[str, int]]:
    """split_layer on every USD file under `folder` (an export: its layers and copied assets),
    saving the ones it changes. Returns {file: {mesh: faces split}}."""
    out = {}
    for f in sorted(p for p in Path(folder).rglob("*") if p.suffix in USD_SUFFIXES and p.is_file()):
        layer = Sdf.Layer.FindOrOpen(str(f))
        layer.Reload(force=True)            # an earlier export in this session may be cached
        done = split_layer(layer)
        if done:
            layer.Save()
            out[str(f.relative_to(folder))] = done
    return out


def face_problems(stage) -> list[str]:
    """Meshes on a composed stage with faces a fan triangulation draws wrongly (non-convex or
    non-planar, more than three corners): one line per mesh, worst extra area first."""
    from pxr import Usd, UsdGeom
    rows = []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        m = UsdGeom.Mesh(prim)
        pts, cnt, idx = m.GetPointsAttr().Get(), m.GetFaceVertexCountsAttr().Get(), m.GetFaceVertexIndicesAttr().Get()
        if not pts or not cnt or idx is None:
            continue
        faces, extra = faulty_faces(pts, cnt, idx)
        if len(faces):
            rows.append((float(extra.max()), f"{prim.GetPath()}: {len(faces)} faces aren't convex and planar "
                                              f"(a fan triangulation draws up to {extra.max():.1f} m² too much)"))
    return [r for _, r in sorted(rows, key=lambda r: -r[0])]


def main(argv: list[str] | None = None) -> int:
    """`python -m neighborhood.mesh_faces SCENE` (a scene.usda or its folder): print each mesh
    with faces that aren't convex and planar; exit 1 if any."""
    import sys
    from pxr import Usd
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m neighborhood.mesh_faces SCENE.usda|SCENE_DIR", file=sys.stderr)
        return 2
    path = Path(args[0])
    stage = Usd.Stage.Open(str(path / "scene.usda" if path.is_dir() else path))
    problems = face_problems(stage)
    for p in problems:
        print(p)
    print(f"{len(problems)} meshes with faces that aren't convex and planar")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
