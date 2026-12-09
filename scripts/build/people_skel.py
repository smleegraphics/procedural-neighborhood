"""The skinned person (UsdSkel) for build_people.py: skeleton + skinned meshes, the walk cycle
and the idle as shared SkelAnimation clips.

Houdini writes the UsdSkel (LOP kinefx::sopcharacterimport: the avatar's rest geometry, capture
pose and the retargeted, clip-driven skeleton from build_people.network); this module then
re-authors it in our frame with pxr:

  * joint scale: the FBX import puts 0.01 (cm -> m) on every joint's world transform and keeps
    child offsets in cm. Isaac ignores joint scales (WORKSTREAMS 12e(8)), so the scale is
    stripped: world rotations normalised, child local offsets x 0.01. Skinning is unchanged
    (it uses bind^-1 x world, where the scale cancels); the mesh is already in metres.
  * frame: Houdini's Y up, facing +Z -> ours, Z up, facing +X: a rigid turn G applied to the
    root joint (bind, rest, animation) and to the mesh points; feet on z = 0 (the skinned walk's
    lowest point over the cycle).
  * in place: the walk's root travels one stride per cycle; that drift is removed (the person's
    own Xform moves them), the stride is recorded for the clip schedule (people_models).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import hou
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdSkel, Vt

from neighborhood import people_models as pm

AXIS = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])   # row vectors: (x, y, z) -> (z, x, y)
MESH_ATTRS = ("points", "normals", "faceVertexCounts", "faceVertexIndices", "orientation", "primvars:st",
              "primvars:st:indices", "primvars:skel:jointIndices", "primvars:skel:jointWeights", "skel:joints")


# --- Houdini -> UsdSkel ------------------------------------------------------------------------

def import_layer(nodes, frames: tuple[int, int, int], rest: bool) -> Sdf.Layer:
    """SOP Character Import of the network's posed skeleton over `frames` (start, end, inc), with
    the rest geometry (one Mesh per material) when `rest`. Returns the flattened layer."""
    geo = nodes["ci"].parent()
    lop = hou.node("/stage").createNode("kinefx::sopcharacterimport")
    lop.parm("animposepath").set(nodes["fk"].path())
    if rest:
        split = geo.createNode("attribwrangle", "name_by_material")
        split.setInput(0, nodes["ci"], 0)
        split.parm("class").set(1)                              # primitives
        split.parm("snippet").set("s@name = s@fbx_material_name;")   # one USD Mesh per material
        lop.parm("restgeopath").set(split.path())
        lop.parm("captureposepath").set(nodes["rest"].path())
    lop.parm("cliprangemode").set("custom")
    lop.parm("behavior").set("all")
    for p, v in zip(lop.parmTuple("f"), frames):
        p.deleteAllKeyframes()
        p.set(v)
    lop.cook(force=True)
    layer = lop.stage().Flatten()
    lop.destroy()
    return layer


def clip_frames(nodes, step: int) -> tuple[int, int, int]:
    """Houdini frames covering the clip's range (frame f is time (f - 1) / fps)."""
    t0, t1 = nodes["clip"].geometry().attribValue("clipinfo")["range"]
    return (int(round(t0 * hou.fps())) + 1, int(round(t1 * hou.fps())) + 1, step)


# --- re-authoring --------------------------------------------------------------------------------

@dataclass
class Rig:
    joints: list
    bind: np.ndarray            # (J, 4, 4) world, row vectors
    rest: np.ndarray            # (J, 4, 4) local
    meshes: dict                # look -> {attr: value}, plus "_interp" metadata


@dataclass
class Clip:
    joints: list
    t: np.ndarray               # (T, J, 3) local translations
    r: np.ndarray               # (T, J, 4) local rotations (w, x, y, z... as Gf.Quatf)
    times: np.ndarray           # (T,) source time codes
    s: np.ndarray | None = None  # (T, J, 3) local scales (read; the bake strips them)


def _np44(ms) -> np.ndarray:
    return np.array([[list(r) for r in m] for m in ms], float)


def _unscale(m: np.ndarray) -> np.ndarray:
    """4x4 (row vectors) with its 3x3 rows normalised: the joint scale removed."""
    m = m.copy()
    m[..., :3, :3] /= np.linalg.norm(m[..., :3, :3], axis=-1, keepdims=True)
    return m


def read_rig(layer: Sdf.Layer) -> Rig:
    st = Usd.Stage.Open(layer)
    skel = next(UsdSkel.Skeleton(p) for p in st.Traverse() if p.IsA(UsdSkel.Skeleton))
    meshes = {}
    for p in st.Traverse():
        if not p.IsA(UsdGeom.Mesh):
            continue
        look = p.GetName().rsplit("_", 1)[-1].capitalize()           # f001_body -> Body
        data, interp = {}, {}
        for a in MESH_ATTRS:
            attr = p.GetAttribute(a)
            if attr and attr.HasAuthoredValue():
                data[a] = attr.Get()
                interp[a] = {k: attr.GetMetadata(k) for k in ("interpolation", "elementSize") if attr.HasMetadata(k)}
        data["_interp"] = interp
        data["_normals_interp"] = UsdGeom.Mesh(p).GetNormalsInterpolation()
        meshes[look] = data
    return Rig(list(skel.GetJointsAttr().Get()), _np44(skel.GetBindTransformsAttr().Get()),
               _np44(skel.GetRestTransformsAttr().Get()), meshes)


def read_clip(layer: Sdf.Layer) -> Clip:
    st = Usd.Stage.Open(layer)
    a = next(UsdSkel.Animation(p) for p in st.Traverse() if p.IsA(UsdSkel.Animation))
    times = np.array(a.GetRotationsAttr().GetTimeSamples())
    t = np.array([[list(v) for v in a.GetTranslationsAttr().Get(k)] for k in times])
    r = np.array([[[q.GetReal(), *q.GetImaginary()] for q in a.GetRotationsAttr().Get(k)] for k in times])
    sc = np.array([[list(v) for v in (a.GetScalesAttr().Get(k) or [])] for k in times], float)
    if sc.size == 0:
        sc = np.ones_like(t)
    return Clip(list(a.GetJointsAttr().Get()), t, r, times, sc)


def _quat_to_m(q: np.ndarray) -> np.ndarray:
    """(..., 4) w, x, y, z -> (..., 3, 3) for row vectors (v @ M), matching Gf."""
    out = np.empty(q.shape[:-1] + (3, 3))
    for idx in np.ndindex(q.shape[:-1]):
        w, x, y, z = q[idx]
        out[idx] = np.array(Gf.Matrix3d(Gf.Rotation(Gf.Quatd(w, x, y, z))))
    return out


def _m_to_quat(m: np.ndarray) -> Gf.Quatf:
    q = Gf.Matrix3d(*[float(v) for v in m.reshape(-1)]).ExtractRotation().GetQuat()
    return Gf.Quatf(q.GetReal(), Gf.Vec3f(*q.GetImaginary()))


def _weighted(rig: Rig) -> set:
    """Joints any mesh vertex is weighted to."""
    used = set()
    for d in rig.meshes.values():
        names = list(d.get("skel:joints") or rig.joints)
        ji, jw = np.array(d["primvars:skel:jointIndices"]), np.array(d["primvars:skel:jointWeights"])
        used |= {names[i] for i in np.unique(ji[jw > 0])}
    return used


def _local(clip: Clip, j: int) -> np.ndarray:
    """(T, 4, 4) local transforms of joint j, row vectors: scale, then rotate, then translate (UsdSkel)."""
    M = np.zeros((len(clip.times), 4, 4))
    M[:, :3, :3] = clip.s[:, j, :, None] * _quat_to_m(clip.r[:, j])
    M[:, 3, :3] = clip.t[:, j]
    M[:, 3, 3] = 1
    return M


def fold_root(rig: Rig, clips: list[Clip]) -> tuple[Rig, list[Clip]]:
    """Some avatars (Delivery_Male_01) carry an extra, unweighted joint above the pelvis (the
    biped's "Bip01", scale 1). Fold it into its one child so every avatar's skeleton is rooted
    at the pelvis: the root is what carries the walk's travel (bake_clip) and the joint scale
    is uniform again. Pose and skinning are unchanged: child local = child local x root local."""
    J = rig.joints
    kids = [i for i, j in enumerate(J) if str(j).count("/") == 1]
    if len(kids) != 1 or J[0] in _weighted(rig):
        raise RuntimeError(f"root {J[0]}: {len(kids)} children or weighted; can't fold")
    c = kids[0]
    joints = [str(j).split("/", 1)[1] for j in J[1:]]
    rest = rig.rest.copy()
    rest[c] = rest[c] @ rest[0]
    meshes = {}
    for look, d in rig.meshes.items():
        d = dict(d)
        names = [str(j) for j in (d.get("skel:joints") or J)]
        kept = [k for k, j in enumerate(names) if j != J[0]]
        remap = np.zeros(len(names), int)                         # the root's slot: weight 0 everywhere
        remap[kept] = np.arange(len(kept))
        d["primvars:skel:jointIndices"] = Vt.IntArray([int(i) for i in remap[np.array(d["primvars:skel:jointIndices"])]])
        if "skel:joints" in d:
            d["skel:joints"] = Vt.TokenArray([names[k].split("/", 1)[1] for k in kept])
        meshes[look] = d
    out = []
    for clip in clips:
        if list(clip.joints) != list(J):
            raise RuntimeError("clip joints differ from the skeleton's")
        M = _local(clip, c) @ _local(clip, 0)                     # the child's local, now from the origin
        t, r, sc = clip.t.copy(), clip.r.copy(), clip.s.copy()
        t[:, c] = M[:, 3, :3]
        sc[:, c] = np.linalg.norm(M[:, :3, :3], axis=-1)
        r[:, c] = [[q.GetReal(), *q.GetImaginary()] for q in (_m_to_quat(m / n[:, None]) for m, n in zip(M[:, :3, :3], sc[:, c]))]
        out.append(Clip(joints, t[:, 1:], r[:, 1:], clip.times, sc[:, 1:]))
    return Rig(joints, rig.bind[1:], rest[1:], meshes), out


def joint_scale(rig: Rig) -> float:
    """The uniform scale the import put on the joints (Rocketbox FBX: 0.01)."""
    s = np.linalg.norm(rig.bind[:, :3, :3], axis=-1)
    if np.ptp(s) > 1e-4 * s.mean():
        raise RuntimeError(f"joint scales not uniform: {s.min()} .. {s.max()}")
    return float(s.mean())


def bake_rig(rig: Rig, s: float, shift: np.ndarray) -> Rig:
    """Scale stripped; root turned by AXIS and moved by `shift`; mesh points turned and moved."""
    G = np.eye(4)
    G[:3, :3] = AXIS
    G[3, :3] = shift
    bind = _unscale(rig.bind) @ G
    rest = rig.rest.copy()
    rest[1:, 3, :3] *= s
    rest[0] = _unscale(rest[:1])[0] @ G
    meshes = {}
    for look, d in rig.meshes.items():
        d = dict(d)
        d["points"] = Vt.Vec3fArray.FromNumpy((np.array(d["points"]) @ AXIS + shift).astype(np.float32))
        if "normals" in d:
            d["normals"] = Vt.Vec3fArray.FromNumpy((np.array(d["normals"]) @ AXIS).astype(np.float32))
        meshes[look] = d
    return Rig(rig.joints, bind, rest, meshes)


def bake_clip(clip: Clip, s: float, shift: np.ndarray, in_place: bool) -> tuple[Clip, float]:
    """Scale stripped; root turned and moved like the rig; the walk's travel removed.
    Returns the clip and the root's travel over it (metres: the stride for a cycle)."""
    if "/" in str(clip.joints[0]):
        raise RuntimeError(f"first animated joint {clip.joints[0]} is not the root")
    t = clip.t.copy()
    t[:, 1:] *= s
    rm = _quat_to_m(clip.r[:, :1])[:, 0]                       # root rotation matrices (T, 3, 3)
    rm = rm @ AXIS
    root = t[:, 0] @ AXIS + shift
    travel = root[-1] - root[0]
    stride = float(np.linalg.norm(travel[:2]))
    if in_place:                              # a cycle: travel removed, starts over the origin
        k = (clip.times - clip.times[0]) / (clip.times[-1] - clip.times[0])
        root[:, :2] -= root[0, :2] + k[:, None] * travel[:2]
    else:                                     # standing: starts over the origin, sways as recorded
        root[:, :2] -= root[0, :2]
    t[:, 0] = root
    r = clip.r.copy()
    for k in range(1, len(r)):                # q and -q are one rotation: keep neighbours in one
        flip = np.sum(r[k] * r[k - 1], axis=-1) < 0   # hemisphere so interpolation takes the short way
        r[k, flip] *= -1
    out = Clip(clip.joints, t, r, clip.times)
    out.root_m = rm
    return out, stride


# --- writing -----------------------------------------------------------------------------------

def write_skel(path: Path, rig: Rig) -> None:
    """/Person/Skel: SkelRoot with /Skeleton and one skinned Mesh per look (materials bound to
    /Person/Looks/<look>, authored in the interface)."""
    if path.exists():
        path.unlink()
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    st.SetDefaultPrim(UsdGeom.Xform.Define(st, f"/{pm.ROOT}").GetPrim())
    UsdSkel.Root.Define(st, f"/{pm.ROOT}/{pm.SKEL_ROOT}")
    sk = UsdSkel.Skeleton.Define(st, f"/{pm.ROOT}/{pm.SKEL_ROOT}/Skeleton")
    sk.CreateJointsAttr(Vt.TokenArray(rig.joints))
    sk.CreateBindTransformsAttr(Vt.Matrix4dArray([Gf.Matrix4d(*m.reshape(-1)) for m in rig.bind]))
    sk.CreateRestTransformsAttr(Vt.Matrix4dArray([Gf.Matrix4d(*m.reshape(-1)) for m in rig.rest]))
    for look, d in sorted(rig.meshes.items()):
        mesh = UsdGeom.Mesh.Define(st, f"/{pm.ROOT}/{pm.SKEL_ROOT}/{look}")
        prim = mesh.GetPrim()
        for a in MESH_ATTRS:
            if a not in d:
                continue
            if a.startswith("primvars:") and not a.endswith(":indices"):
                name = a[len("primvars:"):]
                meta = d["_interp"][a]
                pv = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
                    name, {"st": Sdf.ValueTypeNames.TexCoord2fArray, "skel:jointIndices": Sdf.ValueTypeNames.IntArray,
                           "skel:jointWeights": Sdf.ValueTypeNames.FloatArray}[name],
                    meta.get("interpolation", UsdGeom.Tokens.vertex), meta.get("elementSize", -1))
                pv.Set(d[a])
                if f"{a}:indices" in d:
                    pv.SetIndices(d[f"{a}:indices"])
            elif a.endswith(":indices"):
                continue
            elif a == "skel:joints":
                UsdSkel.BindingAPI.Apply(prim).CreateJointsAttr(d[a])
            elif a == "orientation":
                mesh.CreateOrientationAttr(d[a])
            else:
                getattr(mesh, {"points": "CreatePointsAttr", "normals": "CreateNormalsAttr",
                               "faceVertexCounts": "CreateFaceVertexCountsAttr",
                               "faceVertexIndices": "CreateFaceVertexIndicesAttr"}[a])(d[a])
        if "normals" in d:
            mesh.SetNormalsInterpolation(d["_normals_interp"])
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        pts = np.array(d["points"])
        mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, pts.min(0))), Gf.Vec3f(*map(float, pts.max(0)))]))
        b = UsdSkel.BindingAPI.Apply(prim)
        b.CreateSkeletonRel().SetTargets([sk.GetPath()])
        b.CreateGeomBindTransformAttr(Gf.Matrix4d(1))
        UsdShade.MaterialBindingAPI.Apply(prim).GetDirectBindingRel().SetTargets(
            [Sdf.Path(f"/{pm.ROOT}/Looks/{look}")])
    st.GetRootLayer().Save()


def write_clip(path: Path, clip: Clip, step_tc: float) -> float:
    """/Clip SkelAnimation, samples at 0, step_tc, ... (time codes, 60 per second). Returns
    the clip's length in time codes."""
    if path.exists():
        path.unlink()
    layer = Sdf.Layer.CreateNew(str(path))
    layer.timeCodesPerSecond = 60
    st = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)       # like every packaged asset (the brief: Z up, metres),
    UsdGeom.SetStageMetersPerUnit(st, 1.0)             # though a clip holds no geometry
    a = UsdSkel.Animation.Define(st, "/Clip")
    a.CreateJointsAttr(Vt.TokenArray(clip.joints))
    n = len(clip.joints)
    a.CreateScalesAttr(Vt.Vec3hArray([Gf.Vec3h(1, 1, 1)] * n))       # no joint scale anywhere (for this file
    # on its own; value clips carry time samples only, so the interface's /Person/Anim authors them too)
    tr, rot = a.CreateTranslationsAttr(), a.CreateRotationsAttr()
    for k in range(len(clip.times)):
        tc = k * step_tc
        tr.Set(Vt.Vec3fArray.FromNumpy(clip.t[k].astype(np.float32)), tc)
        q0 = _m_to_quat(clip.root_m[k])
        if k and Gf.Dot(q0, prev) < 0:        # same hemisphere as the last sample (see bake_clip)
            q0 = -q0
        prev = q0
        rots = [q0] + [Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z)))
                                               for w, x, y, z in clip.r[k, 1:]]
        rot.Set(Vt.QuatfArray(rots), tc)
    st.SetDefaultPrim(a.GetPrim())
    layer.Save()
    return (len(clip.times) - 1) * step_tc


def lowest_point(skel_file: Path, clip_file: Path, length_tc: float, step_tc: float) -> float:
    """Lowest skinned point over the clip (pxr UsdSkel), with the clip bound in a scratch stage."""
    st = Usd.Stage.CreateInMemory()
    st.SetTimeCodesPerSecond(60)            # = the clip's, else the reference rescales time (24 default)
    p = st.DefinePrim("/P")
    p.GetReferences().AddReference(str(skel_file))
    anim = UsdSkel.Animation.Define(st, "/A")
    anim.GetPrim().GetReferences().AddReference(str(clip_file))
    UsdSkel.BindingAPI.Apply(st.GetPrimAtPath(f"/P/{pm.SKEL_ROOT}")).CreateAnimationSourceRel().SetTargets([anim.GetPath()])
    return min(z for _, z in skinned_extremes(st, f"/P/{pm.SKEL_ROOT}", np.arange(0, length_tc + 1e-6, step_tc)))


def skinned_extremes(st: Usd.Stage, root: str, times) -> list[tuple[float, float]]:
    """(time, lowest skinned z) per time, computed by UsdSkel."""
    cache = UsdSkel.Cache()
    r = UsdSkel.Root(st.GetPrimAtPath(root))
    cache.Populate(r, Usd.PrimDefaultPredicate)
    out = []
    for t in times:
        tc = Usd.TimeCode(float(t))
        lo = np.inf
        for b in cache.ComputeSkelBindings(r, Usd.PrimDefaultPredicate):
            q = cache.GetSkelQuery(b.GetSkeleton())
            xf = q.ComputeSkinningTransforms(tc)
            for sq in b.GetSkinningTargets():
                pts = Vt.Vec3fArray(sq.GetPrim().GetAttribute("points").Get())
                sq.ComputeSkinnedPoints(xf, pts, tc)
                lo = min(lo, float(np.array(pts)[:, 2].min()))
        out.append((float(t), lo))
    return out
