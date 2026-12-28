"""Build assets/people/ (real people, Microsoft Rocketbox, MIT) from the fetched Rocketbox cache.

    ../hython-people-models.sh scripts/build/build_people.py [--only Female_Adult_01 ...]

Re-runnable: each run rewrites the avatars it builds and the manifest. Reads the git-ignored
cache assets/agents/rocketbox/ (scripts/assets/fetch_rocketbox.py); FBX through KineFX SOPs, TGA
through PIL. What an avatar is and how the library is checked lives in
neighborhood.people_models (tested Python); this script does the Houdini part:

    kinefx::fbxcharacterimport   rest geometry (metres, Y up, facing +Z), capture pose, skeleton
    kinefx::fbxanimimport        the avatar's walk clip
    kinefx::computetransform     the clip's local joint ROTATIONS on the avatar's own bone offsets
     + a wrangle                 (lengths kept: a clip recorded on one body would stretch a child)
    kinefx::jointdeform          the mesh posed at heel strike (feet furthest apart)

and writes the USD (one Mesh per material, a single "st" UV set) and the textures (1K).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import hou
import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdSkel, Vt

from neighborhood import people_models as pm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import people_skel as ps  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / pm.LIBRARY_DIR
RB = REPO / "assets" / "agents" / "rocketbox" / "Assets"
WALKS = RB / "Animations" / "all_animations_max_motextr_xy"
IDLES = RB / "Animations" / "all_animations_max_motextr_static"
# Joints, after the biped's name prefix: Rocketbox adults and the clips are "Bip01 ...", children
# "Bip02 ..." (measured); the clip is renamed to the avatar's prefix so joints pair by name.
CLIP_PREFIX = "Bip01"
FEET = ("L Foot", "R Foot")
PELVIS = "Pelvis"
TOE, FOOT = "L Toe0", "L Foot"
ROUGHNESS = 0.7                       # skin and cloth, matte; Rocketbox's specular maps are not used


def to_zup(a: np.ndarray) -> np.ndarray:
    """Houdini import frame (Y up, facing +Z) -> ours (Z up, facing +X): a cyclic axis swap."""
    return np.stack([a[:, 2], a[:, 0], a[:, 1]], axis=1)


# --- Houdini -----------------------------------------------------------------------------------

def network(avatar: pm.Avatar, clip_file: Path | None = None, tag: str = "walk") -> dict[str, hou.Node]:
    """The avatar driven by a clip (default: its walk), retargeted onto its own bones."""
    geo = hou.node("/obj").createNode("geo", f"{avatar.name}_{tag}")
    ci = geo.createNode("kinefx::fbxcharacterimport", "character")
    ci.parm("fbxfile").set(str(RB / "Avatars" / avatar.group / avatar.name / "Export" / f"{avatar.name}.fbx"))
    rest = geo.createNode("null", "rest_skeleton")
    rest.setInput(0, ci, 1)
    clip = geo.createNode("kinefx::fbxanimimport", tag)
    clip.parm("fbxfile").set(str(clip_file or WALKS / f"{pm.WALK_CLIP[avatar.sex]}.max.fbx"))
    pelvis = [n for n in rest.geometry().pointStringAttribValues("name") if n.endswith(f" {PELVIS}")]
    if len(pelvis) != 1:
        raise RuntimeError(f"{avatar.name}: no single '* {PELVIS}' joint: {pelvis}")
    prefix = pelvis[0][:-len(PELVIS) - 1]
    if prefix != CLIP_PREFIX:
        rename = geo.createNode("attribstringedit", "clip_to_avatar_names")
        rename.setInput(0, clip)
        rename.parm("primitiveattribs").set(0)
        rename.parm("pointattriblist").set("name")
        rename.parm("from0").set(f"{CLIP_PREFIX} *")
        rename.parm("to0").set(f"{prefix} *")
        clip = rename
    pelvis = pelvis[0]
    # Retarget (rotations only): each joint takes the clip's LOCAL rotation on the avatar's own
    # bone offset, so a clip recorded on one body doesn't stretch another (a child). Measured on
    # F01: the clip's local frames match the avatar's (spine 9.5 deg, head 2.9 deg apart at
    # frame 0: pose, not convention). The pelvis is the exception: in the clip its parent is an
    # extra "Bip01" root (127 deg off locally, 5.6 deg in world), so the pelvis takes the clip's
    # WORLD transform and the constrained Compute Transform keeps it while rebuilding the rest.
    # Its position is scaled by the leg-length ratio (avatar / clip actor): shorter legs take
    # shorter strides and carry the hips lower, else a child's planted feet would slide.
    # (kinefx::fktransfer was tried first: measured, it flips the legs up with either rest source.)
    rest_local = geo.createNode("kinefx::computetransform", "rest_local")
    rest_local.setInput(0, rest)
    rest_local.parm("mode").set("local")
    clip_local = geo.createNode("kinefx::computetransform", "clip_local")
    clip_local.setInput(0, clip)
    clip_local.parm("mode").set("local")
    ratio = leg_ratio(rest_local, clip_local, prefix)
    swap = geo.createNode("attribwrangle", "clip_rotations_own_offsets")
    swap.setInput(0, rest_local)
    swap.setInput(1, clip_local)
    swap.parm("snippet").set(f"""
int src = findattribval(1, "point", "name", s@name);
if (src < 0) return;
if (s@name == "{pelvis}") {{
    vector pos = point(1, "P", src);                // typed first: inside "* ratio" point() resolves to its float overload
    pos *= {ratio!r};
    matrix3 xf = point(1, "transform", src);
    v@P = pos;
    3@transform = xf;
    return;
}}
matrix own = 4@localtransform;
matrix clip = point(1, "localtransform", src);   // typed: an untyped point() picks the float overload
matrix m = matrix(matrix3(clip));
for (int k = 0; k < 3; k++) setcomp(m, getcomp(own, 3, k), 3, k);
4@localtransform = m;
""")
    fk = geo.createNode("kinefx::computetransform", "posed_skeleton")
    fk.setInput(0, swap)
    fk.parm("mode").set("world")
    fk.parm("constrainedgroup").set(f'@name="{pelvis}"')
    deform = geo.createNode("kinefx::jointdeform", "posed")
    deform.setInput(0, ci, 0)
    deform.setInput(1, rest)
    deform.setInput(2, fk)
    nrm = geo.createNode("normal", "normals")
    nrm.setInput(0, deform)
    nrm.parm("type").set(0)                          # point normals: smooth skin, no split seams
    return {"ci": ci, "clip": clip, "fk": fk, "out": nrm, "prefix": prefix, "rest": rest, "ratio": ratio}


def leg_ratio(rest_local: hou.Node, clip_local: hou.Node, prefix: str) -> float:
    """Avatar leg length / the clip actor's: thigh + shin, from the bones' local offsets (the
    calf's and the foot's), the same measure on both skeletons."""
    def leg(sop):
        g = sop.geometry()
        names = g.pointStringAttribValues("name")
        L = np.array(g.pointFloatAttribValues("localtransform")).reshape(-1, 4, 4)
        return sum(float(np.linalg.norm(L[names.index(f"{prefix} {j}")][3, :3])) for j in ("L Calf", "L Foot"))
    return leg(rest_local) / leg(clip_local)


def joints(sop: hou.Node) -> dict[str, np.ndarray]:
    g = sop.geometry()
    return {n: np.array(p) for n, p in zip(g.pointStringAttribValues("name"),
                                         np.array(g.pointFloatAttribValues("P")).reshape(-1, 3))}


def heel_strike(nodes) -> float:
    """Clip time (s) with the feet furthest apart along the walking direction (Y-up frame: z)."""
    info = nodes["clip"].geometry().attribValue("clipinfo")
    t0, t1 = info["range"]
    best, best_t = -1.0, t0
    for k in range(int(round((t1 - t0) * hou.fps())) + 1):
        t = t0 + k / hou.fps()
        hou.setTime(t)
        j = joints(nodes["fk"])
        d = abs(j[f"{nodes['prefix']} {FEET[0]}"][2] - j[f"{nodes['prefix']} {FEET[1]}"][2])
        if d > best:
            best, best_t = d, t
    return best_t


def read_mesh(sop: hou.Node):
    """(P Z-up, per-face point indices, per-corner uv, per-point N, per-face material)."""
    g = sop.geometry()
    P = to_zup(np.array(g.pointFloatAttribValues("P")).reshape(-1, 3))
    N = to_zup(np.array(g.pointFloatAttribValues("N")).reshape(-1, 3))
    uvs = np.array(g.vertexFloatAttribValues("uv")).reshape(-1, 3)[:, :2]
    mats = g.primStringAttribValues("fbx_material_name")
    faces, uv, mat, k = [], [], [], 0
    for i, p in enumerate(g.prims()):
        vs = p.vertices()
        if len(vs) >= 3:
            faces.append(np.array([v.point().number() for v in vs]))
            uv.append(uvs[k:k + len(vs)])
            mat.append(mats[i])
        k += len(vs)
    return P, faces, uv, N, mat


# --- textures ----------------------------------------------------------------------------------

def save_texture(src: Path, dest_dir: Path) -> str:
    """1K copy: PNG when the texture has real alpha (hair, lashes), else JPEG. Returns the name."""
    img = Image.open(src)
    if max(img.size) > pm.TEXTURE_SIZE:
        img = img.resize((pm.TEXTURE_SIZE, pm.TEXTURE_SIZE), Image.LANCZOS)
    dest_dir.mkdir(parents=True, exist_ok=True)
    stem = src.stem
    if img.mode == "RGBA" and np.asarray(img.getchannel("A")).min() < 250:
        img.save(dest_dir / f"{stem}.png")
        return f"{stem}.png"
    img.convert("RGB").save(dest_dir / f"{stem}.jpg", quality=90)
    return f"{stem}.jpg"


# --- USD ---------------------------------------------------------------------------------------

def look_name(mat: str) -> str:
    """f001_body -> Body, f001_head -> Head, f001_opacity -> Opacity (hair, lashes: cut-out)."""
    return mat.rsplit("_", 1)[-1].capitalize()


def write_posed(path: Path, P, faces, uv, N, mat) -> None:
    if path.exists():
        path.unlink()
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    st.SetDefaultPrim(UsdGeom.Xform.Define(st, f"/{pm.ROOT}").GetPrim())
    UsdGeom.Scope.Define(st, f"/{pm.ROOT}/Geo")
    for m in sorted(set(mat)):
        sel = [i for i, x in enumerate(mat) if x == m]
        used = np.unique(np.concatenate([faces[i] for i in sel]))
        remap = np.full(len(P), -1)
        remap[used] = np.arange(len(used))
        mesh = UsdGeom.Mesh.Define(st, f"/{pm.ROOT}/Geo/{look_name(m)}")
        pts = P[used]
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray([len(faces[i]) for i in sel]))
        # Houdini polygons wind clockwise seen from outside; USD's default orientation is right-handed
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(np.concatenate([remap[faces[i]][::-1] for i in sel]).tolist()))
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(N[used].astype(np.float32)))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        pv.Set(Vt.Vec2fArray.FromNumpy(np.concatenate([uv[i][::-1] for i in sel]).astype(np.float32)))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*pts.min(0)), Gf.Vec3f(*pts.max(0))]))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).GetDirectBindingRel().SetTargets(
            [Sdf.Path(f"/{pm.ROOT}/Looks/{look_name(m)}")])
    st.GetRootLayer().Save()


def author_look(st: Usd.Stage, path: str, color: str, cutout: bool) -> None:
    """UsdPreviewSurface: diffuse texture (relative path), matte; hair and lashes cut out by the
    texture's alpha (opacityThreshold), so no sorting of transparent layers is needed."""
    mat = UsdShade.Material.Define(st, path)
    surf = UsdShade.Shader.Define(st, f"{path}/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    reader = UsdShade.Shader.Define(st, f"{path}/St")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    tex = UsdShade.Shader.Define(st, f"{path}/Color")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f"./textures/{color}"))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
    surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(ROUGHNESS)
    if cutout:
        surf.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(tex.CreateOutput("a", Sdf.ValueTypeNames.Float))
        surf.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.5)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")


def write_interface(path: Path, looks: dict[str, tuple[str, bool]], height: float, skinned=None) -> None:
    """/Person: materials, the guide capsule collider, and a variant set "rig": posed (payload
    posed.usdc) | skinned (payload skel.usdc; /Person/Anim plays the shared walk and idle clips
    through value clips whose asset paths are relative to this file; the scene authors each
    person's clip times). skinned: None, or (joints, walk_tc) when the skinned files are built."""
    if path.exists():
        path.unlink()
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    st.SetTimeCodesPerSecond(60)
    root = UsdGeom.Xform.Define(st, f"/{pm.ROOT}").GetPrim()
    st.SetDefaultPrim(root)
    vset = root.GetVariantSets().AddVariantSet("rig")
    for v in pm.RIG_VARIANTS:
        if v == "skinned" and skinned is None:
            continue
        vset.AddVariant(v)
        vset.SetVariantSelection(v)
        with vset.GetVariantEditContext():
            if v == "posed":
                root.GetPayloads().AddPayload(f"./{pm.POSED}", f"/{pm.ROOT}")
                continue
            joints, walk_tc = skinned
            root.GetPayloads().AddPayload(f"./{pm.SKEL}", f"/{pm.ROOT}")
            anim = UsdSkel.Animation.Define(st, f"/{pm.ROOT}/{pm.ANIM}")
            anim.CreateJointsAttr(Vt.TokenArray(joints))          # constant: value clips carry only time
            anim.CreateScalesAttr(Vt.Vec3hArray([Gf.Vec3h(1, 1, 1)] * len(joints)))   # samples; without
            # scales UsdSkel can't pose the skeleton and silently shows the rest pose (measured)
            clips = Usd.ClipsAPI(anim.GetPrim())
            clips.SetClipAssetPaths([Sdf.AssetPath(f"./{pm.WALK_FILE}"), Sdf.AssetPath(f"./{pm.IDLE_FILE}")])
            clips.SetClipPrimPath("/Clip")
            clips.SetClipActive([(0.0, pm.WALK)])                 # alone: walk; a scene sets its own
            clips.SetClipTimes([(0.0, 0.0), (walk_tc, walk_tc)])
            skel_root = st.OverridePrim(f"/{pm.ROOT}/{pm.SKEL_ROOT}")
            UsdSkel.BindingAPI.Apply(skel_root).CreateAnimationSourceRel().SetTargets([anim.GetPath()])
    vset.SetVariantSelection("posed")                             # the safe default; scenes choose
    UsdGeom.Scope.Define(st, f"/{pm.ROOT}/Looks")
    for name, (color, cutout) in sorted(looks.items()):
        author_look(st, f"/{pm.ROOT}/Looks/{name}", color, cutout)
    r = pm.COLLIDER_RADIUS                           # the stand-in person's capsule, at this height
    col = UsdGeom.Capsule.Define(st, f"/{pm.ROOT}/Collider")
    col.CreateAxisAttr(UsdGeom.Tokens.z)
    col.CreateRadiusAttr(r)
    col.CreateHeightAttr(height - 2 * r)
    col.CreateExtentAttr([(-r, -r, -height / 2), (r, r, height / 2)])
    col.AddTranslateOp().Set(Gf.Vec3d(0, 0, height / 2))
    col.CreatePurposeAttr(UsdGeom.Tokens.guide)      # collides, never drawn
    UsdPhysics.CollisionAPI.Apply(col.GetPrim())
    st.GetRootLayer().Save()


GROUND_ERR: dict[str, float] = {}


def build_skinned(avatar: pm.Avatar, nodes, dest: Path) -> dict:
    """skel.usdc, walk.usdc, idle.usdc for the avatar (people_skel). Returns the manifest fields."""
    walk_layer = ps.import_layer(nodes, ps.clip_frames(nodes, 1), rest=True)
    idle_nodes = network(avatar, IDLES / f"{pm.IDLE_CLIP[avatar.sex]}.max.fbx", "idle")
    idle_layer = ps.import_layer(idle_nodes, ps.clip_frames(idle_nodes, 2), rest=False)
    idle_nodes["ci"].parent().destroy()
    rig, walk, idle = ps.read_rig(walk_layer), ps.read_clip(walk_layer), ps.read_clip(idle_layer)
    if not (list(walk.joints) == list(rig.joints) == list(idle.joints)):
        raise RuntimeError(f"{avatar.name}: skeleton and clips list joints in different orders")
    if not str(rig.joints[0]).endswith(PELVIS):                     # an extra root above the pelvis
        rig, (walk, idle) = ps.fold_root(rig, [walk, idle])
    s = ps.joint_scale(rig)
    shift = np.zeros(3)
    for _ in range(2):                                # pass 1 measures the feet, pass 2 grounds them
        ps.write_skel(dest / pm.SKEL, ps.bake_rig(rig, s, shift))
        w, stride = ps.bake_clip(walk, s, shift, in_place=True)
        walk_tc = ps.write_clip(dest / pm.WALK_FILE, w, 1.0)
        i, _ = ps.bake_clip(idle, s, shift, in_place=False)
        idle_tc = ps.write_clip(dest / pm.IDLE_FILE, i, 2.0)
        low = ps.lowest_point(dest / pm.SKEL, dest / pm.WALK_FILE, walk_tc, 1.0)
        shift = shift - np.array([0.0, 0.0, low])
    GROUND_ERR[avatar.name] = round(float(ps.lowest_point(dest / pm.SKEL, dest / pm.WALK_FILE, walk_tc, 1.0)), 4)
    return {"joints": rig.joints, "stride": round(stride, 4), "walk_tc": walk_tc, "idle_tc": idle_tc,
            "ground_error": round(low, 4)}


# --- one avatar --------------------------------------------------------------------------------

def build(avatar: pm.Avatar) -> pm.Built:
    nodes = network(avatar)
    t = heel_strike(nodes)
    hou.setTime(t)
    errs = [e for n in nodes.values() if isinstance(n, hou.Node) for e in n.errors()]
    if errs:
        raise RuntimeError(f"{avatar.name}: {errs}")
    P, faces, uv, N, mat = read_mesh(nodes["out"])
    j = {k: to_zup(v[None])[0] for k, v in joints(nodes["fk"]).items()}
    pre = nodes["prefix"]
    if not j[f"{pre} {TOE}"][0] > j[f"{pre} {FOOT}"][0]:
        raise RuntimeError(f"{avatar.name}: toes not ahead of the ankle along +X; facing is wrong")
    P = P - np.array([j[f"{pre} {PELVIS}"][0], j[f"{pre} {PELVIS}"][1], P[:, 2].min()])      # pelvis over the origin, feet on z = 0
    dest = OUT / avatar.name
    dest.mkdir(parents=True, exist_ok=True)
    looks, files = {}, []
    for m in sorted(set(mat)):
        src = RB / "Avatars" / avatar.group / avatar.name / "Textures" / f"{m}_color.tga"
        if not src.is_file():
            raise FileNotFoundError(f"{avatar.name}: no texture {src.name} for material {m}")
        name = save_texture(src, dest / "textures")
        looks[look_name(m)] = (name, look_name(m) == "Opacity")
        files.append(f"{avatar.name}/textures/{name}")
    write_posed(dest / pm.POSED, P, faces, uv, N, mat)
    height = float(P[:, 2].max())
    sk = build_skinned(avatar, nodes, dest)
    write_interface(dest / f"{avatar.name}.usda", looks, height, (sk["joints"], sk["walk_tc"]))
    files = ([f"{avatar.name}/{avatar.name}.usda", f"{avatar.name}/{pm.POSED}"] + files
             + [f"{avatar.name}/{f}" for f in (pm.SKEL, pm.WALK_FILE, pm.IDLE_FILE)])
    nodes["ci"].parent().destroy()
    return pm.Built(avatar.name, avatar.sex, avatar.child, files[0], files, int(sum(len(f) - 2 for f in faces)),
                    round(height, 4), [round(float(x), 4) for x in P.min(0)], [round(float(x), 4) for x in P.max(0)],
                    pm.WALK_CLIP[avatar.sex], round(t, 4), True, sk["stride"], sk["walk_tc"], sk["idle_tc"],
                    round(nodes["ratio"], 4))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="*", help="avatar names (default: all)")
    a = ap.parse_args(argv)
    hou.setFps(60)
    names = a.only or list(pm.AVATARS)
    OUT.mkdir(parents=True, exist_ok=True)
    built = {b.name: b for b in pm.load_manifest(OUT)}
    for name in names:
        b = build(pm.AVATARS[name])
        built[name] = b
        print(f"{name}: {b.tris} tris, {b.height:.2f} m, posed at {b.pose_clip} {b.pose_time:.3f} s; "
              f"stride {b.stride:.3f} m / {b.walk_tc:.0f} tc ({b.stride / b.walk_tc * 60:.3f} m/s), "
              f"idle {b.idle_tc / 60:.1f} s, legs x{b.leg_ratio:.3f}", flush=True)
        print(f"{name}: skinned walk lowest point after grounding {GROUND_ERR.get(name)}", flush=True)
        pm.write_manifest(OUT, [built[n] for n in sorted(built) if n in pm.AVATARS])   # after each: a crash keeps the rest
    problems = pm.check_library(OUT)
    for p in problems:
        print("PROBLEM:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
