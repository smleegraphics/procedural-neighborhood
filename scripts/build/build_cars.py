"""Build assets/cars/ (the real car models) from the unzipped Sketchfab downloads.

    ../hython-car-models.sh scripts/build/build_cars.py --src ../downloads/sketchfab-cars-unzipped [--only kiri10 ...]

Re-runnable: each run rewrites the models it builds and the manifest. The downloads are
untrusted data: only read (FBX through Houdini's File SOP, images through PIL), never run.
What a model is, how it is fitted and checked lives in neighborhood.car_models (tested Python);
this script does the Houdini part: reading the FBX, splitting the wheels off, decimating, and
writing the USD (one Mesh per material, a single "st" UV set) and the textures (resized to 1K).
"""
from __future__ import annotations

import argparse
import collections
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import hou
import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from neighborhood import car_models as cm
from neighborhood.vehicles import CAR_CLASSES

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / cm.LIBRARY_DIR
CORNERS = ("FL", "FR", "RL", "RR")


# --- reading -----------------------------------------------------------------------------------

@dataclass
class Faces:
    """Polygons of one FBX, Z up, metres. Per face: point indices, per-corner uv and N."""
    P: np.ndarray
    idx: list            # [np.ndarray of point numbers]
    uv: list             # [np.ndarray (n, 2)]
    N: list              # [np.ndarray (n, 3)]
    obj: list            # FBX object name
    mat: list            # material name
    piece: np.ndarray    # connected piece id

    def subset(self, sel) -> "Faces":
        sel = list(sel)
        return Faces(self.P, [self.idx[i] for i in sel], [self.uv[i] for i in sel], [self.N[i] for i in sel],
                     [self.obj[i] for i in sel], [self.mat[i] for i in sel], self.piece[sel])

    def points(self) -> np.ndarray:
        return self.P[np.unique(np.concatenate(self.idx))] if self.idx else np.zeros((0, 3))

    @property
    def tris(self) -> int:
        return int(sum(len(i) - 2 for i in self.idx))


def _to_zup(a: np.ndarray) -> np.ndarray:
    return np.stack([a[:, 0], -a[:, 2], a[:, 1]], axis=1)


def read_faces(sop: hou.Node, unit: float) -> Faces:
    g = sop.geometry()
    P = _to_zup(np.array(g.pointFloatAttribValues("P")).reshape(-1, 3)) * unit
    uvs = np.array(g.vertexFloatAttribValues("uv")).reshape(-1, 3)[:, :2]
    ns = _to_zup(np.array(g.vertexFloatAttribValues("N")).reshape(-1, 3))
    names = g.primStringAttribValues("name")
    mats = [m.rsplit("/", 1)[-1] for m in g.primStringAttribValues("shop_materialpath")]
    has_class = g.findPrimAttrib("class") is not None
    pieces = np.array(g.primIntAttribValues("class")) if has_class else np.zeros(len(names), int)
    idx, uv, N = [], [], []
    k = 0
    keep = []
    for i, p in enumerate(g.prims()):
        vs = p.vertices()
        n = len(vs)
        if n >= 3:
            idx.append(np.array([v.point().number() for v in vs]))
            uv.append(uvs[k:k + n])
            N.append(ns[k:k + n])
            keep.append(i)
        k += n
    return Faces(P, idx, uv, N, [names[i] for i in keep], [mats[i] for i in keep], pieces[keep])


def load(src: Path, source: cm.Source) -> tuple[hou.Node, Faces]:
    geo = hou.node("/obj").createNode("geo", re.sub(r"\W", "_", source.name))
    f = geo.createNode("file")
    f.parm("file").set(str(src / source.name / source.fbx))
    con = geo.createNode("connectivity")
    con.setInput(0, f)
    con.parm("connecttype").set(1)                    # primitive
    return con, read_faces(con, source.unit)


# --- wheels ------------------------------------------------------------------------------------

def is_wheel(obj: str) -> bool:
    n = obj.lower()
    return "wheel" in n and "steering" not in n and "driving" not in n


@dataclass
class Hub:
    centre: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    faces: list
    name: str


def wheel_hubs(f: Faces) -> list[Hub]:
    """Wheels: wheel-object pieces grouped by overlapping boxes (tyre + rim + nuts), wheel-sized."""
    by_piece = collections.defaultdict(list)
    for i, o in enumerate(f.obj):
        if is_wheel(o):
            by_piece[int(f.piece[i])].append(i)
    items = []
    for pid in sorted(by_piece):
        fs = by_piece[pid]
        q = f.P[np.unique(np.concatenate([f.idx[i] for i in fs]))]
        items.append((q.min(0), q.max(0), fs, f.obj[fs[0]]))
    parent = list(range(len(items)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(items)):
        for j in range(i):
            a, b = items[i], items[j]
            ca, cb = (a[0] + a[1]) / 2, (b[0] + b[1]) / 2
            if np.all(a[0] <= b[1] + 0.01) and np.all(b[0] <= a[1] + 0.01) and np.linalg.norm(ca - cb) < 0.3:
                parent[root(i)] = root(j)
    groups = collections.defaultdict(list)
    for i in range(len(items)):
        groups[root(i)].append(i)
    hubs = []
    for ids in groups.values():
        lo = np.min([items[i][0] for i in ids], 0)
        hi = np.max([items[i][1] for i in ids], 0)
        if hi[2] - lo[2] < 0.4:                           # bolts, brake bits: not a wheel
            continue
        names = sorted(items[i][3] for i in ids)
        hubs.append(Hub((lo + hi) / 2, lo, hi, sorted(sum((items[i][2] for i in ids), [])), names[0]))
    return sorted(hubs, key=lambda h: tuple(np.round(h.centre, 3)))


def corner_of(name: str) -> str | None:
    for tok in re.split(r"[_\s]", name.upper()):
        if tok in ("FL", "FR", "RL", "RR", "BL", "BR"):
            return tok
    return None


# --- materials ---------------------------------------------------------------------------------

@dataclass
class Look:
    name: str
    diffuse: str = ""                # texture file name (in the source's textures/)
    rough_tex: str = ""
    rough_from_gloss: bool = False
    metal_tex: str = ""
    color: tuple = (0.5, 0.5, 0.5)
    rough: float = 0.5
    metal: float = 0.0
    opacity: float = 1.0
    paint: str = ""                  # "" | textured | flat


FLAT = {   # Tucson: named materials without textures. name: (colour, roughness, metallic, opacity)
    "black_plastic": ((0.03, 0.03, 0.03), 0.6, 0.0, 1.0), "chrome": ((0.8, 0.8, 0.8), 0.15, 1.0, 1.0),
    "glass": ((0.05, 0.06, 0.07), 0.05, 0.0, 0.35), "metal": ((0.55, 0.55, 0.55), 0.4, 1.0, 1.0),
    "metal_dark": ((0.15, 0.15, 0.15), 0.5, 1.0, 1.0), "wheel_rubber": ((0.03, 0.03, 0.03), 0.85, 0.0, 1.0),
    "brakes": ((0.3, 0.3, 0.3), 0.5, 1.0, 1.0), "mirror_left": ((0.8, 0.8, 0.8), 0.05, 1.0, 1.0),
    "mirror_right": ((0.8, 0.8, 0.8), 0.05, 1.0, 1.0), "interior": ((0.1, 0.1, 0.1), 0.8, 0.0, 1.0),
    "panel": ((0.05, 0.05, 0.05), 0.6, 0.0, 1.0), "sits_leather": ((0.08, 0.08, 0.08), 0.6, 0.0, 1.0),
    "brakelights_red": ((0.6, 0.02, 0.02), 0.2, 0.0, 0.8), "front_lamps": ((0.9, 0.9, 0.9), 0.1, 0.0, 0.4),
    "rearlights_white": ((0.9, 0.9, 0.9), 0.1, 0.0, 0.6),
}
GLASS = ((0.04, 0.05, 0.06), 0.05, 0.0, 0.35)


def _tex(files: dict[str, str], *stems: str) -> str:
    """The texture whose lower-case stem is one of stems ('' if none)."""
    for s in stems:
        if s.lower() in files:
            return files[s.lower()]
    return ""


def look_for(source: cm.Source, model: cm.CarModel, mat: str, files: dict[str, str], part: str) -> Look:
    if source.look == "flat":
        if mat == "varnish":
            return Look(mat, color=(0.6, 0.6, 0.6), rough=0.35, paint="flat")
        c, r, m, o = FLAT.get(mat, ((0.2, 0.2, 0.2), 0.6, 0.0, 1.0))
        return Look(mat, color=c, rough=r, metal=m, opacity=o)
    if source.look == "dz":
        if mat.lower().endswith("bodymat"):
            return Look(mat, diffuse=_tex(files, "Generic_bodymat_dif"), rough=0.3, paint="textured")
        base = mat.replace("_Transperent", "")
        look = Look(mat, diffuse=_tex(files, f"{base}_Dif", f"{base}_DIF", f"{base}_dif"),
                    rough_tex=_tex(files, f"{base}_Rough"), metal_tex=_tex(files, f"{base}_Met"))
        if mat.endswith("_Transperent"):
            look.opacity, look.rough = 0.35, 0.05
        return look
    # pack
    if part == "wheel":
        w = model.wheel_texture
        return Look(f"{mat}_wheel", diffuse=_tex(files, f"{w}_Diffuse"), rough_tex=_tex(files, f"{w}_Glossiness"),
                    rough_from_gloss=True, metal_tex=_tex(files, f"{w}_Metallic"))
    if mat == "Glass":
        c, r, m, o = GLASS
        return Look(mat, color=c, rough=r, metal=m, opacity=o)
    if mat == "Optics":
        return Look(mat, diffuse=_tex(files, "lights"), rough=0.1)
    p = model.texture_prefix
    return Look(mat, diffuse=model.paint_texture, rough_tex=_tex(files, f"{p}_Glossiness"), rough_from_gloss=True,
                metal_tex=_tex(files, f"{p}_Metallic"), paint="" if model.keep_baked_paint else "textured")


# --- textures ----------------------------------------------------------------------------------

def save_texture(img: Image.Image, dest_dir: Path, stem: str) -> str:
    """Resize to TEXTURE_SIZE; JPEG unless it has real alpha. Returns the file name."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    if max(img.size) > cm.TEXTURE_SIZE:
        img = img.resize((cm.TEXTURE_SIZE, cm.TEXTURE_SIZE), Image.LANCZOS)
    alpha = img.mode in ("RGBA", "LA") and np.asarray(img.getchannel("A")).min() < 250
    if alpha:
        name = f"{stem}.png"
        img.save(dest_dir / name)
    else:
        name = f"{stem}.jpg"
        img.convert("L" if img.mode in ("L", "I", "I;16") else "RGB").save(dest_dir / name, quality=90)
    return name


class Textures:
    """Copies (resized) a source's textures into assets/cars/textures/<source>/ once each."""

    def __init__(self, src_dir: Path, source: cm.Source):
        self.src_dir = src_dir
        self.dest = OUT / cm.TEXTURES / source.name
        self.done: dict[str, str] = {}

    def get(self, file: str) -> str:
        """Library-relative path of the copy."""
        if file not in self.done:
            self.done[file] = save_texture(Image.open(self.src_dir / file), self.dest, Path(file).stem)
        return f"{cm.TEXTURES}/{self.dest.name}/{self.done[file]}"

    def put(self, stem: str, rgb: np.ndarray) -> str:
        name = save_texture(Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)), self.dest, stem)
        self.done[stem] = name
        return f"{cm.TEXTURES}/{self.dest.name}/{name}"


# --- USD writing -------------------------------------------------------------------------------

def _clean(name: str) -> str:
    n = re.sub(r"\W", "_", name)
    return n if n[:1].isalpha() else f"M_{n}"


def write_meshes(path: Path, root: str, groups: dict[str, tuple[Faces, np.ndarray, np.ndarray]]) -> None:
    """One Mesh per look under /<root>/Geo; bindings to /<root>/Looks/<look> (in the interface).
    groups: look -> (faces, points already in the class frame, the matching normal matrix)."""
    if path.exists():
        path.unlink()
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    st.SetDefaultPrim(UsdGeom.Xform.Define(st, f"/{root}").GetPrim())
    UsdGeom.Scope.Define(st, f"/{root}/Geo")
    for look in sorted(groups):
        f, P, nmat = groups[look]
        used = np.unique(np.concatenate(f.idx))
        remap = np.full(len(P), -1)
        remap[used] = np.arange(len(used))
        mesh = UsdGeom.Mesh.Define(st, f"/{root}/Geo/{_clean(look)}")
        pts = P[used]
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray([len(i) for i in f.idx]))
        # Houdini polygons wind clockwise seen from outside; USD's default orientation is right-handed
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(np.concatenate([remap[i][::-1] for i in f.idx]).tolist()))
        n = cm.apply_normals(nmat, np.concatenate([x[::-1] for x in f.N]))
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(n.astype(np.float32)))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        st_pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                         UsdGeom.Tokens.faceVarying)
        st_pv.Set(Vt.Vec2fArray.FromNumpy(np.concatenate([x[::-1] for x in f.uv]).astype(np.float32)))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*pts.min(0)), Gf.Vec3f(*pts.max(0))]))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).GetDirectBindingRel().SetTargets(
            [Sdf.Path(f"/{root}/Looks/{_clean(look)}")])
    st.GetRootLayer().Save()


def author_look(st: Usd.Stage, path: str, look: Look, tex: dict[str, str]) -> None:
    """UsdPreviewSurface; texture files as ../textures/... relative to the model folder."""
    mat = UsdShade.Material.Define(st, path)
    surf = UsdShade.Shader.Define(st, f"{path}/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    reader = None

    def texture(name, file, space):
        nonlocal reader
        if reader is None:
            reader = UsdShade.Shader.Define(st, f"{path}/St")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        t = UsdShade.Shader.Define(st, f"{path}/{name}")
        t.CreateIdAttr("UsdUVTexture")
        t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f"../{tex[file]}"))
        t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(space)
        t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
        return t

    if look.diffuse:
        c = texture("Color", look.diffuse, "sRGB")
        if look.paint == "textured":
            pv = UsdShade.Shader.Define(st, f"{path}/Paint")
            pv.CreateIdAttr("UsdPrimvarReader_float4")
            pv.CreateInput("varname", Sdf.ValueTypeNames.String).Set(cm.PAINT_PRIMVAR)
            pv.CreateInput("fallback", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.6, 0.6, 0.6, 1.0))
            c.CreateInput("scale", Sdf.ValueTypeNames.Float4).ConnectToSource(
                pv.CreateOutput("result", Sdf.ValueTypeNames.Float4))
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            c.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    elif look.paint == "flat":
        pv = UsdShade.Shader.Define(st, f"{path}/Paint")
        pv.CreateIdAttr("UsdPrimvarReader_float3")
        pv.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
        pv.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*look.color))
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            pv.CreateOutput("result", Sdf.ValueTypeNames.Float3))
    else:
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*look.color))
    if look.rough_tex:
        r = texture("Roughness", look.rough_tex, "raw")
        if look.rough_from_gloss:
            r.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 1))
            r.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(1, 1, 1, 0))
        surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(r.CreateOutput("r", Sdf.ValueTypeNames.Float))
    else:
        surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(look.rough)
    if look.metal_tex:
        m = texture("Metallic", look.metal_tex, "raw")
        surf.CreateInput("metallic", Sdf.ValueTypeNames.Float).ConnectToSource(m.CreateOutput("r", Sdf.ValueTypeNames.Float))
    else:
        surf.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(look.metal)
    if look.opacity < 1.0:
        surf.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(look.opacity)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")


def write_interface(path: Path, looks: dict[str, dict[str, Look]], tex: dict[str, str], box) -> None:
    if path.exists():
        path.unlink()
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    for root, payload in ((cm.BODY, "body.usdc"), (cm.WHEEL, "wheel.usdc")):
        prim = UsdGeom.Xform.Define(st, f"/{root}").GetPrim()
        prim.GetPayloads().AddPayload(f"./{payload}", f"/{root}")
        UsdGeom.Scope.Define(st, f"/{root}/Looks")
        for name, look in sorted(looks[root].items()):
            author_look(st, f"/{root}/Looks/{_clean(name)}", look, tex)
    st.SetDefaultPrim(st.GetPrimAtPath(f"/{cm.BODY}"))
    lo, hi = box                                 # the whole car with its wheels: collider and label box
    col = UsdGeom.Cube.Define(st, f"/{cm.BODY}/Collider")
    col.CreateSizeAttr(1.0)
    col.AddTranslateOp().Set(Gf.Vec3d(*((lo + hi) / 2)))
    col.AddScaleOp().Set(Gf.Vec3f(*(hi - lo)))
    col.CreateExtentAttr([(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)])
    col.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(col.GetPrim())
    st.GetRootLayer().Save()


# --- one model ---------------------------------------------------------------------------------

def decimate(con: hou.Node, unit: float, faces: list[int], keep: float) -> Faces:
    """The given faces (prim numbers of `con`'s geometry order) reduced to `keep` of their polys."""
    geo = con.parent()
    blast = geo.createNode("blast")
    blast.setInput(0, con)
    blast.parm("group").set(" ".join(str(i) for i in faces))
    blast.parm("grouptype").set(4)                     # primitives
    blast.parm("negate").set(1)
    tri = geo.createNode("divide")
    tri.setInput(0, blast)
    red = geo.createNode("polyreduce::2.0")
    red.setInput(0, tri)
    red.parm("percentage").set(100 * keep)
    nrm = geo.createNode("normal")                       # vertex normals again, split at hard edges
    nrm.setInput(0, red)
    nrm.parm("type").set("typevertex")
    return read_faces(nrm, unit)


def build(model: cm.CarModel, src: Path, cache: dict) -> cm.Built:
    source = cm.SOURCES[model.source]
    if source.name not in cache:
        cache[source.name] = load(src, source)
    con, allf = cache[source.name]
    c = CAR_CLASSES[model.car_class]
    hubs = wheel_hubs(allf)
    body_ids = [i for i, o in enumerate(allf.obj) if not is_wheel(o) and (model.body is None or o == model.body)]
    body = allf.subset(body_ids)
    bq = body.points()
    mid = (bq.min(0) + bq.max(0)) / 2
    lo_b, hi_b = bq.min(0), bq.max(0)
    near = [h for h in hubs if np.all(h.centre[:2] > lo_b[:2] - 0.3) and np.all(h.centre[:2] < hi_b[:2] + 0.3)]
    near = sorted(near, key=lambda h: np.linalg.norm(h.centre[:2] - mid[:2]))[:4]
    if len(near) != 4:
        raise RuntimeError(f"{model.name}: found {len(near)} wheels")
    H = np.array([h.centre for h in near])
    front = model.front
    if front == 0:                                      # from the wheel names (FL, FR / RL, RR)
        names = [corner_of(h.name) for h in near]
        fr = np.mean([h.centre for h, n in zip(near, names) if n and n[0] == "F"], 0)
        rr = np.mean([h.centre for h, n in zip(near, names) if n and n[0] in "RB"], 0)
        d = fr - rr
        front = 1 if d[np.argmax(np.abs(d[:2]))] > 0 else -1
    origin, fwd, wb, track = cm.car_frame(H, front)
    F = cm.frame_matrix(origin, fwd)
    hub_f = cm.apply(F, H)
    wheel_pts = [cm.apply(F, allf.P[np.unique(np.concatenate([allf.idx[i] for i in h.faces]))]) for h in near]
    ground = min(w[:, 2].min() for w in wheel_pts)
    F[2, 3] -= ground
    hub_f[:, 2] -= ground
    radius = float(np.mean([(w[:, 2].max() - w[:, 2].min()) / 2 for w in wheel_pts]))
    bp = cm.apply(F, bq)
    meas = cm.Measured(float(np.ptp(bp[:, 0])), float(np.ptp(bp[:, 1])), float(bp[:, 2].max()), wb, track,
                       float(hub_f[:, 2].mean()), radius)
    ft = cm.fit(meas, c)
    B = cm.body_matrix(ft) @ F

    # wheel asset: the front-left one (+X, +Y), hub at the origin, scaled to the class radius
    fl = max(range(4), key=lambda k: (hub_f[k, 0] > 0) * 10 + hub_f[k, 1])
    wheel_ids = near[fl].faces
    wheel = allf.subset(wheel_ids)
    if wheel.tris > cm.WHEEL_TRIS_MAX:
        wheel = decimate(con, source.unit, wheel_ids, cm.WHEEL_TRIS_MAX / wheel.tris * 0.95)
    T = np.eye(4)
    T[:3, 3] = -hub_f[fl]
    W = np.diag([ft.wheel_scale] * 3 + [1.0]) @ T @ F
    wq = cm.apply(W, wheel.points())
    ev, evec = np.linalg.eigh(np.cov((wq - wq.mean(0)).T))
    axis = evec[:, int(np.argmin(ev))]
    axis = axis * np.sign(axis[1] or 1.0)

    # materials (+ the pack's paint split)
    tdir = src / source.name / "textures"
    files = {p.stem.lower(): p.name for p in sorted(tdir.glob("*"))} if tdir.is_dir() else {}
    texs = Textures(tdir, source)
    looks = {cm.BODY: {}, cm.WHEEL: {}}
    body_groups, wheel_groups = collections.defaultdict(list), collections.defaultdict(list)
    paint_mode = "flat" if source.look == "flat" else "textured"
    split = None
    if source.look == "pack" and not model.keep_baked_paint:
        rgb = np.asarray(Image.open(tdir / model.paint_texture).convert("RGB"), float) / 255
        mask, _ = cm.paint_mask(rgb)
        split = (mask, rgb)
    elif model.keep_baked_paint:
        paint_mode = "baked"
    for i in range(len(body.idx)):
        look = look_for(source, model, body.mat[i], files, "body")
        key = look.name
        if split is not None and body.mat[i] == "Body":
            is_paint = cm.paint_faces(split[0], [body.uv[i]])[0]
            key = "Paint" if is_paint else "Trim"
        body_groups[key].append(i)
        if key not in looks[cm.BODY]:
            if key == "Trim":
                look = Look("Trim", diffuse=look.diffuse, rough_tex=look.rough_tex, rough_from_gloss=True,
                            metal_tex=look.metal_tex)
            elif key == "Paint":
                look.name = "Paint"
            looks[cm.BODY][key] = look
    for i in range(len(wheel.idx)):
        look = look_for(source, model, wheel.mat[i], files, "wheel")
        wheel_groups[look.name].append(i)
        looks[cm.WHEEL].setdefault(look.name, look)
    tex = {}
    for part in looks.values():
        for lk in part.values():
            for f in (lk.diffuse, lk.rough_tex, lk.metal_tex):
                if f and f not in tex:
                    tex[f] = texs.get(f)
    if split is not None and "Paint" in looks[cm.BODY]:
        stem = f"{Path(model.paint_texture).stem}_paint"
        tex[stem] = texs.put(stem, cm.neutralize(split[1], split[0]))
        looks[cm.BODY]["Paint"].diffuse = stem

    folder = OUT / model.name
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    bP = cm.apply(B, allf.P)
    write_meshes(folder / "body.usdc", cm.BODY,
                 {k: (body.subset(v), bP, B) for k, v in body_groups.items()})
    wP = cm.apply(W, wheel.P)
    write_meshes(folder / "wheel.usdc", cm.WHEEL,
                 {k: (wheel.subset(v), wP, W) for k, v in wheel_groups.items()})

    # bounds: the body and the four wheels where the car puts them
    fb = cm.apply(B, bq)
    lo, hi = fb.min(0), fb.max(0)
    wlo, whi = wq.min(0), wq.max(0)
    hubs_out = {}
    for corner in CORNERS:
        sx = 1 if corner[0] == "F" else -1
        sy = 1 if corner[1] == "L" else -1
        p = np.array([sx * c.wheelbase / 2, sy * c.track / 2, c.wheel_radius])
        flip = np.array([1, sy, 1])                      # right wheels: turned 180 about Z
        a, b = p + np.minimum(wlo * flip, whi * flip), p + np.maximum(wlo * flip, whi * flip)
        lo, hi = np.minimum(lo, a), np.maximum(hi, b)
    for k in range(4):                                  # where the model's own hubs went
        h = cm.apply(cm.body_matrix(ft), hub_f[k:k + 1])[0]
        corner = ("F" if h[0] > 0 else "R") + ("L" if h[1] > 0 else "R")
        hubs_out[corner] = [round(float(x), 4) for x in h]
    write_interface(folder / f"{model.name}.usda", looks, tex, (lo, hi))

    rel = lambda p: p.relative_to(OUT).as_posix()       # noqa: E731
    files_out = sorted({rel(folder / f"{model.name}.usda"), rel(folder / "body.usdc"), rel(folder / "wheel.usdc")}
                       | set(tex.values()))
    body_tris = sum(body.subset(v).tris for v in body_groups.values())
    return cm.Built(
        name=model.name, car_class=model.car_class, file=rel(folder / f"{model.name}.usda"), files=files_out,
        body_tris=body_tris, wheel_tris=wheel.tris,
        bounds_min=[round(float(x), 4) for x in lo], bounds_max=[round(float(x), 4) for x in hi],
        hubs=hubs_out, wheel_radius=round(float((wq[:, 2].max() - wq[:, 2].min()) / 2), 4),
        wheel_axis=[round(float(x), 4) for x in axis],
        fit={k: round(float(v), 4) for k, v in vars(ft).items()},
        proportions={k: round(float(v), 4) for k, v in cm.proportion_report(meas, ft, c).items()},
        paint=paint_mode)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="folder with each download unzipped into <zip stem>/")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args(argv)
    names = a.only or list(cm.MODELS)
    built = {b.name: b for b in cm.load_manifest(OUT)}
    cache: dict = {}
    for n in names:
        b = build(cm.MODELS[n], a.src.resolve(), cache)
        built[n] = b
        print(f"{n:15s} {b.car_class:9s} tris {b.tris:6d} (body {b.body_tris}, wheel {b.wheel_tris})  "
              f"size {np.subtract(b.bounds_max, b.bounds_min).round(2).tolist()}  {b.proportions}", flush=True)
    write_manifest = cm.write_manifest(OUT, [built[k] for k in sorted(built) if k in cm.MODELS])
    used = {f.split("/")[1] for b in built.values() for f in b.files if f.startswith(cm.TEXTURES + "/")}
    for d in sorted((OUT / cm.TEXTURES).glob("*")):
        if d.name not in used:
            shutil.rmtree(d)
    print("wrote", write_manifest)
    problems = cm.check_library(OUT)
    print("\n".join(problems) or "check_library: ok")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
