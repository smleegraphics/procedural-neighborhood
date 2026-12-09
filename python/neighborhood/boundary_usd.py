"""USD for the real yard boundaries (boundary_geometry): one mesh per run at
<lot>/Dressing/<Frontage | BackBoundary | PoolFence>, materials per kind under LOOKS, a semantic
label and a triangle-mesh collider on each, as the blockout solids had.

Materials: painted or bare metal and painted wood are flat colours (the kind's, UsdPreviewSurface);
privacy boards are the raw_plank_wall photo through the shared MaterialX builder
(mtlx_looks.author_mtlx: standard_surface + a UsdPreviewSurface), each board's weathering on the
per-point `tint` primvar it reads; the stone wall uses the house stone textures as photographed;
hedges are a leaf tile baked from shrub_04 (scripts/build/build_hedge_texture.py) through the
same builder, the per-point `tint` moving its mean onto the kind's colour times each point's leaf
tone; the chain-link panel is see-through.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from .boundary_geometry import (FENCES, PANEL_VARIANTS, PLANK_TILE, build, fence_layout, panel_part, post_part,
                                rung_length)

HEDGE_TILE = 0.6                                   # metres one leaf tile covers (leaves ~3-5 cm)
HEDGE_MEAN = (0.1944, 0.2124, 0.0937)              # the bake's linear mean (Dec 6)
HEDGE_ROUGH_MAP = (0.384, 0.494)                   # its roughness map p2..p98
from .mtlx_looks import TINT, Layer, author_mtlx
from .prop_kit import Part
from .rng import sub_seed
from .texture_sets import TextureSet, luminance
from .yard_textures import STREAM, TEXTURE_ROOT
from .scene import dressing_name, prim_path
from .usd_looks import LABEL_ATTR, LABEL_SCHEMA
from .yards import BOUNDARIES, Boundary

LOOKS = "/World/Looks/Boundaries"
HEDGES = ("low_hedge", "tall_hedge")
HEDGE_PROTOTYPES = "/World/Lots/_Prototypes/Hedges"   # class prims: per kind Seg_<length mm>mm and End
PROTOTYPES = "/World/Lots/_Prototypes/Fences"   # class prims: per kind a Post and Panel_<length mm>mm[_<variant>]
HOUSE_TEX = "houses/textures"          # under the repo's assets/


@dataclass(frozen=True)
class Look:
    roughness: float
    metallic: float = 0.0
    color: tuple[float, float, float] | None = None   # fixed colour; None = the kind's
    texture: str | None = None          # a house texture set folder
    files: tuple[str, str, str] = ("", "", "")        # colour, normal, roughness file names
    tile: float = 1.0                   # metres per texture repeat
    mean: tuple[float, float, float] = (1.0, 1.0, 1.0)  # the colour map's linear mean (tint = colour / mean)
    tint: bool = True                   # tint the texture to the kind's colour (False: as photographed)
    opacity: float = 1.0
    flat: bool = True                   # faceted normals (fences, walls); hedges stay smooth
    mtlx: str | None = None             # a BOUNDARY_TEXTURES set: MaterialX (mtlx_looks)
    to_kind: bool = False               # mtlx: tint the set's mean onto the kind's colour


def _ph(name, res):
    return (f"{name}_diff_{res}.jpg", f"{name}_nor_gl_{res}.jpg", f"{name}_rough_{res}.jpg")


# CC0 sets in assets/yards/textures (ASSETS.md). raw_plank_wall measured Dec 6 (1K colour map,
# sRGB decoded): mean linear (0.385, 0.228, 0.097), roughness map p2..p98 0.686..0.769. Albedo is
# the photo's own (0.252, weathered softwood); roughness range 0.6-0.85 is my estimate for
# weathered, unfinished boards (no measured source).
BOUNDARY_TEXTURES: dict[str, TextureSet] = {
    "raw_plank_wall": TextureSet("raw_plank_wall_diff_1k.jpg", "raw_plank_wall_nor_gl_1k.jpg",
                                 "raw_plank_wall_rough_1k.jpg", (PLANK_TILE, PLANK_TILE), (0.3852, 0.2277, 0.0973),
                                 (0.60, 0.85), (0.686, 0.769), False, 0.2518),
    # Baked here (build_hedge_texture.py, Dec 6); mean and roughness percentiles as it printed them.
    # Live leaves' roughness 0.45-0.75 is my estimate (waxy to matte, no measured source). Albedo
    # is unused (to_kind sets the colour); the bake's own luminance, so gain is 1.
    "hedge_leaves": TextureSet("hedge_leaves_diff_1k.jpg", "hedge_leaves_nor_gl_1k.jpg",
                               "hedge_leaves_rough_1k.jpg", (HEDGE_TILE, HEDGE_TILE), HEDGE_MEAN,
                               (0.45, 0.75), HEDGE_ROUGH_MAP, True, luminance(HEDGE_MEAN)),
}

LOOKS_BY_KEY: dict[str, Look] = {
    "painted_wood": Look(0.6),
    "iron": Look(0.45),
    "galvanised": Look(0.4, 0.6, color=(0.55, 0.56, 0.57)),
    "chain_link": Look(0.4, 0.6, color=(0.52, 0.53, 0.54), opacity=0.35),
    # Linear means measured from the maps (Dec 6); house_materials holds the stone ones.
    "privacy_boards": Look(0.7, mtlx="raw_plank_wall"),     # boundary_geometry emits tile repeats
    "stone": Look(0.8, texture="rustic_stone_wall_02", files=_ph("rustic_stone_wall_02", "2k"), tile=1.5,
                  mean=(0.253, 0.182, 0.112), tint=False),
    "stone_cap": Look(0.8, texture="stone_wall_04", files=_ph("stone_wall_04", "2k"), tile=1.7,
                      mean=(0.176, 0.152, 0.132), tint=False),
    "hedge": Look(0.85, flat=False, mtlx="hedge_leaves", to_kind=True, tile=HEDGE_TILE),
}


def kind_tint(kind: str, look: Look) -> np.ndarray:
    """What a `to_kind` look's tint multiplies: the material shows the map times its gain, so this
    puts the set's mean on the kind's colour. 1 for every other look."""
    if not look.to_kind:
        return np.ones(3)
    t = BOUNDARY_TEXTURES[look.mtlx]
    return np.asarray(BOUNDARIES[kind].color) / (np.asarray(t.mean) * t.gain)


def material_path(kind: str, key: str) -> str:
    camel = lambda s: "".join(w.capitalize() for w in s.split("_"))   # noqa: E731
    return f"{LOOKS}/{camel(kind)}{'' if key in ('painted_wood', 'iron', 'hedge', 'stone') else camel(key)}"


def texture_files(keys) -> dict[str, str]:
    """{scene path: repo path} of the house textures these looks use (scene_assets.record_assets)."""
    out = {}
    for k in sorted(set(keys)):
        look = LOOKS_BY_KEY[k]
        if look.texture and not look.mtlx:          # author_mtlx records its own
            for f in look.files:
                src = f"{HOUSE_TEX}/{look.texture}/{f}"
                out[f"assets/{src}"] = src
    return out


def _material(stage: Usd.Stage, path: str, kind: str, look: Look, tex_ref) -> UsdShade.Material:
    if look.mtlx:
        return author_mtlx(stage, path, [Layer(look.mtlx, BOUNDARY_TEXTURES[look.mtlx])], TEXTURE_ROOT, STREAM)
    color = look.color or BOUNDARIES[kind].color
    mat = UsdShade.Material.Define(stage, path)
    surf = UsdShade.Shader.Define(stage, f"{path}/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    surf.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(look.metallic)
    if look.opacity < 1.0:
        surf.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(look.opacity)
    if look.texture:
        st = UsdShade.Shader.Define(stage, f"{path}/St")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        st_out = st.CreateOutput("result", Sdf.ValueTypeNames.Float2)

        def tex(name, file, space):
            t = UsdShade.Shader.Define(stage, f"{path}/{name}")
            t.CreateIdAttr("UsdUVTexture")
            t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(tex_ref(f"{HOUSE_TEX}/{look.texture}/{file}")))
            t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(space)
            t.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            t.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
            return t
        c = tex("Color", look.files[0], "sRGB")
        if look.tint:
            c.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
                Gf.Vec4f(*(a / m for a, m in zip(color, look.mean)), 1.0))
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            c.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
        n = tex("Normal", look.files[1], "raw")
        n.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
        n.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        surf.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(n.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
        r = tex("Rough", look.files[2], "raw")
        surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(r.CreateOutput("r", Sdf.ValueTypeNames.Float))
    else:
        surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(look.roughness)
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    return mat


def _flat_normals(pts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    n = np.cross(pts[tris[:, 1]] - pts[tris[:, 0]], pts[tris[:, 2]] - pts[tris[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return np.repeat(n, 3, axis=0)


def _write_mesh(stage: Usd.Stage, path: str, kind: str, parts: dict[str, Part], mats: dict, tex_ref) -> Usd.Prim:
    """`parts` as one Mesh at `path` (GeomSubsets when it has more than one material), with `st`,
    the per-point `tint` its MaterialX looks read, and its materials bound."""
    keys = sorted(parts)
    pts, tris, uv, tone, ranges = [], [], [], [], {}
    off, face = 0, 0
    for k in keys:
        p = parts[k]
        pts.append(p.points)
        tris.append(p.tris + off)
        look = LOOKS_BY_KEY[k]
        uv.append(p.uv / look.tile)
        tone.append(p.tints() * kind_tint(kind, look))
        ranges[k] = (face, face + len(p.tris))
        off += len(p.points)
        face += len(p.tris)
    P, T = np.concatenate(pts), np.concatenate(tris)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(T), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(T.reshape(-1).astype(np.int32)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr([Gf.Vec3f(*P.min(0).tolist()), Gf.Vec3f(*P.max(0).tolist())])
    pv = UsdGeom.PrimvarsAPI(mesh)
    pv.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex) \
        .Set(Vt.Vec2fArray.FromNumpy(np.concatenate(uv).astype(np.float32)))
    if all(LOOKS_BY_KEY[k].flat for k in keys):
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(_flat_normals(P, T).astype(np.float32)))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    if any(LOOKS_BY_KEY[k].mtlx for k in keys):
        tints = np.concatenate(tone)
        pv.CreatePrimvar(TINT, Sdf.ValueTypeNames.Color4fArray, UsdGeom.Tokens.vertex).Set(
            Vt.Vec4fArray.FromNumpy(np.column_stack([tints, np.ones(len(tints))]).astype(np.float32)))
    prim = mesh.GetPrim()
    binding = UsdShade.MaterialBindingAPI.Apply(prim)

    def mat_for(k):
        mp = material_path(kind, k)
        if mp not in mats:
            mats[mp] = _material(stage, mp, kind, LOOKS_BY_KEY[k], tex_ref)
        return mats[mp]
    if len(keys) == 1:
        binding.Bind(mat_for(keys[0]))
    else:
        for k in keys:
            a, z = ranges[k]
            sub = binding.CreateMaterialBindSubset(k, Vt.IntArray(list(range(a, z))))
            UsdShade.MaterialBindingAPI.Apply(sub.GetPrim()).Bind(mat_for(k))
    return prim


def _label(prim: Usd.Prim, kind: str) -> None:
    prim.AddAppliedSchema(LABEL_SCHEMA)
    prim.CreateAttribute(LABEL_ATTR, Sdf.ValueTypeNames.TokenArray).Set([BOUNDARIES[kind].label])


def _prototype(stage: Usd.Stage, path: str, kind: str, parts: dict[str, Part], mats: dict, tex_ref) -> str:
    """A fence prototype under the PROTOTYPES class (once per path): its Geom mesh and an
    invisible guide box collider around it, so every instance collides on its own."""
    if stage.GetPrimAtPath(path):
        return path
    UsdGeom.Xform.Define(stage, path)
    _write_mesh(stage, f"{path}/Geom", kind, parts, mats, tex_ref)
    pts = np.concatenate([p.points for p in parts.values()])
    lo, hi = pts.min(0), pts.max(0)
    col = UsdGeom.Cube.Define(stage, f"{path}/Collider")
    col.CreateSizeAttr(1.0)
    col.CreateExtentAttr([Gf.Vec3f(-0.5, -0.5, -0.5), Gf.Vec3f(0.5, 0.5, 0.5)])
    col.CreatePurposeAttr(UsdGeom.Tokens.guide)
    col.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    col.AddTranslateOp().Set(Gf.Vec3d(*((lo + hi) / 2).tolist()))
    col.AddScaleOp().Set(Gf.Vec3f(*np.maximum(hi - lo, 1e-3).tolist()))
    UsdPhysics.CollisionAPI.Apply(col.GetPrim())
    return path


def _instance(stage: Usd.Stage, path: str, proto: str, kind: str, xy, yaw: float, stretch: float = 1.0) -> None:
    xf = UsdGeom.Xform.Define(stage, path)
    prim = xf.GetPrim()
    prim.GetReferences().AddInternalReference(Sdf.Path(proto))
    prim.SetInstanceable(True)
    xf.AddTranslateOp().Set(Gf.Vec3d(xy[0], xy[1], 0.0))
    xf.AddRotateZOp().Set(float(yaw))
    if abs(stretch - 1.0) > 1e-9:
        xf.AddScaleOp().Set(Gf.Vec3f(float(stretch), 1.0, 1.0))
    _label(prim, kind)


def _camel(s: str) -> str:
    return "".join(w.capitalize() for w in s.split("_"))


def _author_fence(stage: Usd.Stage, path: str, b: Boundary, seed: int, mats: dict, tex_ref) -> None:
    """A fence run as an Xform of instances: Post_NNN and Panel_NNN, each an instanceable
    reference to a shared prototype, labelled on its own root."""
    UsdGeom.Xform.Define(stage, path)
    if not stage.GetPrimAtPath(PROTOTYPES):
        stage.CreateClassPrim(PROTOTYPES)
    base = f"{PROTOTYPES}/{_camel(b.kind)}"
    post = _prototype(stage, f"{base}/Post", b.kind, post_part(b.kind), mats, tex_ref)
    npost = npanel = 0
    for line in b.lines:
        posts, panels = fence_layout(line, b.kind, seed)
        for q in posts:
            _instance(stage, f"{path}/Post_{npost:03d}", post, b.kind, q.xy, q.yaw)
            npost += 1
        for q in panels:
            mm = round(rung_length(q.rung) * 1000)          # named by length: valid at any rung
            name = f"Panel_{mm:04d}mm" + (f"_{q.variant}" if PANEL_VARIANTS.get(b.kind, 1) > 1 else "")
            proto = _prototype(stage, f"{base}/{name}", b.kind, panel_part(b.kind, q.rung, q.variant), mats, tex_ref)
            _instance(stage, f"{path}/Panel_{npanel:03d}", proto, b.kind, q.xy, q.yaw, q.stretch)
            npanel += 1


def _sprig_prototype(stage: Usd.Stage, path: str, kind: str, make, mats: dict, tex_ref) -> str:
    """A hedge sprig prototype: render-purpose, double-sided leaf geometry, no collider (the
    hedge's body collides). `make()` builds its Part, called only the first time (a segment is
    tens of thousands of triangles; a run instances it many times)."""
    if not stage.GetPrimAtPath(path):
        UsdGeom.Xform.Define(stage, path)
        geom = _write_mesh(stage, f"{path}/Geom", kind, {"hedge": make()}, mats, tex_ref)
        UsdGeom.Mesh(geom).CreateDoubleSidedAttr(True)
        UsdGeom.Imageable(geom).CreatePurposeAttr(UsdGeom.Tokens.render)
    return path


def _author_hedge(stage: Usd.Stage, path: str, b: Boundary, seed: int, mats: dict, tex_ref) -> None:
    """A hedge run (PLAN: clipped boxwood or privet): an Xform holding
    - Body: the swept body inset and darkened (render purpose), the collider;
    - Proxy: the smooth swept hedge (proxy purpose), what Houdini GL draws, cheap;
    - Seg_NNN, End_NNN: instanceable references to leaf-shell prototypes (hedge_sprigs), render purpose.
    Every piece carries the label."""
    from .hedge_sprigs import body, end_cap, layout, segment
    UsdGeom.Xform.Define(stage, path)
    run_body = body(b.lines[0], b.kind, seed)
    proxy = build(Boundary(b.name, b.kind, b.lines[:1]), seed)["hedge"]
    for line in b.lines[1:]:
        run_body = run_body + body(line, b.kind, seed)
        proxy = proxy + build(Boundary(b.name, b.kind, [line]), seed)["hedge"]
    bp = _write_mesh(stage, f"{path}/Body", b.kind, {"hedge": run_body}, mats, tex_ref)
    UsdGeom.Imageable(bp).CreatePurposeAttr(UsdGeom.Tokens.render)
    UsdPhysics.CollisionAPI.Apply(bp)
    UsdPhysics.MeshCollisionAPI.Apply(bp).CreateApproximationAttr(UsdPhysics.Tokens.none)
    _label(bp, b.kind)
    pp = _write_mesh(stage, f"{path}/Proxy", b.kind, {"hedge": proxy}, mats, tex_ref)
    UsdGeom.Imageable(pp).CreatePurposeAttr(UsdGeom.Tokens.proxy)
    _label(pp, b.kind)
    if not stage.GetPrimAtPath(HEDGE_PROTOTYPES):
        stage.CreateClassPrim(HEDGE_PROTOTYPES)
    base = f"{HEDGE_PROTOTYPES}/{_camel(b.kind)}"
    end = _sprig_prototype(stage, f"{base}/End", b.kind, lambda: end_cap(b.kind), mats, tex_ref)
    nseg = nend = 0
    for line in b.lines:
        segs, caps = layout(line, seed + nseg)
        for q in segs:
            proto = _sprig_prototype(stage, f"{base}/Seg_{round(q.length * 1000):04d}mm_{q.variant}", b.kind,
                                     lambda q=q: segment(b.kind, q.length, q.variant), mats, tex_ref)
            _instance(stage, f"{path}/Seg_{nseg:03d}", proto, b.kind, q.xy, q.yaw)
            nseg += 1
        for xy, yaw in caps:
            _instance(stage, f"{path}/End_{nend:03d}", end, b.kind, xy, yaw)
            nend += 1


def author_boundary(stage: Usd.Stage, lot: int, b: Boundary, seed: int, mats: dict, tex_ref) -> str:
    """One run at the lot's Dressing/<name>: a fence as instances (_author_fence); a wall or hedge
    as one Mesh, labelled, with a triangle-mesh collider."""
    s = sub_seed(seed, f"boundary/{lot}/{b.name}") % (2 ** 31)
    path = prim_path(dressing_name(lot, b.name))
    parent = path.rsplit("/", 1)[0]
    if not stage.GetPrimAtPath(parent):
        UsdGeom.Xform.Define(stage, parent)
    if b.kind in FENCES:
        _author_fence(stage, path, b, s, mats, tex_ref)
        return path
    if b.kind in HEDGES:
        _author_hedge(stage, path, b, s, mats, tex_ref)
        return path
    prim = _write_mesh(stage, path, b.kind, build(b, s), mats, tex_ref)
    _label(prim, b.kind)
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(UsdPhysics.Tokens.none)
    return path
