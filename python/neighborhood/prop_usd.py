"""USD for the real yard props (prop_models): writing a model's asset files, and authoring the
props of a scene as labelled, instanceable references to them (WORKSTREAMS 12e(1)).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from .prop_models import (FINISH, FINISH_GREY, FINISH_RGB, HEAD_HEIGHT, ROOT_PRIM, Model, Placed)
from .usd_looks import LABEL_ATTR, LABEL_SCHEMA

BOUNDS_DP = 4             # decimals library.json keeps of a bound (0.1 mm); rounded outward, so it holds the mesh
NOISE_DP = 7              # decimals (0.1 µm, below float32 resolution at prop sizes) a bound is snapped to first,
                          # so float noise on an exact size (a kit piece's 0.14 m) doesn't round it out a step


@dataclass
class MeshData:
    material: str
    points: np.ndarray        # (n, 3) prop frame
    tris: np.ndarray          # (m, 3)
    uv: np.ndarray | None     # (n, 2), USD convention (v up)
    normals: np.ndarray | None = None


@dataclass(frozen=True)
class MatSpec:
    color: tuple[float, float, float] = (0.5, 0.5, 0.5)
    roughness: float = 0.6
    metallic: float = 0.0
    color_tex: str | None = None    # paths relative to the model's .usda
    normal_tex: str | None = None
    rough_tex: str | None = None
    rough_channel: str = "g"        # Poly Haven arm / glTF metallicRoughness: G = roughness
    metal_tex: bool = False         # metallic from the same texture's B channel
    finish: bool = False
    glow: bool = False              # night Glow material (night_usd): base colour `color`, lit per instance
    cutout: float | None = None     # alpha cut-out threshold (colour texture alpha)


def _safe(name: str) -> str:
    s = "".join(c if c.isalnum() else "_" for c in name)
    return s if s and not s[0].isdigit() else f"M_{s}"


def _material(stage: Usd.Stage, path: str, m: MatSpec) -> UsdShade.Material:
    if m.glow:
        from .night_usd import author_glow_material
        return author_glow_material(stage, path, base=m.color, roughness=m.roughness)
    mat = UsdShade.Material.Define(stage, path)
    surf = UsdShade.Shader.Define(stage, f"{path}/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    out = surf.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(out)
    st = None
    if m.color_tex or m.normal_tex or m.rough_tex:
        st = UsdShade.Shader.Define(stage, f"{path}/St")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        st = st.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    def texture(name: str, file: str, space: str) -> UsdShade.Shader:
        t = UsdShade.Shader.Define(stage, f"{path}/{name}")
        t.CreateIdAttr("UsdUVTexture")
        t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(file))
        t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(space)
        t.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st)
        return t

    if m.color_tex:
        c = texture("Color", m.color_tex, "sRGB")
        rgb = c.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb)
        if m.finish:   # 12e(2): float4 primvar → inputs:scale
            r = UsdShade.Shader.Define(stage, f"{path}/Finish")
            r.CreateIdAttr("UsdPrimvarReader_float4")
            r.CreateInput("varname", Sdf.ValueTypeNames.String).Set(FINISH)
            g = 1.0 / FINISH_GREY
            r.CreateInput("fallback", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.5 * g, 0.5 * g, 0.5 * g, 1.0))
            c.CreateInput("scale", Sdf.ValueTypeNames.Float4).ConnectToSource(
                r.CreateOutput("result", Sdf.ValueTypeNames.Float4))
        if m.cutout is not None:
            surf.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(
                c.CreateOutput("a", Sdf.ValueTypeNames.Float))
            surf.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(m.cutout)
    elif m.finish:     # 12e(5): float3 primvar → a colour input
        r = UsdShade.Shader.Define(stage, f"{path}/Finish")
        r.CreateIdAttr("UsdPrimvarReader_float3")
        r.CreateInput("varname", Sdf.ValueTypeNames.String).Set(FINISH_RGB)
        r.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*m.color))
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            r.CreateOutput("result", Sdf.ValueTypeNames.Float3))
    else:
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*m.color))
    if m.normal_tex:
        n = texture("Normal", m.normal_tex, "raw")
        n.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
        n.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        surf.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(
            n.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    if m.rough_tex:
        t = texture("Rough", m.rough_tex, "raw")
        surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(
            t.CreateOutput(m.rough_channel, Sdf.ValueTypeNames.Float))
        if m.metal_tex:
            surf.CreateInput("metallic", Sdf.ValueTypeNames.Float).ConnectToSource(
                t.CreateOutput("b", Sdf.ValueTypeNames.Float))
        else:
            surf.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(m.metallic)
    else:
        surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(m.roughness)
        surf.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(m.metallic)
    return mat


def _stage(path: Path) -> Usd.Stage:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    return stage


def write_model(model_dir: Path, name: str, meshes: list[MeshData], mats: dict[str, MatSpec],
                kinds: tuple[str, ...], fit: str, textures: tuple[str, ...]) -> Model:
    """<model_dir>/<name>.usda (interface: /Prop, Looks, Collider; payload) and geom.usdc (meshes).
    `textures`: the texture files it uses, relative to assets/props. Returns its library row."""
    meshes = [m for m in meshes if len(m.tris)]
    pts = np.concatenate([m.points.astype(np.float32) for m in meshes]).astype(np.float64)   # as geom.usdc stores them
    lo, hi = pts.min(0), pts.max(0)
    low = pts[pts[:, 2] <= HEAD_HEIGHT]
    glo, ghi = (low.min(0), low.max(0)) if len(low) else (lo, hi)

    geom = _stage(model_dir / "geom.usdc")
    root = UsdGeom.Xform.Define(geom, f"/{ROOT_PRIM}")
    geom.SetDefaultPrim(root.GetPrim())
    names: dict[str, int] = {}
    for m in meshes:
        base = _safe(m.material)
        n = names.get(base, 0)
        names[base] = n + 1
        mesh = UsdGeom.Mesh.Define(geom, f"/{ROOT_PRIM}/{base}{'' if n == 0 else f'_{n}'}")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(m.points.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(m.tris), 3, dtype=np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(m.tris.reshape(-1).astype(np.int32)))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateExtentAttr([Gf.Vec3f(*m.points.min(0).tolist()), Gf.Vec3f(*m.points.max(0).tolist())])
        if m.normals is not None:
            mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(m.normals.astype(np.float32)))
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        if m.uv is not None:
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex) \
                .Set(Vt.Vec2fArray.FromNumpy(m.uv.astype(np.float32)))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
        mesh.GetPrim().CreateRelationship("material:binding").SetTargets(
            [Sdf.Path(f"/{ROOT_PRIM}/Looks/{_safe(m.material)}")])
    geom.Save()

    iface = _stage(model_dir / f"{name}.usda")
    root = UsdGeom.Xform.Define(iface, f"/{ROOT_PRIM}")
    iface.SetDefaultPrim(root.GetPrim())
    root.GetPrim().GetPayloads().AddPayload("./geom.usdc", f"/{ROOT_PRIM}")
    UsdGeom.Scope.Define(iface, f"/{ROOT_PRIM}/Looks")
    for mname in sorted({m.material for m in meshes}):
        _material(iface, f"/{ROOT_PRIM}/Looks/{_safe(mname)}", mats[mname])
    col = UsdGeom.Cube.Define(iface, f"/{ROOT_PRIM}/Collider")
    col.CreateSizeAttr(1.0)
    col.CreateExtentAttr([Gf.Vec3f(-0.5, -0.5, -0.5), Gf.Vec3f(0.5, 0.5, 0.5)])
    col.CreatePurposeAttr(UsdGeom.Tokens.guide)
    col.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    col.AddTranslateOp().Set(Gf.Vec3d(*((lo + hi) / 2).tolist()))
    col.AddScaleOp().Set(Gf.Vec3f(*np.maximum(hi - lo, 1e-3).tolist()))
    UsdPhysics.CollisionAPI.Apply(col.GetPrim())
    iface.Save()

    files = (f"{name}/{name}.usda", f"{name}/geom.usdc") + tuple(sorted(textures))
    return Model(name, tuple(kinds), f"{name}/{name}.usda", files, int(sum(len(m.tris) for m in meshes)),
                 _round_out(lo, np.floor), _round_out(hi, np.ceil),
                 _round_out(glo[:2], np.floor), _round_out(ghi[:2], np.ceil), fit)


def _round_out(v: np.ndarray, way) -> tuple[float, ...]:
    """A bound to BOUNDS_DP decimals, rounded away from the mesh (`np.floor` for a min, `np.ceil`
    for a max), so the library's box always contains it."""
    q = 10 ** BOUNDS_DP
    return tuple(round(float(x), BOUNDS_DP) for x in way(np.round(np.asarray(v, np.float64) * q, NOISE_DP - BOUNDS_DP)) / q)


def author_props(stage: Usd.Stage, lot_prim: str, props: list[Placed], library: str) -> list[str]:
    """Each placed prop as <lot_prim>/Dressing/<name>: an instanceable Xform (translate, rotateZ,
    scale) referencing <library>/<model file>, labelled on its root, with its finish primvars."""
    parent = f"{lot_prim}/Dressing"
    if not stage.GetPrimAtPath(parent):
        UsdGeom.Xform.Define(stage, parent)
    out = []
    for p in props:
        xf = UsdGeom.Xform.Define(stage, f"{parent}/{p.path_name}")
        prim = xf.GetPrim()
        prim.GetReferences().AddReference(f"{library}/{p.model.file}")
        prim.SetInstanceable(True)
        xf.AddTranslateOp().Set(Gf.Vec3d(*p.position))
        xf.AddRotateZOp().Set(p.yaw)
        if p.scale != (1.0, 1.0, 1.0):
            xf.AddScaleOp().Set(Gf.Vec3f(*p.scale))
        prim.AddAppliedSchema(LABEL_SCHEMA)
        prim.CreateAttribute(LABEL_ATTR, Sdf.ValueTypeNames.TokenArray).Set([p.label])
        pv = UsdGeom.PrimvarsAPI(prim)
        pv.CreatePrimvar(FINISH, Sdf.ValueTypeNames.Float4, UsdGeom.Tokens.constant) \
            .Set(Gf.Vec4f(*(c / FINISH_GREY for c in p.color), 1.0))
        pv.CreatePrimvar(FINISH_RGB, Sdf.ValueTypeNames.Color3f, UsdGeom.Tokens.constant).Set(Gf.Vec3f(*p.color))
        out.append(str(prim.GetPath()))
    return out
