"""Ground and yard looks for the USD: one material per surface, a semantic label and a collider
on every ground and dressing mesh (docs/PLAN.md §4.3 step 9, §4.8).

Runs on a stage that already holds the meshes Yard Layout wrote (dressing layer): each mesh
carries `zone` and `surface` primvars from the yard SOP. This module only reads those and adds:

- materials: /World/Looks/Ground/<Surface>, a UsdPreviewSurface each (flat colour and roughness
  until the CC0 textures land), bound per mesh. A binding on the mesh wins over one on /World;
- labels: the `SemanticsLabelsAPI:class` applied schema with `token[] semantics:labels:class`,
  the form NVIDIA's SimReady guide documents and Isaac Sim 6.0 reads natively. USD 24.03 (ours
  and Houdini 20.5's) has no UsdSemantics module, so the schema is applied by name; that Isaac
  reads our files this way is checked in a GPU session, not here;
- collision: UsdPhysics CollisionAPI + MeshCollisionAPI (approximation "none": the mesh as is,
  a static collider, since nothing here has a rigid body).
"""
from __future__ import annotations


import math
from dataclasses import dataclass

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from .ground import LABELS as GROUND_LABELS
from .texture_sets import RGB, TextureSet
from .yards import BOUNDARIES, FINISHES, LABELS as ZONE_LABELS, PROPS

LOOKS = "/World/Looks/Ground"
LABEL_SCHEMA = "SemanticsLabelsAPI:class"
LABEL_ATTR = "semantics:labels:class"
# Where ground and yard meshes live; everything under them with a `surface` primvar is dressed.
ROOTS = ("/World/Lots", "/World/Terrain", "/World/Roads")
# Road meshes (Streets: Road_NNN, CulDeSac_NN, Return_NN) carry zone "Road", surface "road".
ROAD_LABELS = {"Road": "road", "Marking": "road_marking"}
# Zones with no collider: road paint is a strip 5 mm above the asphalt, which cars already
# collide with; a collider on it would only add contacts.
NO_COLLIDER = ("Marking", "Gutter")    # a gutter pan lies 3 mm above the road, which collides already

# Surface → (base colour, roughness). Colours match the flat preview colours; roughness from
# typical PBR values (wet-looking surfaces are a weather concern, not set here).
SURFACE_LOOKS: dict[str, tuple[tuple[float, float, float], float]] = {
    "lawn": ((0.30, 0.50, 0.20), 0.95),
    "grass": ((0.31, 0.47, 0.21), 0.95),
    "verge_grass": ((0.45, 0.50, 0.26), 0.95),
    "asphalt": ((0.20, 0.20, 0.21), 0.90),
    "road": ((0.20, 0.20, 0.21), 0.90),
    "paint_yellow": ((0.55, 0.38, 0.05), 0.55),    # worn traffic paint, linear (Streets)
    "paint_white": ((0.60, 0.60, 0.58), 0.55),
    "gravel": ((0.55, 0.52, 0.46), 0.95),
    "concrete": ((0.72, 0.71, 0.67), 0.85),
    "granite": ((0.50, 0.50, 0.49), 0.80),
    "brick": ((0.45, 0.22, 0.16), 0.85),
    "flagstone": ((0.50, 0.48, 0.44), 0.80),
    "mulch": ((0.22, 0.13, 0.08), 1.00),
    "stone_wall": ((0.33, 0.30, 0.26), 0.90),
    "low_hedge": ((0.07, 0.20, 0.05), 0.90),
    "tall_hedge": ((0.06, 0.18, 0.05), 0.90),
    "picket_fence": ((0.85, 0.85, 0.82), 0.60),
    "privacy_fence": ((0.42, 0.30, 0.20), 0.80),
    "chain_link": ((0.45, 0.46, 0.47), 0.40),
    "pavers": ((0.52, 0.45, 0.38), 0.85),
    "bluestone": ((0.42, 0.45, 0.50), 0.80),
    "furniture_teak": ((0.45, 0.30, 0.18), 0.70),
    "furniture_iron": ((0.07, 0.07, 0.07), 0.45),
    "furniture_white": ((0.85, 0.85, 0.82), 0.50),
    "canvas_cream": ((0.88, 0.84, 0.74), 0.90),
    "canvas_green": ((0.15, 0.35, 0.22), 0.90),
    "canvas_navy": ((0.12, 0.16, 0.32), 0.90),
    "table_long": ((0.30, 0.22, 0.15), 0.70),
    "bistro_table": ((0.30, 0.22, 0.15), 0.70),
    "lounger": ((0.30, 0.22, 0.15), 0.70),
    "side_table": ((0.30, 0.22, 0.15), 0.70),
    "umbrella_pole": ((0.20, 0.20, 0.20), 0.45),
    "umbrella_canopy": ((0.88, 0.84, 0.74), 0.90),
    "water": ((0.10, 0.35, 0.45), 0.05),      # opaque at v1; how Isaac draws water is unverified (PLAN §11)
    "pool_fence": ((0.05, 0.05, 0.05), 0.40),
    "mailbox": ((0.10, 0.10, 0.11), 0.40),
    "table": ((0.30, 0.22, 0.15), 0.70),
    "chair": ((0.30, 0.22, 0.15), 0.70),
    "grill": ((0.08, 0.08, 0.09), 0.35),
    "pool_gate": ((0.80, 0.80, 0.78), 0.35),
    "iron_fence": ((0.04, 0.04, 0.04), 0.45),
    "mailbox_white": ((0.85, 0.85, 0.83), 0.40),
    "lamp_post": ((0.05, 0.05, 0.05), 0.45),
    "hoop": ((0.15, 0.15, 0.16), 0.50),
    "shed": ((0.45, 0.33, 0.22), 0.80),         # stained wood, as yards.PROPS["shed"]
    "play_set": ((0.40, 0.28, 0.17), 0.80),
}


def material_name(surface: str) -> str:
    return "".join(w.capitalize() for w in surface.split("_"))


def author_material(stage: Usd.Stage, surface: str) -> UsdShade.Material:
    color, roughness = SURFACE_LOOKS[surface]
    path = f"{LOOKS}/{material_name(surface)}"
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def texture_files(tex: TextureSet) -> tuple[str, str, str]:
    return tex.color, tex.normal, tex.rough


ROUGH_FLAT = 0.02     # a roughness map spanning less than this is treated as constant


def roughness_remap(tex: TextureSet) -> tuple[float, float]:
    """(scale, bias) taking the map's measured p2..p98 onto the set's real-world range."""
    (lo, hi), (p0, p1) = tex.roughness, tex.rough_map
    if p1 - p0 < ROUGH_FLAT:
        return 0.0, (lo + hi) / 2
    k = (hi - lo) / (p1 - p0)
    return k, lo - p0 * k


def _color_scale(tint: RGB | None) -> Gf.Vec4f:
    """The one place a tint is applied: the colour texture's constant `inputs:scale`.
    (If Isaac ignores a constant scale, pre-tinted images replace this; nothing else changes.)"""
    r, g, b = tint if tint is not None else (1.0, 1.0, 1.0)
    return Gf.Vec4f(r, g, b, 1.0)


def author_textured(stage: Usd.Stage, path: str, tex: TextureSet, set_name: str, texture_root: str,
                    stream: str, tint: RGB | None = None) -> UsdShade.Material:
    """A UsdPreviewSurface at `path` reading the set's colour (sRGB, times `tint`), OpenGL normal
    and roughness (raw, .r), repeating, on the mesh's `st` primvar. The caller owns st (metres /
    tile) and makes one material per (set, tint). Files are referenced at their repo path (so the
    Houdini viewport shows them) and recorded for export: copy_assets copies repo
    <texture_root>/<set>/<file> to scene assets/textures/<stream>/<set>/<file>, and
    localize_layers points the reference at that copy."""
    from .scene_assets import SCENE_ASSETS, record_assets, repo_ref
    repo = {f: f"{texture_root}/{set_name}/{f}" for f in texture_files(tex)}
    record_assets(stage, {f"{SCENE_ASSETS}/textures/{stream}/{set_name}/{f}": src for f, src in repo.items()})

    mat = UsdShade.Material.Define(stage, path)
    surf = UsdShade.Shader.Define(stage, f"{path}/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    surf.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    reader = UsdShade.Shader.Define(stage, f"{path}/St")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    st = reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    def texture(name, file, color_space):
        t = UsdShade.Shader.Define(stage, f"{path}/{name}")
        t.CreateIdAttr("UsdUVTexture")
        t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(repo_ref(repo[file]))
        t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(color_space)
        t.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st)
        return t

    color = texture("Color", tex.color, "sRGB")
    color.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(_color_scale(tint))
    surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        color.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    normal = texture("Normal", tex.normal, "raw")
    normal.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
    normal.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
    surf.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(
        normal.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    rough = texture("Roughness", tex.rough, "raw")
    k, c = roughness_remap(tex)
    rough.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(k, k, k, 1))
    rough.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(c, c, c, 0))
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(
        rough.CreateOutput("r", Sdf.ValueTypeNames.Float))
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    return mat


def label_for(zone: str, surface: str) -> str:
    """The semantic class of a ground or dressing mesh, from the same tables Yard Layout uses:
    a yard zone (Drive → driveway), a terrain piece (Curb → curb), or what stands on the yard
    (a boundary kind's label: wall, fence, hedge; a prop's: mailbox, furniture, grill)."""
    if zone in ZONE_LABELS:
        return ZONE_LABELS[zone]
    if zone in GROUND_LABELS:
        return GROUND_LABELS[zone]
    if zone in ROAD_LABELS:
        return ROAD_LABELS[zone]
    if surface in BOUNDARIES:
        return BOUNDARIES[surface].label
    if surface in PROPS:
        return PROPS[surface].label
    if surface in FINISHES:
        return FINISHES[surface][0]
    raise ValueError(f"no label for zone {zone!r}, surface {surface!r}")


def set_label(prim: Usd.Prim, label: str) -> None:
    prim.AddAppliedSchema(LABEL_SCHEMA)
    prim.CreateAttribute(LABEL_ATTR, Sdf.ValueTypeNames.TokenArray).Set([label])


def get_label(prim: Usd.Prim) -> list[str]:
    """The prim's class labels, if the label schema is applied. Read from the apiSchemas
    metadata: GetAppliedSchemas() leaves out schemas this USD build doesn't define."""
    listop = prim.GetMetadata("apiSchemas")
    applied = listop.ApplyOperations([]) if listop else []
    attr = prim.GetAttribute(LABEL_ATTR)
    return list(attr.Get() or []) if attr and LABEL_SCHEMA in applied else []


def _primvar(prim: Usd.Prim, name: str) -> str | None:
    pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar(name)
    if not pv:
        return None
    v = pv.Get()
    if v is None:
        return None
    if isinstance(v, str):
        return v
    a = np.asarray(v)
    if a.dtype.kind in "iuf":       # numeric arrays through numpy: no Python object per element
        vals = np.unique(a)
        return str(vals[0].item()) if len(vals) == 1 else None
    vals = sorted({str(x) for x in v})
    return vals[0] if len(vals) == 1 else None


@dataclass(frozen=True)
class Dressed:
    """A ground or dressing mesh and the per-mesh facts its look depends on, each read once:
    every read pulls a whole per-face array into Python (~200 us on a LOP stage)."""
    prim: Usd.Prim
    surface: str
    zone: str | None
    owner: str
    heading: float = 0.0     # degrees from world X of the tile rows (yards.Zone.heading); 0 = world axes


def dressed(stage: Usd.Stage) -> list[Dressed]:
    """Every ground and dressing mesh that carries a surface, in path order."""
    out = []
    for root in ROOTS:
        top = stage.GetPrimAtPath(root)
        if top:
            for p in Usd.PrimRange(top):
                if p.IsA(UsdGeom.Mesh):
                    s = _primvar(p, "surface")
                    if s:
                        out.append(Dressed(p, s, _primvar(p, "zone"), _owner(p, _primvar(p, "lot_id")),
                                           float(_primvar(p, "heading") or 0.0)))
    return sorted(out, key=lambda d: str(d.prim.GetPath()))


def _grime(prim: Usd.Prim):
    """Per-point grime (curbs.PROFILES, carried through the sweep), or None."""
    pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("grime")
    if not pv or pv.GetInterpolation() not in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
        return None
    v = pv.Get()
    return None if v is None else np.asarray(v, dtype=np.float32)


ROAD_OWNER = "Roads"


def _owner(prim: Usd.Prim, lot: str | None) -> str:
    """Who picks a mesh's texture: its lot (Lot_0001); every road mesh one owner (Roads), so the
    connected pavement has one look and no seam at joints; else its terrain group (Verge/Road_007).
    `lot` is the mesh's lot_id primvar."""
    if lot is not None and int(lot) >= 0:
        return f"Lot_{int(lot):04d}"
    if str(prim.GetPath()).startswith("/World/Roads/"):
        return ROAD_OWNER
    return str(prim.GetParent().GetPath()).removeprefix("/World/Terrain/")


def world_points(prim: Usd.Prim, xfc: UsdGeom.XformCache) -> np.ndarray:
    """World positions of a mesh's points, shape (n, 3), float64: one matrix product per mesh.
    Same maths as Gf.Matrix4d.Transform (row vectors, homogeneous divide)."""
    m = np.array(xfc.GetLocalToWorldTransform(prim))
    pts = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get() or [], dtype=np.float64).reshape(-1, 3)
    h = pts @ m[:3] + m[3]
    return h[:, :3] / h[:, 3:]


def world_xy(prim: Usd.Prim, xfc: UsdGeom.XformCache) -> np.ndarray:
    """World XY of a mesh's points, shape (n, 2) (world_points)."""
    return world_points(prim, xfc)[:, :2]


STEEP = 0.5                # a face counts as the side of an edge when its unit normal's Z is below this (over 60 degrees)
MIN_TEXTURE_SCALE = 0.4    # a side's texture may not be stretched to more than 1 / this times its size
SLIVER = 0.02              # metres: a side thinner than this (the strips of a curb's rounded nose) is too small to judge or see


@dataclass(frozen=True)
class Sides:
    """A mesh's steep faces: the sides of its edges (a verge's skirt, a curb's face)."""
    corners: np.ndarray     # (n,) face-vertex positions they own
    points: np.ndarray      # (n,) the point at each
    face: np.ndarray        # (n,) which side each belongs to, 0 .. sides - 1
    after: np.ndarray       # (n,) the next point round the face
    normals: np.ndarray     # (sides, 3) unit normals


def _sides(prim: Usd.Prim, pts: np.ndarray) -> Sides:
    mesh = UsdGeom.Mesh(prim)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], dtype=np.int64)
    idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int64)
    face = np.repeat(np.arange(len(counts)), counts)
    start = (np.cumsum(counts) - counts)[face]
    at = np.arange(len(idx))
    after = idx[start + (at - start + 1) % counts[face]]
    first = pts[idx[start]]
    normals = np.zeros((len(counts), 3))
    np.add.at(normals, face, np.cross(pts[idx] - first, pts[after] - first))
    size = np.linalg.norm(normals, axis=1)
    steep = np.abs(normals[:, 2]) < STEEP * size          # (a face without area isn't steep)
    keep = steep[face]
    return Sides(at[keep], idx[keep], (np.cumsum(steep) - 1)[face[keep]], after[keep],
                 normals[steep] / size[steep, None])


def unfolded_xy(prim: Usd.Prim, pts: np.ndarray) -> tuple[np.ndarray, str]:
    """Texture plane coordinates of a mesh (`pts`: its points in the world, metres): world XY, with
    the sides of its edges folded out flat. Seen from above a side has no width, so plain XY draws
    one line of texels down its whole height. Here each side's corners move outwards until they
    lie as far from the side's top as they do along its slope, so the texture runs over the edge
    at its own scale, whether the side is upright, leans out or is undercut.
    Returns them with their interpolation: a mesh without sides keeps its XY, one row per point
    (vertex); else one row per face corner (faceVarying), as at a corner of the outline one point
    folds out two ways."""
    xy = pts[:, :2]
    sides = _sides(prim, pts)
    if not len(sides.points):
        return xy, UsdGeom.Tokens.vertex
    # Each point hangs from the point its sides rise to most steeply; one with none is a top.
    low = np.concatenate([sides.points, sides.after])
    high = np.concatenate([sides.after, sides.points])
    way = pts[high] - pts[low]
    slope = way[:, 2] / np.linalg.norm(way, axis=1).clip(1e-12)
    up = slope > math.sqrt(1 - STEEP ** 2)                # as steep as a side
    # Going down a side by 1 is 1 / level along its slope, of which XY already shows nz / level.
    level = np.linalg.norm(sides.normals[:, :2], axis=1)
    rise = way[:, 2] * np.tile(((1 - sides.normals[:, 2]) / level)[sides.face], 2)
    order = np.lexsort((rise[up], high[up], -slope[up], low[up]))
    low, first = np.unique(low[up][order], return_index=True)
    hangs, step = np.arange(len(pts)), np.zeros(len(pts))
    hangs[low], step[low] = high[up][order][first], rise[up][order][first]
    at, fold = hangs, step.copy()
    while (hangs[at] != at).any():                        # every step climbs, so this ends at the tops
        fold += step[at]
        at = hangs[at]
    drop = fold[sides.points]
    # A side without a steep edge (a sliver, long and a few centimetres high) hangs from nothing: it
    # folds out from its own highest corner.
    steep_edges = np.bincount(np.tile(sides.face, 2)[up], minlength=len(level))
    z = pts[sides.points, 2]
    order = np.lexsort((sides.points, -z, sides.face))
    highest = order[np.unique(sides.face[order], return_index=True)[1]][sides.face]
    own = drop[highest] + (z[highest] - z) * ((1 - sides.normals[:, 2]) / level)[sides.face]
    drop = np.where(steep_edges[sides.face] > 0, drop, own)
    out = sides.normals[:, :2] / level[:, None]
    uv = xy[np.asarray(UsdGeom.Mesh(prim).GetFaceVertexIndicesAttr().Get(), dtype=np.int64)]
    uv[sides.corners] += out[sides.face] * drop[:, None]
    return uv, UsdGeom.Tokens.faceVarying


def stretched_sides(prim: Usd.Prim, pts: np.ndarray, uv_m: np.ndarray) -> int:
    """How many sides of a mesh's edges have their texture (`uv_m`, metres: per face corner)
    stretched, in some direction, to more than 1 / MIN_TEXTURE_SCALE times its size."""
    sides = _sides(prim, pts)
    n = len(sides.normals)
    if not n:
        return 0
    uv = uv_m[sides.corners]
    x = np.cross([0.0, 0.0, 1.0], sides.normals)          # the side's own plane: x level, y up its slope
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(sides.normals, x)
    p = pts[sides.points]
    flat = np.stack([(p * x[sides.face]).sum(1), (p * y[sides.face]).sum(1)], -1)

    def spread(a, b):                                     # per side: sum of (a - mean a)(b - mean b)^T
        count = np.bincount(sides.face, minlength=n)[:, None]
        a, b = (v - (np.stack([np.bincount(sides.face, v[:, k], n) for k in (0, 1)], -1) / count)[sides.face] for v in (a, b))
        return np.stack([np.stack([np.bincount(sides.face, a[:, i] * b[:, j], n) for j in (0, 1)], -1) for i in (0, 1)], -2)

    shape = spread(flat, flat)
    judged = np.linalg.eigvalsh(shape)[:, 0] > SLIVER ** 2 / 2          # its thinnest extent
    fit = spread(uv, flat)[judged] @ np.linalg.inv(shape[judged])       # least squares: texture per metre of side
    return int((np.linalg.svd(fit, compute_uv=False)[:, -1] < MIN_TEXTURE_SCALE).sum())


def tile_uv(xy: np.ndarray, heading: float) -> np.ndarray:
    """World XY in the tile frame: u along `heading` (degrees from world X), v square to it, so a
    texture's rows run along the wall a patio is laid against. Heading 0 returns `xy` unchanged."""
    if not heading:
        return xy
    a = math.radians(heading)
    c, s = math.cos(a), math.sin(a)
    return xy @ np.array([[c, -s], [s, c]])


def mtlx_material_path(variant, worn: bool = False) -> str:
    """A variant's material; `worn`: the pavement's own, with its baked wear (road_wear)."""
    return f"{LOOKS}/Mtlx_{variant.name}{'_Worn' if worn else ''}"


WORN_SURFACES = ("road",)      # surfaces whose Roads-owned meshes may carry the baked wear


def dress_ground(stage: Usd.Stage, seed: int = 0, shading: str = "minimal", road_wear=None,
                 normals: bool = True, pools=None) -> dict[str, int]:
    """Materials, labels and colliders on every ground and dressing mesh. Returns meshes per
    surface. A surface with a MaterialX material (yard_textures.SURFACE_MATERIALS) gets its
    owner's variant, with one `st` from world XY, folded out over its edges (unfolded_xy; turned to the mesh's `heading`: a patio's tile rows
    run along its house wall) and a tint; the rest a flat colour. Only
    materials actually used are authored. `shading` picks the MaterialX graph (mtlx_looks) and is
    recorded on /World, so the export check knows which nodes are allowed. `road_wear`
    (road_wear.WearMap): the pavement's own material (owner Roads, surface road) also multiplies
    in its wheel paths, cracks and patches. `normals` (LayoutParams.ground_normals): the graphs
    read their NormalGL maps too (default on, as LayoutParams); recorded on /World like `shading`.
    `pools` (mtlx_looks.Pools, LayoutParams.night_pools): every graph adds the night light pools;
    recorded on /World (POOLS_KEY), which lets the export check pass its pending node."""
    from .mtlx_looks import NORMALS_KEY, POOLS_KEY, SHADING_KEY, Layer, Wear, author_mtlx, write_st, write_tint
    from .road_wear import WEAR_HI, WEAR_LO
    from .road_cracks import CRACK_HI, CRACK_LO, SAMPLES as CRACK_SAMPLES
    world = stage.GetPrimAtPath("/World")
    if world:
        world.SetCustomDataByKey(SHADING_KEY, shading)
        world.SetCustomDataByKey(NORMALS_KEY, bool(normals))
        if pools is not None:
            world.SetCustomDataByKey(POOLS_KEY, True)
    from .yard_textures import STREAM, TEXTURE_ROOT, TEXTURE_SETS, pick_looks
    meshes = dressed(stage)
    used: dict[str, int] = {}
    for d in meshes:
        used[d.surface] = used.get(d.surface, 0) + 1
    unknown = sorted(set(used) - set(SURFACE_LOOKS))
    if unknown:
        raise ValueError(f"surfaces without a look: {unknown}")
    xfc = UsdGeom.XformCache()
    points = {d.prim.GetPath(): world_points(d.prim, xfc) for d in meshes}
    owners: dict[tuple[str, str], list[np.ndarray]] = {}
    for d in meshes:
        owners.setdefault((d.owner, d.surface), []).append(points[d.prim.GetPath()][:, :2])
    centres = {k: np.concatenate(v) for k, v in owners.items()}
    looks = pick_looks(seed, [(o, s, tuple(float(c) for c in pts.mean(axis=0)))
                              for (o, s), pts in sorted(centres.items()) if len(pts)])
    mats: dict[str, UsdShade.Material] = {}
    for d in meshes:
        prim, s = d.prim, d.surface
        look = looks.get(f"{d.owner}/{s}")
        if look is None:
            path = f"{LOOKS}/{material_name(s)}"
            if path not in mats:
                mats[path] = author_material(stage, s)
        else:
            layers = [Layer(n, TEXTURE_SETS[n]) for n in look.variant.sets]
            worn = road_wear is not None and d.owner == ROAD_OWNER and s in WORN_SURFACES
            path = mtlx_material_path(look.variant, worn)
            wear = None
            if worn:
                scale, shift = road_wear.st_transform(layers[0].tex.tile, look.offsets[0])
                tile = layers[0].tex.tile
                wear = Wear(road_wear.value, road_wear.rough, scale, shift, WEAR_LO, WEAR_HI, road_wear.crack,
                            road_wear.crack_value, road_wear.crack_rough,
                            (round(tile[0] / road_wear.crack_tile, 9), round(tile[1] / road_wear.crack_tile, 9)),
                            CRACK_LO, CRACK_HI,
                            tuple((c.size, c.angle, c.offset, c.freq, c.phase, c.strength) for c in CRACK_SAMPLES))
            if path not in mats:
                mats[path] = author_mtlx(stage, path, layers, TEXTURE_ROOT, STREAM, shading, wear, normals, pools)
            uv, interpolation = unfolded_xy(prim, points[prim.GetPath()])
            write_st(prim, layers[0].tex, tile_uv(uv, d.heading), look.offsets[0], interpolation)
            write_tint(prim, look.tint, _grime(prim))
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mats[path])
        set_label(prim, label_for(d.zone, s))
        if d.zone not in NO_COLLIDER:
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(UsdPhysics.Tokens.none)
    return used


def dress_ring_ground(prim: Usd.Prim, look, zone: str, surface: str) -> str:
    """The surroundings' mid-ring ground in the map's own material: bound by path to the
    MaterialX material dress_ground authors for `look`'s variant (one material, defined once in the
    map's layers; the binding crosses layers, so the surroundings layer opened alone has no lawn
    look), with `st` from world XY at the same texel density, `look`'s tint and the label `zone`
    gives. No collider: the surroundings carry none (PLAN §4.4: switched off for robot tests).
    Returns the material path."""
    from .mtlx_looks import write_st, write_tint
    from .yard_textures import TEXTURE_SETS
    path = mtlx_material_path(look.variant)
    UsdShade.MaterialBindingAPI.Apply(prim)
    prim.CreateRelationship(UsdShade.Tokens.materialBinding, custom=False).SetTargets([Sdf.Path(path)])
    write_st(prim, TEXTURE_SETS[look.variant.sets[0]], world_xy(prim, UsdGeom.XformCache()), look.offsets[0])
    write_tint(prim, look.tint)
    set_label(prim, label_for(zone, surface))
    return path


def _tiles(surface: str) -> dict[Sdf.Path, tuple[float, float]]:
    """The textured materials a surface may have, each with its tile in metres (empty: a flat colour)."""
    from .yard_textures import SURFACE_MATERIALS, TEXTURE_SETS
    return {Sdf.Path(mtlx_material_path(v, w)): TEXTURE_SETS[v.sets[0]].tile for v in SURFACE_MATERIALS.get(surface, ())
            for w in ((False, True) if surface in WORN_SURFACES else (False,))}


def refold_ground(stage: Usd.Stage, paths) -> int:
    """Lay the texture again on the ground meshes among `paths`, whose faces changed after
    dress_ground (mesh_faces.split_folder): a bent face's triangles tilt differently from the face,
    so coordinates folded for the face don't fit them. Same material, tile and offset, in the
    layer that holds the mesh's `st`. Returns the meshes laid."""
    paths, xfc, n = set(map(str, paths)), UsdGeom.XformCache(), 0
    for d in dressed(stage):
        st = UsdGeom.PrimvarsAPI(d.prim).GetPrimvar("st")
        if str(d.prim.GetPath()) not in paths or not st:
            continue
        mat, _ = UsdShade.MaterialBindingAPI(d.prim).ComputeBoundMaterial()
        tile = np.asarray(_tiles(d.surface)[mat.GetPath()], dtype=np.float64)
        pts = world_points(d.prim, xfc)
        idx = np.asarray(UsdGeom.Mesh(d.prim).GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        old = np.asarray(st.Get(), dtype=np.float64).reshape(-1, 2)
        if st.GetInterpolation() != UsdGeom.Tokens.faceVarying:
            old = old[idx]
        flat = np.ones(len(idx), dtype=bool)
        flat[_sides(d.prim, pts).corners] = False
        if not flat.any():
            raise ValueError(f"{d.prim.GetPath()}: no flat face to read its texture's offset from")
        offset = np.median(old[flat] - tile_uv(pts[idx[flat], :2], d.heading) / tile, axis=0)
        uv, interpolation = unfolded_xy(d.prim, pts)
        st_attr = st.GetAttr()
        with Usd.EditContext(stage, st_attr.GetPropertyStack(Usd.TimeCode.Default())[0].layer):
            st_attr.Set(Vt.Vec2fArray.FromNumpy((tile_uv(uv, d.heading) / tile + offset).astype(np.float32)))
            st.SetInterpolation(interpolation)
        n += 1
    return n


def look_problems(stage: Usd.Stage) -> list[str]:
    """Every ground and dressing mesh has its surface's material bound (one of its textures, with
    st, if it has any, not stretched down the sides of its edges), one label, and a collider (none
    on road markings)."""
    xfc = UsdGeom.XformCache()
    problems = []
    for d in dressed(stage):
        prim, path, s = d.prim, d.prim.GetPath(), d.surface
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        textured = _tiles(s)
        if not mat or mat.GetPath() not in (textured or {Sdf.Path(f"{LOOKS}/{material_name(s)}")}):
            problems.append(f"{path}: bound to {mat.GetPath() if mat else None}, surface {s}")
        elif textured and not UsdGeom.PrimvarsAPI(prim).GetPrimvar("st"):
            problems.append(f"{path}: textured but has no st")
        elif textured:
            st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
            uv = np.asarray(st.Get(), dtype=np.float64).reshape(-1, 2) * textured[mat.GetPath()]
            if st.GetInterpolation() != UsdGeom.Tokens.faceVarying:
                uv = uv[np.asarray(UsdGeom.Mesh(prim).GetFaceVertexIndicesAttr().Get(), dtype=np.int64)]
            if n := stretched_sides(prim, world_points(prim, xfc), uv):
                problems.append(f"{path}: texture stretched down {n} sides of its edges")
        want = [label_for(d.zone, s)]
        if get_label(prim) != want:
            problems.append(f"{path}: label {get_label(prim)}, expected {want}")
        collides = prim.HasAPI(UsdPhysics.CollisionAPI)
        if collides == (d.zone in NO_COLLIDER):
            problems.append(f"{path}: {'a collider' if collides else 'no collider'}")
    return problems
