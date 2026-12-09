"""Grow the tree library with the SideFX Labs tree tools and save it as USD (needs Labs;
scenes don't). Species, ranges, budgets and the manifest live in neighborhood.tree_library.

    hython -m neighborhood_houdini.tree_library -o out/trees --textures out/textures_src [--species Oak]

Per (species, variant): Labs controller → trunk → branches → branches (→ twigs) → leaves,
with the variant's parameters (variant_parms) and its own seeds; bark reduced to BARK_TRIS
with PolyReduce; leaves solid triangles traced from the atlas (trace_pieces). Written as <Species>_v<n>.usdc: /Tree
(defaultPrim, kind component) with /Tree/Render/Bark and /Tree/Render/Leaves meshes and
UsdPreviewSurface materials (textured when the species names textures, else flat). Z-up,
metres. Textures are copied into <out>/textures/ and referenced relatively.

Then each file gets its viewport stand-in (add_proxy; layout in neighborhood.tree_library):
leaf points → VDB from Particles → VDB Reshape (close) → VDB Smooth → Convert VDB (polygons)
→ PolyReduce to PROXY_CROWN_TRIS → Normal → Attribute Transfer (Cd from the leaf points).
Leaf colour per point = the leaf texture at the leaf's UV (linear) × the species' calibration
(leaf_scale) × the mean leaf-tint variety, so the stand-in reads like the tree at an average
tint. Trunk: 8 sides, ground to half height, bark colour. Stand-ins alone, without regrowing:

    hython -m neighborhood_houdini.tree_library -o assets/trees --proxies
"""
from __future__ import annotations

import argparse
import dataclasses
import shutil
import time
from pathlib import Path

import hou
import numpy as np
from PIL import Image
from pxr import Gf, Kind, Sdf, Usd, UsdGeom, UsdShade, Vt

from neighborhood.rng import sub_seed
from neighborhood.trees import MEAN_TINT
from neighborhood.tree_library import (BARK_TRIS, trunk_dbh, LEAF_TINT, LOWPOLY, PROXY, PROXY_CROWN_TRIS, PROXY_SOURCE, RENDER, SPECIES,
                                       TEXTURES, LeafAtlas, Prototype, Ramp, Species, check_library, crown_reach, proxy_source,
                                       DENSITY_DEFAULT, Density, coverage,
                                       alpha_mask, atlas_mean, file_bounds, file_name, leaf_scale, load_manifest, trace_pieces, variant_parms,
                                       write_manifest)

SEED_RANGE = 10000           # Labs "Randomize" parameters take small integers
BARK_TILE = (1.0, 4.0)       # bark texture repeats along the branch (Labs UVs run 0-1 around and along)
LEAF_RADIUS = 0.45           # stand-in: metres, each leaf point's sphere; the hull closes the gaps between them
VOXELS_PER_HEIGHT = 70       # stand-in: VDB voxel = height / this (at least MIN_VOXEL)
MIN_VOXEL = 0.12
TRUNK_SIDES = 8
TRUNK_TOP = 0.5              # share of the height the stand-in's trunk reaches (the crown hides the rest)
PROXY_ROUGHNESS = 0.85


def _find(textures: Path, name: str) -> Path:
    """A texture by file name anywhere under the source folder (sources keep per-asset folders)."""
    hits = sorted(textures.rglob(name))
    if not hits:
        raise SystemExit(f"texture {name} not found under {textures}")
    return hits[0]


def _set(node: hou.Node, values: dict[str, float | Ramp]) -> None:
    for name, value in values.items():
        parm = node.parm(name)
        if parm is None:
            raise SystemExit(f"{node.type().name()} has no parameter {name!r}")
        if isinstance(value, Ramp):
            value = hou.Ramp((hou.rampBasis.Linear,) * len(value.keys),
                             [k for k, _ in value.keys], [v for _, v in value.keys])
        parm.set(value)


def leaf_shapes(atlas: LeafAtlas, textures: Path) -> list[list[tuple[float, ...]]]:
    """The atlas's traced pieces as Labs leaf shapes: per piece, its triangles' corners as
    (x, z, u, v), stem at the origin, 1 unit long (Piece.leaf_xz)."""
    img = Image.open(_find(textures, atlas.alpha))
    full = 65535.0 if img.mode.startswith("I") else 255.0          # 16-bit PNGs open as mode I / I;16
    mask = alpha_mask(np.asarray(img), full)
    colour = np.asarray(Image.open(_find(textures, atlas.colour)).convert("RGB").resize(img.size))
    measured = atlas_mean(colour, mask, atlas)
    if not np.allclose(measured, atlas.mean, atol=0.002):        # leaf_scale divides by the stored mean
        raise SystemExit(f"{atlas.colour}: mean {measured}, but LeafAtlas.mean says {atlas.mean}: update it")
    shapes = []
    for p in trace_pieces(mask, atlas):
        corners = p.triangles.reshape(-1, 2)
        xz, uv = p.leaf_xz(corners), p.uv(corners)
        shapes.append([tuple(round(float(c), 6) for c in (*a, *b)) for a, b in zip(xz, uv)])
    return shapes


def leaf_geometry(geo: hou.Geometry, shapes: list[list[tuple[float, ...]]]) -> None:
    """Traced pieces as solid triangles for the Labs leaf generator: XZ plane, stem at the
    origin, 1 unit long; vertex `uv` into the atlas; point `variant` = piece. Corners shared
    within a piece become one point. Called from the Python SOP grow() makes."""
    uv = geo.addAttrib(hou.attribType.Vertex, "uv", (0.0, 0.0, 0.0))
    var = geo.addAttrib(hou.attribType.Point, "variant", 0)
    for k, corners in enumerate(shapes):
        points = {}
        for i in range(0, len(corners), 3):
            poly = geo.createPolygon()
            for x, z, u, v in corners[i:i + 3]:
                p = points.get((x, z))
                if p is None:
                    p = points[(x, z)] = geo.createPoint()
                    p.setPosition((x, 0.0, z))
                    p.setAttribValue(var, k)
                poly.addVertex(p).setAttribValue(uv, (u, v, 0.0))


def grow(parent: hou.Node, s: Species, variant: int, seed: int, textures: Path,
         density: Density = Density()) -> tuple[hou.Geometry, hou.Geometry, float]:
    """Bark (reduced), leaves and the trunk's diameter at breast height (from the trunk's
    skeleton) for one tree, Houdini Y-up, as full as `density` asks."""
    parms = variant_parms(s, variant)
    c = parent.createNode("labs::tree_controller::1.0")
    tr = parent.createNode("labs::tree_trunk_generator::1.0"); tr.setInput(1, c)
    nodes, last = [(tr, "trunk")], tr
    for role in ("branch1", "branch2", "twig"):
        if role == "twig" and "twig" not in s.labs:
            continue
        b = parent.createNode("labs::tree_branch_generator::1.1"); b.setInput(0, last, 0); b.setInput(1, last, 1)
        _set(b, {"tag": role})                                             # curve groups leaves can target
        nodes.append((b, role)); last = b
    if s.leaf_atlas:
        shape = parent.createNode("python", "leaf_shapes")
        shape.parm("python").set("from neighborhood_houdini.tree_library import leaf_geometry\n"
                                 f"leaf_geometry(hou.pwd().geometry(), {leaf_shapes(s.leaf_atlas, textures)!r})\n")
    else:
        shape = parent.createNode("labs::tree_simple_leaf::1.0")
    lg = parent.createNode("labs::tree_leaf_generator::1.0")
    lg.setInput(0, last, 0); lg.setInput(1, last, 1); lg.setInput(2, shape)
    nodes.append((lg, "leaves"))
    for k, (node, role) in enumerate(nodes):
        _set(node, {"seed": seed + k} | parms.get(role, {}))             # each node its own seed
    _set(lg, {"pack": 0} | ({"use_variant": 1} if s.leaf_atlas else {}) | ({"branch_group": s.leaf_on} if s.leaf_on else {}))
    # More leaves = closer leaf nodes. Leaves per node has no effect on twig-borne leaves
    # (Dec 5: 3-8 and 6-16 per node both give 129,990 tris on Oak v0); tris scale with
    # 1 / node distance (130k at 2.5 cm, 250k at 1.25 cm).
    _set(lg, {"lat_length": lg.parm("lat_length").eval() * density.leaf_scale,
              "num_lat": s.leaf_spacing / density.leaves})
    bark = parent.createNode("blast"); bark.setInput(0, lg); bark.parm("group").set("leaf")
    # PolyReduce's target counts polygons, so triangulate first: then it counts triangles for
    # every species (a small shrub's bark is mostly quads that PolyReduce would otherwise keep).
    tri = parent.createNode("divide"); tri.setInput(0, bark)                # defaults: convex, triangles
    red = parent.createNode("polyreduce::2.0"); red.setInput(0, tri)
    red.parm("target").set(2); red.parm("finalcount").set(BARK_TRIS)     # 2 = polygon count
    leaves = parent.createNode("blast"); leaves.setInput(0, lg); leaves.parm("group").set("leaf"); leaves.parm("negate").set(1)
    for n in (red, leaves):
        n.cook(force=True)
        if n.errors():
            raise SystemExit(f"{s.name} v{variant}: {n.path()}: {n.errors()}")
    skeleton = tr.geometry(1)                                          # the trunk's curve, with point `radius`
    heights = np.array(skeleton.pointFloatAttribValues("P")).reshape(-1, 3)[:, 1]   # Houdini Y-up
    dbh = trunk_dbh(heights, skeleton.pointFloatAttribValues("radius"))
    return red.geometry(), leaves.geometry(), round(dbh, 3)


def _mesh(stage: Usd.Stage, path: str, geo: hou.Geometry) -> tuple[UsdGeom.Mesh, int]:
    """Houdini Y-up → Z-up ((x, y, z) → (x, -z, y), a proper rotation); Houdini's clockwise
    winding reversed for USD's rightHanded default. Vertex `uv` → faceVarying `st`."""
    uv = geo.findVertexAttrib("uv")
    index, counts, st = [], [], []
    for prim in geo.prims():
        vs = prim.vertices()
        counts.append(len(vs))
        for v in reversed(vs):
            index.append(v.point().number())
            if uv is not None:
                t = v.attribValue(uv)
                st.append(Gf.Vec2f(t[0], t[1]))
    pts = [Gf.Vec3f(p[0], -p[2], p[1]) for p in (pt.position() for pt in geo.points())]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray(pts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(index))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    if uv is not None:
        # One value per point when every corner at a point agrees (leaves): a third of the
        # size of one per corner. Otherwise (bark seams) one per corner.
        per_point = [None] * len(pts)
        for i, t in zip(index, st):
            if per_point[i] is None:
                per_point[i] = t
            elif per_point[i] != t:
                per_point = None
                break
        if per_point is not None and None not in per_point:
            values, interp = per_point, UsdGeom.Tokens.vertex
        else:
            values, interp = st, UsdGeom.Tokens.faceVarying
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, interp).Set(Vt.Vec2fArray(values))
    return mesh, sum(n - 2 for n in counts)


def _material(stage: Usd.Stage, path: str, rgb, texture: str = "", tile=(1.0, 1.0), tint: str = "",
              fallback=(1.0, 1.0, 1.0)) -> UsdShade.Material:
    """UsdPreviewSurface: a flat colour, or an sRGB colour map read through primvar `st`,
    optionally multiplied by the float4 primvar `tint` (`fallback` where a tree has none)."""
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    colour = sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    if not texture:
        colour.Set(Gf.Vec3f(*rgb))
    else:
        reader = UsdShade.Shader.Define(stage, f"{path}/ST")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        src = reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        if tuple(tile) != (1.0, 1.0):
            xf = UsdShade.Shader.Define(stage, f"{path}/Tile")
            xf.CreateIdAttr("UsdTransform2d")
            xf.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(src)
            xf.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*tile))
            src = xf.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        tex = UsdShade.Shader.Define(stage, f"{path}/Colour")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./{TEXTURES}/{texture}")
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        for wrap in ("wrapS", "wrapT"):
            tex.CreateInput(wrap, Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(src)
        if tint:
            # Per-tree tint: the texture's scale, read from a float4 primvar on the tree's root
            # (white when absent). Isaac probe: works, but only as float4 (float3 renders black).
            rd = UsdShade.Shader.Define(stage, f"{path}/Tint")
            rd.CreateIdAttr("UsdPrimvarReader_float4")
            rd.CreateInput("varname", Sdf.ValueTypeNames.String).Set(tint)
            rd.CreateInput("fallback", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*fallback, 1))
            tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).ConnectToSource(
                rd.CreateOutput("result", Sdf.ValueTypeNames.Float4))
        colour.ConnectToSource(tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def write_tree(path: Path, s: Species, bark: hou.Geometry, leaves: hou.Geometry) -> tuple[float, float, int, int]:
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Tree")
    stage.SetDefaultPrim(root.GetPrim())
    Usd.ModelAPI(root.GetPrim()).SetKind(Kind.Tokens.component)
    UsdGeom.Xform.Define(stage, RENDER).CreatePurposeAttr(UsdGeom.Tokens.render)
    bm, bark_tris = _mesh(stage, f"{RENDER}/Bark", bark)
    lm, leaf_tris = _mesh(stage, f"{RENDER}/Leaves", leaves)
    lm.CreateDoubleSidedAttr(True)              # leaves are seen from both sides
    UsdShade.MaterialBindingAPI.Apply(bm.GetPrim()).Bind(
        _material(stage, "/Tree/Looks/Bark", s.bark_rgb, s.bark_texture, BARK_TILE))
    UsdShade.MaterialBindingAPI.Apply(lm.GetPrim()).Bind(
        _material(stage, "/Tree/Looks/Leaf", s.leaf_rgb, s.leaf_atlas.colour if s.leaf_atlas else "", tint=LEAF_TINT,
                  fallback=leaf_scale(s)))
    stage.GetRootLayer().Save()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    tree = cache.ComputeWorldBound(root.GetPrim()).ComputeAlignedRange()
    crown = cache.ComputeWorldBound(lm.GetPrim()).ComputeAlignedRange()
    size = crown.GetSize()
    return tree.GetMax()[2], max(size[0], size[1]), bark_tris, leaf_tris


def _leaf_tris(geo: hou.Geometry) -> np.ndarray:
    """Leaf triangles (fan-split polygons), Z-up metres, as a (T, 3, 3) array."""
    pts = np.array(geo.pointFloatAttribValues("P")).reshape(-1, 3)[:, [0, 2, 1]] * (1, -1, 1)
    idx = []
    for prim in geo.prims():
        f = [v.point().number() for v in prim.vertices()]
        idx.extend((f[0], f[i], f[i + 1]) for i in range(1, len(f) - 1))
    return pts[np.array(idx)]


# --- the viewport stand-in -------------------------------------------------------------------

def _linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _points_and_st(stage: Usd.Stage, path: str) -> tuple[np.ndarray, np.ndarray | None]:
    """A mesh's points and its st values as authored (leaves: one per point; bark: one per corner)."""
    m = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    pts = np.array(m.GetPointsAttr().Get(), dtype=np.float64)
    st = UsdGeom.PrimvarsAPI(m.GetPrim()).GetPrimvar("st").Get()
    return pts, (np.array(st, dtype=np.float64) if st is not None else None)


def _texture_colour(stage: Usd.Stage, material: str, st: np.ndarray | None) -> np.ndarray | None:
    """Linear colour of a material's texture at each UV, or None if it has no texture."""
    prim = stage.GetPrimAtPath(f"/Tree/Looks/{material}/Colour")
    if not prim or st is None:
        return None
    im = np.asarray(Image.open(UsdShade.Shader(prim).GetInput("file").Get().resolvedPath).convert("RGB"),
                    dtype=np.float64) / 255.0
    h, w, _ = im.shape
    u, v = np.mod(st[:, 0], 1.0), np.mod(st[:, 1], 1.0)
    return _linear(im[((1 - v) * (h - 1)).astype(int), (u * (w - 1)).astype(int)])


def _flat_colour(stage: Usd.Stage, material: str) -> np.ndarray:
    """A material's constant diffuse colour (materials without a texture)."""
    value = UsdShade.Shader(stage.GetPrimAtPath(f"/Tree/Looks/{material}/Surface")).GetInput("diffuseColor").Get()
    return np.array(value if value is not None else (0.3, 0.25, 0.2), dtype=np.float64)


def _crown(parent: hou.Node, leaves: np.ndarray, colour: np.ndarray, height: float) -> hou.Geometry:
    """The leaves' closed hull, ~PROXY_CROWN_TRIS triangles, coloured from the nearest leaves."""
    for c in parent.children():
        c.destroy()
    src = hou.Geometry()
    src.createPoints([tuple(p) for p in leaves])
    src.addAttrib(hou.attribType.Point, "Cd", (1.0, 1.0, 1.0))
    src.setPointFloatAttribValues("Cd", colour.astype(np.float32).ravel().tolist())
    voxel = max(MIN_VOXEL, height / VOXELS_PER_HEIGHT)
    stash = parent.createNode("stash", "leaves")
    stash.parm("stash").set(src)
    ps = parent.createNode("attribcreate::2.0", "pscale")
    ps.setInput(0, stash)
    ps.parm("name1").set("pscale")
    ps.parm("value1v1").set(max(LEAF_RADIUS, 1.6 * voxel))     # VDB from Particles skips points under 1.5 voxels
    vdb = parent.createNode("vdbfromparticles", "hull")
    vdb.setInput(0, ps)
    vdb.parm("voxelsize").set(voxel)
    close = parent.createNode("vdbreshapesdf", "close")
    close.setInput(0, vdb)
    close.parm("operation").set("close")
    close.parm("iterations").set(3)
    smooth = parent.createNode("vdbsmoothsdf", "smooth")
    smooth.setInput(0, close)
    smooth.parm("iterations").set(3)
    mesh = parent.createNode("convertvdb", "mesh")
    mesh.setInput(0, smooth)
    mesh.parm("conversion").set("poly")
    reduce = parent.createNode("polyreduce::2.0", "reduce")
    reduce.setInput(0, mesh)
    reduce.parm("target").set("poly_count")
    reduce.parm("finalcount").set(PROXY_CROWN_TRIS)
    normal = parent.createNode("normal", "normal")
    normal.setInput(0, reduce)
    colour_in = parent.createNode("attribtransfer", "colour")
    colour_in.setInput(0, normal)
    colour_in.setInput(1, stash)
    colour_in.parm("primitiveattribs").set(0)
    colour_in.parm("pointattriblist").set("Cd")
    colour_in.parm("kernelradius").set(1.5)
    colour_in.parm("maxsamplecount").set(32)
    colour_in.parm("thresholddist").set(3.0)
    geo = colour_in.geometry().freeze()
    if not geo.prims():
        raise SystemExit(f"{parent.path()}: the crown hull came out empty")
    return geo


def _trunk(bark: np.ndarray, height: float, dbh: float = 0.0) -> tuple[list, list]:
    """TRUNK_SIDES-sided tapered tube at the trunk's base, ground to TRUNK_TOP of the height.
    Radius: the measured trunk (dbh, from the skeleton) when there is one. Otherwise the bark
    near the ground, which drooping branch tips also reach (Dec 7: with a thinner Oak trunk the
    90th percentile below 1 m was a 12 m 'trunk'), so only for species without a DBH."""
    low = bark[bark[:, 2] < 1.0]
    c = np.median(low[:, :2], axis=0)
    if dbh > 0:
        r = max(0.15, dbh / 2)
    else:
        r = max(0.15, float(np.percentile(np.hypot(*(low[:, :2] - c).T), 90)))
    a = np.linspace(0, 2 * np.pi, TRUNK_SIDES + 1)[:-1]
    pts = [(c[0] + rr * np.cos(t), c[1] + rr * np.sin(t), z) for z, rr in ((0.0, r), (TRUNK_TOP * height, r / 2)) for t in a]
    n = TRUNK_SIDES
    return pts, [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]


def add_proxy(path: Path, s: Species, height: float, work: hou.Node, dbh: float = 0.0) -> int:
    """Write the file's stand-in (LOWPOLY, referenced by PROXY with purpose proxy; RENDER's
    proxyPrim points to it), replacing any old one. `height`: the model's, as the manifest
    records it (sizes the hull's voxels); `dbh` sizes the trunk (_trunk). Returns its triangle count."""
    stage = Usd.Stage.Open(str(path))
    leaves, leaf_st = _points_and_st(stage, f"{RENDER}/Leaves")
    bark, bark_st = _points_and_st(stage, f"{RENDER}/Bark")
    bark_c = _texture_colour(stage, "Bark", bark_st)
    bark_colour = bark_c.mean(0) if bark_c is not None else _flat_colour(stage, "Bark")
    leaf = _texture_colour(stage, "Leaf", leaf_st)
    if leaf is None:
        leaf = np.tile(_flat_colour(stage, "Leaf"), (len(leaves), 1))
    leaf = leaf * np.array(leaf_scale(s)) * np.array(MEAN_TINT)
    crown = _crown(work, leaves, leaf, height)
    for old in (PROXY, LOWPOLY):
        stage.RemovePrim(old)
    low = UsdGeom.Xform.Define(stage, LOWPOLY)
    P = np.array(crown.pointFloatAttribValues("P")).reshape(-1, 3)
    Cd = np.array(crown.pointFloatAttribValues("Cd")).reshape(-1, 3)
    faces = [[v.point().number() for v in pr.vertices()] for pr in crown.prims()]
    trunk = _trunk(bark, height, dbh)
    tris = 0
    for name, pts, fs, colour, interp in (("Crown", P, faces, Cd, UsdGeom.Tokens.vertex),
                                          ("Trunk", trunk[0], trunk[1], [bark_colour], UsdGeom.Tokens.constant)):
        m = UsdGeom.Mesh.Define(stage, f"{LOWPOLY}/{name}")
        m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in pts]))
        m.CreateFaceVertexCountsAttr(Vt.IntArray([len(f) for f in fs]))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for f in fs for i in f]))
        m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        m.CreateExtentAttr(UsdGeom.Mesh.ComputeExtent(m.GetPointsAttr().Get()))
        m.CreateDisplayColorPrimvar(interp).Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, c)) for c in colour]))
        tris += sum(len(f) - 2 for f in fs)
    mat = UsdShade.Material.Define(stage, f"{LOWPOLY}/Looks/Proxy")
    surf = UsdShade.Shader.Define(stage, f"{LOWPOLY}/Looks/Proxy/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    reader = UsdShade.Shader.Define(stage, f"{LOWPOLY}/Looks/Proxy/DisplayColor")
    reader.CreateIdAttr("UsdPrimvarReader_float3")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
    surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float3))
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(PROXY_ROUGHNESS)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(low.GetPrim()).Bind(mat)
    low.GetPrim().SetCustomDataByKey(PROXY_SOURCE, proxy_source(stage))
    proxy = UsdGeom.Xform.Define(stage, PROXY)
    proxy.CreatePurposeAttr(UsdGeom.Tokens.proxy)
    proxy.GetPrim().GetReferences().AddInternalReference(LOWPOLY)
    UsdGeom.Imageable(stage.GetPrimAtPath(RENDER)).GetProxyPrimRel().SetTargets([proxy.GetPath()])
    stage.GetRootLayer().Save()
    return tris


def add_proxies(out: Path, names: list[str]) -> None:
    """Stand-ins for every model of these species in the library at `out`, and both boxes
    (render_bounds, proxy_bounds) recorded in its manifest."""
    work = hou.node("/obj").createNode("geo", "tree_proxies")
    protos = []
    for p in sorted(load_manifest(out), key=lambda p: (p.species, p.variant)):
        if p.species in names:
            t0 = time.time()
            tris = add_proxy(out / p.file, SPECIES[p.species], p.height, work, p.dbh)
            render, proxy = file_bounds(out / p.file)
            p = dataclasses.replace(p, render_bounds=render, proxy_bounds=proxy)
            print(f"{p.file}: stand-in {tris} tris, {time.time() - t0:.1f} s", flush=True)
        protos.append(p)
    work.destroy()
    write_manifest(out, protos)


def build(out: Path, names: list[str], textures: Path, density: str = DENSITY_DEFAULT) -> list[Prototype]:
    out.mkdir(parents=True, exist_ok=True)
    kept = [p for p in (load_manifest(out) if (out / "library.json").exists() else []) if p.species not in names]
    made = []
    for name in names:
        s = SPECIES[name]
        for f in filter(None, (s.bark_texture, s.leaf_atlas.colour if s.leaf_atlas else "")):
            (out / TEXTURES).mkdir(exist_ok=True)
            shutil.copyfile(_find(textures, f), out / TEXTURES / f)
        for v in range(s.variants):
            t0 = time.time()
            seed = sub_seed(v, f"tree_library/{name}") % SEED_RANGE
            work = hou.node("/obj").createNode("geo", f"{name}_v{v}")
            bark, leaves, dbh = grow(work, s, v, seed, textures, s.density[density])
            side, below = coverage(_leaf_tris(leaves))
            height, crown, bt, lt = write_tree(out / file_name(name, v), s, bark, leaves)
            pts = np.array(bark.pointFloatAttribValues("P") + leaves.pointFloatAttribValues("P")).reshape(-1, 3)
            reach = crown_reach(pts[:, [0, 2, 1]])                        # Houdini Y-up: the trunk axis is Y
            made.append(Prototype(name, v, file_name(name, v), round(height, 3), round(crown, 3), bt, lt, seed,
                                  round(reach, 3), density, round(side, 3), round(below, 3), dbh=dbh))
            work.destroy()
            print(f"{name} v{v} ({density}): {height:.1f} m tall, DBH {dbh:.2f} m, crown {crown:.1f} m (reach {reach:.1f}), bark {bt} + "
                  f"leaves {lt} tris, coverage side {side:.1%} below {below:.1%}, {time.time() - t0:.1f}s",
                  flush=True)
    write_manifest(out, kept + made)
    add_proxies(out, names)
    return made


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--textures", type=Path,
                    help="folder holding the species' texture files (searched by file name)")
    ap.add_argument("--species", nargs="*", default=list(SPECIES))
    ap.add_argument("--density", default=DENSITY_DEFAULT, help="each species' Density preset")
    ap.add_argument("--proxies", action="store_true", help="only rebuild the viewport stand-ins of these species")
    a = ap.parse_args()
    unknown = sorted(set(a.species) - set(SPECIES))
    if unknown:
        raise SystemExit(f"unknown species {unknown}; known: {list(SPECIES)}")
    if a.proxies:
        add_proxies(a.out, a.species)
    elif a.textures is None:
        ap.error("--textures is needed to grow trees (only --proxies works without it)")
    else:
        build(a.out, a.species, a.textures, a.density)
    warnings: list[str] = []
    problems = check_library(a.out, warnings)   # the manifest keeps the species not rebuilt, so check them all
    print("\n".join(f"warning: {w}" for w in warnings))
    print("\n".join(problems) or "library OK")
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
