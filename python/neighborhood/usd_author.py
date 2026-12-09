"""Small pieces of USD the export authors with plain pxr (no Houdini node makes them).

Security cameras: Houdini's Camera LOP makes one camera per node, but a neighbourhood
has three per house, so the export's `cameras` Python LOP calls `author_camera` once
per camera. Trees: instanceable references to the tree library (labelled), or one
PointInstancer per group of unlabelled filler (the surroundings). Matte: the one
material every surface uses until v1's textured materials. Isaac render settings: the
camera exposure Isaac Sim's renderer reads from the stage. Kept here so tests use the same
code as the export.
"""
from __future__ import annotations

import math
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

from .environment import camera_shutter
from .houses import ROOF_COLOR
from .surroundings import FAR, WALL_COLORS

# metres: near enough for a doorstep, far enough to see the hills at the far edge of the surroundings
CLIPPING = (0.05, FAR + 1500.0)


# OmniLensDistortion (Isaac Sim 6.0, omni.usd.schema.omni_lens_distortion): applied API and
# attribute types as the schema registry reports them (lens_distortion_probe, Dec 7).
LENS_API = {"opencvFisheye": "OmniLensDistortionOpenCvFisheyeAPI"}
LENS_TYPES = {"fx": Sdf.ValueTypeNames.Float, "fy": Sdf.ValueTypeNames.Float, "cx": Sdf.ValueTypeNames.Float,
              "cy": Sdf.ValueTypeNames.Float, "imageSize": Sdf.ValueTypeNames.Int2, "k1": Sdf.ValueTypeNames.Float,
              "k2": Sdf.ValueTypeNames.Float, "k3": Sdf.ValueTypeNames.Float, "k4": Sdf.ValueTypeNames.Float}


def author_lens(prim: Usd.Prim, lens: dict) -> None:
    """Isaac's lens distortion on a camera: the applied API, its model token and every
    attribute written explicitly (the schema's defaults are not zero: fisheye k1 = 0.00245).
    Other renderers ignore it and draw the camera's pinhole focal length and aperture."""
    model = lens["model"]
    prim.AddAppliedSchema(LENS_API[model])
    prim.CreateAttribute("omni:lensdistortion:model", Sdf.ValueTypeNames.Token, custom=False).Set(model)
    for key, kind in LENS_TYPES.items():
        v = lens[key]
        prim.CreateAttribute(f"omni:lensdistortion:{model}:{key}", kind, custom=False).Set(
            Gf.Vec2i(*map(int, v)) if kind == Sdf.ValueTypeNames.Int2 else float(v))


def author_camera(stage: Usd.Stage, path: str, matrix, focal_length_mm: float, aperture_mm,
                  lens: dict | None = None) -> UsdGeom.Camera:
    """A UsdGeom.Camera at `path` with a full transform (row-major 4×4, USD convention:
    looks down its -Z) and a real lens. Focal length and apertures are written in
    millimetres, the convention Houdini and Omniverse use; the field of view depends only
    on their ratio. `lens` (sensors.Sensor.lens) adds Isaac's lens distortion."""
    UsdGeom.Xform.Define(stage, path.rsplit("/", 1)[0])   # the lot's Cameras group, typed like Ground and House
    cam = UsdGeom.Camera.Define(stage, path)
    cam.AddTransformOp().Set(Gf.Matrix4d(*[tuple(matrix[r * 4:r * 4 + 4]) for r in range(4)]))
    cam.CreateProjectionAttr(UsdGeom.Tokens.perspective)
    cam.CreateFocalLengthAttr(float(focal_length_mm))
    cam.CreateHorizontalApertureAttr(float(aperture_mm[0]))
    cam.CreateVerticalApertureAttr(float(aperture_mm[1]))
    cam.CreateClippingRangeAttr(Gf.Vec2f(*CLIPPING))
    if lens:
        author_lens(cam.GetPrim(), lens)
    return cam


TREE_LABEL = "tree"                       # semantic class on every tree
LABEL_SCHEMA = "SemanticsLabelsAPI:class"  # as usd_looks (v1-houses); USD 24.03 has no UsdSemantics module
LABEL_ATTR = "semantics:labels:class"


def _tree_rows(trees):
    """(species, variant, position, scale, yaw, lean, lean direction, tint) → library file,
    position, uniform scale, orientation quaternion (w, x, y, z), tint."""
    from .trees import library as tree_library
    from .variety import Pick, orientation
    lib = tree_library()
    for t in trees:
        yield (lib[t[0]][t[1]].file, (t[0], t[1]), t[2], t[3],
               orientation(Pick(t[0], t[1], 0, t[4], t[3], t[5], t[6])), t[7] if len(t) > 7 else (1.0, 1.0, 1.0))


def author_tree_refs(stage: Usd.Stage, path: str, trees, library: str) -> list[str]:
    """One instanceable reference per tree under `path` (Tree_0000, ...), each to
    <library>/<file> from the tree library, with its own transform (translate, orient,
    uniform scale) and the semantic class TREE_LABEL. Its leaf tint comes from the class it
    references: one TINT_CLASSES/<model>_<n> per (model, tint) in use, a class that references
    the model and sets the tint inside it (the leaf material's tint fallback). So copies with
    the same model and tint share one prototype.
    `trees`: (species, variant, (x, y, z), scale, yaw, lean, lean direction, (r, g, b)) in
    Z-up metres and degrees. Isaac probe (Dec 5): only instanceable references with a
    label on each root get per-tree segmentation labels and bounding boxes; PointInstancer
    copies share one box and no label. Isaac probe (Dec 8, 200 oaks): RTX shares a model
    between copies only if their roots carry no differing primvar; a per-tree tint primvar
    made each copy its own geometry (+5.1 GB; labels don't break sharing)."""
    UsdGeom.Scope.Define(stage, path)
    paths = []
    classes = {}
    for i, (file, _, pos, scale, q, tint) in enumerate(_tree_rows(trees)):
        tree = UsdGeom.Xform.Define(stage, f"{path}/Tree_{i:04d}")
        prim = tree.GetPrim()
        key = (file, tuple(round(c, 4) for c in tint))
        if key not in classes:
            classes[key] = _tint_class(stage, library, file, key[1], sum(k[0] == file for k in classes))
        prim.GetReferences().AddInternalReference(classes[key])
        prim.SetInstanceable(True)
        tree.AddTranslateOp().Set(Gf.Vec3d(*pos))
        tree.AddOrientOp().Set(Gf.Quatf(q[0], Gf.Vec3f(*q[1:])))
        tree.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
        prim.AddAppliedSchema(LABEL_SCHEMA)
        prim.CreateAttribute(LABEL_ATTR, Sdf.ValueTypeNames.TokenArray).Set([TREE_LABEL])
        paths.append(str(prim.GetPath()))
    return paths


TINT_CLASSES = "/TreeTints"   # abstract (class) prims: one tinted look of a library model each


def _tint_class(stage: Usd.Stage, library: str, file: str, tint, n: int) -> Sdf.Path:
    """TINT_CLASSES/<model>_<n>: a class referencing <library>/<file> whose leaf material's
    tint fallback is `tint` (r, g, b): the look lives inside the shared prototype, not on
    each copy's root."""
    from .tree_library import LEAF_TINT_READER
    stage.CreateClassPrim(TINT_CLASSES)
    cls = stage.CreateClassPrim(f"{TINT_CLASSES}/{Path(file).stem}_{n}")
    cls.GetReferences().AddReference(f"{library}/{file}")
    reader = stage.OverridePrim(cls.GetPath().AppendPath(LEAF_TINT_READER))
    reader.CreateAttribute("inputs:fallback", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*tint, 1.0))
    return cls.GetPath()


def instanced_extent(boxes, positions, scales, orientations) -> list[tuple[float, float, float]]:
    """The extent of instances of local boxes ((lo xyz), (hi xyz)) placed by position, uniform
    scale and orientation (w, x, y, z): the bound of every box's 8 corners, transformed as a
    PointInstancer does (scale, then rotate, then translate). The orientations are rounded
    to half floats first, as the instancer stores them, and not renormalized: USD applies the
    stored quaternion as is (measured: normalizing it moves the box ~0.5 mm from USD's own)."""
    import numpy as np
    lo, hi = np.array([b[0] for b in boxes], float), np.array([b[1] for b in boxes], float)
    corners = np.stack([np.where(np.array([(k >> i) & 1 for i in range(3)], bool), hi, lo) for k in range(8)], 1)
    q = np.array([[h.GetReal(), *h.GetImaginary()] for h in (Gf.Quath(o[0], Gf.Vec3h(*o[1:])) for o in orientations)], float)
    w, v = q[:, :1, None], q[:, None, 1:]                        # rotate p by q: p + 2w(v×p) + 2v×(v×p)
    p = corners * np.asarray(scales, float)[:, None, None]
    t = 2 * np.cross(np.broadcast_to(v, p.shape), p)
    p = p + w * t + np.cross(np.broadcast_to(v, p.shape), t) + np.asarray(positions, float)[:, None, :]
    return [tuple(map(float, p.min((0, 1)))), tuple(map(float, p.max((0, 1))))]


def author_library_trees(stage: Usd.Stage, path: str, trees, library: str, bounds,
                         tint: bool = False, prim: str = "") -> UsdGeom.PointInstancer:
    """The other format: one PointInstancer for tree-library models, each (species,
    variant) used a prototype referencing <library>/<file>. Cheaper to author, but in Isaac
    its copies get no per-tree labels or boxes (see author_tree_refs): fine for unlabelled
    filler such as the surroundings (12e(1)). Same `trees` rows as author_tree_refs. Each
    prototype references the model's default prim (/Tree), or `prim` in it (the deep ring:
    tree_library.LOWPOLY). With `tint`, each copy's leaf tint is a per-instance float4 primvar
    (interpolation vertex, alpha 1: 12e(2)).

    `bounds`: {(species, variant): (lo xyz, hi xyz)}, the box of what each prototype draws, as
    recorded when the library was built (Prototype.render_bounds, or .proxy_bounds for LOWPOLY). The extent comes from them, not from
    composing the references: composing every prototype reads each library file at write time,
    which once spun for 34 min inside pxr under parallel tests (docs/HURDLES.md)."""
    from .variety import prototype_name
    rows = list(_tree_rows(trees))
    used = sorted({(r[1], r[0]) for r in rows})
    names = [prototype_name(sp, v, 0) for (sp, v), _ in used]
    inst = UsdGeom.PointInstancer.Define(stage, path)
    for (_, file), name in zip(used, names):
        refs = UsdGeom.Xform.Define(stage, f"{path}/Prototypes/{name}").GetPrim().GetReferences()
        if prim:
            refs.AddReference(f"{library}/{file}", prim)
        else:
            refs.AddReference(f"{library}/{file}")
    inst.CreatePrototypesRel().SetTargets([f"{path}/Prototypes/{n}" for n in names])
    inst.CreateProtoIndicesAttr(Vt.IntArray([used.index((r[1], r[0])) for r in rows]))
    inst.CreatePositionsAttr(Vt.Vec3fArray([Gf.Vec3f(*r[2]) for r in rows]))
    inst.CreateScalesAttr(Vt.Vec3fArray([Gf.Vec3f(r[3], r[3], r[3]) for r in rows]))
    inst.CreateOrientationsAttr(Vt.QuathArray([Gf.Quath(r[4][0], Gf.Vec3h(*r[4][1:])) for r in rows]))
    if tint:
        from .tree_library import LEAF_TINT
        UsdGeom.PrimvarsAPI(inst).CreatePrimvar(LEAF_TINT, Sdf.ValueTypeNames.Float4Array, UsdGeom.Tokens.vertex) \
            .Set(Vt.Vec4fArray([Gf.Vec4f(*r[5], 1.0) for r in rows]))
    inst.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*c) for c in instanced_extent(
        [bounds[r[1]] for r in rows], [r[2] for r in rows], [r[3] for r in rows], [r[4] for r in rows])]))
    return inst


# Cars and people: abstract prototypes (USD `class` prims, never drawn themselves) that every
# agent references (authored by agents_usd). +X is forward, base at z = 0.
CAR_PROTOTYPE = "/World/Traffic/_Prototypes/Car"          # holds one blockout per car class
PERSON_PROTOTYPE = "/World/Pedestrians/_Prototypes/Person"
# The blockout person: part -> (shape, size, centre, colour). Facing +X, standing on z = 0, metres.
# size is (x, y, z) for a box, the radius for a ball, (radius, length) for a z-axis capsule
# (length end to end). "Body" takes each person's own colour (a constant displayColor primvar on
# the instance root); colour None means it has none of its own.
SKIN_COLOR = (0.80, 0.62, 0.48)
TROUSER_COLOR = (0.18, 0.20, 0.28)
SHOE_COLOR = (0.08, 0.08, 0.08)
PROTOTYPE_PARTS = {
    "person": {                    # 1.75 m tall, shoulders across (y), so the facing reads
        "Body":      ("box", (0.24, 0.42, 0.58), (0.0, 0.0, 1.17), None),
        "Head":      ("ball", 0.12, (0.0, 0.0, 1.63), SKIN_COLOR),
        "ArmLeft":   ("capsule", (0.05, 0.62), (0.0, 0.26, 1.15), SKIN_COLOR),
        "ArmRight":  ("capsule", (0.05, 0.62), (0.0, -0.26, 1.15), SKIN_COLOR),
        "LegLeft":   ("capsule", (0.08, 0.84), (0.0, 0.10, 0.46), TROUSER_COLOR),
        "LegRight":  ("capsule", (0.08, 0.84), (0.0, -0.10, 0.46), TROUSER_COLOR),
        "FootLeft":  ("box", (0.24, 0.10, 0.06), (0.06, 0.10, 0.03), SHOE_COLOR),
        "FootRight": ("box", (0.24, 0.10, 0.06), (0.06, -0.10, 0.03), SHOE_COLOR),
    },
}


def _part(stage: Usd.Stage, path: str, shape: str, size, centre) -> UsdGeom.Gprim:
    if shape == "box":
        g = UsdGeom.Cube.Define(stage, path)
        g.CreateSizeAttr(1.0)
        g.CreateExtentAttr([(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)])
        g.AddTranslateOp().Set(Gf.Vec3d(*centre))
        g.AddScaleOp().Set(Gf.Vec3f(*size))
        return g
    if shape == "ball":
        g = UsdGeom.Sphere.Define(stage, path)
        g.CreateRadiusAttr(size)
        g.CreateExtentAttr([(-size,) * 3, (size,) * 3])
    else:                          # capsule along z
        r, length = size
        g = UsdGeom.Capsule.Define(stage, path)
        g.CreateAxisAttr(UsdGeom.Tokens.z)
        g.CreateRadiusAttr(r)
        g.CreateHeightAttr(length - 2 * r)
        g.CreateExtentAttr([(-r, -r, -length / 2), (r, r, length / 2)])
    g.AddTranslateOp().Set(Gf.Vec3d(*centre))
    return g


# Surroundings (docs/PLAN.md §4.4): meshes straight from the plan, and the ring houses as one
# PointInstancer with a prototype per wall colour (unit box with a hip roof, front +X).
RING_HOUSE_EAVE = 0.7        # share of the house height below the eaves


def author_surface(stage: Usd.Stage, path: str, points, faces, colors=None, interpolation="uniform",
                   haze=None) -> UsdGeom.Mesh:
    """A polygon mesh: points (x, y, z), faces counter-clockwise seen from their front, and
    optionally colours per face (uniform) or per point (vertex), and haze weights (primvar
    HAZE_WEIGHT, same interpolation) for the Hazed material. Not subdivided."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in points]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([len(f) for f in faces]))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([i for f in faces for i in f]))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr(UsdGeom.Mesh.ComputeExtent(mesh.GetPointsAttr().Get()))
    if colors is not None:
        pv = mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.uniform if interpolation == "uniform" else UsdGeom.Tokens.vertex)
        pv.Set(Vt.Vec3fArray([Gf.Vec3f(*c) for c in colors]))
    if haze is not None:
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            HAZE_WEIGHT, Sdf.ValueTypeNames.FloatArray,
            UsdGeom.Tokens.uniform if interpolation == "uniform" else UsdGeom.Tokens.vertex).Set(Vt.FloatArray(list(haze)))
    return mesh


def _ring_house_prototype(stage: Usd.Stage, path: str, wall_color, haze: float, material: UsdShade.Material) -> None:
    UsdGeom.Xform.Define(stage, path)
    e = RING_HOUSE_EAVE
    walls = UsdGeom.Cube.Define(stage, f"{path}/Walls")
    walls.CreateSizeAttr(1.0)
    walls.CreateExtentAttr([(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)])
    walls.AddTranslateOp().Set(Gf.Vec3d(0, 0, e / 2))
    walls.AddScaleOp().Set(Gf.Vec3f(1, 1, e))
    walls.CreateDisplayColorAttr([tuple(wall_color)])
    pts = [(0.5, -0.5, e), (0.5, 0.5, e), (-0.5, 0.5, e), (-0.5, -0.5, e), (0, -0.25, 1.0), (0, 0.25, 1.0)]
    faces = [(0, 1, 5, 4), (2, 3, 4, 5), (1, 2, 5), (3, 0, 4)]      # front, back, two hip ends: outward
    roof = author_surface(stage, f"{path}/Roof", pts, faces)
    roof.CreateDisplayColorAttr([tuple(ROOF_COLOR)])
    for g in (walls, roof):
        UsdGeom.PrimvarsAPI(g).CreatePrimvar(HAZE_WEIGHT, Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.constant).Set([haze])
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(path)).Bind(material)


def author_ring_houses(stage: Usd.Stage, path: str, houses, haze: float, material: UsdShade.Material) -> UsdGeom.PointInstancer:
    """`houses`: surroundings.RingHouse. Instances scaled (depth, width, height), turned to face
    their road. One prototype per wall colour, hazed with one weight (`haze`) through `material`."""
    inst = UsdGeom.PointInstancer.Define(stage, path)
    protos = [f"{path}/Prototypes/House_{k}" for k in range(len(WALL_COLORS))]
    for p, c in zip(protos, WALL_COLORS):
        _ring_house_prototype(stage, p, c, haze, material)
    inst.CreatePrototypesRel().SetTargets(protos)
    inst.CreateProtoIndicesAttr(Vt.IntArray([WALL_COLORS.index(h.wall_color) for h in houses]))
    inst.CreatePositionsAttr(Vt.Vec3fArray([Gf.Vec3f(h.position[0], h.position[1], 0) for h in houses]))
    inst.CreateScalesAttr(Vt.Vec3fArray([Gf.Vec3f(h.depth, h.width, h.height) for h in houses]))
    inst.CreateOrientationsAttr(Vt.QuathArray([
        Gf.Quath(math.cos(math.radians(h.heading) / 2), 0, 0, math.sin(math.radians(h.heading) / 2)) for h in houses]))
    t = Usd.TimeCode.Default()
    inst.CreateExtentAttr(inst.ComputeExtentAtTime(t, t))
    return inst


# Haze (docs/PLAN.md §4.4): surfaces keep their own colour (displayColor) and a weight
# (primvars:haze); one MaterialX material blends them towards the haze colour, an input on the
# Material whose value environment.usda owns, so a time-of-day change rewrites only that layer.
# The input itself carries no value: surroundings.usdc is the stronger sublayer, so any value on
# it would beat environment's. The fallback (for the layer on its own, or an environment that
# sets none) sits on a class the material specializes: the weakest arc, below every opinion
# on the material in any layer.
HAZE_INPUT = "haze_color"          # color3f input on the Hazed material
HAZE_WEIGHT = "haze"               # float primvar: 0 = own colour, 1 = haze colour
HAZE_DEFAULT = (0.53, 0.70, 0.92)  # the default environment's sky colour
HAZE_FALLBACK = "_HazedFallback"   # class prim next to the material, holding HAZE_DEFAULT


def author_hazed_material(stage: Usd.Stage, path: str) -> UsdShade.Material:
    """diffuse = mix(displayColor, haze_color, haze) in MaterialX (the graph time-of-day probes in
    Isaac: geompropvalue_vector3 displayColor -> convert -> mix_color3 with the Material's
    interface input as fg and geompropvalue_float haze as mix -> standard_surface). Viewers
    without MaterialX get a UsdPreviewSurface with the un-hazed displayColor. haze_color's value
    comes from environment.usda, or else from the HAZE_FALLBACK class."""
    fallback = stage.CreateClassPrim(f"{path.rsplit('/', 1)[0]}/{HAZE_FALLBACK}")
    UsdShade.Material(fallback).CreateInput(HAZE_INPUT, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*HAZE_DEFAULT))
    mat = UsdShade.Material.Define(stage, path)
    mat.GetPrim().GetSpecializes().AddSpecialize(fallback.GetPath())
    haze_in = mat.CreateInput(HAZE_INPUT, Sdf.ValueTypeNames.Color3f)    # declared, no value (see HAZE_FALLBACK)

    def node(kind, name):
        sh = UsdShade.Shader.Define(stage, f"{path}/{name}")
        sh.CreateIdAttr(kind)
        return sh

    base = node("ND_geompropvalue_vector3", "base")
    base.CreateInput("geomprop", Sdf.ValueTypeNames.String).Set("displayColor")
    base_rgb = node("ND_convert_vector3_color3", "base_rgb")
    base_rgb.CreateInput("in", Sdf.ValueTypeNames.Float3).ConnectToSource(base.CreateOutput("out", Sdf.ValueTypeNames.Float3))
    amount = node("ND_geompropvalue_float", "weight")
    amount.CreateInput("geomprop", Sdf.ValueTypeNames.String).Set(HAZE_WEIGHT)
    mix = node("ND_mix_color3", "mix")
    mix.CreateInput("bg", Sdf.ValueTypeNames.Color3f).ConnectToSource(base_rgb.CreateOutput("out", Sdf.ValueTypeNames.Color3f))
    mix.CreateInput("fg", Sdf.ValueTypeNames.Color3f).ConnectToSource(haze_in)
    mix.CreateInput("mix", Sdf.ValueTypeNames.Float).ConnectToSource(amount.CreateOutput("out", Sdf.ValueTypeNames.Float))
    surf = node("ND_standard_surface_surfaceshader", "Surface")
    surf.CreateInput("base", Sdf.ValueTypeNames.Float).Set(1.0)
    surf.CreateInput("specular", Sdf.ValueTypeNames.Float).Set(0.0)
    surf.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(mix.CreateOutput("out", Sdf.ValueTypeNames.Color3f))
    mat.CreateOutput("mtlx:surface", Sdf.ValueTypeNames.Token).ConnectToSource(surf.CreateOutput("out", Sdf.ValueTypeNames.Token))
    preview = node("UsdPreviewSurface", "Preview")
    reader = node("UsdPrimvarReader_float3", "PreviewColor")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
    preview.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float3))
    preview.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(MATTE_ROUGHNESS)
    mat.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(), "surface")
    return mat


def _tree_row(t, z: float = 0.0):
    return (t.species, t.variant, (t.position[0], t.position[1], z), t.scale, t.yaw_deg, t.lean_deg, t.lean_dir_deg, t.tint)


def author_surroundings(stage: Usd.Stage, root: str, s, library: str) -> None:
    """Everything past the map edge under `root` (/World/Surroundings): the mid ring's ground
    (Ground, inside the tree line) in the map's lawn material (usd_looks.dress_ring_ground); the far
    ground (FarGround), tree line and ring houses through the Hazed material (root/Looks/Hazed); ring trees as two
    PointInstancers, `Trees` (library models from `library`, with their tints) within s.near of
    the edge and `DeepTrees` (each model's low-detail stand-in, tree_library.LOWPOLY) behind."""
    from .surroundings import GROUND_SURFACE, GROUND_ZONE, deep_trees, near_trees, split_ground
    from .usd_looks import dress_ring_ground
    from .tree_library import LOWPOLY
    from .trees import library as tree_library
    UsdGeom.Xform.Define(stage, root)
    UsdGeom.Scope.Define(stage, f"{root}/Looks")
    hazed = author_hazed_material(stage, f"{root}/Looks/Hazed")
    near_ground, far_ground = split_ground(s.ground, len(s.angles))
    mesh = author_surface(stage, f"{root}/{near_ground.name}", near_ground.points, near_ground.faces)
    dress_ring_ground(mesh.GetPrim(), s.ground_look, GROUND_ZONE, GROUND_SURFACE)    # the map's lawn
    for surf in (far_ground, s.tree_line):    # road extensions: author_road_extensions (layout layer)
        mesh = author_surface(stage, f"{root}/{surf.name}", surf.points, surf.faces, surf.colors, surf.interpolation, surf.haze)
        if surf.haze is not None:
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(hazed)
    near, deep = near_trees(s), deep_trees(s)
    built = {(p.species, p.variant): p for ps in tree_library().values() for p in ps}   # boxes recorded at build
    if near:                                                                            # time: no library file opened
        # /Tree holds the full tree and its stand-in: the extent covers both, as USD's own would
        both = {k: (tuple(map(min, p.render_bounds[0], p.proxy_bounds[0])), tuple(map(max, p.render_bounds[1], p.proxy_bounds[1])))
                for k, p in built.items()}
        author_library_trees(stage, f"{root}/Trees", [_tree_row(t) for t in near], library, both, tint=True)
    if deep:
        author_library_trees(stage, f"{root}/DeepTrees", [_tree_row(t) for t in deep], library,
                             {k: p.proxy_bounds for k, p in built.items()}, prim=LOWPOLY)
    if s.houses:
        author_ring_houses(stage, f"{root}/Houses", s.houses, s.house_haze, hazed)


def author_road_extensions(stage: Usd.Stage, root: str, net) -> list[str]:
    """The map's roads running on past the edge (surroundings.road_extensions) and their painted
    lines (extension_markings) under `root` (/World/Roads), tagged like the map's pavement (zone
    Road, surface road; markings zone Marking and their paint), so usd_looks.dress_ground gives
    them the map roads' look, st and labels. Returns the extension prims, in road order."""
    from .streets import MARKING_LIFT, MARKING_ZONE, flat_triangles
    from .surroundings import extension_markings, road_extensions

    def tagged(path, points, faces, zone, surface, road_id):
        mesh = author_surface(stage, path, points, faces)
        pv = UsdGeom.PrimvarsAPI(mesh)
        for name, value in (("zone", zone), ("surface", surface)):
            pv.CreatePrimvar(name, Sdf.ValueTypeNames.StringArray, UsdGeom.Tokens.uniform).Set(Vt.StringArray([value] * len(faces)))
        pv.CreatePrimvar("road_id", Sdf.ValueTypeNames.IntArray, UsdGeom.Tokens.uniform).Set(Vt.IntArray([road_id] * len(faces)))
        return mesh

    exts = road_extensions(net)
    if not exts:                                  # absent parts are not authored
        return []
    UsdGeom.Xform.Define(stage, f"{root}/Extensions")
    paths = []
    for surf, _ in exts:
        rid = int(surf.name.split("_")[1])
        tagged(f"{root}/{surf.name}", surf.points, surf.faces, "Road", "road", rid)
        paths.append(f"{root}/{surf.name}")
    marks = extension_markings(net)
    if marks:
        UsdGeom.Xform.Define(stage, f"{root}/Extensions/Markings")
    z = exts[0][0].points[0][2] + MARKING_LIFT
    for name, surface, pieces in marks:
        pts, faces = [], []
        for piece in pieces:
            for tri in flat_triangles(piece):
                faces.append(tuple(range(len(pts), len(pts) + len(tri))))
                pts.extend((round(x, 3), round(y, 3), z) for x, y in tri)
        if faces:
            tagged(f"{root}/{name}", pts, faces, MARKING_ZONE, surface, int(name.split("_")[1]))
    return paths


# Matte: diffuse colour from each prim's displayColor, so everything keeps the colour it has
# today. Without a material, Isaac Sim's renderer falls back to a glossy surface.
MATTE_ROUGHNESS = 0.9
MATTE_SPECULAR = 0.04          # dielectric F0: ordinary non-metal surfaces
MATTE_FALLBACK = (0.5, 0.5, 0.5)


def author_matte(stage: Usd.Stage, material_path: str) -> UsdShade.Material:
    """A UsdPreviewSurface reading displayColor (bind it with bind_matte)."""
    mat = UsdShade.Material.Define(stage, material_path)
    surface = UsdShade.Shader.Define(stage, f"{material_path}/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    reader = UsdShade.Shader.Define(stage, f"{material_path}/DisplayColor")
    reader.CreateIdAttr("UsdPrimvarReader_float3")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
    reader.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*MATTE_FALLBACK))
    color = reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color)
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(MATTE_ROUGHNESS)
    surface.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    surface.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(MATTE_SPECULAR))
    mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    return mat


def author_sky_texture(stage: Usd.Stage, path: str, texture: str) -> UsdLux.DomeLight:
    """The sky dome's image (sky.py): a lat-long file, white so the image carries the colour,
    and turned so the image's pole (the dome's local +Y, USD's lat-long convention) is the
    world's +Z. Edits the dome the Dome Light LOP made; its intensity stays the LOP's."""
    from .sky import DOME_ROTATE_XYZ_DEG
    sky = UsdLux.DomeLight(stage.GetPrimAtPath(path))
    sky.CreateTextureFileAttr().Set(Sdf.AssetPath(texture))
    sky.CreateTextureFormatAttr().Set(UsdLux.Tokens.latlong)
    sky.CreateColorAttr().Set(Gf.Vec3f(1.0))
    xf = UsdGeom.Xformable(sky.GetPrim())
    ops = [op for op in xf.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeRotateXYZ]
    (ops[0] if ops else xf.AddRotateXYZOp()).Set(Gf.Vec3f(*DOME_ROTATE_XYZ_DEG))
    return sky


def author_haze_color(stage: Usd.Stage, material_path: str, rgb) -> None:
    """The distance-haze colour for this time and weather: a sparse `over` on surroundings'
    Hazed material's interface input (agreed with surroundings-v1, Dec 6), so a time change
    rewrites only environment.usda and the haze still matches the sky."""
    UsdShade.Material(stage.OverridePrim(material_path)).CreateInput(
        HAZE_INPUT, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))


def bind_matte(stage: Usd.Stage, material_path: str, root: str) -> list[str]:
    """Bind the material to everything under `root` except lights: on the highest prims with no
    light below them, so surfaces inherit it and lights never do. (USD has no way to stop a
    binding being inherited, so it can't go on a prim above a light.) Isaac Sim's RTX switches
    off a dome light that has a material: no skylight, sky drawn black (docs/HURDLES.md).
    Returns the bound paths."""
    mat = UsdShade.Material(stage.GetPrimAtPath(material_path))
    lights = [p.GetPath() for p in stage.Traverse() if p.HasAPI(UsdLux.LightAPI)]
    holds_light = {a for p in lights for a in p.GetPrefixes()}     # each light and its ancestors
    bound = []

    def visit(prim):
        if prim.GetPath() not in holds_light:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
            bound.append(str(prim.GetPath()))
        elif not prim.HasAPI(UsdLux.LightAPI):
            for child in prim.GetChildren():
                visit(child)

    visit(stage.GetPrimAtPath(root))
    return bound


# Isaac Sim's camera exposure. Kit stores render settings in the root layer's customLayerData
# under "renderSettings" and loads them when it opens a stage. The aperture stays Isaac's
# default; the shutter is set from the light meter's EV. Other renderers ignore this.
# Unverified until the next Isaac session (docs/HURDLES.md).
ISAAC_RENDER_SETTINGS_KEY = "renderSettings"
ISAAC_F_NUMBER = 5.0
ISAAC_ISO = 100.0


def isaac_render_settings(ev100: float) -> dict:
    """Kit's tonemapper settings for this exposure. Kit's cameraShutter is the shutter's
    denominator (50 means 1/50 s)."""
    return {"rtx:post:tonemap:filmIso": ISAAC_ISO,
            "rtx:post:tonemap:fNumber": ISAAC_F_NUMBER,
            "rtx:post:tonemap:cameraShutter": round(1.0 / camera_shutter(ev100, ISAAC_F_NUMBER), 3)}


def author_isaac_render_settings(layer: Sdf.Layer, ev100: float) -> None:
    data = dict(layer.customLayerData)
    data[ISAAC_RENDER_SETTINGS_KEY] = isaac_render_settings(ev100)
    layer.customLayerData = data


# Isaac Sim's RTX reads UsdLux lights by its legacy (2411) rules unless a light says otherwise; under
# those rules a normalized DistantLight comes out π times too bright (docs/HURDLES.md). 2505 = the
# UsdLux spec's units, the ones Karma and our light levels use.
ISAAC_LIGHT_RULES_ATTR = "omni:rtx:usdluxVersion"
ISAAC_LIGHT_RULES = 2505


def author_isaac_light_rules(stage: Usd.Stage) -> list[str]:
    """Mark every light in the stage for RTX's spec light units, in the layer that defines the
    light (the environment layer for the sun, moon and sky), so which lights exist at this hour
    stays out of every other layer and a time change still rewrites only environment.usda.
    Returns the light paths."""
    lights = [p for p in stage.Traverse() if p.HasAPI(UsdLux.LightAPI)]
    for p in lights:
        spec = next((s for s in p.GetPrimStack() if s.specifier == Sdf.SpecifierDef), p.GetPrimStack()[-1])
        with Usd.EditContext(stage, spec.layer):
            p.CreateAttribute(ISAAC_LIGHT_RULES_ATTR, Sdf.ValueTypeNames.Int).Set(ISAAC_LIGHT_RULES)
    return [str(p.GetPath()) for p in lights]


# House kit (windows, shutters, doors; house_facades): one class prim per piece, never drawn itself,
# and one instanceable reference to it per item under its house, like the cars and people. Each
# prototype holds a copy of the piece's meshes from assets/houses/kit/<piece>.usda (modelled in
# Houdini by scripts/assets/build_house_kit.py), so a scene needs no files outside its folder.
# Piece frame: front faces +X, width along Y, bottom-centre at the origin on the wall line.
HOUSE_KIT_PROTOTYPES = "/World/Lots/_HouseKit"
HOUSE_KIT_ASSETS = Path(__file__).resolve().parents[2] / "assets" / "houses" / "kit"


def author_house_kit_prototypes(stage: Usd.Stage, kit, painted=frozenset()) -> dict[str, str]:
    """A class prim per piece of `kit` (name -> house_facades.Piece) holding the piece's meshes;
    returns name -> path. Meshes named in `painted` lose their displayColor, so they inherit the
    colour each instance carries on its root. A missing piece file is an error: rebuild with
    scripts/assets/build_house_kit.py."""
    stage.CreateClassPrim(HOUSE_KIT_PROTOTYPES)
    layer = stage.GetEditTarget().GetLayer()
    out = {}
    for name in sorted(kit):
        src = Sdf.Layer.FindOrOpen(str(HOUSE_KIT_ASSETS / f"{name}.usda"))
        if src is None or not src.GetPrimAtPath(f"/{name}"):
            raise FileNotFoundError(f"house kit piece {name!r} missing in {HOUSE_KIT_ASSETS}")
        path = f"{HOUSE_KIT_PROTOTYPES}/{name}"
        if not Sdf.CopySpec(src, f"/{name}", layer, path):
            raise RuntimeError(f"couldn't copy house kit piece {name!r}")
        spec = layer.GetPrimAtPath(path)
        spec.specifier = Sdf.SpecifierClass
        for part in spec.nameChildren:
            if part.name in painted:
                for prop in ("primvars:displayColor", "primvars:displayColor:indices"):
                    if prop in part.properties:
                        part.RemoveProperty(part.properties[prop])
        out[name] = path
    return out


def author_house_kit_item(stage: Usd.Stage, path: str, prototype: str, position, facing) -> UsdGeom.Xform:
    """One kit item: an instanceable Xform (translate + rotateZ, so +X turns to `facing`) over a
    reference to its piece's prototype."""
    parent = path.rsplit("/", 1)[0]
    if not stage.GetPrimAtPath(parent):
        UsdGeom.Scope.Define(stage, parent)        # the house's Kit group: no transform of its own
    xf = UsdGeom.Xform.Define(stage, path)
    xf.GetPrim().GetReferences().AddInternalReference(Sdf.Path(prototype))
    xf.GetPrim().SetInstanceable(True)
    xf.AddTranslateOp().Set(Gf.Vec3d(*position))
    xf.AddRotateZOp().Set(math.degrees(math.atan2(facing[1], facing[0])))
    return xf
