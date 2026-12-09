"""Night lights in the USD (night.py): the Glow material, the per-light primvars it reads, the
streetlight posts, the moon and the time inputs environment.usda carries.

Glow is MaterialX built only from nodes verified in Isaac (mtlx_looks.MTLX_NODES): geompropvalue
reads of constant primvars, remap / clamp / multiply float, convert vector3 → color3 and
standard_surface. Its emission input is the one thing Isaac has not shown yet
(docs/checks/ISAAC_NIGHT_CHECK.md); if it doesn't draw, the glass stays dark: nothing renders red.

    emission_color = night_color                         (the light's own radiance, nits, per instance)
    emission       = up(dark) × up(clock) × down(clock) × night_scale
      up(dark)     = clamp(remap(night_on_deg,    night_dark,  night_dark_lo))   1 once the sun is low enough
      up(clock)    = clamp(remap(night_on_clock,  night_clock, night_clock_lo))  1 once the clock passes on
      down(clock)  = clamp(remap(night_off_clock, night_clock, night_clock_hi))  0 once it passes off

night_dark … night_scale are constant primvars on /World (environment.usda: night.night_inputs);
the light's own are constant primvars on its instance root, which its glass inherits.
"""
from __future__ import annotations

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

from . import night

GLOW = "/World/Looks/Night/Glow"
COLOR = "night_color"
ON_DEG, ON_CLOCK, OFF_CLOCK = "night_on_deg", "night_on_clock", "night_off_clock"
GLASS_PARTS = ("glass", "lamp_glass")      # kit parts that glow (house_facades' windows, doors, coach lights)
GLASS_COLOR = (0.05, 0.07, 0.09)           # kit_pieces.PART_COLORS["glass"]: the fallback base colour
# Defaults for the /World time inputs when no environment sets them: never lit, and no remap divides by zero.
WORLD_DEFAULTS = {"night_dark": -90.0, "night_dark_lo": -90.5, "night_clock": 0.0, "night_clock_lo": -0.1,
                  "night_clock_hi": 0.1, "night_scale": 0.0, "night_pool_fixtures": 0.0, "night_pool_windows": 0.0}
MATTE_ROUGHNESS = 0.9                       # as the matte (usd_author): by day the glass looks as before


def _node(stage, path, kind, name):
    sh = UsdShade.Shader.Define(stage, f"{path}/{name}")
    sh.CreateIdAttr(kind)
    return sh


def _out(sh, t):
    return sh.CreateOutput("out", t)


def geomprop_float(stage, path: str, name: str, default: float, label: str | None = None):
    sh = _node(stage, path, "ND_geompropvalue_float", label or name)
    sh.CreateInput("geomprop", Sdf.ValueTypeNames.String).Set(name)
    sh.CreateInput("default", Sdf.ValueTypeNames.Float).Set(float(default))
    return _out(sh, Sdf.ValueTypeNames.Float)


def ramp(stage, path: str, name: str, value, lo, hi):
    """clamp(remap(value, lo, hi, 0, 1), 0, 1): every input a connection."""
    rm = _node(stage, path, "ND_remap_float", f"{name}_remap")
    for k, src in (("in", value), ("inlow", lo), ("inhigh", hi)):
        rm.CreateInput(k, Sdf.ValueTypeNames.Float).ConnectToSource(src)
    rm.CreateInput("outlow", Sdf.ValueTypeNames.Float).Set(0.0)
    rm.CreateInput("outhigh", Sdf.ValueTypeNames.Float).Set(1.0)
    cl = _node(stage, path, "ND_clamp_float", f"{name}_clamp")
    cl.CreateInput("in", Sdf.ValueTypeNames.Float).ConnectToSource(_out(rm, Sdf.ValueTypeNames.Float))
    cl.CreateInput("low", Sdf.ValueTypeNames.Float).Set(0.0)
    cl.CreateInput("high", Sdf.ValueTypeNames.Float).Set(1.0)
    return _out(cl, Sdf.ValueTypeNames.Float)


def multiply(stage, path: str, name: str, a, b):
    sh = _node(stage, path, "ND_multiply_float", name)
    sh.CreateInput("in1", Sdf.ValueTypeNames.Float).ConnectToSource(a)
    sh.CreateInput("in2", Sdf.ValueTypeNames.Float).ConnectToSource(b)
    return _out(sh, Sdf.ValueTypeNames.Float)


def world(stage, path: str, name: str):
    return geomprop_float(stage, path, name, WORLD_DEFAULTS[name])


def author_glow_material(stage: Usd.Stage, path: str = GLOW, base=None,
                         roughness: float = MATTE_ROUGHNESS) -> UsdShade.Material:
    """The Glow material (module doc), plus a UsdPreviewSurface (base colour only) for viewers
    without MaterialX. Authored once per stage. Base colour: the mesh's displayColor, or the
    constant `base` (a prop asset's lantern glass, whose meshes carry none)."""
    prim = stage.GetPrimAtPath(path)
    if prim and prim.IsA(UsdShade.Material):
        return UsdShade.Material(prim)
    mat = UsdShade.Material.Define(stage, path)

    def colour(name, prop, default):
        g = _node(stage, path, "ND_geompropvalue_vector3", name)
        g.CreateInput("geomprop", Sdf.ValueTypeNames.String).Set(prop)
        g.CreateInput("default", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*default))
        c = _node(stage, path, "ND_convert_vector3_color3", f"{name}_rgb")
        c.CreateInput("in", Sdf.ValueTypeNames.Float3).ConnectToSource(_out(g, Sdf.ValueTypeNames.Float3))
        return _out(c, Sdf.ValueTypeNames.Color3f)

    if base is None:
        base_out = colour("base", "displayColor", GLASS_COLOR)
    glow = colour("glow", COLOR, (0.0, 0.0, 0.0))
    up_dark = ramp(stage, path, "up_dark", geomprop_float(stage, path, ON_DEG, 90.0),
                   world(stage, path, "night_dark"), world(stage, path, "night_dark_lo"))
    up_clock = ramp(stage, path, "up_clock", geomprop_float(stage, path, ON_CLOCK, 0.0),
                    world(stage, path, "night_clock"), world(stage, path, "night_clock_lo"))
    down = ramp(stage, path, "down_clock", geomprop_float(stage, path, OFF_CLOCK, 0.0),
                world(stage, path, "night_clock"), world(stage, path, "night_clock_hi"))
    weight = multiply(stage, path, "lit", multiply(stage, path, "on", up_dark, up_clock),
                      multiply(stage, path, "scaled", down, world(stage, path, "night_scale")))
    surf = _node(stage, path, "ND_standard_surface_surfaceshader", "Surface")
    surf.CreateInput("base", Sdf.ValueTypeNames.Float).Set(1.0)
    if base is None:
        surf.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(base_out)
    else:
        surf.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*base))
    surf.CreateInput("specular", Sdf.ValueTypeNames.Float).Set(1.0)          # IOR 1.5: F0 0.04, as the matte
    surf.CreateInput("specular_roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    surf.CreateInput("emission", Sdf.ValueTypeNames.Float).ConnectToSource(weight)
    surf.CreateInput("emission_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(glow)
    mat.CreateOutput("mtlx:surface", Sdf.ValueTypeNames.Token).ConnectToSource(surf.CreateOutput("out", Sdf.ValueTypeNames.Token))
    preview = UsdShade.Shader.Define(stage, f"{path}/Preview")
    preview.CreateIdAttr("UsdPreviewSurface")
    if base is None:
        reader = UsdShade.Shader.Define(stage, f"{path}/PreviewColor")
        reader.CreateIdAttr("UsdPrimvarReader_float3")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
        preview.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float3))
    else:
        preview.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*base))
    preview.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    mat.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(), "surface")
    return mat


def set_glow(prim: Usd.Prim, color, schedule: night.Schedule) -> None:
    """A glowing instance's own light: constant primvars its glass inherits."""
    pv = UsdGeom.PrimvarsAPI(prim)
    pv.CreatePrimvar(COLOR, Sdf.ValueTypeNames.Color3f, UsdGeom.Tokens.constant).Set(Gf.Vec3f(*color))
    for name, v in ((ON_DEG, schedule.on_deg), (ON_CLOCK, schedule.on_clock), (OFF_CLOCK, schedule.off_clock)):
        pv.CreatePrimvar(name, Sdf.ValueTypeNames.Float, UsdGeom.Tokens.constant).Set(float(v))


def author_night_inputs(stage: Usd.Stage, inputs: dict[str, float], root: str = "/World") -> None:
    """The time inputs (night.night_inputs) as constant primvars on /World: an `over`, so the
    environment layer carries them and nothing else."""
    pv = UsdGeom.PrimvarsAPI(stage.OverridePrim(root))
    for name in sorted(inputs):
        pv.CreatePrimvar(name, Sdf.ValueTypeNames.Float, UsdGeom.Tokens.constant).Set(float(inputs[name]))


def author_moon(stage: Usd.Stage, path: str, env) -> UsdLux.DistantLight | None:
    """The moon as a distant light (normalize on: intensity is lux facing it), only while it is up."""
    if env.moon_rotate_xyz_deg is None:
        return None
    moon = UsdLux.DistantLight.Define(stage, path)
    moon.CreateIntensityAttr(float(env.moon_intensity))
    moon.CreateNormalizeAttr(True)
    moon.CreateColorAttr(Gf.Vec3f(*env.moon_color))
    moon.CreateAngleAttr(float(night_moon_angle()))
    UsdGeom.Xformable(moon).AddRotateXYZOp().Set(Gf.Vec3f(*env.moon_rotate_xyz_deg))
    return moon


def night_moon_angle() -> float:
    from .environment import MOON_ANGLE_DEG
    return MOON_ANGLE_DEG


# --- streetlights -----------------------------------------------------------------------------
STREETLIGHTS = "/World/Streetlights"
PROTO = f"{STREETLIGHTS}/_Post"
LABEL = "streetlight"
POLE_COLOR = (0.16, 0.12, 0.09)          # weathered creosoted wood
METAL_COLOR = (0.30, 0.31, 0.32)         # the head's grey housing
LENS_COLOR = (0.60, 0.60, 0.58)


def _box(stage, path, size, centre, color):
    g = UsdGeom.Cube.Define(stage, path)
    g.CreateSizeAttr(1.0)
    g.CreateExtentAttr([(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)])
    g.AddTranslateOp().Set(Gf.Vec3d(*centre))
    g.AddScaleOp().Set(Gf.Vec3f(*size))
    g.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(*color)])
    return g


def author_streetlights(stage: Usd.Stage, streetlights) -> int:
    """A wooden pole with a cobra head on an arm (+X towards the road), as one class prototype,
    and one labelled instanceable reference per streetlight, its lens glowing on its photocell."""
    if not streetlights:
        return 0                                   # absent parts are not authored
    from .usd_looks import set_label
    glow = author_glow_material(stage)
    stage.CreateClassPrim(PROTO)
    h, arm = night.POLE_HEIGHT, night.ARM
    pole = _box(stage, f"{PROTO}/Pole", (0.26, 0.26, h + 0.6), (0.0, 0.0, (h + 0.6) / 2), POLE_COLOR)
    UsdPhysics.CollisionAPI.Apply(pole.GetPrim())
    _box(stage, f"{PROTO}/Arm", (arm, 0.06, 0.06), (arm / 2, 0.0, h + 0.15), METAL_COLOR)
    _box(stage, f"{PROTO}/Head", (0.70, 0.32, 0.16), (arm, 0.0, h + 0.08), METAL_COLOR)
    lens = _box(stage, f"{PROTO}/Lens", (0.52, 0.24, 0.03), (arm, 0.0, h - 0.015), LENS_COLOR)
    UsdShade.MaterialBindingAPI.Apply(lens.GetPrim()).Bind(glow)
    import math
    lens_rgb = night.kelvin_rgb(night.STREET_K)
    for sl in streetlights:
        xf = UsdGeom.Xform.Define(stage, f"{STREETLIGHTS}/Light_{sl.id:03d}")
        xf.GetPrim().GetReferences().AddInternalReference(Sdf.Path(PROTO))
        xf.GetPrim().SetInstanceable(True)
        xf.AddTranslateOp().Set(Gf.Vec3d(sl.x, sl.y, 0.0))
        xf.AddRotateZOp().Set(round(math.degrees(math.atan2(sl.facing[1], sl.facing[0])), 4))
        set_glow(xf.GetPrim(), tuple(round(c * night.STREET_NITS, 2) for c in lens_rgb), sl.schedule)
        set_label(xf.GetPrim(), LABEL)
    return len(streetlights)


def glow_drive_lamps(stage: Usd.Stage, lamps) -> None:
    """Each lit drive lantern (night.drive_lamps: (lot, Lamp)): its glow on the LampPost instance,
    whose asset's lantern glass is the Glow material (prop_kit: glow)."""
    from .scene import dressing_name, prim_path
    for lot, lamp in lamps:
        prim = stage.GetPrimAtPath(prim_path(dressing_name(lot, "LampPost")))
        if prim:
            set_glow(prim, tuple(round(c * night.PORCH_NITS, 3) for c in lamp.color), lamp.schedule)


def glow_kit(stage: Usd.Stage, prototypes: dict[str, str]) -> None:
    """Bind Glow to the glass of every kit prototype (windows, glazed doors, coach lights)."""
    glow = author_glow_material(stage)
    for proto in sorted(prototypes.values()):
        for part in stage.GetPrimAtPath(proto).GetAllChildren():      # class prims: abstract, so not in GetChildren
            if part.GetName() in GLASS_PARTS:
                UsdShade.MaterialBindingAPI.Apply(part).Bind(glow)


# --- the security cameras' night mode ---------------------------------------------------------
# Isaac Sim's per-camera exposure (omni.usd.schema.render_settings.rtx 1.0.3): an applied API on the
# camera with these attributes. Kit's auto-apply of it to cameras is "currently disabled", so it is
# applied here. Isaac 6.0 honours exposure:iso per camera on top of the global tonemapper (GPU check,
# Dec 8: 67.2 vs 0.9 mean 8-bit; docs/checks/ISAAC_NIGHT_CHECK.md); USD's core camera `exposure` it ignores.
CAMERA_EXPOSURE_API = "OmniRtxCameraExposureAPI_1"


def author_camera_night_mode(stage: Usd.Stage, cameras, stops: float, ev100: float) -> int:
    """Night mode (environment.camera_night_stops, capped by the sensor preset's rated minimum illumination): an `over` on each camera in `cameras` (paths),
    in the environment layer, raising its gain by `stops` above the scene's exposure `ev100`.
    The shutter and aperture equal Kit's global tonemapper settings (usd_author.isaac_render_settings)
    and only the ISO rises: a renderer that ignores the camera's values draws today's picture,
    never a wrong one. Isaac only: Karma has no ISO input here (USD 24.03's UsdGeomCamera has only
    `exposure`), and Karma's media exposure is set by scripts/pr_media.py. Nothing is authored when
    `stops` is 0 (daylight) or there are no cameras. Returns the cameras changed."""
    if stops <= 0 or not cameras:
        return 0
    from .usd_author import ISAAC_F_NUMBER, ISAAC_ISO, isaac_render_settings
    shutter = 1.0 / isaac_render_settings(ev100)["rtx:post:tonemap:cameraShutter"]   # as Kit reads it
    for path in sorted(cameras):
        prim = stage.OverridePrim(path)
        prim.AddAppliedSchema(CAMERA_EXPOSURE_API)
        for name, v in (("exposure:fStop", ISAAC_F_NUMBER), ("exposure:time", shutter),
                        ("exposure:iso", ISAAC_ISO * 2.0 ** stops)):
            prim.CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(round(float(v), 4))
    return len(cameras)



EXPOSURE_ATTRS = ("exposure:fStop", "exposure:time", "exposure:iso")


def clear_camera_night_mode(layer: Sdf.Layer) -> int:
    """Remove from `layer` every night-mode `over` author_camera_night_mode wrote (the API and its
    attributes), and the parent overs that leave empty, so the layer reads as if it never had them.
    Returns the cameras cleared."""
    found: list[Sdf.Path] = []
    layer.Traverse(Sdf.Path.absoluteRootPath, lambda p: found.append(p) if p.IsPrimPath() else None)
    cleared = 0
    for path in found:
        spec = layer.GetPrimAtPath(path)
        if spec is None or not spec.HasInfo("apiSchemas"):
            continue
        ops = spec.GetInfo("apiSchemas")
        if CAMERA_EXPOSURE_API not in ops.GetAddedOrExplicitItems():
            continue
        for name in EXPOSURE_ATTRS:
            if name in spec.properties:
                spec.RemoveProperty(spec.properties[name])
        rest = [i for i in ops.prependedItems if i != CAMERA_EXPOSURE_API]
        if rest or ops.appendedItems or ops.explicitItems:
            spec.SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=rest, appendedItems=list(ops.appendedItems)))
        else:
            spec.ClearInfo("apiSchemas")
        cleared += 1
        _prune_empty_overs(layer, path)
    return cleared


def _prune_empty_overs(layer: Sdf.Layer, path: Sdf.Path) -> None:
    """Remove the over at `path`, then each parent, while it holds nothing (no properties,
    children or metadata besides its specifier)."""
    while path != Sdf.Path.absoluteRootPath:
        spec = layer.GetPrimAtPath(path)
        if (spec is None or spec.specifier != Sdf.SpecifierOver or spec.properties or spec.nameChildren
                or set(spec.ListInfoKeys()) - {"specifier"}):
            return
        parent = path.GetParentPath()
        del layer.GetPrimAtPath(parent).nameChildren[spec.name]       # "/" gives the pseudo-root
        path = parent


def refresh_camera_night_mode(stage: Usd.Stage, cameras, stops: float, ev100: float) -> int:
    """Night mode for a new hour or setting in an already written environment layer (the stage's edit
    target; live.apply): clear the old overs, then author as a fresh export would."""
    clear_camera_night_mode(stage.GetEditTarget().GetLayer())
    return author_camera_night_mode(stage, cameras, stops, ev100)
