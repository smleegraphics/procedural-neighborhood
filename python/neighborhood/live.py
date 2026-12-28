"""Live settings: the ones a running Isaac Sim can change without Houdini.

A setting is LIVE when changing it rewrites only the environment layer (time of day, weather)
or the security layer (the cameras), plus the sky image, scene.usda's exposure metadata and the
manifest's camera/environment fields. Every other setting is STRUCTURAL: regenerate with
Houdini, then reload the scene. `params.LIVE` lists the live ones; the export-diff test
(tests/test_live.py) proves each claim by exporting twice.

This module is the one place those layers' contents are authored from: the USD export calls
the same functions (neighborhood_houdini.export), so a live change gives exactly what a fresh
export at the new value would. No Houdini here: the scene agent runs it next to the scene's
files and Isaac picks the rewritten layers up (isaac/exts/neighborhood.agent).
"""
from __future__ import annotations

import json
from pathlib import Path

from types import SimpleNamespace

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

from .cameras import Camera
from .params import LIVE, LayoutParams
from .plan import stage_result
from .exr import encode_rgb
from .night import night_inputs
from .night_usd import author_moon, author_night_inputs, refresh_camera_night_mode
from .scene import (HAZED, LAYERS, MANIFEST_FILE, MOON, ROOT, SCENE_FILE, SKY, SUN, _cameras, _environment, camera_name,
                    prim_path)
from .sensors import sensor
from .usd_author import (ISAAC_LIGHT_RULES, ISAAC_LIGHT_RULES_ATTR, author_camera, author_haze_color,
                         author_isaac_render_settings, author_sky_texture)

SECURITY = LAYERS["security"]
ENVIRONMENT = LAYERS["environment"]
SKY_DIR = "assets/environment"
# The Sun as nbhd::usd_export's Distant Light LOP makes it (static attributes), for a live change
# that brings the sun up in a scene exported after dark. The export's own lights still come from
# the LOP (moving them into Python, so this goes: docs/IDEAS.md); test_live checks the two agree.
SUN_STATIC = {"houdini:clippingRange": (Sdf.ValueTypeNames.Float2, Gf.Vec2f(0.001, 10000)),
              "houdini:guidescale": (Sdf.ValueTypeNames.Float, 1.0),
              "houdini:inviewermenu": (Sdf.ValueTypeNames.Bool, True),
              "inputs:diffuse": (Sdf.ValueTypeNames.Float, 1.0),
              "inputs:enableColorTemperature": (Sdf.ValueTypeNames.Bool, False),
              "inputs:exposure": (Sdf.ValueTypeNames.Float, 0.0),
              "inputs:normalize": (Sdf.ValueTypeNames.Bool, True),
              "inputs:specular": (Sdf.ValueTypeNames.Float, 1.0)}
SUN_SCHEMAS = ["HoudiniViewportLightAPI", "HoudiniViewportGuideAPI"]


def author_security(stage: Usd.Stage, cameras: list[Camera]) -> None:
    """The security layer's contents: one UsdGeom.Camera per planned camera."""
    for c in cameras:
        author_camera(stage, prim_path(camera_name(c.lot, c.name)), c.matrix, c.focal_length_mm, c.aperture_mm,
                      sensor(c.sensor).lens(c.focal_length_mm))


def _new_layer(path: Path) -> tuple[Sdf.Layer, Usd.Stage]:
    """An empty layer with the scene's stage metadata, as every exported layer has."""
    layer = Sdf.Layer.CreateAnonymous(path.suffix)
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(60)
    stage.SetFramesPerSecond(60)
    stage.SetDefaultPrim(stage.DefinePrim(ROOT))
    return layer, stage


def _write(layer: Sdf.Layer, path: Path) -> None:
    """Replace the file whole, in the canonical order the export saves binary layers in (so the
    bytes equal a fresh export's: usd_canonical): write a sibling, then rename, so a reader that
    has the old file mapped (Isaac) keeps reading the old one until it syncs."""
    canonical = Sdf.Layer.CreateAnonymous(".usda")
    if not canonical.ImportFromString(layer.ExportToString()):
        raise RuntimeError(f"could not re-read the new {path.name}")
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
    if not canonical.Export(str(tmp)):
        raise RuntimeError(f"could not write {tmp}")
    tmp.replace(path)


def check_live(changes: dict) -> None:
    structural = sorted(set(changes) - {name for names in LIVE.values() for name in names})
    if structural:
        raise ValueError(f"not live (regenerate with Houdini, then load the scene): {', '.join(structural)}")


def apply(scene: Path, changes: dict) -> dict:
    """Change live settings of an exported scene in place: rewrite its live layers and the
    manifest as a fresh export with those settings would. Returns what changed:
    {"params": {...}, "layers": [file names rewritten], "manifest": [fields updated]}."""
    check_live(changes)
    scene = Path(scene)
    manifest = json.loads((scene / MANIFEST_FILE).read_text())
    old = LayoutParams.from_dict(manifest["params"])
    new = old.replace(**changes)                   # validates the values
    changed = {k: v for k, v in changes.items() if getattr(old, k) != v}
    out = {"params": changed, "layers": [], "manifest": []}
    if not changed:
        return out
    if set(changed) & set(LIVE["security"]):
        cams = stage_result(new, "cameras")
        layer, stage = _new_layer(scene / SECURITY)
        author_security(stage, cams)
        _write(layer, scene / SECURITY)
        out["layers"].append(SECURITY)
        update_manifest_cameras(manifest, cams)
        out["manifest"] += ["lots[].cameras", "counts.cameras"]
    if set(changed) & set(LIVE["environment"]):
        env = stage_result(new, "environment")
        sky = write_sky(scene, env)
        layer = Sdf.Layer.OpenAsAnonymous(str(scene / ENVIRONMENT))
        update_environment(layer, env, new.hour, sky)
        refresh_night_mode(layer, manifest, new, env)
        _write(layer, scene / ENVIRONMENT)
        root = Sdf.Layer.OpenAsAnonymous(str(scene / SCENE_FILE))
        author_isaac_render_settings(root, env.exposure_ev100)     # Kit's exposure: the root layer's metadata
        _write(root, scene / SCENE_FILE)
        out["layers"] += [ENVIRONMENT, SCENE_FILE]
        manifest["environment"] = _environment(SimpleNamespace(environment=env, params=new))
        manifest["environment"]["sky_texture"] = sky
        out["manifest"].append("environment")
        out["local_time"] = env.local_time
    elif set(changed) & set(LIVE["security"]) and new.camera_night_mode:
        # the cameras' night mode lives in the environment layer: rewrite it only if the new
        # cameras or sensor change it (another preset's gain limit, other camera paths)
        layer = Sdf.Layer.OpenAsAnonymous(str(scene / ENVIRONMENT))
        before = layer.ExportToString()
        refresh_night_mode(layer, manifest, new, stage_result(new, "environment"))
        if layer.ExportToString() != before:
            _write(layer, scene / ENVIRONMENT)
            out["layers"].append(ENVIRONMENT)
    manifest["params"] = new.to_dict()
    out["manifest"].append("params")
    (scene / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return out


def refresh_night_mode(layer: Sdf.Layer, manifest: dict, params: LayoutParams, env) -> None:
    """The security cameras' night-mode overs in the environment layer (night_usd), as a fresh export
    writes them for these settings: the manifest's cameras, the sensor preset's gain limit, the hour."""
    cams = [c["prim"] for lot in manifest.get("lots", []) for c in lot.get("cameras", {}).values()] \
        if params.camera_night_mode else []
    refresh_camera_night_mode(Usd.Stage.Open(layer), cams,
                              env.camera_night_stops(sensor(params.camera_sensor).min_lux), env.exposure_ev100)


def update_manifest_cameras(manifest: dict, cams: list[Camera]) -> None:
    """The manifest's camera fields, as scene.manifest writes them for these cameras."""
    by_lot: dict[int, list[Camera]] = {}
    for c in cams:
        by_lot.setdefault(c.lot, []).append(c)
    for lot in manifest["lots"]:
        if lot["id"] in by_lot:
            lot["cameras"] = _cameras(by_lot[lot["id"]])
        else:
            lot.pop("cameras", None)
    manifest["counts"]["cameras"] = len(cams)


# ---------------------------------------------------------------- environment (time of day, weather, night)

def write_sky(scene: Path, env) -> str:
    """The dome's image for this environment, named by its content (so Isaac, which caches
    textures by path, loads the new one); older live skies are removed. Returns its scene path."""
    import hashlib
    data = encode_rgb(np.asarray(env.sky_image()))
    rel = f"{SKY_DIR}/sky_{hashlib.sha256(data).hexdigest()[:16]}.exr"
    (scene / SKY_DIR).mkdir(parents=True, exist_ok=True)
    for old in (scene / SKY_DIR).glob("sky_*.exr"):
        if old.name != Path(rel).name:
            old.unlink()
    if not (scene / rel).exists():
        (scene / rel).write_bytes(data)
    return rel


def _sun_matrix(rotate_xyz) -> Gf.Matrix4d:
    rx, ry, rz = rotate_xyz
    r = (Gf.Rotation(Gf.Vec3d(1, 0, 0), rx) * Gf.Rotation(Gf.Vec3d(0, 1, 0), ry) * Gf.Rotation(Gf.Vec3d(0, 0, 1), rz))
    return Gf.Matrix4d().SetRotate(r)


def update_environment(layer: Sdf.Layer, env, hour: float, sky: str) -> None:
    """Rewrite the environment layer's time-dependent contents for `env` (environment.plan_environment):
    the sky dome's level and image, the sun (absent below the horizon), the moon, the haze over
    and the night materials' time inputs: what the export authors in that layer (its LOPs and
    cook_sky_look_lop) for these settings."""
    stage = Usd.Stage.Open(layer)
    sky_light = UsdLux.DomeLight(stage.GetPrimAtPath(prim_path(SKY)))
    sky_light.GetIntensityAttr().Set(float(env.sky_intensity))
    author_sky_texture(stage, prim_path(SKY), f"./{sky}")
    sun_path = prim_path(SUN)
    if env.sun_rotate_xyz_deg is None:
        stage.RemovePrim(sun_path)
    else:
        if not stage.GetPrimAtPath(sun_path):
            prim = UsdLux.DistantLight.Define(stage, sun_path).GetPrim()
            prim.SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=SUN_SCHEMAS))
            for name, (kind, value) in SUN_STATIC.items():
                prim.CreateAttribute(name, kind).Set(value)
            prim.CreateAttribute(ISAAC_LIGHT_RULES_ATTR, Sdf.ValueTypeNames.Int, custom=True).Set(ISAAC_LIGHT_RULES)
        sun = UsdLux.DistantLight(stage.GetPrimAtPath(sun_path))
        sun.CreateIntensityAttr().Set(float(env.sun_intensity))
        sun.CreateColorAttr().Set(Gf.Vec3f(*env.sun_color))
        sun.CreateAngleAttr().Set(float(env.sun_angle_deg))
        xf = UsdGeom.Xformable(sun.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(_sun_matrix(env.sun_rotate_xyz_deg))
    stage.RemovePrim(prim_path(MOON))
    moon = author_moon(stage, prim_path(MOON), env)
    if moon:
        moon.GetPrim().CreateAttribute(ISAAC_LIGHT_RULES_ATTR, Sdf.ValueTypeNames.Int, custom=True).Set(ISAAC_LIGHT_RULES)
    author_haze_color(stage, prim_path(HAZED), env.haze_color)
    author_night_inputs(stage, night_inputs(env, hour), ROOT)


# ---------------------------------------------------------------- named times, from the sun

# The sun's elevation that names a time of day (degrees). Dusk: the sky still glows and the
# lights are coming on (night.ON_DEG starts at -2°). Night: the end of nautical twilight, a dark
# sky with every light on.
SUN_AT = {"sunrise": 0.0, "sunset": 0.0, "dusk": -2.0, "night": -12.0}


def sun_hours(month: int, day: int) -> dict[str, float]:
    """Local hours (to the minute) of sunrise, solar noon, sunset, dusk and night on that date,
    found from the sun model the scene is lit by (environment.sun_position), not a table."""
    import datetime
    from .environment import TIMEZONE, YEAR, sun_position
    date = datetime.date(YEAR, month, day)

    def el(minute: int) -> float:
        t = datetime.datetime(date.year, date.month, date.day, minute // 60, minute % 60, tzinfo=TIMEZONE)
        return sun_position(t)[1]

    els = [el(m) for m in range(24 * 60)]
    noon = max(range(len(els)), key=els.__getitem__)

    def crossing(target: float, rising: bool) -> int:
        span = range(0, noon) if rising else range(noon, len(els) - 1)
        for m in span:
            a, b = els[m], els[m + 1]
            if (a < target <= b) if rising else (a >= target > b):
                return m + 1
        raise ValueError(f"the sun doesn't reach {target}° on {month}/{day}")

    out = {"sunrise": crossing(SUN_AT["sunrise"], True), "noon": noon,
           **{k: crossing(SUN_AT[k], False) for k in ("sunset", "dusk", "night")}}
    return {k: round(m / 60, 4) for k, m in out.items()}


def has_night_lights(scene: Path) -> bool:
    """Whether the scene was exported with the night system (night_usd: the Glow material its
    windows, lamps and pools read). Scenes exported before it only darken at night: a time
    change can't add lights, which are structural (re-export)."""
    from .night_usd import GLOW
    stage = Usd.Stage.Open(str(Path(scene) / SCENE_FILE), Usd.Stage.LoadNone)
    return bool(stage.GetPrimAtPath(GLOW))
