"""Images and GIFs of an exported scene for PR descriptions and the write-up.

    .venv/bin/python scripts/pr_media.py render out/x shot.png --view oblique
    .venv/bin/python scripts/pr_media.py render out/x top.png --view top --center 40 -60 --width 120
    .venv/bin/python scripts/pr_media.py render out/x lot.png --view top --frame /World/Lots/Lot_0006 --margin 1.6
    .venv/bin/python scripts/pr_media.py render out/x door.png --view /World/Lots/Lot_0006/Cameras/FrontDoor
    .venv/bin/python scripts/pr_media.py render out/x street.png --view "eye=160,-45,1.7;look=160,0,3"
    .venv/bin/python scripts/pr_media.py render out/x t12.png --view oblique --center 40 -60 --width 60 --time 12
    .venv/bin/python scripts/pr_media.py gif day.gif a.png b.png c.png --fps 1.5

Renders with Karma (husk) through a small wrapper stage that sublayers the scene and
adds the viewing camera, so the scene files are never touched. A scene exported before
Environment existed has no lights; the wrapper then adds the default Environment's sun
and sky (3 pm, Oct 15) so every PR is lit the same way. Lights are in real-world units, so
the camera gets the Karma exposure for the scene's metered EV (manifest.json; scenes exported
before real-world units have none and render at exposure 0, as they always did). Karma leaves the sky transparent
(the dome lights the scene but isn't drawn), so each image is laid over the scene's sky colour
(manifest.json's sky_display; the default Environment's for a scene without one).
GIFs use ffmpeg.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdRender

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from neighborhood.environment import SUN_ANGLE_DEG, karma_exposure, plan_environment  # noqa: E402
from neighborhood.husk import run_husk  # noqa: E402
from neighborhood.params import LayoutParams  # noqa: E402

RENDER_TIMEOUT = 1800       # s: a still takes minutes even on a loaded machine; a hung Karma never ends (neighborhood.husk)
VIEW_CAM = "/MediaCamera"
SETTINGS = "/Render/MediaSettings"
# Media stills are for review, not final frames (render policy, Dec 7): small, few samples, denoised.
RES = (960, 540)            # px: wide shots; close-ups use CLOSE_RES
CLOSE_RES = (640, 640)
PIXEL_SAMPLES = 6           # husk's own default is 128
# Oblique view: the camera sits OBLIQUE_RANGE x width from the target, looking north and
# OBLIQUE_PITCH degrees down (0.8 w back, 0.5 w up: the house-cluster view every PR used). A
# lower pitch brings the horizon and sky into frame (dusk, overcast).
OBLIQUE_RANGE = math.hypot(0.8, 0.5)
OBLIQUE_PITCH = math.degrees(math.atan2(0.5, 0.8))     # 32.0
DENOISER = ""               # off: "oidn" (Intel Open Image Denoise, ships with Houdini) is wired through
                            # karma:global:imagefilter but not yet checked to take effect in husk


def _wrapper(scene: Path, view: str, center, width: float, res, denoiser: str = DENOISER,
             pitch: float = OBLIQUE_PITCH) -> tuple[Path, str]:
    """A stage that sublayers the scene and adds the camera (and lights, if it has none) and the
    render settings husk uses (SETTINGS: the denoiser)."""
    tmp = Path(tempfile.mkdtemp(prefix="pr_media_")) / "view.usda"
    st = Usd.Stage.CreateNew(str(tmp))
    st.GetRootLayer().subLayerPaths.append(str(scene.resolve()))
    tcps = Sdf.Layer.FindOrOpen(str(scene)).timeCodesPerSecond
    st.SetTimeCodesPerSecond(tcps)          # else the scene's time samples are rescaled to USD's default 24
    st.SetFramesPerSecond(tcps)             # one husk frame = one time code
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    if view.startswith("/"):
        cam_path = view
    else:
        cam = UsdGeom.Camera.Define(st, VIEW_CAM)
        aspect = res[0] / res[1]
        if view.startswith("eye="):                                # eye=x,y,z;look=x,y,z: a person's view, 35 mm lens
            parts = dict(kv.split("=") for kv in view.split(";"))
            eye, at = (Gf.Vec3d(*map(float, parts[k].split(","))) for k in ("eye", "look"))
            cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, at, Gf.Vec3d(0, 0, 1)).GetInverse())
            cam.CreateFocalLengthAttr(24.0)
            cam.CreateHorizontalApertureAttr(36.0)
            cam.CreateVerticalApertureAttr(36.0 / aspect)
        elif view == "top":
            cam.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
            cam.CreateHorizontalApertureAttr(width * 10)          # orthographic apertures: tenths of a unit
            cam.CreateVerticalApertureAttr(width * 10 / aspect)
            UsdGeom.Xformable(cam).AddTranslateOp().Set(Gf.Vec3d(center[0], center[1], 300))
        else:                                                   # oblique: from the south, looking north-down
            target = Gf.Vec3d(center[0], center[1] + 0.05 * width, 0)
            p = math.radians(pitch)
            eye = target + OBLIQUE_RANGE * width * Gf.Vec3d(0, -math.cos(p), math.sin(p))
            look = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1))
            cam.AddTransformOp().Set(look.GetInverse())
            cam.CreateFocalLengthAttr(30.0)
            cam.CreateHorizontalApertureAttr(36.0)
            cam.CreateVerticalApertureAttr(36.0 / aspect)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.5, 20000))   # far enough for the surroundings, from any framing
        cam_path = VIEW_CAM
    ev = json.loads((scene.parent / "manifest.json").read_text()).get("environment", {}).get("exposure_ev100") \
        if (scene.parent / "manifest.json").exists() else None
    if not scene_has_lights(st):
        env = plan_environment(LayoutParams())
        ev = env.exposure_ev100
        sky = UsdLux.DomeLight.Define(st, "/MediaLights/Sky")
        sky.CreateIntensityAttr(env.sky_intensity)
        sky.CreateColorAttr(Gf.Vec3f(*env.sky_color))
        sun = UsdLux.DistantLight.Define(st, "/MediaLights/Sun")
        sun.CreateIntensityAttr(env.sun_intensity)
        sun.CreateNormalizeAttr(True)
        sun.CreateColorAttr(Gf.Vec3f(*env.sun_color))
        sun.CreateAngleAttr(SUN_ANGLE_DEG)
        UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(*env.sun_rotate_xyz_deg))
    if ev is not None:     # over the scene's camera too: the wrapper's opinion is the stronger one
        UsdGeom.Camera(st.OverridePrim(cam_path)).CreateExposureAttr(karma_exposure(ev))
    rs = UsdRender.Settings.Define(st, SETTINGS)
    rs.CreateCameraRel().SetTargets([cam_path])
    # Karma's image filter (soho/parameters/BRAY_HdKarma_Global.ds); no N/albedo inputs: the
    # wrapper renders beauty only.
    filters = [["denoise", {"engine": denoiser, "use_n_input": False, "use_albedo_input": False}]] if denoiser else []
    rs.GetPrim().CreateAttribute("karma:global:imagefilter", Sdf.ValueTypeNames.String).Set(json.dumps(filters))
    st.GetRootLayer().Save()
    return tmp, cam_path


def scene_has_lights(stage: Usd.Stage) -> bool:
    return any(p.IsA(UsdLux.DistantLight) or p.IsA(UsdLux.DomeLight) for p in stage.Traverse())


def framing(scene: Path, prim: str, margin: float) -> tuple[tuple[float, float], float]:
    """Centre and width (metres) that frame a prim's world bounding box."""
    st = Usd.Stage.Open(str(scene))
    p = st.GetPrimAtPath(prim)
    if not p:
        raise SystemExit(f"no prim {prim} in {scene}")
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])  # what Karma draws
    box = box.ComputeWorldBound(p).ComputeAlignedRange()
    lo, hi = box.GetMin(), box.GetMax()
    return ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2), margin * max(hi[0] - lo[0], hi[1] - lo[1])


def render(scene_dir: Path, out: Path, view: str, center, width: float, res=RES, time: float = 0.0,
           threads: int = 0, timeout: float = RENDER_TIMEOUT, samples: int = PIXEL_SAMPLES,
           denoiser: str = DENOISER, pitch: float = OBLIQUE_PITCH) -> None:
    """`time`: seconds into the animation (agents move; everything else is static). `threads`:
    husk threads (0: every core). `timeout`: seconds before husk is killed (neighborhood.husk).
    `samples`: pixel samples; `denoiser`: Karma denoise engine, "" for none."""
    wrapper, cam = _wrapper(scene_dir / "scene.usda", view, center, width, res, denoiser, pitch)
    out.parent.mkdir(parents=True, exist_ok=True)
    tcps = Sdf.Layer.FindOrOpen(str(scene_dir / "scene.usda")).timeCodesPerSecond
    try:
        run = run_husk(["--settings", SETTINGS, "--camera", cam, "-p", str(samples), "--res", str(res[0]), str(res[1]), "--frame", f"{time * tcps:g}",
                        "--threads", str(threads), "-o", str(out), str(wrapper)], timeout)
    finally:
        shutil.rmtree(wrapper.parent, ignore_errors=True)
    if run.returncode != 0 or not out.exists():
        raise SystemExit(f"husk failed:\n{run.stdout}\n{run.stderr}")
    over_sky(out, scene_dir)
    print(f"wrote {out}")


def over_sky(image: Path, scene_dir: Path | None = None) -> None:
    """Fill the transparent sky with the scene's sky as the camera sees it (the manifest's
    sky_display), or the default Environment's for a scene without one (display sRGB)."""
    man = scene_dir / "manifest.json" if scene_dir is not None else None
    lin = json.loads(man.read_text()).get("environment", {}).get("sky_display") if man and man.exists() else None
    lin = lin or plan_environment(LayoutParams()).sky_display
    srgb = [round(255 * (12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055)) for c in lin]
    tmp = image.with_suffix(".sky.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(image), "-f", "lavfi", "-i",
                    "color=c=0x{:02X}{:02X}{:02X}".format(*srgb), "-filter_complex",
                    "[1][0]scale2ref[bg][img];[bg][img]overlay=format=auto,format=rgb24", "-frames:v", "1", str(tmp)],
                   check=True)
    tmp.replace(image)


def gif(out: Path, frames: list[Path], fps: float, width: int) -> None:
    """Palette-optimised GIF: small files, no banding."""
    with tempfile.TemporaryDirectory() as d:
        for i, f in enumerate(frames):
            shutil.copy(f, Path(d) / f"f{i:03d}.png")
        scale = f"fps={fps},scale={width}:-1:flags=lanczos"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{d}/f%03d.png",
                        "-vf", f"{scale},split[a][b];[a]palettegen[p];[b][p]paletteuse", "-loop", "0", str(out)],
                       check=True)
    print(f"wrote {out}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render")
    r.add_argument("scene_dir", type=Path)
    r.add_argument("out", type=Path)
    r.add_argument("--view", default="oblique", help="top | oblique | a camera prim path in the scene | eye=x,y,z;look=x,y,z")
    r.add_argument("--center", type=float, nargs=2, default=(0.0, 0.0), metavar=("X", "Y"))
    r.add_argument("--width", type=float, default=620.0, help="metres across (top), or framing distance (oblique)")
    r.add_argument("--frame", help="centre and size the shot on this prim (overrides --center/--width)")
    r.add_argument("--margin", type=float, default=1.3, help="with --frame: shot width / prim size")
    r.add_argument("--res", type=int, nargs=2, default=RES, help=f"pixels (close-ups: {CLOSE_RES[0]} {CLOSE_RES[1]})")
    r.add_argument("--samples", type=int, default=PIXEL_SAMPLES, help="pixel samples (husk's own default: 128)")
    r.add_argument("--denoiser", default=DENOISER, help='Karma denoise engine: oidn, optix, or "" for none (default; oidn unverified)')
    r.add_argument("--pitch", type=float, default=OBLIQUE_PITCH,
                   help=f"oblique: degrees below the horizon the camera looks (default {OBLIQUE_PITCH:.0f}; ~12 shows the sky)")
    r.add_argument("--time", type=float, default=0.0, help="seconds into the animation (cars and people move)")
    r.add_argument("--threads", type=int, default=0, help="husk threads (0: every core)")
    k = sub.add_parser("sky", help="lay existing renders over the sky colour")
    k.add_argument("images", type=Path, nargs="+")
    k.add_argument("--scene", type=Path, help="the renders' scene folder: its own sky (default: 3 pm, Oct 15)")
    g = sub.add_parser("gif")
    g.add_argument("out", type=Path)
    g.add_argument("frames", type=Path, nargs="+")
    g.add_argument("--fps", type=float, default=1.5)
    g.add_argument("--width", type=int, default=800)
    a = ap.parse_args(argv)
    if a.cmd == "render":
        if a.frame:
            a.center, a.width = framing(a.scene_dir / "scene.usda", a.frame, a.margin)
        render(a.scene_dir, a.out, a.view, a.center, a.width, a.res, a.time, a.threads,
               samples=a.samples, denoiser=a.denoiser, pitch=a.pitch)
    elif a.cmd == "sky":
        for f in a.images:
            over_sky(f, a.scene)
    else:
        gif(a.out, a.frames, a.fps, a.width)
    return 0


if __name__ == "__main__":
    sys.exit(main())
