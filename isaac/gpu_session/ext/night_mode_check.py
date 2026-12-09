"""Isaac Sim 6.0 (inside the container): does a security camera's night mode show? (docs/checks/ISAAC_NIGHT_CHECK.md,
night mode; PLAN §4.6 item 6)

    /isaac-sim/python.sh night_mode_check.py <export dir> [--camera /World/Lots/Lot_0001/Cameras/Drive]
                                             [--out /work/out/night_mode]

The export is seed 7 at 9 pm (night mode is on by default: environment.usda carries, per security
camera, OmniRtxCameraExposureAPI_1 with exposure:fStop / exposure:time equal to Kit's global tonemapper
and exposure:iso = 100 * 2^camera_night_stops; manifest environment.camera_night_stops).
Five frames from the same viewpoint, each -> <out>/<variant>.png and its mean 8-bit value:
  A  night_mode   the camera as exported
  B  scene_iso    the same camera, exposure:iso set back to 100 in the session layer
  C  plain_twin   a new camera at the same transform, no exposure API (what every other camera sees)
  E  core_exposure  ISO back to 100, the gain as USD's core camera `exposure` (stops) instead: the fallback
                  if Isaac ignores the ISO (A matches B)
  D  auto_ae      the camera with OmniRtxCameraAutoExposureAPI_1 also applied (Kit's live per-camera
                  auto exposure; its attribute names, as the registry lists them, are recorded)
Also recorded: Kit's /rtx/post settings after the stage's render settings are applied (the real
auto-exposure key names), the registry's view of both camera APIs, and the render mode.
Verdict: night mode WORKS if A is clearly brighter than B (mean ratio > 2) and C matches B
(isolation: within 10 %); IGNORED if A matches B. Nothing outside --out is written (the session
layer is never saved).
"""
import json
import sys
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

args = sys.argv[1:]


def opt(name, default):
    return args[args.index(name) + 1] if name in args else default


EXPORT = Path(args[0])
CAMERA = opt("--camera", "/World/Lots/Lot_0001/Cameras/Drive")
OUT = Path(opt("--out", "/work/out/night_mode"))
OUT.mkdir(parents=True, exist_ok=True)
EXPOSURE_API, AUTO_API = "OmniRtxCameraExposureAPI_1", "OmniRtxCameraAutoExposureAPI_1"
TWIN = "/NightModeCheck/Twin"
RES = (1280, 720)
WARM = 60


def log(*a):
    print("[night_mode]", *a, flush=True)


def plain(v):
    """carb settings subtree -> JSON-safe."""
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    return v if isinstance(v, (int, float, str, bool)) or v is None else repr(v)


def registry(name):
    d = Usd.SchemaRegistry().FindAppliedAPIPrimDefinition(name)
    return None if d is None else sorted(d.GetPropertyNames())


def apply_render_settings(stage):
    """As the scene agent does (kit_commands._apply_render_settings): customLayerData 'rtx:post:tonemap:x' -> /rtx/post/tonemap/x."""
    s = carb.settings.get_settings()
    rs = dict(stage.GetRootLayer().customLayerData.get("renderSettings", {}))
    for k, v in rs.items():
        s.set("/" + k.replace(":", "/"), v)
    return rs


def grab(rep, cam_path, name):
    rp = rep.create.render_product(cam_path, RES)
    ann = rep.AnnotatorRegistry.get_annotator("rgb")
    ann.attach([rp])
    for _ in range(WARM):
        app.update()
    rep.orchestrator.step()
    img = np.asarray(ann.get_data())[..., :3]
    try:
        from PIL import Image
        Image.fromarray(img.astype(np.uint8)).save(OUT / f"{name}.png")
    except Exception as e:   # noqa: BLE001
        np.save(OUT / f"{name}.npy", img)
        log("PIL save failed, wrote .npy:", repr(e))
    ann.detach([rp])
    rp.destroy()
    mean = round(float(img.mean()), 2)
    log(name, "mean", mean)
    return mean


def main():
    import omni.replicator.core as rep
    manifest = json.loads((EXPORT / "manifest.json").read_text())
    ctx = omni.usd.get_context()
    ctx.open_stage(str(EXPORT / "scene.usda"))
    for _ in range(20):
        app.update()
    stage = ctx.get_stage()
    out = {"export": str(EXPORT), "camera": CAMERA,
           "camera_night_stops": manifest["environment"].get("camera_night_stops"),
           "exposure_ev100": manifest["environment"].get("exposure_ev100"),
           "render_settings_applied": apply_render_settings(stage),
           "rendermode": carb.settings.get_settings().get("/rtx/rendermode"),
           "registry": {EXPOSURE_API: registry(EXPOSURE_API), AUTO_API: registry(AUTO_API)}}
    cam = stage.GetPrimAtPath(CAMERA)
    out["camera_api_recognised"] = [str(s) for s in cam.GetAppliedSchemas()]
    out["camera_exposure_attrs"] = {a.GetName(): a.Get() for a in cam.GetAttributes() if a.GetName().startswith("exposure")}
    out["rtx_post"] = plain(carb.settings.get_settings().get("/rtx/post"))
    log("registry", json.dumps(out["registry"]), "recognised", out["camera_api_recognised"])
    means = {}
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        means["A_night_mode"] = grab(rep, CAMERA, "A_night_mode")
        iso = cam.GetAttribute("exposure:iso")
        iso.Set(100.0)
        means["B_scene_iso"] = grab(rep, CAMERA, "B_scene_iso")
        twin = UsdGeom.Camera.Define(stage, TWIN)
        src = UsdGeom.Camera(cam)
        twin.AddTransformOp().Set(UsdGeom.Xformable(cam).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        for a in ("focalLength", "horizontalAperture", "verticalAperture", "clippingRange"):
            v = src.GetPrim().GetAttribute(a).Get()
            if v is not None:
                twin.GetPrim().GetAttribute(a).Set(v)
        means["C_plain_twin"] = grab(rep, TWIN, "C_plain_twin")
        # E: the gain as USD's core camera `exposure` (stops) instead of ISO (the fallback if A is ignored)
        ev = src.GetExposureAttr()
        ev.Set(float(out["camera_night_stops"] or 0.0))
        means["E_core_exposure"] = grab(rep, CAMERA, "E_core_exposure")
        ev.Clear()
        iso.Clear()                                           # back to the export's night-mode ISO
        cam.AddAppliedSchema(AUTO_API)
        out["auto_api_attrs"] = {a.GetName(): a.Get() for a in cam.GetAttributes()
                                 if "auto" in a.GetName().lower() or "histogram" in a.GetName().lower()}
        means["D_auto_ae"] = grab(rep, CAMERA, "D_auto_ae")
    out["means"] = means
    a, b, c = means["A_night_mode"], means["B_scene_iso"], means["C_plain_twin"]
    works = b > 0 and a / b > 2.0
    isolated = b > 0 and abs(c - b) / b <= 0.10
    out["verdict"] = ("WORKS" if works and isolated else "WORKS BUT NOT ISOLATED: read C" if works else
                      "IGNORED (A matches B)" if b > 0 and abs(a - b) / b <= 0.10 else "UNCLEAR: read the images")
    out["core_exposure_works"] = b > 0 and means["E_core_exposure"] / b > 2.0
    (OUT / "results.json").write_text(json.dumps(out, indent=1, default=repr))
    log("verdict", out["verdict"], json.dumps(means))
    ctx.close_stage()


try:
    main()
finally:
    app.close()
