"""Isaac Sim 6.0 (inside the container): dump the library's camera sensor assets.

    /isaac-sim/python.sh sensor_asset_dump.py [/work/out/sensors]

Walks <asset root>/Isaac/Sensors (every .usd/.usda, a few folders deep) and, for every
UsdGeom.Camera prim in each, records: focal length, apertures, projection, applied API schemas
(OmniLensDistortion*), every attribute whose name mentions lens distortion, ftheta, fisheye,
projection, nominal size or optical centre, and any custom resolution hints. Output:
camera_assets.json (one row per camera prim) and a short summary.txt. Read-only: nothing is
written to the assets. Used to confirm sensors.py's Isaac-derived presets and to pick the
fisheye ones for lens-distortion presets (Cameras v2 P2).
"""
import json
import sys
import time
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import carb  # noqa: E402
import omni.client  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/work/out/sensors")
OUT.mkdir(parents=True, exist_ok=True)
DEPTH = 5
KEYS = ("lensdistortion", "ftheta", "fisheye", "projection", "nominal", "opticalcent", "k0", "p0", "resolution", "maxfov")


def log(*a):
    print("[sensors]", *a, flush=True)


def asset_root() -> str:
    try:
        from isaacsim.storage.native import get_assets_root_path
        root = get_assets_root_path()
        if root:
            return root
    except Exception as e:   # noqa: BLE001
        log("get_assets_root_path failed:", repr(e))
    return carb.settings.get_settings().get("/persistent/isaac/asset_root/default")


def walk(url: str, depth: int = 0):
    result, entries = omni.client.list(url)
    if result != omni.client.Result.OK:
        log("list failed", url, result)
        return
    for e in entries:
        child = f"{url.rstrip('/')}/{e.relative_path}"
        if e.flags & omni.client.ItemFlags.CAN_HAVE_CHILDREN and depth < DEPTH:
            yield from walk(child, depth + 1)
        elif child.lower().endswith((".usd", ".usda", ".usdc")):
            yield child


def value(v):
    try:
        json.dumps(v)
        return v
    except TypeError:
        try:
            return [list(x) if hasattr(x, "__len__") else x for x in v] if hasattr(v, "__len__") and not isinstance(v, str) else str(v)
        except Exception:   # noqa: BLE001
            return str(v)


def main():
    root = asset_root()
    sensors = f"{root}/Isaac/Sensors"
    log("asset root", root)
    rows, errors, t0 = [], [], time.time()
    for url in walk(sensors):
        try:
            st = Usd.Stage.Open(url, Usd.Stage.LoadAll)
        except Exception as e:   # noqa: BLE001
            errors.append({"file": url, "error": repr(e)})
            continue
        for prim in st.Traverse():
            if not prim.IsA(UsdGeom.Camera):
                continue
            cam = UsdGeom.Camera(prim)
            attrs = {a.GetName(): value(a.Get()) for a in prim.GetAttributes()
                     if any(k in a.GetName().lower() for k in KEYS) and a.HasAuthoredValue()}
            rows.append({
                "file": url[len(root):], "prim": str(prim.GetPath()),
                "focalLength": cam.GetFocalLengthAttr().Get(),
                "horizontalAperture": cam.GetHorizontalApertureAttr().Get(),
                "verticalAperture": cam.GetVerticalApertureAttr().Get(),
                "horizontalApertureOffset": cam.GetHorizontalApertureOffsetAttr().Get(),
                "verticalApertureOffset": cam.GetVerticalApertureOffsetAttr().Get(),
                "projection": cam.GetProjectionAttr().Get(),
                "apiSchemas": [str(s) for s in prim.GetAppliedSchemas()],
                "attributes": attrs,
                "metersPerUnit": UsdGeom.GetStageMetersPerUnit(st),
            })
        log(f"{url[len(root):]}: {sum(r['file'] == url[len(root):] for r in rows)} cameras")
    (OUT / "camera_assets.json").write_text(json.dumps({"root": root, "cameras": rows, "errors": errors}, indent=1))
    lines = [f"{r['file']} {r['prim']}: f={r['focalLength']} ap={r['horizontalAperture']}x{r['verticalAperture']} "
             f"schemas={[s for s in r['apiSchemas'] if 'Lens' in s]} attrs={sorted(r['attributes'])[:8]}" for r in rows]
    (OUT / "summary.txt").write_text(f"{len(rows)} camera prims, {len(errors)} files failed, {time.time() - t0:.0f} s\n" + "\n".join(lines))
    log(f"done: {len(rows)} camera prims, {len(errors)} errors -> {OUT}")


try:
    main()
finally:
    app.close()
