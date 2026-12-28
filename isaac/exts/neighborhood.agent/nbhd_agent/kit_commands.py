"""The scene agent's commands inside Isaac Sim (Kit main thread). Each is a generator: `yield` = one frame.

Sources for each Kit call (anything without one is UNVERIFIED on Isaac Sim 6.0; the GPU probe,
scripts/isaac/agent_probe.py, checks them):
- omni.usd.get_context().open_stage / get_stage_loading_status: isaac_probe/run_probes.py (feat/isaac-check), sessions 3-5
- get_active_viewport().camera_path, capture_viewport_to_file: Dec 7 tree/MDL probes on isaac-s2-gcp
- UsdGeom.Imageable.MakeInvisible/MakeVisible: Dec 6 fps ablation runner (SetActive on SkelRoots segfaulted Kit)
- carb.settings set("/rtx/..."): Dec 7 path-traced fps runner; the tonemap keys themselves are UNVERIFIED
Viewing edits (camera, visibility) go to the session layer, so the scene files on disk never change.
Live setting changes are made on disk by the agent (live.py) and mirrored into the open layers
in memory by refresh_layers (never saved from Kit).
"""
from __future__ import annotations

import base64
import json
import os
import tempfile
import time
from pathlib import Path

import carb
import omni.usd
from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
from pxr import Gf, Sdf, Usd, UsdGeom

from .channel import frames
from .layer_sync import refresh_files, structural_changes

GROUPS = {   # set_visible groups -> prims (docs/PLAN.md §3 USD layout)
    "traffic": ["/World/Traffic"],
    "people": ["/World/Pedestrians"],
    "parked_cars": "lots:ParkedCars",
    "trees": ["/World/Vegetation"],
    "surroundings": ["/World/Surroundings"],
}
FREE_CAM = "/AgentCam"
RENDER_SETTINGS_KEY = "renderSettings"   # scene.usda customLayerData (neighborhood.usd_author)
OUT = Path(tempfile.gettempdir()) / "nbhd_agent"


def _ctx():
    return omni.usd.get_context()


def _stage() -> Usd.Stage:
    st = _ctx().get_stage()
    if st is None:
        raise RuntimeError("no stage open")
    return st


def _scene_dir() -> Path:
    return Path(_stage().GetRootLayer().realPath).parent


def _manifest() -> dict:
    p = _scene_dir() / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _session():
    return Usd.EditContext(_stage(), _stage().GetSessionLayer())


def scene_info(_a):
    st = _ctx().get_stage()
    if st is None:
        return {"scene": None}
    yield from ()
    root = st.GetRootLayer()
    env = [s for s in root.subLayerPaths if os.path.basename(s).startswith("environment")]
    vp = get_active_viewport()
    return {"scene": root.realPath, "environment": env[0] if env else None,
            "camera": str(vp.camera_path) if vp else None}


def open_scene(a):
    """Open a scene; wait for loading to finish or the deadline (the client watches frame_age for a hang)."""
    path = a["path"]
    if not os.path.exists(path):
        return {"ok": False, "error": f"no file {path} on the Isaac machine (sync it first)"}
    yield from frames(2)
    t = time.monotonic()
    deadline = t + float(a.get("load_timeout_s", 600))
    # Kit refuses an open while its UsdContext is busy (e.g. its own startup stage still opening:
    # "UsdContext busy", Dec 8). open_stage then returns False (omni.usd UsdContext.open_stage -> bool;
    # UNVERIFIED on 6.0, hence the stage check below either way): try again each frame until the deadline.
    while _ctx().open_stage(path) is False:
        if time.monotonic() > deadline:
            return {"ok": False, "error": "Isaac stayed busy (UsdContext busy) and would not open the scene"}
        yield from frames(10)
    while True:
        _, loaded, total = _ctx().get_stage_loading_status()
        if total == 0 or loaded >= total:
            break
        if time.monotonic() > deadline:
            return {"ok": False, "error": "stage loading did not finish", "loaded": loaded, "total": total}
        yield
    yield from frames(int(a.get("settle_frames", 10)))
    st = _ctx().get_stage()
    opened = st.GetRootLayer().realPath if st is not None else None
    if not opened or os.path.realpath(opened) != os.path.realpath(path):
        return {"ok": False, "error": f"asked to open {path}, but the open stage is {opened or 'none'}"}
    _apply_render_settings(_stage().GetRootLayer().customLayerData.get("renderSettings", {}))
    return {"ok": True, "scene": path, "open_s": round(time.monotonic() - t, 1)}


def list_cameras(a):
    yield from ()
    st = _stage()
    under = a.get("under", "/World")
    root = st.GetPrimAtPath(under)
    if not root:
        return {"ok": False, "error": f"no prim {under}"}
    cams = [str(p.GetPath()) for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Camera)]
    return {"count": len(cams), "cameras": cams[: int(a.get("limit", 500))]}


def describe_camera(a):
    """The manifest's record for a camera prim (what it guards, lens, position)."""
    yield from ()
    for lot in _manifest().get("lots", []):
        for name, cam in (lot.get("cameras") or {}).items():
            if cam.get("prim") == a["camera"]:
                return {"lot": lot.get("id"), "name": name, **{k: cam[k] for k in cam if k != "sensor"},
                        "sensor": (cam.get("sensor") or {}).get("label")}
    return {"ok": False, "error": f"{a['camera']} is not in this scene's manifest"}


def show_camera(a):
    p = _stage().GetPrimAtPath(a["camera"])
    if not p or not p.IsA(UsdGeom.Camera):
        return {"ok": False, "error": f"no camera at {a['camera']}"}
    vp = get_active_viewport()
    vp.camera_path = a["camera"]
    yield from frames(2)
    return {"ok": str(vp.camera_path) == a["camera"], "camera": str(vp.camera_path)}


def render(a):
    """Capture the active viewport to a PNG (optionally returned base64), after `settle_frames` frames."""
    vp = get_active_viewport()
    if a.get("camera"):
        vp.camera_path = a["camera"]
    yield from frames(int(a.get("settle_frames", 30)))       # RTX accumulates after a change
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (a.get("name") or f"render_{int(time.time() * 1000)}.png")
    if path.exists():
        path.unlink()
    t = time.monotonic()
    capture_viewport_to_file(vp, str(path))
    while not (path.exists() and path.stat().st_size > 0):  # the capture lands a few frames later
        if time.monotonic() - t > float(a.get("capture_timeout_s", 30)):
            return {"ok": False, "error": "viewport capture timed out", "path": str(path)}
        yield
    yield from frames(2)                                      # let the writer finish the file
    r = {"path": str(path), "camera": str(vp.camera_path), "capture_s": round(time.monotonic() - t, 2)}
    if a.get("return_image", True):
        r["png_base64"] = base64.b64encode(path.read_bytes()).decode()
    return r


def _apply_render_settings(rs: dict) -> dict:
    """Kit stores render settings as 'rtx:post:tonemap:x' in customLayerData; live, they are '/rtx/post/tonemap/x'."""
    s = carb.settings.get_settings()
    out = {}
    for k, v in (rs or {}).items():
        key = "/" + k.replace(":", "/")
        s.set(key, float(v))
        out[key] = s.get(key)
    return out


def refresh_layers(a):
    """A live change rewrote some of the scene's layer files (python/neighborhood/live.py): bring
    the open layers up to date by editing only what differs (layer_sync), then apply the root
    layer's render settings (exposure) if scene.usda was among them. No reload, no resync of the
    rest of the scene."""
    st = _stage()
    t = time.monotonic()
    by_name = {Path(l.realPath).name: l for l in st.GetLayerStack(includeSessionLayers=False) if l.realPath}
    root = Path(st.GetRootLayer().realPath).name
    structural = structural_changes(by_name, a["files"], root=root)
    if structural:                       # prims come or go (a light): reopen, keeping the view (structural_changes)
        r = yield from _reopen_keeping_view(st.GetRootLayer().realPath, a)
        return {**r, "how": "reopened (prims added or removed)", "structural": structural,
                "sync_s": round(time.monotonic() - t, 3)}
    try:
        out = refresh_files(by_name, a["files"], root=root)     # the root layer: its render settings only
    except KeyError as e:
        return {"ok": False, "error": str(e.args[0])}
    for name, counts in out.items():
        fresh = counts.pop("fresh")
        if name == root:
            counts["render_settings"] = _apply_render_settings(dict(fresh.customLayerData.get(RENDER_SETTINGS_KEY, {})))
    sync_s = round(time.monotonic() - t, 3)
    t = time.monotonic()
    yield from frames(int(a.get("settle_frames", 5)))
    return {"layers": out, "sync_s": sync_s, "settle_s": round(time.monotonic() - t, 3)}


def _reopen_keeping_view(path: str, a: dict):
    """Reopen the scene from its files and put back what the agent had set on the view: the prims
    it hid (set_visible: visibility in the session layer under /World; Kit's own session content,
    such as /Render, is left to Kit) and the viewport's camera."""
    st = _stage()
    hidden = []                       # read the session layer's own specs, not the (huge) composed scene

    def find(path):
        spec = st.GetSessionLayer().GetAttributeAtPath(path)
        if path.IsPropertyPath() and path.name == "visibility" and str(path).startswith("/World/") \
                and spec is not None and spec.default == UsdGeom.Tokens.invisible:
            hidden.append(str(path.GetPrimPath()))
    st.GetSessionLayer().Traverse(Sdf.Path("/World"), find)
    vp = get_active_viewport()
    camera = str(vp.camera_path) if vp else None
    r = yield from open_scene({"path": path, "load_timeout_s": a.get("load_timeout_s", 600)})
    if not r.get("ok"):
        return r
    st = _stage()
    with _session():
        for p in hidden:
            prim = st.GetPrimAtPath(p)
            if prim:
                UsdGeom.Imageable(prim).MakeInvisible()
    if camera and st.GetPrimAtPath(camera) and vp:
        vp.camera_path = camera
    yield from frames(int(a.get("settle_frames", 5)))
    return {"layers": {}, "reopen_s": r.get("open_s"), "restored": {"hidden": len(hidden), "camera": camera}}


def set_visible(a):
    group = a["group"]
    target = GROUPS.get(group)
    if target is None:
        return {"ok": False, "error": f"unknown group {group!r}", "groups": sorted(GROUPS)}
    st = _stage()
    if isinstance(target, str):                                # "lots:<Child>": that child under every lot
        child = target.split(":", 1)[1]
        lots = st.GetPrimAtPath("/World/Lots")
        prims = [c.GetChild(child) for c in (lots.GetChildren() if lots else [])]
    else:
        prims = [st.GetPrimAtPath(p) for p in target]
    prims = [p for p in prims if p]
    with _session():
        for p in prims:
            im = UsdGeom.Imageable(p)
            im.MakeVisible() if a["visible"] else im.MakeInvisible()
    yield from frames(2)
    return {"group": group, "visible": a["visible"], "prims": len(prims)}


def fly(a):
    """Move a free camera through waypoints [[x, y, z], ...], looking along the path, frames_per_leg each."""
    pts = [Gf.Vec3d(*map(float, p)) for p in a["waypoints"]]
    if len(pts) < 2:
        return {"ok": False, "error": "need at least two waypoints"}
    st = _stage()
    with _session():
        cam = UsdGeom.Camera.Define(st, FREE_CAM)
        cam.CreateFocalLengthAttr(float(a.get("focal_mm", 18.0)))
        cam.CreateHorizontalApertureAttr(20.955)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 20000.0))
        xf = UsdGeom.Xformable(cam)
        xf.ClearXformOpOrder()
        op = xf.AddTransformOp()
    vp = get_active_viewport()
    vp.camera_path = FREE_CAM
    n = max(1, int(a.get("frames_per_leg", 90)))
    t = time.monotonic()
    count = 0
    for i, (p0, p1) in enumerate(zip(pts, pts[1:])):
        ahead = pts[i + 2] if i + 2 < len(pts) else p1 + (p1 - p0)
        for k in range(n):
            s = k / n
            eye = p0 + (p1 - p0) * s
            look = p1 + (ahead - p1) * s                       # turn smoothly into the next leg
            with _session():
                op.Set(Gf.Matrix4d().SetLookAt(eye, look, Gf.Vec3d(0, 0, 1)).GetInverse())
            count += 1
            yield
    dt = time.monotonic() - t
    return {"frames": count, "seconds": round(dt, 2), "fps": round(count / dt, 1) if dt else None, "camera": FREE_CAM}


def list_scenes(a):
    """Exported scenes under a folder on the Isaac machine (for setups where the agent has no copy)."""
    yield from ()
    d = Path(a["dir"])
    out = []
    for sc in sorted(p.parent for p in d.glob("*/scene.usda")):
        envs = sc / "environments.json"
        out.append({"scene": sc.name, "variants": sorted(json.loads(envs.read_text())) if envs.exists() else []})
    return {"scenes": out}


def quit_app(_a):
    yield from frames(1)
    import omni.kit.app
    omni.kit.app.get_app().post_quit()
    return {"quitting": True}


HANDLERS = {"scene_info": scene_info, "open_scene": open_scene, "list_cameras": list_cameras,
            "describe_camera": describe_camera, "show_camera": show_camera, "render": render,
            "refresh_layers": refresh_layers, "set_visible": set_visible, "fly": fly, "list_scenes": list_scenes, "quit": quit_app}
