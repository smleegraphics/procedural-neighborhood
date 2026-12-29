"""One Kit process of the GPU session (docs/gpu-session-runbook.md). Runs inside the Isaac Sim 6.0 container:

    /isaac-sim/python.sh /work/repo/isaac/gpu_session/session_runner.py \
        --scene /work/scenes/bryn_mawr_default/scene.usda --out /work/results/L1_day --tasks control,open,fps,ablate,people,look

Tasks run in the order given; each writes into <out>/results.json after it finishes (a killed run keeps what it
measured) and logs one "[gpu] ..." line per step (run_all.sh kills a run whose log goes silent).

  (always first: overlay.check pins displayOptions and proves an empty stage renders no grid/gizmo/HUD lines;
   exit 3 if it does, before any capture)
  control  empty-stage frame time BEFORE the scene opens: the floor every fps number is read against
  open     open the scene: open_s (load + MaterialX compile), GPU memory before/after
  fps      frame time at the standard views, DLSS on/off, 720p and 1080p (methods below)
  ablate   frame time with one system hidden at a time (render-only: hidden prims stay in memory)
  people   are walkers skinned? 2D boxes of the nearest walkers at two times; then the posed fallback
  look     screenshots at the standard views + share of solid-red pixels (a failed MaterialX node is red)
  night    the night checklist (docs/checks/ISAAC_NIGHT_CHECK.md): glow/pool views, exposure read-back, red check
  dome     live dome refresh: point the DomeLight at --alt-sky, time until the image changes
  shots    image sequences for the recording (shots.json), at the scene's timeline
  orient   the normal-map orientation quads (out/orient), one top view
  site     the website's stills in this scene (hero, surroundings_edge, isaac_back_cam) -> <captures>/<id>.png
  presets  one still per scene in --scenes (preset_<name>), several scenes in one process

Frame time, measured three ways (Dec 6 fps2 lesson: the probe's "fps" field read 41 fps on an EMPTY stage,
i.e. it timed Kit's update loop, not rendering; its capture time was ~130-160 ms on any stage, i.e. Replicator
overhead):
  sync_ms     wall time per app.update() with a render product on the camera and async rendering off,
              so every update waits for its frame. PRIMARY if (a) it differs from the empty-stage control
              by > 2x and (b) it moves when the trees are hidden; otherwise flagged invalid.
  viewport    the viewport's own fps (Viewport 2.0 ViewportAPI.fps), when the API exposes it (UNVERIFIED on 6.0).
  rep_ms      Replicator step(rt_subframes=1) wall time: session 5's method, kept for continuity only.
Each row also records nvidia-smi GPU utilisation sampled during sync_ms: ~100 % means GPU-bound (a true render
cost); low utilisation with a long frame means CPU/scene-update bound.
Unverified on 6.0 (each guarded and recorded, never fatal): /app/asyncRendering, ViewportAPI.fps, the AA/DLSS
setting values, bounding_box_2d_tight on skinned meshes.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import struct
import subprocess
import sys
import threading
import time
import traceback
import zlib
from pathlib import Path

# The near-field limits are the planner's (stdlib-only module: safe in Isaac's Python; repo/python from this file)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from neighborhood.near_field import NEAR_BLOCK_MAX, NEAR_REACH  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--scene", default="")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--tasks", default="control,open,fps,look")
ap.add_argument("--frames", type=int, default=120, help="frames per timing")
ap.add_argument("--res", default="1280x720")
ap.add_argument("--alt-sky", default="", help="dome: another sky EXR to swap in (absolute, in the container)")
ap.add_argument("--shots", type=Path, default=Path(__file__).with_name("shots.json"))
ap.add_argument("--shot-filter", default="", help="shots: comma list of shot ids (default: all for this scene)")
ap.add_argument("--fps-modes", default="", help="fps: only these AA modes (full frame count, unlike --fast)")
ap.add_argument("--fast", action="store_true", help="fewer frames, 720p only: when the session is behind")
ap.add_argument("--cams", default="", help="night/cams: extra cameras (path suffixes or nearest:<Name>), comma separated")
ap.add_argument("--views-json", type=Path, default=None, help="night/cams: {name: {eye: [x,y,z], target: [x,y,z], focal_mm}}")
ap.add_argument("--motion-views", type=Path, default=Path("/work/repo/isaac/gpu_session/motion_views.json"))
ap.add_argument("--motion-n", type=int, default=2, help="motion: how many of the picked views")
ap.add_argument("--labels-camera", default="Lot_0031/Cameras/FrontDoor")
ap.add_argument("--labels-t", type=float, default=77.5, help="labels: scene time of frame 0 (s)")
ap.add_argument("--labels-frames", type=int, default=1, help="labels: 1 = the frame-1 check; 270 = a 9 s clip at 30 fps")
ap.add_argument("--labels-fps", type=float, default=30.0)
ap.add_argument("--labels-full-every", type=int, default=30, help="labels: instance + normals raw every N frames (and frame 0)")
ap.add_argument("--labels-near-m", type=float, default=60.0, help="frame-0 check: objects this near ...")
ap.add_argument("--labels-near-px", type=float, default=40.0, help="... and this big (projected) must have a box")
ap.add_argument("--lc-new", type=Path, default=Path("/work/scenes/lc_new"))
ap.add_argument("--lc-no-changeblock", action="store_true")
ap.add_argument("--lc-variants", default="S,T")
ap.add_argument("--lc-gap", type=int, default=2, help="livestep S: Kit updates after each value")
ap.add_argument("--aer-height", type=float, default=650.0, help="seed 7's lots span 600 x 394 m: 650 m up with a 10 mm lens frames them all (corners within 83% of the frame, checked offline)")
ap.add_argument("--aer-focal", type=float, default=10.0)
ap.add_argument("--aer-radius", type=float, default=1.1, help="orbit radius as a multiple of the lots' half-extent")
ap.add_argument("--aer-deg", type=float, default=30.0)
ap.add_argument("--aer-start", type=float, default=240.0, help="orbit start angle, degrees from +X")
ap.add_argument("--aer-s", type=float, default=9.0)
ap.add_argument("--mb-case", default="scene", choices=["app", "empty", "scene"])
ap.add_argument("--mb-labels", action="store_true", help="membase: also read semantic classes in the frame")
ap.add_argument("--mb-s", type=float, default=20.0, help="membase: seconds of memory samples after settling")
ap.add_argument("--lt-scene", default="/work/scenes/final_day/scene.usda", help="leaftest: environment + render settings from here")
ap.add_argument("--lc-camera", default="/World/Lots/Lot_0001/Cameras/Drive")
ap.add_argument("--sec-json", type=Path, default=Path("/work/repo/isaac/gpu_session/security_clips.json"))
ap.add_argument("--sec-n", type=int, default=3)
ap.add_argument("--sec-res", default="1920x1080")
ap.add_argument("--sec-fps", type=float, default=30.0)
ap.add_argument("--gate-s", type=float, default=120.0)
ap.add_argument("--expo-views", default="/World/Lots/Lot_0041/Cameras/Drive,curb_4way")
ap.add_argument("--expo-t", type=float, default=0.0)
ap.add_argument("--nf-res", default="480x270")
ap.add_argument("--nf-dist", type=float, default=NEAR_REACH)
ap.add_argument("--nf-max-share", type=float, default=NEAR_BLOCK_MAX)
ap.add_argument("--card-xy", default="-177.81,157.5", help="tonemap: grey card centre (x,y), on a street, open sky")
ap.add_argument("--allow-overlay", action="store_true", help="go on even if the overlay check sees a grid/gizmo/HUD")
ap.add_argument("--site-shots", type=Path, default=Path("/work/site/shots.json"), help="site: the website's shot list (PR #102)")
ap.add_argument("--site-cameras", type=Path, default=Path("/work/site/site_cameras.usda"), help="site: /SiteShots/<id> cameras")
ap.add_argument("--captures", type=Path, default=Path("/work/results/isaac-captures"), help="site/presets: <id>.png land here")
ap.add_argument("--site-ids", default="hero,surroundings_edge,isaac_back_cam", help="site: the stills to take in this scene")
ap.add_argument("--scenes", default="", help="presets: comma list of scene.usda paths, one preset still each, in one process")
ap.add_argument("--still-subframes", type=int, default=32, help="site/presets: RTX real-time accumulation per still")
a = ap.parse_args()
RES = tuple(int(v) for v in a.res.split("x"))

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": RES[0], "height": RES[1]})

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade  # noqa: E402

settings = carb.settings.get_settings()
ctx = omni.usd.get_context()
sys.path.insert(0, str(Path(__file__).resolve().parent))
import overlay  # noqa: E402  (no grid / gizmos / HUD in any capture: overlay.py has the cited setting)
a.out.mkdir(parents=True, exist_ok=True)
R: dict = {"scene": a.scene, "tasks": a.tasks, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "results": {}}

# Views every scene is judged from (seed 7). The arterial T is the night/normals checklists' street view.
STREET_T = {"eye": (160.5, -45.0, 1.7), "target": (160.5, -20.0, 1.5)}      # at the T near (160.5, -31.7), looking north
DRIVE_CAMS = ("Lot_0094/Cameras/Drive", "nearest:Drive")                     # the checklists' camera, else the nearest Drive
GROUPS = {"map_trees": "/World/Vegetation", "ring": "/World/Surroundings", "ring_trees": "/World/Surroundings/Trees",
          "people": "/World/Pedestrians", "cars": "/World/Traffic", "houses_lots": "/World/Lots"}


def log(msg: str) -> None:
    print(f"[gpu] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def save() -> None:
    (a.out / "results.json").write_text(json.dumps(R, indent=2, default=str))


def _die(*exc):              # an exception outside a task must not leave Kit running until the cap
    traceback.print_exception(*exc)
    sys.stderr.flush()
    os._exit(1)


sys.excepthook = _die


# ---------------------------------------------------------------- measuring helpers

def smi(query: str) -> str:
    try:
        return subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"error: {e}"


def gpu_mem_mib() -> int | None:
    v = smi("memory.used")
    return int(v) if v.isdigit() else None


class UtilSampler:
    """nvidia-smi utilisation.gpu every 0.25 s while a timing runs (a thread; it never touches Kit)."""

    def __enter__(self):
        self.vals, self.stop = [], threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()
        return self

    def _run(self):
        while not self.stop.is_set():
            v = smi("utilization.gpu")
            if v.isdigit():
                self.vals.append(int(v))
            self.stop.wait(0.25)

    def __exit__(self, *_):
        self.stop.set()
        self.t.join(2)

    def mean(self):
        return round(statistics.mean(self.vals), 1) if self.vals else None


def updates(n: int) -> None:
    for _ in range(n):
        app.update()


def open_stage(path: str) -> float:
    t = time.perf_counter()
    ctx.open_stage(path)
    last = t
    while True:
        _, loaded, total = ctx.get_stage_loading_status()
        if total == 0 or loaded >= total:
            break
        app.update()
        if time.perf_counter() - last > 20:          # a heartbeat from the MAIN loop only: a hung Kit goes silent
            log(f"  loading {loaded}/{total}")
            last = time.perf_counter()
    updates(10)
    return time.perf_counter() - t


def stage() -> Usd.Stage:
    return ctx.get_stage()


def set_setting(key: str, value) -> dict:
    before = settings.get(key)
    settings.set(key, value)
    return {"key": key, "before": before, "asked": value, "after": settings.get(key)}


def look_at_camera(name: str, eye, target, focal=18.0) -> str:
    """A camera in the session layer (never saved into the scene): USD cameras look down -Z with +Y up."""
    st = stage()
    with Usd.EditContext(st, st.GetSessionLayer()):
        path = f"/GpuSession/{name}"
        cam = UsdGeom.Camera.Define(st, path)
        cam.CreateFocalLengthAttr(focal)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 8000.0))
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
        xf = UsdGeom.Xformable(cam)
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(view.GetInverse())
    return path


def find_camera(spec: str) -> str | None:
    """An exported camera: a path suffix ("Lot_0094/Cameras/Drive"), or "nearest:<Name>" = the lot camera of that
    name nearest the street-T view (lot numbers move between exports: seed 7's Lot_0094 is gone on Dec 7 main)."""
    cams = [p for p in stage().Traverse() if p.IsA(UsdGeom.Camera) and not p.GetPath().pathString.startswith("/GpuSession")]
    if spec.startswith("nearest:"):
        name, eye = spec.split(":", 1)[1], Gf.Vec3d(*STREET_T["eye"])
        near = sorted((( UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation() - eye)
                       .GetLength(), p.GetPath().pathString) for p in cams if p.GetName() == name)
        return near[0][1] if near else None
    return next((p.GetPath().pathString for p in cams if p.GetPath().pathString.endswith(spec)), None)


def overview_camera() -> str:
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(
        stage().GetPrimAtPath("/World/Lots")).ComputeAlignedRange()
    c, size = box.GetMidpoint(), box.GetSize()
    r = max(size[0], size[1])
    return look_at_camera("Overview", (c[0], c[1] - 0.75 * r, 0.45 * r), (c[0], c[1], 0.0), focal=24.0)


def standard_views() -> dict:
    v = {"overview": overview_camera(), "street_t": look_at_camera("StreetT", STREET_T["eye"], STREET_T["target"])}
    d = next((c for c in map(find_camera, DRIVE_CAMS) if c), None)
    if d:
        v["lot_drive"] = d
    return v


def write_png(path: Path, rgb) -> None:
    rgb = np.ascontiguousarray(rgb[..., :3].astype(np.uint8))
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def capture(cam: str, res=RES, subframes=8, name: str | None = None, extra=()) -> dict:
    """RGB (+ extra annotators) through Replicator, as run_probes.render does (verified sessions 3-5)."""
    w, h = res
    rp = rep.create.render_product(cam, (w, h))
    anns = {"rgb": rep.AnnotatorRegistry.get_annotator("rgb")}
    for k in extra:
        anns[k] = rep.AnnotatorRegistry.get_annotator(k)
    for an in anns.values():
        an.attach(rp)
    out = {}
    for _ in range(6):                     # the first step after attaching can return empty buffers
        rep.orchestrator.step(rt_subframes=subframes)
        out = {k: an.get_data() for k, an in anns.items()}
        if np.asarray(out["rgb"]).size:
            break
    for an in anns.values():
        an.detach()
    rp.destroy()
    rgb = np.asarray(out["rgb"]).reshape(h, w, -1)
    res_out = {"rgb": rgb, **{k: out[k] for k in extra}}
    if name:
        write_png(a.out / f"{name}.png", rgb)
    return res_out


def red_share(rgb) -> float:
    """Share of solid-red pixels: Isaac draws a MaterialX graph it can't compile as flat red."""
    x = rgb[..., :3].astype(np.int16)
    return round(float(((x[..., 0] > 200) & (x[..., 1] < 40) & (x[..., 2] < 40)).mean()), 5)


# ---------------------------------------------------------------- frame time

def viewport_fps():
    try:
        from omni.kit.viewport.utility import get_active_viewport
        vp = get_active_viewport()
        return None if vp is None else getattr(vp, "fps", None)
    except Exception as e:  # noqa: BLE001
        return f"error: {type(e).__name__}"


def frame_time(cam: str, res=RES, frames: int | None = None) -> dict:
    """sync_ms (primary), viewport fps, rep_ms; see the module docstring."""
    n = frames or (40 if a.fast else a.frames)
    row: dict = {"camera": cam, "res": list(res)}
    # sync_ms: render product on the camera, async rendering off, time plain updates
    async_set = set_setting("/app/asyncRendering", False)
    rp = rep.create.render_product(cam, tuple(res))
    try:
        from omni.kit.viewport.utility import get_active_viewport
        vp = get_active_viewport()
        if vp is not None:
            vp.camera_path = cam
            vp.resolution = tuple(res)
    except Exception:  # noqa: BLE001
        pass
    updates(20)
    dts = []
    with UtilSampler() as u:
        for _ in range(n):
            t = time.perf_counter()
            app.update()
            dts.append(1000 * (time.perf_counter() - t))
    row.update({"sync_ms_mean": round(statistics.mean(dts), 2), "sync_ms_p50": round(statistics.median(dts), 2),
                "sync_ms_p95": round(sorted(dts)[int(0.95 * (len(dts) - 1))], 2),
                "sync_fps": round(1000 / statistics.median(dts), 1), "gpu_util_mean": u.mean(),
                "viewport_fps": viewport_fps(), "async_setting": async_set})
    rp.destroy()
    settings.set("/app/asyncRendering", async_set["before"])
    # rep_ms: session 5's measure (includes Replicator overhead; continuity only)
    rp = rep.create.render_product(cam, tuple(res))
    an = rep.AnnotatorRegistry.get_annotator("rgb")
    an.attach(rp)
    for _ in range(3):
        rep.orchestrator.step(rt_subframes=1)
    m = max(10, n // 4)
    t = time.perf_counter()
    for _ in range(m):
        rep.orchestrator.step(rt_subframes=1)
    row["rep_ms"] = round(1000 * (time.perf_counter() - t) / m, 2)
    an.detach()
    rp.destroy()
    row["gpu_mem_mib"] = gpu_mem_mib()
    return row


AA = {"dlss_perf": {"/rtx/post/aa/op": 3, "/rtx/post/dlss/execMode": 0},   # fps2 read op 3 / execMode 0 as its default
      "taa_no_dlss": {"/rtx/post/aa/op": 1}}                               # op values UNVERIFIED on 6.0: read back below


def with_aa(mode: str) -> dict:
    return {k: set_setting(k, v) for k, v in AA[mode].items()}


# ---------------------------------------------------------------- tasks

def t_control() -> dict:
    updates(60)                                          # let the renderer finish starting (Dec 5 segfault)
    cam = look_at_camera("Empty", (0, -10, 2), (0, 0, 0)) if stage() else None
    if not cam:
        ctx.new_stage()
        updates(10)
        cam = look_at_camera("Empty", (0, -10, 2), (0, 0, 0))
    return {"empty": frame_time(cam), "render_mode": settings.get("/rtx/rendermode"),
            "aa_at_start": {k: settings.get(k) for k in ("/rtx/post/aa/op", "/rtx/post/dlss/execMode")},
            "gpu": smi("name,driver_version"), "gpu_mem_empty_mib": gpu_mem_mib()}


def t_open() -> dict:
    mem0 = gpu_mem_mib()
    s = open_stage(a.scene)
    st = stage()
    t = time.perf_counter()
    try:
        first = capture(standard_views()["overview"], name="first_frame")
    except Exception as e:  # noqa: BLE001  small scenes (orient) have no /World/Lots to frame
        first = {"rgb": np.zeros((1, 1, 3), np.uint8)}
        log(f"  open: no overview frame ({type(e).__name__}: {e})")
    return {"open_s": round(s, 1), "first_frame_s": round(time.perf_counter() - t, 1),
            "gpu_mem_before_mib": mem0, "gpu_mem_after_open_mib": gpu_mem_mib(),
            "world_custom": {k: v for k, v in st.GetPrimAtPath("/World").GetCustomData().items() if k != "neighborhood_assets"},
            "render_settings": dict(st.GetRootLayer().customLayerData.get("renderSettings", {})),
            "red_share_first": red_share(first["rgb"])}


def _flat_settings(root: str) -> dict:
    out = {}
    def walk(path, v):
        if isinstance(v, dict):
            for k, x in v.items():
                walk(f"{path}/{k}", x)
        else:
            out[path] = _to_jsonable(v)
    walk(root, settings.get(root))
    return out


def t_membase() -> dict:
    """Isaac's own GPU memory vs a scene's share (Dec 8). Run in a fresh container per case: --scene '' opens an empty
    stage; otherwise the scene (a scene_nt.usda wrapper mutes a part). Each case renders the same 1280x720 view with the
    scene's render settings, settles, then samples nvidia-smi memory.used for --mb-s seconds (median and max)."""
    mem_app = gpu_mem_mib()
    t = time.perf_counter()
    case = a.mb_case
    if case == "scene":
        open_stage(a.scene)
    elif case == "empty":
        ctx.new_stage()
        updates(10)
        Sdf.CreatePrimInLayer(stage().GetRootLayer(), "/Cam").specifier = Sdf.SpecifierDef
        stage().GetPrimAtPath("/Cam").SetTypeName("Camera")
    open_s = time.perf_counter() - t
    labels = None
    if case != "app":                                # app: Kit + renderer up, no stage opened, nothing rendered
        cam = a.lc_camera if case == "scene" else "/Cam"
        for _ in range(3):
            got = capture(cam, name=f"membase_{case}", extra=("semantic_segmentation",) if a.mb_labels else ())
        if a.mb_labels:                              # which classes the frame reads, as pixel shares
            seg, info = _raw(got["semantic_segmentation"])
            names = _to_jsonable(info.get("idToLabels", {}))
            ids, counts = np.unique(seg, return_counts=True)
            labels = {str(names.get(str(int(i)), i)): round(int(c) / seg.size, 4) for i, c in zip(ids, counts)}
    settle = []                                      # settle until memory stops rising (3 flat checks of 10 updates)
    for _ in range(12):
        updates(10)
        settle.append(gpu_mem_mib() or 0)
        if len(settle) >= 4 and max(settle[-4:]) - min(settle[-4:]) < 32:
            break
    vals = []
    t = time.perf_counter()
    while time.perf_counter() - t < a.mb_s:
        app.update()
        v = gpu_mem_mib()
        if v:
            vals.append(v)
    tex = {k: v for k, v in {**_flat_settings("/rtx"), **_flat_settings("/rtx-transient"), **_flat_settings("/persistent/rtx")}.items() if "flattener" not in k and any(w in k.lower() for w in ("texture", "streaming", "memory", "budget", "instanc"))}
    return {"case": case, "scene": a.scene if case == "scene" else f"({case})", "labels": labels, "texture_memory_settings": tex, "open_s": round(open_s, 1), "gpu_mib_app_only": mem_app, "settle_mib": settle,
            "gpu_mib_median": int(statistics.median(vals)), "gpu_mib_max": max(vals), "samples": len(vals)}


def t_leaftest() -> dict:
    """Why tree pixels read ~34x darker than lawn (Dec 8). A new stage with final_day's environment layer (sun + dome,
    3 PM) and render settings, a grey ground, and vertical 1 m cards facing the sun (horizontally):
    grey 0.18 | leaf (the export's Leaf material, doubleSided) | leaf single-sided | OmniSurface thin-walled diffuse
    transmission (inputs from OmniSurfaceBase.mdl) | flat leaf-mean colour (control for the MDL card). Two cameras: front (sun side)
    and behind/below (a security camera under a canopy). Mean linear L (inverse sRGB of the LDR frame) inside each card."""
    from PIL import Image, ImageDraw
    scene_dir = Path(a.lt_scene).parent
    src = Sdf.Layer.FindOrOpen(a.lt_scene)
    ctx.new_stage()
    updates(10)
    st = stage()
    root = st.GetRootLayer()
    root.subLayerPaths.append(str(scene_dir / "environment.usda"))
    root.customLayerData = {"renderSettings": dict(src.customLayerData.get("renderSettings") or {})}
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    updates(5)
    sun = next(p for p in st.Traverse() if p.IsA(UsdLux.DistantLight))
    m = UsdGeom.Xformable(sun).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    to_sun = Gf.Vec3d(m.TransformDir(Gf.Vec3d(0, 0, 1))).GetNormalized()
    n = Gf.Vec3d(to_sun[0], to_sun[1], 0).GetNormalized()        # card normal: towards the sun, horizontal
    side = Gf.Cross(Gf.Vec3d(0, 0, 1), n).GetNormalized()
    up = Gf.Vec3d(0, 0, 1)

    def material(name, kind, **kw):
        mat = UsdShade.Material.Define(st, f"/Looks/{name}")
        if kind == "mdl":
            sh = UsdShade.Shader.Define(st, f"/Looks/{name}/Shader")
            sh.SetSourceAsset(Sdf.AssetPath("OmniSurface.mdl"), "mdl")
            sh.SetSourceAssetSubIdentifier("OmniSurface", "mdl")
            for k, v in kw.items():
                t = Sdf.ValueTypeNames.Bool if isinstance(v, bool) else (Sdf.ValueTypeNames.Color3f if isinstance(v, tuple) else Sdf.ValueTypeNames.Float)
                sh.CreateInput(k, t).Set(Gf.Vec3f(*v) if isinstance(v, tuple) else v)
            mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
            return mat
        sh = UsdShade.Shader.Define(st, f"/Looks/{name}/Surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
        if kind == "tex":
            stp = UsdShade.Shader.Define(st, f"/Looks/{name}/ST")
            stp.CreateIdAttr("UsdPrimvarReader_float2")
            stp.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            tx = UsdShade.Shader.Define(st, f"/Looks/{name}/Colour")
            tx.CreateIdAttr("UsdUVTexture")
            tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(scene_dir / "assets/trees/textures/tree_small_02_leaves_diff_1k.jpg"))
            tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            tx.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.9503, 0.9348, 0.9194, 1))   # Tree_0000 leafTint
            tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(stp.ConnectableAPI(), "result")
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
        else:
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*kw["c"]))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        return mat

    leaf_mean = (0.072, 0.096, 0.023)               # the leaf texture's mean linear RGB (measured on the Mac)
    cards = [("grey018", material("Grey", "flat", c=(0.18, 0.18, 0.18)), True),
             ("leaf_ds", material("Leaf", "tex"), True),
             ("leaf_single", material("Leaf", "tex"), False),
             ("leaf_mdl_translucent", material("LeafMDL", "mdl", diffuse_reflection_color=leaf_mean, diffuse_reflection_weight=1.0,
                                               thin_walled=True, enable_diffuse_transmission=True, subsurface_weight=0.5,
                                               subsurface_transmission_color=(0.20, 0.36, 0.06)), True),
             # names read from the image's OmniSurfaceBase.mdl: with thin_walled, enable_diffuse_transmission +
             # subsurface_weight blend in df::diffuse_transmission_bsdf tinted by subsurface_transmission_color
             ("leaf_mean_flat", material("LeafFlat", "flat", c=leaf_mean), True)]
    centre = Gf.Vec3d(0, 0, 3.0)
    corners = {}
    for i, (name, mat, ds) in enumerate(cards):
        c = centre + side * ((i - (len(cards) - 1) / 2) * 1.6)
        q = [c - side * 0.5 - up * 0.5, c + side * 0.5 - up * 0.5, c + side * 0.5 + up * 0.5, c - side * 0.5 + up * 0.5]
        if Gf.Dot(Gf.Cross(q[1] - q[0], q[2] - q[0]), n) < 0:
            q = q[::-1]                              # counter-clockwise seen from the sun: the normal faces the sun
        mesh = UsdGeom.Mesh.Define(st, f"/Cards/{name}")
        mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in q])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateDoubleSidedAttr(ds)
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
            [Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        corners[name] = [c + (p - c) * 0.6 for p in q]          # inset 60 %: away from edges
    g = UsdGeom.Mesh.Define(st, "/Ground")
    g.CreatePointsAttr([Gf.Vec3f(-30, -30, 0), Gf.Vec3f(30, -30, 0), Gf.Vec3f(30, 30, 0), Gf.Vec3f(-30, 30, 0)])
    g.CreateFaceVertexCountsAttr([4]); g.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(material("Ground", "flat", c=(0.18, 0.18, 0.18)))
    cams = {"front_sun_side": centre + n * 9.0 + up * -0.5, "behind_below": centre - n * 6.0 + up * -2.0}
    for cname, eye in cams.items():
        cam = UsdGeom.Camera.Define(st, f"/Cam_{cname}")
        cam.CreateFocalLengthAttr(14.0); cam.CreateHorizontalApertureAttr(20.955); cam.CreateVerticalApertureAttr(11.787)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 1000))
        mtx = Gf.Matrix4d().SetLookAt(eye, centre, up).GetInverse()
        UsdGeom.Xformable(cam).AddTransformOp().Set(mtx)
    rs = _apply_scene_render_settings(st)
    updates(30)
    out = {"render_settings": rs, "to_sun": [round(v, 3) for v in to_sun], "views": {}}
    w, h = RES
    for cname in cams:
        rgb = capture(f"/Cam_{cname}", subframes=16, name=f"leaftest_{cname}")["rgb"][..., :3].astype(np.float64) / 255.0
        lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        L = lin @ np.array([0.2126, 0.7152, 0.0722])
        gc = UsdGeom.Camera(st.GetPrimAtPath(f"/Cam_{cname}")).GetCamera(Usd.TimeCode.Default())
        row = {}
        for name, q in corners.items():
            px = [_project(gc, w, h, p) for p in q]
            if any(p is None for p in px):
                row[name] = None
                continue
            mask = Image.new("L", (w, h), 0)
            ImageDraw.Draw(mask).polygon(px, fill=1)
            mk = np.asarray(mask, bool)
            row[name] = {"L_mean": round(float(L[mk].mean()), 4), "px": int(mk.sum())} if mk.any() else None
        out["views"][cname] = row
        log(f"  leaftest {cname}: " + ", ".join(f"{k} {v['L_mean'] if v else None}" for k, v in row.items()))
    return out


def t_fps() -> dict:
    views = standard_views()
    rows = []
    modes = a.fps_modes.split(",") if a.fps_modes else (["dlss_perf"] if a.fast else ["dlss_perf", "taa_no_dlss"])
    for mode in modes:
        aa = with_aa(mode)
        updates(10)
        for name, cam in views.items():
            for res in ([RES] if a.fast or name != "lot_drive" else [RES, (1920, 1080)]):
                r = frame_time(cam, res)
                r.update({"view": name, "aa": mode, "aa_readback": aa})
                rows.append(r)
                log(f"  fps {mode} {name} {res}: sync p50 {r['sync_ms_p50']} ms ({r['sync_fps']} fps), "
                    f"util {r['gpu_util_mean']} %, viewport {r['viewport_fps']}, rep {r['rep_ms']} ms, mem {r['gpu_mem_mib']}")
                R["results"]["fps_partial"] = rows
                save()
    with_aa("dlss_perf")
    return {"rows": rows, "views": views}


def hide(path: str, hidden: bool) -> bool:
    st = stage()
    p = st.GetPrimAtPath(path)
    if not p:
        return False
    with Usd.EditContext(st, st.GetSessionLayer()):
        img = UsdGeom.Imageable(p)
        img.MakeInvisible() if hidden else img.MakeVisible()       # SetActive on SkelRoots segfaulted Kit (Dec 6)
    return True


def t_ablate() -> dict:
    with_aa("dlss_perf")
    views = standard_views()
    cams = {k: views[k] for k in ("lot_drive", "overview") if k in views}
    rows = []
    for label in ["all", *GROUPS, "all_again"]:
        ok = label in ("all", "all_again") or hide(GROUPS[label], True)
        updates(10)
        for vname, cam in cams.items():
            r = frame_time(cam, frames=60 if a.fast else 90)
            r.update({"hidden": label, "view": vname, "found": ok})
            rows.append(r)
            log(f"  ablate {label} {vname}: sync p50 {r['sync_ms_p50']} ms, util {r['gpu_util_mean']} %")
        if label in GROUPS:
            hide(GROUPS[label], False)
        R["results"]["ablate_partial"] = rows
        save()
    base = {r["view"]: r["sync_ms_p50"] for r in rows if r["hidden"] == "all"}
    trees = [r for r in rows if r["hidden"] == "map_trees"]
    valid = bool(trees) and all(abs(r["sync_ms_p50"] - base[r["view"]]) > 0.1 * base[r["view"]] for r in trees)
    return {"rows": rows, "sync_ms_responds_to_trees": valid}


def _walkers(t: float, n: int):
    """The n Person roots nearest the street-T view at time t: (path, world position)."""
    st = stage()
    root = st.GetPrimAtPath("/World/Pedestrians")
    if not root:
        return []
    eye = Gf.Vec3d(*STREET_T["eye"])
    out = []
    for p in Usd.PrimRange(root):
        if p.GetPath().pathString.count("/") == 3 and p.GetName().startswith("Person") and p.IsA(UsdGeom.Xformable):
            pos = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode(t * st.GetTimeCodesPerSecond())).ExtractTranslation()
            out.append(((pos - eye).GetLength(), p.GetPath().pathString, pos))
    return [(path, pos) for _, path, pos in sorted(out)[:n]]


def _rig_prims():
    return [p for p in stage().TraverseAll() if p.GetVariantSets().HasVariantSet("rig")]


def t_people() -> dict:
    """Skinned walkers stand upright and their legs move: a 2D tight box taller than wide that changes shape
    between two times 0.5 s apart. Bind pose (session 4): lying flat, arms out: wider than tall, rigid."""
    st = stage()
    tl = omni.timeline.get_timeline_interface()
    rigs = {p.GetPath().pathString: p.GetVariantSets().GetVariantSet("rig").GetVariantSelection() for p in _rig_prims()}
    r: dict = {"rig_selection": rigs, "walkers": []}
    t0 = 20.0
    for path, pos in _walkers(t0, 3):
        name = path.rsplit("/", 1)[-1]
        cam = look_at_camera(f"Walker_{name}", (pos[0] + 3.5, pos[1] - 3.5, 1.6), (pos[0], pos[1], 0.9), focal=24.0)
        shots = []
        for k, t in enumerate((t0, t0 + 0.5)):
            tl.set_current_time(t)
            updates(3)
            wpos = UsdGeom.Xformable(st.GetPrimAtPath(path)).ComputeLocalToWorldTransform(
                Usd.TimeCode(t * st.GetTimeCodesPerSecond())).ExtractTranslation()
            look_at_camera(f"Walker_{name}", (wpos[0] + 3.5, wpos[1] - 3.5, 1.6), (wpos[0], wpos[1], 0.9), focal=24.0)
            c = capture(cam, subframes=4, name=f"people_{name}_{k}", extra=("bounding_box_2d_tight",))
            shots.append(_person_box(c.get("bounding_box_2d_tight"), path))
        r["walkers"].append({"path": path, "boxes": shots})
        log(f"  people {name}: {shots}")
        save()
    tall = [b for w in r["walkers"] for b in w["boxes"] if b and b["h"] > 1.5 * b["w"]]
    moved = [w for w in r["walkers"] if all(w["boxes"]) and abs(w["boxes"][0]["w"] - w["boxes"][1]["w"]) > 0.08 * w["boxes"][0]["w"]]
    n = sum(1 for w in r["walkers"] for b in w["boxes"] if b)
    r["upright_boxes"], r["boxes"], r["shape_changes"] = len(tall), n, len(moved)
    r["pass"] = n > 0 and len(tall) == n and len(moved) >= 1
    # the fallback the recording would use: every rig -> posed, same walker views
    with Usd.EditContext(st, st.GetSessionLayer()):
        for p in _rig_prims():
            p.GetVariantSets().GetVariantSet("rig").SetVariantSelection("posed")
    updates(30)
    tl.set_current_time(t0)
    for path, pos in _walkers(t0, 1):
        cam = look_at_camera("Walker_posed", (pos[0] + 3.5, pos[1] - 3.5, 1.6), (pos[0], pos[1], 0.9), focal=24.0)
        r["posed_fallback_red_share"] = red_share(capture(cam, subframes=4, name="people_posed_fallback")["rgb"])
    with Usd.EditContext(st, st.GetSessionLayer()):
        for p in _rig_prims():
            p.GetVariantSets().GetVariantSet("rig").ClearVariantSelection()
    updates(10)
    return r


def _person_box(data, person_path: str):
    """Pixel box of the boxes that belong to this person (idToLabels/primPaths in the annotator info)."""
    if not isinstance(data, dict):
        return None
    arr, info = np.asarray(data.get("data")), data.get("info", {})
    paths = info.get("primPaths") or []
    rows = [arr[i] for i, p in enumerate(paths) if str(p).startswith(person_path)] if len(paths) == len(arr) else list(arr)
    if not rows:
        return None
    x0 = min(int(b["x_min"]) for b in rows)
    y0 = min(int(b["y_min"]) for b in rows)
    x1 = max(int(b["x_max"]) for b in rows)
    y1 = max(int(b["y_max"]) for b in rows)
    return {"w": x1 - x0, "h": y1 - y0, "n": len(rows)}


def _project(gc, w: int, h: int, pt) -> tuple[float, float] | None:
    """World point -> pixel (x right, y down) through a Gf.Camera; None if behind the camera."""
    fr = gc.frustum
    m = fr.ComputeViewMatrix() * fr.ComputeProjectionMatrix()
    v = Gf.Vec4d(pt[0], pt[1], pt[2], 1.0) * m
    if v[3] <= 1e-6:
        return None
    x, y = v[0] / v[3], v[1] / v[3]
    return ((x + 1) * 0.5 * w, (1 - y) * 0.5 * h)


def class_of(label) -> str:
    """idToLabels values look like {"class": "car"} or "car" or {"class": "car,vehicle"}."""
    if isinstance(label, dict):
        label = label.get("class", next(iter(label.values()), ""))
    return str(label).split(",")[0].strip()


def _labelled_in_view(cam_path: str, t: float, w: int, h: int) -> dict:
    """Every car/person ROOT (semantics:labels:class on the root prim: 154 cars + 16 people on seed 7) whose world
    bbox projects into the frame at time t: {path: {cls, dist_m, px: [w, h] of the clipped projected box}}.
    Occlusion is NOT modelled: the tight-box annotator boxes only visible objects, so boxes <= this set."""
    st = stage()
    tc = Usd.TimeCode(t * st.GetTimeCodesPerSecond())
    cp = st.GetPrimAtPath(cam_path)
    gc = UsdGeom.Camera(cp).GetCamera(tc)
    inv = UsdGeom.Xformable(cp).ComputeLocalToWorldTransform(tc).GetInverse()
    tx, ty = gc.horizontalAperture / 2 / gc.focalLength, gc.verticalAperture / 2 / gc.focalLength
    bc = UsdGeom.BBoxCache(tc, ["default", "render"])
    out = {}
    for p in st.Traverse():
        at = p.GetAttribute("semantics:labels:class")
        v = at.Get() if at else None
        cls = next((c for c in (v or []) if c in ("car", "person")), None)
        if not cls:
            continue
        r = bc.ComputeWorldBound(p).ComputeAlignedRange()
        if r.IsEmpty():
            continue
        pts = [inv.Transform(Gf.Vec3d(x, y, z)) for x in (r.GetMin()[0], r.GetMax()[0])
               for y in (r.GetMin()[1], r.GetMax()[1]) for z in (r.GetMin()[2], r.GetMax()[2])]
        f = [q for q in pts if q[2] < -0.1]
        if not f:
            continue
        xs = [(q[0] / -q[2]) / tx for q in f]
        ys = [(q[1] / -q[2]) / ty for q in f]
        if max(xs) < -1 or min(xs) > 1 or max(ys) < -1 or min(ys) > 1:
            continue
        x0, x1, y0, y1 = max(-1, min(xs)), min(1, max(xs)), max(-1, min(ys)), min(1, max(ys))
        out[p.GetPath().pathString] = {"cls": cls, "dist_m": round(min(-q[2] for q in f), 1),
                                       "px": [round((x1 - x0) / 2 * w), round((y1 - y0) / 2 * h)]}
    return out


def _movers_in_view(cam_path: str, t: float, w: int, h: int) -> dict:
    st = stage()
    gc = UsdGeom.Camera(st.GetPrimAtPath(cam_path)).GetCamera(Usd.TimeCode.Default())
    out = {}
    for root in ("/World/Traffic", "/World/Pedestrians"):
        rp = st.GetPrimAtPath(root)
        for p in (rp.GetChildren() if rp else []):
            if not (p.GetName().startswith("Car_") or p.GetName().startswith("Person_")):
                continue
            pos = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode(t * st.GetTimeCodesPerSecond())).ExtractTranslation()
            q = Gf.Vec3d(pos[0], pos[1], pos[2] + 0.9)
            if (q - gc.frustum.position).GetLength() > 45 or not gc.frustum.Intersects(q):
                continue
            px = _project(gc, w, h, q)
            if px and 0 <= px[0] < w and 0 <= px[1] < h:
                out[p.GetPath().pathString] = [round(px[0], 1), round(px[1], 1)]
    return out


def t_motion() -> dict:
    """Do cars drive and people walk IN THE RENDER? (Dec 5 recorded "static cars".) For each --motion-views entry
    (a lot camera + a start time where a car and a walker are both in view, picked offline from the scene's own
    animation): three stills 1 s apart, timeline PAUSED and set to each time (render time = video time, as clip_host
    records). Per mover in view: where USD says it is in pixels at each time vs where the render's tight 2D box puts
    it (bounding_box_2d_tight primPaths; needs semantics, else only the image-diff evidence). Image evidence: mean
    |A-B| in a 48 px window around the predicted positions vs the frame's median |A-B| (noise). Skinning: a walker's
    box changes shape between frames (legs). Also: the timeline's own time before/after each capture (does
    Replicator's step move it?) and a 1 s PLAY test (time advance per update while playing)."""
    st = stage()
    tl = omni.timeline.get_timeline_interface()
    tcps = st.GetTimeCodesPerSecond()
    r = {"stage": {"tcps": tcps, "start": st.GetStartTimeCode(), "end": st.GetEndTimeCode()},
         "timeline": {"start_s": tl.get_start_time(), "end_s": tl.get_end_time(), "tcps": tl.get_time_codes_per_seconds()},
         "views": []}
    picks = json.loads(a.motion_views.read_text())[: a.motion_n] if a.motion_views and a.motion_views.exists() else []
    w, h = RES
    for pk in picks:
        cam, t0 = pk["camera"], float(pk["start_s"]) + 2.0
        if not st.GetPrimAtPath(cam):
            r["views"].append({"camera": cam, "error": "camera missing"})
            continue
        name = cam.split("/")[-3] + "_" + cam.split("/")[-1]
        frames = []
        tl.pause()
        for k, t in enumerate((t0, t0 + 1.0, t0 + 2.0)):
            tl.set_current_time(t)
            updates(3)
            before = tl.get_current_time()
            c = capture(cam, subframes=8, name=f"motion_{name}_{k}", extra=("bounding_box_2d_tight",))
            after = tl.get_current_time()
            pred = _movers_in_view(cam, t, w, h)
            boxes = {}
            bb = c.get("bounding_box_2d_tight")
            for path in pred:
                b = _person_box(bb, path)
                if b and b.get("n"):
                    boxes[path] = b
            frames.append({"t_set": t, "timeline_before": round(before, 3), "timeline_after": round(after, 3),
                           "pred_px": pred, "render_boxes": boxes, "rgb": c["rgb"][..., :3].astype(np.int16)})
        movers = []
        A, B = frames[0], frames[1]
        diff = np.abs(A["rgb"] - B["rgb"]).mean(-1)
        noise = float(np.median(diff)) + 0.5
        for path in set(A["pred_px"]) | set(B["pred_px"]):
            pa, pb = A["pred_px"].get(path), B["pred_px"].get(path)
            disp = round(float(np.hypot(pb[0] - pa[0], pb[1] - pa[1])), 1) if pa and pb else None
            energy = []
            for pp in (pa, pb):
                if pp:
                    x, y = int(pp[0]), int(pp[1])
                    win = diff[max(0, y - 24):y + 24, max(0, x - 24):x + 24]
                    energy.append(float(win.mean()) if win.size else 0.0)
            ratio = round(max(energy) / noise, 1) if energy else None
            ba, bbx = A["render_boxes"].get(path), B["render_boxes"].get(path)
            shape = (abs(ba["w"] - bbx["w"]) / max(ba["w"], 1)) if ba and bbx else None
            movers.append({"path": path, "pred_disp_px": disp, "diff_ratio": ratio,
                           "box_shape_change": round(shape, 3) if shape is not None else None,
                           "moved_in_render": bool(disp and disp > 4 and ratio and ratio > 3)})
        cars = [m for m in movers if "/Car_" in m["path"] and (m["pred_disp_px"] or 0) > 4]
        ppl = [m for m in movers if "/Person_" in m["path"] and (m["pred_disp_px"] or 0) > 4]
        v = {"camera": cam, "t0": t0, "noise": round(noise, 2), "movers": movers,
             "timeline": [{k: f[k] for k in ("t_set", "timeline_before", "timeline_after")} for f in frames],
             "cars_expected_moving": len(cars), "cars_moved": sum(m["moved_in_render"] for m in cars),
             "people_expected_moving": len(ppl), "people_moved": sum(m["moved_in_render"] for m in ppl),
             "people_shape_changes": sum(1 for m in ppl if (m["box_shape_change"] or 0) > 0.08)}
        r["views"].append(v)
        log(f"  motion {name}: cars {v['cars_moved']}/{v['cars_expected_moving']}, people {v['people_moved']}/"
            f"{v['people_expected_moving']}, shape changes {v['people_shape_changes']}, timeline {v['timeline']}")
        save()
    # PLAY test: does Kit's timeline advance by itself, and by how much per update?
    tl.set_current_time(20.0)
    tl.play()
    t_a, w0 = tl.get_current_time(), time.perf_counter()
    for _ in range(30):
        app.update()
    t_b, w1 = tl.get_current_time(), time.perf_counter()
    tl.pause()
    r["play_test"] = {"updates": 30, "timeline_advance_s": round(t_b - t_a, 3), "wall_s": round(w1 - w0, 3),
                      "per_update_s": round((t_b - t_a) / 30, 4)}
    vs = [v for v in r["views"] if "cars_moved" in v]
    r["pass_cars"] = bool(vs) and all(v["cars_moved"] >= 1 for v in vs if v["cars_expected_moving"])
    r["pass_people"] = bool(vs) and all(v["people_moved"] >= 1 for v in vs if v["people_expected_moving"])
    return r


LABEL_ANNOTATORS = [("rgb", {}), ("semantic_segmentation", {"colorize": False}), ("bounding_box_2d_tight", {}),
                    ("distance_to_camera", {}), ("instance_segmentation", {"colorize": False}), ("normals", {})]


def _raw(an_out):
    """Annotator output -> (array, info): Replicator returns either an array or {"data": ..., "info": {...}}."""
    if isinstance(an_out, dict):
        return np.asarray(an_out.get("data")), an_out.get("info", {})
    return np.asarray(an_out), {}


def t_labels() -> dict:
    """Labelled data from a security camera (Sam's 2x2 panel: RGB | per-pixel class / class boxes | depth), on the
    clip recorder's set-time path: timeline PAUSED, set_current_time(t) per frame, t += 1/fps (video time = scene time).
    Annotators: rgb, semantic_segmentation, bounding_box_2d_tight, distance_to_camera, instance_segmentation, normals
    (names as in the Replicator docs; UNVERIFIED on 6.0 until frame 1 runs). Raw per frame in <out>/labels/NNNNN/:
    rgb.png, semantic.npz (uint32 ids) + semantic_labels.json, boxes.json, depth.npz (float32 m), and instance.npz +
    normals.npz (float16) on frame 0 and every --labels-full-every frames (size: normals are 15 MB/frame raw).
    Frame-0 checks: GPU memory before/after attaching; car and person present as classes; tight boxes for car/person
    vs the movers + parked cars the USD puts in view (_movers_in_view)."""
    st = stage()
    tl = omni.timeline.get_timeline_interface()
    cam = find_camera(a.labels_camera)
    w, h = RES
    out_dir = a.out / "labels"
    out_dir.mkdir(parents=True, exist_ok=True)
    mem0 = gpu_mem_mib()
    rp = rep.create.render_product(cam, (w, h))
    anns = {}
    for name, params in LABEL_ANNOTATORS:
        try:
            an = rep.AnnotatorRegistry.get_annotator(name, init_params=params) if params else rep.AnnotatorRegistry.get_annotator(name)
            an.attach(rp)
            anns[name] = an
        except Exception as e:  # noqa: BLE001
            log(f"  labels: annotator {name} failed: {e}")
    tl.pause()
    t = float(a.labels_t)
    r = {"camera": cam, "t0": t, "annotators": sorted(anns), "gpu_mem_mib_before": mem0, "frames": []}
    for k in range(a.labels_frames):
        tl.set_current_time(t)
        app.update()
        data = {}
        for attempt in range(6):
            try:
                rep.orchestrator.step(rt_subframes=4, delta_time=0.0)
            except TypeError:
                rep.orchestrator.step(rt_subframes=4)
            data = {n: an.get_data() for n, an in anns.items()}
            if np.asarray(_raw(data.get("rgb"))[0]).size:
                break
        fd = out_dir / f"{k:05d}"
        fd.mkdir(exist_ok=True)
        rgb = _raw(data["rgb"])[0].reshape(h, w, -1)
        write_png(fd / "rgb.png", rgb)
        frame = {"t": round(t, 4)}
        if "semantic_segmentation" in data:
            seg, info = _raw(data["semantic_segmentation"])
            np.savez_compressed(fd / "semantic.npz", ids=seg.reshape(h, w))
            labels = _to_jsonable(info.get("idToLabels", {}))
            (fd / "semantic_labels.json").write_text(json.dumps(labels))
            ids, counts = np.unique(seg, return_counts=True)
            frame["classes"] = {str(labels.get(str(i), labels.get(int(i), i))): int(c) for i, c in zip(ids, counts)}
        if "bounding_box_2d_tight" in data:
            bb, info = _raw(data["bounding_box_2d_tight"])
            id2l = _to_jsonable(info.get("idToLabels", {}))
            boxes = [{"cls": id2l.get(str(int(b["semanticId"])), {}), "x0": int(b["x_min"]), "y0": int(b["y_min"]),
                      "x1": int(b["x_max"]), "y1": int(b["y_max"]), "occl": float(b["occlusionRatio"]) if "occlusionRatio" in b.dtype.names else None,
                      "prim": str(info.get("primPaths", [None] * len(bb))[i]) if info.get("primPaths") else None}
                     for i, b in enumerate(bb)]
            (fd / "boxes.json").write_text(json.dumps(boxes))
            frame["boxes_by_class"] = {}
            for b in boxes:
                c = json.dumps(b["cls"])
                frame["boxes_by_class"][c] = frame["boxes_by_class"].get(c, 0) + 1
        if "distance_to_camera" in data:
            dep = _raw(data["distance_to_camera"])[0].reshape(h, w)
            np.savez_compressed(fd / "depth.npz", m=dep.astype(np.float32))
            fin = dep[np.isfinite(dep) & (dep > 0) & (dep < 1e4)]
            frame["depth_m"] = [round(float(np.percentile(fin, 2)), 2), round(float(np.percentile(fin, 98)), 2)] if fin.size else None
        if k == 0 or (a.labels_full_every and k % a.labels_full_every == 0):
            for n, key in (("instance_segmentation", "ids"), ("normals", "n")):
                if n in data:
                    arr, info = _raw(data[n])
                    np.savez_compressed(fd / f"{n.split('_')[0]}.npz", **{key: arr.astype(np.float16) if n == "normals" else arr})
                    if info:
                        (fd / f"{n.split('_')[0]}_info.json").write_text(json.dumps(_to_jsonable(info), default=str)[:2_000_000])
        if k == 0:
            frame["gpu_mem_mib_after_attach"] = gpu_mem_mib()
            usd = _labelled_in_view(cam, t, w, h)
            box_prims = [b.get("prim") or "" for b in boxes] if "bounding_box_2d_tight" in data else []
            road = [b for b, bp in zip(boxes, box_prims) if class_of(b["cls"]) in ("car", "person")] if box_prims else []
            road_prims = [b.get("prim") or "" for b in road]
            stray = [bp for bp in road_prims if not any(bp == u or bp.startswith(u + "/") for u in usd)]
            big = [u for u, v in usd.items() if v["dist_m"] <= a.labels_near_m and max(v["px"]) >= a.labels_near_px]
            missed = [u for u in big if not any(bp == u or bp.startswith(u + "/") for bp in road_prims)]
            frame["usd_in_view"] = {"in_frustum": {c: sum(v["cls"] == c for v in usd.values()) for c in ("car", "person")},
                                    "near_large": big, "objects": usd}
            frame["check"] = {
                "car_class_present": any("car" in c for c in frame.get("classes", {})),
                "person_class_present": any("person" in c for c in frame.get("classes", {})),
                "car_boxes": sum(class_of(b["cls"]) == "car" for b in road),
                "person_boxes": sum(class_of(b["cls"]) == "person" for b in road),
                "boxes_on_labelled_roots_in_view": not stray, "stray_boxes": stray,
                "near_large_all_boxed": not missed, "near_large_missed": missed}
            log(f"  labels frame 0: {frame}")
        r["frames"].append(frame)
        t += 1.0 / a.labels_fps
        if k % 30 == 0:
            save()
    for an in anns.values():
        an.detach()
    rp.destroy()
    r["gpu_mem_mib_end"] = gpu_mem_mib()
    return r


def t_vpcap() -> dict:
    """The SAME cameras as --views-json through the Kit VIEWPORT (the path the streaming client shows), not Replicator:
    capture vs viewport could triangulate or draw differently (Sam saw fat curbs in the streaming viewport).
    omni.kit.viewport.utility: get_active_viewport + capture_viewport_to_file (UNVERIFIED in headless 6.0: logged)."""
    try:
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
    except Exception as e:  # noqa: BLE001
        return {"error": f"omni.kit.viewport.utility: {e}"}
    vp = get_active_viewport()
    if vp is None:
        return {"error": "no active viewport in this (headless) app"}
    out = {"resolution": list(getattr(vp, "resolution", ()) or ())}
    try:
        vp.resolution = RES
    except Exception:  # noqa: BLE001
        pass
    for name, cam in _extra_views().items():
        vp.camera_path = cam
        updates(20)
        f = a.out / f"vp_{name}.png"
        try:
            capture_viewport_to_file(vp, file_path=str(f))
        except Exception as e:  # noqa: BLE001
            out[name] = {"error": str(e)}
            continue
        for _ in range(120):
            app.update()
            if f.exists() and f.stat().st_size > 0:
                break
        out[name] = {"file": str(f), "ok": f.exists()}
        log(f"  vpcap {name}: {out[name]}")
    return out


def _apply_scene_render_settings(st) -> dict:
    """The scene agent's own function (nbhd_agent.kit_commands._apply_render_settings, feat/isaac-agent) on the root
    layer's customLayerData renderSettings; falls back to the same 3-line mapping if the agent can't be imported."""
    rs = dict(st.GetRootLayer().customLayerData.get("renderSettings") or {})
    try:
        sys.path.insert(0, "/work/repo/isaac/exts/neighborhood.agent")
        from nbhd_agent.kit_commands import _apply_render_settings
        return {"via": "nbhd_agent.kit_commands._apply_render_settings", "applied": _to_jsonable(_apply_render_settings(rs))}
    except Exception as e:  # noqa: BLE001
        out = {}
        for k, v in rs.items():
            key = "/" + k.replace(":", "/")
            settings.set(key, float(v))
            out[key] = settings.get(key)
        return {"via": f"same mapping inline (agent import failed: {type(e).__name__}: {e})", "applied": _to_jsonable(out)}


def t_expo() -> dict:
    """Plain open vs the scene agent's exposure, same camera + frame, one container (coordinator, Dec 8): Kit does not
    apply customLayerData renderSettings on open (A_day: authored shutter 1013.6, applied 50). For each view: capture
    A (as opened), apply the agent's settings, capture B; mean linear luminance of each and B vs A in stops.
    Views: --expo-views (camera prims or names in --views-json), time --expo-t."""
    st = stage()
    keys = ["/rtx/post/tonemap/op", "/rtx/post/tonemap/filmIso", "/rtx/post/tonemap/fNumber", "/rtx/post/tonemap/cameraShutter",
            "/rtx/post/histogram/enabled"]
    xv = _extra_views()
    cams = [xv.get(v, v) for v in a.expo_views.split(",") if v]
    omni.timeline.get_timeline_interface().set_current_time(a.expo_t)
    updates(10)

    def lum(rgb):
        v = np.asarray(rgb)[..., :3].astype(np.float64) / 255.0
        lin = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
        return float((0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]).mean())
    out = {"t": a.expo_t, "before": {k: _to_jsonable(settings.get(k)) for k in keys}, "views": {}}
    shots = {}
    for c in cams:
        nm = c.strip("/").replace("/", "_")
        shots[c] = {"A_plain": lum(capture(c, subframes=16, name=f"expo_{nm}_A_plain")["rgb"])}
    out["apply"] = _apply_scene_render_settings(st)
    updates(30)
    out["after"] = {k: _to_jsonable(settings.get(k)) for k in keys}
    for c in cams:
        nm = c.strip("/").replace("/", "_")
        shots[c]["B_agent"] = lum(capture(c, subframes=16, name=f"expo_{nm}_B_agent")["rgb"])
        A, B = shots[c]["A_plain"], shots[c]["B_agent"]
        out["views"][c] = {"A_plain_lum": round(A, 5), "B_agent_lum": round(B, 5),
                           "B_vs_A_stops": round(float(np.log2(max(B, 1e-9) / max(A, 1e-9))), 2)}
        log(f"  expo {c}: {out['views'][c]}")
    return out


def t_nearfield() -> dict:
    """Which lot cameras look through a part of their own house (Dec 8: Lot_0046's FrontDoor camera, its coach lantern
    0.51 m away covering ~1/3 of the frame). Measured, not estimated: one session camera takes each lot camera's world
    transform + lens in turn; distance_to_camera at --nf-res; share of pixels nearer than --nf-dist. Phase-B clip
    picks skip cameras over --nf-max-share. Static parts only (t = --expo-t)."""
    st = stage()
    w, h = (int(v) for v in a.nf_res.split("x"))
    cams = sorted(str(p.GetPath()) for p in Usd.PrimRange(st.GetPrimAtPath("/World/Lots"))
                  if p.IsA(UsdGeom.Camera) and "/Cameras/" in str(p.GetPath()))
    with Usd.EditContext(st, st.GetSessionLayer()):
        nf = UsdGeom.Camera.Define(st, "/GpuSession/NearField")
        op = nf.AddTransformOp()
    rp = rep.create.render_product("/GpuSession/NearField", (w, h))
    an = rep.AnnotatorRegistry.get_annotator("distance_to_camera")
    an.attach(rp)
    tc = Usd.TimeCode(a.expo_t * st.GetTimeCodesPerSecond())
    rows, t0 = {}, time.perf_counter()
    for i, c in enumerate(cams):
        src = UsdGeom.Camera(st.GetPrimAtPath(c))
        with Usd.EditContext(st, st.GetSessionLayer()):
            op.Set(UsdGeom.Xformable(src).ComputeLocalToWorldTransform(tc))
            for at in ("focalLength", "horizontalAperture", "verticalAperture", "clippingRange"):
                v = src.GetPrim().GetAttribute(at).Get(tc)
                if v is not None:
                    nf.GetPrim().GetAttribute(at).Set(v)
        dep = None
        for _ in range(2):                                   # first step after a move can return the previous view
            rep.orchestrator.step(rt_subframes=1)
            dep = _raw(an.get_data())[0].reshape(h, w)
        ok = np.isfinite(dep) & (dep > 0)
        near = ok & (dep < a.nf_dist)
        rows[c] = {"near_share": round(float(near.mean()), 4),
                   "min_m": round(float(dep[ok].min()), 2) if ok.any() else None}
        if i % 30 == 0:
            log(f"  nearfield {i}/{len(cams)} {c}: {rows[c]}")
    an.detach()
    rp.destroy()
    blocked = {c: r for c, r in rows.items() if r["near_share"] > a.nf_max_share}
    (a.out / "nearfield.json").write_text(json.dumps(rows, indent=1))
    log(f"  nearfield: {len(blocked)} of {len(rows)} cameras have > {a.nf_max_share:.0%} of pixels nearer than {a.nf_dist} m")
    return {"cameras": len(rows), "dist_m": a.nf_dist, "max_share": a.nf_max_share, "blocked": len(blocked),
            "worst": sorted(blocked.items(), key=lambda kv: -kv[1]["near_share"])[:20],
            "seconds": round(time.perf_counter() - t0, 1)}


def _near_share(cam: str, t: float, res=(480, 270)) -> float:
    """Share of the camera's pixels nearer than --nf-dist (its own house part in the lens: Lot_0046's lantern)."""
    rp = rep.create.render_product(cam, res)
    an = rep.AnnotatorRegistry.get_annotator("distance_to_camera")
    an.attach(rp)
    omni.timeline.get_timeline_interface().set_current_time(t)
    dep = None
    for _ in range(3):
        rep.orchestrator.step(rt_subframes=1)
        dep = _raw(an.get_data())[0].reshape(res[1], res[0])
    an.detach()
    rp.destroy()
    ok = np.isfinite(dep) & (dep > 0)
    return round(float((ok & (dep < a.nf_dist)).mean()), 4)


def _gate(name: str) -> str:
    """Pause after first frames so the coordinator/Sam can flag a problem before the full render: wait for
    <out>/go or <out>/stop_<name> (or <out>/stop) up to --gate-s seconds; 'go' on timeout."""
    t0 = time.monotonic()
    log(f"  gate {name}: first frames written; waiting up to {a.gate_s:.0f} s for {a.out}/go or stop_{name}")
    while time.monotonic() - t0 < a.gate_s:
        if (a.out / "go").exists():
            return "go"
        if (a.out / f"stop_{name}").exists() or (a.out / "stop").exists():
            return "stop"
        app.update()
        time.sleep(1.0)
    return "go (timeout)"


def _record(cam: str, t0: float, n: int, d: Path, res, fps: float, subframes: int) -> dict:
    """The clip recorder's set-time path (clip_host): timeline paused, set_current_time per frame, t += 1/fps."""
    d.mkdir(parents=True, exist_ok=True)
    tl = omni.timeline.get_timeline_interface()
    tl.pause()
    rp = rep.create.render_product(cam, res)
    an = rep.AnnotatorRegistry.get_annotator("rgb")
    an.attach(rp)
    tl.set_current_time(t0)
    for _ in range(3):
        rep.orchestrator.step(rt_subframes=subframes)
    t, t1 = t0, time.perf_counter()
    for k in range(n):
        tl.set_current_time(t)
        app.update()
        try:
            rep.orchestrator.step(rt_subframes=subframes, delta_time=0.0)
        except TypeError:
            rep.orchestrator.step(rt_subframes=subframes)
        write_png(d / f"{k:05d}.png", np.asarray(an.get_data()).reshape(res[1], res[0], -1))
        t += 1.0 / fps
    an.detach()
    rp.destroy()
    return {"frames": n, "render_s": round(time.perf_counter() - t1, 1), "t0": t0, "fps": fps}


def t_aerial() -> dict:
    """The whole neighbourhood from the air (the overview video): a camera orbiting the map's centre, --aer-height up,
    at a radius that frames the lots, --aer-deg of arc over --aer-s seconds, recorded with the clip recorder's set-time
    path at 1280x720 -> <out>/aerial/NNNNN.png (mp4 made on the Mac). The orbit is time-sampled on a session-layer
    camera, so the scene's files are untouched."""
    st = stage()
    tcps = st.GetTimeCodesPerSecond() or 60.0
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(
        st.GetPrimAtPath("/World/Lots")).ComputeAlignedRange()
    c = (box.GetMin() + box.GetMax()) / 2
    half = max(box.GetSize()[0], box.GetSize()[1]) / 2
    r = half * a.aer_radius
    centre = Gf.Vec3d(c[0], c[1], 0)
    t0 = 20.0
    n = int(a.aer_s * 30)
    with Usd.EditContext(st, st.GetSessionLayer()):
        cam = UsdGeom.Camera.Define(st, "/AerialShot")
        cam.CreateFocalLengthAttr(a.aer_focal); cam.CreateHorizontalApertureAttr(20.955); cam.CreateVerticalApertureAttr(11.787)
        cam.CreateClippingRangeAttr(Gf.Vec2f(1.0, 20000))
        op = UsdGeom.Xformable(cam).AddTransformOp()
        for k in range(n + 1):
            ang = math.radians(a.aer_start + a.aer_deg * k / n)
            eye = centre + Gf.Vec3d(math.cos(ang) * r, math.sin(ang) * r, a.aer_height)
            op.Set(Gf.Matrix4d().SetLookAt(eye, centre, Gf.Vec3d(0, 0, 1)).GetInverse(), Usd.TimeCode((t0 + k / 30.0) * tcps))
    updates(10)
    rec = _record("/AerialShot", t0, n, a.out / "aerial", (1280, 720), 30.0, 4)
    log(f"  aerial: {rec}")
    return {"centre": [round(c[0], 1), round(c[1], 1)], "lots_size_m": [round(v, 1) for v in box.GetSize()], "radius_m": round(r, 1),
            "height_m": a.aer_height, **rec}


def t_secclips() -> dict:
    """Phase-B security clips (website): --sec-json candidates (ranked offline from the export's animation: moving car
    + walker in view, on-screen size), near-field filter (skip cameras with > --nf-max-share of pixels nearer than
    --nf-dist), first frame of the first --sec-n survivors -> <out>/secclips/<id>_first.png, gate (pause for a look),
    then each clip at --sec-res / --sec-fps for its dur_s -> <out>/secclips/<id>/NNNNN.png (mp4 made on the Mac)."""
    w, h = (int(v) for v in a.sec_res.split("x"))
    cands = json.loads(a.sec_json.read_text())["clips"]
    od = a.out / "secclips"
    od.mkdir(parents=True, exist_ok=True)
    picked, out = [], {"candidates": []}
    for c in cands:
        ns = _near_share(c["camera"], c["start_s"])
        row = {"id": c["id"], "camera": c["camera"], "start_s": c["start_s"], "near_share": ns,
               "skip": ns > a.nf_max_share}
        out["candidates"].append(row)
        log(f"  secclips candidate {c['id']}: near_share {ns} {'SKIP' if row['skip'] else ''}")
        if not row["skip"]:
            picked.append(c)
            if len(picked) >= a.sec_n:
                break
    tl = omni.timeline.get_timeline_interface()
    tl.pause()
    for c in picked:
        tl.set_current_time(c["start_s"])
        updates(3)
        capture(c["camera"], res=(w, h), subframes=8, name=f"secclips/{c['id']}_first")
    (a.out / "secclips_first.json").write_text(json.dumps({"picked": [c["id"] for c in picked], **out}, indent=1))
    out["gate"] = _gate("secclips")
    if out["gate"] == "stop":
        return out
    out["clips"] = {}
    for c in picked:
        if (a.out / f"stop_{c['id']}").exists():
            out["clips"][c["id"]] = "stopped"
            continue
        out["clips"][c["id"]] = _record(c["camera"], c["start_s"], int(round(c["dur_s"] * a.sec_fps)), od / c["id"],
                                        (w, h), a.sec_fps, 4)
        log(f"  secclips {c['id']}: {out['clips'][c['id']]}")
    return out


def t_livecheck() -> dict:
    """Why a live set_time_of_day blacked out the clip host (Dec 8): the opened scene is the cloud 0 copy; --lc-new holds
    the files live.apply wrote for cloud 0.7 (environment.usda, scene.usda, assets/environment/*.exr). Captures the same
    camera: A as opened; B after the agent's own layer sync of environment.usda only (sky + lights) and 4 s later;
    C after also applying the new scene.usda's render settings (exposure) with the agent's function. Mean RGB each."""
    import shutil
    sys.path.insert(0, "/work/repo/isaac/exts/neighborhood.agent")
    from nbhd_agent.layer_sync import refresh_files
    from nbhd_agent.kit_commands import _apply_render_settings
    st = stage()
    cam = a.lc_camera
    def shot(tag):
        rgb = capture(cam, name=f"livecheck_{tag}")["rgb"][..., :3]
        m = round(float(rgb.mean()), 2)
        log(f"  livecheck {tag}: mean {m}")
        return m
    out = {"camera": cam, "A_opened": shot("A")}
    scene_dir = Path(st.GetRootLayer().realPath).parent
    for f in a.lc_new.glob("assets/environment/*.exr"):     # copyfile: contents only (the container's uid may not
        if not (scene_dir / "assets" / "environment" / f.name).exists():   # chmod files the host user owns)
            shutil.copyfile(f, scene_dir / "assets" / "environment" / f.name)
    shutil.copyfile(a.lc_new / "environment.usda", scene_dir / "environment.usda")
    by_name = {Path(l.realPath).name: l for l in st.GetLayerStack(includeSessionLayers=False) if l.realPath}
    r = refresh_files(by_name, ["environment.usda"], root=Path(st.GetRootLayer().realPath).name)
    out["sync"] = {k: {kk: vv for kk, vv in v.items() if kk != "fresh"} for k, v in r.items()}
    updates(5)
    out["B_env_synced"] = shot("B")
    t0 = time.monotonic()
    while time.monotonic() - t0 < 4:
        app.update()
    out["B_after_4s"] = shot("B4")
    fresh = Sdf.Layer.OpenAsAnonymous(str(a.lc_new / "scene.usda"))
    rs = dict(fresh.customLayerData.get("renderSettings") or {})
    before = {"/" + k.replace(":", "/"): settings.get("/" + k.replace(":", "/")) for k in rs}
    out["render_settings"] = {"before": _to_jsonable(before), "applied": _to_jsonable(_apply_render_settings(rs))}
    updates(5)
    out["C_settings_applied"] = shot("C")
    return out


def t_livebisect() -> dict:
    """Which value of a live environment change blacks out the render (Dec 8): every attribute whose default differs
    between the open environment.usda and --lc-new/environment.usda is set on the open layer ONE AT A TIME
    (cumulative, file order), with a capture (mean RGB) after each. The first step that goes black is the culprit.
    New sky textures are copied in first (contents only)."""
    import shutil
    st = stage()
    cam = a.lc_camera
    scene_dir = Path(st.GetRootLayer().realPath).parent
    for f in a.lc_new.glob("assets/environment/*.exr"):
        if not (scene_dir / "assets" / "environment" / f.name).exists():
            shutil.copyfile(f, scene_dir / "assets" / "environment" / f.name)
    open_env = next(l for l in st.GetLayerStack(includeSessionLayers=False) if l.realPath and l.realPath.endswith("environment.usda"))
    new_env = Sdf.Layer.OpenAsAnonymous(str(a.lc_new / "environment.usda"))
    diffs = []
    def walk(path):
        spec = new_env.GetAttributeAtPath(path)
        if spec is not None:
            old = open_env.GetAttributeAtPath(path)
            if old is None or old.default != spec.default:
                diffs.append((str(path), spec.default))
    new_env.Traverse(Sdf.Path("/"), walk)
    def mean(tag):
        m = round(float(capture(cam, name=f"bisect_{tag}")["rgb"][..., :3].mean()), 2)
        log(f"  bisect {tag}: mean {m}")
        return m
    out = {"camera": cam, "steps": [{"set": "(as opened)", "mean": mean("0")}]}
    for i, (path, value) in enumerate(diffs, 1):
        open_env.GetAttributeAtPath(path).default = value
        updates(5)
        out["steps"].append({"set": path, "value": str(value)[:80], "mean": mean(str(i))})
    return out


def t_livediff() -> dict:
    """What the agent's sync_layer does to the OPEN environment layer (Dec 8 blackout): dump the open layer as Kit holds
    it (<out>/env_open.usda) and list what it has that the file on disk doesn't (sync_layer deletes those); then run
    sync_layer against --lc-new/environment.usda, log its counts, capture."""
    import shutil
    sys.path.insert(0, "/work/repo/isaac/exts/neighborhood.agent")
    from nbhd_agent.layer_sync import sync_layer
    st = stage()
    scene_dir = Path(st.GetRootLayer().realPath).parent
    for f in a.lc_new.glob("assets/environment/*.exr"):
        if not (scene_dir / "assets" / "environment" / f.name).exists():
            shutil.copyfile(f, scene_dir / "assets" / "environment" / f.name)
    open_env = next(l for l in st.GetLayerStack(includeSessionLayers=False) if l.realPath and l.realPath.endswith("environment.usda"))
    (a.out / "env_open.usda").write_text(open_env.ExportToString())
    disk = Sdf.Layer.OpenAsAnonymous(open_env.realPath)
    only_open = []
    def walk(path):
        if disk.GetObjectAtPath(path) is None:
            only_open.append(str(path))
    open_env.Traverse(Sdf.Path("/"), walk)
    log(f"  livediff: open layer has {len(only_open)} specs the file doesn't: {only_open[:20]}")
    out = {"only_in_open_layer": only_open, "before": round(float(capture(a.lc_camera, name='diff_A')['rgb'][..., :3].mean()), 2)}
    new_env = Sdf.Layer.OpenAsAnonymous(str(a.lc_new / "environment.usda"))
    if a.lc_no_changeblock:                    # TEST ONLY: the agent's sync_layer with its Sdf.ChangeBlock as a no-op
        import contextlib
        import nbhd_agent.layer_sync as ls
        ls.Sdf = __import__("types").SimpleNamespace(**{k: getattr(Sdf, k) for k in dir(Sdf) if not k.startswith("_")})
        ls.Sdf.ChangeBlock = contextlib.nullcontext
        log("  livediff: sync_layer WITHOUT its Sdf.ChangeBlock")
    out["no_changeblock"] = bool(a.lc_no_changeblock)
    out["sync_counts"] = sync_layer(open_env, new_env)
    log(f"  livediff sync counts: {out['sync_counts']}")
    updates(5)
    out["after"] = round(float(capture(a.lc_camera, name='diff_B')['rgb'][..., :3].mean()), 2)
    log(f"  livediff: before {out['before']} after {out['after']}")
    return out


def t_livestep() -> dict:
    """Bisect showed: the same 6 new environment values set one at a time WITH a capture after each stay lit; set by
    sync_layer (with or without its ChangeBlock) they go black. Two variants, the scene reopened between:
    S = each value set, then updates(--lc-gap) frames, no capture between; T = all set back to back, no frame between.
    Mean RGB after each."""
    import shutil
    st = stage()
    scene_dir = Path(st.GetRootLayer().realPath).parent
    for f in a.lc_new.glob("assets/environment/*.exr"):
        if not (scene_dir / "assets" / "environment" / f.name).exists():
            shutil.copyfile(f, scene_dir / "assets" / "environment" / f.name)
    new_env = Sdf.Layer.OpenAsAnonymous(str(a.lc_new / "environment.usda"))
    out = {}
    for variant in a.lc_variants.split(","):
        st = stage()
        open_env = next(l for l in st.GetLayerStack(includeSessionLayers=False) if l.realPath and l.realPath.endswith("environment.usda"))
        diffs = []
        def walk(path):
            spec = new_env.GetAttributeAtPath(path)
            if spec is not None:
                old = open_env.GetAttributeAtPath(path)
                if old is None or old.default != spec.default:
                    diffs.append((path, spec.default))
        new_env.Traverse(Sdf.Path("/"), walk)
        before = round(float(capture(a.lc_camera, name=f"step_{variant}0")["rgb"][..., :3].mean()), 2)
        for path, value in diffs:
            spec = open_env.GetAttributeAtPath(path)
            if variant == "U":                       # as layer_sync._sync_info writes a value
                spec.SetInfo("default", new_env.GetAttributeAtPath(path).GetInfo("default"))
            else:
                spec.default = value
            if variant == "S":
                updates(a.lc_gap)
        updates(5)
        after = round(float(capture(a.lc_camera, name=f"step_{variant}1")["rgb"][..., :3].mean()), 2)
        out[variant] = {"n": len(diffs), "before": before, "after": after}
        log(f"  livestep {variant}: {out[variant]}")
        log(f"  livestep {variant} types: " + str([(str(p).split('/')[-1], open_env.GetAttributeAtPath(p).typeName.type.typeName,
                                                   type(open_env.GetAttributeAtPath(p).GetInfo('default')).__name__) for p, _ in diffs]))
        if True:
            open_env.Reload(force=True)                 # back to the file on disk (cloud 0) before T
            updates(10)
            log(f"  livestep reload: mean {round(float(capture(a.lc_camera, name='step_R')['rgb'][..., :3].mean()), 2)}")
    return out


def t_look() -> dict:
    out = {}
    for name, cam in standard_views().items():
        c = capture(cam, subframes=16, name=f"look_{name}")
        out[name] = {"red_share": red_share(c["rgb"]), "mean_rgb": [round(float(v), 1) for v in c["rgb"][..., :3].mean((0, 1))]}
        log(f"  look {name}: {out[name]}")
    out["pass_no_red"] = all(v["red_share"] < 0.001 for v in out.values() if isinstance(v, dict))
    return out


def _extra_views() -> dict:
    """--cams (scene cameras) + --views-json (free cameras) -> {name: camera path}."""
    v = {}
    for spec in [c for c in a.cams.split(",") if c]:
        path = find_camera(spec)
        v[spec.replace("/", "_").replace(":", "_")] = path
    if a.views_json and a.views_json.exists():
        for name, d in json.loads(a.views_json.read_text()).items():
            v[name] = look_at_camera(f"View_{name}", d["eye"], d["target"], focal=d.get("focal_mm", 18.0))
    return v


def t_cams() -> dict:
    """Stills from --cams / --views-json (e.g. the night glow probe's /World/ProbeCam), RTX real-time, 16 subframes."""
    out = {}
    for name, cam in _extra_views().items():
        if not cam:
            out[name] = {"error": "camera not found"}
            continue
        c = capture(cam, subframes=16, name=f"cam_{name}")
        out[name] = {"camera": cam, "red_share": red_share(c["rgb"]),
                     "mean_rgb": [round(float(x), 1) for x in c["rgb"][..., :3].mean((0, 1))]}
        log(f"  cam {name}: {out[name]}")
    return out


def t_night() -> dict:
    st = stage()
    w = st.GetPrimAtPath("/World")
    out = {"night_pools": w.GetCustomData().get("night_pools"),
           "night_primvars": {pv.GetName(): pv.Get() for pv in UsdGeom.PrimvarsAPI(w).GetPrimvars() if "night" in pv.GetName()},
           "tonemap": {k: settings.get(k) for k in ("/rtx/post/tonemap/cameraShutter", "/rtx/post/tonemap/fNumber",
                                                   "/rtx/post/tonemap/filmIso")},
           "moon": bool(st.GetPrimAtPath("/World/Environment/Moon"))}
    out.update(t_look())
    out["views"] = t_cams()                     # night-tune's views: Lot_0001-0003 FrontDoor, street loop, cul-de-sac
    out["pass_no_red"] = out["pass_no_red"] and all(v.get("red_share", 0) < 0.001 for v in out["views"].values())
    return out


def _to_jsonable(x):
    if isinstance(x, dict):
        return {k: _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    return x if isinstance(x, (int, float, str, bool, type(None))) else str(x)


def t_tonemap() -> dict:
    """Why Isaac reads ~1 stop darker than Karma in the darks: what was AUTHORED vs what Kit APPLIED, and an 18 %
    grey card measured before (HdrColor) and after (rgb = LdrColor) the tonemapper.
    1. authored: the root layer's customLayerData["renderSettings"] (usd_author.isaac_render_settings: ISO, f-number,
       cameraShutter) - Kit loads these when it opens the stage;
    2. applied: the whole /rtx/post settings subtree (tonemap op, exposure, histogram/auto-exposure, white point,
       colour correction, sRGB) dumped to tonemap_settings.json, plus the few keys that decide exposure, inline;
    3. the card: a 1 x 1 m horizontal quad, diffuse 0.18 (UsdPreviewSurface, session layer: not saved), 1 m above
       the street at --card-xy, seen from 2 m away at 35 mm; mean of its centre in HDR (linear) and display (sRGB 8-bit).
       A correctly exposed 18 % grey reads ~0.46 in sRGB (118/255); 1 stop under reads ~0.34 (87/255).
    UNVERIFIED: the "HdrColor" annotator name on 6.0 (falls back to rgb only)."""
    st = stage()
    authored = _to_jsonable(dict(st.GetRootLayer().customLayerData.get("renderSettings") or {}))
    post = _to_jsonable(settings.get("/rtx/post") or {})
    (a.out / "tonemap_settings.json").write_text(json.dumps(post, indent=1, default=str))
    keys = ["/rtx/post/tonemap/op", "/rtx/post/tonemap/filmIso", "/rtx/post/tonemap/fNumber",
            "/rtx/post/tonemap/cameraShutter", "/rtx/post/tonemap/whitepoint", "/rtx/post/tonemap/enableSrgbToGamma",
            "/rtx/post/histogram/enabled", "/rtx/post/histogram/whiteScale", "/rtx/post/tonemap/exposure",
            "/rtx/post/colorcorr/enabled", "/rtx/post/colorgrad/enabled"]
    applied = {k: _to_jsonable(settings.get(k)) for k in keys}
    x, y = (float(v) for v in a.card_xy.split(","))
    with Usd.EditContext(st, st.GetSessionLayer()):
        mesh = UsdGeom.Mesh.Define(st, "/GpuSession/GreyCard")
        h = 0.5
        mesh.CreatePointsAttr([(x - h, y - h, 1.0), (x + h, y - h, 1.0), (x + h, y + h, 1.0), (x - h, y + h, 1.0)])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateNormalsAttr([(0, 0, 1)] * 4)
        mat = UsdShade.Material.Define(st, "/GpuSession/GreyCardMat")
        sh = UsdShade.Shader.Define(st, "/GpuSession/GreyCardMat/Surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.18, 0.18, 0.18))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
        sh.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
        sh.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    cam = look_at_camera("GreyCardCam", (x, y - 1.2, 2.6), (x, y, 1.0), focal=35.0)
    updates(30)
    extra = ("HdrColor",)
    try:
        c = capture(cam, subframes=32, name="tonemap_greycard", extra=extra)
    except Exception as e:  # noqa: BLE001  (annotator name unverified on 6.0)
        log(f"  HdrColor annotator failed ({e}); rgb only")
        c = capture(cam, subframes=32, name="tonemap_greycard")
    hh, ww = c["rgb"].shape[:2]
    win = (slice(int(hh * .4), int(hh * .6)), slice(int(ww * .4), int(ww * .6)))
    ldr = float(c["rgb"][win][..., :3].mean() / 255.0)
    out = {"authored_renderSettings": authored, "applied": applied, "card_xy": [x, y],
           "card_display_srgb": round(ldr, 3), "card_display_8bit": round(ldr * 255),
           "stops_vs_ideal": round(float(np.log2(max(_srgb_to_lin(ldr), 1e-6) / 0.18)), 2)}
    if "HdrColor" in c:
        hdr = np.asarray(c["HdrColor"])
        try:
            hdr = hdr.reshape(hh, ww, -1)
            out["card_hdr_linear"] = round(float(hdr[win][..., :3].mean()), 4)
        except ValueError:
            out["card_hdr_linear"] = f"unexpected HdrColor shape {hdr.shape}"
    st.RemovePrim("/GpuSession/GreyCard")
    log(f"  tonemap: {out}")
    return out


def _srgb_to_lin(v: float) -> float:
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def t_dome() -> dict:
    st = stage()
    dome = next((UsdLux.DomeLight(p) for p in st.Traverse() if p.IsA(UsdLux.DomeLight)), None)
    if not dome or not a.alt_sky or not Path(a.alt_sky).exists():
        return {"skipped": f"no DomeLight, or --alt-sky {a.alt_sky!r} missing (st7_clouds not uploaded?)"}
    cam = look_at_camera("SkyUp", STREET_T["eye"], (STREET_T["target"][0], STREET_T["target"][1], 25.0), focal=14.0)
    before = capture(cam, subframes=8, name="dome_before")["rgb"].astype(np.float32)
    old = dome.GetTextureFileAttr().Get()
    t = time.perf_counter()
    with Usd.EditContext(st, st.GetSessionLayer()):
        dome.GetTextureFileAttr().Set(Sdf.AssetPath(a.alt_sky))
    changed_after, frames = None, 0
    while time.perf_counter() - t < 60:
        app.update()
        frames += 1
        if frames % 10 == 0:
            now = capture(cam, subframes=1)["rgb"].astype(np.float32)
            if float(np.abs(now - before).mean()) > 2.0:
                changed_after = round(time.perf_counter() - t, 2)
                break
    capture(cam, subframes=8, name="dome_after")
    with Usd.EditContext(st, st.GetSessionLayer()):
        dome.GetTextureFileAttr().Set(old)
    return {"old": str(old), "new": a.alt_sky, "changed_after_s": changed_after, "pass": changed_after is not None}


def _interp(keys: list, u: float):
    """Piecewise-linear point on keys (each [x, y, z]) at u in [0, 1]."""
    if len(keys) == 1:
        return keys[0]
    s = u * (len(keys) - 1)
    i = min(int(s), len(keys) - 2)
    f = s - i
    return [keys[i][k] + f * (keys[i + 1][k] - keys[i][k]) for k in range(3)]


def t_shots() -> dict:
    spec = json.loads(a.shots.read_text())
    scene_name = Path(a.scene).parent.name
    want = {s for s in a.shot_filter.split(",") if s}
    tl = omni.timeline.get_timeline_interface()
    tcps = stage().GetTimeCodesPerSecond()
    done = {}
    for shot in spec["shots"]:
        if (want and shot["id"] not in want) or (not want and shot["scene"] != scene_name):
            continue
        fps, secs = spec.get("fps", 30), shot["seconds"]
        n = int(fps * secs)
        d = a.out / "shots" / shot["id"]
        d.mkdir(parents=True, exist_ok=True)
        res = tuple(shot.get("res", spec.get("res", [1920, 1080])))
        cam_path = find_camera(shot["camera"]) if "camera" in shot else None
        if not cam_path:
            cam_path = look_at_camera(f"Shot_{shot['id']}", shot["eye"][0], shot["target"][0], focal=shot.get("focal", 18.0))
        rp = rep.create.render_product(cam_path, res)
        an = rep.AnnotatorRegistry.get_annotator("rgb")
        an.attach(rp)
        t = time.perf_counter()
        for i in range(n):
            u = i / max(1, n - 1)
            if "eye" in shot:
                look_at_camera(f"Shot_{shot['id']}", _interp(shot["eye"], u), _interp(shot["target"], u), focal=shot.get("focal", 18.0))
            tl.set_current_time(shot.get("start_s", 0.0) + i / fps)
            app.update()
            try:
                rep.orchestrator.step(rt_subframes=shot.get("subframes", spec.get("subframes", 4)), delta_time=0.0)
            except TypeError:
                rep.orchestrator.step(rt_subframes=shot.get("subframes", spec.get("subframes", 4)))
            write_png(d / f"{i:05d}.png", np.asarray(an.get_data()).reshape(res[1], res[0], -1))
            if i % 30 == 0:
                log(f"  shot {shot['id']} frame {i}/{n}")
        an.detach()
        rp.destroy()
        done[shot["id"]] = {"frames": n, "seconds_to_render": round(time.perf_counter() - t, 1), "res": list(res)}
        R["results"]["shots_partial"] = done
        save()
    return done


def t_orient() -> dict:
    cam = find_camera("OrientCam") or look_at_camera("OrientTop", (0, -6, 8), (0, 0, 0), focal=24.0)
    c = capture(cam, subframes=16, name="orient")
    return {"red_share": red_share(c["rgb"]), "camera": cam}


def _site_spec() -> dict:
    return json.loads(a.site_shots.read_text())


def _add_site_cameras() -> None:
    """The website's free cameras (/SiteShots/<id>, Z up, m) as a session-layer sublayer: never saved into the scene."""
    st = stage()
    sl = st.GetSessionLayer()
    path = str(a.site_cameras)
    if path not in sl.subLayerPaths:
        sl.subLayerPaths.append(path)
    updates(5)


def _still(shot_id: str, cam: str, res, subframes=None) -> dict:
    a.captures.mkdir(parents=True, exist_ok=True)
    c = capture(cam, res=tuple(res), subframes=subframes or a.still_subframes)
    write_png(a.captures / f"{shot_id}.png", c["rgb"])
    write_png(a.out / f"{shot_id}.png", c["rgb"])
    return {"camera": cam, "res": list(res), "red_share": red_share(c["rgb"]),
            "mean_rgb": [round(float(v), 1) for v in c["rgb"][..., :3].mean((0, 1))]}


def t_site() -> dict:
    """The website's stills from this scene (shots.json, PR #102): free cameras from site_cameras.usda, or a scene camera.
    isaac_ui is a window screenshot (streaming client, step e), not a capture; the history shots are already Isaac."""
    spec = _site_spec()
    _add_site_cameras()
    default_res = spec["defaults"]["res"]
    out = {}
    for sid in [s for s in a.site_ids.split(",") if s]:
        shot = next((x for x in spec["shots"] if x["id"] == sid), None)
        if shot is None:
            out[sid] = {"error": "not in shots.json"}
            continue
        cam = shot["view"].get("camera") or f"/SiteShots/{sid}"
        if not stage().GetPrimAtPath(cam):
            out[sid] = {"error": f"camera {cam} not on the stage"}
            continue
        omni.timeline.get_timeline_interface().set_current_time(shot.get("start_s", 20.0))
        out[sid] = _still(sid, cam, shot.get("res", default_res))
        log(f"  site {sid}: {out[sid]}")
        save()
    return out


def t_presets() -> dict:
    """One still per preset scene (preset_<name>) from the shared preset view, several scenes in one Kit process
    (no memory numbers are taken; a hang is caught by run_all's silence kill and the rerun skips captured ones)."""
    spec = _site_spec()
    res = spec["defaults"]["res"]
    out = {}
    for sc in [x for x in a.scenes.split(",") if x]:
        name = Path(sc).parent.name
        sid = f"preset_{name}"
        if (a.captures / f"{sid}.png").exists():
            out[sid] = {"skipped": "already captured"}
            continue
        try:
            s_open = open_stage(sc)
            _add_site_cameras()
            omni.timeline.get_timeline_interface().set_current_time(20.0)
            cam = "/SiteShots/preset_view"
            if not stage().GetPrimAtPath(cam):
                v = spec["preset_shot"]["view"]
                cam = look_at_camera("preset_view", v["eye"], v["target"], focal=v.get("focal_mm", 30))
            out[sid] = {"open_s": round(s_open, 1), **_still(sid, cam, res)}
        except Exception as e:  # noqa: BLE001
            out[sid] = {"error": f"{type(e).__name__}: {e}"}
        log(f"  preset {sid}: {out[sid]}")
        R["results"]["presets_partial"] = out
        save()
    return out


TASKS = {"control": t_control, "open": t_open, "fps": t_fps, "aerial": t_aerial, "leaftest": t_leaftest, "membase": t_membase, "ablate": t_ablate, "people": t_people, "look": t_look,
         "night": t_night, "dome": t_dome, "shots": t_shots, "orient": t_orient,
         "site": t_site, "presets": t_presets, "cams": t_cams, "motion": t_motion, "labels": t_labels, "vpcap": t_vpcap, "expo": t_expo, "nearfield": t_nearfield, "secclips": t_secclips, "livecheck": t_livecheck, "livebisect": t_livebisect, "livediff": t_livediff, "livestep": t_livestep,
         "tonemap": t_tonemap}


def main() -> None:
    tasks = [t for t in a.tasks.split(",") if t]
    unknown = [t for t in tasks if t not in TASKS]
    if unknown:
        raise SystemExit(f"unknown tasks {unknown}; known: {', '.join(TASKS)}")
    if any(t not in ("control", "presets") for t in tasks) and not a.scene:
        raise SystemExit("--scene is required for every task but control")
    updates(60)                                          # let the renderer finish starting (Dec 5 segfault)
    ov = overlay.check(app, ctx, rep, settings, a.out / "overlay_check.png", write_png)
    R["overlay_check"] = ov
    save()
    log(f"overlay check: {ov}")
    if not ov["pass"] and not a.allow_overlay:
        log("OVERLAY ON (grid/gizmo/HUD lines on an empty stage): stopping before any capture; see overlay_check.png")
        R["finished"] = "stopped: overlay"
        save()
        app.close()
        sys.exit(3)
    for name in tasks:
        log(f"task {name} start (gpu {gpu_mem_mib()} MiB)")
        t = time.perf_counter()
        try:
            r = TASKS[name]()
        except Exception as e:  # noqa: BLE001  one task's error is recorded; the rest still run
            r = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}
        r["seconds"] = round(time.perf_counter() - t, 1)
        R["results"][name] = r
        save()
        log(f"task {name} done in {r['seconds']} s{' ERROR ' + r['error'] if 'error' in r else ''}")
    R["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()
    log("ALL DONE")
    app.close()


if __name__ == "__main__":
    main()
