"""Headless Isaac Sim with the scene agent's Kit extension AND a clip recorder (docs/internal/GPU_SESSION_RUNBOOK.md §2h).

    /isaac-sim/python.sh /work/repo/isaac/gpu_session/clip_host.py --scene /work/scenes/agent/bryn_mawr_default/scene.usda

Like isaac/run_headless.py (feat/isaac-agent): enables neighborhood.agent (socket on 127.0.0.1:8899) so the scene
agent's tools change the live scene exactly as in the demo. On top, it records website clips, driven by files that
clips.py (on the Mac) writes over ssh into /work/clips/ctl/:

  <id>.start.json  {"camera": prim, "res": [w, h], "fps": 30, "pre": 60, "post": 120, "start_s": 20, "subframes": 4}
      -> renders `pre` frames (the ~2 s before), writes <id>.ready, then PAUSES: the timeline stops, Kit keeps
         updating so the extension can apply the agent's change (refresh_layers, set_visible, load_scene ...)
  <id>.go          -> renders `post` frames (the ~4 s after), writes <id>.done (json stats)
Frames: /work/results/clips/<id>/NNNNN.png. Video time is render time, not wall time: each frame advances the timeline
by 1/fps whatever the GPU takes, and the agent's change lands exactly at the cut between `pre` and `post` (its
wall-clock latency, e.g. a scene load, is not in the clip; the website caption says what was called).
A stage replaced by load_scene is picked up: the site cameras are re-added and the render product rebuilt.
"""
from __future__ import annotations

import argparse
import json
import sys
import struct
import time
import zlib
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", default="")
ap.add_argument("--port", type=int, default=8899)
ap.add_argument("--exts", default="/work/repo/isaac/exts", help="folder holding neighborhood.agent (feat/isaac-agent)")
ap.add_argument("--site-cameras", default="/work/site/site_cameras.usda")
ap.add_argument("--ctl", type=Path, default=Path("/work/clips/ctl"))
ap.add_argument("--frames-out", type=Path, default=Path("/work/results/clips"))
a = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

# The app viewport is not what is filmed (each clip has its own render product at its res); at 1920x1080 its buffers
# plus a 1080p clip product ran the L4 out of memory on seed 7 (~20 GB scene; ERROR_OUT_OF_DEVICE_MEMORY, Dec 8).
# 1280x720 = session_runner's default, which filmed the 1080p security clips fine.
app = SimulationApp({"headless": True, "width": 1280, "height": 720})

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402

s = carb.settings.get_settings()
ctx = omni.usd.get_context()
sys.path.insert(0, str(Path(__file__).resolve().parent))
import overlay  # noqa: E402  (no grid / gizmos / HUD: the cited setting + an empty-stage check, before the scene opens)
for _ in range(60):
    app.update()
OV = overlay.check(app, ctx, rep, s, a.frames_out / "overlay_check.png", None)
print(f"[clip] overlay check: {OV}", flush=True)
if not OV["pass"]:
    print("[clip] OVERLAY ON (grid/gizmo/HUD lines on an empty stage): not starting the agent; no clip would be clean", flush=True)
    app.close()
    sys.exit(3)
s.set("/exts/neighborhood.agent/host", "127.0.0.1")
s.set("/exts/neighborhood.agent/port", a.port)
s.set("/exts/neighborhood.agent/scene", a.scene)
mgr = omni.kit.app.get_app().get_extension_manager()
mgr.add_path(a.exts)                                   # as run_headless.py; add_path UNVERIFIED on 6.0
mgr.set_extension_enabled_immediate("neighborhood.agent", True)
tl = omni.timeline.get_timeline_interface()
a.ctl.mkdir(parents=True, exist_ok=True)
a.frames_out.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    print(f"[clip] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def write_png(path: Path, rgb) -> None:
    rgb = np.ascontiguousarray(rgb[..., :3].astype(np.uint8))
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 1)) + chunk(b"IEND", b""))


def stage_ready() -> bool:
    st = ctx.get_stage()
    if st is None:
        return False
    _, loaded, total = ctx.get_stage_loading_status()
    return total == 0 or loaded >= total


def add_site_cameras() -> None:
    sl = ctx.get_stage().GetSessionLayer()
    if a.site_cameras not in sl.subLayerPaths:
        sl.subLayerPaths.append(a.site_cameras)


class Recorder:
    def __init__(self, cid: str, spec: dict):
        self.id, self.spec = cid, spec
        self.res = tuple(spec.get("res", [1920, 1080]))
        self.fps = float(spec.get("fps", 30))
        self.sub = int(spec.get("subframes", 4))
        self.t = float(spec.get("start_s", 20.0))
        self.n = 0
        self.dir = a.frames_out / cid
        self.dir.mkdir(parents=True, exist_ok=True)
        for f in self.dir.glob("*.png"):
            f.unlink()
        self.stage_id = None
        self.rp = self.an = None

    def _bind(self) -> None:
        """(Re)build the render product when the stage is new: first frame, load_scene, or the agent's reopen of
        the same file for a change that adds or removes prims (dusk swaps the sun for the moon). That reopen keeps
        the root layer's identifier but destroys the render product, so key on the UsdContext's stage id."""
        st = ctx.get_stage()
        sid = (st.GetRootLayer().identifier, ctx.get_stage_id())
        if sid == self.stage_id and self.rp is not None:
            return
        if self.an is not None:
            self.an.detach()
            self.rp.destroy()
        add_site_cameras()
        for _ in range(5):
            app.update()
        cam = self.spec["camera"]
        if not st.GetPrimAtPath(cam):                  # e.g. clip_preset after the load: same free camera, new stage
            raise RuntimeError(f"camera {cam} not on {sid[0]}")
        self.rp = rep.create.render_product(cam, self.res)
        self.an = rep.AnnotatorRegistry.get_annotator("rgb")
        self.an.attach(self.rp)
        self.stage_id = sid
        for _ in range(3):                             # first steps after attaching can return empty buffers
            rep.orchestrator.step(rt_subframes=self.sub)

    def frames(self, k: int) -> float:
        self._bind()
        t0 = time.perf_counter()
        for _ in range(k):
            tl.set_current_time(self.t)
            app.update()
            try:
                rep.orchestrator.step(rt_subframes=self.sub, delta_time=0.0)
            except TypeError:                          # older Replicator: no delta_time
                rep.orchestrator.step(rt_subframes=self.sub)
            write_png(self.dir / f"{self.n:05d}.png", np.asarray(self.an.get_data()).reshape(self.res[1], self.res[0], -1))
            self.n += 1
            self.t += 1.0 / self.fps
            if self.n % 30 == 0:
                log(f"  {self.id}: frame {self.n}")
        return time.perf_counter() - t0

    def close(self) -> None:
        if self.an is not None:
            self.an.detach()
            self.rp.destroy()


def main() -> None:
    log("clip host up: neighborhood.agent enabled; waiting for the scene and <id>.start.json")
    rec, last_beat = None, 0.0
    while app.is_running():
        app.update()                                   # the extension serves the agent's commands in here
        if time.monotonic() - last_beat > 30:          # main-loop heartbeat (a hung Kit goes silent)
            log(f"  idle; stage ready={stage_ready()}")
            last_beat = time.monotonic()
        if rec is None:
            for f in sorted(a.ctl.glob("*.start.json")):
                if not stage_ready():
                    break
                cid = f.name[:-len(".start.json")]
                try:                                   # clips.py renames a complete file into place; still,
                    spec = json.loads(f.read_text())   # never let a half-written one kill the host: retry next poll
                except json.JSONDecodeError:
                    continue
                f.unlink()
                try:
                    rec = Recorder(cid, spec)
                    tl.pause()
                    pre_s = rec.frames(int(spec.get("pre", 60)))
                    (a.ctl / f"{cid}.ready").write_text(json.dumps({"pre_frames": rec.n, "render_s": round(pre_s, 1)}))
                    log(f"{cid}: pre done ({rec.n} frames, {pre_s:.1f} s); paused for the change")
                except Exception as e:  # noqa: BLE001
                    (a.ctl / f"{cid}.done").write_text(json.dumps({"error": f"{type(e).__name__}: {e}"}))
                    log(f"{cid}: ERROR {e}")
                    if rec:
                        rec.close()
                    rec = None
                break
        else:
            go = a.ctl / f"{rec.id}.go"
            if go.exists() and stage_ready():
                try:
                    spec = json.loads(go.read_text() or "{}")
                except json.JSONDecodeError:
                    spec = {}
                go.unlink()
                try:
                    for _ in range(int(spec.get("settle_updates", 10))):   # let a fresh stage/layer settle
                        app.update()
                    post_s = rec.frames(int(rec.spec.get("post", 120)))
                    out = {"frames": rec.n, "post_render_s": round(post_s, 1), "dir": str(rec.dir)}
                except Exception as e:  # noqa: BLE001
                    out = {"error": f"{type(e).__name__}: {e}", "frames": rec.n}
                (a.ctl / f"{rec.id}.done").write_text(json.dumps(out))
                log(f"{rec.id}: done {out}")
                rec.close()
                rec = None
    app.close()


main()
