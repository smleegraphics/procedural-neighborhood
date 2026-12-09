"""GPU probe for the scene agent (docs/internal/DEMO_SCRIPT.md, "GPU probe"): drive the real neighborhood.agent
extension in Isaac Sim 6.0 and record what works. Runs wherever the extension is reachable: on the Mac
through the tunnel (ssh -N -L 8899:127.0.0.1:8899 isaac-s2-gcp), or on the GPU machine itself.

    PYTHONPATH=python .venv/bin/python scripts/isaac/agent_probe.py --out out/agent_probe \
        --scene /work/scenes/demo/scene.usda --second /work/scenes/demo__night/scene.usda \
        --restart "ssh isaac-s2-gcp 'bash ~/isaac/repo/isaac/gpu/agent_restart.sh {scene}'"

Pass rules (each step's "pass" in <out>/agent_probe.json):
  P1 channel: status answers; frame_age_s < 2 (Kit is stepping the extension: the update subscription works)
  P2 open:    open_scene of --scene ok within --load-timeout
  P3 cameras: list_cameras finds lot cameras; show_camera + render return 3 distinct PNGs (> 20 kB each)
  P4 hide:    set_visible traffic off/on ok (compare the two PNGs by eye)
  P5 refresh: refresh_layers on the unchanged security layer: finds it, syncs nothing, times it
  P6 fly:     fly over 3 waypoints reports fps; the final PNG differs from the start
  P7 reload:  open_scene of --second ok (a second big scene in one process: the resource-descriptor hang risk)
  P8 restart: the restart command brings the extension back with --scene open within --restart-wait
Each PNG lands in <out>/ for a look. Nothing here edits files on the GPU machine.
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from scene_agent.isaac_client import IsaacClient, IsaacUnreachable  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8899)
ap.add_argument("--out", type=Path, default=Path("out/agent_probe"))
ap.add_argument("--scene", required=True, help="scene.usda as Isaac sees it")
ap.add_argument("--second", help="another scene.usda to reload into the same process (P7)")
ap.add_argument("--restart", help="restart command with {scene} (P8); omit to skip")
ap.add_argument("--load-timeout", type=float, default=600)
ap.add_argument("--restart-wait", type=float, default=300)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
c = IsaacClient(a.host, a.port, connect_timeout_s=5, command_timeout_s=120)
res: dict = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": {}}


def save():
    (a.out / "agent_probe.json").write_text(json.dumps(res, indent=2))


def step(key: str, fn):
    t = time.monotonic()
    try:
        ok, info = fn()
    except (IsaacUnreachable, KeyError, ValueError) as e:
        ok, info = False, {"error": f"{type(e).__name__}: {e}"}
    res["steps"][key] = {"pass": bool(ok), "s": round(time.monotonic() - t, 1), **info}
    print(f"{'PASS' if ok else 'FAIL'} {key} {json.dumps(info)[:240]}", flush=True)
    save()
    return ok, info


def png(name: str, camera: str | None = None) -> dict:
    r = c.request("render", **({"camera": camera} if camera else {}), name=f"{name}.png")
    if not r.get("ok"):
        return {"ok": False, "error": r.get("error")}
    data = base64.b64decode(r["png_base64"])
    (a.out / f"{name}.png").write_bytes(data)
    return {"ok": True, "bytes": len(data), "capture_s": r.get("capture_s"), "head": data[:4096]}


def p1():
    s = c.request("status", timeout_s=5)
    return s.get("ok") and s.get("frame_age_s", 99) < 2, {k: s.get(k) for k in ("frame_age_s", "protocol", "commands")}


def p2():
    r = c.request("open_scene", timeout_s=a.load_timeout, path=a.scene, load_timeout_s=a.load_timeout)
    return r.get("ok"), {k: r.get(k) for k in ("open_s", "error")}


cams: list[str] = []


def p3():
    r = c.request("list_cameras")
    cams.extend([x for x in r.get("cameras", []) if "/Lots/" in x][:3])
    shots = []
    for i, cam in enumerate(cams):
        c.request("show_camera", camera=cam)
        shots.append(png(f"P3_cam{i}"))
    heads = {s.get("head") for s in shots if s.get("ok")}
    ok = len(cams) == 3 and all(s.get("ok") and s["bytes"] > 20_000 for s in shots) and len(heads) == 3
    return ok, {"count": r.get("count"), "cameras": cams, "bytes": [s.get("bytes") for s in shots],
                "capture_s": [s.get("capture_s") for s in shots]}


def p4():
    if not cams:
        return False, {"error": "no camera from P3"}
    c.request("show_camera", camera=cams[0])
    off = c.request("set_visible", group="traffic", visible=False)
    a_ = png("P4_traffic_hidden")
    on = c.request("set_visible", group="traffic", visible=True)
    b_ = png("P4_traffic_shown")
    return off.get("ok") and on.get("ok") and a_.get("ok") and b_.get("ok"), {"prims": off.get("prims")}


def p5():
    """refresh_layers' Kit side: find the open security layer, reread its file, sync in place.
    Unchanged file -> nothing to do; the timing is the floor of a live change in Kit. (A real
    change: `python -m scene_agent tool set_camera '{"fov": 112}'` on the Mac, see DEMO_SCRIPT.)"""
    r = c.request("refresh_layers", files=["security.usdc"])
    shot = png("P5_after_refresh")
    counts = (r.get("layers") or {}).get("security.usdc", {})
    nothing = not any(v for k, v in counts.items() if k not in ("sync_s",))
    return r.get("ok") and nothing and shot.get("ok"), {"counts": counts, "sync_s": r.get("sync_s"),
                                                       "settle_s": r.get("settle_s"), "error": r.get("error")}


def p6():
    start = png("P6_start")
    r = c.request("fly", timeout_s=120, waypoints=[[-60, -60, 25], [0, 0, 25], [60, 60, 25]], frames_per_leg=120)
    end = png("P6_end")
    return r.get("ok") and start.get("head") != end.get("head"), {"fps": r.get("fps"), "seconds": r.get("seconds")}


def p7():
    if not a.second:
        return True, {"skipped": "no --second"}
    r = c.request("open_scene", timeout_s=a.load_timeout, path=a.second, load_timeout_s=a.load_timeout)
    ping = c.ping()
    return r.get("ok"), {"open_s": r.get("open_s"), "error": r.get("error"), "frame_age_s": ping.get("frame_age_s")}


def p8():
    if not a.restart:
        return True, {"skipped": "no --restart"}
    t = time.monotonic()
    subprocess.run(a.restart.format(scene=a.scene), shell=True, check=True, timeout=120)
    time.sleep(10)
    up = c.wait_until_up(a.restart_wait)
    if not up:
        return False, {"error": f"extension not back within {a.restart_wait} s"}
    while time.monotonic() - t < a.restart_wait + a.load_timeout:
        info = c.request("scene_info", timeout_s=10)
        if info.get("scene") and not c.ping().get("busy"):
            return info["scene"] == a.scene, {"scene": info["scene"], "back_s": round(time.monotonic() - t, 1)}
        time.sleep(5)
    return False, {"error": "scene never finished opening after the restart"}


for key, fn in (("P1_channel", p1), ("P2_open", p2), ("P3_cameras", p3), ("P4_hide", p4), ("P5_refresh", p5),
                ("P6_fly", p6), ("P7_reload", p7), ("P8_restart", p8)):
    ok, _ = step(key, fn)
    if key in ("P1_channel", "P2_open") and not ok:
        print("stopping: the channel or the first open failed; see the Kit log (docker logs isim)")
        break
save()
print(f"\n{sum(s['pass'] for s in res['steps'].values())}/{len(res['steps'])} pass; {a.out / 'agent_probe.json'}")
