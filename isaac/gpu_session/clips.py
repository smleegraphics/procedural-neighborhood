"""Record the website's 8 live-control clips (docs/internal/GPU_SESSION_RUNBOOK.md §2h), on the Mac.

    python3 isaac/gpu_session/clips.py --host $H --agent-repo ../isaac-agent [--only clip_dusk,clip_night] [--dry-run]

Source of truth: the website's shot list (website/site/shots.json, PR #102): every shot with "kind": "clip" gives the
view (/SiteShots/<id> or a lot camera) and the agent tool call(s) ("tool": "name {json} · name {json}").
Needs, on the GPU box, clip_host.py running (run_all.sh clip-host) and, on the Mac, the agent's tunnel
(ssh -N -L 8899:127.0.0.1:8899 $H). For each clip, in ORDER below:
  1. put the scene in the clip's starting state with the same agent tools (SETUP; e.g. 3 pm clear before clip_clouds),
  2. write <id>.start.json on the box -> clip_host renders ~2 s (60 frames) and pauses,
  3. call the clip's own tool(s) through the agent (python -m scene_agent tool ..., no model: the website captions the
     prompt and the call; the tool path is the one the model would take),
  4. write <id>.go -> clip_host renders ~4 s (120 frames),
  5. fetch the frames; ffmpeg -> <captures>/<id>.mp4 (H.264, 30 fps, <= 4 MB) and the poster <captures>/<id>.png.
Agent tool names/arguments are checked against the agent's agent/tools.json before anything runs.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
ROOT = next((p for p in (REPO.parent, REPO.parent / "neighborhood-generator-worktrees.nosync") if (p / "website").exists()), REPO.parent)

ORDER = ["clip_cloudy", "clip_clouds", "clip_hide", "clip_dusk", "clip_night", "clip_fov", "clip_fisheye", "clip_height",
         "clip_preset", "clip_cloudy_open", "clip_cam_night"]          # cam_night last: it leaves st7_night open for the night stills
# Clips not (yet) in the website's shots.json. clip_cam_night: a security camera's night mode. A live time change does
# not re-author the cameras' night-mode exposure yet (update_environment skips the camera overs; night-sensor's
# follow-up), so the clip loads the 9 pm export, which has it authored: honest about what ships.
EXTRA = [{"id": "clip_cloudy_open", "kind": "clip", "prompt": "Make it cloudy.", "tool": 'set_time_of_day {"cloud_cover": 0.7}',
          "view": {"camera": "/World/Lots/Lot_0001/Cameras/Drive"}},   # open sky over the cul-de-sac (Dec 8 re-film)
         {"id": "clip_cloudy", "kind": "clip", "prompt": "Make it cloudy.", "tool": 'set_time_of_day {"cloud_cover": 0.7}',
          "view": {"camera": "/SiteShots/clip_clouds"}},    # clip_clouds' view (site_cameras.usda has no clip_cloudy)
         {"id": "clip_cam_night", "kind": "clip", "prompt": "Show me this camera at 9 pm.",
          "tool": 'load_scene {"scene": "st7_night"}', "view": {"camera": "/World/Lots/Lot_0001/Cameras/Drive"}}]
DAY = ("set_time_of_day", {"hour": 15.0, "cloud_cover": 0.3})   # Dec 8: Sam films everything at cloud_cover 0.3
CLEAR = ("set_time_of_day", {"hour": 15.0, "cloud_cover": 0.0})
LENS = ("set_camera", {"sensor": "2mp_varifocal", "fov": 120, "height": 2.6})       # the export defaults (params.py)
SHOW_ALL = [("set_visible", {"group": "traffic", "visible": True}), ("set_visible", {"group": "people", "visible": True})]
SETUP = {                                 # the state each clip starts from (the website's "shows" text)
    "clip_clouds": [CLEAR, *SHOW_ALL],
    "clip_cloudy": [CLEAR, *SHOW_ALL],
    "clip_cloudy_open": [CLEAR, *SHOW_ALL],
    "clip_hide": [DAY, *SHOW_ALL],
    "clip_dusk": [DAY],
    "clip_night": [("set_time_of_day", {"at": "dusk"})],
    "clip_cam_night": [DAY],
    "clip_fov": [DAY, LENS],
    "clip_fisheye": [LENS],
    "clip_height": [LENS],
    "clip_preset": [DAY],
}
BASE_SCENE = "bryn_mawr_default"


def clip_note(replies: list) -> str | None:
    """What a clip's calls did beyond what the call implies, from the agent's own replies (the website shows it under
    the call): a scene reopen (a change that adds or removes prims: at sunset the sun gives way to the moon) or a
    load of another export."""
    notes = []
    for name, args, out in replies:
        if name == "load_scene":
            notes.append(f"The agent loads a separate export of the scene here ({args.get('scene')}), not a live change.")
        elif name == "set_time_of_day" and args.get("at") == "night":
            # live.apply rewrites only the environment and scene layers; a 9 pm export also bakes the light pools
            # into the ground materials (dressing.usdc, layout.usdc), which a live change can't add
            notes.append("A live change to night: the sky, sun and moon change and the street and window lights come "
                         "on, but the extra light pools a 9 PM export bakes into the ground textures aren't added.")
            if "reopened (prims added or removed)" in out:
                notes.append("The agent reopens the scene here: the change adds or removes lights, so it can't be "
                             "applied in place.")
        elif "reopened (prims added or removed)" in out:
            notes.append("The agent reopens the scene here: this change adds or removes lights (the sun sets and the "
                         "moon rises), so it can't be applied in place.")
    return " ".join(notes) or None


def renote(log: Path, captures: Path) -> None:
    """Add notes to landed clips' <clip>.json from a clips.py run log (a run started before notes existed).
    A clip's own calls are the ones logged between its "FIRST <clip>" line and its result line; setup calls before."""
    import re
    cid, replies, cur = None, [], None
    for line in log.read_text().splitlines():
        if m := re.match(r"FIRST (clip_\w+) ", line):
            cid, replies, cur = m.group(1), [], None
        elif cid and (m := re.match(r"\$ \(agent\) \S+ -m scene_agent tool (\w+) '(.*?)' --config", line)):
            cur = [m.group(1), json.loads(m.group(2)), ""]
            replies.append(cur)
        elif cur is not None and line.startswith("  "):
            cur[2] += line + "\n"
        elif cid and line.startswith(f"{cid}: {{"):
            f = captures / f"{cid}.json"
            note = clip_note(replies)
            if f.exists() and note and "'error'" not in line:
                cap = json.loads(f.read_text())
                cap["note"] = note
                f.write_text(json.dumps(cap, indent=1))
                print(f"{cid}: {note}")
            cid, cur = None, None


def parse_tools(text: str) -> list[tuple[str, dict]]:
    """'set_visible {"group": "traffic", ...} · set_visible {...}' -> [(name, args), ...]."""
    out = []
    for part in text.split("·"):
        part = part.strip()
        name, _, js = part.partition(" ")
        out.append((name, json.loads(js) if js.strip() else {}))
    return out


def check_tools(calls: list[tuple[str, dict]], tools_json: Path) -> list[str]:
    spec = json.loads(tools_json.read_text())
    by = {t["name"]: t for t in spec["tools"]}
    bad = []
    for name, args in calls:
        if name not in by:
            bad.append(f"{name}: not in {tools_json}")
            continue
        props = by[name].get("input_schema", {}).get("properties", {})
        bad += [f"{name}: unknown argument {k!r} (has {sorted(props)})" for k in args if k not in props]
        for k, v in args.items():
            enum = props.get(k, {}).get("enum")
            if enum and v not in enum:
                bad.append(f"{name}.{k} = {v!r} not in {enum}")
    return bad


class Run:
    def __init__(self, a):
        self.a = a
        self.scene = BASE_SCENE
        self.replies: list = []

    def sh(self, cmd: list[str], timeout=600, check=True) -> subprocess.CompletedProcess:
        print("$ " + shlex.join(cmd), flush=True)
        if self.a.dry_run:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        # rsync over ssh is retried: a laptop that sleeps for a moment drops the connection (Dec 8: a clip's frames
        # rendered on the box but the copy failed, and the stale local folder was nearly taken for the new take)
        for attempt in range(6 if cmd[0] == "rsync" else 1):
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            if not r.returncode:
                break
            print(f"  attempt {attempt + 1} failed ({r.returncode}); retrying", flush=True)
            time.sleep(5)
        if r.stdout.strip():
            print("  " + r.stdout.strip()[-800:].replace("\n", "\n  "))
        if check and r.returncode:
            raise SystemExit(f"failed ({r.returncode}): {r.stderr[-1500:]}")
        return r

    def tool(self, name: str, args: dict) -> None:
        a = self.a
        over = sum((["--set", s] for s in a.agent_set), [])
        # Each call is a new agent session: attach (--scene) to the scene Isaac already has open. Only load_scene opens a
        # scene; reopening the clip host's own scene closed the agent's connection (Dec 8) and its restart_cmd then
        # replaced the clip host, so clip runs pass isaac.restart_cmd= (empty).
        at = [] if name == "load_scene" else ["--scene", self.scene]
        cmd = [str(a.agent_python), "-m", "scene_agent", "tool", name, json.dumps(args), "--config", a.agent_config, *at, *over]
        print("$ (agent) " + shlex.join(cmd), flush=True)
        if a.dry_run:
            return
        r = subprocess.run(cmd, cwd=a.agent_repo, env={**__import__("os").environ, "PYTHONPATH": "python"},
                           capture_output=True, text=True, timeout=a.tool_timeout)
        print("  " + (r.stdout.strip()[-600:] or r.stderr.strip()[-600:]).replace("\n", "\n  "))
        self.replies.append((name, args, r.stdout))
        if r.returncode or "[ERROR" in r.stdout:
            raise SystemExit(f"agent tool {name} failed: {(r.stdout + r.stderr)[-1500:]}")
        if name == "load_scene":
            self.scene = args["scene"]

    def put(self, remote_name: str, text: str) -> None:
        if self.a.dry_run:
            print(f"$ ssh {self.a.host} 'cat > ~/isaac/clips/ctl/{remote_name}'  <<< {text}")
            return
        subprocess.run(["ssh", self.a.host, f"mkdir -p ~/isaac/clips/ctl && cat > ~/isaac/clips/ctl/.{remote_name}.tmp && mv ~/isaac/clips/ctl/.{remote_name}.tmp ~/isaac/clips/ctl/{remote_name}"],
                       input=text, text=True, check=True, timeout=60)

    def wait_for(self, remote_name: str, timeout: float) -> dict:
        if self.a.dry_run:
            return {}
        t = time.monotonic()
        while time.monotonic() - t < timeout:
            r = subprocess.run(["ssh", self.a.host, f"cat ~/isaac/clips/ctl/{remote_name} 2>/dev/null && rm -f ~/isaac/clips/ctl/{remote_name}"],
                               capture_output=True, text=True, timeout=60)
            if r.stdout.strip():
                return json.loads(r.stdout)
            time.sleep(3)
        raise SystemExit(f"timeout waiting for {remote_name} ({timeout:.0f} s): check ~/isaac/results/clip_host.log on the box")


def encode(frames: Path, mp4: Path, poster: Path, max_mb: float, dry: bool) -> dict:
    """H.264 at 30 fps, no audio, faststart; raise CRF until it fits under max_mb. Poster = the first frame."""
    if dry:
        print(f"$ ffmpeg ... {frames}/%05d.png -> {mp4}")
        return {}
    import shutil
    shutil.copyfile(sorted(frames.glob("*.png"))[0], poster)
    for crf in (20, 23, 26, 29, 32):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", str(frames / "%05d.png"),
                        "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", "-an", str(mp4)], check=True)
        mb = mp4.stat().st_size / 1e6
        if mb <= max_mb:
            return {"crf": crf, "mb": round(mb, 2)}
    return {"crf": 32, "mb": round(mb, 2), "warning": f"still over {max_mb} MB"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", help="the Brev instance name from `brev ls` (no default)")
    ap.add_argument("--agent-repo", type=Path, default=ROOT / "isaac-agent", help="a checkout with python/scene_agent")
    ap.add_argument("--agent-python", type=Path, default=None, help="default: <agent-repo>/.venv, else the worktrees root's .venv-agent (requirements-agent.txt)")
    ap.add_argument("--agent-config", default="agent/topologies/mac_remote_isaac.toml")
    ap.add_argument("--agent-set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                    help="agent config overrides; the runbook's set points scenes at out/gpu_session/agent and the box")
    ap.add_argument("--shots", type=Path, default=ROOT / "website" / "site" / "shots.json")
    ap.add_argument("--captures", type=Path, default=ROOT / "isaac-captures")
    ap.add_argument("--only", default="")
    ap.add_argument("--max-mb", type=float, default=4.0)
    ap.add_argument("--gate-s", type=float, default=120.0, help="pause after each clip's first frame (touch <captures>/go_<id> or go to skip, stop_<id> to drop)")
    ap.add_argument("--tool-timeout", type=float, default=900, help="s per agent call (load_scene compiles MaterialX)")
    ap.add_argument("--dry-run", action="store_true", help="print every command; check the tool calls; run nothing")
    ap.add_argument("--camera", action="append", default=[], metavar="CLIP=PRIM",
                    help="film a clip from another camera than shots.json's (e.g. one with few planting beds in view)")
    ap.add_argument("--start", action="append", default=[], metavar="CLIP=SECONDS",
                    help="animation time the clip starts at (e.g. a window with a moving car and walker in view)")
    ap.add_argument("--renote", type=Path, help="only add notes to landed clips' json from this run log")
    a = ap.parse_args()
    if a.renote:
        renote(a.renote, a.captures)
        return 0
    if not a.host:
        ap.error("--host is required: the Brev instance name from `brev ls` (Sam runs it)")
    a.agent_python = a.agent_python or next((p for p in (a.agent_repo / ".venv" / "bin" / "python", ROOT / ".venv-agent" / "bin" / "python")
                                             if p.exists()), ROOT / ".venv-agent" / "bin" / "python")
    spec = json.loads(a.shots.read_text())
    clips = {s["id"]: s for s in spec["shots"] + EXTRA if s.get("kind") == "clip"}
    want = ([c for c in a.only.split(",") if c in clips] if a.only      # --only: that order (the run's own priority)
            else [c for c in ORDER if c in clips])
    missing = sorted(set(clips) - set(ORDER))
    if missing:
        print(f"WARNING: clips in shots.json this script has no setup for: {missing}")
    calls = [c for cid in want for c in SETUP[cid] + parse_tools(clips[cid]["tool"])]
    bad = check_tools(calls, a.agent_repo / "agent" / "tools.json")
    if bad:
        print("tool calls don't match the agent's tools.json:\n  " + "\n  ".join(bad))
        return 1
    print(f"tool calls OK against {a.agent_repo / 'agent' / 'tools.json'}; clips: {', '.join(want)}")
    run = Run(a)
    a.captures.mkdir(parents=True, exist_ok=True)
    clip_defaults = spec["defaults"]["clip"]
    report = {}
    run.scene = BASE_SCENE                            # the clip host opens it at startup (run_all.sh clip-host)
    for cid in want:
        shot = clips[cid]
        t = time.monotonic()
        for name, args in SETUP[cid]:
            run.tool(name, args)
        cam = dict(v.split("=", 1) for v in a.camera).get(cid) or shot["view"].get("camera") or f"/SiteShots/{cid}"
        run.put(f"{cid}.start.json", json.dumps({"camera": cam, "res": shot.get("res", clip_defaults["res"]),
                                                 "fps": clip_defaults["fps"], "pre": 60, "post": 120, "start_s": float(dict(v.split("=", 1) for v in a.start).get(cid, 20.0)),
                                                 "subframes": 4}))
        ready = run.wait_for(f"{cid}.ready", 600)
        if "error" in ready:
            report[cid] = ready
            continue
        if not a.dry_run:                             # first frame to the coordinator before the change (gate)
            first = a.captures / f"{cid}_first.png"
            run.sh(["rsync", "-a", f"{a.host}:isaac/results/clips/{cid}/00000.png", str(first)], check=False)
            print(f"FIRST {cid} {first}", flush=True)
            g0 = time.monotonic()
            while time.monotonic() - g0 < a.gate_s and not (a.captures / f"go_{cid}").exists() \
                    and not (a.captures / "go").exists() and not (a.captures / f"stop_{cid}").exists():
                time.sleep(2)
            if (a.captures / f"stop_{cid}").exists():
                print(f"STOPPED {cid} at the gate", flush=True)
                run.put(f"{cid}.go", "{}")            # let clip_host finish and free the recorder; frames discarded
                run.wait_for(f"{cid}.done", 900)
                report[cid] = {"stopped": "at the first-frame gate"}
                continue
        run.replies = []                               # the clip's own calls (setup calls came before)
        for name, args in parse_tools(shot["tool"]):
            run.tool(name, args)
        run.put(f"{cid}.go", "{}")
        done = run.wait_for(f"{cid}.done", 900)
        local = REPO / "out" / "gpu_session" / "clips" / cid
        local.mkdir(parents=True, exist_ok=True)
        run.sh(["rsync", "-a", "--delete", f"{a.host}:isaac/results/clips/{cid}/", f"{local}/"])
        enc = encode(local, a.captures / f"{cid}.mp4", a.captures / f"{cid}.png", a.max_mb, a.dry_run)
        if not a.dry_run:                             # luma check: a live change once blacked every frame (PR #114)
            from PIL import Image
            fr = sorted(local.glob("*.png"))
            def m(i):
                return round(sum(Image.open(fr[i]).convert("L").getdata()) / (1920 * 1080), 1) if 0 <= i < len(fr) else None
            pre = 60
            enc["luma"] = {"last_pre": m(pre - 1), "first_post": m(pre), "post_4s": m(pre + 119)}
            if any(v is not None and v < 5 for v in enc["luma"].values()):
                print(f"BLACK {cid}: {enc['luma']}", flush=True)
        report[cid] = {**done, **enc, "wall_s": round(time.monotonic() - t, 1)}
        calls = [{"tool": n, "args": g} for n, g in parse_tools(shot["tool"])]
        caption = {"prompt": shot.get("prompt", ""), **(calls[0] if len(calls) == 1 else {"calls": calls})}
        if note := clip_note(run.replies):
            caption["note"] = note
        (a.captures / f"{cid}.json").write_text(json.dumps(caption, indent=1))   # the website captions from this
        print(f"{cid}: {report[cid]}", flush=True)
        if cid == "clip_preset":                      # back to the base scene for any rerun (clip_cam_night stays on
                                                      # st7_night: the night stills are taken in the same open)
            run.tool("load_scene", {"scene": BASE_SCENE})
    if not a.dry_run:
        (REPO / "out" / "gpu_session" / "clips" / "report.json").write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
