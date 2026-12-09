"""The scene agent's tools: agent/tools.json, routed to whichever backend this machine's config has.

A tool is offered when one of its backends is available (config.availability); the others are
listed with the reason, so the agent can tell the user what it can't do and why.
"""
from __future__ import annotations

import base64
import dataclasses
import json
import shlex
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

from . import generator, scenes, sync
from .config import REPO, Availability, Config, availability
from .isaac_client import IsaacClient, IsaacUnreachable

TOOLS_JSON = REPO / "agent" / "tools.json"
KIT_FPS_GUESS = 60          # fly: frames per second of flight (Kit's real rate varies; the extension reports it)


def load_tool_specs(path: Path = TOOLS_JSON) -> list[dict]:
    return json.loads(path.read_text())["tools"]


@dataclasses.dataclass
class ToolResult:
    data: dict
    images: list[Path] = dataclasses.field(default_factory=list)
    is_error: bool = False


class ToolError(RuntimeError):
    pass


class Session:
    """One agent session: the config, what's available, the current scene, and the tool handlers.

    `run` (subprocess.run) and `isaac` are injectable so tests can fake Houdini, rsync, the restart
    command and Isaac Sim."""

    def __init__(self, cfg: Config, avail: Availability | None = None, isaac: IsaacClient | None = None,
                 run: Callable = subprocess.run, specs: list[dict] | None = None, log: Callable[[str], None] = print):
        self.cfg, self.run, self.log = cfg, run, log
        self.avail = avail or availability(cfg)
        i = cfg["isaac"]
        self.isaac = isaac or (IsaacClient(i["host"], i["port"], i["connect_timeout_s"], i["command_timeout_s"])
                               if cfg.has_isaac else None)
        self.specs = specs or load_tool_specs()
        self.scene: Path | None = None          # current scene on this machine (None: only Isaac has it)
        self.isaac_scene: str | None = None     # what Isaac has open (its own path)
        self._warm_thread: threading.Thread | None = None
        self.image_dir = cfg.path("agent", "image_dir")

    # ------------------------------------------------------------ what's on

    def backend_for(self, spec: dict) -> str | None:
        if spec.get("pending") or not all(self.avail.backends.get(b) for b in spec.get("requires", [])):
            return None
        return next((b for b in spec["backends"] if self.avail.backends.get(b)), None)

    def enabled(self) -> list[dict]:
        return [s for s in self.specs if self.backend_for(s)]

    def disabled(self) -> dict[str, str]:
        """tool -> why it is off (the reasons of its backends)."""
        out = {}
        for s in self.specs:
            if not self.backend_for(s):
                missing = [b for b in s.get("requires", []) if not self.avail.backends.get(b)] or s["backends"]
                out[s["name"]] = s.get("pending") or "; ".join(
                    self.avail.reasons.get(b, f"{b} unavailable") for b in missing)
        return out

    def describe_topology(self) -> str:
        c = self.cfg
        lines = [f"config: {c.source}",
                 f"generator: {'Houdini at ' + c['generator']['hython'] if self.avail.backends['generator'] else 'off'}",
                 f"isaac: {'kit at %s:%s' % (c['isaac']['host'], c['isaac']['port']) if c.has_isaac else 'off'}",
                 f"scene hand-off: sync.mode = {c['sync']['mode']}",
                 f"scenes on this machine: {c.scenes_dir if self.avail.backends['local'] else 'none'}",
                 "tools on: " + ", ".join(s["name"] for s in self.enabled())]
        for name, why in self.disabled().items():
            lines.append(f"tool off: {name}: {why}")
        return "\n".join(lines)

    # ------------------------------------------------------------ dispatch

    def call(self, name: str, args: dict) -> ToolResult:
        spec = next((s for s in self.specs if s["name"] == name), None)
        if spec is None:
            return ToolResult({"error": f"unknown tool {name}"}, is_error=True)
        backend = self.backend_for(spec)
        if backend is None:
            return ToolResult({"error": f"{name} is unavailable here: {self.disabled()[name]}"}, is_error=True)
        missing = [k for k in spec["input_schema"].get("required", []) if k not in args]
        if missing:
            return ToolResult({"error": f"{name}: missing {', '.join(missing)}"}, is_error=True)
        try:
            return getattr(self, f"t_{name}")(backend, **args)
        except (ToolError, LookupError, generator.GeneratorError, sync.SyncError, IsaacUnreachable, ValueError) as e:
            return ToolResult({"error": str(e)}, is_error=True)

    # ------------------------------------------------------------ helpers

    def _isaac(self, cmd: str, timeout_s: float | None = None, **args) -> dict:
        r = self.isaac.request(cmd, timeout_s=timeout_s, **args)
        if not r.get("ok", False):
            raise ToolError(f"Isaac {cmd}: {r.get('error', r)}")
        return r

    def _need_scene(self) -> Path:
        if self.scene is None:
            raise ToolError("no current scene on this machine: use list_scenes and load_scene (or generate) first")
        return self.scene

    def _save_png(self, data: bytes, stem: str) -> Path:
        self.image_dir.mkdir(parents=True, exist_ok=True)
        p = self.image_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{stem}.png"
        p.write_bytes(data)
        return p

    def _isaac_capture(self, camera: str | None = None, stem: str = "isaac") -> ToolResult:
        args = {"camera": camera} if camera else {}
        r = self._isaac("render", **args)
        png = base64.b64decode(r.pop("png_base64"))
        path = self._save_png(png, stem)
        return ToolResult({"camera": r.get("camera"), "saved": str(path), "isaac_path": r.get("path")}, [path])

    # ------------------------------------------------------------ tools

    def t_list_presets(self, backend):
        return ToolResult({"presets": [{"preset": p["preset"], "description": p["description"]}
                                       for p in scenes.list_presets(self.cfg.presets_dir)]})

    def t_list_scenes(self, backend):
        out: dict[str, Any] = {}
        if backend == "local":
            out["scenes"] = scenes.list_scenes(self.cfg.scenes_dir)
        if self.cfg.has_isaac:
            try:
                info = self._isaac("scene_info")
                out["isaac_has_open"] = info.get("scene")
                if backend == "isaac":
                    d = self.cfg["sync"]["isaac_dir"] or self.cfg["sync"]["remote_dir"]
                    out["scenes"] = self._isaac("list_scenes", dir=d).get("scenes", []) if d else []
            except (ToolError, IsaacUnreachable) as e:
                out["isaac"] = f"unreachable: {e}"
        out["current"] = self.scene.name if self.scene else None
        return ToolResult(out)

    def t_generate(self, backend, preset: str | None = None, seed: int | None = None,
                   settings: dict | None = None, name: str | None = None):
        s = scenes.preset_settings(self.cfg.presets_dir, preset) if preset else {}
        s.update(settings or {})
        if seed is not None:
            s["seed"] = seed
        name = name or f"{preset or 'default'}_{s.get('seed', 'x')}"
        out = self.cfg.scenes_dir / name
        self.log(f"generating {name} (Houdini, takes minutes)...")
        r = generator.generate(self.cfg, s, out, run=self.run)
        self._set_scene(out)
        result = {"generated": r["scene"], "path": r["path"]}
        if self.cfg.has_isaac:
            result["isaac"] = self._load_in_isaac(out)
        return ToolResult(result)

    def t_load_scene(self, backend, scene: str):
        local = None
        if self.avail.backends.get("local"):
            try:
                local = scenes.find_scene(self.cfg.scenes_dir, scene)
            except LookupError:
                if backend == "local":
                    raise
        if local is not None:
            self._set_scene(local)
        if backend == "local":
            return ToolResult({"current": scene, "where": "this machine (no Isaac configured)"})
        if local is not None:
            return ToolResult({"current": scene, "isaac": self._load_in_isaac(local)})
        path = sync.isaac_path(self.cfg, Path(scene))
        return ToolResult({"current": scene, "isaac": self._open_in_isaac(path)})

    def attach(self, scene: str) -> dict:
        """Work on `scene` as Isaac already has it open: no sync, no reopen (a reopen resets the
        view: hidden groups, the camera, a fly). Loads it (load_scene) only if Isaac has another
        scene, or none, open. For one-off calls (`scene_agent tool --scene`)."""
        local = scenes.find_scene(self.cfg.scenes_dir, scene)
        if self.avail.backends.get("isaac"):
            want = sync.isaac_path(self.cfg, local)
            self._stage("attach: scene_info sent")
            info = self.isaac.request("scene_info", timeout_s=30)
            self._stage(f"attach: Isaac has {info.get('scene')}")
            if info.get("scene") and info["scene"] == want:
                self._set_scene(local)
                self.isaac_scene = want
                return {"current": scene, "isaac": {"attached": want, "how": "already open in Isaac: not reopened"}}
        return self.call("load_scene", {"scene": scene}).data

    def _load_in_isaac(self, local: Path) -> dict:
        if self.cfg["sync"]["mode"] == "none":
            path = sync.isaac_path(self.cfg, local)
            pushed = {"mode": "none", "note": "not copied (sync.mode = none): Isaac must already have it"}
        else:
            self.log(f"syncing {local.name} to Isaac ({self.cfg['sync']['mode']})...")
            pushed = sync.push(self.cfg, local, run=self.run)
            path = pushed["isaac_path"]
        return {"sync": pushed, **self._open_in_isaac(path)}

    def _open_in_isaac(self, path: str) -> dict:
        """Open in the running Kit; if it doesn't finish (or Kit stops updating), restart Isaac with the scene."""
        i = self.cfg["isaac"]
        try:
            r = self.isaac.request("open_scene", timeout_s=i["load_timeout_s"], path=path,
                                   load_timeout_s=i["load_timeout_s"])
        except IsaacUnreachable as e:
            return self._restart_with(path, f"Isaac unreachable during load: {e}")
        if r.get("ok"):
            self.isaac_scene = path
            return {"opened": path, "open_s": r.get("open_s"), "how": "open_stage in the running Isaac"}
        if r.get("error") != "timeout" and "loading did not finish" not in str(r.get("error")):
            raise ToolError(f"Isaac could not open {path}: {r.get('error')}")
        try:
            frame_age = self.isaac.ping().get("frame_age_s", 1e9)
        except IsaacUnreachable:
            frame_age = 1e9
        state = "hung (Kit stopped updating)" if frame_age > i["hang_after_s"] else "still loading"
        return self._restart_with(path, f"open did not finish in {i['load_timeout_s']:.0f} s; Isaac is {state} "
                                        f"(last frame {frame_age:.0f} s ago)")

    def restart_instructions(self, path: str) -> str:
        return ("Restart Isaac Sim with the scene opened at startup, e.g. in the container: "
                "/isaac-sim/runheadless.sh --ext-folder /work/repo/isaac/exts --enable neighborhood.agent "
                f"--/exts/neighborhood.agent/scene={path}  (or isaac/run_headless.py --scene {path}); "
                "set isaac.restart_cmd to automate it. See README, Scene agent.")

    def _restart_with(self, path: str, why: str) -> dict:
        cmd = self.cfg["isaac"]["restart_cmd"]
        if not cmd:
            raise ToolError(f"{why}. {self.restart_instructions(path)}")
        line = cmd.format(scene=shlex.quote(path))
        self.log(f"{why}; restarting Isaac: {line}")
        r = self.run(line, shell=True, capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            raise ToolError(f"{why}; restart command failed ({r.returncode}): {(r.stderr or '').strip()[-300:]}")
        up = self.isaac.wait_until_up(self.cfg["isaac"]["restart_wait_s"])
        if up is None:
            raise ToolError(f"{why}; restarted, but Isaac did not come back within "
                            f"{self.cfg['isaac']['restart_wait_s']:.0f} s. {self.restart_instructions(path)}")
        end = time.monotonic() + self.cfg["isaac"]["load_timeout_s"]
        while time.monotonic() < end:                   # the extension opens the startup scene itself
            info = self.isaac.request("scene_info", timeout_s=10)
            if info.get("ok") and info.get("scene") and not self.isaac.ping().get("busy"):
                self.isaac_scene = info["scene"]
                return {"opened": info["scene"], "how": "restarted Isaac with the scene", "why": why}
            time.sleep(5)
        raise ToolError(f"{why}; restarted, but the scene did not finish opening. {self.restart_instructions(path)}")

    def t_list_cameras(self, backend, lot: int | None = None):
        if backend == "local" and self.scene is not None:
            return ToolResult({"scene": self.scene.name, "cameras": scenes.cameras(self.scene, lot)})
        if not self.cfg.has_isaac:
            self._need_scene()
        r = self._isaac("list_cameras")
        cams = r["cameras"]
        if lot is not None:
            cams = [c for c in cams if f"/Lot_{lot:04d}/" in c]
        return ToolResult({"cameras": cams, "note": "from Isaac's stage; describe_camera gives what each guards"})

    def t_describe_camera(self, backend, camera: str):
        if backend == "local" and self.scene is not None:
            return ToolResult(scenes.describe_camera(self.scene, camera))
        if not self.cfg.has_isaac:
            self._need_scene()
        r = self._isaac("describe_camera", camera=camera)
        return ToolResult({k: v for k, v in r.items() if k not in ("ok", "cmd", "wall_s")})

    def t_show_camera(self, backend, camera: str):
        self._isaac("show_camera", camera=camera)
        return self._isaac_capture(camera, stem=camera.strip("/").replace("/", "_"))

    def t_render(self, backend, camera: str | None = None):
        if backend == "isaac":
            return self._isaac_capture(camera, stem="render")
        scene = self._need_scene()
        stem = (camera or "oblique").strip("/").replace("/", "_")
        png = self.image_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_karma_{stem}.png"
        self.log("rendering with Karma (a minute or more)...")
        generator.render(self.cfg, scene, png, camera, run=self.run)
        return ToolResult({"camera": camera or "oblique overview", "saved": str(png), "renderer": "Karma"}, [png])

    # ------------------------------------------------------------ live settings

    def _warm(self, scene: Path) -> None:
        """Plan the scene's cameras in the background (most of a first live camera change's time:
        the yards and trees they are placed among), so set_camera answers in seconds."""
        params = scenes.manifest(scene).get("params")
        if not params:
            return

        def work():
            try:
                from neighborhood.params import LayoutParams
                from neighborhood.plan import stage_result
                stage_result(LayoutParams.from_dict(params), "cameras")
            except Exception as e:  # noqa: BLE001  (a warm-up must never break the session)
                self.log(f"(camera plan warm-up failed: {e})")

        self._warm_thread = threading.Thread(target=work, daemon=True, name="warm-cameras")
        self._warm_thread.start()

    def _set_scene(self, scene: Path) -> None:
        self.scene = scene
        if self.avail.backends.get("live") and self.cfg["agent"]["warm_plan"]:
            self._warm(scene)

    def _stage(self, what: str) -> None:
        """One timestamped line per step of a live change or an attach, so a call that hangs shows
        where (Dec 8: one hung once on this side before reaching Kit, cause unknown)."""
        self.log(f"[{time.strftime('%H:%M:%S')}] {what}")

    def _live(self, backend, changes: dict, stem: str) -> ToolResult:
        """Change live settings (neighborhood.live): rewrite the scene's live layers and manifest here,
        then have Isaac pick the rewritten layers up in place (refresh_layers)."""
        scene = self._need_scene()
        changes = {k: v for k, v in changes.items() if v is not None}
        if not changes:
            raise ToolError("nothing to change: give at least one setting")
        from neighborhood import live
        if self._warm_thread is not None and any(k.startswith("camera_") for k in changes):
            self._warm_thread.join()                 # its camera plan is what this change needs (and the stage
                                                     # cache isn't for two threads); the lighting has its own stage
        before = _coverage(scenes.manifest(scene))
        t = time.monotonic()
        self._stage(f"live.apply {changes}: start")
        try:
            r = live.apply(scene, changes)
        except NotImplementedError as e:
            raise ToolError(str(e)) from None
        r["python_s"] = round(time.monotonic() - t, 2)
        self._stage(f"live.apply: done in {r['python_s']} s, layers {r['layers']}")
        if r["layers"] and any(k.startswith("camera_") for k in r["params"]):
            r["coverage"] = {"before": before, "after": _coverage(scenes.manifest(scene))}
        if backend != "isaac" or not r["layers"]:
            return ToolResult(r)
        mode = self.cfg["sync"]["mode"]
        if mode == "none":
            raise ToolError("rewrote the scene here, but sync.mode = none: Isaac can't see the new files")
        t = time.monotonic()
        if mode == "rsync":
            self._stage("rsync: start")
            sync.push(self.cfg, scene, run=self.run, timeout_s=float(self.cfg["sync"]["live_timeout_s"]))
        r["sync_s"] = round(time.monotonic() - t, 2)
        self._stage(f"rsync: done in {r['sync_s']} s; refresh_layers sent")
        k = self._isaac("refresh_layers", files=r["layers"])
        self._stage(f"refresh_layers: reply ({k.get('how', 'in place')}, {k.get('wall_s')} s)")
        r["isaac"] = {"layers": k.get("layers"), "kit_s": k.get("wall_s"),
                      **{f: k[f] for f in ("how", "structural", "restored", "reopen_s") if f in k}}
        shot = self._isaac_capture(stem=stem)
        shot.data.update(r)
        return shot

    def t_set_camera(self, backend, sensor: str | None = None, fov: float | None = None,
                     height: float | None = None):
        return self._live(backend, {"camera_sensor": sensor, "camera_fov": fov, "camera_height": height}, "camera")

    def t_set_time_of_day(self, backend, hour: float | None = None, month: int | None = None,
                          day: int | None = None, cloud_cover: float | None = None, night_lights: float | None = None,
                          at: str | None = None):
        if at is not None:                       # a named time, found from the sun on the (new) date
            from neighborhood.live import sun_hours
            cur = scenes.manifest(self.scene).get("params", {}) if self.scene else {}
            hours = sun_hours(month or cur.get("month", 10), day or cur.get("day", 15))
            if at not in hours:
                return ToolResult({"error": f"at must be one of {sorted(hours)}"})
            hour = hours[at]
        r = self._live(backend, {"hour": hour, "month": month, "day": day, "cloud_cover": cloud_cover,
                                 "night_lights": night_lights}, "time")
        sun = scenes.manifest(self._need_scene()).get("environment", {}).get("sun_elevation_deg", 0.0)
        if not r.is_error and sun < 0:
            from neighborhood.live import has_night_lights
            if not has_night_lights(self._need_scene()):
                r.data = {"warning": ("this scene was exported without the night lights (no lit windows, lamps or "
                                  "streetlights): after dark only the sky and sun change. Re-export it (generate) "
                                  "to get the night lights."), **r.data}       # first, so it can't be missed
        return r

    def t_list_settings(self, backend, kind: str | None = None):
        from neighborhood.params import schema
        current = scenes.manifest(self.scene).get("params", {}) if self.scene else {}
        out = []
        for name, p in schema()["properties"].items():
            change = p["x-change"]
            if kind and not change.startswith(kind):
                continue
            row = {"name": name, "change": change, "default": p["default"], "about": p["description"][:160]}
            if name in current and current[name] != p["default"]:
                row["current"] = current[name]
            for k in ("minimum", "maximum", "enum"):
                if k in p:
                    row[k] = p[k]
            out.append(row)
        times = None
        if self.scene:
            from neighborhood.live import sun_hours
            times = sun_hours(current.get("month", 10), current.get("day", 15))
        return ToolResult({"settings": out, "scene": self.scene.name if self.scene else None, "sun_hours": times,
                           "note": "live = changes in the running scene in seconds (set_camera, set_time_of_day); "
                                   "structural = generate a new scene with Houdini (minutes), then load it"})

    def t_set_visible(self, backend, group: str, visible: bool):
        r = self._isaac("set_visible", group=group, visible=bool(visible))
        return ToolResult({"group": group, "visible": visible, "prims": r.get("prims")})

    def t_fly(self, backend, waypoints: list, seconds_per_leg: float = 3.0):
        n = max(1, int(round(seconds_per_leg * KIT_FPS_GUESS)))
        legs = max(1, len(waypoints) - 1)
        r = self._isaac("fly", timeout_s=60 + 4 * seconds_per_leg * legs, waypoints=waypoints, frames_per_leg=n)
        shot = self._isaac_capture(stem="fly_end")
        shot.data.update({"frames": r.get("frames"), "fps": r.get("fps")})
        return shot

    def t_list_streets(self, backend, height: float = 3.0):
        from . import plan_data
        return ToolResult({"scene": self._need_scene().name, "streets": plan_data.streets(self.scene, height)})

    def t_find_lots(self, backend, corner: bool | None = None, kind: str | None = None, road: int | None = None,
                    limit: int = 20):
        from . import plan_data
        found = plan_data.lots(self._need_scene(), corner=corner, kind=kind, road=road)
        return ToolResult({"scene": self.scene.name, "count": len(found), "lots": found[: max(1, limit)]})


def _coverage(manifest: dict) -> dict:
    """How well the scene's cameras see what they guard (manifest fields, as cameras.py computes them)."""
    cams = [c for l in manifest.get("lots", []) for c in (l.get("cameras") or {}).values()]
    if not cams:
        return {"cameras": 0}
    return {"cameras": len(cams), "mean_coverage_pct": round(sum(c["coverage_pct"] for c in cams) / len(cams), 1),
            "below_minimum": sum(not c["covered"] for c in cams)}
