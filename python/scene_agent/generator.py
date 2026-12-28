"""Option A's backend: Houdini (hython) on this machine generates scenes; Karma renders stills.

Both run as subprocesses of the commands the repo already has, so nothing here duplicates them:
- generate: `hython -m neighborhood_houdini generate --set k=v ... -o <scenes>/<name>` (README, Generate)
- render:   `python scripts/pr_media.py render <scene> <png> --view <camera|oblique>` (Karma via husk,
            with its own hang supervisor, neighborhood.husk)
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from .config import REPO, Config


class GeneratorError(RuntimeError):
    pass


def generate_command(cfg: Config, settings: dict, out: Path) -> list[str]:
    cmd = [cfg["generator"]["hython"], "-m", "neighborhood_houdini", "generate"]
    for k in sorted(settings):
        cmd += ["--set", f"{k}={settings[k]}"]
    return cmd + ["-o", str(out)]


def _env() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO / "python"), env.get("PYTHONPATH", "")) if p)
    return env


def generate(cfg: Config, settings: dict, out: Path, run=subprocess.run) -> dict:
    cmd = generate_command(cfg, settings, out)
    r = run(cmd, capture_output=True, text=True, timeout=cfg["generator"]["timeout_s"], cwd=str(REPO), env=_env())
    tail = (r.stdout or "").strip().splitlines()[-5:]
    if r.returncode != 0 or not (out / "scene.usda").exists():
        raise GeneratorError(f"generate failed ({r.returncode}): {' | '.join(tail)} {(r.stderr or '').strip()[-400:]}")
    return {"scene": out.name, "path": str(out), "log": tail}


def render_command(cfg: Config, scene: Path, png: Path, camera: str | None) -> list[str]:
    py = cfg.path("generator", "python")
    return [str(py), str(REPO / "scripts" / "pr_media.py"), "render", str(scene), str(png),
            "--view", camera or "oblique"]


def render(cfg: Config, scene: Path, png: Path, camera: str | None, run=subprocess.run) -> Path:
    if cfg["generator"]["render"] != "karma":
        raise GeneratorError("Karma renders are off (generator.render = none)")
    png.parent.mkdir(parents=True, exist_ok=True)
    r = run(render_command(cfg, scene, png, camera), capture_output=True, text=True,
            timeout=cfg["generator"]["timeout_s"], cwd=str(REPO))
    if r.returncode != 0 or not png.exists():
        raise GeneratorError(f"Karma render failed ({r.returncode}): {(r.stderr or r.stdout or '').strip()[-400:]}")
    return png
