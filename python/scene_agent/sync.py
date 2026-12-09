"""Hand a scene from the generator's machine to Isaac Sim's (sync.mode in the config).

- shared: Isaac reads the same files. sync.isaac_dir is the scenes folder as Isaac sees it (e.g. a
  container mount /work/scenes); empty = the same path as here.
- rsync:  copy the scene folder to sync.remote:sync.remote_dir over ssh; sync.isaac_dir is that
  folder as Isaac sees it (default: remote_dir). Only changed files move (rsync), so a second
  push of a scene, or of the layers a live change rewrote, is quick.
- none:   no hand-off: Isaac can open only scenes already on its machine, under sync.isaac_dir.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from .config import Config


class SyncError(RuntimeError):
    pass


def isaac_path(cfg: Config, scene: Path) -> str:
    """scene.usda's path as Isaac Sim sees it."""
    s = cfg["sync"]
    base = s["isaac_dir"] or (s["remote_dir"] if s["mode"] == "rsync" else "")
    if not base:
        return str(scene.resolve() / "scene.usda")
    return f"{base.rstrip('/')}/{scene.name}/scene.usda"


def rsync_command(cfg: Config, scene: Path) -> list[str]:
    s = cfg["sync"]
    return [s["rsync"], "-a", "--delete", "-e", "ssh -o BatchMode=yes",
            f"{scene.resolve()}/", f"{s['remote']}:{s['remote_dir'].rstrip('/')}/{scene.name}/"]


def push(cfg: Config, scene: Path, run=subprocess.run, timeout_s: float = 1800.0) -> dict:
    """Make `scene` visible to Isaac. Returns {"mode", "isaac_path", ...}."""
    mode = cfg["sync"]["mode"]
    out = {"mode": mode, "isaac_path": isaac_path(cfg, scene)}
    if mode == "rsync":
        cmd = rsync_command(cfg, scene)
        r = run(cmd, capture_output=True, text=True, timeout=timeout_s)
        if r.returncode != 0:
            raise SyncError(f"rsync to {cfg['sync']['remote']} failed ({r.returncode}): {(r.stderr or '').strip()[-500:]}")
        out["command"] = " ".join(cmd)
    return out
