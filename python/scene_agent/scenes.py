"""Exported scenes and presets on the agent's machine: listing and camera lookup.

A scene is a folder with scene.usda + manifest.json (an export). Live setting changes rewrite
some of its files in place (neighborhood.live), so the manifest always describes the scene as it is.
"""
from __future__ import annotations

import json
from pathlib import Path


def list_scenes(scenes_dir: Path) -> list[dict]:
    if not scenes_dir.exists():
        return []
    out = []
    for d in sorted(p.parent for p in scenes_dir.glob("*/scene.usda")):
        out.append({"scene": d.name, "local_time": manifest(d).get("environment", {}).get("local_time")})
    return out


def find_scene(scenes_dir: Path, name: str) -> Path:
    d = scenes_dir / name
    if not (d / "scene.usda").exists():
        known = [s["scene"] for s in list_scenes(scenes_dir)]
        raise LookupError(f"no scene {name!r} in {scenes_dir}; known: {', '.join(known) or 'none'}")
    return d


def list_presets(presets_dir: Path) -> list[dict]:
    if not presets_dir.exists():
        return []
    out = []
    for p in sorted(presets_dir.glob("*.json")):
        d = json.loads(p.read_text())
        out.append({"preset": p.stem, "description": d.get("description", ""), "settings": d.get("settings", {})})
    return out


def preset_settings(presets_dir: Path, name: str) -> dict:
    p = presets_dir / f"{name}.json"
    if not p.exists():
        known = [x["preset"] for x in list_presets(presets_dir)]
        raise LookupError(f"no preset {name!r}; known: {', '.join(known) or 'none'}")
    return dict(json.loads(p.read_text()).get("settings", {}))


def manifest(scene: Path) -> dict:
    p = scene / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else {}


def cameras(scene: Path, lot: int | None = None) -> list[dict]:
    out = []
    for l in manifest(scene).get("lots", []):
        if lot is not None and l.get("id") != lot:
            continue
        for name, c in sorted((l.get("cameras") or {}).items()):
            out.append({"lot": l.get("id"), "name": name, "prim": c.get("prim"), "guards": c.get("guards", []),
                        "position": c.get("position")})
    return out


def describe_camera(scene: Path, prim: str) -> dict:
    for l in manifest(scene).get("lots", []):
        for name, c in (l.get("cameras") or {}).items():
            if c.get("prim") == prim:
                info = {k: v for k, v in c.items() if k != "sensor"}
                info["sensor"] = (c.get("sensor") or {}).get("label")
                house = l.get("house") or {}
                return {"lot": l.get("id"), "name": name, **info,
                        "house": {k: house.get(k) for k in ("style", "storeys") if k in house}}
    raise LookupError(f"{prim} is not a camera in {scene.name}'s manifest")
