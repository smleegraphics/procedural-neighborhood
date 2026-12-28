"""Files a scene uses (textures, library USDs), copied into the scene folder (PLAN §5.1).

A scene folder must stand alone: everything it references sits inside it, at a relative path.
Each stream's LOP records the repo files it used on /World's customData, under ASSETS_KEY, as
{scene path: repo path}, both relative:

    scene path  assets/textures/houses/castle_wall_slates/castle_wall_slates_diff_2k.jpg
    repo path   houses/textures/castle_wall_slates/castle_wall_slates_diff_2k.jpg   (under assets/)

customData dictionaries merge key by key across layers, so every layer's records come
through on the composed stage. After the USD is written, `copy_assets` copies exactly those
files (export.write). The layers sit in the scene folder's root, so a material references a
file as `asset_ref(scene path)`, "./assets/...".
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path, PurePosixPath

from pxr import Sdf, Usd

REPO_ASSETS = Path(__file__).resolve().parents[2] / "assets"
GENERATED = "generated"                   # under REPO_ASSETS: files the generator makes (sky images); not tracked
SCENE_ASSETS = "assets"                   # folder inside the scene folder
ASSETS_KEY = "neighborhood_assets"        # /World customData key
ROOT = "/World"
_LFS_POINTER = b"version https://git-lfs.github.com/spec/"


def asset_ref(scene_path: str) -> str:
    """How a layer in the scene folder's root references a copied file."""
    return f"./{scene_path}"


def _checked(path: str, what: str) -> PurePosixPath:
    p = PurePosixPath(path)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise ValueError(f"{what} {path!r} must be a relative path without '..'")
    return p


def record_assets(stage: Usd.Stage, files: dict[str, str]) -> None:
    """Note {scene path: repo path} on /World for copy_assets. Scene paths start with assets/."""
    root = stage.GetPrimAtPath(ROOT) or stage.OverridePrim(ROOT)
    for dest, src in sorted(files.items()):
        d = _checked(dest, "scene path")
        _checked(src, "repo path")
        if d.parts[0] != SCENE_ASSETS:
            raise ValueError(f"scene path {dest!r} must be under {SCENE_ASSETS}/")
        if ":" in dest:
            raise ValueError(f"scene path {dest!r} can't contain ':' (customData key separator)")
        root.SetCustomDataByKey(f"{ASSETS_KEY}:{dest}", src)


def recorded_assets(stage: Usd.Stage) -> dict[str, str]:
    prim = stage.GetPrimAtPath(ROOT)
    return dict(sorted((prim.GetCustomDataByKey(ASSETS_KEY) or {}).items())) if prim else {}


def copy_assets(out_dir: Path, files: dict[str, str], repo_assets: Path = REPO_ASSETS) -> int:
    """Replace <out_dir>/assets with exactly `files` ({scene path: path under repo_assets});
    returns bytes copied. Refuses paths that leave their folders, missing files and un-pulled
    Git LFS pointers."""
    target = Path(out_dir) / SCENE_ASSETS
    if target.exists():
        shutil.rmtree(target)                 # no stale files from an earlier export
    total = 0
    for dest, src in sorted(files.items()):
        d, s = _checked(dest, "scene path"), _checked(src, "repo path")
        if d.parts[0] != SCENE_ASSETS:
            raise ValueError(f"scene path {dest!r} must be under {SCENE_ASSETS}/")
        source = Path(repo_assets) / s
        if not source.is_file():
            raise FileNotFoundError(f"asset {src!r} not found under {repo_assets}")
        with open(source, "rb") as f:
            if f.read(len(_LFS_POINTER)) == _LFS_POINTER:
                raise RuntimeError(f"asset {src!r} is a Git LFS pointer: run `git lfs pull`")
        dest_path = Path(out_dir) / d
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest_path)
        total += source.stat().st_size
    return total


def repo_ref(repo_path: str, repo_assets: Path = REPO_ASSETS) -> str:
    """How a LOP references a repo file before export: its absolute path, so Houdini's viewport
    finds it. `localize_layers` points it at the scene's copy when the scene is written."""
    return str(Path(repo_assets) / _checked(repo_path, "repo path"))


def localize_layers(out_dir: Path, files: dict[str, str], repo_assets: Path = REPO_ASSETS) -> int:
    """In every layer written to out_dir (scene.usda and each stream layer), each asset path that
    resolves exactly to a recorded repo file becomes asset_ref(its scene path); anything else is
    left alone, so asset_problems still reports it. Walks the layer's specs (Sdf), so attributes
    in class and prototype prims are covered too. Saves only layers that changed; returns how many
    paths were changed.

    Release every stage that composes these layers first (read recorded_assets, then drop the
    stage): each edit to a layer an open stage uses makes that stage recompose, re-reading every
    referenced file, and once deadlocked doing so (hang in PcpCache's parallel indexing, Dec 5).
    Each layer's edits go in one Sdf.ChangeBlock, so the layer sends one change notice.

    Why paths need it: the export ROP's "simple relative paths" output processor rewrites every asset path
    relative to the output file, so a repo path arrives as ../../assets/<repo path> (measured,
    Dec 5). Resolving it against the layer's folder finds the repo file either way."""
    out = Path(out_dir)
    by_src = {(Path(repo_assets) / _checked(src, "repo path")).resolve(): dest for dest, src in files.items()}
    changed = 0
    for f in sorted(out.glob("*.usd*")):
        layer = Sdf.Layer.FindOrOpen(str(f))
        layer.Reload(force=True)
        hits = []

        def visit(path, layer=layer, base=f.parent, hits=hits):
            spec = layer.GetAttributeAtPath(path) if path.IsPropertyPath() else None
            if spec is None or spec.typeName != Sdf.ValueTypeNames.Asset or not spec.HasDefaultValue():
                return
            value = spec.default
            if not value or not value.path:
                return
            dest = by_src.get((base / value.path).resolve())
            if dest is not None:
                hits.append((spec, asset_ref(dest)))

        layer.Traverse(Sdf.Path.absoluteRootPath, visit)
        with Sdf.ChangeBlock():
            for spec, ref in hits:
                spec.default = Sdf.AssetPath(ref)
            arcs = _localize_arcs(layer, lambda path, base=f.parent: by_src.get((base / path).resolve()))
        if hits or arcs:
            layer.Save()
        changed += len(hits) + arcs
    return changed


_ARC_LISTS = ("prependedItems", "appendedItems", "explicitItems")


def _arcs(layer: Sdf.Layer):
    """(prim spec, info key, arc type, list op) for every prim spec in the layer with references
    or payloads. Reads each list op whole (GetInfo): in Houdini's pxr, reading items through a
    list-editor proxy costs ~1.7 ms a prim and visiting all ~57k prim specs that way took 28 s
    of each export (measured Dec 5); the list op reads in µs."""
    found = []

    def visit(path):
        if path.IsPrimPath():
            spec = layer.GetPrimAtPath(path)
            if spec.hasReferences:
                found.append((spec, "references", Sdf.Reference, spec.GetInfo("references")))
            if spec.hasPayloads:
                found.append((spec, "payload", Sdf.Payload, spec.GetInfo("payload")))
    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    return found


def _localize_arcs(layer: Sdf.Layer, dest_for) -> int:
    """References and payloads are asset paths too (composition arcs, not attributes): point
    each one that resolves to a recorded repo file at the scene's copy (asset_ref)."""
    changed = 0
    for spec, key, kind, op in _arcs(layer):
        edited = False
        for name in _ARC_LISTS:
            items = list(getattr(op, name))
            new = []
            for arc in items:
                dest = dest_for(arc.assetPath) if arc.assetPath else None
                new.append(kind(asset_ref(dest), arc.primPath, arc.layerOffset) if dest else arc)
            if new != items:
                setattr(op, name, new)
                changed += sum(a != b for a, b in zip(items, new))
                edited = True
        if edited:
            spec.SetInfo(key, op)
    return changed


def asset_problems(stage: Usd.Stage, out_dir: Path) -> list[str]:
    """Every asset-valued attribute, reference and payload is relative and names a file inside
    the scene folder, and every recorded asset was copied."""
    problems = []
    out = Path(out_dir).resolve()
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        for attr in prim.GetAttributes():
            if attr.GetTypeName() != Sdf.ValueTypeNames.Asset:
                continue
            value = attr.Get()
            if not value or not value.path:
                continue
            if os.path.isabs(value.path):
                problems.append(f"{attr.GetPath()}: absolute path {value.path!r}")
                continue
            layer = attr.GetPropertyStack()[0].layer if attr.GetPropertyStack() else None
            base = Path(layer.realPath).parent if layer and layer.realPath else out
            target = (base / value.path).resolve()
            if not target.is_relative_to(out):
                problems.append(f"{attr.GetPath()}: {value.path!r} points outside the scene folder")
            elif not target.is_file():
                problems.append(f"{attr.GetPath()}: {value.path!r} is missing")
    for layer in stage.GetUsedLayers():                     # references and payloads, in every layer
        if not layer.realPath or layer.anonymous:
            continue
        base = Path(layer.realPath).parent
        for _, _, _, op in _arcs(layer):
            for name in _ARC_LISTS:
                for arc in getattr(op, name):
                    if not arc.assetPath:
                        continue                            # an internal arc (same layer stack)
                    where = f"{layer.identifier}: arc to {arc.assetPath!r}"
                    if os.path.isabs(arc.assetPath):
                        problems.append(f"{where}: absolute path")
                    elif not (base / arc.assetPath).resolve().is_relative_to(out):
                        problems.append(f"{where}: points outside the scene folder")
                    elif not (base / arc.assetPath).resolve().is_file():
                        problems.append(f"{where}: missing")
    for dest in recorded_assets(stage):
        if not (out / dest).is_file():
            problems.append(f"recorded asset {dest!r} was not copied")
    return problems
