"""Bring an open layer up to date with its rewritten file by editing only what differs.

A live change (python/neighborhood/live.py) rewrites a layer file next to the scene. Reloading
or swapping the layer would make USD resync everything it holds; setting the changed attribute
values in place is an info-only change for each, which Kit picks up without rebuilding the
scene. Prims or schemas that come or go (a lens model added) resync just those prims.

Pure Sdf (pxr), so it runs inside Kit and in the Mac tests alike.
"""
from __future__ import annotations

from pxr import Sdf

PRIM_FIELDS = ("specifier", "typeName", "apiSchemas")   # what a prim spec carries besides children


def _same(a, b) -> bool:
    try:
        return a == b
    except Exception:  # noqa: BLE001  (some Vt types refuse == with other types)
        return False


def _sync_info(dst, src, n: dict) -> None:
    """A property's fields (value, metadata, relationship targets) set to src's, field by field.

    The value goes through the typed setter (AttributeSpec.default), never SetInfo("default", ...).
    In Kit 110 / USD 0.25 (Isaac Sim 6.0), SetInfo stores a Python float as it comes (a double) on a
    float attribute; RTX's typed read then fails ("Attempted to get value of type 'float' from empty
    VtValue") and the lights' intensities go to nothing: every pixel black. Measured Dec 8 on seed 7,
    cloud_cover 0 -> 0.7 (6 values: dome intensity + texture, sun angle + intensity + transform, haze):
    via SetInfo mean RGB 91.7 -> 0.0; the same values via .default 91.7 -> 81.5 (docs/HURDLES.md).
    The Mac's pxr casts either way, so only Kit shows it."""
    for key in src.ListInfoKeys():
        if key in ("typeName", "variability", "custom"):
            continue
        if not _same(dst.GetInfo(key), src.GetInfo(key)):
            if key == "default" and isinstance(dst, Sdf.AttributeSpec):
                dst.default = src.default            # cast to the attribute's own type (see above)
            else:
                dst.SetInfo(key, src.GetInfo(key))
            n["values_set"] += 1
    for key in dst.ListInfoKeys():
        if key not in ("typeName", "variability", "custom") and not src.HasInfo(key):
            dst.ClearInfo(key)
            n["values_set"] += 1


def _sync_attr(dst_prim: Sdf.PrimSpec, src: Sdf.AttributeSpec, n: dict) -> None:
    dst = dst_prim.attributes.get(src.name)
    if dst is not None and dst.typeName != src.typeName:
        dst_prim.RemoveProperty(dst)
        dst = None
    if dst is None:
        dst = Sdf.AttributeSpec(dst_prim, src.name, src.typeName, src.variability, src.custom)
        n["attrs_added"] += 1
    _sync_info(dst, src, n)


def _sync_rel(dst_prim: Sdf.PrimSpec, src: Sdf.RelationshipSpec, n: dict) -> None:
    dst = dst_prim.relationships.get(src.name)
    if dst is None:
        dst = Sdf.RelationshipSpec(dst_prim, src.name, src.custom, src.variability)
        n["attrs_added"] += 1
    _sync_info(dst, src, n)


def _sync_prim(dst: Sdf.PrimSpec, src: Sdf.PrimSpec, n: dict) -> None:
    for key in src.ListInfoKeys():
        if not _same(dst.GetInfo(key), src.GetInfo(key)):
            dst.SetInfo(key, src.GetInfo(key))
            n["prim_info_set"] += 1
    for key in dst.ListInfoKeys():
        if not src.HasInfo(key):
            dst.ClearInfo(key)
            n["prim_info_set"] += 1
    for name in [a.name for a in dst.attributes if a.name not in src.attributes]:
        dst.RemoveProperty(dst.attributes[name])
        n["attrs_removed"] += 1
    for a in src.attributes:
        _sync_attr(dst, a, n)
    for name in [r.name for r in dst.relationships if r.name not in src.relationships]:
        dst.RemoveProperty(dst.relationships[name])
        n["attrs_removed"] += 1
    for r in src.relationships:
        _sync_rel(dst, r, n)
    for name in [c.name for c in dst.nameChildren if c.name not in src.nameChildren]:
        del dst.nameChildren[name]
        n["prims_removed"] += 1
    for c in src.nameChildren:
        d = dst.nameChildren.get(c.name)
        if d is None:
            d = Sdf.PrimSpec(dst, c.name, c.specifier, c.typeName)
            n["prims_added"] += 1
        _sync_prim(d, c, n)


def sync_layer(dst: Sdf.Layer, src: Sdf.Layer) -> dict:
    """Edit `dst` (an open layer) until its prims and attribute values equal `src`'s.
    Variants and time samples are not used by the live layers and are left as they are
    (`unhandled` counts prims that have any, so a caller can fall back to a reload)."""
    n = dict.fromkeys(("prims_added", "prims_removed", "prim_info_set", "attrs_added", "attrs_removed",
                       "values_set", "unhandled"), 0)

    def unhandled(spec):
        if spec.variantSets or any(a.HasInfo("timeSamples") for a in spec.attributes):
            n["unhandled"] += 1
        for c in spec.nameChildren:
            unhandled(c)

    for p in src.rootPrims:
        unhandled(p)
    with Sdf.ChangeBlock():
        for key in ("defaultPrim", "upAxis", "metersPerUnit", "timeCodesPerSecond", "framesPerSecond"):
            if src.pseudoRoot.HasInfo(key) and not _same(dst.pseudoRoot.GetInfo(key), src.pseudoRoot.GetInfo(key)):
                dst.pseudoRoot.SetInfo(key, src.pseudoRoot.GetInfo(key))
        for name in [p.name for p in dst.rootPrims if p.name not in src.rootPrims]:
            del dst.rootPrims[name]
            n["prims_removed"] += 1
        for p in src.rootPrims:
            d = dst.rootPrims.get(p.name)
            if d is None:
                d = Sdf.PrimSpec(dst, p.name, p.specifier, p.typeName)
                n["prims_added"] += 1
            _sync_prim(d, p, n)
    return n


def structural_changes(open_layers: dict, files: list[str], root: str | None = None, paths: dict | None = None) -> list[str]:
    """Which rewritten files would add or remove prims if synced (dry run on copies; the open
    layers are untouched). A light added to a running RTX scene cost +3.3 GB of GPU memory at
    once (night -> 3 PM on seed 7, Dec 8: 19.2 -> 22.5 GB, the L4's limit, then a crash), while
    opening the scene at that hour needs 19.2 GB in all: such changes are reopened, not synced."""
    out = []
    for name in files:
        layer = open_layers.get(name)
        if layer is None or name == root:
            continue
        copy = Sdf.Layer.CreateAnonymous()
        copy.TransferContent(layer)
        fresh = Sdf.Layer.OpenAsAnonymous(str((paths or {}).get(name) or layer.realPath))
        n = sync_layer(copy, fresh)
        if n["prims_added"] or n["prims_removed"]:
            out.append(name)
    return out


def refresh_files(open_layers: dict, files: list[str], paths: dict | None = None, root: str | None = None) -> dict:
    """refresh_layers' work (kit_commands; the fake Isaac runs the same): for each rewritten file
    name, sync the open layer of that name with the file as it is on disk now. Returns
    {name: counts}; raises KeyError naming a file that isn't one of the open layers. `paths`:
    each layer's file, where the layer doesn't know it (an anonymous copy); else its realPath.

    `root`, the stage's root layer, is never synced: in Kit the open root layer also holds what
    Kit authors at runtime (the viewport's render product under /Render), which the file doesn't
    have, so syncing it to the file deleted that and crashed RTX (Dec 8; docs/HURDLES.md). A live
    change only rewrites the root layer's render settings (customLayerData), which the caller
    applies from the returned "fresh" layer."""
    out = {}
    for name in files:
        layer = open_layers.get(name)
        if layer is None:
            raise KeyError(f"{name} is not a layer of the open scene (open: {', '.join(sorted(open_layers))})")
        path = str((paths or {}).get(name) or layer.realPath)
        fresh = Sdf.Layer.OpenAsAnonymous(path)
        if fresh is None:
            raise KeyError(f"could not read {path}")
        out[name] = {"settings_only": True, "fresh": fresh} if name == root else {**sync_layer(layer, fresh), "fresh": fresh}
    return out
