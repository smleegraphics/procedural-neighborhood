"""Same content, same bytes: the last save of every binary (.usdc) layer.

A binary layer's token, field and spec tables come out in the order of the in-memory layer data
that is saved. Houdini builds that data in an order that varies from run to run, so two exports
with the same settings held identical content but different bytes (seed 4: every .usdc differed,
their text exports were equal; Dec 5). Text is written in document order, and parsing it builds
the data in that order, so a layer passed through its own text form always saves the same bytes.
Measured on seed 7: ~0.1 s for each of the largest layers.
"""
from __future__ import annotations

import os

from pxr import Sdf


def save_canonical(path: str | os.PathLike) -> None:
    """Rewrite the layer file at `path` (format from its extension) in canonical order."""
    path = str(path)
    layer = Sdf.Layer.FindOrOpen(path)
    if layer is None:
        raise FileNotFoundError(path)
    layer.Reload()                      # what is on disk, not an older copy cached in this session
    canonical = Sdf.Layer.CreateAnonymous(".usda")
    if not canonical.ImportFromString(layer.ExportToString()):
        raise RuntimeError(f"could not re-read {path}")
    if not canonical.Export(path):
        raise RuntimeError(f"could not save {path}")
    layer.Reload()                      # keep the cached copy in step with the file
