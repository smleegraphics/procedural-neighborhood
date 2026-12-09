"""Measure every built plant variant's fill (plant_models.mesh_fill) from its USD and write it
into assets/plants/library.json. build_plants.py records it on a rebuild; this fills it in for
variants built before fill was measured, without rebuilding them.

    .venv/bin/python scripts/build/measure_plant_fill.py
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import numpy as np  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

from neighborhood import plant_models as pm  # noqa: E402


def variant_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """All of a variant's triangles, in its own frame (metres, Z up)."""
    stage = Usd.Stage.Open(str(path))
    pts, tris = [], []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        P = np.array([xf.Transform(p) for p in mesh.GetPointsAttr().Get()])
        idx = np.array(mesh.GetFaceVertexIndicesAttr().Get())
        base, k = sum(len(p) for p in pts), 0
        for c in mesh.GetFaceVertexCountsAttr().Get():
            f = idx[k:k + c]
            tris += [(base + f[0], base + f[j], base + f[j + 1]) for j in range(1, c - 1)]
            k += c
        pts.append(P)
    return np.concatenate(pts), np.array(tris)


def main() -> int:
    lib = pm.library()
    root = pm.REPO / pm.LIBRARY_DIR
    out = []
    for v in lib.variants:
        fill = pm.mesh_fill(*variant_mesh(root / v.usd))
        print(f"{v.name}: fill top {fill[0]:.2f}, side {fill[1]:.2f}")
        out.append(replace(v, fill=fill))
    pm.write_library(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
