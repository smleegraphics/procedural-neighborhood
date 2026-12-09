"""Before the Isaac lens check (lens_export_check.py): the points our lens model expects.

    .venv/bin/python scripts/isaac/lens_check_points.py <export dir> [cameras per export=3]

For an export made with a fisheye Sensor preset, picks a few cameras (one per mount, lowest
lot first), and for each lays a grid of pixel targets across its image, turns each through
sensors.unproject into a world point DISTANCE metres out along that pixel's ray (camera
transform read from the export's composed stage, as Isaac will), and writes
<export>/lens_check.json: camera prim path, preset, resolution, world points and the pixels
sensors.project gives them. The Isaac script only renders and measures; the lens maths
stays in sensors.py, once.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from neighborhood.scene import MANIFEST_FILE, SCENE_FILE  # noqa: E402
from neighborhood.sensors import PINHOLE, project, sensor, unproject  # noqa: E402

GRID = (9, 5)          # pixel targets across × down
MARGIN = 0.06          # of the image, kept clear at each edge
DISTANCE = 4.0         # metres from the lens
MARK_PX = 6.0          # marker radius in pixels at the image centre (sets the sphere size)


def main(export: Path, per_export: int = 3) -> Path:
    lots = json.loads((export / MANIFEST_FILE).read_text())["lots"]
    picked, mounts = [], set()
    for lot in sorted(lots, key=lambda l: l["id"]):
        for mount, c in sorted(lot.get("cameras", {}).items()):
            if mount not in mounts and c["sensor"]["projection"] != PINHOLE and len(picked) < per_export:
                picked.append(c)
                mounts.add(mount)
    if not picked:
        raise SystemExit(f"{export}: no fisheye cameras (export with a fisheye Sensor preset)")
    stage = Usd.Stage.Open(str(export / SCENE_FILE))
    out = []
    for c in picked:
        s = sensor(c["sensor"]["preset"])
        f = c["focal_length_mm"]
        prim = stage.GetPrimAtPath(c["prim"])
        assert prim.IsA(UsdGeom.Camera), c["prim"]
        world = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))  # row vectors
        w, h = s.resolution_px
        gu, gv = np.meshgrid(np.linspace(MARGIN * w, (1 - MARGIN) * w, GRID[0]),
                             np.linspace(MARGIN * h, (1 - MARGIN) * h, GRID[1]))
        uv = np.stack([gu.ravel(), gv.ravel()], axis=1)
        local = unproject(s, f, uv) * DISTANCE
        pts = np.c_[local, np.ones(len(local))] @ world
        again, _ = project(s, f, local)
        out.append({"camera": str(prim.GetPath()), "preset": s.key, "resolution": [w, h],
                    "projection": s.projection, "focal_px": list(s.focal_px(f)),
                    "points": pts[:, :3].round(5).tolist(), "expected_px": again.round(3).tolist(),
                    "marker_radius_m": round(DISTANCE * MARK_PX / s.focal_px(f)[0], 4),
                    "pinhole_px": _pinhole_fallback(s, f, local).round(3).tolist()})
    path = export / "lens_check.json"
    path.write_text(json.dumps({"export": export.name, "distance_m": DISTANCE, "cameras": out}, indent=1))
    print(f"{path}: {len(out)} cameras, {GRID[0] * GRID[1]} points each")
    return path


def _pinhole_fallback(s, f, local: np.ndarray) -> np.ndarray:
    """Where a renderer that ignores the lens schema (plain focal length and aperture) puts the
    points: tells "schema ignored" apart from "lens drawn"."""
    from dataclasses import replace
    uv, front = project(replace(s, projection=PINHOLE, principal_px=None), f, local)
    return np.where(front[:, None], uv, np.nan)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 3)
