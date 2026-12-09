"""Hedge look-dev stage: iterate hedge looks in under a minute instead of a full export.

    .venv/bin/python scripts/dev/hedge_stage.py out/hedge out/hedge.png [--res 640 360] [--width 9]

Writes OUT_DIR/scene.usda: a 4 m low hedge and an L-shaped tall hedge (4 m + 3 m, one corner) on
a ground quad, authored straight by boundary_usd.author_boundary, so they use the export's own
prototypes and materials. Then renders it with Karma through pr_media (which adds the
plan_environment sun and dome, and an oblique camera). About 1 s to build and 25-40 s to render
at 640x360 with 4 threads. Pure pxr: no hython.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "python"), str(REPO / "scripts")]

from pxr import Usd, UsdGeom  # noqa: E402

import pr_media  # noqa: E402
from neighborhood.boundary_usd import author_boundary  # noqa: E402
from neighborhood.scene_assets import repo_ref  # noqa: E402
from neighborhood.yards import Boundary  # noqa: E402

GROUND_COLOR = (0.10, 0.16, 0.05)     # linear: dark lawn green, so the hedge reads against it
RUNS = (
    (1, Boundary("Frontage", "low_hedge", [[(0.0, 0.0), (4.0, 0.0)]])),
    (2, Boundary("BackBoundary", "tall_hedge", [[(0.0, 3.0), (4.0, 3.0), (4.0, 6.0)]])),
)
CENTER = (2.0, 1.2)                   # metres: where the oblique camera looks


def build(out: Path, seed: int = 7) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    st = Usd.Stage.CreateNew(str(out / "scene.usda"))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    st.SetTimeCodesPerSecond(60)
    st.SetDefaultPrim(UsdGeom.Xform.Define(st, "/World").GetPrim())
    UsdGeom.Xform.Define(st, "/World/Lots")
    g = UsdGeom.Mesh.Define(st, "/World/Ground")
    g.CreatePointsAttr([(-6, -6, 0), (10, -6, 0), (10, 8, 0), (-6, 8, 0)])
    g.CreateFaceVertexCountsAttr([4])
    g.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    g.CreateDisplayColorAttr([GROUND_COLOR])
    mats: dict = {}
    for lot, b in RUNS:
        author_boundary(st, lot, b, seed, mats, repo_ref)
    st.GetRootLayer().Save()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path, help="directory for scene.usda")
    ap.add_argument("image", type=Path)
    ap.add_argument("--res", type=int, nargs=2, default=(640, 360))
    ap.add_argument("--width", type=float, default=9.0, help="oblique framing distance, metres")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    build(a.out)
    t1 = time.perf_counter()
    pr_media.render(a.out, a.image, "oblique", CENTER, a.width, tuple(a.res), threads=a.threads)
    print(f"stage {t1 - t0:.1f} s, render {time.perf_counter() - t1:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
