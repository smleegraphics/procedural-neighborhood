"""Tree look-dev stage: library prototypes at street-tree sizes, rendered from fixed cameras, so
a leaf or trunk change can be compared before/after without a full export.

    .venv/bin/python scripts/dev/tree_stage.py LIBRARY_DIR OUT_DIR [--protos Oak_v0 Spruce_v0]
        [--res 640 360] [--views Street Close]

Each prototype stands at HEIGHTS (scaled uniformly, as the Trees stage does), one row per
prototype, on a lawn-coloured ground quad. Cameras are fixed (same framing for any library):
- Street: eye height 1.7 m from the south, looking along the rows (how a pedestrian sees them);
- Close: 6 m from the middle tree of the first row, looking up into its crown (leaf size).
Writes OUT_DIR/scene.usda and OUT_DIR/<view>.png (Karma through pr_media: the plan_environment
sun and dome). Pure pxr; about 1 s to build.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "python"), str(REPO / "scripts")]

from pxr import Gf, Usd, UsdGeom  # noqa: E402

import pr_media  # noqa: E402
from neighborhood.tree_library import load_manifest  # noqa: E402

HEIGHTS = (7.0, 14.0, 22.0)          # metres: the map's tree heights span 7-22 m (trees.SIZES)
SPACING = 18.0                       # metres between trees in a row
ROW_GAP = 20.0                       # metres between rows
GROUND_COLOR = (0.10, 0.16, 0.05)    # linear: dark lawn green


def _look(cam: UsdGeom.Camera, eye, at, focal: float, aspect: float) -> None:
    m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*at), Gf.Vec3d(0, 0, 1))
    cam.AddTransformOp().Set(m.GetInverse())
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(36.0)
    cam.CreateVerticalApertureAttr(36.0 / aspect)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 2000))


def build(library: Path, out: Path, protos: list[str], aspect: float) -> Path:
    heights = {f"{p.species}_v{p.variant}": (p.height, p.file) for p in load_manifest(library)}
    missing = [p for p in protos if p not in heights]
    if missing:
        raise SystemExit(f"{missing} not in {library}/library.json; it has {sorted(heights)}")
    out.mkdir(parents=True, exist_ok=True)
    st = Usd.Stage.CreateNew(str(out / "scene.usda"))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    st.SetTimeCodesPerSecond(60)
    st.SetDefaultPrim(UsdGeom.Xform.Define(st, "/World").GetPrim())
    g = UsdGeom.Mesh.Define(st, "/World/Ground")
    g.CreatePointsAttr([(-40, -60, 0), (80, -60, 0), (80, 80, 0), (-40, 80, 0)])
    g.CreateFaceVertexCountsAttr([4])
    g.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    g.CreateDisplayColorAttr([GROUND_COLOR])
    for r, name in enumerate(protos):
        h0, file = heights[name]
        for k, h in enumerate(HEIGHTS):
            x = UsdGeom.Xform.Define(st, f"/World/Trees/{name}_{int(h)}m")
            x.GetPrim().GetReferences().AddReference(str((library / file).resolve()))
            x.AddTranslateOp().Set(Gf.Vec3d(k * SPACING, r * ROW_GAP, 0))
            x.AddScaleOp().Set(Gf.Vec3f(h / h0))
    mid = SPACING * (len(HEIGHTS) - 1) / 2
    _look(UsdGeom.Camera.Define(st, "/World/Cams/Street"), (mid - 10, -40, 1.7), (mid, ROW_GAP / 2, 8), 24.0, aspect)
    _look(UsdGeom.Camera.Define(st, "/World/Cams/Close"), (SPACING - 6 * math.sin(0.5), -6 * math.cos(0.5), 1.7),
          (SPACING, 0, HEIGHTS[1] * 0.55), 35.0, aspect)
    st.GetRootLayer().Save()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("library", type=Path, help="a tree library folder (library.json + <Species>_v<n>.usdc)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--protos", nargs="+", default=["Oak_v0", "Spruce_v0"])
    ap.add_argument("--res", type=int, nargs=2, default=(640, 360))
    ap.add_argument("--views", nargs="+", default=["Street", "Close"])
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    build(a.library, a.out, a.protos, a.res[0] / a.res[1])
    print(f"stage {time.perf_counter() - t0:.1f} s")
    for v in a.views:
        t1 = time.perf_counter()
        pr_media.render(a.out, a.out / f"{v}.png", f"/World/Cams/{v}", (0, 0), 0, tuple(a.res), threads=a.threads)
        print(f"{v} {time.perf_counter() - t1:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
