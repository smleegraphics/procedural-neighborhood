"""Plant look-dev: every built plant variant (assets/plants) in a row on a lawn-coloured ground,
with a 1 m post for scale, rendered with Karma through pr_media (oblique, from the south).

    .venv/bin/python scripts/dev/plant_lineup.py out/plants out/plants.png [--only rose lilac] [--res 1600 600]

Pure pxr: no hython. Builds nothing: run scripts/build/build_plants.py first.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "python"), str(REPO / "scripts")]

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade  # noqa: E402

import pr_media  # noqa: E402
from neighborhood import plant_models as pm  # noqa: E402

GAP = 0.4            # metres between neighbours' spreads


def build(out: Path, only=None) -> tuple[Path, tuple[float, float], float]:
    out.mkdir(parents=True, exist_ok=True)
    st = Usd.Stage.CreateNew(str(out / "scene.usda"))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    st.SetTimeCodesPerSecond(60)
    st.SetDefaultPrim(UsdGeom.Xform.Define(st, "/World").GetPrim())
    lib = pm.library()
    x = 0.0
    post = UsdGeom.Cube.Define(st, "/World/MetrePost")           # 1 m tall, 5 cm square
    post.CreateSizeAttr(1.0)
    post.AddTranslateOp().Set(Gf.Vec3d(-0.5, 0, 0.5))
    post.AddScaleOp().Set(Gf.Vec3f(0.05, 0.05, 1.0))
    post.CreateDisplayColorAttr([(0.8, 0.1, 0.1)])
    for v in lib.variants:
        if only and v.kind not in only:
            continue
        x += v.spread / 2
        p = st.DefinePrim(f"/World/{v.name}")
        p.GetReferences().AddReference(str((REPO / pm.LIBRARY_DIR / v.usd).resolve()))
        UsdGeom.Xformable(p).AddTranslateOp().Set(Gf.Vec3d(x, 0, 0))
        x += v.spread / 2 + GAP
    g = UsdGeom.Mesh.Define(st, "/World/Ground")
    g.CreatePointsAttr([(-2, -4, 0), (x + 1, -4, 0), (x + 1, 4, 0), (-2, 4, 0)])
    g.CreateFaceVertexCountsAttr([4])
    g.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    g.CreateDisplayColorAttr([(0.18, 0.24, 0.1)])
    st.GetRootLayer().Save()
    return out, (x / 2, 0.0), x + 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("image", type=Path)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--res", type=int, nargs=2, default=(1600, 600))
    a = ap.parse_args(argv)
    out, centre, width = build(a.out, a.only)
    pr_media.render(out, a.image, "oblique", centre, width, tuple(a.res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
