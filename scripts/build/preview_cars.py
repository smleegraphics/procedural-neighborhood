"""Karma stills of the car library: models side by side, through the scene's own car authoring.

    ../heavy.sh .venv/bin/python scripts/build/preview_cars.py -o media/cars [--per-class] [--only kiri10 ...]
        [--close]    one close-up still per model as well (paint, trim, glass, lights, tyres)

Each car is authored by agents_usd.author_car (as a parked car, its paint from --paint), so the
still shows exactly what a scene gets: instanced body, four wheels, the paint primvar.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, Vt

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))

from neighborhood import car_models as cm  # noqa: E402
from neighborhood.agents_usd import author_car  # noqa: E402
from neighborhood.traffic import Agent  # noqa: E402
from neighborhood.usd_author import CAR_PROTOTYPE  # noqa: E402
from pr_media import render  # noqa: E402

PAINTS = [(0.55, 0.08, 0.07), (0.10, 0.22, 0.45), (0.75, 0.75, 0.72), (0.12, 0.30, 0.18), (0.45, 0.45, 0.47),
          (0.70, 0.55, 0.20), (0.05, 0.05, 0.06), (0.30, 0.10, 0.30), (0.55, 0.65, 0.75), (0.85, 0.40, 0.10)]
GAP = 1.2           # metres between cars


def scene(folder: Path, models: list[cm.Built], heading: float = 0.0) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    st = Usd.Stage.CreateNew(str(folder / "scene.usda"))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    st.SetTimeCodesPerSecond(60)
    world = UsdGeom.Xform.Define(st, "/World")
    st.SetDefaultPrim(world.GetPrim())
    UsdGeom.Xform.Define(st, CAR_PROTOTYPE.rsplit("/", 2)[0])
    st.CreateClassPrim(CAR_PROTOTYPE.rsplit("/", 1)[0])
    st.CreateClassPrim(CAR_PROTOTYPE)
    x = 0.0
    for i, b in enumerate(models):
        length = b.bounds_max[0] - b.bounds_min[0]
        x += length / 2
        protos = {b.car_class: cm.author_prototypes(st, CAR_PROTOTYPE, b.car_class, [b])}
        a = Agent(f"Car_{i:02d}_{b.name}", "car", "parked", None, (x, 0.0), heading, color=PAINTS[i % len(PAINTS)],
                  car_class=b.car_class)
        author_car(st, f"/World/Traffic/{a.name}", a, protos, 10.0, False)
        x += length / 2 + GAP
    g = UsdGeom.Mesh.Define(st, "/World/Ground")
    s = 400.0
    g.CreatePointsAttr([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)])
    g.CreateFaceVertexCountsAttr([4])
    g.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    g.CreateExtentAttr([(-s, -s, 0), (s, s, 0)])
    g.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.32, 0.32, 0.31)]))
    st.GetRootLayer().Save()
    return folder, x - GAP


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--per-class", action="store_true", help="the first model of each class only")
    ap.add_argument("--close", action="store_true", help="a close-up of each model too")
    ap.add_argument("--res", type=int, nargs=2, default=(1800, 600))
    a = ap.parse_args(argv)
    built = cm.load_manifest(cm.library_folder())
    if a.only:
        built = [b for b in built if b.name in a.only]
    if a.per_class:
        firsts = {}
        for b in sorted(built, key=lambda b: b.name):
            firsts.setdefault(b.car_class, b)
        built = [firsts[c] for c in sorted(firsts, key=list(cm.CAR_CLASSES).index)]
    work = a.out / "_stage"
    folder, span = scene(work / "row", built, heading=-20.0)
    # a row along +X, noses turned a little towards the camera (south): front-right quarters
    render(folder, a.out / ("cars_per_class.png" if a.per_class else "cars_all.png"), "oblique",
           (span / 2, 0.0), max(span, 8.0) * 1.05, tuple(a.res))
    if a.close:
        for b in built:
            f, length = scene(work / b.name, [b], heading=-30.0)
            render(f, a.out / f"close_{b.name}.png", "oblique", (length / 2, 0.0), 7.0, (1200, 800))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
