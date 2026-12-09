"""A line-up of the people library, through the scene's own person authoring.

    .venv/bin/python scripts/build/preview_people.py -o out/people_lineup [--karma media/people/lineup.png]

Writes <out>/scene.usda: every built avatar as a person (agents_usd.author_person, so the still
shows exactly what a scene gets: an instanceable reference, label, collider), standing in a row
along y and facing +X, with a camera /World/Cam in front of them. --karma renders it (husk,
through pr_media's wrapper: default sun and sky, metered exposure).
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from pxr import Gf, Usd, UsdGeom

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))

from neighborhood import agents_usd as au  # noqa: E402
from neighborhood import people_models as pm  # noqa: E402
from neighborhood.traffic import Agent  # noqa: E402

GAP = 0.9               # metres between people
CAM = "/World/Cam"


def lineup(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "scene.usda"
    if path.exists():
        path.unlink()
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    st.SetTimeCodesPerSecond(au.TIME_CODES_PER_SECOND)
    world = UsdGeom.Xform.Define(st, "/World")
    st.SetDefaultPrim(world.GetPrim())
    protos = au.author_person_prototype(st)
    n = len(protos)
    for i, proto in enumerate(protos):
        y = (i - (n - 1) / 2) * GAP
        a = Agent(f"Person_{i:03d}", "person", "walking", None, (0.0, y), 0.0)
        au.author_person(st, f"/World/Pedestrians/Person_{i:03d}", a, [proto], 10.0, False)
    ground = UsdGeom.Mesh.Define(st, "/World/Ground")
    h = 50.0
    ground.CreatePointsAttr([(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)])
    ground.CreateFaceVertexCountsAttr([4])
    ground.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    ground.CreateDisplayColorAttr([(0.35, 0.35, 0.33)])
    width = n * GAP
    cam = UsdGeom.Camera.Define(st, CAM)
    fov = 2 * math.atan(36.0 / 2 / 35.0)                  # 35 mm lens on a 36 mm aperture
    dist = 1.15 * width / 2 / math.tan(fov / 2)
    eye = Gf.Vec3d(dist * 0.97, -dist * 0.25, 1.6)        # in front (+X), a little to the side
    cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, Gf.Vec3d(0, 0, 0.9), Gf.Vec3d(0, 0, 1)).GetInverse())
    cam.CreateFocalLengthAttr(35.0)
    cam.CreateHorizontalApertureAttr(36.0)
    cam.CreateVerticalApertureAttr(36.0 * 9 / 16)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 1000.0))
    st.GetRootLayer().Save()
    print(f"{n} people ({'avatars' if pm.available() else 'stand-ins'}) -> {path}")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--karma", type=Path, help="render a Karma still to this PNG")
    ap.add_argument("--res", type=int, nargs=2, default=(1600, 900))
    a = ap.parse_args(argv)
    lineup(a.out)
    if a.karma:
        from pr_media import render
        render(a.out, a.karma, CAM, (0, 0), 0, a.res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
