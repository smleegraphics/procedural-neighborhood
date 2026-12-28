"""Instancing probe scenes (Dec 8): does RTX share a prototype across instanceable references, and if not, which
per-instance property breaks it? From an exported scene: its environment layer and render settings, and its own Oak_v0
asset, 200 trees on a grid (15 m apart) with the export's per-instance pattern, viewed by /World/ProbeCam.
  A  200 instanceable references, authored as vegetation.usdc authors them (leafTint, SemanticsLabelsAPI:class "tree")
  B  the same with the per-instance primvar and label stripped (transform only)
  C  one PointInstancer, 200 instances of a prototype that references the same asset
  D  1 tree
  E  as A without primvars:leafTint (label kept): tint vs label
  python3 make_instancing_probe.py <export dir> <out dir>"""
import math
import os
import random
import sys
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
(out / "assets").exists() or (out / "assets").symlink_to(os.path.relpath(src / "assets", out))   # relative: the
env = os.path.relpath(src / "environment.usda", out)                    # probe works wherever the pair is copied
rs = dict(Sdf.Layer.FindOrOpen(str(src / "scene.usda")).customLayerData.get("renderSettings") or {})
N, SPACING, COLS = 200, 15.0, 20
rng = random.Random(7)
poses = [(Gf.Vec3d((i % COLS) * SPACING, (i // COLS) * SPACING, 0), rng.uniform(0, 360), rng.uniform(0.45, 0.65),
          Gf.Vec4f(*[rng.uniform(0.88, 0.98)] * 3, 1)) for i in range(N)]


def base(name):
    layer = Sdf.Layer.CreateNew(str(out / f"scene_{name}.usda"))
    st = Usd.Stage.Open(layer)
    layer.subLayerPaths.append(env)
    layer.customLayerData = {"renderSettings": rs}
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    st.SetDefaultPrim(UsdGeom.Xform.Define(st, "/World").GetPrim())
    cam = UsdGeom.Camera.Define(st, "/World/ProbeCam")
    cam.CreateFocalLengthAttr(14.0); cam.CreateHorizontalApertureAttr(20.955); cam.CreateVerticalApertureAttr(11.787)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 5000))
    centre = Gf.Vec3d((COLS - 1) * SPACING / 2, (N // COLS - 1) * SPACING / 2, 5)
    eye = centre + Gf.Vec3d(0, -260, 120)
    UsdGeom.Xformable(cam).AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, centre, Gf.Vec3d(0, 0, 1)).GetInverse())
    return layer, st


def tree(st, path, pose, per_instance: bool, tint: bool = True):
    t, yaw, sc, _ = pose
    x = UsdGeom.Xform.Define(st, path)
    prim = x.GetPrim()
    prim.GetReferences().AddReference("./assets/trees/Oak_v0.usdc")
    prim.SetInstanceable(True)
    x.AddTranslateOp().Set(t)
    x.AddOrientOp().Set(Gf.Quatf(math.cos(math.radians(yaw) / 2), 0, 0, math.sin(math.radians(yaw) / 2)))
    x.AddScaleOp().Set(Gf.Vec3f(sc, sc, sc))
    if per_instance:                                  # as vegetation.usdc authors each tree
        if tint:
            UsdGeom.PrimvarsAPI(prim).CreatePrimvar("leafTint", Sdf.ValueTypeNames.Float4).Set(pose[3])
        spec = st.GetRootLayer().GetPrimAtPath(path)
        spec.SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["SemanticsLabelsAPI:class"]))
        prim.CreateAttribute("semantics:labels:class", Sdf.ValueTypeNames.TokenArray).Set(["tree"])


for name, n, per, tint in (("A", N, True, True), ("B", N, False, False), ("D", 1, True, True), ("E", N, True, False)):
    layer, st = base(name)
    for i in range(n):
        tree(st, f"/World/Trees/Tree_{i:04d}", poses[i], per, tint)
    layer.Save()

layer, st = base("C")
pi = UsdGeom.PointInstancer.Define(st, "/World/Trees/Instancer")
proto = st.DefinePrim("/World/Trees/Instancer/Prototypes/Oak", "Xform")
proto.GetReferences().AddReference("./assets/trees/Oak_v0.usdc")
pi.CreatePrototypesRel().SetTargets([proto.GetPath()])
pi.CreateProtoIndicesAttr([0] * N)
pi.CreatePositionsAttr([Gf.Vec3f(*p[0]) for p in poses])
pi.CreateOrientationsAttr([Gf.Quath(math.cos(math.radians(p[1]) / 2), 0, 0, math.sin(math.radians(p[1]) / 2)) for p in poses])
pi.CreateScalesAttr([Gf.Vec3f(p[2], p[2], p[2]) for p in poses])
layer.Save()
print("wrote", sorted(f.name for f in out.glob("scene_*.usda")))
