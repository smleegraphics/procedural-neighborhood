"""Ground materials render at their texture sets' real albedo: a grey-card measurement in Karma.

A flat patch of one surface, dressed by dress_ground (owner colour shifts off, so the
calibration itself is measured), with a matte 18% grey card (specular 0) in the middle, lit by
one sun and a dome and rendered top-down to a linear EXR. Rendered albedo = ground luminance /
card luminance x 0.18 (Rec.709). Catches a builder change that stops the albedo gain from
reaching the render, which the graph tests would miss. Measured Dec 5: lawn 0.121 (target
0.12), asphalt 0.122 (0.09-0.12 blend), concrete 0.294 (0.30); before the calibration, asphalt
0.194 and concrete 0.465.
"""
import shutil
import subprocess

import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

import neighborhood.yard_textures as yt
from neighborhood.husk import BIN, HUSK, run_husk
from neighborhood.scene_assets import copy_assets, localize_layers, recorded_assets
from neighborhood.usd_looks import dress_ground

pytestmark = [pytest.mark.houdini,
              pytest.mark.skipif(not shutil.which(HUSK), reason="Houdini (husk) not installed")]
W, CARD, RES = 12.0, 4.0, 480    # patch and card size (m), image size (px)
TOL = 0.12                       # relative: Karma noise, the specular lobe and macro noise


def _scene(path, surface, zone):
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    st.DefinePrim("/World", "Xform")
    n = 24
    m = UsdGeom.Mesh.Define(st, f"/World/Lots/Lot_0001/Ground/{zone}")
    m.CreatePointsAttr([(x * W / n, y * W / n, 0.0) for y in range(n + 1) for x in range(n + 1)])
    m.CreateFaceVertexCountsAttr([4] * (n * n))
    m.CreateFaceVertexIndicesAttr([i for y in range(n) for x in range(n) for i in
                                   (y * (n + 1) + x, y * (n + 1) + x + 1, (y + 1) * (n + 1) + x + 1, (y + 1) * (n + 1) + x)])
    pv = UsdGeom.PrimvarsAPI(m)
    for k, v in (("zone", zone), ("surface", surface)):
        pv.CreatePrimvar(k, Sdf.ValueTypeNames.StringArray, UsdGeom.Tokens.uniform).Set(Vt.StringArray([v]))
    pv.CreatePrimvar("lot_id", Sdf.ValueTypeNames.IntArray, UsdGeom.Tokens.uniform).Set([1])
    dress_ground(st, 7)
    c0, c1 = W / 2 - CARD / 2, W / 2 + CARD / 2
    card = UsdGeom.Mesh.Define(st, "/World/Card")
    card.CreatePointsAttr([(c0, c0, 0.01), (c1, c0, 0.01), (c1, c1, 0.01), (c0, c1, 0.01)])
    card.CreateFaceVertexCountsAttr([4])
    card.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mat = UsdShade.Material.Define(st, "/World/CardMat")
    sh = UsdShade.Shader.Define(st, "/World/CardMat/Surface")
    sh.CreateIdAttr("ND_standard_surface_surfaceshader")
    sh.CreateInput("base", Sdf.ValueTypeNames.Float).Set(1.0)
    sh.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.18))
    sh.CreateInput("specular", Sdf.ValueTypeNames.Float).Set(0.0)
    mat.CreateSurfaceOutput("mtlx").ConnectToSource(sh.CreateOutput("out", Sdf.ValueTypeNames.Token))
    UsdShade.MaterialBindingAPI.Apply(card.GetPrim()).Bind(mat)
    sun = UsdLux.DistantLight.Define(st, "/World/Sun")
    sun.CreateIntensityAttr(3.0)
    sun.CreateAngleAttr(0.53)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(35, 0, 30))
    UsdLux.DomeLight.Define(st, "/World/Sky").CreateIntensityAttr(0.6)
    cam = UsdGeom.Camera.Define(st, "/World/Cam")
    cam.CreateProjectionAttr("orthographic")
    cam.CreateHorizontalApertureAttr(W * 10)
    cam.CreateVerticalApertureAttr(W * 10)
    cam.AddTranslateOp().Set(Gf.Vec3d(W / 2, W / 2, 50))
    cam.CreateClippingRangeAttr(Gf.Vec2f(1, 100))
    st.GetRootLayer().Save()
    files = recorded_assets(st)
    copy_assets(path.parent, files)
    localize_layers(path.parent, files)


def _albedo(exr):
    """Ground luminance (outside the card and its margin) / card luminance (its centre) x 0.18."""
    code = ("import OpenImageIO as oiio, numpy as np, sys; W, C = float(sys.argv[2]), float(sys.argv[3]); "
            "a = oiio.ImageBuf(sys.argv[1]).get_pixels(oiio.FLOAT)[..., :3]; "
            "l = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]; px = l.shape[0] / W; "
            "c = slice(int((W - C * .75) / 2 * px), int((W + C * .75) / 2 * px)); "
            "k = np.ones_like(l, bool); o = slice(int((W - C * 1.15) / 2 * px), int((W + C * 1.15) / 2 * px)); k[o, o] = False; "
            "print(l[k].mean() / l[c, c].mean() * 0.18)")
    out = subprocess.run([f"{BIN}/hython", "-c", code, str(exr), str(W), str(CARD)], check=True, capture_output=True, text=True)
    return float(out.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("surface, zone", [("lawn", "FrontLawn"), ("asphalt", "Drive"), ("concrete", "Walk")])
def test_ground_renders_at_its_albedo(tmp_path, monkeypatch, surface, zone):
    monkeypatch.setattr(yt, "TINTS", {})
    monkeypatch.setattr(yt, "DEFAULT_TINTS", ((1.0, 1.0, 1.0),))
    usd, exr = tmp_path / "scene.usda", tmp_path / "out.exr"
    _scene(usd, surface, zone)
    run_husk(["-c", "/World/Cam", "--res", str(RES), str(RES), "-o", str(exr), str(usd)], timeout=600, check=True)
    albedos = [yt.TEXTURE_SETS[s].albedo for s in yt.SURFACE_MATERIALS[surface][0].sets]
    got = _albedo(exr)
    assert min(albedos) * (1 - TOL) <= got <= max(albedos) * (1 + TOL), (surface, got, albedos)
