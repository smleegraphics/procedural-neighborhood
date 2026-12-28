"""The exported light levels and exposure, rendered: an 18% grey card in Karma reads 0.18.

Builds the scene's own sun and sky (environment.py, normalize on, real-world units) over a
grey card with the matte material (usd_author.author_matte), its specular turned off,
renders it with husk at the metered Karma exposure, and reads the card's linear pixel value. Catches a change in light
units or exposure that the arithmetic tests would miss (e.g. normalize misread by the renderer).
"""
import math
import shutil
import subprocess

import pytest
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade

from neighborhood.husk import BIN, HUSK, run_husk
from neighborhood.environment import SUN_ANGLE_DEG, karma_exposure, plan_environment
from neighborhood.params import LayoutParams
from neighborhood.usd_author import author_matte, bind_matte

pytestmark = [pytest.mark.houdini,
              pytest.mark.skipif(not shutil.which(HUSK), reason="Houdini (husk) not installed")]
GREY = 0.18
TOL = 0.01      # the card's pixel value vs 0.18 (Karma's noise at this sample count is ~0.002)


def _card_scene(path, env, exposure):
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    card = UsdGeom.Mesh.Define(st, "/World/Card")
    card.CreatePointsAttr([(-5, -5, 0), (5, -5, 0), (5, 5, 0), (-5, 5, 0)])
    card.CreateFaceVertexCountsAttr([4])
    card.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    card.CreateDisplayColorAttr([(GREY, GREY, GREY)])
    matte = author_matte(st, "/World/Looks/Matte")
    # A grey card reflects exactly 18%: no specular. The matte's 4% specular adds to the
    # diffuse colour (UsdPreviewSurface doesn't take it out), which reads ~8% brighter here.
    surface = UsdShade.Shader(st.GetPrimAtPath(f"{matte.GetPath()}/Surface"))
    surface.GetInput("specularColor").Set(Gf.Vec3f(0.0))
    sky = UsdLux.DomeLight.Define(st, "/World/Sky")
    sky.CreateIntensityAttr(env.sky_intensity)
    sky.CreateColorAttr(Gf.Vec3f(1.0))          # white, so the card stays grey
    sun = UsdLux.DistantLight.Define(st, "/World/Sun")
    sun.CreateIntensityAttr(env.sun_intensity)
    sun.CreateNormalizeAttr(True)
    sun.CreateAngleAttr(SUN_ANGLE_DEG)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(env.sun_elevation_deg - 90.0, 0.0, 0.0))
    cam = UsdGeom.Camera.Define(st, "/World/Cam")
    UsdGeom.Xformable(cam).AddTranslateOp().Set(Gf.Vec3d(0, 0, 3))
    cam.CreateFocalLengthAttr(50.0)
    cam.CreateHorizontalApertureAttr(20.0)
    cam.CreateVerticalApertureAttr(20.0)
    cam.CreateExposureAttr(exposure)
    bind_matte(st, str(matte.GetPath()), "/World")
    st.GetRootLayer().Save()


def _centre_mean(exr):
    """Mean of the centre 20% of the image's first channel, via Houdini's OpenImageIO."""
    code = ("import OpenImageIO as oiio, sys; b = oiio.ImageBuf(sys.argv[1]); w, h = b.spec().width, b.spec().height; "
            "s = oiio.ImageBufAlgo.computePixelStats(b, oiio.ROI(int(w*.4), int(w*.6), int(h*.4), int(h*.6), 0, 1, 0, 3)); "
            "print(s.avg[0])")
    out = subprocess.run([f"{BIN}/hython", "-c", code, str(exr)], check=True, capture_output=True, text=True)
    return float(out.stdout.strip().splitlines()[-1])


def test_grey_card_reads_grey_in_karma(tmp_path):
    env = plan_environment(LayoutParams(month=10, day=15, hour=15.0))   # pr_media's default light
    # The card is lit by the whole sky (white, so π·L) and the sun at its elevation: the metered light.
    white_sky_env_light = env.sun_intensity * math.sin(math.radians(env.sun_elevation_deg)) + math.pi * env.sky_intensity
    ev = math.log2(white_sky_env_light / 2.5)
    usd, exr = tmp_path / "card.usda", tmp_path / "card.exr"
    _card_scene(usd, env, karma_exposure(ev))
    run_husk(["-R", "BRAY_HdKarma", "-c", "/World/Cam", "--res", "64", "64", "-o", str(exr), str(usd)], timeout=300, check=True)
    assert abs(_centre_mean(exr) - GREY) < TOL
