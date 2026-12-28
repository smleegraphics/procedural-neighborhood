"""The viewport preview's light levels, rendered in Houdini GL: an 18% grey card reads 0.18.

Houdini GL doesn't draw every USD light type at its physical level (environment.GL_DISTANT_STOPS,
GL_DOME_STOPS, measured on Houdini 20.5.684). These tests render with the OpenGL ROP, so they
fail if a Houdini update shifts GL's scale:
- each light type alone on a grey plane: GL / physical within 10% of the recorded constant;
- the scene's own sun and sky over the grey card, at the preview's per-light exposures and
  under the preview's y-up rotation (the export HDA's preview_yup: rx -90 on /World), in HQ
  lighting: the card reads 0.18 within 10%, as it does in Karma (test_light_karma.py).
"""
import json
import math
import textwrap

import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from houdini_run import HAVE_HYTHON, run_hython
from neighborhood.environment import (GL_DISTANT_STOPS, GL_DOME_STOPS, METER_CONSTANT, SUN_ANGLE_DEG,
                                      gl_preview_exposure, plan_environment)
from neighborhood.params import LayoutParams

pytestmark = [pytest.mark.houdini, pytest.mark.skipif(not HAVE_HYTHON, reason="Houdini (hython) not installed")]
GREY = 0.18
TOL = 0.10      # relative: GL has no sampling noise; the margin is for its shading model vs Karma's

# Render each stage with the OpenGL ROP and print {name: centre mean of the red channel}.
RENDER = textwrap.dedent("""
    import json, sys, hou, OpenImageIO as oiio
    out, hq, names = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    rop = hou.node("/out").createNode("opengl")
    rop.parm("opsource").set("lop")
    rop.parm("tres").set(1); rop.parm("res1").set(64); rop.parm("res2").set(64)
    rop.parm("cameraprim").set("/World/Cam")
    rop.parm("hqlighting").set(hq)
    means = {}
    for name in names:
        lop = hou.node("/stage").createNode("sublayer")
        lop.parm("filepath1").set(f"{out}/{name}.usda")
        rop.parm("loppath").set(lop.path())
        rop.parm("picture").set(f"{out}/{name}.exr")
        rop.render(verbose=False)
        b = oiio.ImageBuf(f"{out}/{name}.exr"); w, h = b.spec().width, b.spec().height
        s = oiio.ImageBufAlgo.computePixelStats(b, oiio.ROI(int(w*.4), int(w*.6), int(h*.4), int(h*.6), 0, 1, 0, 3))
        means[name] = s.avg[0]
    print("MEANS", json.dumps(means))
""")


def _render(folder, names, hq=True):
    script = folder / "render_gl.py"
    script.write_text(RENDER)
    run = run_hython([str(script), str(folder), str(int(hq)), *names])
    assert run.returncode == 0, run.stderr[-2000:]
    return json.loads(next(l for l in run.stdout.splitlines() if l.startswith("MEANS "))[6:])


def _stage(path, yup_rotation: bool):
    """A grey plane (UsdPreviewSurface, roughness 1, no specular) facing a camera 3 m above it,
    Z-up as the export writes it; with `yup_rotation`, /World turned rx -90 as preview_yup does."""
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    world = UsdGeom.Xform.Define(st, "/World")
    if yup_rotation:
        world.AddRotateXOp().Set(-90.0)
    card = UsdGeom.Mesh.Define(st, "/World/Card")
    card.CreatePointsAttr([(-50, -50, 0), (50, -50, 0), (50, 50, 0), (-50, 50, 0)])
    card.CreateFaceVertexCountsAttr([4])
    card.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    card.CreateExtentAttr([(-50, -50, 0), (50, 50, 0)])
    mat = UsdShade.Material.Define(st, "/World/Looks/Grey")
    sh = UsdShade.Shader.Define(st, "/World/Looks/Grey/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(GREY))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    sh.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    sh.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(card.GetPrim()).Bind(mat)
    cam = UsdGeom.Camera.Define(st, "/World/Cam")
    UsdGeom.Xformable(cam).AddTranslateOp().Set(Gf.Vec3d(0, 0, 3))
    cam.CreateFocalLengthAttr(50.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 1000))
    return st


def _sun(st, intensity, exposure, elevation_deg=90.0):
    sun = UsdLux.DistantLight.Define(st, "/World/Sun")
    sun.CreateIntensityAttr(intensity)
    sun.CreateExposureAttr(exposure)
    sun.CreateNormalizeAttr(True)
    sun.CreateAngleAttr(SUN_ANGLE_DEG)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(elevation_deg - 90.0, 0.0, 0.0))


def _sky(st, intensity, exposure):
    sky = UsdLux.DomeLight.Define(st, "/World/Sky")
    sky.CreateIntensityAttr(intensity)
    sky.CreateExposureAttr(exposure)
    sky.CreateColorAttr(Gf.Vec3f(1.0))          # white, so the card stays grey


def test_gl_light_scale_per_type_matches_the_recorded_calibration(tmp_path):
    """One light at intensity 1, exposure 0, no rotation: GL's level over the physical one
    (distant straight down: albedo/π; dome: albedo) is the recorded constant's, within 10%."""
    st = _stage(tmp_path / "distant.usda", yup_rotation=False)
    _sun(st, 1.0, 0.0)
    st.GetRootLayer().Save()
    st = _stage(tmp_path / "dome.usda", yup_rotation=False)
    _sky(st, 1.0, 0.0)
    st.GetRootLayer().Save()
    got = _render(tmp_path, ["distant", "dome"])
    for name, physical, stops in (("distant", GREY / math.pi, GL_DISTANT_STOPS), ("dome", GREY, GL_DOME_STOPS)):
        ratio = got[name] / physical * 2 ** stops        # 1.0 when the constant still holds
        assert abs(ratio - 1.0) < TOL, f"{name}: GL {got[name]:.4f}, physical {physical:.4f}, ratio after calibration {ratio:.3f}"


def test_grey_card_reads_grey_in_the_gl_preview(tmp_path):
    """The scene's sun and sky (pr_media's default light, as test_light_karma) at the preview's
    per-light exposures, through the preview's y-up rotation, in HQ lighting."""
    env = plan_environment(LayoutParams(month=10, day=15, hour=15.0))
    metered = env.sun_intensity * math.sin(math.radians(env.sun_elevation_deg)) + math.pi * env.sky_intensity
    ev = math.log2(metered / METER_CONSTANT)
    st = _stage(tmp_path / "card.usda", yup_rotation=True)
    _sun(st, env.sun_intensity, gl_preview_exposure(ev, "distant"), env.sun_elevation_deg)
    _sky(st, env.sky_intensity, gl_preview_exposure(ev, "dome"))
    st.GetRootLayer().Save()
    card = _render(tmp_path, ["card"])["card"]
    assert abs(card / GREY - 1.0) < TOL, f"card reads {card:.4f}, want {GREY} ± {TOL:.0%}"
