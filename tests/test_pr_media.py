"""pr_media's wrapper stage: the oblique camera."""
import math
import shutil
import sys
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdLux

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pr_media  # noqa: E402


def _scene(d: Path) -> Path:
    st = Usd.Stage.CreateNew(str(d / "scene.usda"))
    UsdGeom.Xform.Define(st, "/World")
    UsdLux.DistantLight.Define(st, "/World/Environment/Sun")
    st.GetRootLayer().Save()
    return d


def _eye(tmp_path, **kw) -> Gf.Vec3d:
    wrapper, cam = pr_media._wrapper(_scene(tmp_path) / "scene.usda", "oblique", (10.0, 20.0), 100.0,
                                     pr_media.RES, **kw)
    try:
        st = Usd.Stage.Open(str(wrapper))      # held: a prim of a dropped stage is invalid
        return UsdGeom.Xformable(st.GetPrimAtPath(cam)).ComputeLocalToWorldTransform(0).ExtractTranslation()
    finally:
        shutil.rmtree(wrapper.parent, ignore_errors=True)


def test_the_default_oblique_view_is_unchanged(tmp_path):
    """0.75 w south of the centre, 0.5 w up: the view every earlier PR image used."""
    eye = _eye(tmp_path)
    assert Gf.IsClose(eye, Gf.Vec3d(10.0, 20.0 - 75.0, 50.0), 1e-6)


def test_a_lower_pitch_keeps_the_range_and_lowers_the_camera(tmp_path):
    eye = _eye(tmp_path, pitch=12.0)
    target = Gf.Vec3d(10.0, 25.0, 0.0)
    assert math.isclose((eye - target).GetLength(), pr_media.OBLIQUE_RANGE * 100.0, rel_tol=1e-9)
    assert math.isclose(math.degrees(math.asin(eye[2] / (eye - target).GetLength())), 12.0, abs_tol=1e-6)
