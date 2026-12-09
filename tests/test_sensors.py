"""Lens models (sensors.py): one copy of each projection, used by coverage and the USD."""
import math

import numpy as np
import pytest
from pxr import Usd

from neighborhood.cameras import Camera, in_frame
from neighborhood.sensors import FISHEYE, PINHOLE, SENSORS, in_image, project, unproject
from neighborhood.usd_author import author_camera

LENSES = [k for k, s in SENSORS.items() if s.focal_length_mm is not None]


@pytest.mark.parametrize("key", LENSES)
def test_project_unproject_round_trip(key):
    s = SENSORS[key]
    f = s.focal_length_mm
    uv = np.random.default_rng(3).uniform((0, 0), s.resolution_px, (500, 2))
    d = unproject(s, f, uv)
    assert np.allclose(np.linalg.norm(d, axis=1), 1.0)
    back, front = project(s, f, d)
    assert front.all() and np.abs(back - uv).max() < 1e-6
    assert in_image(s, f, d).all()


def test_equidistant_fisheye_by_hand():
    """k = 0: pixel radius = f·θ, so 80° off-axis lands on a 160° lens's side edge, and its
    corners (~92°) are still imaged: a fisheye sees past its side."""
    from dataclasses import replace
    s = replace(SENSORS["isaac_sensing_sg8s_h120"], principal_px=None, sensor_mm=(5.6, 3.15), resolution_px=(1920, 1080),
                focal_length_mm=round(960 / math.radians(80) * 5.6 / 1920, 6))
    assert s.projection == FISHEYE and s.k == (0.0, 0.0, 0.0, 0.0)
    f = s.focal_length_mm
    fx = s.focal_px(f)[0]
    for deg in (10.0, 45.0, 80.0):
        t = math.radians(deg)
        uv, front = project(s, f, np.array([[math.sin(t), 0.0, -math.cos(t)]]))
        assert front[0] and uv[0, 0] == pytest.approx(960 + fx * t, abs=1e-6) and uv[0, 1] == pytest.approx(540)
    assert s.fov_deg(0.0) == pytest.approx((160.0, 90.0), abs=0.01)
    side = np.array([[math.sin(math.radians(81)), 0.0, -math.cos(math.radians(81))]])
    assert not in_image(s, f, side)[0]
    corner = unproject(s, f, np.array([[0.0, 0.0]]))[0]
    assert corner[2] > 0                                  # behind the lens plane


def test_isaac_fisheye_preset_is_its_asset():
    """The numbers sensor_asset_dump read from Isaac 6.0's SG8S H120YA: 4.01 mm on 8.064 mm
    at 3840 px (2.1 µm), principal point off-centre, about 115° across the width."""
    s = SENSORS["isaac_sensing_sg8s_h120"]
    lens = s.lens(s.focal_length_mm)
    assert lens["fx"] == pytest.approx(4.01 / 0.0021, rel=1e-4) and (lens["cx"], lens["cy"]) == (1919.109, 1087.727)
    assert 110 < s.fov_deg(0.0)[0] < 120 and s.isaac_asset.endswith("H120YA.usd")


def test_pinhole_in_frame_matches_the_lens_model():
    """The pinhole frame test in cameras.in_frame is the same as projecting through the preset."""
    s = SENSORS["8mp_2p8mm"]
    cam = Camera(0, "Drive", (0.0, 0.0, 3.0), (0.0, 5.0, 0.0), (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 3, 1),
                 s.focal_length_mm, s.sensor_mm, (), 0.0, 0.0, 0.0, sensor="8mp_2p8mm")
    pts = np.random.default_rng(5).uniform((-20, -20, -10), (20, 20, 2), (2000, 3))
    d = pts - np.array([0.0, 0.0, 3.0])
    assert (in_frame(cam, pts) == in_image(s, s.focal_length_mm, d)).all()


@pytest.mark.parametrize("key", LENSES)
def test_usd_lens_only_on_fisheye_presets(key):
    """Fisheye presets carry Isaac's OpenCV fisheye API with every attribute written (the
    schema's own defaults aren't zero); pinhole presets stay a plain camera."""
    s = SENSORS[key]
    st = Usd.Stage.CreateInMemory()
    cam = author_camera(st, "/World/C/Cam", [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 3, 1],
                        s.focal_length_mm, s.sensor_mm, s.lens(s.focal_length_mm)).GetPrim()
    names = [a.GetName() for a in cam.GetAuthoredAttributes() if a.GetName().startswith("omni:lensdistortion")]
    if s.projection == PINHOLE:
        assert not names and not cam.HasAuthoredMetadata("apiSchemas")
        return
    # authored list op: GetAppliedSchemas() lists only schemas registered here, and Isaac's aren't
    assert list(cam.GetMetadata("apiSchemas").GetAddedOrExplicitItems()) == ["OmniLensDistortionOpenCvFisheyeAPI"]
    assert cam.GetAttribute("omni:lensdistortion:model").Get() == "opencvFisheye"
    assert len(names) == 10 and cam.GetAttribute("omni:lensdistortion:opencvFisheye:k1").Get() == 0.0
    assert tuple(cam.GetAttribute("omni:lensdistortion:opencvFisheye:imageSize").Get()) == s.resolution_px
