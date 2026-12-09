"""Environment: the sun's position at Bryn Mawr, the lights that follow it, and cloud cover."""
import datetime
import math

import numpy as np
import pytest

from neighborhood.environment import (HAZE_LUMINANCE, SUN_ANGLE_CLOUDY_DEG, SUN_ANGLE_DEG, SUN_INTENSITY, TIMEZONE, camera_shutter,
                                     check_environment, cloudy_light, karma_exposure, luminance, plan_environment,
                                     rotate_xyz, sun_position)
from neighborhood.params import LayoutParams

LAT = 40.0218


def _noon(month, day):
    """Highest sun of the day, searched minute by minute around midday."""
    return max((sun_position(datetime.datetime(2026, month, day, h, m, tzinfo=TIMEZONE)) for h in range(11, 15)
                for m in range(60)), key=lambda s: s[1])


@pytest.mark.parametrize("month, day, declination", [(6, 21, 23.44), (12, 21, -23.44)])
def test_solstice_noon_matches_the_textbook(month, day, declination):
    az, el = _noon(month, day)
    assert abs(el - (90 - LAT + declination)) < 0.1
    assert abs(az - 180) < 1.0


def test_equinox_sun_rises_in_the_east_and_daylight_saving_is_applied():
    az, el = sun_position(datetime.datetime(2026, 3, 20, 7, 5, tzinfo=TIMEZONE))   # sunrise ~7:05 EDT
    assert abs(az - 90) < 1.5 and abs(el) < 1.5
    summer = plan_environment(LayoutParams(month=7, day=1, hour=12.0))
    assert summer.local_time.endswith("-04:00")
    assert plan_environment(LayoutParams(month=1, day=1, hour=12.0)).local_time.endswith("-05:00")


@pytest.mark.parametrize("hour", [7.5, 9.0, 12.0, 15.0, 17.5])
def test_sun_light_shines_away_from_the_sun(hour):
    env = plan_environment(LayoutParams(hour=hour))
    assert env.sun_elevation_deg > 0 and check_environment(env) == []
    axis = rotate_xyz((0, 0, 1), *env.sun_rotate_xyz_deg)
    assert math.dist(axis, env.sun_direction) < 1e-6


def test_no_sun_light_at_night_and_the_sky_darkens():
    night, noon = plan_environment(LayoutParams(hour=23.0)), plan_environment(LayoutParams(hour=12.0))
    assert night.sun_rotate_xyz_deg is None and night.sun_intensity == 0
    assert night.sky_intensity < noon.sky_intensity
    assert night.sky_color[2] > night.sky_color[0] and noon.sky_color[2] > noon.sky_color[0]   # blue, night and day


def test_check_catches_a_misaimed_sun():
    env = plan_environment(LayoutParams(hour=12.0))
    rx, ry, rz = env.sun_rotate_xyz_deg
    bad = env.__class__(**{**env.__dict__, "sun_rotate_xyz_deg": (rx, ry, rz + 20)})
    assert any("away from the sun" in m for m in check_environment(bad))


def test_invalid_date_is_rejected():
    with pytest.raises(ValueError):
        LayoutParams(month=2, day=30)


# --- real-world light units and exposure (docs/HURDLES.md: the 15,000x sun) --------------

def test_lights_are_in_real_world_units():
    noon = plan_environment(LayoutParams(month=6, day=21, hour=13.0))
    assert 90_000 < noon.sun_intensity <= 100_000                  # lux, high sun


@pytest.mark.xfail(strict=True, reason="Preetham's light level is too bright (docs/HURDLES.md, option a, Dec 6)")
def test_sky_level_is_measured_daylight():
    noon, overcast = _with(cloud_cover=0.0), _with(cloud_cover=1.0)
    assert 5_000 < math.pi * noon.sky_intensity < 25_000           # clear-sky light on the ground, lux
    assert 14 < noon.exposure_ev100 < 15.5                          # the "sunny 16" rule: EV 15 at ISO 100
    assert overcast.sky_intensity > noon.sky_intensity             # overcast skies are brighter than clear ones


@pytest.mark.parametrize("hour", [8.0, 12.0, 15.0, 17.5])
def test_metered_grey_reads_grey(hour):
    """An 18% grey on the ground reads 0.18 at the Karma exposure for the metered EV."""
    env = plan_environment(LayoutParams(hour=hour))
    grey = 0.18 * env.ground_illuminance / math.pi * 2 ** karma_exposure(env.exposure_ev100)
    assert abs(grey - 0.18) < 1e-9


def test_shutter_matches_the_exposure():
    assert abs(math.log2(5.0 ** 2 / camera_shutter(14.0, 5.0)) - 14.0) < 1e-9


# --- cloud cover (Kasten & Czeplak 1980, anchored to the clear model) -------------------------

def _with(**kw):
    return plan_environment(LayoutParams(**{"month": 6, "day": 21, "hour": 13.0, **kw}))


def test_clear_sky_keeps_the_v0_sun():
    env = _with(cloud_cover=0.0)
    assert env.sun_intensity == round(SUN_INTENSITY * math.sin(math.radians(env.sun_elevation_deg)) ** 0.5, 1)
    assert env.sun_angle_deg == SUN_ANGLE_DEG


@pytest.mark.parametrize("c", [0.0, 0.3, 0.6, 0.9, 1.0])
def test_clouds_take_the_fitted_share_of_the_light(c):
    sun, sky = cloudy_light(80_000.0, 15_000.0, c)
    assert abs((sun + sky) - 95_000.0 * (1 - 0.75 * c ** 3.4)) < 1e-6
    assert abs(sky / (sun + sky) - (15 / 95 + (1 - 15 / 95) * c ** 2)) < 1e-9


def test_more_cloud_dims_the_sun_and_softens_its_shadows():
    envs = [_with(cloud_cover=c) for c in (0.0, 0.25, 0.5, 0.75, 0.95)]
    assert [e.sun_intensity for e in envs] == sorted((e.sun_intensity for e in envs), reverse=True)
    assert [e.sun_angle_deg for e in envs] == sorted(e.sun_angle_deg for e in envs)
    assert all(check_environment(e) == [] for e in envs)
    assert all(e.sun_rotate_xyz_deg is not None for e in envs)


def test_overcast_has_no_sun_a_quarter_of_the_light_and_a_grey_sky():
    clear, overcast = _with(cloud_cover=0.0), _with(cloud_cover=1.0)
    assert overcast.sun_rotate_xyz_deg is None and overcast.sun_intensity == 0
    assert overcast.sun_angle_deg == SUN_ANGLE_CLOUDY_DEG and check_environment(overcast) == []
    assert abs(overcast.ground_illuminance / clear.ground_illuminance - 0.25) < 0.01
    assert abs(math.pi * overcast.sky_intensity - overcast.ground_illuminance) < 1     # the light all comes from the sky
    assert max(overcast.sky_color) - min(overcast.sky_color) < 1e-3


def test_cloud_cover_is_bounded():
    with pytest.raises(ValueError):
        LayoutParams(cloud_cover=1.5)


def test_dome_and_exposure_agree_with_the_sky_image():
    """The dome's image lights the ground like a white dome of 1, so the sky's lux is
    π × intensity: what ground_illuminance (and the exposure) counts."""
    env = _with(cloud_cover=0.4)
    img = env.sky_image()
    from neighborhood import sky
    dirs, d_omega = sky.grid()
    q = sky.WIDTH // 4
    lit = float(np.sum((img[:q] @ np.array([0.2126, 0.7152, 0.0722])) * dirs[:q, :, 2] * d_omega[:q]))
    assert abs(lit - math.pi) < 1e-6
    sun = env.sun_intensity * luminance(env.sun_color) * math.sin(math.radians(env.sun_elevation_deg))
    assert abs(env.ground_illuminance - (sun + math.pi * env.sky_intensity)) < 1e-6


def test_haze_follows_the_horizon_at_a_fixed_brightness():
    noon, dusk = plan_environment(LayoutParams(hour=12.5)), plan_environment(LayoutParams(hour=18.2))
    overcast = plan_environment(LayoutParams(hour=12.5, cloud_cover=1.0))
    for env in (noon, dusk, overcast):
        assert abs(luminance(env.haze_color) - HAZE_LUMINANCE) < 1e-3
    night = plan_environment(LayoutParams(hour=22.0))
    sunset = plan_environment(LayoutParams(hour=18.2))           # Oct 15: the sun 1.2° up
    assert max(night.haze_color) <= 1.0                           # a surface colour
    assert abs(luminance(night.haze_color) - HAZE_LUMINANCE) < 1e-3
    assert math.dist(night.haze_color, sunset.haze_color) > 0.05  # night's own horizon (skyglow), not sunset's hue
    assert dusk.haze_color[0] / dusk.haze_color[2] > noon.haze_color[0] / noon.haze_color[2]   # warmer at dusk
    assert max(overcast.haze_color) - min(overcast.haze_color) < 1e-3                         # grey under cloud


@pytest.mark.parametrize("seed", [7, 1, 42])
def test_sky_backdrop_is_a_display_colour_and_blue_by_day(seed):
    """The backdrop pr_media paints behind renders: every channel in [0, 1] (the light colour,
    sky_color, isn't), blue-dominant under a clear afternoon sky."""
    env = plan_environment(LayoutParams(seed=seed))
    r, g, b = env.sky_display
    assert all(0.0 <= c <= 1.0 for c in (r, g, b))
    assert b > g > r
    assert max(env.sky_color) > 1.0                     # the case that overflowed: the light's colour


def test_sky_backdrop_stays_in_range_when_the_sky_outshines_the_meter():
    """Where nearly all the metered light is sky (full overcast; after sunset, when the render
    still meters for the ground) the dome alone reads past white: the colour is scaled down
    whole, so it stays in range and keeps its hue."""
    grey = plan_environment(LayoutParams(cloud_cover=1.0)).sky_display
    assert all(0.0 <= c <= 1.0 for c in grey) and max(grey) == pytest.approx(1.0, abs=1e-3)
    night = plan_environment(LayoutParams(hour=22.0)).sky_display
    assert all(0.0 <= c <= 0.1 for c in night) and max(night) > 0   # night (v2): a dark sky under the low-light exposure
