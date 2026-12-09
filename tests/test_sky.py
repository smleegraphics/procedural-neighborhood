"""The sky dome's image (sky.py) and its EXR file (exr.py)."""
import math

import numpy as np
import pytest

from neighborhood import exr, sky

W = 256                                       # a small image: the maths is the same at any width


def _upper(width=W):
    dirs, d_omega = sky.grid(width)
    return dirs[: width // 4], d_omega[: width // 4]


def _ground_lit(img, width=W):
    dirs, d_omega = _upper(width)
    lum = img[: width // 4] @ np.array([0.2126, 0.7152, 0.0722])
    return float(np.sum(lum * dirs[..., 2] * d_omega))


# --- EXR ---------------------------------------------------------------------------------

def test_exr_round_trips_at_half_precision_and_is_deterministic(tmp_path):
    rng = np.random.default_rng(1)
    img = rng.uniform(0, 50, (37, 64, 3))                 # height not a multiple of the 16-line chunk
    img[:3] = 0.25                                         # flat lines compress; noisy ones may be stored raw
    data = exr.encode_rgb(img)
    assert data[:4] == bytes((0x76, 0x2F, 0x31, 0x01))     # OpenEXR magic
    assert data == exr.encode_rgb(img.copy())
    (tmp_path / "x.exr").write_bytes(data)
    assert np.array_equal(exr.read_rgb(tmp_path / "x.exr"), img.astype(np.float16).astype(np.float32))


def test_exr_refuses_values_a_half_float_cannot_hold():
    with pytest.raises(ValueError):
        exr.encode_rgb(np.full((2, 4, 3), 1e6))
    with pytest.raises(ValueError):
        exr.encode_rgb(np.full((2, 4, 3), np.nan))


# --- the lat-long grid -------------------------------------------------------------------

def test_grid_covers_the_sphere_with_the_pole_up():
    dirs, d_omega = sky.grid(W)
    assert abs(float(np.sum(d_omega) * W) - 4 * math.pi) < 1e-3
    assert np.allclose(np.linalg.norm(dirs, axis=-1), 1.0)
    assert dirs[0, :, 2].min() > 0.99 and dirs[-1, :, 2].max() < -0.99      # top row: zenith, bottom: nadir


def test_grid_follows_usd_lat_long_turned_z_up():
    """USD: longitude 0 is the dome's local +Z, +90° its local +X, the left edge +180°. Turned
    +90° about X, local +Z is world south (−Y) and local +X world east."""
    dirs, _ = sky.grid(W)
    row = W // 4 - 1                                   # just above the horizon
    centre, quarter = dirs[row, W // 2], dirs[row, W // 4]   # longitude ~0 and ~+90°
    assert centre[1] < -0.99 and quarter[0] > 0.99
    assert dirs[row, 0][1] > 0.99                      # the left edge (longitude +180°) faces north


# --- the sky ----------------------------------------------------------------------------

@pytest.mark.parametrize("el, cloud", [(60, 0.0), (20, 0.0), (2, 0.0), (-3, 0.0), (-10, 0.0), (30, 0.5), (30, 1.0),
                                       (60, 0.3), (20, 0.7), (2, 0.3), (-3, 0.7), (-10, 0.3), (-30, 1.0)])
def test_image_lights_the_ground_like_a_white_dome_of_one(el, cloud):
    img = sky.sky_image(200.0, el, cloud, 0.3, width=W, seed=3)
    assert np.all(np.isfinite(img)) and img.min() >= 0
    assert abs(_ground_lit(img) - math.pi) < 1e-6 * math.pi


def test_lower_half_is_the_ground():
    img = sky.sky_image(200.0, 30.0, 0.0, 0.42, width=W)
    assert np.allclose(img[W // 4:], 0.42)


def _angle_to(dirs, az, el):
    return np.degrees(np.arccos(np.clip(dirs @ sky.sun_vector(az, el), -1, 1)))


def test_the_sky_is_brightest_around_the_sun():
    az, el = 215.0, 25.0
    img = sky.sky_image(az, el, 0.0, 0.0, width=W)
    dirs, _ = _upper()
    lum = img[: W // 4] @ np.array([0.2126, 0.7152, 0.0722])
    j, i = np.unravel_index(np.argmax(lum), lum.shape)
    assert _angle_to(dirs[j, i], az, el) < 5.0


def test_blue_overhead_at_noon_and_warm_by_the_low_sun():
    noon = sky.sky_image(180.0, 60.0, 0.0, 0.0, width=W)
    r, g, b = noon[0, 0]
    assert b > r                                        # zenith: blue
    az, el = 250.0, 1.0
    dusk = sky.sky_image(az, el, 0.0, 0.0, width=W)
    dirs, _ = _upper()
    near = _angle_to(dirs, az, el) < 10.0
    r, g, b = dusk[: W // 4][near].mean(axis=0)
    assert r > b                                        # around the setting sun: warm


def test_night_sky_is_blue_overhead_and_glows_warm_low_down():
    img = sky.sky_image(0.0, -20.0, 0.0, 0.0, width=W)
    top, low = img[0].mean(axis=0), img[W // 4 - 1].mean(axis=0)     # zenith row, the row at the horizon
    z = np.array(sky.SKY_NIGHT)
    assert top[2] > top[0] and abs(top[0] / top[2] - z[0] / z[2]) < 0.05    # nearly SKY_NIGHT's hue overhead
    assert low[0] > low[2]                                                 # warm skyglow at the horizon
    assert low @ np.array([0.2126, 0.7152, 0.0722]) > 3 * (top @ np.array([0.2126, 0.7152, 0.0722]))


def test_twilight_blends_smoothly_into_night():
    t = [sky.twilight(-e) for e in np.arange(0.0, 14.0, 0.5)]
    assert t[0] == 0.0 and t[-1] == 1.0 and all(b >= a for a, b in zip(t, t[1:]))
    assert sky.twilight(-6.0) == pytest.approx(0.5)                      # civil twilight's end: halfway


# --- clouds ------------------------------------------------------------------------------

def _clear_only(az, el, ground, width):
    """The sky without clouds, composed as before clouds existed (Preetham → night, no veil)."""
    dirs, d_omega = sky.grid(width)
    upper, up, dw = dirs[: width // 4], dirs[: width // 4, :, 2], d_omega[: width // 4]
    scaled = lambda rgb: rgb * (math.pi / sky._ground_lit(rgb, up, dw))   # noqa: E731
    clear = scaled(sky.preetham_rgb(upper, sky.sun_vector(az, max(0.0, el))))
    night = scaled(sky.night_rgb(upper))
    t = sky.twilight(el)
    lower = np.full((dirs.shape[0] - width // 4, width, 3), ground)
    return np.concatenate([(1 - t) * clear + t * night, lower], axis=0)


@pytest.mark.parametrize("el", [45, 3, -3, -30])
def test_no_cloud_cover_is_the_clear_sky_bit_for_bit_whatever_the_seed(el):
    ref = _clear_only(200.0, el, 0.3, W)
    for seed in (0, 1, 99):
        assert np.array_equal(sky.sky_image(200.0, el, 0.0, 0.3, width=W, seed=seed), ref)


def test_clouds_are_deterministic_by_seed():
    a = sky.sky_image(200.0, 30.0, 0.4, 0.3, width=W, seed=5)
    sky._cloud_noise.cache_clear()
    assert np.array_equal(a, sky.sky_image(200.0, 30.0, 0.4, 0.3, width=W, seed=5))
    assert not np.allclose(a, sky.sky_image(200.0, 30.0, 0.4, 0.3, width=W, seed=6))


def _coverage(cover, seed, width=512, min_el=15.0):
    """Fraction of the sky above min_el (by solid angle) behind cloud: opacity past ½. Below
    ~14° (at width 512) the pixels can't resolve a cloud and hold cloud_cover's opacity."""
    dirs, d_omega = _upper(width)
    opacity, _, _ = sky.clouds(dirs, d_omega, sky.sun_vector(200, 40), 40.0, cover, seed, width)
    w = np.broadcast_to(d_omega, opacity.shape) * (dirs[..., 2] > math.sin(math.radians(min_el)))
    return float(np.sum(w * (opacity > 0.5)) / np.sum(w))


@pytest.mark.parametrize("cover", [0.1, 0.3, 0.5, 0.7, 0.9])
def test_coverage_tracks_cloud_cover(cover):
    seeds = range(8)
    assert all(abs(_coverage(cover, s) - cover) < 0.04 for s in seeds)           # the resolved sky, by solid angle (gap fill: +0.03 at 0.9)
    overhead = [_coverage(cover, s, min_el=30.0) for s in seeds]                 # a few km of ceiling: varies by seed
    assert abs(float(np.mean(overhead)) - cover) < 0.1


def test_full_cover_is_a_grey_deck_like_the_overcast_sky():
    img = sky.sky_image(180.0, 40.0, 1.0, 0.0, width=W, seed=2)[: W // 4]
    lum = img @ np.array([0.2126, 0.7152, 0.0722])
    assert np.allclose(img[..., 0], img[..., 2]) and np.allclose(img[..., 0], img[..., 1])   # neutral: no sunlit sides
    zenith, horizon = lum[:4].mean(), lum[-4:].mean()
    assert abs(zenith / horizon - 3.0) < 0.3     # CIE overcast: (1 + 2cosθ)/3, 3:1 zenith to horizon, give or take texture
    assert lum[:W // 8].std() / lum[:W // 8].mean() < 0.15              # near-uniform: some texture, no gaps


def _cloud_mean(img, cover, seed, el, width=W):
    dirs, d_omega = _upper(width)
    opacity, fade, _ = sky.clouds(dirs, d_omega, sky.sun_vector(250, el), el, cover, seed, width)
    return img[: width // 4][(opacity * fade) > 0.6].mean(axis=0)


def test_clouds_are_white_by_day_and_warm_at_dusk():
    day = _cloud_mean(sky.sky_image(250.0, 40.0, 0.4, 0.0, width=W, seed=4), 0.4, 4, 40.0)
    dusk = _cloud_mean(sky.sky_image(250.0, -1.0, 0.4, 0.0, width=W, seed=4), 0.4, 4, -1.0)
    assert day[2] / day[0] > 0.9                                         # white-grey, not tinted
    assert dusk[0] / dusk[2] > 1.15 and dusk[0] / dusk[2] > day[0] / day[2]


def test_clouds_by_the_sun_outshine_those_away_from_it():
    az, el, seed = 200.0, 25.0, 4
    img = sky.sky_image(az, el, 0.5, 0.0, width=W, seed=seed)[: W // 4]
    dirs, d_omega = _upper()
    opacity, fade, _ = sky.clouds(dirs, d_omega, sky.sun_vector(az, el), el, 0.5, seed, W)
    cloud = (opacity * fade > 0.6) & (dirs[..., 2] > math.sin(math.radians(15)))
    lum = img @ np.array([0.2126, 0.7152, 0.0722])
    angle = _angle_to(dirs, az, el)
    assert lum[cloud & (angle < 40)].mean() > 1.3 * lum[cloud & (angle > 120)].mean()


def test_night_clouds_are_faint_and_clean():
    img = sky.sky_image(0.0, -30.0, 0.5, 0.0, width=W, seed=1)[: W // 4]
    assert np.all(np.isfinite(img)) and img.min() >= 0
    luma = np.array([0.2126, 0.7152, 0.0722])
    ratio = (img @ luma) / (sky.sky_image(0.0, -30.0, 0.0, 0.0, width=W)[: W // 4] @ luma)
    assert 0.75 < ratio.min() and ratio.max() < 1.3                     # barely visible against the clear night sky
    assert np.array_equal(sky.sky_image(0.0, -30.0, 0.5, 0.0, width=W, seed=1)[: W // 4], img)   # no sun term at all


def test_clouds_dont_change_the_lights_level():
    """Clouds move light around the dome, not its total: the environment's numbers (sky and
    sun intensity, exposure) don't depend on the cloud pattern's seed."""
    from neighborhood.environment import plan_environment
    from neighborhood.params import LayoutParams
    a, b = (plan_environment(LayoutParams(seed=s, hour=15.0, cloud_cover=0.4)) for s in (1, 2))
    assert (a.sky_intensity, a.sun_intensity, a.exposure_ev100) == (b.sky_intensity, b.sun_intensity, b.exposure_ev100)


def test_dome_with_clouds_is_fast_enough_to_refresh_live():
    import time
    sky.sky_image(200.0, 30.0, 0.5, 0.3, seed=8)                         # warm the grid and lattice caches
    t = time.process_time()                                              # CPU time: the shared machine's load aside
    exr.encode_rgb(sky.sky_image(200.0, 30.0, 0.5, 0.3, seed=8))
    assert time.process_time() - t < 1.0                                 # the brief: under 1 s an image (Dec 7: ≤ 0.65 s)


def test_clear_sky_illuminance_is_daylight_and_rises_with_the_sun():
    lux = [sky.clear_sky_illuminance(el, width=W) for el in (0, 10, 30, 60)]
    assert lux == sorted(lux)
    assert lux[0] > 0


@pytest.mark.xfail(strict=True, reason="Preetham's light level is too bright (docs/HURDLES.md, option a, Dec 6)")
def test_clear_sky_illuminance_is_measured_daylight():
    assert 5_000 < sky.clear_sky_illuminance(60, width=W) < 30_000   # clear-sky diffuse light, high sun: about 10–20 klux


def test_cached_file_is_named_by_its_content(tmp_path):
    img = sky.sky_image(180.0, 30.0, 0.2, 0.3, width=64)
    a = sky.write_cached(img, tmp_path)
    b = sky.write_cached(img.copy(), tmp_path)
    c = sky.write_cached(sky.sky_image(180.0, 31.0, 0.2, 0.3, width=64), tmp_path)
    assert a == b != c and a.read_bytes() == exr.encode_rgb(img)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted({a.name, c.name})   # no temp files left
