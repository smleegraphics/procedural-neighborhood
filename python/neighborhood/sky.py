"""The sky dome's image: a physical clear sky, greyed towards an overcast one by cloud cover.

Why an image: Isaac Sim lights the scene from a plain USD DomeLight and its texture; it doesn't
evaluate Karma's built-in sky (a render-time Hosek–Wilkie shader with no bake option in
Houdini 20.5: docs/RESEARCH.md). So the sky is computed here, in numpy, the same in Houdini
and headless, and saved as a lat-long EXR (exr.py).

Models (docs/RESEARCH.md):
- Clear sky: Preetham, Shirley & Smits 1999, "A Practical Analytic Model for Daylight"
  (SIGGRAPH '99), luminance and chromaticity from Perez et al.'s five-parameter
  distribution, with the paper's turbidity fits and absolute zenith luminance (kcd/m²).
  Valid for the sun above the horizon: below it the shape stays at the horizon sun's and
  fades, through civil and nautical twilight (night by 12° below), into the night sky.
- Night sky: a suburb's sky, lit mostly by its own light pollution: a dark blue overhead and a
  faint warm glow towards the horizon (skyglow from the town's lamps, strongest low down; no
  stars or moon disc). Shape only: its level is environment.py's.
- Overcast sky: the CIE standard overcast sky (Moon & Spencer 1942), L(θ) ∝ (1 + 2 cos θ)/3,
  neutral in colour.
- Clouds (clouds()): a seeded fBm layer on a flat ceiling CLOUD_BASE_M up, cut so that
  cloud_cover of the sky is behind cloud, shaded cheaply (grey undersides, a sun-ward
  self-shadow lookup, Henyey–Greenstein silver edges, sun colour from Rayleigh and aerosol
  extinction along the air mass). Not a volumetric solver. Limits: the clouds are static,
  and their shadows aren't on the ground: the scene's light dims uniformly with cover
  (environment.cloudy_light), wherever the clouds are.

Units: the image holds radiance relative to the dome's intensity. Each image is scaled so
that, as a dome, it lights flat ground exactly like a uniform white dome of 1 (∫ Y cos θ dω
over the upper half = π). The dome's intensity is then the sky's equivalent uniform
luminance in nits (environment.py), and its illuminance on the ground is π × intensity,
whatever the sky's shape or colour, which is what the exposure meter uses.

Orientation: USD's lat-long convention puts the dome's pole on its local +Y, longitude 0
at local +Z and longitude +90° at local +X (UsdLux DomeLight doc). The dome is rotated
DOME_ROTATE_XYZ_DEG (+90° about X) so its pole is the world's +Z: local (x, y, z) becomes
world (x, −z, y), east, north, up. The pixels are computed for that frame. Unverified in
Isaac Sim (probe pending, docs/HURDLES.md).
"""
from __future__ import annotations

import functools
import hashlib
import math
import os
from pathlib import Path

import numpy as np

from . import exr, rng
from .params import LayoutParams

WIDTH = 2048                         # lat-long image width; height is half (0.18° a pixel; 1024 blurred the clouds)
DOME_ROTATE_XYZ_DEG = (90.0, 0.0, 0.0)
TURBIDITY = 3.0                      # a clear temperate-climate day (Preetham 1999 §3; 2 = arctic-clear, 10 = hazy)
GROUND_ALBEDO = 0.2                  # the usual reflectance for mixed ground (grass, roads): the dome's lower half
NIGHT_DEG = 12.0                     # sun this far below the horizon (end of nautical twilight): the sky is night's
SKY_NIGHT = (0.02, 0.03, 0.08)       # the night sky overhead, linear Rec.709 (environment v0's value)
# Skyglow towards the horizon: suburban light pollution scattered low in the sky, mixed LED and
# sodium lamps (warm grey-orange). Relative to the zenith colour's luminance: at the horizon the
# glow is GLOW_HORIZON times the zenith's, fading over GLOW_WIDTH_DEG of elevation (skyglow
# measurements put a suburban horizon several times brighter than its zenith; by eye in Karma).
GLOW_COLOR = (1.0, 0.72, 0.48)
GLOW_HORIZON = 5.0
GLOW_WIDTH_DEG = 12.0
HORIZON_BAND_DEG = 5.0               # the band above the horizon whose colour distance haze takes
INTEGRAL_WIDTH = 1024                # width for the sky's averages (clear_sky_illuminance, sky_colors): they don't need the dome's detail

# Clouds (docs/RESEARCH.md, "Visible clouds"): a seeded fBm layer on a flat ceiling, shaded cheaply.
CLOUD_BASE_M = 1800.0                # cloud ceiling: fair-weather cumulus bases over the eastern US, ~1–2 km
CLOUD_WAVELENGTH_M = 1600.0          # largest noise octave: cumulus spacing (~1–2 km); each octave halves it
CLOUD_OCTAVES = 6                    # down to 50 m, ~4 pixels' footprint overhead at width 2048
CLOUD_LIGHT_OCTAVES = 3              # octaves of the second, sun-ward lookup (self-shadow): the big shapes
CLOUD_EDGE = 0.04                    # half-width of the soft edge, in field units (the field's std is ~0.1)
CLOUD_THICK = 0.25                   # field above the edge at which a cloud reads fully thick
AEROSOL_SCALE_M = 1200.0             # haze thins with height as exp(-z / this): typically 1–2 km (OPAC, Hess et al. 1998)
_HAZE_DEFAULT = LayoutParams.__dataclass_fields__["haze_distance"].default
CLOUD_SHADOW_M = 300.0               # how far towards the sun the self-shadow lookup steps
CLOUD_SUN_DEPTH = 2.5                # optical depth to the sun through a fully thick cloud at that step
CLOUD_SUN = 2.0                      # a sunlit cloud side's luminance over the sky's mean (a rough estimate, picked by eye)
CLOUD_HG_G = 0.6                     # forward scattering of cloud droplets (Henyey–Greenstein g)
CLOUD_UNDERSIDE = 0.35               # how much darker a thick underside is than a thin one
CLOUD_LIT_THICK = 0.5                # a thick cloud's sunlit side against a thin one's (light used up inside)
CLOUD_SILVER = 0.25                  # weight of the forward-scattered glow on thin edges
CLOUD_GAP_MAX = 0.5                  # most opacity the thin cloud filling the gaps reaches (at cover 1)
CLOUD_NIGHT = 0.85                   # a cloud at night against the night sky (no sun on it)
_LATTICE = 256                       # value-noise lattice, tiled (a power of two)
_QUANTILE_STEP = 4                   # the coverage cut is found on every 4th row and column
# Vertical optical depths at the sRGB primaries' wavelengths (~610, 550, 465 nm): Rayleigh
# 0.008735 λ^-4.08 (Leckner 1978) plus a clear-day aerosol 0.1 (λ/0.55)^-1.3 (Ångström).
_TAU = np.array([0.0656 + 0.0874, 0.1001 + 0.1000, 0.1990 + 0.1242])

# Linear Rec.709 / sRGB primaries, D65 white (IEC 61966-2-1).
_XYZ_TO_RGB = np.array([[3.2406, -1.5372, -0.4986],
                        [-0.9689, 1.8758, 0.0415],
                        [0.0557, -0.2040, 1.0570]])
_LUMA = np.array([0.2126, 0.7152, 0.0722])


@functools.lru_cache(maxsize=2)
def grid(width: int = WIDTH) -> tuple[np.ndarray, np.ndarray]:
    """World directions (east, north, up) of each pixel's centre, shape (h, w, 3), and each
    pixel's solid angle (h, 1), for the dome rotated by DOME_ROTATE_XYZ_DEG. Cached, read-only."""
    height = width // 2
    lon = math.pi - 2 * math.pi * (np.arange(width) + 0.5) / width        # +π at the left edge
    lat = math.pi / 2 - math.pi * (np.arange(height) + 0.5) / height      # +π/2 at the top
    lon, lat = np.meshgrid(lon, lat)
    local = np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], axis=-1)
    world = np.stack([local[..., 0], -local[..., 2], local[..., 1]], axis=-1)
    d_omega = (2 * math.pi / width) * (math.pi / height) * np.cos(lat[:, :1])
    world.flags.writeable = d_omega.flags.writeable = False
    return world, d_omega


def sun_vector(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    return np.array([math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), math.sin(el)])


def _perez(cos_t, gamma, cos_g, c):
    a, b, cc, d, e = c
    return (1 + a * np.exp(b / cos_t)) * (1 + cc * np.exp(d * gamma) + e * cos_g ** 2)


def _coefficients(t: float):
    """Perez coefficients (A..E) for Y, x and y as functions of turbidity (Preetham 1999, App. A.2)."""
    y = (0.1787 * t - 1.4630, -0.3554 * t + 0.4275, -0.0227 * t + 5.3251, 0.1206 * t - 2.5771, -0.0670 * t + 0.3703)
    x = (-0.0193 * t - 0.2592, -0.0665 * t + 0.0008, -0.0004 * t + 0.2125, -0.0641 * t - 0.8989, -0.0033 * t + 0.0452)
    yy = (-0.0167 * t - 0.2608, -0.0950 * t + 0.0092, -0.0079 * t + 0.2102, -0.0441 * t - 1.6537, -0.0109 * t + 0.0529)
    return y, x, yy


def _zenith(theta_s: float, t: float) -> tuple[float, float, float]:
    """Zenith luminance (kcd/m²) and chromaticity x, y for a sun at zenith angle theta_s (Preetham 1999, App. A.2)."""
    chi = (4 / 9 - t / 120) * (math.pi - 2 * theta_s)
    lum = (4.0453 * t - 4.9710) * math.tan(chi) - 0.2155 * t + 2.4192
    tt = np.array([t * t, t, 1.0])
    th = np.array([theta_s ** 3, theta_s ** 2, theta_s, 1.0])
    mx = np.array([[0.0017, -0.0037, 0.0021, 0.0000], [-0.0290, 0.0638, -0.0320, 0.0039], [0.1169, -0.2120, 0.0605, 0.2589]])
    my = np.array([[0.0028, -0.0061, 0.0032, 0.0000], [-0.0421, 0.0897, -0.0415, 0.0052], [0.1535, -0.2676, 0.0667, 0.2669]])
    return lum, float(tt @ mx @ th), float(tt @ my @ th)


def preetham_rgb(dirs: np.ndarray, sun: np.ndarray, turbidity: float = TURBIDITY) -> np.ndarray:
    """Clear-sky radiance (linear Rec.709, luminance in kcd/m²) for directions above the
    horizon (dirs[..., 2] > 0) and a sun at or above it."""
    theta_s = math.acos(max(-1.0, min(1.0, float(sun[2]))))
    cos_t = dirs[..., 2]
    cos_g = np.clip(dirs @ sun, -1.0, 1.0)
    gamma = np.arccos(cos_g)
    cy, cx, cyy = _coefficients(turbidity)
    zl, zx, zy = _zenith(theta_s, turbidity)

    def value(zenith, c):      # zenith value × F(θ, γ) / F(0, θs): the zenith itself is θ = 0, γ = θs
        return zenith * _perez(cos_t, gamma, cos_g, c) / _perez(1.0, theta_s, math.cos(theta_s), c)

    lum, x, y = value(zl, cy), value(zx, cx), value(zy, cyy)
    xyz = np.stack([x / y * lum, lum, (1 - x - y) / y * lum], axis=-1)
    return np.clip(xyz @ _XYZ_TO_RGB.T, 0.0, None)


def _ground_lit(rgb: np.ndarray, up: np.ndarray, d_omega: np.ndarray) -> float:
    """∫ Y cos θ dω over the pixels given (the illuminance they put on flat ground, in the image's units)."""
    return float(np.sum((rgb @ _LUMA) * up * d_omega))


def clear_sky_illuminance(sun_elevation_deg: float, turbidity: float = TURBIDITY, width: int = INTEGRAL_WIDTH) -> float:
    """Lux on flat ground from the clear sky alone (no sun) for a sun at this elevation,
    clamped to the horizon: Preetham's sky integrated over the upper half."""
    dirs, d_omega = grid(width)
    upper = dirs[: width // 4]
    rgb = preetham_rgb(upper, sun_vector(0.0, max(0.0, sun_elevation_deg)), turbidity)
    return 1000.0 * _ground_lit(rgb, upper[..., 2], d_omega[: width // 4])


def twilight(sun_elevation_deg: float) -> float:
    """How far the sky's colour has gone from the horizon sun's towards night's: 0 with the sun
    up, 1 once nautical twilight is over (NIGHT_DEG below), smooth (no kink) at both ends."""
    t = min(1.0, max(0.0, -sun_elevation_deg / NIGHT_DEG))
    return t * t * (3 - 2 * t)


def night_rgb(dirs: np.ndarray) -> np.ndarray:
    """The night sky's shape (relative radiance, linear Rec.709) for directions above the
    horizon: SKY_NIGHT overhead plus the warm skyglow low down (module doc)."""
    el = np.degrees(np.arcsin(np.clip(dirs[..., 2], 0.0, 1.0)))[..., None]
    zenith = np.array(SKY_NIGHT)
    glow = np.array(GLOW_COLOR) / float(np.array(GLOW_COLOR) @ _LUMA) * float(zenith @ _LUMA)
    return zenith + GLOW_HORIZON * glow * np.exp(-el / GLOW_WIDTH_DEG)


def sky_image(sun_azimuth_deg: float, sun_elevation_deg: float, cloud_cover: float, ground: float,
              turbidity: float = TURBIDITY, width: int = WIDTH, seed: int = 0,
              haze_distance: float = _HAZE_DEFAULT) -> np.ndarray:
    """(width/2, width, 3) lat-long radiance relative to the dome's intensity (module doc).

    Upper half: Preetham's sky for the sun (clamped to the horizon), towards the night sky
    (night_rgb) through twilight; each part scaled to light the ground like a white dome of 1,
    so their mixes are too. With cloud_cover > 0 the gaps grey towards the CIE overcast sky by
    cloud_cover² and the seeded cloud layer is painted over them (clouds()), then the whole is
    scaled to light the ground like a white dome of 1 again. Lower half: the ground, a uniform
    grey of radiance `ground` (relative), seen below the scene's own horizon."""
    dirs, d_omega = grid(width)
    half = width // 4
    upper, up, dw = dirs[:half], dirs[:half, :, 2], d_omega[:half]

    def scaled(rgb):
        return rgb * (math.pi / _ground_lit(rgb, up, dw))

    sun = sun_vector(sun_azimuth_deg, max(0.0, sun_elevation_deg))
    clear = scaled(preetham_rgb(upper, sun, turbidity))
    night = scaled(night_rgb(upper))
    overcast = scaled(np.repeat(((1 + 2 * up) / 3)[..., None], 3, axis=-1))
    t = twilight(sun_elevation_deg)
    sky = (1 - t) * clear + t * night
    if cloud_cover > 0:
        veil = cloud_cover ** 2
        sky = (1 - veil) * sky + veil * overcast
        opacity, fade, light = clouds(upper, dw, sun, sun_elevation_deg, cloud_cover, seed, width, haze_distance)
        alpha = opacity * fade
        cloud = (1 - t) * overcast * light[..., :1] + t * CLOUD_NIGHT * night + light[..., 1:]
        sky = sky + alpha[..., None] * (cloud - sky)
        sky = scaled(sky)
    lower = np.full((dirs.shape[0] - half, width, 3), ground)
    return np.concatenate([sky, lower], axis=0)


@functools.lru_cache(maxsize=4)
def _cloud_noise(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The seed's value-noise lattice and each octave's offset and rotation, drawn from
    Python's Mersenne Twister (rng.stream): the same on every platform. The lattice is
    _LATTICE² tiled, stored flat with one wrapped column and row ((_LATTICE + 1)², float32)
    so a cell's four corners are plain offsets."""
    r = rng.stream(seed, "sky:clouds")
    lattice = np.array([r.random() for _ in range(_LATTICE * _LATTICE)], dtype=np.float32).reshape(_LATTICE, _LATTICE)
    lattice = np.pad(lattice, ((0, 1), (0, 1)), mode="wrap").ravel()
    octaves = np.array([[r.random() * _LATTICE, r.random() * _LATTICE, r.random() * 2 * math.pi]
                        for _ in range(CLOUD_OCTAVES)])
    lattice.flags.writeable = octaves.flags.writeable = False
    return lattice, octaves


def _value_noise(lattice: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Smooth value noise in [0, 1] at lattice coordinates (x, y) (float32), the lattice tiled."""
    ix, iy = np.floor(x), np.floor(y)
    fx, fy = x - ix, y - iy
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    i = (iy.astype(np.int32) & (_LATTICE - 1)) * (_LATTICE + 1) + (ix.astype(np.int32) & (_LATTICE - 1))
    c00, c01 = np.take(lattice, i), np.take(lattice, i + 1)
    c10, c11 = np.take(lattice, i + _LATTICE + 1), np.take(lattice, i + _LATTICE + 2)
    a = c00 + fx * (c01 - c00)
    return a + fy * (c10 + fx * (c11 - c10) - a)


def _resolution(wavelength: float, footprint: np.ndarray) -> np.ndarray:
    """Per row (footprint (h, w), the same along a row): how well its pixels resolve a
    wavelength on the ceiling, 0 at 2 pixels a wavelength, 1 at 4 or more."""
    return np.clip(wavelength / footprint[:, :1] / 2 - 1, 0.0, 1.0)


def _fbm(seed: int, px: np.ndarray, py: np.ndarray, footprint: np.ndarray, octaves: int) -> np.ndarray:
    """Zero-mean fBm (gain ½) at ceiling points (metres), rows ordered zenith first. Octaves
    shorter than ~4 pixel footprints fade to their mean, so the far, foreshortened layer
    doesn't alias; an octave is evaluated only on the rows it reaches (the footprint grows
    row by row towards the horizon), so the fine ones cost only overhead."""
    lattice, table = _cloud_noise(seed)
    out = np.zeros_like(px)
    amp, wavelength = 0.5, CLOUD_WAVELENGTH_M
    for k in range(octaves):
        w = _resolution(wavelength, footprint)
        rows = int(np.count_nonzero(w))                               # footprint grows down the rows
        if rows == 0:
            break
        ox, oy, rot = (np.float32(v) for v in table[k])
        c, s = np.cos(rot), np.sin(rot)
        u, v = px[:rows] * np.float32(1 / wavelength), py[:rows] * np.float32(1 / wavelength)
        out[:rows] += (amp * w[:rows]).astype(np.float32) * (_value_noise(lattice, c * u - s * v + ox, s * u + c * v + oy) - np.float32(0.5))
        amp, wavelength = amp / 2, wavelength / 2
    return out


def _sun_tint(sun_elevation_deg: float) -> np.ndarray:
    """The colour of sunlight reaching the cloud layer, luminance 1: Rayleigh and aerosol
    extinction along the Kasten–Young (1989) air mass, the sun clamped to the horizon."""
    el = max(0.0, sun_elevation_deg)
    m = 1.0 / (math.sin(math.radians(el)) + 0.50572 * (el + 6.07995) ** -1.6364)
    rgb = np.exp(-m * _TAU)
    return rgb / float(rgb @ _LUMA)


def clouds(dirs: np.ndarray, d_omega: np.ndarray, sun: np.ndarray, sun_elevation_deg: float,
           cloud_cover: float, seed: int, width: int,
           haze_distance: float = _HAZE_DEFAULT) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The cloud layer over the upper-half directions `dirs`: (opacity (h, w), fade (h, w),
    light (h, w, 4)). fade is the aerial perspective: what's left of a cloud's contrast through
    the haze between it and the viewer (the sky shows through by opacity × fade). It is the
    scene's own haze (haze_distance: ground colours 63% hazed at that distance; surroundings.py)
    along the slant path to the cloud base, where haze thins with height (AEROSOL_SCALE_M): the
    path holds as much haze as AEROSOL_SCALE_M (1 − exp(−base / AEROSOL_SCALE_M)) / sin(elevation)
    metres along the ground. Overhead that keeps ~85% of a cloud's contrast; low clouds fade into
    the horizon haze as far-off houses do.
    light[..., 0] scales the ambient (skylit underside) radiance; light[..., 1:] adds the
    sunlit part, in units of the sky's mean radiance (a white dome of 1).

    Each pixel's ray meets a flat ceiling at CLOUD_BASE_M; a seeded fBm field there is cut at
    the solid-angle-weighted quantile that leaves `cloud_cover` of the sky behind cloud, so
    coverage tracks cloud_cover for every seed. Distance fades clouds into the sky (aerial
    perspective) and filters out octaves a pixel can't resolve, so they flatten, shrink and
    vanish towards the horizon. Shading: thicker parts have greyer undersides; a lookup
    CLOUD_SHADOW_M towards the sun measures the cloud between a point and the sun, which
    dims its sunlight (Beer–Lambert): sun-facing edges are lit, parts behind thick cloud aren't; thin edges near the sun glow by forward scattering (silver lining). All of
    it in the sun's colour, fading through twilight, and the sunlit part goes as cover
    closes in (from below, a full deck's sunlit top is out of sight)."""
    up = np.maximum(dirs[..., 2], 1e-4)
    dist = CLOUD_BASE_M / up
    px, py = (dirs[..., 0] * dist).astype(np.float32), (dirs[..., 1] * dist).astype(np.float32)
    footprint = dist * (math.pi / (width // 2)) / up                 # a pixel's radial length on the ceiling
    field = _fbm(seed, px, py, footprint, CLOUD_OCTAVES)
    # Rows whose pixels are too coarse to resolve the largest octave are only a blur of
    # cloud and gap: their opacity is cloud_cover itself, and the cut is found without them.
    resolved = _resolution(CLOUD_WAVELENGTH_M, footprint)
    rows = max(1, int(np.count_nonzero(resolved == 1.0)))
    sample = field[:rows:_QUANTILE_STEP, ::_QUANTILE_STEP]          # every 16th pixel is plenty for the cut
    order = np.argsort(sample, axis=None, kind="stable")
    weight = np.broadcast_to(d_omega[:rows:_QUANTILE_STEP], sample.shape).ravel()[order]
    cut = np.searchsorted(np.cumsum(weight), (1 - cloud_cover) * float(weight.sum()))
    threshold = float(sample.ravel()[order[min(cut, order.size - 1)]])
    x = (field - threshold) / CLOUD_EDGE
    edge = np.clip(0.5 + 0.5 * x, 0.0, 1.0)
    edge = edge * edge * (3 - 2 * edge)                               # 0.5 at the threshold
    deck = cloud_cover ** 4                                           # how far the layer has closed into a deck
    opacity = edge + (1 - edge) * CLOUD_GAP_MAX * deck                # thin cloud in the gaps, never past ½: cover stays cloud_cover
    opacity = resolved * opacity + (1 - resolved) * cloud_cover
    thick = np.clip((field - threshold) / CLOUD_THICK, 0.0, 1.0)
    hazy = AEROSOL_SCALE_M * (1 - math.exp(-CLOUD_BASE_M / AEROSOL_SCALE_M)) / up
    fade = np.exp(-hazy / haze_distance)

    # Thicker undersides are greyer. As the layer closes into a deck the shading varies around
    # the sky's own level instead (a full deck is the overcast sky, with texture).
    mean_thick = float(np.sum(thick * d_omega) / np.sum(np.broadcast_to(d_omega, thick.shape)))
    ambient = 1 - CLOUD_UNDERSIDE * (thick - deck * mean_thick)
    day = 1 - twilight(sun_elevation_deg)
    light = np.zeros(field.shape + (4,))
    light[..., 0] = ambient
    if day * (1 - deck) > 0:                                          # any sunlight on the sides we see
        h = np.array([sun[0], sun[1]])
        h = h / max(float(np.hypot(*h)), 1e-9)
        toward = _fbm(seed, px + h[0] * CLOUD_SHADOW_M, py + h[1] * CLOUD_SHADOW_M, footprint, CLOUD_LIGHT_OCTAVES)
        lit = np.exp(-CLOUD_SUN_DEPTH * np.clip((toward - threshold) / CLOUD_THICK, 0.0, 1.0))   # Beer–Lambert
        cos_g = np.clip(dirs @ sun, -1.0, 1.0)
        g = CLOUD_HG_G
        phase = (1 - g * g) / (1 + g * g - 2 * g * cos_g) ** 1.5      # Henyey–Greenstein over isotropic
        silver = phase * (1 - thick) * (1 - edge * thick)
        direct = CLOUD_SUN * day * (1 - deck) * (lit * (1 - CLOUD_LIT_THICK * thick) + CLOUD_SILVER * silver)
        light[..., 1:] = direct[..., None] * _sun_tint(sun_elevation_deg)
    return opacity, fade, light


def sky_colors(sun_azimuth_deg: float, sun_elevation_deg: float, cloud_cover: float,
               turbidity: float = TURBIDITY, width: int = INTEGRAL_WIDTH, seed: int = 0,
               haze_distance: float = _HAZE_DEFAULT) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """(mean, horizon) colours of the sky, each scaled to luminance 1 (linear Rec.709):
    mean: the colour a uniform dome would need to light the ground the same (cosine-weighted);
    horizon: the sky's average colour within HORIZON_BAND_DEG above the horizon, all round
    (what distance haze fades towards)."""
    img = sky_image(sun_azimuth_deg, sun_elevation_deg, cloud_cover, 0.0, turbidity, width, seed, haze_distance)
    dirs, d_omega = grid(width)
    half = width // 4
    up = dirs[:half, :, 2]
    w = (up * d_omega[:half])[..., None]
    mean = (img[:half] * w).sum(axis=(0, 1)) / math.pi
    band = up < math.sin(math.radians(HORIZON_BAND_DEG))
    horizon = (img[:half][band] * d_omega[:half].repeat(width, axis=1)[band][:, None]).sum(axis=0)
    horizon = horizon / float(horizon @ _LUMA)
    return tuple(round(float(c), 4) for c in mean), tuple(round(float(c), 4) for c in horizon)


def write_cached(image: np.ndarray, folder: Path) -> Path:
    """Save the image as <folder>/<content hash>.exr, unless that file already exists: parallel
    exports and repeat cooks share files safely, and the same sky always has the same name."""
    data = exr.encode_rgb(image)
    path = Path(folder) / f"sky_{hashlib.sha256(data).hexdigest()[:16]}.exr"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    return path
