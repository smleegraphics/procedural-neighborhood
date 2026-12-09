"""Environment v1: the sun from the date and time at Bryn Mawr, a physical sky, cloud cover.

Sun position: NOAA's general solar position formulas (fractional year → declination,
equation of time → true solar time → hour angle), accurate to well under a degree,
plenty for lighting. Local clock time follows America/New_York, daylight saving
included, so "3 pm in July" means what a resident means.

Output, Z-up world (x east, y north): the sun's azimuth (clockwise from north) and
elevation, the Euler rotation that points a USD distant light (which shines down its
-Z axis) away from the sun, and light settings. Below the horizon there is no sun
light (absent parts are not authored); the sky dome stays, fading to dark blue.

Sky (v1): a Preetham clear sky as the dome's image (sky.py); its illuminance on the ground
comes from the model, in lux, so sun and sky share real units.
Clouds (v1, `cloud_cover` 0 clear … 1 overcast): Kasten & Czeplak (1980), "Solar and
terrestrial radiation dependent on the amount and type of cloud", Solar Energy 24:
global light on the ground G = G0 · (1 − 0.75 c^3.4) and its diffuse share
D/G = 0.3 + 0.7 c². Their 0.3 is the clear-sky diffuse share of their data; here it is
the clear model's own share (sky / (sun + sky)), so cloud_cover 0 reproduces the clear sky
exactly. The sun keeps the rest (G − D), so it dims and is gone under full overcast, and
its disc widens (softer shadows); the dome greys towards the CIE overcast sky.
Night (v2): below the horizon the sky's light follows measured twilight illuminance (civil
twilight ends 6° below, nautical 12°: TWILIGHT_LUX), down to the suburb's own skyglow
(SKYGLOW_LUX), and its image blends into a night sky (sky.night_rgb). A full moon (a fixed
phase: always the sun's opposite, so it is up whenever the sun is down) lights the scene at a
moonlit level (MOON_LUX, dimmed through the air and the clouds), cool in colour. The camera
meters as by day, but neither eyes nor cameras fully compensate in low light: below photopic
light the exposure keeps the picture darker (low_light_stops, Ward's contrast-based scale
factor), so dusk reads as dusk and night as night, not as a dim day. Artificial light (windows, porch
lights, streetlights, their pools) is all faked with emission (night.py): no light prims; this
module gives the time inputs its materials read (night_inputs). Wet surfaces are v2 (IDEAS).
"""
from __future__ import annotations

import datetime
import math
from dataclasses import dataclass
from zoneinfo import ZoneInfo

from . import sky as sky_model
from .params import LayoutParams

LATITUDE, LONGITUDE = 40.0218, -75.3163   # Bryn Mawr, PA (station area)
TIMEZONE = ZoneInfo("America/New_York")
YEAR = 2026                               # the date's year (only shifts the sun by hundredths of a degree)
SUN_ANGLE_DEG = 0.53                      # the sun's apparent diameter: soft shadow edges
# The sun light's angle under full cloud: thin cloud spreads the disc into a bright aureole,
# so shadows blur. A look value (not from a model), to calibrate in renders; it rises with
# cloud_cover from SUN_ANGLE_DEG.
SUN_ANGLE_CLOUDY_DEG = 10.0

# Light levels in real-world units, so any physically based renderer or camera sensor
# model exposes them correctly. The sun is authored with `normalize` on: its intensity is
# then the illuminance (lux) on a surface facing it, whatever its angular size. Karma and
# Isaac Sim's RTX read it the same way; without normalize Karma reads intensity as the
# disc's radiance and RTX as illuminance, 15,000x apart (docs/HURDLES.md). The sky dome's
# intensity is its equivalent uniform luminance (nits): its image is scaled to light the
# ground like a white dome of 1 (sky.py), so the sky puts π·intensity lux on the ground.
SUN_ILLUMINANCE = 100_000.0               # lux on a surface facing a high sun, clear day
SUN_INTENSITY = SUN_ILLUMINANCE           # normalize on: intensity is illuminance
# Twilight: lux on flat ground from the sky with the sun this far below the horizon (clear sky):
# the usual reference values (sunset ~400-700 lux; civil twilight's end 3.4 lux; nautical's end
# 0.008 lux; astronomical's end 0.0007 lux; e.g. the US Naval Observatory's twilight figures /
# Bond & Henderson 1963). Between them, and from the sky model's own value at 0°, the level is
# interpolated in log space, so twilight dims smoothly through every stage.
TWILIGHT_LUX = ((-6.0, 3.4), (-12.0, 0.008), (-18.0, 0.0007))
# A suburb's skyglow on the ground: light pollution scattered back down. A Bortle 6 (bright
# suburban) sky is ~4-6 mcd/m² overhead and brighter low down; ~0.006 nits as a uniform dome is
# 0.019 lux. Added below the horizon only (by day it is lost in the daylight).
SKYGLOW_LUX = 0.019
# The moon (fixed phase: full). A full moon high in a clear sky gives ~0.25-0.3 lux (moonlit
# ~0.05-0.3 lux over the phases); lower down the air dims it (MOON_EXTINCTION magnitudes per
# airmass, a clear night). Cool: moonlight is sunlight (slightly reddened), but at night levels
# it is seen, and filmed, as blue (the usual day-for-night grade; by eye).
MOON_LUX = 0.27
MOON_EXTINCTION = 0.25
MOON_ANGLE_DEG = 0.52
MOON_COLOR: RGB = (0.72, 0.81, 1.0)        # luminance 0.805: intensity is set so intensity x luminance = the lux
# Low-light exposure (low_light_stops): an incident meter fully compensates for any light level,
# so dusk and night meter to a dim day. Eyes and cameras don't: a scene's brightness on screen
# falls with its light level once vision leaves the photopic range. Ward (1994), "A Contrast-Based
# Scalefactor for Luminance Display", Graphics Gems IV pp. 415-421, maps world luminance to
# display luminance with m = [(1.219 + Lda^0.4) / (1.219 + Lwa^0.4)]^2.5, a fit to threshold-vs-
# intensity data (Lwa: the world adaptation luminance; Lda: the display's): a grey at Lwa shows at
# m·Lwa ∝ Lwa / (1.219 + Lwa^0.4)^2.5, which is constant in bright light and falls in dim light.
# Here Lwa is the metered grey's luminance (MID_GREY·E/π) and the curve is anchored at PHOTOPIC_NITS:
# at or above it the meter's exposure stands unchanged (daylight, golden hour); below it the
# exposure is darker by Ward's ratio. PHOTOPIC_NITS is the top of the mesopic range (CIE 191:2010:
# photopic above 5 cd/m², scotopic below 0.005), reached ~87 lux on the ground, around sunset.
# Seed 7, Oct 15: 6:45 PM (12 lux) 1.4 stops darker than the meter; 9 PM EV 2.1 (the hand-tuned
# camera floor it replaces was EV 1.5).
MID_GREY = 0.18
PHOTOPIC_NITS = 5.0
WARD_A, WARD_P, WARD_N = 1.219, 0.4, 2.5
# Kasten & Czeplak (1980) fit, cloud cover as a fraction of the sky (module doc).
KC_GLOBAL_LOSS, KC_GLOBAL_POWER = 0.75, 3.4
KC_DIFFUSE_POWER = 2.0
# Exposure, as an incident light meter would set it: EV100 = log2(E / C) for the
# illuminance E on the ground, with the meter constant C = 2.5 lux·s at ISO 100. A grey
# 18% surface under E then sits at the middle of the camera's range.
METER_CONSTANT = 2.5
# Houdini GL (the viewport) doesn't draw every USD light type at its physical level. Measured on
# Houdini 20.5.684 (Dec 6): an 18% grey UsdPreviewSurface plane (roughness 1, no specular), one
# light at intensity 1, exposure 0, OpenGL ROP to linear EXR, Normal and HQ lighting alike:
#   distant light straight down: GL 0.0192, physical 0.18/pi = 0.0573 (Karma 0.0571) -> x1/2.98
#   dome light:                  GL 0.1848, physical 0.18           (Karma 0.1793) -> x1.03
# The viewport-only exposure adds these stops per light type so GL lands on Karma's level.
# A Houdini update may shift them: tests/test_light_gl.py renders the grey card and fails if so.
GL_DISTANT_STOPS = math.log2(2.98)        # +1.575
GL_DOME_STOPS = 0.0                       # +2.7% measured: inside the card test's tolerance
RGB = tuple[float, float, float]
SUN_DAY: RGB = (1.0, 0.96, 0.90)
SUN_LOW: RGB = (1.0, 0.62, 0.35)
# Distance haze (surroundings' Hazed material) fades surfaces towards the sky's horizon colour,
# at the luminance of v0's fixed haze colour (0.53, 0.70, 0.92) so hazed surfaces keep v0's
# brightness: the haze is a surface colour (albedo), lit like everything else (haze_color).
HAZE_LUMINANCE = 0.6797
LOW_SUN_DEG = 10.0                        # below this elevation the sunlight warms towards SUN_LOW


@dataclass(frozen=True)
class Environment:
    local_time: str                       # ISO, with UTC offset
    sun_azimuth_deg: float                # clockwise from north
    sun_elevation_deg: float              # above the horizon; negative = night
    sun_rotate_xyz_deg: tuple[float, float, float] | None   # distant light rotation; None below the horizon
    sun_intensity: float                  # lux on a surface facing the sun (normalize on)
    sun_color: RGB
    sun_angle_deg: float                  # the sun light's apparent diameter (wider under cloud: softer shadows)
    sky_intensity: float                  # dome's equivalent uniform luminance, nits (its image carries the colour)
    sky_color: RGB                        # the sky's mean colour, luminance 1 (sky.sky_colors): for one-colour uses
    haze_color: RGB                       # distance haze: the horizon's colour at HAZE_LUMINANCE (surroundings' Hazed material)
    cloud_cover: float                    # 0 clear … 1 overcast
    ground_radiance: float                # the dome's lower half (the ground beyond the scene), relative to sky_intensity
    sky_seed: int                         # the master seed: the dome's cloud pattern (sky.clouds)
    haze_distance: float                  # the scene's haze (LayoutParams): how far the dome's clouds fade into it
    moon_rotate_xyz_deg: tuple[float, float, float] | None = None   # the moon light's rotation; None when no moon
    moon_intensity: float = 0.0           # lux on a surface facing the moon (normalize on)
    moon_color: RGB = MOON_COLOR
    moon_elevation_deg: float = 0.0
    night_lights: float = 1.0             # how much artificial light: 0 none … 1 every light the plan turns on

    @property
    def ground_illuminance(self) -> float:
        """Lux on flat ground: direct sun on the slope it falls at, plus the whole sky
        (its image is scaled so that is π × intensity, sky.py)."""
        sun = self.sun_intensity * luminance(self.sun_color) * max(0.0, math.sin(math.radians(self.sun_elevation_deg)))
        moon = self.moon_intensity * luminance(self.moon_color) * max(0.0, math.sin(math.radians(self.moon_elevation_deg)))
        return sun + moon + math.pi * self.sky_intensity

    def sky_image(self):
        """The dome's lat-long image (sky.py), relative to sky_intensity."""
        return sky_model.sky_image(self.sun_azimuth_deg, self.sun_elevation_deg, self.cloud_cover, self.ground_radiance,
                                   seed=self.sky_seed, haze_distance=self.haze_distance)

    @property
    def exposure_ev100(self) -> float:
        """The exposure an incident light meter on the ground would set (ISO 100), plus the
        low-light compensation real eyes and cameras don't make (low_light_stops): unchanged in
        daylight; at dusk and night the picture darkens, as it does."""
        e = self.ground_illuminance
        return math.log2(e / METER_CONSTANT) + low_light_stops(e)

    def camera_night_stops(self, min_lux: float | None) -> float:
        """Stops a security camera's night mode exposes above the scene's exposure: its auto
        exposure meters the light it gets (the incident meter alone) and has no reason to keep
        the picture dark as eyes and photographs do, so it skips low_light_stops; but its gain
        runs out at its rated minimum illumination `min_lux` (sensors.Sensor.min_lux): below
        that light it meters as if it had min_lux. 0 in daylight, never negative; 0 for a
        camera with no sourced limit (None: it keeps the scene's exposure). docs/PLAN.md §4.6."""
        if min_lux is None:
            return 0.0
        camera_ev = math.log2(max(self.ground_illuminance, min_lux) / METER_CONSTANT)
        return round(max(0.0, self.exposure_ev100 - camera_ev), 3)

    @property
    def sky_display(self) -> RGB:
        """The sky as the render's camera sees it, for a flat backdrop (a transparent sky filled
        in after rendering): the uniform dome that lights the ground like the sky does
        (sky_intensity nits in sky_color), at the metered exposure (karma_exposure: pixel =
        luminance x pi / E). Display-referred linear, every channel in [0, 1]: a colour past
        white is scaled down whole, keeping its hue. sky_color itself is the light's colour, at
        luminance 1, with channels above 1."""
        if self.ground_illuminance <= 0.0:
            return (0.0, 0.0, 0.0)
        k = self.sky_intensity * 2.0 ** karma_exposure(self.exposure_ev100)
        c = [k * v for v in self.sky_color]
        top = max(c)
        if top > 1.0:
            c = [v / top for v in c]
        return tuple(round(v, 4) for v in c)

    @property
    def sun_direction(self) -> tuple[float, float, float]:
        """Unit vector from the ground towards the sun (x east, y north, z up)."""
        az, el = math.radians(self.sun_azimuth_deg), math.radians(self.sun_elevation_deg)
        return (math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), math.sin(el))


def sun_position(when: datetime.datetime, lat: float = LATITUDE, lon: float = LONGITUDE) -> tuple[float, float]:
    """(azimuth from north clockwise, elevation) in degrees, for an aware datetime."""
    utc = when.astimezone(datetime.timezone.utc)
    start = datetime.datetime(utc.year, 1, 1, tzinfo=datetime.timezone.utc)
    days_in_year = 366 if utc.year % 4 == 0 and (utc.year % 100 or utc.year % 400 == 0) else 365
    hours = utc.hour + utc.minute / 60 + utc.second / 3600
    g = 2 * math.pi / days_in_year * ((utc - start).days + (hours - 12) / 24)   # fractional year, radians
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                       - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))        # minutes
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    true_solar_min = hours * 60 + eqtime + 4 * lon
    ha = math.radians(true_solar_min / 4 - 180)                                       # hour angle
    phi = math.radians(lat)
    cos_zen = math.sin(phi) * math.sin(decl) + math.cos(phi) * math.cos(decl) * math.cos(ha)
    zen = math.acos(max(-1.0, min(1.0, cos_zen)))
    # Azimuth from north, clockwise: atan2 of the east and north components of the sun.
    east = -math.cos(decl) * math.sin(ha)
    north = math.cos(phi) * math.sin(decl) - math.sin(phi) * math.cos(decl) * math.cos(ha)
    az = math.degrees(math.atan2(east, north)) % 360
    return az, 90 - math.degrees(zen)


def light_rotation(azimuth_deg: float, elevation_deg: float) -> tuple[float, float, float]:
    """Euler XYZ rotation (degrees) that turns a light's +Z axis towards the sun, so it
    shines down -Z, away from the sun. Rx tilts +Z to point north at the elevation;
    Rz then swings it clockwise (seen from above) to the azimuth."""
    return (elevation_deg - 90.0, 0.0, -azimuth_deg)


def luminance(c: RGB) -> float:
    """Relative luminance of a linear Rec.709 colour."""
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def _ward_display(nits: float) -> float:
    """A grey of world luminance `nits` on screen under Ward's (1994) scale factor, up to the
    display's constant (which cancels in a ratio)."""
    return nits / (WARD_A + nits ** WARD_P) ** WARD_N


def low_light_stops(ground_lux: float) -> float:
    """Stops darker than the incident meter for light `ground_lux` on the ground: 0 while the
    metered grey is photopic (>= PHOTOPIC_NITS), else log2 of Ward's display ratio between the
    photopic anchor and the scene (module constants' note). Grows as the light falls; 0 in daylight."""
    grey = MID_GREY * ground_lux / math.pi
    if grey >= PHOTOPIC_NITS or grey <= 0.0:
        return 0.0
    return math.log2(_ward_display(PHOTOPIC_NITS) / _ward_display(grey))


def karma_exposure(ev100: float) -> float:
    """Camera `exposure` (stops) for a renderer that maps scene luminance straight to
    pixels, like Karma: an 18% grey under the metered light then reads 0.18.
    Grey luminance 0.18·E/π times 2^exposure = 0.18 gives exposure = log2(π / E)."""
    return math.log2(math.pi / METER_CONSTANT) - ev100


def gl_preview_exposure(ev100: float, light: str) -> float:
    """Light `exposure` (stops) for the viewport-only preview in Houdini GL, per light type
    ("distant" or "dome"): Karma's exposure plus GL's measured shortfall for that type."""
    stops = {"distant": GL_DISTANT_STOPS, "dome": GL_DOME_STOPS}[light]
    return karma_exposure(ev100) + stops


def camera_shutter(ev100: float, f_number: float) -> float:
    """Shutter time (s) that gives ev100 at f_number and ISO 100: EV = log2(N² / t)."""
    return f_number ** 2 / 2 ** ev100


def _mix(a: RGB, b: RGB, t: float) -> RGB:
    t = max(0.0, min(1.0, t))
    return tuple(round(x + (y - x) * t, 4) for x, y in zip(a, b))


def cloudy_light(sun_on_ground: float, sky_on_ground: float, cloud_cover: float) -> tuple[float, float]:
    """(sun, sky) lux on flat ground under cloud_cover, from the clear-sky values (Kasten &
    Czeplak 1980, anchored to the clear model's diffuse share: module doc)."""
    clear = sun_on_ground + sky_on_ground
    if clear <= 0:
        return 0.0, 0.0
    total = clear * (1 - KC_GLOBAL_LOSS * cloud_cover ** KC_GLOBAL_POWER)
    share = sky_on_ground / clear
    sky = total * (share + (1 - share) * cloud_cover ** KC_DIFFUSE_POWER)
    return total - sky, sky


def haze_color(horizon: RGB) -> RGB:
    """The horizon's colour (luminance 1) as a surface colour: at HAZE_LUMINANCE, but never a
    channel above 1 (no surface reflects more light than it gets; a deep blue night horizon
    would otherwise need 1.7)."""
    scale = min(HAZE_LUMINANCE, 1.0 / max(horizon))
    return tuple(round(scale * h, 4) for h in horizon)


def twilight_sky_lux(elevation_deg: float, at_horizon: float) -> float:
    """Clear sky's lux on the ground with the sun below the horizon: log-interpolated from
    `at_horizon` (the sky model's value at 0°) through TWILIGHT_LUX, constant past the last."""
    pts = ((0.0, at_horizon),) + TWILIGHT_LUX
    if elevation_deg <= pts[-1][0]:
        return pts[-1][1]
    for (e0, l0), (e1, l1) in zip(pts, pts[1:]):
        if e1 <= elevation_deg <= e0:
            t = (e0 - elevation_deg) / (e0 - e1)
            return math.exp(math.log(l0) + t * (math.log(l1) - math.log(l0)))
    return at_horizon


def moon_lux(elevation_deg: float) -> float:
    """Lux on a surface facing the full moon at this elevation, through a clear night's air
    (Kasten & Young's airmass is overkill here: 1/sin, capped at the horizon's ~38)."""
    if elevation_deg <= 0:
        return 0.0
    airmass = min(38.0, 1.0 / math.sin(math.radians(max(elevation_deg, 1.5))))
    return MOON_LUX * 10 ** (-0.4 * MOON_EXTINCTION * (airmass - 1.0))


def _level(x: float) -> float:
    """A light level, rounded: to 0.1 from 1 up (daylight's, as before), else to 4 significant
    figures (a night sky is a few thousandths of a nit)."""
    return round(x, 1) if x >= 1.0 else float(f"{x:.4g}")


def plan_environment(params: LayoutParams) -> Environment:
    whole = int(params.hour * 60 + 0.5)                     # to the minute
    day = datetime.date(YEAR, params.month, params.day) + datetime.timedelta(days=whole // (24 * 60))
    local = datetime.datetime(day.year, day.month, day.day, (whole // 60) % 24, whole % 60, tzinfo=TIMEZONE)
    az, el = sun_position(local)
    az, el = round(az, 4), round(el, 4)
    c = params.cloud_cover
    warm = 1 - el / LOW_SUN_DEG                              # 0 at LOW_SUN_DEG and above, 1 at the horizon
    up = el > 0
    sin_el = math.sin(math.radians(el)) if up else 0.0
    clear_sun = SUN_INTENSITY * sin_el ** 0.5 if up else 0.0             # lux facing the sun
    sun_color = _mix(SUN_DAY, SUN_LOW, warm)
    # Clear sky's light on the ground: Preetham's, clamped to the horizon sun, fading through twilight.
    clear_sky = sky_model.clear_sky_illuminance(el)
    if not up:
        clear_sky = twilight_sky_lux(el, clear_sky) + SKYGLOW_LUX
    sun_ground, sky_ground = cloudy_light(clear_sun * luminance(sun_color) * sin_el, clear_sky, c)
    sun_intensity = round(sun_ground / (luminance(sun_color) * sin_el), 1) if up else 0.0
    sky_intensity = _level(sky_ground / math.pi)
    mean_color, horizon = sky_model.sky_colors(az, el, c, seed=params.seed, haze_distance=params.haze_distance)
    lit = sun_intensity > 0                                   # no sun light below the horizon or under full overcast
    moon_az, moon_el = round((az + 180.0) % 360.0, 4), round(-el, 4)    # full moon: opposite the sun
    moon = round(moon_lux(moon_el) * (1 - KC_GLOBAL_LOSS * c ** KC_GLOBAL_POWER) / luminance(MOON_COLOR), 4)
    return Environment(
        local_time=local.isoformat(),
        sun_azimuth_deg=az, sun_elevation_deg=el,
        sun_rotate_xyz_deg=light_rotation(az, el) if lit else None,
        sun_intensity=sun_intensity if lit else 0.0,
        sun_color=sun_color,
        sun_angle_deg=round(SUN_ANGLE_DEG + c * (SUN_ANGLE_CLOUDY_DEG - SUN_ANGLE_DEG), 3),
        sky_intensity=sky_intensity,
        sky_color=mean_color, haze_color=haze_color(horizon),
        cloud_cover=c,
        ground_radiance=round(sky_model.GROUND_ALBEDO * (sun_ground + sky_ground) / sky_ground, 4) if sky_ground > 0 else 0.0,
        sky_seed=params.seed, haze_distance=params.haze_distance,
        moon_rotate_xyz_deg=light_rotation(moon_az, moon_el) if moon > 0 else None,
        moon_intensity=moon, moon_color=MOON_COLOR, moon_elevation_deg=moon_el,
        night_lights=params.night_lights)


def rotate_xyz(v, rx: float, ry: float, rz: float):
    """Apply Euler XYZ rotation (degrees; X first) to a vector, as USD xformOp:rotateXYZ does."""
    x, y, z = v
    for axis, deg in (("x", rx), ("y", ry), ("z", rz)):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        if axis == "x":
            y, z = c * y - s * z, s * y + c * z
        elif axis == "y":
            x, z = c * x + s * z, -s * x + c * z
        else:
            x, y = c * x - s * y, s * x + c * y
    return (x, y, z)


# --- time for the night materials (night.night_inputs) -------------------------------------------
NIGHT_RAMP_DEG = 0.5          # a light goes on over this much sun depression (no hard step in a time-lapse)
NIGHT_RAMP_H = 0.1            # ... and off over this many hours


def clock_after_noon(hour: float) -> float:
    """Hours since local noon, 0 … 24: one evening and night is one increasing run (18:00 → 6,
    01:00 → 13), so an off time after midnight compares simply."""
    return (hour - 12.0) % 24.0


def check_environment(env: Environment) -> list[str]:
    problems = []
    if env.sun_rotate_xyz_deg is not None:
        axis = rotate_xyz((0, 0, 1), *env.sun_rotate_xyz_deg)
        err = math.degrees(math.acos(max(-1.0, min(1.0, sum(a * b for a, b in zip(axis, env.sun_direction))))))
        if err > 0.01:
            problems.append(f"sun light points {err:.2f}° away from the sun")
        if env.sun_elevation_deg <= 0:
            problems.append("sun light authored below the horizon")
    elif env.sun_elevation_deg > 0 and env.cloud_cover < 1:
        problems.append("sun above the horizon and not fully clouded, but no sun light")
    return problems
