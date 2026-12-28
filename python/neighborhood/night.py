"""Night lights, faked (PLAN §4.7): lit windows, porch lights, streetlights and their pools of
light, with no light prims at all. The only night light is the moon (environment.py).

Why fake: every real light costs Isaac's real-time renderer, and a neighbourhood has thousands
of windows and hundreds of lamps (we run ~7-9 fps against a 24 fps minimum). So:
- **Glow** (window glass, lamp glass, streetlight lenses): one MaterialX material whose emission
  is the glowing part's own colour and brightness (`night_color`, a constant primvar on its
  instance), switched by its schedule (`night_on_deg`, `night_on_clock`, `night_off_clock`) against
  the time (night_inputs: constant primvars on /World that only environment.usda authors). By day
  the scale is exactly 0, so nothing glows.
- **Pools** (light on the ground): the illuminance every lamp and lit window would put on the
  ground, baked into map-sized images in road_wear's frame and resolution, added to the ground's
  MaterialX graphs as emission = albedo x illuminance / π: what the ground would reflect.
  On by default (`night_pools`; Isaac-verified Dec 8); off authors no maps and no emission.
- **Schedules** are per light, drawn per household from named sub-seeds: who is home, how many
  windows they light (most homes 30-60 %, some dark), downstairs from dusk to bedtime, upstairs
  later, a few on all night; porch lights dusk to dawn in about half the homes; streetlights on a
  photocell. The hour picks who is lit, inside the material: changing the time rewrites only
  environment.usda.

Units: glow is radiance in nits, pools illuminance in lux, the same physical units as the sun
and sky, so the camera's metered exposure treats them like real light.
"""
from __future__ import annotations

import hashlib
import io
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point

from .rng import stream

RGB = tuple[float, float, float]
Pt = tuple[float, float]

# --- colour -----------------------------------------------------------------------------------

_XYZ_TO_RGB = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])


def _cmf(lam: np.ndarray) -> np.ndarray:
    """CIE 1931 2° colour matching functions, Wyman, Sloan & Shirley 2013's multi-lobe fit (nm)."""
    def g(x, mu, s1, s2):
        return np.exp(-0.5 * ((x - mu) / np.where(x < mu, s1, s2)) ** 2)
    x = 1.056 * g(lam, 599.8, 37.9, 31.0) + 0.362 * g(lam, 442.0, 16.0, 26.7) - 0.065 * g(lam, 501.1, 20.4, 26.2)
    y = 0.821 * g(lam, 568.8, 46.9, 40.5) + 0.286 * g(lam, 530.9, 16.3, 31.1)
    z = 1.217 * g(lam, 437.0, 11.8, 36.0) + 0.681 * g(lam, 459.0, 26.0, 13.8)
    return np.stack([x, y, z], axis=-1)


def kelvin_rgb(kelvin: float) -> RGB:
    """A blackbody's colour at `kelvin`, linear Rec.709, luminance 1 (Planck x CIE 1931)."""
    lam = np.arange(380.0, 781.0, 5.0)
    m = lam * 1e-9
    planck = 1.0 / (m ** 5 * (np.exp(1.4388e-2 / (m * kelvin)) - 1.0))
    xyz = (planck[:, None] * _cmf(lam)).sum(axis=0)
    rgb = np.clip(_XYZ_TO_RGB @ (xyz / xyz[1]), 0.0, None)
    rgb = rgb / float(rgb @ np.array([0.2126, 0.7152, 0.0722]))
    return tuple(round(float(c), 4) for c in rgb)


# --- schedules --------------------------------------------------------------------------------
# Times are "clock" hours after local noon (environment.clock_after_noon: 18:00 is 6, 01:00 is
# 13); darkness is the sun's depression below the horizon, degrees. By eye from evening street
# photos and common habits, not measured: starting values.
ALL_NIGHT = 23.9                 # off at 11:54 am: never off during the night (dawn's darkness turns it off)
DARK_HOUSE_SHARE = 0.12          # homes with nobody in (or in bed early): no window lit
LIT_SHARE = (0.30, 0.60)         # of a lived-in home's windows lit at the evening's peak
ON_DEG = (-2.0, 4.0)             # a household switches on between 2° before sunset and 4° after it
DOWN_OFF = (10.75, 0.75)         # downstairs off: mean 22:45, sd 45 min (clamped to OFF_RANGE)
UP_ON = (8.25, 0.6)              # upstairs (bedrooms) on: mean 20:15, sd 36 min
UP_OFF = (11.5, 0.6)             # upstairs off: mean 23:30
OFF_RANGE = (9.0, 14.0)          # 21:00 … 02:00
ALL_NIGHT_SHARE = 0.15           # homes leaving one window lit all night (hall, landing)
UPSTAIRS_SHARE = 0.45            # of a home's lit windows, the share upstairs
TV_SHARE = 0.10                  # lit downstairs windows showing a TV's blue
LED_SHARE = 0.20                 # lit windows under cool white LEDs, the rest warm bulbs
WARM_K, LED_K, TV_K = (2700.0, 3000.0), 4000.0, 9000.0
TV_DIM = 0.45                    # a TV-lit room is dimmer than a lamp-lit one
# A lit window seen from the street shows the room's walls through the glass, often through sheers
# or blinds: L = glazing x curtain x wall reflectance x room lux / π. Homes in the hours before bed
# are lit to ~40 lux or less (Wright et al. 2013, Current Biology 23:1554; cf. PNNL 2018's home
# survey, brightest room the kitchen at a 104 lux median), so 20-40 lux on lamp-lit walls; painted
# walls ~0.5, double glazing ~0.75, sheers ~0.5 or none: 1.2 (dim room, sheers) to 4.8 nits (bright
# room, bare glass). Cross-check: lit windows of flats, overhead-lit, averaged 6 cd/m² (Novák et al.,
# CIE x051:2025 P0796). A streetlight's lens is ~10^4 nits: a window sits 3+ orders below it.
ROOM_LUX = (20.0, 40.0)
WALL_REFLECTANCE, GLAZING_T, SHEER_T = 0.5, 0.75, 0.5
WINDOW_NITS = (round(GLAZING_T * SHEER_T * WALL_REFLECTANCE * ROOM_LUX[0] / math.pi, 2),
               round(GLAZING_T * WALL_REFLECTANCE * ROOM_LUX[1] / math.pi, 2))       # (1.19, 4.77)
PORCH_ON_SHARE = 0.55            # homes leaving their porch lights on, dusk to dawn
PORCH_LUMENS = 450.0             # a 40 W-equivalent bulb in a coach light
PORCH_K = 2700.0
# Lamp glass and lenses glow far below their real luminance (a coach light's frosted glass ~500
# nits, a cobra head's lens ~10^4): at night exposure both still clip to a white-hot source, and
# their light on the scene is the baked pools. At real levels a path tracer would add that light
# again through the emitters (double counting) and scatter fireflies (seen in Karma at 8 spp).
PORCH_NITS = 120.0
STREET_LUMENS = 5000.0           # a residential LED cobra head
STREET_K = 3000.0                # the usual US retrofit colour temperature
STREET_NITS = 600.0              # the lens (see PORCH_NITS)
STREET_ON_DEG = (0.0, 2.0)       # photocells switch on just after sunset
WINDOW_PIECES = ("window", "window_wide", "window_dormer")
PORCH_PIECES = ("coach_lantern", "coach_sconce")


@dataclass(frozen=True)
class Schedule:
    on_deg: float                # on once the sun is this far below the horizon
    on_clock: float              # ... and the clock is past this (hours after noon; 0 = any evening time)
    off_clock: float             # off once the clock passes this


@dataclass(frozen=True)
class Glow:
    """One glowing kit item: its index in house_facades.kit_items, emitted radiance (nits, linear
    rgb) and schedule. Window glass only for windows; lamp glass for coach lights."""
    item: int
    color: RGB
    schedule: Schedule


@dataclass(frozen=True)
class Lamp:
    """A light that throws a pool on the ground: where it is (x, y, height of the bulb), how much
    light (lumens), its colour (luminance 1), its schedule, and how it spreads: "down" (a
    streetlight's head: a cosine lobe downwards), "wall" (a wall light: the half-space in front of
    `facing`), "window" (a lit window: a diffuse panel of `area` m² facing `facing`, `nits`)."""
    x: float
    y: float
    z: float
    lumens: float
    color: RGB
    schedule: Schedule
    kind: str
    facing: Pt = (0.0, 0.0)
    area: float = 0.0
    nits: float = 0.0


@dataclass(frozen=True)
class HouseLights:
    lot: int
    home: bool                   # someone is in: some windows lit
    porch_on: bool
    glows: tuple[Glow, ...]      # lit windows and, if porch_on, the coach lights
    lamps: tuple[Lamp, ...]      # their pools: porch lights and lit downstairs windows


@dataclass(frozen=True)
class Streetlight:
    id: int
    road: int
    x: float
    y: float
    facing: Pt                   # unit, from the post towards the road (the arm's direction)
    schedule: Schedule


def _clamped_normal(r, mean_sd: tuple[float, float], lo_hi: tuple[float, float]) -> float:
    return round(min(lo_hi[1], max(lo_hi[0], r.gauss(*mean_sd))), 3)


def _window_color(r, nits: float, tv: bool) -> RGB:
    if tv:
        k, nits = TV_K, nits * TV_DIM
    elif r.random() < LED_SHARE:
        k = LED_K
    else:
        k = r.uniform(*WARM_K)
    return tuple(round(c * nits, 4) for c in kelvin_rgb(round(k, -1)))


def plan_house_lights(houses, s) -> list[HouseLights]:
    """Per house (in house order), which windows and porch lights glow and when, from the
    house's own stream `night:<lot>`: the same seed always lights the same windows."""
    from .house_facades import KIT, kit_items
    out = []
    for h in houses:
        r = stream(s.seed, f"night:{h.lot}")
        items = kit_items(h, s.storey_height)
        home = r.random() >= DARK_HOUSE_SHARE
        porch_on = r.random() < PORCH_ON_SHARE
        on_deg = round(r.uniform(*ON_DEG), 3)
        share = r.uniform(*LIT_SHARE)
        all_night = r.random() < ALL_NIGHT_SHARE
        windows = [i for i, it in enumerate(items) if it.piece in WINDOW_PIECES]
        glows, lamps = [], []
        if home and windows:
            n = max(1, round(share * len(windows)))
            lit = sorted(r.sample(windows, n))
            keep_on = r.choice(lit) if all_night else None
            for i in lit:
                it = items[i]
                up = it.position[2] >= s.storey_height or it.piece == "window_dormer"
                if up and r.random() > UPSTAIRS_SHARE * 2:     # upstairs lit less often than down
                    continue
                if i == keep_on:
                    sch = Schedule(on_deg, 0.0, ALL_NIGHT)
                elif up:
                    sch = Schedule(on_deg, _clamped_normal(r, UP_ON, (6.0, 11.0)), _clamped_normal(r, UP_OFF, OFF_RANGE))
                else:
                    sch = Schedule(on_deg, 0.0, _clamped_normal(r, DOWN_OFF, OFF_RANGE))
                tv = not up and r.random() < TV_SHARE
                nits = r.uniform(*WINDOW_NITS)
                color = _window_color(r, nits, tv)
                glows.append(Glow(i, color, sch))
                if not up:                                     # ground-floor windows spill onto the lawn
                    piece = KIT[it.piece]
                    lamps.append(Lamp(it.position[0], it.position[1], it.position[2] + piece.height / 2, 0.0,
                                      tuple(round(c / max(nits, 1e-6), 4) for c in color), sch, "window",
                                      it.facing, round(piece.width * piece.height * 0.7, 4), round(nits, 4)))
        if porch_on:
            sch = Schedule(on_deg, 0.0, ALL_NIGHT)
            warm = kelvin_rgb(PORCH_K)
            for i, it in enumerate(items):
                if it.piece in PORCH_PIECES:
                    piece = KIT[it.piece]
                    glows.append(Glow(i, tuple(round(c * PORCH_NITS, 3) for c in warm), sch))
                    lamps.append(Lamp(it.position[0] + it.facing[0] * piece.depth / 2,
                                      it.position[1] + it.facing[1] * piece.depth / 2,
                                      it.position[2] + piece.height * 0.5, PORCH_LUMENS, warm, sch, "wall", it.facing))
        out.append(HouseLights(h.lot, home, porch_on, tuple(sorted(glows, key=lambda g: g.item)), tuple(lamps)))
    return out


# --- streetlights -----------------------------------------------------------------------------
# Older Main Line suburbs are sparsely lit: a cobra head on a wooden utility pole at most
# junctions and every 40-60 m between them, on one side of the street. Spacing by road class
# (the arterial is lit more closely); a junction's light stands just past its curb returns.
STREET_SPACING = {"arterial": 38.0, "collector": 48.0, "local": 58.0}
POLE_FROM_CURB = 0.6             # m behind the curb face, in the planting strip
POLE_HEIGHT = 8.0                # m: the head's height
ARM = 1.8                        # m from the pole to the head, over the road
JUNCTION_BACK = 12.0             # m back from a junction along the ending road (past the curb return)
END_CLEAR = 4.0                  # m: no light within this of a road's open end (map edge)


def plan_streetlights(net, s) -> list[Streetlight]:
    """Streetlights along every road, in road order (stream `streetlights:<road>`): one near the
    road's junctions, then evenly between so no gap is over the class's spacing, on alternating
    sides; none standing on another road's pavement."""
    from .lots import road_surface
    from .streets import junctions
    pavement = road_surface(net)
    meets: dict[int, list[float]] = {}
    for m in junctions(net):
        for rd in (m.a, m.b):
            line = LineString(rd.points)
            meets.setdefault(rd.id, []).append(line.project(Point(m.point)))
    out: list[Streetlight] = []
    for rd in sorted(net.roads, key=lambda r: r.id):
        line = LineString(rd.points)
        L = line.length
        if L < 2 * END_CLEAR:
            continue
        r = stream(s.seed, f"streetlights:{rd.id}")
        spacing = STREET_SPACING.get(rd.cls, STREET_SPACING["local"])
        stops = sorted({round(min(max(t + d, END_CLEAR), L - END_CLEAR), 3)
                        for t in meets.get(rd.id, []) for d in (-JUNCTION_BACK, JUNCTION_BACK)
                        if END_CLEAR <= t + d <= L - END_CLEAR})
        anchors = [0.0] + stops + [L]
        ts = list(stops)
        for a, b in zip(anchors, anchors[1:]):
            gap = b - a
            n = int(gap // spacing)
            ts += [a + gap * (k + 1) / (n + 1) for k in range(n)]
        side = 1 if r.random() < 0.5 else -1
        placed: list[float] = []
        for t in sorted(ts):
            if placed and t - placed[-1] < spacing * 0.5:          # two anchors close together: one light
                continue
            p, q = line.interpolate(max(t - 0.5, 0.0)), line.interpolate(min(t + 0.5, L))
            ux, uy = q.x - p.x, q.y - p.y
            k = math.hypot(ux, uy) or 1.0
            nx, ny = -uy / k, ux / k                               # left of the road
            c = line.interpolate(t)
            for sd in (side, -side):
                off = rd.width / 2 + POLE_FROM_CURB
                x, y = c.x + sd * nx * off, c.y + sd * ny * off
                if not pavement.contains(Point(x, y).buffer(0.3)) and not pavement.intersects(Point(x, y).buffer(0.15)):
                    out.append(Streetlight(len(out), rd.id, round(x, 3), round(y, 3),
                                           (round(-sd * nx, 6), round(-sd * ny, 6)),
                                           Schedule(round(r.uniform(*STREET_ON_DEG), 3), 0.0, ALL_NIGHT)))
                    placed.append(t)
                    side = -sd
                    break
    return out


def streetlight_lamp(sl: Streetlight) -> Lamp:
    hx, hy = sl.x + sl.facing[0] * ARM, sl.y + sl.facing[1] * ARM
    return Lamp(round(hx, 3), round(hy, 3), POLE_HEIGHT, STREET_LUMENS, kelvin_rgb(STREET_K), sl.schedule, "down")


# --- time inputs (environment.usda) ------------------------------------------------------------

def _share_on(dark: float, lo_hi: tuple[float, float]) -> float:
    lo, hi = lo_hi
    return min(1.0, max(0.0, (dark - lo) / (hi - lo)))


def _share_before(clock: float, mean_sd: tuple[float, float]) -> float:
    """Share of lights whose off time (normal, mean_sd) is still ahead of `clock`."""
    mu, sd = mean_sd
    return 0.5 * math.erfc((clock - mu) / (sd * math.sqrt(2)))


POOL_MAX_LUX = 30.0              # the pool maps' white: illuminance that encodes as 1.0 (sRGB-encoded 8-bit)


def night_inputs(env, hour: float) -> dict[str, float]:
    """The constant /World primvars the night materials read (environment.usda only):
    - night_dark (the sun's depression, degrees) and night_dark_lo (minus the on ramp);
    - night_clock (hours after noon) and its ramp ends night_clock_lo / _hi;
    - night_scale: night_lights after sunset, exactly 0 while the sun is up (nothing glows by day);
    - night_pool_fixtures / night_pool_windows: the pool maps' levels (lux per map unit / π,
      times the share of those lights on now: streetlights and porch lights on their photocells
      and habits; lit downstairs windows by their bedtimes)."""
    from .environment import NIGHT_RAMP_DEG, NIGHT_RAMP_H, clock_after_noon
    dark = round(-env.sun_elevation_deg, 4)
    clock = round(clock_after_noon(hour), 4)
    scale = round(env.night_lights, 4) if env.sun_elevation_deg < 0 else 0.0
    fixtures = scale * 0.5 * (_share_on(dark, STREET_ON_DEG) + _share_on(dark, ON_DEG))
    windows = scale * _share_on(dark, ON_DEG) * _share_before(clock, DOWN_OFF)
    unit = POOL_MAX_LUX / math.pi
    return {"night_dark": dark, "night_dark_lo": round(dark - NIGHT_RAMP_DEG, 4),
            "night_clock": clock, "night_clock_lo": round(clock - NIGHT_RAMP_H, 4),
            "night_clock_hi": round(clock + NIGHT_RAMP_H, 4), "night_scale": scale,
            "night_pool_fixtures": round(fixtures * unit, 5), "night_pool_windows": round(windows * unit, 5)}


# --- pools: illuminance maps ----------------------------------------------------------------------
POOL_REACH = {"down": 32.0, "wall": 12.0, "post": 10.0, "window": 7.0}   # m: past this a lamp's pool is below ~0.05 lux
WINDOW_SPILL_MIN = 0.3           # m in front of the wall before spill starts (sill, bed, the wall's own base)


def _lamp_lux(lamp: Lamp, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Illuminance (lux) on flat ground at offsets (dx, dy) from the lamp's foot."""
    h = max(lamp.z, 0.05)
    d2 = dx * dx + dy * dy + h * h
    d = np.sqrt(d2)
    cos_g = h / d                                             # at the ground
    if lamp.kind == "down":                                   # cosine lobe downwards: I(θ) = I0 cos θ, I0 = lm / π
        return (lamp.lumens / math.pi) * cos_g * cos_g / d2
    front = dx * lamp.facing[0] + dy * lamp.facing[1]
    if lamp.kind == "wall":                                   # isotropic, front half-space only
        return np.where(front > 0, (lamp.lumens / (4 * math.pi)) * cos_g / d2, 0.0)
    if lamp.kind == "post":                                   # a lantern on a post: isotropic all round
        return (lamp.lumens / (4 * math.pi)) * cos_g / d2
    # a lit window: a diffuse panel, intensity L·A·cos θw towards the ground point
    cos_w = np.clip(front / d, 0.0, None)
    return np.where(front > WINDOW_SPILL_MIN, lamp.nits * lamp.area * cos_w * cos_g / d2, 0.0)


@dataclass(frozen=True)
class PoolFrame:
    """Where a pool map sits: road_wear's frame (origin = bottom-left, size in metres) and pixel size."""
    origin: Pt
    size: Pt
    res: float


POOL_RES = 0.30                  # m per pixel: twice road_wear's 0.15 (pools are soft; the finest, window spill,
                                 # is ~1 m across). At 0.15 the three maps cost ~10 s of PNG encoding per export
                                 # (+10 % generate) and 4x the texture memory, for no visible gain.


def pool_frame(net) -> PoolFrame:
    """road_wear's map frame (same origin and extent: the roads plus its margin) at POOL_RES."""
    from .road_wear import WEAR_MARGIN
    xs = [x for rd in net.roads for x, _ in rd.points]
    ys = [y for rd in net.roads for _, y in rd.points]
    pad = max(rd.width for rd in net.roads) / 2 + WEAR_MARGIN
    x0, y0 = min(xs) - pad, min(ys) - pad
    w, h = int(np.ceil((max(xs) + pad - x0) / POOL_RES)), int(np.ceil((max(ys) + pad - y0) / POOL_RES))
    return PoolFrame((round(x0, 6), round(y0, 6)), (round(w * POOL_RES, 6), round(h * POOL_RES, 6)), POOL_RES)


def bake_pools(frame: PoolFrame, lamps) -> np.ndarray:
    """(h, w, 3) illuminance in lux (linear rgb, luminance = lux) from `lamps`, row 0 = north.
    Each lamp adds its pool inside POOL_REACH; edges are zero (the material clamps)."""
    w, h = round(frame.size[0] / frame.res), round(frame.size[1] / frame.res)
    img = np.zeros((h, w, 3), dtype=np.float32)
    x0, y0 = frame.origin
    for lamp in lamps:
        reach = POOL_REACH[lamp.kind]
        c0 = max(0, int((lamp.x - reach - x0) / frame.res))
        c1 = min(w, int((lamp.x + reach - x0) / frame.res) + 1)
        r0 = max(0, int((y0 + frame.size[1] - (lamp.y + reach)) / frame.res))
        r1 = min(h, int((y0 + frame.size[1] - (lamp.y - reach)) / frame.res) + 1)
        if c0 >= c1 or r0 >= r1:
            continue
        xs = x0 + (np.arange(c0, c1) + 0.5) * frame.res - lamp.x
        ys = y0 + frame.size[1] - (np.arange(r0, r1) + 0.5) * frame.res - lamp.y
        dx, dy = np.meshgrid(xs, ys)
        e = _lamp_lux(lamp, dx, dy).astype(np.float32)
        e *= np.clip(1.0 - (dx * dx + dy * dy) / (reach * reach), 0.0, 1.0) ** 2   # fade to 0 at the reach: no seam
        img[r0:r1, c0:c1] += e[..., None] * np.array(lamp.color, dtype=np.float32)
    border = max(1, int(1.0 / frame.res))
    img[:border], img[-border:], img[:, :border], img[:, -border:] = 0.0, 0.0, 0.0, 0.0
    return img


def _encode(lux: np.ndarray) -> np.ndarray:
    """Lux → 8-bit sRGB of lux / POOL_MAX_LUX (sRGB's curve keeps the dim fringes)."""
    v = np.clip(lux / POOL_MAX_LUX, 0.0, 1.0)
    s = np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1 / 2.4) - 0.055)
    return np.round(s * 255).astype(np.uint8)


def write_pools(frame: PoolFrame, lamps, repo_assets: Path, folder: str, stem: str) -> str:
    """Bake and save <folder>/<stem>_<content hash>.png under repo_assets (shared by repeat cooks,
    like the sky); returns its repo path (under assets/)."""
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(_encode(bake_pools(frame, lamps)), "RGB").save(buf, "PNG", compress_level=6)
    data = buf.getvalue()
    out = repo_assets / folder
    path = out / f"{stem}_{hashlib.sha256(data).hexdigest()[:16]}.png"
    if not path.exists():
        out.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    return path.relative_to(repo_assets).as_posix()


DRIVE_LAMP_HEIGHT = 1.82          # m: the lantern's centre on prop_kit.lamp_post (glass 1.68-1.96)
DRIVE_LAMP_LUMENS = 300.0


def drive_lamps(yards, house_lights) -> list[tuple[int, Lamp]]:
    """(lot, lamp) for every drive lantern (yard prop lamp_post) of a home with its porch lights on:
    the same household habit, the same schedule."""
    lit = {hl.lot: hl for hl in house_lights if hl.porch_on}
    out = []
    for y in yards:
        hl = lit.get(y.lot)
        if hl is None:
            continue
        sch = next((l.schedule for l in hl.lamps if l.kind == "wall"), Schedule(ON_DEG[1], 0.0, ALL_NIGHT))
        for p in y.props:
            if p.kind == "lamp_post":
                out.append((y.lot, Lamp(round(p.position[0], 3), round(p.position[1], 3), DRIVE_LAMP_HEIGHT,
                                        DRIVE_LAMP_LUMENS, kelvin_rgb(PORCH_K), sch, "post")))
    return out


def fixture_lamps(streetlights, house_lights, include_houses: bool = True, yards=()) -> list[Lamp]:
    """Dusk-to-dawn lamps: every streetlight, and (include_houses) the porch lights left on and
    those homes' drive lanterns (`yards`)."""
    lamps = [streetlight_lamp(sl) for sl in streetlights]
    if include_houses:
        lamps += [l for hl in house_lights for l in hl.lamps if l.kind == "wall"]
        lamps += [l for _, l in drive_lamps(yards, house_lights)]
    return lamps


def window_lamps(house_lights) -> list[Lamp]:
    return [l for hl in house_lights for l in hl.lamps if l.kind == "window"]
