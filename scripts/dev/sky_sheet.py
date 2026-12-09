"""Contact sheet of the sky dome: lat-long and a fisheye looking up, per hour and cloud cover.

    .venv/bin/python scripts/dev/sky_sheet.py -o out/pr-media/sky_sheet.png [--width 1024] [--seed 0]

Rows of hours × covers: each tile is metered for its own hour (environment.karma_exposure, the
exposure the renders use), so night is brightened like a night render. The last row is one
cover at every hour at a single fixed exposure (the first hour's), so night reads as night.
Then a Reinhard curve and sRGB. The fisheye is equidistant, zenith in the middle, north up, east left (a sky
seen from below). Pure numpy + Pillow, no Houdini.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from neighborhood import sky  # noqa: E402
from neighborhood.environment import karma_exposure, plan_environment  # noqa: E402
from neighborhood.params import LayoutParams  # noqa: E402


def to_display(img: np.ndarray, env, ev100: float | None = None) -> np.ndarray:
    """ev100: a fixed exposure; None meters for env's own hour."""
    x = img * env.sky_intensity * 2.0 ** karma_exposure(env.exposure_ev100 if ev100 is None else ev100)
    x = x / (1 + x)
    x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.clip(x, 0, None), 1 / 2.4) - 0.055)
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def fisheye(img: np.ndarray, size: int) -> np.ndarray:
    """Equidistant fisheye of the upper half, looking up: north at the top, east on the left."""
    h, w, _ = img.shape
    v, u = np.mgrid[0:size, 0:size] + 0.5
    x, y = (u / size) * 2 - 1, 1 - (v / size) * 2
    r = np.hypot(x, y)
    theta = r * math.pi / 2                       # zenith angle
    az = np.arctan2(-x, y)                        # east (−x on screen) at +90°
    e, n, z = np.sin(theta) * np.sin(az), np.sin(theta) * np.cos(az), np.cos(theta)
    lx, ly, lz = e, z, -n                         # world (e, n, up) → dome local (sky.grid)
    lon, lat = np.arctan2(lx, lz), np.arcsin(np.clip(ly, -1, 1))
    col = np.clip(((math.pi - lon) / (2 * math.pi) * w).astype(int), 0, w - 1)
    row = np.clip(((math.pi / 2 - lat) / math.pi * h).astype(int), 0, h - 1)
    out = img[row, col]
    out[r > 1] = 0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--width", type=int, default=sky.WIDTH)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hours", default="15,18.5")
    ap.add_argument("--covers", default="0,0.3,0.7,1")
    ap.add_argument("--month", type=int, default=10)
    ap.add_argument("--fixed-cover", type=float, default=0.7, help="the fixed-exposure row's cover")
    a = ap.parse_args()
    hours = [float(h) for h in a.hours.split(",")]
    covers = [float(c) for c in a.covers.split(",")]
    ll_w, fe = 512, 256
    cell_w, cell_h = ll_w + fe + 12, max(ll_w // 4, fe) + 22
    tiles = [(i, j, hour, cover, None) for i, hour in enumerate(hours) for j, cover in enumerate(covers)]
    fixed = plan_environment(LayoutParams(seed=a.seed, month=a.month, day=15, hour=hours[0])).exposure_ev100
    tiles += [(len(hours), j, hour, a.fixed_cover, fixed) for j, hour in enumerate(hours)]
    sheet = Image.new("RGB", (cell_w * max(len(covers), len(hours)), cell_h * (len(hours) + 1)), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    for i, j, hour, cover, ev in tiles:
        env = plan_environment(LayoutParams(seed=a.seed, month=a.month, day=15, hour=hour, cloud_cover=cover))
        t = time.perf_counter()
        img = sky.sky_image(env.sun_azimuth_deg, env.sun_elevation_deg, cover, env.ground_radiance,
                            width=a.width, seed=a.seed, haze_distance=env.haze_distance)
        dt = time.perf_counter() - t
        upper = Image.fromarray(to_display(img, env, ev)[: a.width // 4]).resize((ll_w, ll_w // 4), Image.LANCZOS)
        eye = Image.fromarray(to_display(fisheye(img, fe * 2), env, ev)).resize((fe, fe), Image.LANCZOS)
        x0, y0 = j * cell_w, i * cell_h
        sheet.paste(upper, (x0 + 4, y0 + 20 + (fe - ll_w // 4) // 2))
        sheet.paste(eye, (x0 + ll_w + 8, y0 + 20))
        how = f"fixed EV {ev:.1f}" if ev is not None else f"metered EV {env.exposure_ev100:.1f}"
        draw.text((x0 + 4, y0 + 4), f"{hour:g} h  el {env.sun_elevation_deg:.1f}°  cover {cover:g}  {how}  ({dt:.2f} s)",
                  fill=(230, 230, 230))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
