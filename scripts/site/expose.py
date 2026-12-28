"""One exposure lift, the same for every image, applied in linear light: writes lifted copies and reports clipping.

    .venv/bin/python scripts/site/expose.py --ev 0.75 -o out/tops_ev out/tops/*.png

For a set of renders that should read as one series (the preset top-downs), so no image is graded on its own.
Prints, per image, the share of pixels the lift pushes past white; the run fails if any image's 99.9th-percentile
channel value would clip (the lift is too strong for that set).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

CLIP_PERCENTILE = 99.9   # this share of pixels must stay below white after the lift


def to_linear(srgb: np.ndarray) -> np.ndarray:
    s = srgb / 255.0
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def to_srgb(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055) * 255.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("images", type=Path, nargs="+")
    ap.add_argument("--ev", type=float, required=True, help="stops of lift (linear gain 2**ev), the same for every image")
    ap.add_argument("-o", "--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    gain = 2.0 ** a.ev
    for p in a.images:
        lin = to_linear(np.asarray(Image.open(p).convert("RGB")).astype(np.float64)) * gain
        brightest = lin.max(-1)
        if np.percentile(brightest, CLIP_PERCENTILE) >= 1.0:
            raise SystemExit(f"{p}: +{a.ev} EV clips more than {100 - CLIP_PERCENTILE:.1f}% of pixels")
        Image.fromarray(to_srgb(lin).round().astype(np.uint8)).save(a.out / p.name)
        print(f"{p.name}: +{a.ev} EV (x{gain:.3f}), clipped {100 * (brightest >= 1.0).mean():.3f}% of pixels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
