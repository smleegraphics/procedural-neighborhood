"""Measure each fetched Rocketbox avatar's skin tone from its face texture (docs/design/agents-people.md).

    .venv/bin/python scripts/assets/inventory_rocketbox.py            # table to stdout
    .venv/bin/python scripts/assets/inventory_rocketbox.py --json out.json

Skin colour = median of the head colour texture's nose/forehead window (x 40-60 %, y 26-40 % of
the standard Rocketbox head layout: above the mouth, so beards don't count), keeping pixels
between the 25th and 95th lightness percentile (drops brows, eyes, nostrils and highlights).
Converted sRGB -> CIELAB (D65), then the Individual Typology Angle ITA = atan((L* - 50) / b*)
in degrees, banded as in Chardon et al. 1991: very light > 55, light 41-55, intermediate 28-41,
tan 10-28, brown -30-10, dark < -30. These are texture albedos, not skin measured under a
lamp, so the bands rank the avatars against each other; they aren't absolute.
Avatars with a single combined texture (no head texture) are reported as not measured.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AVATARS = ROOT / "assets" / "agents" / "rocketbox" / "Assets" / "Avatars"
WINDOW = (0.26, 0.40, 0.40, 0.60)          # y0, y1, x0, x1 as shares of the head texture
TRIM = (25, 95)                            # lightness percentiles kept
ITA_BANDS = ((55, "very light"), (41, "light"), (28, "intermediate"), (10, "tan"), (-30, "brown"), (-math.inf, "dark"))


def read_tga(path: Path) -> np.ndarray:
    """Uncompressed true-colour TGA (all Rocketbox textures) -> RGB uint8, top row first."""
    b = path.read_bytes()
    if b[2] != 2 or b[1] != 0:
        raise ValueError(f"{path}: not an uncompressed true-colour TGA")
    w, h, bpp, desc = b[12] | b[13] << 8, b[14] | b[15] << 8, b[16], b[17]
    n = bpp // 8
    a = np.frombuffer(b, np.uint8, w * h * n, 18 + b[0]).reshape(h, w, n)[:, :, [2, 1, 0]]
    return a if desc & 0x20 else a[::-1]


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    c = rgb / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def ita_band(ita: float) -> str:
    return next(name for lo, name in ITA_BANDS if ita > lo)


def measure(avatar: Path) -> dict:
    heads = sorted((avatar / "Textures").glob("*_head_color*.tga"))
    out = {"avatar": avatar.name, "group": avatar.parent.name}
    if not heads:
        return out | {"measured": False}
    a = read_tga(heads[0])
    step = max(1, a.shape[0] // 256)
    a = a[::step, ::step].astype(float)
    h, w, _ = a.shape
    y0, y1, x0, x1 = WINDOW
    px = a[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)].reshape(-1, 3)
    lab = srgb_to_lab(px)
    lo, hi = np.percentile(lab[:, 0], TRIM)
    keep = (lab[:, 0] >= lo) & (lab[:, 0] <= hi)
    L, _, bb = np.median(lab[keep], 0)
    ita = math.degrees(math.atan2(L - 50, bb))
    return out | {"measured": True, "rgb": [int(v) for v in np.median(px[keep], 0)], "L": round(float(L), 1),
                  "b": round(float(bb), 1), "ita": round(ita, 1), "band": ita_band(ita)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    if not AVATARS.is_dir():
        raise SystemExit(f"{AVATARS} missing: run scripts/assets/fetch_rocketbox.py first")
    rows = [measure(d) for d in sorted(p for p in AVATARS.glob("*/*") if p.is_dir())]
    for r in rows:
        print(f"{r['group']:<12}{r['avatar']:<20}" + (f"L*={r['L']:5.1f}  ITA={r['ita']:6.1f}  {r['band']}" if r["measured"] else "not measured"))
    if a.json:
        a.json.write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
