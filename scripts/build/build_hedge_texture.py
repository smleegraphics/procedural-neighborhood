"""Bake a seamless leafy hedge texture set (colour, normal, roughness) from Poly Haven's shrub_04
leaf atlas (CC0). Neither Poly Haven nor ambientCG has a CC0 live-hedge texture (Dec 6).

    ../hython-props-models.sh scripts/build/build_hedge_texture.py [--downloads ../downloads]

Re-runnable and seeded (the same files every run). hython only for PIL. The downloads are
untrusted data: images are only read. Writes assets/yards/textures/hedge_leaves/ and prints the
colour map's linear mean and roughness percentiles for boundary_usd.BOUNDARY_TEXTURES.

How: the atlas is a sheet of leaves on padding, and a bark strip along its right edge whose
alpha is opaque too. Leaves are islands in the alpha; opaque alpha running unbroken from the
atlas's edge is bark (leaf_mask), not a leaf. STAMPS windows of
it, each rotated and scaled at random, are laid back to front on a SIZE canvas, wrapping at the
edges so the tile repeats without a seam. Deeper layers are darker (light falls off inside a
hedge); a height map (each stamp's depth where its leaves cover) gives the normal map; roughness
is stamped alongside the colour. Gaps show the dark interior. Windows whose leaves are more red
than green (the atlas's dead leaves) are skipped: a clipped hedge is live leaves.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "assets/yards/textures/hedge_leaves"
SIZE = 1024
STAMPS = 1600
WINDOW = (150, 280)          # px: atlas window sides (a few leaves each)
SCALE = (0.55, 0.95)
DEPTH_DARK = 0.45            # the deepest layer's brightness relative to the front
INTERIOR = (0.010, 0.016, 0.006)   # linear colour of the gaps (shadowed twigs)
NORMAL_STRENGTH = 6.0
SEED = 20261206


def _srgb_to_lin(a):
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(a):
    a = np.clip(a, 0, 1)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)


def _paste_wrapped(canvas, layer, mask, x, y):
    """canvas[...] = mix(canvas, layer, mask) at (x, y), wrapping round the tile's edges."""
    h, w = mask.shape
    for dy in (0, -SIZE):
        for dx in (0, -SIZE):
            x0, y0 = x + dx, y + dy
            cx0, cy0 = max(0, x0), max(0, y0)
            cx1, cy1 = min(SIZE, x0 + w), min(SIZE, y0 + h)
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            sl = (slice(cy0, cy1), slice(cx0, cx1))
            ls = (slice(cy0 - y0, cy1 - y0), slice(cx0 - x0, cx1 - x0))
            m = mask[ls][..., None] if canvas.ndim == 3 else mask[ls]
            canvas[sl] = canvas[sl] * (1 - m) + layer[ls] * m


def leaf_mask(alpha: np.ndarray) -> np.ndarray:
    """The atlas's leaves: its alpha less any opaque run that reaches the right or left edge of a
    row (the bark strip). A leaf is an island with padding round it, so it never touches an edge."""
    solid = alpha > 0.5
    from_right = np.cumprod(solid[:, ::-1], axis=1)[:, ::-1].astype(bool)
    from_left = np.cumprod(solid, axis=1).astype(bool)
    return np.where(from_right | from_left, 0.0, alpha)


def bake(src: Path) -> dict:
    load = lambda n, mode: np.asarray(Image.open(src / f"shrub_04_{n}_1k.jpg").convert(mode), dtype=np.float64) / 255  # noqa: E731
    diff, alpha, rough = _srgb_to_lin(load("diff", "RGB")), leaf_mask(load("alpha", "L")), load("rough", "L")
    rng = np.random.default_rng(SEED)
    color = np.ones((SIZE, SIZE, 3)) * np.asarray(INTERIOR)
    height = np.zeros((SIZE, SIZE))
    rgh = np.full((SIZE, SIZE), 0.9)
    H, W = alpha.shape
    for i in range(STAMPS):
        depth = i / (STAMPS - 1)                     # 0 = deepest, 1 = front
        while True:
            s = int(rng.integers(*WINDOW))
            x, y = int(rng.integers(0, W - s)), int(rng.integers(0, H - s))
            win = alpha[y:y + s, x:x + s]
            if win.mean() > 0.2:                     # a window with leaves in it, and they're green
                leaf = diff[y:y + s, x:x + s][win > 0.5]
                r, g, _ = leaf.mean(axis=0)
                if g >= r:                           # the atlas's dead, red-brown leaves left out
                    break
        ang, sc = float(rng.uniform(0, 360)), float(rng.uniform(*SCALE))
        n = max(8, int(s * sc))

        def tr(a, mode):
            im = Image.fromarray(np.uint8(np.clip(a, 0, 1) * 255), mode)
            return np.asarray(im.resize((n, n), Image.BILINEAR).rotate(ang, Image.BILINEAR, expand=True),
                              dtype=np.float64) / 255
        m = tr(alpha[y:y + s, x:x + s], "L")
        m = np.clip((m - 0.35) / 0.3, 0, 1)            # crisp leaf edges, no padding fringe
        c = _srgb_to_lin(tr(_lin_to_srgb(diff[y:y + s, x:x + s]), "RGB"))
        r = tr(rough[y:y + s, x:x + s], "L")
        shade = DEPTH_DARK + (1 - DEPTH_DARK) * depth
        px, py = int(rng.integers(0, SIZE)), int(rng.integers(0, SIZE))
        _paste_wrapped(color, c * shade, m, px, py)
        _paste_wrapped(height, np.full(m.shape, depth), m, px, py)
        _paste_wrapped(rgh, r, m, px, py)
    # normal from the height map (central differences, wrapped: seamless), OpenGL (+Y up)
    gx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * NORMAL_STRENGTH
    gy = (np.roll(height, 1, 0) - np.roll(height, -1, 0)) * NORMAL_STRENGTH
    nrm = np.dstack([-gx, -gy, np.ones_like(gx)])
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.uint8(np.round(_lin_to_srgb(color) * 255))).save(OUT / "hedge_leaves_diff_1k.jpg", quality=92)
    Image.fromarray(np.uint8(np.round((nrm * 0.5 + 0.5) * 255))).save(OUT / "hedge_leaves_nor_gl_1k.jpg", quality=95)
    Image.fromarray(np.uint8(np.round(np.clip(rgh, 0, 1) * 255)), "L").save(OUT / "hedge_leaves_rough_1k.jpg", quality=95)
    saved = _srgb_to_lin(np.asarray(Image.open(OUT / "hedge_leaves_diff_1k.jpg").convert("RGB"), dtype=np.float64) / 255)
    rs = np.asarray(Image.open(OUT / "hedge_leaves_rough_1k.jpg"), dtype=np.float64) / 255
    return {"mean": tuple(round(float(v), 4) for v in saved.reshape(-1, 3).mean(0)),
            "rough_p2_p98": tuple(round(float(v), 3) for v in np.percentile(rs, [2, 98])),
            "seam": round(float(np.abs(saved[0] - saved[-1]).mean() + np.abs(saved[:, 0] - saved[:, -1]).mean()), 4),
            "inside": round(float(np.abs(np.diff(saved, axis=0)).mean() * 2), 4)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--downloads", type=Path, default=REPO.parent / "downloads")
    a = ap.parse_args(argv)
    print(bake(a.downloads / "polyhaven-props" / "shrub_04"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
