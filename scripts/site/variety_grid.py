"""A labelled grid of same-framing renders (e.g. one top-down per preset), as web JPEGs.

    .venv/bin/python scripts/site/variety_grid.py -o dist/portfolio/stills/variety_grid --cols 3 \
        out/tops/bryn_mawr_default.png="Bryn Mawr default · October, 3 pm" ...

Writes <out>_1920.jpg and <out>_1200.jpg. Tiles keep their own aspect; a thin gap separates them; each label sits
bottom-left on a dark box, sized to the tile so it stays legible at 1200 wide.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/Helvetica.ttc"
WIDTHS = (1920, 1200)
GAP = 6                  # px between tiles, at 1920 wide
BG = (255, 255, 255)
QUALITY = 88


def grid(tiles: list[tuple[Path, str]], cols: int, width: int) -> Image.Image:
    gap = round(GAP * width / WIDTHS[0])
    tw = (width - gap * (cols - 1)) // cols
    first = Image.open(tiles[0][0])
    th = round(tw * first.height / first.width)
    rows = -(-len(tiles) // cols)
    out = Image.new("RGB", (width, rows * th + gap * (rows - 1)), BG)
    f = ImageFont.truetype(FONT, max(13, tw // 26))
    for i, (path, label) in enumerate(tiles):
        im = Image.open(path).convert("RGB").resize((tw, th), Image.LANCZOS)
        d = ImageDraw.Draw(im, "RGBA")
        pad = f.size // 2
        x, y = pad + 4, th - pad - 4
        x0, y0, x1, y1 = d.textbbox((x, y), label, font=f, anchor="ls")
        d.rectangle((x0 - pad, y0 - pad, x1 + pad, y1 + pad), fill=(0, 0, 0, 170))
        d.text((x, y), label, font=f, fill=(255, 255, 255), anchor="ls")
        r, c = divmod(i, cols)
        out.paste(im, (c * (tw + gap), r * (th + gap)))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tiles", nargs="+", metavar="IMAGE=LABEL")
    ap.add_argument("-o", "--out", type=Path, required=True, help="output path without the _<width>.jpg suffix")
    ap.add_argument("--cols", type=int, default=3)
    a = ap.parse_args(argv)
    tiles = [(Path(t.split("=", 1)[0]), t.split("=", 1)[1]) for t in a.tiles]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for w in WIDTHS:
        p = a.out.parent / f"{a.out.name}_{w}.jpg"
        grid(tiles, a.cols, w).save(p, quality=QUALITY, optimize=True, progressive=True)
        print(p, f"{p.stat().st_size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
