"""roof_slates_03: crop the photographed ridge off all three maps (re-runnable; skips cropped maps).

    .venv/bin/python scripts/assets/crop_roof_slates.py

Poly Haven's roof_slates_03 (2K) has the roof's ridge baked into its top ~7%: a pale flashing
strip and a row of angled capping slates. Tiled up a roof it drew a horizontal line every repeat.
The maps are cropped identically to the slate body:
- course period P from the row autocorrelation of the diffuse's row means (slow shading removed);
- course boundaries on the P-comb where the rows are darkest (the shadow under each course's butts);
- the cut starts at the first boundary below the capping slates and keeps an EVEN number of
  courses: the running bond alternates A/B (joint profiles of courses two apart correlate more than
  of adjacent ones), so an even count wraps bottom-to-top without breaking the bond.
Width is untouched (no resampling): house_materials gives the set its cropped tile height instead,
so a slate keeps its real size.
Both photographed maps also drift slowly down the image (the normal map's green from 103 to 124,
~9 degrees of tilt; the diffuse lighter toward the ridge), which wrapped steps at every repeat:
flatten() removes each map's drift over two-course windows. Prints the measurement each run.
"""
from pathlib import Path

import numpy as np
from PIL import Image

DIR = Path(__file__).resolve().parents[2] / "assets/houses/textures/roof_slates_03"
MAPS = ("roof_slates_03_diff_2k.jpg", "roof_slates_03_nor_gl_2k.jpg", "roof_slates_03_rough_2k.jpg")
SOURCE = 2048            # px: the published square maps
BODY_FROM = 300          # px: rows well below the ridge, used to measure the courses
RIDGE_COURSES = 2        # courses dropped below the first boundary: the capping slates, and the next
                         # (lighter, near the ridge: the wrap's tone step falls from 2.2 to 1.7 band SDs)
COURSES = 26             # even, so the running bond carries across the wrap (27 would fit with one ridge course)


def measure(diffuse: np.ndarray) -> tuple[float, float]:
    rows = diffuse.mean(1)
    body = rows[BODY_FROM:]
    x = (body - np.convolve(body, np.ones(201) / 201, mode="same"))[100:-100]
    ac = np.correlate(x, x, "full")[len(x) - 1:]
    ac /= ac[0]
    guess = 20 + int(np.argmax(ac[20:120]))          # first repeat: one course
    lags, ks = [], []
    for k in range(1, 19):                           # refine through many repeats (parabolic peaks)
        c = int(round(k * guess)); i = c - 6 + int(np.argmax(ac[c - 6:c + 7]))
        y0, y1, y2 = ac[i - 1], ac[i], ac[i + 1]
        lags.append(i + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)); ks.append(k)
    period = float(np.dot(ks, lags) / np.dot(ks, ks))
    sm = np.convolve(rows, np.ones(3) / 3, mode="same")
    comb = lambda phi: np.interp(r := np.arange(phi, len(rows), period), np.arange(len(rows)), sm)[r >= BODY_FROM].mean()
    phases = np.arange(0, period, 0.25)
    return period, float(phases[int(np.argmin([comb(p) for p in phases]))])


def _drift(m: np.ndarray, period: float) -> np.ndarray:
    """Slow drift of row means m: a moving average exactly two courses long (the course structure
    averages out), edges reflected; zero mean."""
    w = int(round(2 * period))
    pad = np.pad(m, w, mode="reflect")
    d = np.convolve(pad, np.ones(w) / w, mode="same")[w:-w]
    return d - d.mean()


def flatten(im: Image.Image, normal: bool, period: float) -> Image.Image:
    """The map without the photograph's slow drift down the rows, which steps at every repeat:
    the roof plane's tilt in a normal map (x and y removed, z renormalized; each channel keeps
    its mean, since overlapping slates do tilt on average), the light's falloff in a diffuse
    (scaled per row, so colours keep their ratios)."""
    a = np.asarray(im.convert("RGB"), dtype=np.float64)
    if normal:
        n = a / 255.0 * 2.0 - 1.0
        for c in (0, 1):
            n[:, :, c] -= _drift(n[:, :, c].mean(1), period)[:, None]
        n[:, :, 2] = np.sqrt(1.0 - np.clip(n[:, :, 0] ** 2 + n[:, :, 1] ** 2, 0.0, 1.0))
        a = (n + 1.0) / 2.0 * 255.0
    else:
        lum = a.mean(2).mean(1)
        a = a * (lum.mean() / (lum.mean() + _drift(lum, period)))[:, None, None]
    return Image.fromarray(np.clip(np.rint(a), 0, 255).astype(np.uint8))


def main() -> None:
    diffuse = np.asarray(Image.open(DIR / MAPS[0]).convert("L"), dtype=float)
    if diffuse.shape[0] != SOURCE:
        print("already cropped:", diffuse.shape); return
    period, phase = measure(diffuse)
    top = round(phase + RIDGE_COURSES * period)
    bottom = round(phase + (RIDGE_COURSES + COURSES) * period)
    print(f"course period {period:.2f} px, first boundary {phase:.2f} px: keep rows {top}..{bottom} "
          f"({bottom - top} px, {COURSES} courses); tile height = {bottom - top}/{SOURCE} of the published 3.0 m")
    for name in MAPS:
        im = Image.open(DIR / name)
        out = im.crop((0, top, im.width, bottom))
        if "_rough_" not in name:                      # roughness is one flat value (house_materials)
            out = flatten(out, "_nor_" in name, period)
        out.save(DIR / name, quality=95)
        print("cropped", name, im.size, "->", (im.width, bottom - top))


main()
