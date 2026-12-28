"""Asphalt cracks: a fine, seamlessly tiling detail texture (value and roughness multipliers) the
pavement's material reads at world scale, gated by road_wear's coarse crack mask (where cracks
are: wheel paths, the centre joint, near the edges, in noisy patches).

What real cracks look like at street-camera height (by eye from street photos, Dec 7): they
meander and jag, branch and fork, taper into hairlines and run 1-5 cm wide; a new crack stops
where it meets an older one (the stress is relieved there), which is what makes block and
alligator cracking read as cells with T-junctions rather than a grid. Sealed cracks carry an
irregular band of dark, glossy tar 5-10 cm wide.

How: seeded random walks on a torus (the tile wraps): heading = a slowly drifting course + a
mean-reverting wiggle + a per-step jag, so a crack holds a direction without loops yet never runs
straight; an occupancy grid ends a walk where it runs into another crack. Alligator blobs are a few
spines with near-right-angle branches that stop on each other (cells). Drawn into masks at TILE_PX
over TILE_M, each crack at its 9 wrapped copies; every blur and noise is periodic (FFT, wide ones at
reduced resolution), so the tile is seamless.
Encoding as road_wear: grey g means a multiplier of CRACK_LO + g/255 * (CRACK_HI - CRACK_LO).
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from .rng import stream

TILE_M = 8.0                 # metres the tile spans (world-scale st, repeating)
TILE_PX = 4096               # ~2 mm per pixel
CRACK_LO, CRACK_HI = 0.0, 1.5
STEP = 0.006                 # m per walk step
OCC_CELL = 0.012             # m: occupancy grid cell (a walk stops on another crack's cell)
OCC_GRACE = 0.05             # m a branch walks before it can stop on its parent
# A walk's heading = a slowly drifting course + a mean-reverting wiggle + a per-step jag. Nothing
# accumulates curvature, so cracks hold a direction (no loops) yet never run straight.
JAG = 0.22                   # rad: per-step jag (not accumulated)
WIGGLE = 0.35                # rad: std of the wiggle round the course
WIGGLE_LEN = 0.12            # m: how quickly the wiggle reverts (its wavelength scale)
DRIFT = 0.25                 # rad per sqrt(m): how the course itself bends over metres
# Size classes (Sam, Dec 7: "some big cracks, some small"): a few long majors, more medium cracks,
# many fine hairline networks. Widths are at a crack's widest, x the 0.6-1.4 width noise.
MAJORS = (2, 3)              # per tile: long, wide, often sealed
MAJOR_LEN = (5.0, 9.0)       # m
MAJOR_WIDTH = (0.026, 0.034) # m: 1.6-4.8 cm
MAJOR_SEALED = 0.5
MAJOR_SEAL_WIDTH = (0.07, 0.11)   # m: wider tar bands (x1.6 in the coarse read)
MAJOR_BRANCH_PER_M = 0.35   # majors run mostly as one long line (a sealed, branchy one read as a tree)
TRUNKS = (8, 12)             # medium cracks per tile
TRUNK_LEN = (1.0, 3.0)       # m
TRUNK_WIDTH = (0.008, 0.018) # m: 0.5-2.5 cm
TRANSVERSE = (2, 3)          # long jagged thermal cracks per tile (more jag, less drift), medium width
TRANSVERSE_LEN = (3.0, 7.0)
CRAZE = (6, 9)               # fine hairline networks per tile
CRAZE_R = (0.25, 0.6)        # m
CRAZE_WALKS = (6, 12)        # per network
CRAZE_WIDTH = (0.0025, 0.005)
CRAZE_BRANCH_PER_M = 6.0
BRANCH_PER_M = 1.2           # branches per metre of trunk
BRANCH_TURN = (0.45, 1.1)    # rad off the parent
ALLIGATOR = (2, 3)           # block-cracked blobs per tile
ALLIGATOR_R = (0.6, 1.1)     # m
ALLIGATOR_SPINES = (5, 8)    # long walks across a blob; cells branch off them at near right angles
ALLIGATOR_BRANCH_PER_M = 9.0
ALLIGATOR_TURN = (1.2, 1.9)  # rad
HAIRLINE = 0.0025            # m: tips taper down to this
SEALED = 0.3                 # share of medium and thermal cracks (with their branches) sealed with tar
SEAL_WIDTH = (0.05, 0.10)    # m
OPEN_VALUE, OPEN_ROUGH = 0.30, 1.18      # open crack: deep shadow, dusty
SEALED_CRACK_VALUE = 0.55                # the crack line under the tar
SEAL_VALUE, SEAL_ROUGH = 0.50, 0.55      # tar: darker, glossy
HALO_VALUE = 0.90                        # ravelled, dusty edge either side of an open crack
HALO = 0.012                             # m: halo blur


@dataclass(frozen=True)
class Sample:
    """One read of the tile in the material: world size `size` x TILE_M (a larger read has bigger
    cracks), turned `angle` degrees (rotate2d), shifted `offset` (tile units), shown where its own
    world noise (`freq` cycles/m, `phase`) is on, at `strength` (the fine read is fainter: its
    shrunken majors would read as a pattern). Sizes are no multiples of one another, so the reads
    never line up and the tile's period doesn't show (test_road_cracks measures it)."""
    size: float
    angle: float
    offset: tuple[float, float]
    freq: float
    phase: float
    strength: float = 1.0


SAMPLES = (
    Sample(1.0, 17.0, (0.0, 0.0), 1 / 7.0, 0.11),            # the tile at its drawn size
    Sample(0.43, 41.0, (0.31, 0.77), 1 / 4.0, 0.37, 0.6),    # fine: hairline crazing, narrow cracks
    Sample(1.6, -67.0, (0.58, 0.13), 1 / 11.0, 0.73),        # coarse: the big cracks and wide tar
)


def sample_uv(s: Sample, xy: np.ndarray) -> np.ndarray:
    """Tile uv of world points `xy` (n, 2) for read `s`, as the material computes it (scale, then
    rotate2d, which turns clockwise, then shift), up to a constant shift."""
    uv = np.asarray(xy, dtype=np.float64) / (TILE_M * s.size)
    a = math.radians(s.angle)
    c, sn = math.cos(a), math.sin(a)
    return np.stack([uv[:, 0] * c + uv[:, 1] * sn, -uv[:, 0] * sn + uv[:, 1] * c], axis=1) + s.offset


def composite(tile: np.ndarray, xy: np.ndarray, samples=SAMPLES) -> np.ndarray:
    """The material's crack multiplier at world points `xy` where every read is fully on (the worst
    case for repeats): the product of each read's multiplier. `tile` is a baked uint8 channel."""
    m = CRACK_LO + tile.astype(np.float64) / 255 * (CRACK_HI - CRACK_LO)
    out = np.ones(len(xy))
    n = tile.shape[0]
    for s in samples:
        uv = sample_uv(s, xy) % 1.0
        out *= 1 + (m[((1 - uv[:, 1]) * n).astype(int) % n, (uv[:, 0] * n).astype(int) % n] - 1) * s.strength
    return out


@dataclass
class Crack:
    """A drawn polyline (tile metres, unwrapped: drawing wraps it) and its width at each point."""
    pts: list[tuple[float, float]]
    widths: list[float]
    seal: float              # tar band width (m) at its widest; 0: open
    kind: str                # major | trunk | transverse | alligator | craze | branch

    @property
    def sealed(self) -> bool:
        return self.seal > 0


def _walk(out, r, occ, ident, x, y, heading, length, w0, seal, kind, jag, drift, branch_per_m,
          turn, depth, region=None, grace=0.0) -> None:
    """One crack from (x, y): append it, and every branch it forks, to `out`. It stops at its
    length, on another crack's cell of `occ` (after `grace` metres), or on leaving `region`."""
    n_occ = occ.shape[0]
    course, dev = heading, 0.0
    pts, widths = [(x, y)], []
    steps = max(2, int(length / STEP))
    wnoise = 1.0
    keep = math.exp(-STEP / WIGGLE_LEN)
    mine: set[tuple[int, int]] = set()
    forks: dict[int, int] = {}                          # branch ident -> the step it forked at
    for i in range(steps):
        s = i / steps
        taper = math.sin(math.pi * (0.04 + 0.96 * s)) ** 0.6 if kind != "branch" else (1 - s) ** (0.3 if region else 0.8)
        wnoise = min(1.4, max(0.6, wnoise + r.gauss(0, 0.05)))
        widths.append(max(HAIRLINE, w0 * taper * wnoise))
        course += r.gauss(0, drift) * math.sqrt(STEP)
        dev = dev * keep + r.gauss(0, WIGGLE * math.sqrt(1 - keep * keep))
        h = course + dev + r.gauss(0, jag)
        x, y = x + STEP * math.cos(h), y + STEP * math.sin(h)
        pts.append((x, y))
        if region is not None and math.hypot(x - region[0], y - region[1]) > region[2]:
            break
        cell = (int(x / OCC_CELL) % n_occ, int(y / OCC_CELL) % n_occ)
        owner = occ[cell]
        near_fork = owner in forks and (i - forks[owner]) * STEP < 2 * OCC_GRACE
        if owner and owner != ident and i * STEP > grace and cell not in mine and not near_fork:
            break                                       # ran into another crack: stop there
        if not owner:
            occ[cell] = ident
            mine.add(cell)
        if depth < (4 if region else 3) and r.random() < branch_per_m * STEP and 0.05 < s < 0.9:
            child_len = max(length * (1 - s), 0.3) * r.uniform(0.3, 0.8)
            forks[ident * 7 + len(pts)] = i
            _walk(out, r, occ, ident * 7 + len(pts), x, y, course + r.uniform(*turn) * r.choice((-1, 1)), child_len,
                  (max(widths[-1], 0.007 if kind == "alligator" else HAIRLINE) * r.uniform(0.6, 0.9) if region
                   else max(widths[-1], 0.004) * r.uniform(0.45, 0.8)), seal, "branch", jag, drift,
                  branch_per_m * (0.9 if region else 0.5), turn, depth + 1, region, OCC_GRACE)
    widths.append(HAIRLINE)
    out.append(Crack(pts, widths, seal, kind))


def crack_paths(seed: int) -> list[Crack]:
    """Every crack in the tile (majors, alligator walks, medium and thermal cracks, hairline networks;
    a branch before its parent), in walk order: each class stops on the ones before it."""
    r = stream(seed, "road_cracks")
    n_occ = int(round(TILE_M / OCC_CELL))
    occ = np.zeros((n_occ, n_occ), dtype=np.int64)
    out: list[Crack] = []
    ident = [1]

    def run(*a, **kw):
        ident[0] += 1
        _walk(out, r, occ, ident[0] * 1000003, *a, **kw)

    def seal(share, widths):
        return r.uniform(*widths) if r.random() < share else 0.0

    for _ in range(r.randint(*MAJORS)):                  # majors first: everything else stops on them
        run(r.uniform(0, TILE_M), r.uniform(0, TILE_M), r.uniform(0, 2 * math.pi), r.uniform(*MAJOR_LEN),
            r.uniform(*MAJOR_WIDTH), seal(MAJOR_SEALED, MAJOR_SEAL_WIDTH), "major", JAG, DRIFT * 0.8,
            MAJOR_BRANCH_PER_M, BRANCH_TURN, 0)
    for _ in range(r.randint(*ALLIGATOR)):               # block-cracked blobs next: the medium cracks stop on them
        cx, cy, rad = r.uniform(0, TILE_M), r.uniform(0, TILE_M), r.uniform(*ALLIGATOR_R)
        course = r.uniform(0, math.pi)                      # its spines run roughly one way (along a wheel path)
        for _ in range(r.randint(*ALLIGATOR_SPINES)):
            off = r.uniform(-0.7, 0.7) * rad
            c = course + r.gauss(0, 0.2)
            half = 0.98 * math.sqrt(rad * rad - off * off)      # a chord of the blob, starting inside it
            sx, sy = cx - math.cos(c) * half - math.sin(c) * off, cy - math.sin(c) * half + math.cos(c) * off
            run(sx, sy, c, 2 * half, r.uniform(0.006, 0.014), 0.0, "alligator", JAG * 1.2, DRIFT,
                ALLIGATOR_BRANCH_PER_M, ALLIGATOR_TURN, 1, region=(cx, cy, rad * 1.05), grace=0.3)
    for _ in range(r.randint(*TRUNKS)):
        run(r.uniform(0, TILE_M), r.uniform(0, TILE_M), r.uniform(0, 2 * math.pi), r.uniform(*TRUNK_LEN),
            r.uniform(*TRUNK_WIDTH), seal(SEALED, SEAL_WIDTH), "trunk", JAG, DRIFT, BRANCH_PER_M, BRANCH_TURN, 1)
    for _ in range(r.randint(*TRANSVERSE)):
        run(r.uniform(0, TILE_M), r.uniform(0, TILE_M), r.uniform(0, 2 * math.pi), r.uniform(*TRANSVERSE_LEN),
            r.uniform(*TRUNK_WIDTH), seal(SEALED, SEAL_WIDTH), "transverse", JAG * 1.5, DRIFT * 0.5,
            BRANCH_PER_M * 0.4, BRANCH_TURN, 1)
    for _ in range(r.randint(*CRAZE)):                   # fine hairline networks, last: they stop on everything
        cx, cy, rad = r.uniform(0, TILE_M), r.uniform(0, TILE_M), r.uniform(*CRAZE_R)
        for _ in range(r.randint(*CRAZE_WALKS)):
            a, d = r.uniform(0, 2 * math.pi), rad * math.sqrt(r.random())
            run(cx + d * math.cos(a), cy + d * math.sin(a), r.uniform(0, 2 * math.pi), r.uniform(0.15, 0.6),
                r.uniform(*CRAZE_WIDTH), 0.0, "craze", JAG * 1.3, DRIFT, CRAZE_BRANCH_PER_M, ALLIGATOR_TURN, 2,
                region=(cx, cy, rad), grace=0.02)
    return out


def _draw(img: Image.Image, cracks: list[Crack], width_of) -> None:
    """Draw each crack's segments (width_of(crack, i) metres) at the 9 wrapped copies that touch the tile."""
    d = ImageDraw.Draw(img)
    s = TILE_PX / TILE_M
    for c in cracks:
        p = np.asarray(c.pts) * s
        lo, hi = p.min(axis=0), p.max(axis=0)
        for ox in (-TILE_PX, 0, TILE_PX):
            for oy in (-TILE_PX, 0, TILE_PX):
                if hi[0] + ox < -50 or lo[0] + ox > TILE_PX + 50 or hi[1] + oy < -50 or lo[1] + oy > TILE_PX + 50:
                    continue
                q = p + (ox, oy)
                for i in range(len(q) - 1):
                    w = width_of(c, i) * s
                    if w <= 0:
                        continue
                    (x0, y0), (x1, y1) = q[i], q[i + 1]
                    d.line((x0, y0, x1, y1), fill=255, width=max(1, int(round(w))))
                    if w > 2.5:
                        h = w / 2
                        d.ellipse((x1 - h, y1 - h, x1 + h, y1 + h), fill=255)


def _fft_blur(a: np.ndarray, sigma_px: float) -> np.ndarray:
    """Periodic Gaussian blur (FFT): what leaves one edge enters the opposite one."""
    fy, fx = np.fft.fftfreq(a.shape[0]), np.fft.rfftfreq(a.shape[1])
    gy, gx = (np.exp(-2 * (math.pi * sigma_px * f) ** 2) for f in (fy, fx))
    return np.fft.irfft2(np.fft.rfft2(a) * gy[:, None] * gx[None, :], s=a.shape).astype(np.float32)


def _up(small: np.ndarray, f: int) -> np.ndarray:
    """Periodic bilinear upsample by `f` (pixel centres kept)."""
    if f == 1:
        return small
    pad = np.pad(small, 1, mode="wrap")
    big = np.asarray(Image.fromarray(pad.astype(np.float32), "F").resize((pad.shape[1] * f, pad.shape[0] * f), Image.BILINEAR))
    return big[f:-f, f:-f]


def _scale(sigma_px: float) -> int:
    """How far a blur of sigma_px can work below full resolution and lose nothing visible."""
    f = 1
    while f < 16 and sigma_px / (2 * f) >= 1.5:
        f *= 2
    return f


def _blur(a: np.ndarray, sigma_px: float) -> np.ndarray:
    """Periodic Gaussian blur; wide ones run at a reduced resolution (block mean, FFT, upsample)."""
    f = _scale(sigma_px)
    n = a.shape[0] // f
    small = a.reshape(n, f, n, f).mean(axis=(1, 3)) if f > 1 else a
    return _up(_fft_blur(small, sigma_px / f), f)


def _noise(g: np.random.Generator, cell_px: float) -> np.ndarray:
    """Periodic smooth noise in about [-1, 1], features ~cell_px."""
    f = _scale(cell_px / 2.5)
    n = _up(_fft_blur(g.standard_normal((TILE_PX // f, TILE_PX // f)), cell_px / 2.5 / f), f)
    return n / (np.abs(n).max() or 1.0)


def bake(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(value, rough) multiplier tiles, uint8, TILE_PX square, seamless."""
    cracks = crack_paths(seed)
    px = TILE_M / TILE_PX

    def mask(sel, width_of):
        img = Image.new("L", (TILE_PX, TILE_PX), 0)
        _draw(img, [c for c in cracks if sel(c)], width_of)
        return np.asarray(img, dtype=np.float32) / 255.0

    rs = stream(seed, "road_cracks:seal")
    seal_w = {}
    for c in cracks:                                    # tar band: its own width, swelling and thinning along the crack
        base, v, ws = c.seal, 1.0, []
        for _ in c.widths:
            v = min(1.5, max(0.55, v + rs.gauss(0, 0.04)))
            ws.append(base * v)
        seal_w[id(c)] = ws
    seal = mask(lambda c: c.sealed, lambda c, i: max(seal_w[id(c)][i] * min(1.0, 3 * c.widths[i] / max(c.widths)),
                                                     c.widths[i] * 2.5))
    line = _blur(mask(lambda c: True, lambda c, i: c.widths[i]), 0.6)
    g = np.random.default_rng(stream(seed, "road_cracks:edge").getrandbits(32))
    edge = _noise(g, 0.05 / px) * 0.45 + _noise(g, 0.012 / px) * 0.2
    seal = (_blur(seal, 0.015 / px) + edge > 0.5).astype(np.float32)
    seal = _blur(seal, 0.8)
    halo = np.clip(_blur(line, HALO / px) * 3.0, 0, 1) * (1 - seal)
    under_seal = seal > 0.5
    crack_v = np.where(under_seal, SEALED_CRACK_VALUE / SEAL_VALUE, OPEN_VALUE)
    value = (1 + (HALO_VALUE - 1) * halo) * (1 + (SEAL_VALUE - 1) * seal) * (1 + (crack_v - 1) * line)
    rough = (1 + (SEAL_ROUGH - 1) * seal) * (1 + (OPEN_ROUGH - 1) * line * (1 - seal))
    enc = lambda m: np.clip(np.round((m - CRACK_LO) / (CRACK_HI - CRACK_LO) * 255), 0, 255).astype(np.uint8)
    return enc(value), enc(rough)


def write_tile(seed: int, folder: Path) -> tuple[Path, Path]:
    """The seed's (value, rough) crack tiles as PNGs in `folder`, baked only if missing: the name
    carries the seed and a hash of this module's source, so a code change bakes anew and repeat
    cooks reuse the files (the bake takes ~2 s)."""
    key = hashlib.sha256(f"{seed}:".encode() + Path(__file__).read_bytes()).hexdigest()[:16]
    paths = tuple(folder / f"road_cracks_{kind}_{key}.png" for kind in ("value", "rough"))
    if not all(q.exists() for q in paths):
        folder.mkdir(parents=True, exist_ok=True)
        for img, q in zip(bake(seed), paths):
            tmp = q.with_name(f".{q.name}.{os.getpid()}.tmp")
            Image.fromarray(img, "L").save(tmp, "PNG", compress_level=6)
            tmp.replace(q)
    return paths
