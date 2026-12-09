"""Clipped hedges (formal privet or boxwood) as a volume of leaves: per hedge kind a few segment
prototypes, instanced along each run (boundary_usd), around a dark lumpy body.

Why a volume (Dec 6, three close-ups): a smooth body with one layer of leaves lying on it reads
as leaves on top of a mesh, however dense. A clipped hedge is a 10-20 cm shell of leaves at all
angles, denser and lighter toward the outside, over shadowed twigs, with a lumpy silhouette and
patches of new and old growth. So:

- Shell: leaves scattered through SHELL metres under the outer surface, at random orientations,
  denser toward the outside (depth = SHELL x r^DEPTH_BIAS). Opaque 6-triangle ovals, no alpha
  cut-outs (cut-out opacity costs extra in Isaac RTX).
- Silhouette: the outer surface is the hedge profile pushed out and in by low-frequency noise
  (LUMP metres, wavelengths LUMP_WAVE) in the segment's own frame, faded to zero over TAPER at
  each end so neighbouring segments meet; the 1 m segment has SEG_VARIANTS noise variants, picked
  per instance, so the bulges don't repeat every metre.
- Colour, through the per-point `tint` primvar the hedge material already reads (no new graph):
  leaves grow in clumps; a clump's tone is lighter and yellower new growth toward the top and
  outside, darker old growth elsewhere; each leaf is darkened with depth (fake occlusion).
- Twigs: some clumps carry a thin twig from the interior toward them, dark brown.
- Body (per run, boundary_usd): the swept body inset BODY_INSET with its own lumps, darkened:
  the shadowed interior seen through the gaps.

layout(line, seed) places segments evenly from each straight piece's start to its end,
overlapping, never stretched. Pure numpy; seeded; tested.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

import numpy as np
import shapely

from .boundary_geometry import _segments, hedge_profile
from .prop_kit import Part

LEAF_LEN, LEAF_W = 0.032, 0.015        # metres: privet leaves are 2-5 cm
LEAF_DENSITY = 3200                    # leaves per m^2 of the outer surface (through the whole shell)
SHELL = 0.15                           # metres: the leafy shell's thickness
DEPTH_BIAS = 2.0                       # depth = SHELL x r^bias: >1 puts more leaves near the outside
DEPTH_DARK = 0.7                       # share of brightness a leaf at the shell's inside loses
CLUMP_DENSITY = 45                     # clumps per m^2: patches of growth sharing a tone
CLUMP_SPREAD = 0.07                    # metres: a clump's leaves scatter this much (1 sigma) on the surface
NEW_GROWTH = np.array([1.30, 1.30, 0.95])   # tint of fresh growth (lighter, yellower)
OLD_GROWTH = np.array([0.80, 0.85, 0.80])   # tint of old growth
TWIG_SHARE = 0.35                      # share of clumps with a twig
TWIG_TINT = np.array([0.55, 0.32, 0.22])    # x the leaf tile: dark brown
TWIG_R = 0.0035                        # metres: twig radius
LUMP = 0.05                            # metres: the silhouette's bulges and sags (+-)
LUMP_WAVE = (0.35, 0.9)                # metres: their wavelengths
TAPER = 0.2                            # metres: the lumps fade to zero this close to a segment's ends
SEG_VARIANTS = 3                       # noise variants of the 1 m segment
LEAF_UV = 0.05                         # a leaf's patch of the 0.6 m leaf tile, in tile repeats
SEGMENT_LENGTHS = (1.0, 0.25)          # metres: long segments, and short ones for short pieces
BODY_INSET = 0.12                      # metres: the dark body sits this far in
BODY_LUMP = 0.5                        # x boundary_geometry.HEDGE_LUMP: the body's own bulges
BODY_DARK = 0.22                       # the body's brightness: interior shadow


def _rng(*key) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32("/".join(map(str, key)).encode()))


def _leaf_template() -> tuple[np.ndarray, np.ndarray]:
    """An oval leaf, base at the origin along +x, slightly cupped: 7 points, 6 triangles."""
    a = np.linspace(0, 2 * math.pi, 7)[:-1] + math.pi
    rim = np.column_stack([LEAF_LEN / 2 * (1 + np.cos(a)), LEAF_W / 2 * np.sin(a), np.full(6, 0.0015)])
    pts = np.vstack([[LEAF_LEN / 2, 0.0, 0.0], rim])
    return pts, np.array([(0, 1 + i, 1 + (i + 1) % 6) for i in range(6)], dtype=np.int64)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _leaves(pos: np.ndarray, tint: np.ndarray, rng) -> Part:
    """A leaf at each position, at a random orientation and size, with its tint and a random
    patch of the leaf tile."""
    n = len(pos)
    lp, lt = _leaf_template()
    d = _unit(rng.normal(size=(n, 3)))
    side = _unit(np.cross(d, rng.normal(size=(n, 3))))
    nrm = np.cross(d, side)
    s = rng.uniform(0.75, 1.25, n)[:, None, None]
    pts = pos[:, None, :] + s * (lp[None, :, 0:1] * d[:, None, :] + lp[None, :, 1:2] * side[:, None, :]
                                 + lp[None, :, 2:3] * nrm[:, None, :])
    o = rng.uniform(0, 1 - LEAF_UV, (n, 1, 2))
    uv = o + LEAF_UV * np.stack([np.broadcast_to(lp[:, 0] / LEAF_LEN, (n, 7)),
                                 np.broadcast_to(lp[:, 1] / LEAF_W + 0.5, (n, 7))], axis=-1)
    tris = (lt[None] + 7 * np.arange(n)[:, None, None]).reshape(-1, 3)
    return Part(pts.reshape(-1, 3), tris, uv.reshape(-1, 2), np.repeat(tint, 7, axis=0))


def _twigs(base: np.ndarray, tip: np.ndarray) -> Part:
    """Thin three-sided twigs from base to tip (6 points, 6 triangles each), dark brown."""
    n = len(base)
    ax = _unit(tip - base)
    u = _unit(np.cross(ax, np.where(np.abs(ax[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])))
    v = np.cross(ax, u)
    ring = [np.cos(a) * u + np.sin(a) * v for a in (0, 2 * math.pi / 3, 4 * math.pi / 3)]
    pts = np.stack([base + TWIG_R * r for r in ring] + [tip + TWIG_R * 0.4 * r for r in ring], axis=1)
    t = np.array([(0, 1, 4), (0, 4, 3), (1, 2, 5), (1, 5, 4), (2, 0, 3), (2, 3, 5)])
    tris = (t[None] + 6 * np.arange(n)[:, None, None]).reshape(-1, 3)
    return Part(pts.reshape(-1, 3), tris, np.full((6 * n, 2), 0.5), np.tile(TWIG_TINT, (6 * n, 1)))


def _join(parts: list[Part]) -> Part:
    pts, tris, uv, tint, off = [], [], [], [], 0
    for p in parts:
        pts.append(p.points)
        tris.append(p.tris + off)
        uv.append(p.uv)
        tint.append(p.tints())
        off += len(p.points)
    return Part(np.vstack(pts), np.vstack(tris), np.vstack(uv), np.vstack(tint))


class _Surface:
    """The profile's sides and top (not its bottom) as a strip: s = arc length round it."""

    def __init__(self, kind: str):
        prof = np.asarray(hedge_profile(kind))
        a, b = prof[1:], np.roll(prof, -1, axis=0)[1:]
        self.a, self.d = a, b - a
        self.len = np.hypot(self.d[:, 0], self.d[:, 1])
        self.cum = np.concatenate([[0.0], np.cumsum(self.len)])
        self.perimeter = float(self.cum[-1])

    def at(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(y, z) and the outward normal at arc lengths s."""
        e = np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.len) - 1)
        t = (s - self.cum[e]) / self.len[e]
        p = self.a[e] + t[:, None] * self.d[e]
        dy, dz = self.d[e, 0] / self.len[e], self.d[e, 1] / self.len[e]
        return p, np.column_stack([dz, -dy])            # counter-clockwise profile: outward is (dz, -dy)


def _lumps(x: np.ndarray, s: np.ndarray, rng, length: float) -> np.ndarray:
    """Low-frequency bulges (+) and sags (-), LUMP metres at most, faded out over TAPER at each end."""
    out = np.zeros_like(x)
    for _ in range(3):
        lx, ls = rng.uniform(*LUMP_WAVE, 2)
        px, ps = rng.uniform(0, 2 * math.pi, 2)
        out += np.sin(2 * math.pi * x / lx + px) * np.sin(2 * math.pi * s / ls + ps)
    fade = np.clip(np.minimum(x, length - x) / TAPER, 0, 1) if length > 2 * TAPER else np.zeros_like(x)
    return LUMP * out / 3 * (fade * fade * (3 - 2 * fade))


def _clump_tone(up: np.ndarray, rng) -> np.ndarray:
    """New growth toward the top (up = the normal's z), old growth lower; random per clump."""
    w = np.clip(0.25 + 0.45 * up + rng.uniform(-0.3, 0.3, len(up)), 0, 1)[:, None]
    return OLD_GROWTH + w * (NEW_GROWTH - OLD_GROWTH)


def segment(kind: str, length: float, variant: int = 0) -> Part:
    """The leafy shell from x = 0 to `length` (the segment's frame: x along the run, y across,
    z up). Seeded by (kind, length, variant): every scene shares it."""
    rng = _rng("hedge_shell", kind, round(length, 3), variant)
    srf = _Surface(kind)
    area = srf.perimeter * length
    # clumps on a jittered grid: even cover (uniform random clumps leave +-40% thin patches)
    step = 1 / math.sqrt(CLUMP_DENSITY)
    nx, ns = max(1, round(length / step)), max(1, round(srf.perimeter / step))
    gx, gs = np.meshgrid((np.arange(nx) + 0.5) * length / nx, (np.arange(ns) + 0.5) * srf.perimeter / ns)
    nc = nx * ns
    cx = np.mod(gx.ravel() + rng.uniform(-0.5, 0.5, nc) * length / nx, length)
    cs = np.clip(gs.ravel() + rng.uniform(-0.5, 0.5, nc) * srf.perimeter / ns, 0, srf.perimeter - 1e-6)
    _, cn = srf.at(cs)
    tone = _clump_tone(cn[:, 1], rng)
    nl = int(round(LEAF_DENSITY * area))
    k = rng.integers(nc, size=nl)
    x = np.mod(cx[k] + rng.normal(0, CLUMP_SPREAD, nl), length)   # wrapped: even density up to the joins
    s = np.clip(cs[k] + rng.normal(0, CLUMP_SPREAD, nl), 0, srf.perimeter - 1e-6)
    p, n = srf.at(s)
    depth = SHELL * rng.uniform(0, 1, nl) ** DEPTH_BIAS
    out = _lumps(x, s, _rng("hedge_lumps", kind, round(length, 3), variant), length) - depth
    yz = p + n * out[:, None]
    pos = np.column_stack([x, yz[:, 0], np.maximum(yz[:, 1], 0.01)])
    tint = tone[k] * (1 - DEPTH_DARK * depth / SHELL)[:, None]
    parts = [_leaves(pos, tint, rng)]
    tw = np.flatnonzero(rng.uniform(size=nc) < TWIG_SHARE)
    if len(tw):
        tp, tn = srf.at(cs[tw])
        tip = np.column_stack([cx[tw], tp - tn * 0.03])
        base = np.column_stack([cx[tw] + rng.normal(0, 0.03, len(tw)), tp - tn * (SHELL + 0.03)])
        tip[:, 2], base[:, 2] = np.maximum(tip[:, 2], 0.01), np.maximum(base[:, 2], 0.01)
        parts.append(_twigs(base, tip))
    return _join(parts)


def end_cap(kind: str) -> Part:
    """Leaves through SHELL behind the profile's cross-section at x = 0, facing -x."""
    rng = _rng("hedge_end", kind)
    poly = shapely.Polygon(hedge_profile(kind))
    y0, z0, y1, z1 = poly.bounds
    nc = max(1, int(round(CLUMP_DENSITY * poly.area)))
    cy, cz = [], []
    while len(cy) < nc:
        y, z = rng.uniform(y0, y1), rng.uniform(z0, z1)
        if poly.contains(shapely.Point(y, z)):
            cy.append(y)
            cz.append(z)
    cy, cz = np.array(cy), np.array(cz)
    tone = _clump_tone(np.clip(cz / z1, 0, 1) - 0.3, rng)
    nl = int(round(LEAF_DENSITY * poly.area))
    k = rng.integers(nc, size=nl)
    y, z = cy[k] + rng.normal(0, CLUMP_SPREAD, nl), cz[k] + rng.normal(0, CLUMP_SPREAD, nl)
    inside = shapely.contains_xy(poly, y, z)
    y, z, k = y[inside], z[inside], k[inside]
    depth = SHELL * rng.uniform(0, 1, len(y)) ** DEPTH_BIAS
    pos = np.column_stack([depth, y, np.maximum(z, 0.01)])
    tint = tone[k] * (1 - DEPTH_DARK * depth / SHELL)[:, None]
    return _leaves(pos, tint, rng)


@dataclass(frozen=True)
class Seg:
    xy: tuple[float, float]
    yaw: float              # degrees
    length: float           # one of SEGMENT_LENGTHS
    variant: int = 0


def layout(line, seed: int = 0) -> tuple[list[Seg], list[tuple[tuple[float, float], float]]]:
    """Segments along each straight piece of the line, evenly spaced from its start to its end
    (overlapping, never stretched), a seeded noise variant each for the long ones, and the two
    end caps: (xy, yaw facing out of the run)."""
    rng = np.random.default_rng(seed)
    segs = []
    pieces = _segments(line)
    for o, t, _, L, _ in pieces:
        yaw = math.degrees(math.atan2(t[1], t[0]))
        long, short = SEGMENT_LENGTHS
        size = long if L >= long else short
        starts = [(L - size) / 2] if L <= size else list(np.linspace(0.0, L - size, math.ceil(L / size)))
        for a in starts:
            v = int(rng.integers(SEG_VARIANTS)) if size == long else 0
            segs.append(Seg(tuple(float(c) for c in o + a * t), yaw, size, v))
    (o0, t0, _, _, _), (o1, t1, _, L1, _) = pieces[0], pieces[-1]
    caps = [(tuple(float(v) for v in o0), math.degrees(math.atan2(t0[1], t0[0]))),
            (tuple(float(v) for v in o1 + L1 * t1), math.degrees(math.atan2(t1[1], t1[0])) + 180.0)]
    return segs, caps


def body(line, kind: str, seed: int) -> Part:
    """The dark interior: the swept body (boundary_geometry.hedge) inset BODY_INSET with its own
    lumps, at BODY_DARK brightness."""
    from .boundary_geometry import hedge
    p = hedge(line, kind, seed, inset=BODY_INSET, lump_scale=BODY_LUMP)["hedge"]
    return Part(p.points, p.tris, p.uv, p.tints() * BODY_DARK)
