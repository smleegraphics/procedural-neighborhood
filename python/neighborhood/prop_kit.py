"""Procedural yard props: the kinds no CC0/CC-BY model fits (lamp post, basketball hoop, long
patio table, pool gate), built from boxes and cylinders to real-world sizes.

Each builder returns {material: Part} in the prop frame (prop_models): metres, Z up, front
along +X, the footprint centred on the origin, the base on z = 0. Materials are keys of
KIT_MATERIALS; "finish" parts take the prop's finish colour. UVs are box-projected in metres
times UV_PER_METRE, so a texture keeps one scale across parts.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

UV_PER_METRE = 1.0          # texture repeats per metre on kit parts


@dataclass
class Part:
    points: np.ndarray       # (n, 3)
    tris: np.ndarray         # (m, 3), counter-clockwise seen from outside
    uv: np.ndarray           # (n, 2)
    tint: np.ndarray | None = None   # (n, 3) per-point colour multiplier (a board's weathering, a hedge's tone); None = 1

    @staticmethod
    def empty() -> "Part":
        return Part(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros((0, 2)))

    def tints(self) -> np.ndarray:
        return self.tint if self.tint is not None else np.ones((len(self.points), 3))

    def __add__(self, other: "Part") -> "Part":
        tint = None if self.tint is None and other.tint is None else np.concatenate([self.tints(), other.tints()])
        return Part(np.concatenate([self.points, other.points]),
                    np.concatenate([self.tris, other.tris + len(self.points)]),
                    np.concatenate([self.uv, other.uv]), tint)


@dataclass(frozen=True)
class KitMaterial:
    color: tuple[float, float, float]
    roughness: float
    metallic: float = 0.0
    texture: str | None = None      # a KIT_TEXTURES key: the colour is then the texture's, tinted
    finish: bool = False            # takes the prop's finish colour (prop_models.FINISH_*)
    glow: bool = False              # lamp glass: the night Glow material (night_usd), lit per instance


# Painted metal stays untextured (the finish colour is all it has); wood gets real grain.
KIT_MATERIALS: dict[str, KitMaterial] = {
    "finish_metal": KitMaterial((0.05, 0.05, 0.05), 0.45, 0.0, finish=True),
    "finish_wood": KitMaterial((1.0, 1.0, 1.0), 0.7, 0.0, texture="oak_veneer_01", finish=True),
    "lantern_glass": KitMaterial((0.86, 0.82, 0.68), 0.25, glow=True),
    "backboard": KitMaterial((0.92, 0.92, 0.90), 0.35),
    "rim": KitMaterial((0.85, 0.30, 0.06), 0.4, 0.3),
}
# Poly Haven texture sets the kit uses (CC0): colour, normal (GL), roughness at 1K.
KIT_TEXTURES: dict[str, tuple[str, str, str]] = {
    "oak_veneer_01": ("oak_veneer_01_diff_1k.jpg", "oak_veneer_01_nor_gl_1k.jpg", "oak_veneer_01_rough_1k.jpg"),
}

_BOX_FACES = (  # (axis, sign): outward normal; corners counter-clockwise seen from outside
    (0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1))


def box(x0, x1, y0, y1, z0, z1) -> Part:
    """An axis-aligned box: 6 quads, 4 points each (flat shading, own UVs per face)."""
    lo, hi = np.array([x0, y0, z0], float), np.array([x1, y1, z1], float)
    pts, tris, uv = [], [], []
    for axis, sign in _BOX_FACES:
        u, v = [(1, 2), (2, 0), (0, 1)][axis]
        if sign < 0:
            u, v = v, u                         # keep the loop counter-clockwise from outside
        c = np.where(np.arange(3) == axis, hi if sign > 0 else lo, 0.0)
        quad = []
        for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
            p = c.copy()
            p[u] = (lo, hi)[a][u]
            p[v] = (lo, hi)[b][v]
            quad.append(p)
        k = len(pts)
        pts += quad
        uv += [(q[u] * UV_PER_METRE, q[v] * UV_PER_METRE) for q in quad]
        tris += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    return Part(np.array(pts), np.array(tris, dtype=np.int64), np.array(uv))


def cylinder(cx, cy, r, z0, z1, n=12) -> Part:
    """An upright cylinder: smooth sides (shared points round the ring), flat caps."""
    a = np.linspace(0, 2 * math.pi, n + 1)          # the seam point repeats for the UVs
    ring = np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], axis=1)
    side_pts = np.concatenate([np.column_stack([ring, np.full(n + 1, z0)]), np.column_stack([ring, np.full(n + 1, z1)])])
    side_uv = np.concatenate([np.column_stack([a * r, np.full(n + 1, z0)]), np.column_stack([a * r, np.full(n + 1, z1)])])
    tris = []
    for i in range(n):
        b0, b1, t0, t1 = i, i + 1, n + 1 + i, n + 2 + i
        tris += [(b0, b1, t1), (b0, t1, t0)]
    side = Part(side_pts, np.array(tris, dtype=np.int64), side_uv * UV_PER_METRE)
    caps = Part.empty()
    for z, up in ((z1, True), (z0, False)):
        pts = np.column_stack([ring[:-1], np.full(n, z)])
        t = [(0, i, i + 1) if up else (0, i + 1, i) for i in range(1, n - 1)]
        caps = caps + Part(pts, np.array(t, dtype=np.int64), ring[:-1] * UV_PER_METRE)
    return side + caps


def pyramid(cx, cy, half, z0, z1) -> Part:
    """A square roof: four sloped triangles from a half-width square at z0 to an apex at z1, and its base."""
    c = [(cx - half, cy - half), (cx + half, cy - half), (cx + half, cy + half), (cx - half, cy + half)]
    pts, tris, uv = [], [], []
    for i in range(4):
        (ax, ay), (bx, by) = c[i], c[(i + 1) % 4]
        k = len(pts)
        pts += [(ax, ay, z0), (bx, by, z0), (cx, cy, z1)]
        uv += [(0, 0), (2 * half, 0), (half, z1 - z0)]
        tris.append((k, k + 1, k + 2))
    k = len(pts)
    pts += [(x, y, z0) for x, y in c]
    uv += [(x, y) for x, y in c]
    tris += [(k, k + 2, k + 1), (k, k + 3, k + 2)]
    return Part(np.array(pts, float), np.array(tris, dtype=np.int64), np.array(uv, float) * UV_PER_METRE)


def _join(parts: dict[str, list[Part]]) -> dict[str, Part]:
    out = {}
    for name, ps in parts.items():
        acc = Part.empty()
        for p in ps:
            acc = acc + p
        out[name] = acc
    return out


def lamp_post() -> dict[str, Part]:
    """A black lantern post (Hoffman Dr): plinth, round post, a glazed four-sided lantern, a hipped cap. 2.1 m."""
    m = [box(-0.11, 0.11, -0.11, 0.11, 0.0, 0.12), cylinder(0, 0, 0.045, 0.12, 1.62),
         box(-0.08, 0.08, -0.08, 0.08, 1.62, 1.68), box(-0.12, 0.12, -0.12, 0.12, 1.96, 2.0),
         pyramid(0, 0, 0.14, 2.0, 2.1)]
    for sx in (-1, 1):
        for sy in (-1, 1):
            m.append(box(sx * 0.10 - 0.012, sx * 0.10 + 0.012, sy * 0.10 - 0.012, sy * 0.10 + 0.012, 1.68, 1.96))
    return _join({"finish_metal": m, "lantern_glass": [box(-0.095, 0.095, -0.095, 0.095, 1.68, 1.96)]})


# A driveway hoop: rim 10 ft (3.05 m) up, the board 1.8 x 1.05 m (72 x 42 in), 0.6 m out from the pole.
HOOP_RIM = 3.05
HOOP_REACH = 0.6


def hoop() -> dict[str, Part]:
    """Pole on the lawn, an arm out over the drive (+X), backboard, orange rim. The overhang is above head height."""
    bx = HOOP_REACH
    rim_r, rim_x = 0.23, HOOP_REACH + 0.05 + 0.15 + 0.23
    rim = []
    n = 16
    for i in range(n):
        a = 2 * math.pi * (i + 0.5) / n
        x, y = rim_x + rim_r * math.cos(a), rim_r * math.sin(a)
        rim.append(box(x - 0.015, x + 0.015, y - 0.015, y + 0.015, HOOP_RIM - 0.01, HOOP_RIM + 0.01))
    return _join({
        "finish_metal": [box(-0.12, 0.12, -0.12, 0.12, 0.0, 0.05), cylinder(0, 0, 0.055, 0.05, 3.2),
                         box(0.0, bx, -0.03, 0.03, 2.95, 3.01), box(0.0, bx, -0.03, 0.03, 3.4, 3.46)],
        "backboard": [box(bx, bx + 0.03, -0.9, 0.9, 2.9, 3.95)],
        "rim": rim + [box(bx + 0.03, rim_x - rim_r, -0.04, 0.04, HOOP_RIM - 0.03, HOOP_RIM + 0.01)],
    })


def table_long(depth=0.95, width=1.9, height=0.75) -> dict[str, Part]:
    """A slatted wooden dining table for six: width along Y, five slats with gaps, apron, four legs."""
    top_t, slats, gap, leg, inset = 0.03, 5, 0.01, 0.06, 0.06
    sw = (depth - gap * (slats - 1)) / slats
    m = []
    for i in range(slats):
        x0 = -depth / 2 + i * (sw + gap)
        m.append(box(x0, x0 + sw, -width / 2, width / 2, height - top_t, height))
    za, zb = height - top_t - 0.08, height - top_t
    xi, yi = depth / 2 - inset, width / 2 - inset
    m += [box(-xi, xi, -yi, -yi + 0.025, za, zb), box(-xi, xi, yi - 0.025, yi, za, zb),
          box(-xi, -xi + 0.025, -yi, yi, za, zb), box(xi - 0.025, xi, -yi, yi, za, zb)]
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = sx * (xi - leg / 2), sy * (yi - leg / 2)
            m.append(box(x - leg / 2, x + leg / 2, y - leg / 2, y + leg / 2, 0.0, za))
    return _join({"finish_wood": m})


def pool_gate(depth=0.05, width=0.94, height=1.22) -> dict[str, Part]:
    """An aluminium pool gate leaf: two stiles, top and bottom rails, 16 mm bars 11 cm apart, a latch box."""
    st, rail, bar, pitch = 0.04, 0.04, 0.016, 0.11
    hd = depth / 2
    m = [box(-hd, hd, -width / 2, -width / 2 + st, 0.0, height), box(-hd, hd, width / 2 - st, width / 2, 0.0, height),
         box(-hd, hd, -width / 2, width / 2, 0.05, 0.05 + rail), box(-hd, hd, -width / 2, width / 2, height - 0.05 - rail, height - 0.05)]
    inner = width - 2 * st
    nbar = max(1, int(inner // pitch))
    step = inner / (nbar + 1)
    for i in range(1, nbar + 1):
        y = -width / 2 + st + i * step
        m.append(box(-bar / 2, bar / 2, y - bar / 2, y + bar / 2, 0.05 + rail, height - 0.05 - rail))
    m.append(box(-hd, hd, width / 2 - st - 0.06, width / 2 - st, height - 0.25, height - 0.12))
    return _join({"finish_metal": m})


BUILDERS = {"lamp_post": lamp_post, "hoop": hoop, "table_long": table_long, "pool_gate": pool_gate}
