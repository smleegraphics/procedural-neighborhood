"""Variety without losing instancing (shared by trees, yard props and the house kit).

Each kind of thing (a tree species, a mailbox, a kit piece) has a few unique prototypes
("variants") and a few shared finishes (materials). Every placed item picks one
(variant, finish) pair, plus free per-instance transform jitter: a turn about +Z, a
uniform scale and a small lean. All of it is seeded, and neighbours rarely match:

1. Pairs whose weight is zero for the item's context are never candidates.
2. If `repeat_radius` > 0, pairs already used by the same kind within that radius are
   dropped. If none are left, the least-used pairs in the radius stay candidates.
3. A weighted pick among the candidates (weight = variant weight x finish weight).

Every item draws its numbers from its own stream, seeded by (seed, stream_name, item.key),
so adding or removing one item doesn't reshuffle the rest of the map. Only the neighbour
rule depends on order, and only near the change: an item's pick can change only if it
is linked to the changed item by a chain of same-kind neighbours within repeat_radius.
Callers pass items in a stable order and give each a unique, stable key.
`prototype_name` is the shared USD prototype naming; `instancer_arrays` gives a
PointInstancer's protoIndices, orientations and scales as plain tuples (no pxr).

Owner: v1-trees. Other streams call it; ask before changing it.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from .rng import stream

Quat = tuple[float, float, float, float]   # (w, x, y, z)
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class Spec:
    """How one kind varies. Weights map a context ("" = default) to one weight per variant
    (or finish); a context missing from the map uses "", and no "" means uniform."""
    variants: int
    finishes: int = 1
    scale: tuple[float, float] = (1.0, 1.0)     # uniform scale range
    yaw_jitter_deg: float = 180.0               # ± around the item's heading; 180 = any heading, 0 = fixed
    lean_max_deg: float = 0.0                   # lean from vertical, any direction
    repeat_radius: float = 0.0                  # metres; 0 = no neighbour rule
    variant_weights: Mapping[str, Sequence[float]] = field(default_factory=dict)
    finish_weights: Mapping[str, Sequence[float]] = field(default_factory=dict)

    def __post_init__(self):
        if self.variants < 1 or self.finishes < 1:
            raise ValueError(f"need at least one variant and one finish, got {self.variants}, {self.finishes}")
        if not 0 < self.scale[0] <= self.scale[1]:
            raise ValueError(f"scale range must be positive and ordered, got {self.scale}")
        if not 0 <= self.yaw_jitter_deg <= 180:
            raise ValueError(f"yaw_jitter_deg must be in [0, 180], got {self.yaw_jitter_deg}")
        if self.lean_max_deg < 0 or self.repeat_radius < 0:
            raise ValueError("lean_max_deg and repeat_radius must not be negative")
        for name, weights, n in (("variant", self.variant_weights, self.variants),
                                 ("finish", self.finish_weights, self.finishes)):
            for context, ws in weights.items():
                if len(ws) != n or any(w < 0 for w in ws):
                    raise ValueError(f"{name}_weights[{context!r}] needs {n} non-negative weights, got {list(ws)}")


@dataclass(frozen=True)
class Item:
    key: str                            # stable, unique id owned by the caller, e.g. "Lot_0088/Mailbox"
    kind: str
    position: tuple[float, float]       # plan metres
    heading_deg: float = 0.0            # base heading, counter-clockwise from +X
    context: str = ""                   # picks the weights, e.g. "old_lot"


@dataclass(frozen=True)
class Pick:
    kind: str
    variant: int
    finish: int
    yaw_deg: float                      # heading + jitter, in [0, 360)
    scale: float
    lean_deg: float                     # tilt from vertical
    lean_dir_deg: float                 # the way the top leans, counter-clockwise from +X


def _weights(table: Mapping[str, Sequence[float]], context: str, n: int) -> Sequence[float]:
    return table.get(context, table.get("", [1.0] * n))


def assign(seed: int, stream_name: str, items: Sequence[Item], specs: Mapping[str, Spec]) -> list[Pick]:
    keys = Counter(it.key for it in items)
    dup = sorted(k for k, n in keys.items() if n > 1)
    if dup:
        raise ValueError(f"item keys must be unique, repeated: {dup[:5]}")
    used: dict[str, dict[tuple[int, int], list[tuple[tuple[float, float], tuple[int, int]]]]] = {}
    picks = []
    for it in items:
        r = stream(seed, f"{stream_name}/{it.key}")
        spec = specs.get(it.kind)
        if spec is None:
            raise ValueError(f"no variety spec for kind {it.kind!r}")
        vw = _weights(spec.variant_weights, it.context, spec.variants)
        fw = _weights(spec.finish_weights, it.context, spec.finishes)
        pairs = [((v, f), vw[v] * fw[f]) for v in range(spec.variants) for f in range(spec.finishes)
                 if vw[v] * fw[f] > 0]
        if not pairs:
            raise ValueError(f"every weight is zero for kind {it.kind!r} in context {it.context!r}")
        grid = used.setdefault(it.kind, {})
        if spec.repeat_radius > 0:
            near = _nearby(grid, it.position, spec.repeat_radius)
            least = min(near[p] for p, _ in pairs)
            pairs = [(p, w) for p, w in pairs if near[p] == least]   # least == 0: the unused ones
        (variant, finish) = _weighted(r, pairs)
        j = spec.yaw_jitter_deg
        yaw = (it.heading_deg + (r.uniform(-j, j) if j > 0 else 0.0)) % 360.0
        lo, hi = spec.scale
        scale = r.uniform(lo, hi) if hi > lo else lo
        lean, lean_dir = (r.uniform(0.0, spec.lean_max_deg), r.uniform(0.0, 360.0)) if spec.lean_max_deg > 0 else (0.0, 0.0)
        picks.append(Pick(it.kind, variant, finish, yaw, scale, lean, lean_dir))
        if spec.repeat_radius > 0:
            grid.setdefault(_cell(it.position, spec.repeat_radius), []).append((it.position, (variant, finish)))
    return picks


def _cell(p: tuple[float, float], size: float) -> tuple[int, int]:
    return int(math.floor(p[0] / size)), int(math.floor(p[1] / size))


def _nearby(grid, p, radius) -> Counter:
    cx, cy = _cell(p, radius)
    return Counter(pair for dx in (-1, 0, 1) for dy in (-1, 0, 1) for q, pair in grid.get((cx + dx, cy + dy), ())
                   if math.dist(p, q) < radius)


def _weighted(r, pairs):
    x = r.random() * sum(w for _, w in pairs)
    for p, w in pairs:
        x -= w
        if x < 0:
            return p
    return pairs[-1][0]                 # rounding at the top end


def prototype_name(kind: str, variant: int, finish: int) -> str:
    """Shared prototype prim name, e.g. ("Maple", 1, 0) → "Maple_v1_f0"."""
    if not _IDENT.match(kind):
        raise ValueError(f"kind {kind!r} is not a valid USD prim name")
    return f"{kind}_v{variant}_f{finish}"


def orientation(p: Pick) -> Quat:
    """Turn by yaw about +Z, then lean the top towards lean_dir (both in world space)."""
    h = math.radians(p.yaw_deg) / 2
    yaw = (math.cos(h), 0.0, 0.0, math.sin(h))
    a, d = math.radians(p.lean_deg) / 2, math.radians(p.lean_dir_deg)
    lean = (math.cos(a), -math.sin(d) * math.sin(a), math.cos(d) * math.sin(a), 0.0)   # axis = Z x lean_dir
    return _mul(lean, yaw)


def _mul(q: Quat, r: Quat) -> Quat:
    w1, x1, y1, z1 = q
    w2, x2, y2, z2 = r
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def instancer_arrays(picks: Sequence[Pick], prototypes: Sequence[str]):
    """PointInstancer arrays for `picks`: protoIndices into `prototypes` (prototype names,
    see prototype_name), orientations (w, x, y, z) and uniform scales."""
    index = {name: i for i, name in enumerate(prototypes)}
    missing = sorted({prototype_name(p.kind, p.variant, p.finish) for p in picks} - set(index))
    if missing:
        raise ValueError(f"picks use prototypes not in the list: {missing[:5]}")
    return ([index[prototype_name(p.kind, p.variant, p.finish)] for p in picks],
            [orientation(p) for p in picks],
            [(p.scale, p.scale, p.scale) for p in picks])
