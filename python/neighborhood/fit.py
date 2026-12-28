"""Where a house fits on a lot: the lot's frame and the free stretches along a setback line.

Shared by Lots (a piece of land is only a lot if a minimum house fits on it) and House
Placement (which places the actual house). Plain shapely; no randomness.
"""
from __future__ import annotations

import math

from shapely.affinity import affine_transform
from shapely.geometry import LineString, Point, Polygon, box

from .geom import Pt

GRID = 1e-3    # metres: blocked pieces smaller than GRID² are overlay noise, not obstacles
FAR = 1000.0   # longer than any lot, metres


class Frame:
    """Plan coordinates ↔ lot frame: a along the front, rightwards seen from the street; b into the lot."""

    def __init__(self, origin: Pt, facing: Pt):
        self.o = origin
        self.facing = facing                       # from the house towards its access
        self.v = (-facing[0], -facing[1])          # into the lot
        self.u = (self.v[1], -self.v[0])           # rightwards, seen from the street

    def pt(self, a: float, b: float) -> Pt:
        return (self.o[0] + self.u[0] * a + self.v[0] * b, self.o[1] + self.u[1] * a + self.v[1] * b)

    def rect(self, a0: float, a1: float, b0: float, b1: float) -> Polygon:
        return Polygon([self.pt(a0, b0), self.pt(a1, b0), self.pt(a1, b1), self.pt(a0, b1)])

    def local(self, geom):
        """Same geometry in frame coordinates."""
        (ox, oy), (ux, uy), (vx, vy) = self.o, self.u, self.v
        return affine_transform(geom, [ux, uy, vx, vy, -(ux * ox + uy * oy), -(vx * ox + vy * oy)])

    def coords(self, p: Pt) -> tuple[float, float]:
        dx, dy = p[0] - self.o[0], p[1] - self.o[1]
        return dx * self.u[0] + dy * self.u[1], dx * self.v[0] + dy * self.v[1]


def unit(dx: float, dy: float) -> Pt | None:
    n = math.hypot(dx, dy)
    return (dx / n, dy / n) if n > 1e-9 else None


def ray_entry(lot: Polygon, f: Frame, a: float) -> float | None:
    """Distance into the lot (b) where the line a = const first meets the lot outline."""
    hit = LineString([f.pt(a, 0.0), f.pt(a, FAR)]).intersection(lot.exterior)
    bs = [f.coords((g.x, g.y))[1] for g in getattr(hit, "geoms", [hit]) if isinstance(g, Point)]
    return min(bs) if bs else None


def street_frame(road_points: list[Pt], lot: Polygon) -> tuple[Frame | None, int, float]:
    """Frame looking from the road point nearest the lot's centre into the lot.

    Returns the frame, which side of the road the lot is on (±1), and how far into the
    frame the lot begins (b of the lot line in front of the origin).
    """
    road = LineString(road_points)
    c = lot.centroid
    s = road.project(c)
    on_road = road.interpolate(s)
    into = unit(c.x - on_road.x, c.y - on_road.y)
    if into is None:
        return None, 0, 0.0
    f = Frame((on_road.x, on_road.y), (-into[0], -into[1]))
    b_front = ray_entry(lot, f, 0.0)
    if b_front is None:
        return None, 0, 0.0
    ahead = road.interpolate(min(s + 1.0, road.length))
    behind = road.interpolate(max(s - 1.0, 0.0))
    cross = (ahead.x - behind.x) * into[1] - (ahead.y - behind.y) * into[0]
    return f, (1 if cross > 0 else -1), b_front


def free_spans(inner_local, b0: float, b1: float) -> list[tuple[float, float]]:
    """Stretches of a where the whole band b0..b1 lies inside `inner_local` (frame coordinates).

    A rectangle [a0, a1] × [b0, b1] fits exactly when no blocked part of the band (band
    minus the buildable area) reaches into a0..a1, so the free stretches are the gaps
    between the blocked parts' a-extents. Open-ended stretches are outside the lot.
    """
    band = box(-FAR, b0, FAR, b1)
    blocked = band.difference(inner_local)
    cuts = sorted((g.bounds[0], g.bounds[2]) for g in getattr(blocked, "geoms", [blocked])
                  if not g.is_empty and g.area > GRID * GRID)
    spans, a = [], -FAR
    for lo, hi in cuts:
        if lo > a:
            spans.append((a, lo))
        a = max(a, hi)
    if a < FAR:
        spans.append((a, FAR))
    return [(lo, hi) for lo, hi in spans if lo > -FAR and hi < FAR]


FIT_STEPS = 6                # shrink the depth from the drawn size to the minimum in this many steps
GARAGE_INSET = 3.0           # driveway centreline sits this far in from the house's garage end


def house_spots(inner_local, b0: float, a_mid: float, sizes: tuple[float, float, float, float],
                rear_extra: float, garage: str):
    """Where an attached-garage house may stand, best first: (garage side, width, depth, a0, a1, a_d).

    `sizes` is (w_min, w_max, d_min, d_max). Depth shrinks from d_max to d_min in FIT_STEPS; at
    each depth the free stretches of the band are tried widest first (ties: closest to a_mid),
    the house as wide as allowed and centred on a_mid where it can be, garage on `garage`'s side
    first. a_d is the garage door's centre (the driveway's). Placement and Lots both search with
    this, each with its own test of the drive, so they can never disagree about where it runs."""
    w_min, w_max, d_min, d_max = sizes
    other = "left" if garage == "right" else "right"
    for step in range(FIT_STEPS + 1):
        d = d_max + (d_min - d_max) * step / FIT_STEPS
        spans = [sp for sp in free_spans(inner_local, b0, b0 + d + rear_extra) if sp[1] - sp[0] >= w_min]
        spans.sort(key=lambda sp: (-(sp[1] - sp[0]), abs((sp[0] + sp[1]) / 2 - a_mid)))
        for lo, hi in spans:
            w = min(w_max, hi - lo)
            a0 = min(max(a_mid - w / 2, lo), hi - w)
            a1 = a0 + w
            for g in (garage, other):
                yield g, w, d, a0, a1, (a1 - GARAGE_INSET if g == "right" else a0 + GARAGE_INSET)
        if d_max == d_min:
            break


def house_fits(lot: Polygon, f: Frame, b0: float, width: float, depth: float, side_yard: float,
               rear_yard: float) -> bool:
    """Is there room for a width × depth house with its front on b = b0, yards clear?"""
    inner = lot.buffer(-side_yard)
    if inner.is_empty:
        return False
    spans = free_spans(f.local(inner), b0, b0 + depth + max(rear_yard - side_yard, 0.0))
    return any(hi - lo >= width for lo, hi in spans)
