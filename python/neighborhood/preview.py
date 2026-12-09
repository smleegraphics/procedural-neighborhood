"""Layout preview helpers (NBHD Streets' Detail = Preview): cheap stand-ins drawn from the
streets and lots alone, so a seed or settings change shows in about a second.

Tree stand-ins are NOT the final tree placement. The real trees (neighborhood.trees) stand in
yard zones, verges and open space, which need the yard layout and ground (about 9 s for seed 7,
most of a preview's cost). The stand-ins follow the same settings, so the preview responds the
same way:
- woods: one tree per `woods_spacing` square on a jittered grid, over land outside the lots and
  road reserves;
- street trees: both sides of every road, in the verge, about trees.STREET_SPACING apart, each
  spot planted with probability `street_tree_share`.
No yard trees: those depend on the yard layout.
"""
from __future__ import annotations

from dataclasses import dataclass

from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from shapely.prepared import prep

from .lots import Lot
from .params import LayoutParams
from .rng import stream
from .streets import StreetNetwork
from .trees import STREET_SPACING

Pt = tuple[float, float]


@dataclass(frozen=True)
class TreeStandIn:
    position: Pt
    kind: str            # woods | street


# Stand-in size by kind: crown diameter, total height, crown base as a share of the height
# (woods: tall with a high crown; street trees: shorter, crown starting lower), trunk diameter.
STAND_IN_SIZE = {"woods": (8.0, 14.0, 0.35, 0.5), "street": (6.0, 9.0, 0.3, 0.35)}
STAND_IN_SIDES = 8
TRUNK, CROWN = "trunk", "crown"


def stand_in_shape(kind: str) -> tuple[list[tuple[float, float, float]], list[int], list[int], list[str]]:
    """One stand-in tree as a closed low-poly mesh in its own Z-up frame, standing on z = 0:
    a 6-sided trunk from the ground into the crown, and an 8-sided crown widest at two thirds
    of its depth, rounded to a point top and bottom. Returns (points, face vertex counts, face
    vertex indices, part per face: TRUNK or CROWN). Every face winds outward."""
    import math
    diameter, height, base_share, trunk = STAND_IN_SIZE[kind]
    base = height * base_share
    pts, counts, idx, parts = [], [], [], []

    def ring(n, r, z, phase=0.0):
        start = len(pts)
        pts.extend((r * math.cos(2 * math.pi * (i + phase) / n), r * math.sin(2 * math.pi * (i + phase) / n), z)
                   for i in range(n))
        return list(range(start, start + n))

    def cap(rg, centre_z, up, part):
        c = len(pts); pts.append((0.0, 0.0, centre_z))
        for i in range(len(rg)):
            a, b = rg[i], rg[(i + 1) % len(rg)]
            counts.append(3); idx.extend((a, b, c) if up else (b, a, c)); parts.append(part)

    def band(lo, hi, part):
        for i in range(len(lo)):
            a, b = lo[i], lo[(i + 1) % len(lo)]
            c, d = hi[(i + 1) % len(hi)], hi[i]
            counts.append(4); idx.extend((a, b, c, d)); parts.append(part)

    # trunk: ground to a little inside the crown
    t0, t1 = ring(6, trunk / 2, 0.0), ring(6, trunk / 2, base + 0.5)
    cap(t0, 0.0, False, TRUNK); band(t0, t1, TRUNK); cap(t1, base + 0.5, True, TRUNK)
    # crown: point at the base, rings at 1/3 and 2/3 and 0.9 of its depth, point at the top
    depth = height - base
    r = diameter / 2
    c1 = ring(STAND_IN_SIDES, r * 0.75, base + depth * 0.2, 0.5)
    c2 = ring(STAND_IN_SIDES, r, base + depth * 0.55, 0.5)
    c3 = ring(STAND_IN_SIDES, r * 0.6, base + depth * 0.88, 0.5)
    cap(c1, base, False, CROWN); band(c1, c2, CROWN); band(c2, c3, CROWN); cap(c3, height, True, CROWN)
    return pts, counts, idx, parts


def tree_stand_ins(net: StreetNetwork, lots: list[Lot], params: LayoutParams) -> list[TreeStandIn]:
    """Where the preview draws trees (see the module doc: a stand-in, not the real placement)."""
    r = stream(params.seed, "tree_preview")
    reserves = unary_union([LineString(rd.points).buffer(rd.width / 2 + params.verge)
                            for rd in net.roads if len(rd.points) > 1]
                           + [Point(c).buffer(net.bulb_radius + params.verge) for c in net.bulbs])
    taken = unary_union([reserves] + [Polygon(lot.polygon) for lot in lots])
    woods = prep(box(-net.width / 2, -net.depth / 2, net.width / 2, net.depth / 2).difference(taken))
    out = []
    s = params.woods_spacing
    nx, ny = int(net.width // s), int(net.depth // s)
    for i in range(nx):
        for j in range(ny):
            p = (-net.width / 2 + (i + r.random()) * s, -net.depth / 2 + (j + r.random()) * s)
            if woods.contains(Point(p)):
                out.append(TreeStandIn(p, "woods"))
    inside = prep(box(-net.width / 2, -net.depth / 2, net.width / 2, net.depth / 2))
    for rd in net.roads:
        if len(rd.points) < 2:
            continue
        line = LineString(rd.points)
        for side in (1, -1):
            edge = line.offset_curve(side * (rd.width / 2 + params.verge / 2))
            for part in getattr(edge, "geoms", [edge]):
                d = r.uniform(0, STREET_SPACING)
                while d < part.length:
                    if r.random() < params.street_tree_share:
                        q = part.interpolate(d)
                        if inside.contains(q):
                            out.append(TreeStandIn((q.x, q.y), "street"))
                    d += STREET_SPACING
    return out
