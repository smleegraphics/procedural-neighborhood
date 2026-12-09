"""Street network: an arterial and collectors frame superblocks; each block gets one pattern.

Ported from the design prototype (streets explainer). Coordinates are metres, x east,
y north, origin at the map centre. Patterns are drawn in a unit square (entry edge at
v=0), each from its own seed stream, and mapped into an inset copy of their block, then snapped onto the frame.

v0 frame: one arterial on the south edge and two crossing collectors (four superblocks).
"""
from __future__ import annotations

import math
import random
import zlib
from dataclasses import dataclass, field

from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polygonize, substring, unary_union

from .fit import unit
from .geom import MIN_SEGMENT, Pt, bilinear, fillet, inset_quad, min_radius, project, qbez, segments_cross
from .params import LayoutParams
from .rng import stream

PATTERNS = ("culdesac", "loop", "crescent", "grid", "estate", "green")

# Base odds per road network type, before block-property multipliers.
WEIGHTS = {
    "mainline": {"culdesac": .25, "loop": .2, "crescent": .2, "grid": .2, "estate": .15, "green": .1},
    "postwar": {"culdesac": .5, "loop": .3, "crescent": .2, "green": .08},
    "older": {"grid": .55, "crescent": .2, "estate": .25, "green": .12},
}

ARTERIAL_MARGIN = 18.0   # arterial centreline distance from the south map edge
ARTERIAL_WAVE = (2.5, 90.0)  # gentle sine: amplitude, wavelength scale (m)
BLOCK_INSET = 22.0       # pattern roads stay this far inside their block's frame quad
ENTRY_CLEAR = 12.0       # pattern points this close to the frame are trimmed before snapping
JUNCTION_SNAP = 3.0      # internal junction ends within this distance attach to a road
ESTATE_LOT = (70.0, 60.0)   # estate lot width × depth around its house site, metres
ESTATE_HOUSE_BACK = 12.0    # the house site sits this far past the drive end
ESTATE_GAP = 10.0           # least distance between two estate lots, metres
ESTATE_DRIVE_GAP = 8.0      # least distance from an estate drive's centreline to another drive or estate lot, metres
ESTATE_TRIES = 80           # candidate sites tried per arrangement
ESTATE_ARRANGEMENTS = 8     # arrangements tried per estate block; the one holding the most estates wins
# Least centreline radius by class: Florida Greenbook (FDOT, 2013 rev. 2014) ch. 16 Residential Street Design,
# Table 16-3 "Minimum Centerline Radii for Residential Streets": 15 mph 50 ft, 25 mph 166 ft, 30 mph 275 ft
# (no superelevation on local residential streets). Every bend in a road is a curve at least this wide.
# Locals use the 15 mph row: the 20 mph row (89 ft, 27.1 m) can't fit inside hairpin crescents, whose arms
# run ~45 m apart, and cut their ends off by up to 49 m (measured, 30 plans); 15.2 m moves no road over 6.5 m.
CENTRELINE_RADIUS = {"local": 15.2, "collector": 50.6, "arterial": 83.8}
# Junction spacing, from Lower Merion's Subdivision and Land Development Ordinance (Draft 1.0, Oct 2021;
# the adopted Ch. 135 text wasn't readable online): §4.9.M(11)(c), intersections whose centrelines are within
# 150 ft of each other "shall be made to coincide", or be relocated further away; §4.9.M(2), no more than two
# streets meet at a point; §4.9.M(4), approaches square for 50 ft from the cartway edge, never under 65°.
JUNCTION_SPACING = 45.72         # m (150 ft), centreline to centreline along the road they meet
APPROACH_SQUARE = 15.24          # m (50 ft) past the cartway edge, kept straight when an entry moves
APPROACH_MIN_ANGLE = 65.0        # degrees
RADIUS_TOL = 0.03           # allowance for measuring a chorded arc through sampled points (geom.ARC_STEP: up to 1.6%)


@dataclass
class Road:
    id: int
    cls: str                       # arterial | collector | local
    width: float
    points: list[Pt]
    block: int | None = None
    closed: bool = False


@dataclass
class Block:
    id: int
    quad: list[Pt]                 # straight-edged frame quad used to map the pattern
    polygon: list[Pt]              # true block outline between the curved frame roads
    pattern: str
    entry_edge: int


@dataclass
class StreetNetwork:
    width: float
    depth: float
    roads: list[Road]
    blocks: list[Block]
    bulbs: list[Pt]                # cul-de-sac turnaround centres
    bulb_radius: float
    # Past the map edge, where each road running off the map has its turning circle (centre,
    # metres from the edge; params.exit_turnaround). On the network so every reader of the
    # extensions (their pavement, the off-map lanes, the surroundings) uses one value.
    exit_turnaround: float = LayoutParams.__dataclass_fields__["exit_turnaround"].default
    # Estates {block, points, lot}: a private drive from the road to a house site, and the
    # planned lot around that site. Sites are chosen so lots and drives never meet.
    estate_drives: list[dict] = field(default_factory=list)


# --- patterns in unit space ------------------------------------------------------

def _culdesac(r: random.Random):
    u0 = r.uniform(.42, .58)
    end = (u0 + r.uniform(-.06, .06), .7)
    spine = qbez((u0, -.05), (u0 + r.uniform(-.18, .18), .35), end, 16)
    roads, bulbs = [spine], [end]
    side = -1 if r.random() < .5 else 1
    for i in range(1 if r.random() < .5 else 2):
        p = spine[10 if i else 5]
        tip = (.86 if side > 0 else .14, p[1] + r.uniform(-.04, .08))
        roads.append(qbez(p, ((p[0] + tip[0]) / 2, p[1] + r.uniform(-.08, .08)), tip, 10))
        bulbs.append(tip)
        side = -side
    return roads, bulbs


def _loop(r: random.Random):
    cy, rad = r.uniform(.48, .54), r.uniform(.27, .32)
    stub = qbez((.5, -.05), (.5, .08), (.5, cy - rad), 5)
    ring = [(.5 + rad * math.cos(-math.pi / 2 + i / 40 * 2 * math.pi),
             cy + rad * math.sin(-math.pi / 2 + i / 40 * 2 * math.pi)) for i in range(41)]
    ring[-1] = ring[0]
    return [stub, ring], []


def _crescent(r: random.Random):
    rx, ry = r.uniform(.25, .32), r.uniform(.55, .66)
    arc = [(.5 + rx * math.cos(math.pi - i / 30 * math.pi), -.05 + ry * math.sin(math.pi - i / 30 * math.pi))
           for i in range(31)]
    roads, bulbs = [arc], []
    if r.random() < .55:
        top = arc[15]
        tip = (.5 + r.uniform(-.05, .05), min(.9, top[1] + .25))
        roads.append(qbez(top, ((top[0] + tip[0]) / 2 + .03, (top[1] + tip[1]) / 2), tip, 6))
        bulbs.append(tip)
    return roads, bulbs


def _grid(r: random.Random):
    x1, x2 = r.uniform(.25, .33), r.uniform(.67, .75)
    top, vm = r.uniform(.78, .88), r.uniform(.38, .5)
    a = qbez((x1, -.05), (x1 + r.uniform(-.03, .03), top / 2), (x1, top), 8)
    b = qbez((x2, -.05), (x2 + r.uniform(-.03, .03), top / 2), (x2, top), 8)

    def at(c, y):
        i = 1
        while i < len(c) - 1 and c[i][1] < y:
            i += 1
        p, q = c[i - 1], c[i]
        u = (y - p[1]) / (q[1] - p[1])
        return (p[0] + u * (q[0] - p[0]), y)

    return [a, b, [(x1, top), (x2, top)], [at(a, vm), at(b, vm)]], []


def _no_roads(r: random.Random):
    """Estate and green blocks have no public roads (estate drives: `_estate_sites`)."""
    return [], []


PATTERN_FN = {"culdesac": _culdesac, "loop": _loop, "crescent": _crescent,
              "grid": _grid, "estate": _no_roads, "green": _no_roads}


def estate_lot(drive: list[Pt]) -> Polygon:
    """The estate lot: ESTATE_LOT centred on the house site, square to the drive's last segment."""
    (ax, ay), (bx, by) = drive[-2], drive[-1]
    ul = math.hypot(bx - ax, by - ay)
    ux, uy = (bx - ax) / ul, (by - ay) / ul
    cx, cy = bx + ux * ESTATE_HOUSE_BACK, by + uy * ESTATE_HOUSE_BACK
    w, h = ESTATE_LOT
    return Polygon([(cx + sx * w / 2 * -uy + sy * h / 2 * ux, cy + sx * w / 2 * ux + sy * h / 2 * uy)
                    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def _estate_sites(r: random.Random, iq: list[Pt]) -> list[list[Pt]]:
    """Drives (unsnapped, map space) to 2–3 estate sites in the inset block quad `iq`.

    Sites are drawn at random but only kept if the whole lot lies inside the quad, at
    least ESTATE_GAP from every other estate lot, and its drive stays ESTATE_DRIVE_GAP from
    every other drive and lot (the built driveway has width). Where the first site lands decides what
    else fits (two side by side, or one shallow and one deep), so several arrangements are
    drawn and the one holding the most estates is kept (the first, on a tie).
    """
    want = 2 if r.random() < .5 else 3
    best: list[list[Pt]] = []
    for _ in range(ESTATE_ARRANGEMENTS):
        drives = _estate_arrangement(r, Polygon(iq), iq, want)
        if len(drives) > len(best):
            best = drives
        if len(best) == want:
            break
    return best


def _estate_arrangement(r: random.Random, inside: Polygon, iq: list[Pt], want: int) -> list[list[Pt]]:
    """One greedy arrangement: keep each random site that fits with those already kept."""
    drives: list[list[Pt]] = []
    lots: list[Polygon] = []
    for _ in range(ESTATE_TRIES):
        if len(drives) == want:
            break
        eu, ev = r.uniform(0, 1), r.uniform(.2, 1)   # anywhere; the lot must fit inside (checked below)
        su = eu + r.uniform(-.1, .1)
        unit = qbez((su, -.05), ((su + eu) / 2 + r.uniform(-.1, .1), ev * .5), (eu, ev), 10)
        pts = [bilinear(iq, u, v) for u, v in unit]
        lot, line = estate_lot(pts), LineString(pts)
        if not inside.contains(lot) or any(lot.distance(o) < ESTATE_GAP for o in lots):
            continue
        if any(line.distance(o) < ESTATE_DRIVE_GAP or lot.distance(LineString(d)) < ESTATE_DRIVE_GAP
               or line.distance(LineString(d)) < ESTATE_DRIVE_GAP for o, d in zip(lots, drives)):
            continue
        drives.append(pts)
        lots.append(lot)
    return drives


def _pick(r: random.Random, w: dict[str, float]) -> str:
    total = sum(w.values())
    t = r.random() * total
    for k, v in w.items():
        t -= v
        if t <= 0:
            return k
    return list(w)[-1]


# --- frame -------------------------------------------------------------------------

def _bend(r, a: Pt, b: Pt) -> list[Pt]:
    k = r.uniform(-18, 18)
    m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    dx, dy = b[0] - a[0], b[1] - a[1]
    ll = math.hypot(dx, dy)
    return qbez(a, (m[0] - dy / ll * k, m[1] + dx / ll * k), b, 14)


def _insert_vertex(pts: list[Pt], p: Pt, make_room: bool = False) -> Pt:
    """Make p (a point on polyline pts) one of its vertices, so junctions are shared vertices, and
    return the vertex used. No segment ends up shorter than MIN_SEGMENT (a sliver twists the road
    sweep): a p that close to an existing vertex becomes that vertex (two junctions that close are
    one), unless `make_room`, where plain interior vertices that close give way to p exactly."""
    for end in (pts[0], pts[-1]):
        if math.dist(p, end) < MIN_SEGMENT:
            return end
    if not make_room:
        near = min(pts, key=lambda q: math.dist(p, q))
        if math.dist(p, near) < MIN_SEGMENT:
            return near
    best_i, bd = 1, math.inf
    for i in range(1, len(pts)):
        d = project(p, pts[i - 1:i + 1])[1]
        if d < bd:
            best_i, bd = i, d
    pts.insert(best_i, p)
    near = [i for i in range(1, len(pts) - 1) if i != best_i and math.dist(pts[i], p) < MIN_SEGMENT]
    for i in reversed(near):
        del pts[i]
    return p


def _snap_end(pts: list[Pt], head: bool, frame: list[list[Pt]]) -> list[Pt]:
    """Trim the pattern end lying near the frame, attach it to the nearest frame point,
    and add that point to the frame road as a shared vertex."""
    a = list(pts) if head else list(reversed(pts))
    k = 0
    while k < len(a) - 2 and any(project(a[k], f)[1] < ENTRY_CLEAR for f in frame):
        k += 1
    a = a[k:]
    best, _, fi = min(((*project(a[0], f), i) for i, f in enumerate(frame)), key=lambda t: t[1])
    a.insert(0, _insert_vertex(frame[fi], best))
    return a if head else list(reversed(a))


@dataclass
class _Node:
    """A junction along a road: where other roads meet it (one point, all arms)."""
    s: float                       # distance along the road
    arms: list[tuple["Road", int, int]]   # (road, its end index or None for a crossing, side ±1 or 0)

    def mover(self, done: set[int]):
        """The one street that may slide here (a single uncurved local end), or None."""
        if len(self.arms) != 1:
            return None
        rd, e, _ = self.arms[0]
        return (rd, e) if e is not None and rd.cls == "local" and not rd.closed and rd.id not in done else None


def _nodes(P: "Road", roads: list["Road"], bulbs: list[Pt]) -> list[_Node]:
    """Every junction along P, in order: other roads' ends on it (not at P's own ends), crossings, and
    a cul-de-sac turnaround at P's end. A turnaround is where traffic turns, so it is spaced like a
    junction: a branch slid next to one left no room for a lane between them (seed 5, after the
    spacing rule). Its arm is (P, None, 0): fixed, and nothing coincides with it."""
    line = LineString(P.points)
    arms = []
    if not P.closed:
        for s_end, q in ((0.0, P.points[0]), (line.length, P.points[-1])):
            if any(math.dist(q, b) < 1 for b in bulbs):
                arms.append((s_end, (P, None, 0)))
    for o in roads:
        if o is P:
            continue
        ol = LineString(o.points)
        ends = [] if o.closed else [(0, o.points[0]), (-1, o.points[-1])]
        for e, q in ends:
            if line.distance(Point(q)) < 1e-6 and not any(math.dist(q, b) < 1 for b in bulbs) \
                    and not _ends_at(q, P):
                far = o.points[1] if e == 0 else o.points[-2]
                s = line.project(Point(q))
                a, b = line.interpolate(max(s - 1, 0)), line.interpolate(min(s + 1, line.length))
                side = 1 if (b.x - a.x) * (far[1] - a.y) - (b.y - a.y) * (far[0] - a.x) > 0 else -1
                arms.append((s, (o, e, side)))
        x = line.intersection(ol)
        for g in getattr(x, "geoms", [x]):
            if g.geom_type == "Point" and not _ends_at((g.x, g.y), P) and not _ends_at((g.x, g.y), o):
                arms.append((line.project(g), (o, None, 0)))
    nodes: list[_Node] = []
    for s, arm in sorted(arms, key=lambda t: (t[0], t[1][0].id)):
        if nodes and s - nodes[-1].s < 1e-6:
            nodes[-1].arms.append(arm)
        else:
            nodes.append(_Node(s, [arm]))
    return nodes


def _approach_angle(rd: "Road", e: int, P: "Road") -> float:
    """The angle (degrees, 0-90) between rd's first APPROACH_SQUARE from its end e and P there."""
    a = LineString(rd.points if e == 0 else rd.points[::-1])
    end = a.coords[0]
    q = a.interpolate(min(APPROACH_SQUARE, a.length))
    pl = LineString(P.points)
    s = pl.project(Point(end))
    p0, p1 = pl.interpolate(max(s - 1, 0)), pl.interpolate(min(s + 1, pl.length))
    u, v = (q.x - end[0], q.y - end[1]), (p1.x - p0.x, p1.y - p0.y)
    c = abs(u[0] * v[0] + u[1] * v[1]) / ((math.hypot(*u) * math.hypot(*v)) or 1.0)
    return math.degrees(math.acos(min(1.0, c)))


def _move_end(rd: "Road", e: int, q: Pt, P: "Road", side: int = 0) -> None:
    """Move rd's end onto q (a point of P). The approach leaves P square at q for APPROACH_SQUARE
    past P's edge (§4.9.M(4)(a)), then rejoins the street's old line no steeper than
    APPROACH_MIN_ANGLE allows. rd's other end never moves (it may hold a turnaround). `side` (±1,
    left/right of P's direction, as _nodes records it) says which side rd lies on; 0 = judge it
    from rd's next point, which is only safe when the end moves a short way."""
    a = list(rd.points) if e == 0 else list(reversed(rd.points))
    line, pline = LineString(a), LineString(P.points)
    s = pline.project(Point(q))
    t0, t1 = pline.interpolate(max(s - 1, 0)), pline.interpolate(min(s + 1, pline.length))
    tx, ty = t1.x - t0.x, t1.y - t0.y
    n = unit(-ty, tx)                               # P's left
    far = a[min(1, len(a) - 1)]
    if side < 0 or (side == 0 and (far[0] - q[0]) * n[0] + (far[1] - q[1]) * n[1] < 0):
        n = (-n[0], -n[1])
    steep = math.tan(math.radians(90 - APPROACH_MIN_ANGLE))
    hold = min(P.width / 2 + APPROACH_SQUARE, line.length / 2)
    h = line.interpolate(hold)
    gap = math.dist((q[0] + n[0] * hold, q[1] + n[1] * hold), (h.x, h.y))
    total = min(line.length, hold + gap / steep)
    for t in (hold, total):                         # vertices where the taper starts and ends
        if 0 < t < line.length:
            g = line.interpolate(t)
            _insert_vertex(a, (g.x, g.y))
    hx, hy = q[0] + n[0] * hold - h.x, q[1] + n[1] * hold - h.y      # the shift at the end of the approach
    out, t = [], 0.0
    for i, (x, y) in enumerate(a):
        if i:
            t += math.dist(a[i - 1], a[i])
        if t <= hold:
            out.append((q[0] + n[0] * t, q[1] + n[1] * t))
        else:
            w = max(0.0, 1 - (t - hold) / (total - hold)) if total > hold else 0.0
            out.append((x + hx * w, y + hy * w))
    out[0] = _insert_vertex(P.points, q)
    rd.points = [p for k, p in enumerate(out) if k == 0 or math.dist(p, out[k - 1]) >= MIN_SEGMENT]
    rd.points = rd.points if e == 0 else list(reversed(rd.points))


def _recrosses(rd: "Road", P: "Road") -> bool:
    """Whether rd, ending on P, meets P anywhere but there. Curving P can swing it past a branch's
    first points; the branch then crosses P a metre from its own tee, a crossing _space_junctions
    takes for a fixed junction (ring, mainline 7: a branch held 44.6 m from a turnaround)."""
    x = LineString(rd.points).intersection(LineString(P.points))
    return not (x.is_empty or x.geom_type == "Point")


def _far_side(rd: "Road", e: int, P: "Road", q: Pt) -> int:
    """Which side of P (±1, left/right of its direction, as _nodes records it) rd's far end lies on."""
    pl = LineString(P.points)
    s = pl.project(Point(q))
    a, b = pl.interpolate(max(s - 1, 0)), pl.interpolate(min(s + 1, pl.length))
    far = rd.points[-1 if e == 0 else 0]
    return 1 if (b.x - a.x) * (far[1] - a.y) - (b.y - a.y) * (far[0] - a.x) > 0 else -1


def _space_junctions(P: "Road", roads: list["Road"], done: set[int], bulbs: list[Pt]) -> None:
    """Junctions along P closer than JUNCTION_SPACING are made to coincide (under half the spacing,
    one street from each side: a four-way) or the street that may move slides away to the spacing;
    where it has no room to slide, an opposite pair coincides whatever the distance (the ordinance's
    first choice), and a street pressed against a fixed junction (a crossing or a turnaround) joins
    its neighbour on the far side from the other side of P, if that one is clear of the fixed one.
    Only streets not yet curved move. Pairs it can't resolve are left for check_network to report."""
    for _ in range(4 * len(roads)):
        nodes = _nodes(P, roads, bulbs)
        line = LineString(P.points)
        for i, (n0, n1) in enumerate(zip(nodes, nodes[1:])):
            d = n1.s - n0.s
            if d >= JUNCTION_SPACING:
                continue
            opposite = len(n0.arms) == len(n1.arms) == 1 and n0.arms[0][2] * n1.arms[0][2] == -1
            movers = [(n, o) for n, o in ((n1, n0), (n0, n1)) if n.mover(done)]
            movers.sort(key=lambda t: (_attached(t[0].mover(done)[0], roads), -t[0].mover(done)[0].id))
            tries = [(m, opposite and d < JUNCTION_SPACING / 2) for m in movers]
            if opposite and d >= JUNCTION_SPACING / 2:
                tries += [(m, True) for m in movers]      # no room to slide: coincide
            if len(movers) == 1 and not (n0.mover(done) and n1.mover(done)):
                n, fixed = movers[0]                      # pressed against a fixed junction
                j = i + 2 if n is n1 else i - 1           # its neighbour on the far side
                if 0 <= j < len(nodes):
                    o2 = nodes[j]
                    if (len(o2.arms) == 1 and o2.arms[0][2] * n.arms[0][2] == -1
                            and abs(o2.s - fixed.s) >= JUNCTION_SPACING):
                        tries.append(((n, o2), True))
            moved = False
            for (n, o), four_way in tries:
                rd, e = n.mover(done)
                if four_way:
                    target = o.s
                else:
                    # MIN_SEGMENT past it: the point may join a vertex up to that close (_insert_vertex)
                    target = o.s + (1 if n.s > o.s else -1) * (JUNCTION_SPACING + MIN_SEGMENT)
                    if not 0 < target < line.length or any(abs(m.s - target) < JUNCTION_SPACING - 1e-6
                                                         for m in nodes if m is not n and m is not o):
                        continue
                g = line.interpolate(target)
                # a slide inserts the exact point (snapping to a vertex could land short of the spacing)
                q = (g.x, g.y) if not four_way else next(p for p in P.points if math.dist(p, (g.x, g.y)) < 1e-6)
                _move_end(rd, e, q, P, n.arms[0][2])
                moved = True
                break
            if moved:
                break
        else:
            return


def _attached(rd: "Road", roads: list["Road"]) -> int:
    """How many other roads end on rd (its branches): the street with fewer moves first."""
    return sum(1 for o in roads if o is not rd and not o.closed and any(
        LineString(rd.points).distance(Point(q)) < 1e-6 for q in (o.points[0], o.points[-1])))


def _fill_block(roads: list[Road], bulbs: list[Pt], estate_drives: list[dict], frame: list[list[Pt]],
                q: list[Pt], ei: int, bi: int, pattern: str, local_width: float,
                r_pattern: random.Random, r_estates: random.Random) -> None:
    """Draw block bi's pattern into its frame quad q (entered from edge ei), snap the entries onto the
    frame roads, and append its local roads, bulbs and estate drives."""
    iq = inset_quad([q[(i + ei) % 4] for i in range(4)], BLOCK_INSET)
    unit_roads, unit_bulbs = PATTERN_FN[pattern](r_pattern)
    for up in unit_roads:
        pts = [bilinear(iq, u, v) for u, v in up]
        if up[0][1] < 0:
            pts = _snap_end(pts, True, frame)
        if up[-1][1] < 0:
            pts = _snap_end(pts, False, frame)
        closed = up[0] == up[-1]
        roads.append(Road(len(roads), "local", local_width, pts, bi, closed))
    bulbs += [bilinear(iq, u, v) for u, v in unit_bulbs]
    if pattern == "estate":
        for d in _estate_sites(r_estates, iq):
            estate_drives.append({"block": bi, "points": _snap_end(d, True, frame),
                                  "lot": list(estate_lot(d).exterior.coords)[:-1]})


def _join_and_curve(roads: list[Road], bulbs: list[Pt], n_frame: int) -> None:
    """Attach every free local end to the road it meets, then curve and space the local streets.
    roads[:n_frame] are the frame roads (already curved)."""
    # Internal junction ends: attach each free local end to the road it meets.
    branches: list[tuple[Road, int, int]] = []     # (road, end, the road it tees into)
    for rd in roads:
        if rd.cls != "local" or rd.closed:
            continue
        for e in (0, -1):
            p = rd.points[e]
            if any(math.dist(p, b) < 1 for b in bulbs):
                continue
            c, d, oi = min(((*project(p, o.points), o.id) for o in roads if o.id != rd.id), key=lambda t: t[1])
            if d < JUNCTION_SNAP:
                c = rd.points[e] = _insert_vertex(roads[oi].points, c)
                if roads[oi].closed or not any(math.dist(c, q) < 1e-9 for q in (roads[oi].points[0], roads[oi].points[-1])):
                    branches.append((rd, e, oi))          # a tee (a ring has no fixed ends), not two road ends meeting

    # Curve every local street (CENTRELINE_RADIUS), each after the streets it tees into: a curved
    # parent moves, so the branch's end is put back on it before the branch is curved in turn. Once
    # a road is final, the streets ending on it are spaced along it (_space_junctions); curving keeps
    # their ends, so the spacing holds.
    done = {rd.id for rd in roads if rd.cls != "local"}
    todo = [rd for rd in roads if rd.cls == "local"]
    for rd in roads[:n_frame]:
        _space_junctions(rd, roads, done, bulbs)
    while todo:
        ready = [rd for rd in todo if all(oi in done for b, _, oi in branches if b is rd)]
        if not ready:
            raise RuntimeError(f"roads {[rd.id for rd in todo]} tee into each other in a cycle")
        for rd in ready:
            rd.points = fillet(rd.points, CENTRELINE_RADIUS["local"], rd.closed)[0]
            done.add(rd.id)
            for child, e, oi in branches:              # put its branches' ends back on it, then space them
                if oi == rd.id:
                    q = _insert_vertex(rd.points, project(child.points[e], rd.points)[0])
                    child.points[e] = q
                    if _approach_angle(child, e, rd) < APPROACH_MIN_ANGLE:   # it meets the curved road askew
                        _move_end(child, e, q, rd)
                    elif _recrosses(child, rd):            # the curve swung past the branch's first points
                        _move_end(child, e, q, rd, _far_side(child, e, rd, q))
            _space_junctions(rd, roads, done, bulbs)
        todo = [rd for rd in todo if rd.id not in done]


def plan_streets(params: LayoutParams) -> StreetNetwork:
    r = stream(params.seed, "streets")
    W, D = params.map_width, params.map_depth
    AY = D - ARTERIAL_MARGIN   # prototype space: y grows southward, arterial near y = AY
    amp, wl = ARTERIAL_WAVE
    ph = r.uniform(0, 6)
    art = [(i * W / 60, AY + amp * math.sin(i * W / 60 / wl + ph)) for i in range(61)]
    art = fillet(art, CENTRELINE_RADIUS["arterial"])[0]

    C = (r.uniform(.4, .6) * W, r.uniform(.4, .56) * AY)
    T = (C[0] + r.uniform(-60, 60), 0.0)
    A = project((C[0] + r.uniform(-50, 50), AY), art)[0]
    A = _insert_vertex(art, A)
    L = (0.0, C[1] + r.uniform(-50, 50))
    R = (W, C[1] + r.uniform(-50, 50))
    v1, v2, h1, h2 = _bend(r, A, C), _bend(r, C, T), _bend(r, L, C), _bend(r, C, R)

    # Each collector is two bends meeting at C: curve the corner there, then make the two collectors'
    # crossing a shared vertex again (it moves off C by the curve's offset).
    ns = fillet(v1 + v2[1:], CENTRELINE_RADIUS["collector"])[0]
    ew = fillet(h1 + h2[1:], CENTRELINE_RADIUS["collector"])[0]
    x = LineString(ns).intersection(LineString(ew))
    if x.geom_type != "Point":
        raise RuntimeError(f"the collectors cross {x.geom_type}, not once")
    C = _insert_vertex(ns, (x.x, x.y), make_room=True)     # no junction is on either collector yet
    if _insert_vertex(ew, C, make_room=True) != C:
        raise RuntimeError("the collectors cross at one's end")
    roads = [Road(0, "arterial", params.arterial_width, art),
             Road(1, "collector", params.collector_width, ns),
             Road(2, "collector", params.collector_width, ew)]
    frame = [rd.points for rd in roads]

    quads = [([(0.0, 0.0), T, C, L], (1, 2)), ([T, (W, 0.0), R, C], (2, 3)),
             ([C, R, (W, AY), A], (0, 3)), ([L, C, A, (0.0, AY)], (0, 1))]
    neighbours = [(1, 3), (0, 2), (1, 3), (0, 2)]
    base = WEIGHTS[params.road_network]

    blocks: list[Block] = []
    bulbs: list[Pt] = []
    estate_drives: list[dict] = []
    for bi, (q, entries) in enumerate(quads):
        cx, cy = sum(p[0] for p in q) / 4, sum(p[1] for p in q) / 4
        area = abs(sum(p[0] * n[1] - n[0] * p[1] for p, n in zip(q, q[1:] + q[:1]))) / 2
        near_arterial = cy > AY * .55
        taken = {blocks[j].pattern for j in neighbours[bi] if j < len(blocks)}
        n_green = sum(b.pattern == "green" for b in blocks)
        w = {}
        for k, v in base.items():
            if k == "grid":
                v *= 2.5 if near_arterial else .4
                v *= 1.5 if "grid" in taken else 1
            if k == "estate":
                v *= 2 if area > W * AY / 4 else .6
                v = 0 if "estate" in taken else v
            if k in ("culdesac", "loop"):
                v *= .6 if near_arterial else 1.8
            if k == "green":
                v *= 1.5 if area > W * AY / 4 else 1
                v = 0 if n_green >= params.green_blocks_max else v
            w[k] = v
        pattern = _pick(r, w)
        ei = entries[0 if r.random() < .5 else 1]
        # Each block draws its pattern from its own stream: a change inside one block never reshuffles another.
        _fill_block(roads, bulbs, estate_drives, frame, q, ei, bi, pattern, params.local_width,
                    stream(params.seed, f"block:{bi}"), stream(params.seed, f"estates:{bi}"))
        blocks.append(Block(bi, list(q), [], pattern, ei))

    _join_and_curve(roads, bulbs, n_frame=3)

    # True block outlines: faces of the frame roads and the map border.
    border = box(0, 0, W, AY + amp + 1)
    faces = list(polygonize(unary_union([LineString(f) for f in frame] + [border.exterior])))
    for b in blocks:
        inside = Polygon(inset_quad(b.quad, BLOCK_INSET)).centroid
        face = next((f for f in faces if f.contains(inside)), None)
        if face is None:
            raise RuntimeError(f"block {b.id}: no frame face contains its centre")
        b.polygon = list(face.exterior.coords)[:-1]

    return _to_world(StreetNetwork(W, D, roads, blocks, bulbs, params.bulb_radius, params.exit_turnaround, estate_drives))


# --- ring: the suburb continuing past the map edge ----------------------------------
#
# plan_ring_streets plans a ring `reach` metres deep round the map with the same frame and patterns
# (surroundings fills it with low-detail lots and houses). It never touches the map's net.
#
#   continuations  every map road ending on the map edge runs on, same class and width, from that
#                  exact point along its exact tangent, then bends out square to the edge
#   loops          closed collectors round the map, splitting the ring into bands RING_BAND deep
#   cuts           each band is cut across into blocks: by continuations, by a diagonal at each
#                  corner, and wherever blocks would be longer than RING_BLOCK_MAX by a new radial
#                  collector (between two roads) or, next to the map, by a back-lot line (no new
#                  road may meet the map edge)
#   blocks         a frame quad and outline each, patterns picked by the map's rules, each block
#                  on its own stream
#
# Ids are list positions, like the map's (lots and placement index roads and blocks by id).
# roads[:len(edge_ends(net))] continue edge_ends(net), in that order.

RING_FIRST_LOOP = 150.0      # m past the map edge, at most: the first loop (a deeper first band shows empty from the edge)
RING_BAND = (120.0, 300.0)   # m: band depth between loops, least and most
RING_LOOP_JITTER = 20.0      # m: each side of a loop sits up to this much nearer or further, so rings don't read as rows
RING_LOOP_BULGE = 15.0       # m: each side of a loop bows in or out by up to this (inside BLOCK_INSET: patterns stay in their block)
RING_BLOCK_MAX = 300.0       # m: blocks longer than this along their band are cut in two
RING_BLOCK_MIN = 60.0        # m: a corner piece shorter than this joins the block round the corner
RING_PATTERN_MIN = 60.0      # m: a block whose inset quad is narrower has no pattern, only lots along its frame roads
CONTINUE_STRAIGHT = 30.0     # m: a continuation runs straight on this far before it bends
EDGE_TOL = 1e-6              # m: a road end this close to the map edge is on it

PATTERN_FN["frontage"] = _no_roads    # ring blocks too small for a pattern: lots along the frame roads only

# Sides of the map rectangle, counter-clockwise from the south: outward normal, direction along the side.
_SIDES = (((0.0, -1.0), (1.0, 0.0)), ((1.0, 0.0), (0.0, 1.0)), ((0.0, 1.0), (-1.0, 0.0)), ((-1.0, 0.0), (0.0, -1.0)))


def _dot(a: Pt, b: Pt) -> float:
    return a[0] * b[0] + a[1] * b[1]


def _add(p: Pt, d: Pt, s: float = 1.0) -> Pt:
    return (p[0] + d[0] * s, p[1] + d[1] * s)


@dataclass(frozen=True)
class EdgeEnd:
    """A map road end on the map edge."""
    road: int
    end: int          # 0 or -1
    point: Pt
    out: Pt           # unit tangent, leaving the map
    side: int         # index into _SIDES (0 south, 1 east, 2 north, 3 west)


def map_box(net: StreetNetwork) -> Polygon:
    """The map: what every road surface, lane, painted line, verge and lot is clipped to."""
    return box(-net.width / 2, -net.depth / 2, net.width / 2, net.depth / 2)


def _edge_side(net: StreetNetwork, p: Pt) -> int | None:
    """Which map side (index into _SIDES) the point lies on, or None."""
    hx, hy = net.width / 2, net.depth / 2
    return next((k for k, (n, _) in enumerate(_SIDES) if abs(_dot(p, n) - (hx if n[0] else hy)) < EDGE_TOL), None)


def edge_ends(net: StreetNetwork) -> list[EdgeEnd]:
    """Every map road end lying on the map edge, by road id then end."""
    out = []
    for rd in net.roads:
        if rd.closed:
            continue
        for e, prev in ((0, rd.points[1]), (-1, rd.points[-2])):
            p = rd.points[e]
            side = _edge_side(net, p)
            if side is not None:
                out.append(EdgeEnd(rd.id, e, p, unit(p[0] - prev[0], p[1] - prev[1]), side))
    return out


def run_past_edge(net: StreetNetwork, pts: list[Pt], reach: float) -> list[Pt]:
    """A centreline (a road's, or a piece of one) whose ends on the map edge run on past it along
    their own tangent, far enough that everything within `reach` metres either side of it has
    crossed the edge however slanted the exit: reach x (1 + tan) of the angle to the edge's
    normal. Anything built from it (a surface, a lane offset to one side, a painted line) and
    clipped to the map (within_map) then ends exactly on the edge. Built from the end itself,
    one side of a slanted exit fell short of the edge and the other ran past it."""
    pts = list(pts)
    first, last = pts[0], pts[-1]
    for p, prev, at_end in ((first, pts[1], False), (last, pts[-2], True)):
        side = _edge_side(net, p)
        if side is None:
            continue
        out = unit(p[0] - prev[0], p[1] - prev[1])
        cos = abs(_dot(out, _SIDES[side][0]))
        tip = _add(p, out, reach * (1.0 + math.sqrt(max(1.0 - cos * cos, 0.0)) / cos))
        pts = pts + [tip] if at_end else [tip] + pts
    return pts


def surface_points(net: StreetNetwork, rd: Road, reach: float) -> list[Pt]:
    """rd's centreline run past the map edge (run_past_edge) for anything reaching `reach`
    metres either side of it: the road surface, its verge, lanes and painted lines."""
    return list(rd.points) if rd.closed else run_past_edge(net, rd.points, reach)


def within_map(net: StreetNetwork, line: LineString) -> LineString:
    """A line built from run_past_edge points, cut where it crosses the map edge, in its own
    direction. It must cross only at its ends (one piece inside)."""
    g = line.intersection(map_box(net))
    if g.geom_type != "LineString" or g.is_empty:
        raise ValueError(f"a line run past the map edge is not one piece inside the map: {g.geom_type}")
    if line.project(Point(g.coords[0])) > line.project(Point(g.coords[-1])):
        g = LineString(list(g.coords)[::-1])
    return g


def _continuation(end: EdgeEnd, R: float, outer: float) -> list[Pt]:
    """From the end point along its tangent, then one bend (radius >= R) out square to its side,
    to the outer boundary `outer` metres from the map centre along the side's normal."""
    n = _SIDES[end.side][0]
    c = _dot(end.out, n)
    if c <= 0:
        raise RuntimeError(f"road {end.road} doesn't leave the map at its edge end")
    turn = math.acos(min(1.0, c))
    k = _add(end.point, end.out, CONTINUE_STRAIGHT + R * math.tan(turn / 2))
    pts = [end.point, k, _add(k, n, outer - _dot(k, n))] if turn > 1e-9 else [end.point, _add(end.point, n, outer - _dot(end.point, n))]
    pts = fillet(pts, R)[0]
    pts[0] = end.point                       # exact, whatever the fillet's arithmetic
    return pts


def _loop_offsets(reach: float) -> list[float]:
    """Distances past the map edge of the loops: the first at most RING_FIRST_LOOP, then every band
    at most RING_BAND[1] deep, the last band at least RING_BAND[0]."""
    lo, hi = RING_BAND
    first = min(RING_FIRST_LOOP, reach / 2)
    if reach - first < lo:
        return []
    out = [first]
    while reach - out[-1] > hi:
        out.append(out[-1] + max(lo, min(hi, (reach - out[-1]) / 2)))
    return out


def _ring_loop(r: random.Random, hx: float, hy: float, c: float) -> list[Pt]:
    """A closed collector about c past the map edge: each side nearer or further and bowed a little."""
    off = [c + r.uniform(-RING_LOOP_JITTER, RING_LOOP_JITTER) for _ in _SIDES]
    corners = []
    for k in range(4):                       # corner between side k and side k+1
        n0, n1 = _SIDES[k][0], _SIDES[(k + 1) % 4][0]
        corners.append((n0[0] * (hx + off[k]) + n1[0] * (hx + off[(k + 1) % 4]),
                        n0[1] * (hy + off[k]) + n1[1] * (hy + off[(k + 1) % 4])))
    pts: list[Pt] = []
    for k in range(4):
        a, b = corners[k - 1], corners[k]
        m = _add(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), _SIDES[k][0], r.uniform(-RING_LOOP_BULGE, RING_LOOP_BULGE))
        pts += qbez(a, m, b, 14)[:-1]
    pts.append(pts[0])
    return fillet(pts, CENTRELINE_RADIUS["collector"], True)[0]


@dataclass
class _Cut:
    """A line across a band: its ends on the band's inner and outer edges, and where it crosses the
    band's middle, measured along the side."""
    inner: Pt
    outer: Pt
    a: float
    road: int | None = None          # the road it is, or None (a back-lot line or corner diagonal)


def _far_hit(line: LineString, curve, n: Pt) -> Pt:
    """The point where `line` meets `curve` furthest out along n."""
    x = line.intersection(curve)
    pts = [(g.x, g.y) for g in getattr(x, "geoms", [x]) if g.geom_type == "Point"]
    if not pts:
        raise RuntimeError("a ring cut misses its band edge")
    return max(pts, key=lambda p: _dot(p, n))


def _pattern_fits(q: list[Pt], ei: int, road: Road, frame: list[list[Pt]], face: Polygon, fixed: list[Pt],
                  placed: list[Pt], drawn: tuple[list[list[Pt]], list[Pt]]) -> bool:
    """Whether a pattern drawn into quad q from edge ei can be built in its block: snapped onto the
    frame as _fill_block will (on copies of `frame`), its entries land on `road`, its curved streets
    stay simple and inside the block outline `face`, and its junctions keep JUNCTION_SPACING.

    Patterns are drawn as shares of their block, and ring blocks are smaller than the map's, so
    each of these failed in a sweep before it was measured here:
    - entries closer than the spacing, to each other or to the frame's own junctions on the road
      (`fixed`: crossings and radial tees, from either side of it), where _space_junctions can't
      slide them: a grid's arms 40.6 m apart (mainline 7, reach 300); an entry 10.3 m from the tee of
      a radial joining from across the loop (older 48)
    - entries closer than the spacing to another block's entries on the road (`placed`): the spacer
      makes such pairs four-ways by moving either one, which brought a crescent's arms within the
      spacing of each other (postwar 26: 38.7 m; older 0, reach 250: 41 m). Ring entries keep the
      full spacing from each other instead (coincide or 45.7 m apart allows either)
    - tees and turnarounds along a pattern's own streets (a branch between a crossing and a
      turnaround, reach 250)
    - a loop's ring too tight for the local radius threw points 400 m away when curved (postwar 46,
      reach 250); a crescent arm near a side road snapped onto that road, along the block's edge
      (mainline 5)."""
    rq = [q[(i + ei) % 4] for i in range(4)]
    iq = inset_quad(rq, BLOCK_INSET)
    unit_roads, unit_bulbs = drawn
    lines = [[bilinear(iq, u, v) for u, v in up] for up in unit_roads]
    bulbs = [bilinear(iq, u, v) for u, v in unit_bulbs]
    frame_copy = [list(f) for f in frame]
    line = LineString(road.points)
    entries = []
    inside = face.buffer(1e-6)
    for pts, up in zip(lines, unit_roads):
        for head, e in ((True, 0), (False, -1)):
            if up[e][1] < 0:
                pts = _snap_end(pts, head, frame_copy)
                if line.distance(Point(pts[e])) > 1e-6:
                    return False                     # it snapped onto another road
                entries.append(line.project(Point(pts[e])))
        curved = LineString(fillet(pts, CENTRELINE_RADIUS["local"], up[0] == up[-1])[0])
        if not curved.is_simple or not inside.contains(curved):
            return False

    def apart(a: float, b: float) -> float:          # along the road (round a ring's seam)
        d = abs(a - b)
        return min(d, line.length - d) if road.closed else d

    others = [line.project(Point(p)) for p in placed + fixed if line.distance(Point(p)) < 1e-6]
    if any(apart(a, b) < JUNCTION_SPACING for i, a in enumerate(entries) for b in entries[i + 1:] + others):
        return False
    spots = []
    for i, pts in enumerate(lines):
        ln = LineString(pts)
        on = [s for s, p in ((0.0, pts[0]), (ln.length, pts[-1])) if any(math.dist(p, b) < 1 for b in bulbs)]
        for j, other in enumerate(lines):
            if j != i:
                on += [ln.project(Point(p)) for p in (other[0], other[-1])
                       if ln.distance(Point(p)) < JUNCTION_SNAP and min(math.dist(p, pts[0]), math.dist(p, pts[-1])) > JOINT_SNAP]
        spots.append(on)
    return all(b - a >= JUNCTION_SPACING for on in spots for a, b in zip(sorted(on), sorted(on)[1:]))


def plan_ring_streets(net: StreetNetwork, params: LayoutParams, reach: float) -> StreetNetwork:
    """The ring `reach` metres deep round the map `net` (read only): continuations of the map's
    roads, a frame of collectors, and a pattern in each block. Same centred coordinates; width and
    depth are the map's plus 2·reach. See the section comment above."""
    hx, hy = net.width / 2, net.depth / 2
    ox, oy = hx + reach, hy + reach
    rf = stream(params.seed, "ring_streets/frame")
    rp = stream(params.seed, "ring_streets/patterns")
    width = {"arterial": params.arterial_width, "collector": params.collector_width, "local": params.local_width}

    def side_origin(k: int) -> Pt:           # side k starts at this map corner (counter-clockwise)
        n, t = _SIDES[k]
        return (n[0] * hx - t[0] * hx, n[1] * hy - t[1] * hy)

    def along(k: int, p: Pt) -> float:
        return _dot((p[0] - side_origin(k)[0], p[1] - side_origin(k)[1]), _SIDES[k][1])

    # Continuations, then the loops; each continuation crosses each loop once, at a shared vertex.
    ends = edge_ends(net)
    roads: list[Road] = []
    for e in ends:
        src = net.roads[e.road]
        out = ox if _SIDES[e.side][0][0] else oy
        roads.append(Road(len(roads), src.cls, src.width,
                          _continuation(e, CENTRELINE_RADIUS[src.cls], out)))
    offsets = _loop_offsets(reach)
    loops = []
    fixed: list[Pt] = []                     # where frame roads meet: patterns keep their entries clear of these
    for c in offsets:
        rd = Road(len(roads), "collector", width["collector"], _ring_loop(rf, hx, hy, c), closed=True)
        roads.append(rd)
        loops.append(rd)
        for cont in roads[:len(ends)]:
            x = LineString(cont.points).intersection(LineString(rd.points))
            if x.geom_type != "Point":
                raise RuntimeError(f"continuation {cont.id} crosses loop {rd.id} {x.geom_type}, not once")
            p = _insert_vertex(cont.points, (x.x, x.y), make_room=True)
            if _insert_vertex(rd.points, p, make_room=True) != p:
                raise RuntimeError(f"continuation {cont.id} meets loop {rd.id} at its end")
            fixed.append(p)

    # Band edges, inside out: the map, the loops, the outer boundary.
    edges = ([box(-hx, -hy, hx, hy).exterior] + [LineString(rd.points) for rd in loops]
             + [box(-ox, -oy, ox, oy).exterior])
    diag_pts = [[(n0[0] * hx + n1[0] * hx, n0[1] * hy + n1[1] * hy)
                 for n0, n1 in ((_SIDES[k][0], _SIDES[(k + 1) % 4][0]) for k in range(4))]]
    for rd, c in zip(loops, offsets):        # a loop's corner: its point nearest the corner it rounds
        diag_pts.append([project(_add(_add(p, _SIDES[k][0], c), _SIDES[(k + 1) % 4][0], c), rd.points)[0]
                         for k, p in enumerate(diag_pts[0])])
    diag_pts.append([(n0[0] * ox + n1[0] * ox, n0[1] * oy + n1[1] * oy)
                     for n0, n1 in ((_SIDES[k][0], _SIDES[(k + 1) % 4][0]) for k in range(4))])

    def mid_a(k: int, p: Pt, q: Pt) -> float:
        return along(k, ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2))

    lines: list[list[Pt]] = []              # back-lot lines and kept diagonals (block edges that aren't roads)
    pieces = []                              # (band, side, cut a, cut b)
    n_bands = len(edges) - 1
    for b in range(n_bands):
        cuts_by_side = []
        for k in range(4):
            d0 = _Cut(diag_pts[b][k - 1], diag_pts[b + 1][k - 1], 0.0)
            d1 = _Cut(diag_pts[b][k], diag_pts[b + 1][k], 0.0)
            d0.a, d1.a = mid_a(k, d0.inner, d0.outer), mid_a(k, d1.inner, d1.outer)
            cuts = [d0, d1]
            for rd, e in zip(roads, ends):
                if e.side != k:
                    continue
                line = LineString(rd.points)
                inner = e.point if b == 0 else _far_hit(line, edges[b], _SIDES[k][0])
                outer = _far_hit(line, edges[b + 1], _SIDES[k][0]) if b + 1 < n_bands else rd.points[-1]
                cuts.append(_Cut(inner, outer, mid_a(k, inner, outer), rd.id))
            cuts.sort(key=lambda c: c.a)
            cuts_by_side.append(cuts)
        # A corner piece too short to be a block joins the block round the corner (its diagonal goes),
        # unless both sides' pieces there are short.
        short_start = [len(c) > 2 and c[1].a - c[0].a < RING_BLOCK_MIN for c in cuts_by_side]
        short_end = [len(c) > 2 and c[-1].a - c[-2].a < RING_BLOCK_MIN for c in cuts_by_side]
        for k in range(4):                   # diagonal k is the end of side k and the start of side k+1
            drop_end = short_end[k] and not short_start[(k + 1) % 4]
            drop_start = short_start[(k + 1) % 4] and not short_end[k]
            if not (drop_end or drop_start):
                lines.append([diag_pts[b][k], diag_pts[b + 1][k]])
            short_end[k], short_start[(k + 1) % 4] = drop_end, drop_start
        for k, cuts in enumerate(cuts_by_side):
            n, t = _SIDES[k]
            cuts = cuts[1 if short_start[k] else 0: len(cuts) - (1 if short_end[k] else 0)]
            if short_start[k] or short_end[k]:   # the dropped piece's far cut is a block edge, the diagonal isn't
                pass
            while True:
                i = max(range(len(cuts) - 1), key=lambda i: cuts[i + 1].a - cuts[i].a)
                if cuts[i + 1].a - cuts[i].a <= RING_BLOCK_MAX:
                    break
                a = (cuts[i].a + cuts[i + 1].a) / 2
                o = _add(side_origin(k), t, a)
                ray = LineString([_add(o, n, -max(ox, oy)), _add(o, n, 2 * reach)])
                inner, outer = _far_hit(ray, edges[b], n), _far_hit(ray, edges[b + 1], n)
                cut = _Cut(inner, outer, a)
                if 0 < b:                    # between two roads: a radial collector teeing into both
                    pts = [_insert_vertex(loops[b - 1].points, inner)]
                    pts.append(_insert_vertex(loops[b].points, outer) if b + 1 < n_bands else outer)
                    cut.inner, cut.outer = pts
                    fixed += pts if b + 1 < n_bands else pts[:1]
                    cut.road = len(roads)
                    roads.append(Road(len(roads), "collector", width["collector"], pts))
                else:                        # next to the map: a back-lot line
                    lines.append([inner, outer])
                cuts.insert(i + 1, cut)
            pieces += [(b, k, ca, cb) for ca, cb in zip(cuts, cuts[1:])]
    n_frame = len(roads)
    frame = [rd.points for rd in roads]

    # Faces of the frame: every road, back-lot line and diagonal, nudged past its ends so it nodes.
    def nudged(pts: list[Pt]) -> LineString:
        a, b = unit(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1]), unit(pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1])
        return LineString([_add(pts[0], a, .5)] + list(pts) + [_add(pts[-1], b, .5)])

    graph = [nudged(rd.points) if not rd.closed else LineString(rd.points) for rd in roads]
    graph += [nudged(p) for p in lines] + edges
    faces = list(polygonize(unary_union(graph)))

    # Blocks: quad [inner a, inner b, outer b, outer a]; edges 0 inner, 1 cut b, 2 outer, 3 cut a.
    arterials = [LineString(rd.points) for rd in roads if rd.cls == "arterial"]
    near_depth = .45 * (net.depth - ARTERIAL_MARGIN)          # the map's "near the arterial" band
    big = net.width * (net.depth - ARTERIAL_MARGIN) / 4         # the map's "big block" area
    gap = max(width.values()) + 1.0                             # blocks across one road are neighbours
    others = [(Polygon(b.polygon), b.pattern) for b in net.blocks]
    base = WEIGHTS[params.road_network]
    blocks: list[Block] = []
    bulbs: list[Pt] = []
    estate_drives: list[dict] = []
    for b, k, ca, cb in pieces:
        bi = len(blocks)
        q = [ca.inner, cb.inner, cb.outer, ca.outer]
        iq = inset_quad(q, BLOCK_INSET)
        centre = Polygon(iq).centroid
        face = next((f for f in faces if f.contains(centre)), None)
        if face is None:
            raise RuntimeError(f"ring block {bi}: no frame face contains its centre")
        poly = list(face.exterior.coords)[:-1]
        entries = [i for i, road in ((0, b > 0), (1, cb.road is not None), (2, b + 1 < n_bands),
                                     (3, ca.road is not None)) if road]
        if not entries:
            raise RuntimeError(f"ring block {bi} has no road on its frame")
        edge_road = {0: loops[b - 1] if b > 0 else None, 1: roads[cb.road] if cb.road is not None else None,
                     2: loops[b] if b + 1 < n_bands else None, 3: roads[ca.road] if ca.road is not None else None}
        narrow = min(math.dist(iq[i], iq[(i + 1) % 4]) for i in range(4)) < RING_PATTERN_MIN
        if narrow or not Polygon(iq).is_valid or Polygon(iq).area <= 0:
            pattern = "frontage"
        else:
            area = Polygon(q).area
            near_arterial = any(a.distance(centre) < near_depth for a in arterials)
            touching = [p for poly2, p in others + [(Polygon(o.polygon), o.pattern) for o in blocks]
                        if face.distance(poly2) < gap]
            n_green = sum(o.pattern == "green" for o in blocks)
            w = {}
            for name, v in base.items():
                if name == "grid":
                    v *= 2.5 if near_arterial else .4
                    v *= 1.5 if "grid" in touching else 1
                if name == "estate":
                    v *= 2 if area > big else .6
                    v = 0 if "estate" in touching else v
                if name in ("culdesac", "loop"):
                    v *= .6 if near_arterial else 1.8
                if name == "green":
                    v *= 1.5 if area > big else 1
                    v = 0 if n_green >= params.green_blocks_max else v
                w[name] = v
            # The pattern and entry edge drawn; if its streets can't be spaced on any of the block's
            # road edges, the pattern is struck off and another drawn.
            while True:
                if not any(w.values()):
                    pattern = "frontage"
                    break
                pattern = _pick(rp, w)
                drawn = PATTERN_FN[pattern](stream(params.seed, f"ring_streets/block:{bi}"))
                placed = [rd.points[e] for rd in roads[n_frame:] if not rd.closed for e in (0, -1)]
                order = rp.sample(entries, len(entries))
                ei = next((i for i in order if _pattern_fits(q, i, edge_road[i], frame, face, fixed, placed, drawn)), None)
                if ei is not None:
                    break
                w[pattern] = 0
        if pattern == "frontage":
            ei = entries[0]
        _fill_block(roads, bulbs, estate_drives, frame, q, ei, bi, pattern, params.local_width,
                    stream(params.seed, f"ring_streets/block:{bi}"), stream(params.seed, f"ring_streets/estates:{bi}"))
        blocks.append(Block(bi, q, poly, pattern, ei))

    _join_and_curve(roads, bulbs, n_frame)
    return StreetNetwork(net.width + 2 * reach, net.depth + 2 * reach, roads, blocks, bulbs,
                         params.bulb_radius, params.exit_turnaround, estate_drives)


def _to_world(net: StreetNetwork) -> StreetNetwork:
    """Prototype space (y south) → world (y north, origin at map centre)."""
    W, D = net.width, net.depth

    def f(p: Pt) -> Pt:
        return (p[0] - W / 2, D / 2 - p[1])

    for rd in net.roads:
        rd.points = [f(p) for p in rd.points]
    for b in net.blocks:
        b.quad = [f(p) for p in b.quad]
        b.polygon = [f(p) for p in b.polygon]
    net.bulbs = [f(p) for p in net.bulbs]
    for d in net.estate_drives:
        d["points"] = [f(p) for p in d["points"]]
        d["lot"] = [f(p) for p in d["lot"]]
    return net


# --- checks ------------------------------------------------------------------------

def check_network(net: StreetNetwork, tol: float = 1e-6) -> list[str]:
    """Problems that must fail the build: junctions that miss their road, streets that cross, bends
    tighter than the class's design radius (CENTRELINE_RADIUS), segments shorter than MIN_SEGMENT,
    junctions along a road closer than JUNCTION_SPACING (unless they coincide)."""
    problems = []
    for rd in net.roads:
        short = min(math.dist(a, b) for a, b in zip(rd.points, rd.points[1:]))
        if short < MIN_SEGMENT - tol:
            problems.append(f"road {rd.id}: a {short:.3f} m segment, under {MIN_SEGMENT} m (it twists the road sweep)")
        rad, at = min_radius(rd.points, rd.closed)
        if rad < CENTRELINE_RADIUS[rd.cls] * (1 - RADIUS_TOL):
            problems.append(f"road {rd.id} ({rd.cls}): bends at radius {rad:.1f} m near ({at[0]:.0f}, {at[1]:.0f}), "
                            f"under the {CENTRELINE_RADIUS[rd.cls]} m design minimum")
    for rd in net.roads:
        if rd.cls != "local" or rd.closed:
            continue
        for e in (0, -1):
            p = rd.points[e]
            if any(math.dist(p, b) < 1 for b in net.bulbs):
                continue
            gap = min(project(p, o.points)[1] for o in net.roads if o.id != rd.id)
            if gap > tol:
                problems.append(f"road {rd.id} end {e}: misses its junction by {gap:.3f} m")
            elif not any(math.dist(p, q) < tol for o in net.roads if o.id != rd.id for q in o.points):
                problems.append(f"road {rd.id} end {e}: junction is not a vertex of the road it meets")
    for P in net.roads:
        nodes = _nodes(P, net.roads, net.bulbs)
        for a, b in zip(nodes, nodes[1:]):
            if b.s - a.s < JUNCTION_SPACING - 1e-3:
                problems.append(f"road {P.id} ({P.cls}): junctions {b.s - a.s:.1f} m apart, under the "
                                f"{JUNCTION_SPACING} m spacing (offset intersections coincide or move apart)")
    outlines = [tuple(b.polygon) for b in net.blocks]
    if len(set(outlines)) != len(outlines):
        problems.append("two blocks share one outline: a frame junction isn't a shared vertex")
    for b in net.blocks:
        poly = Polygon(b.polygon)
        for rd in (x for x in net.roads if x.block == b.id):
            if not poly.buffer(1e-6).contains(LineString(rd.points)):
                problems.append(f"road {rd.id} leaves its block {b.id}")
    for i, a in enumerate(net.roads):
        for b in net.roads[i + 1:]:
            for p, q in zip(a.points, a.points[1:]):
                for s, t in zip(b.points, b.points[1:]):
                    if segments_cross(p, q, s, t):
                        problems.append(f"roads {a.id} and {b.id} cross outside a junction")
                        break
    for i, a in enumerate(net.estate_drives):
        for j, b in enumerate(net.estate_drives[i + 1:], i + 1):
            if Polygon(a["lot"]).distance(Polygon(b["lot"])) < ESTATE_GAP - tol:
                problems.append(f"estate lots {i} and {j} are closer than {ESTATE_GAP} m")
            if LineString(a["points"]).intersects(LineString(b["points"])):
                problems.append(f"estate drives {i} and {j} cross")
            if min(LineString(a["points"]).distance(Polygon(b["lot"])),
                   LineString(b["points"]).distance(Polygon(a["lot"]))) < ESTATE_DRIVE_GAP - tol:
                problems.append(f"estate drive {i} or {j} passes within {ESTATE_DRIVE_GAP} m of the other's lot")
    return problems


JOINT_SNAP = 1.0   # metres: road ends closer than this meet


# Curb returns: the rounded inside corner where a street meets another road (Streets v1).
# Radius by road class, the smaller road's applying: typical US residential practice is 15-25 ft
# on local streets and 25-35 ft where collectors meet (AASHTO / NACTO ranges); arterial
# corners larger still.
CURB_RETURN = {"local": 6.0, "collector": 9.0, "arterial": 12.0}
RETURN_MIN_AREA = 0.05     # m²: a fill smaller than this is rounding noise (a curved road's own chords), not a corner


@dataclass(frozen=True)
class Meeting:
    """Where two roads meet. kind "t": road `a` ends at `b`, which passes through; "cross": both
    pass through (a four-way with no road ending); "bend": both end there (a joint). `fills` are
    the curb returns that round its corners, `corners` the same with their geometry."""
    point: Pt
    a: Road
    b: Road
    kind: str
    fills: tuple[Polygon, ...]
    corners: tuple["Corner", ...] = ()


@dataclass(frozen=True)
class Corner:
    """One rounded corner (a curb return). `ends` are where it meets the two road edges, on
    `roads` (in that order): the pavement edge is straight road before each end and the arc
    between them. `centre`, `radius`: the arc's circle. An inside corner's centre lies off the
    pavement and its verge runs round inside the circle; a bend's outer corner (`outer`) is
    centred on the joint point, its verge beyond the arc. Normals from the centre through the
    ends are where the corner's verge meets each road's own (street_edge.verge_bands); the chord
    between a road's ends at one meeting is that road's mouth (stop bars, crosswalks)."""
    fill: Polygon
    centre: Pt
    radius: float
    ends: tuple[Pt, Pt]
    roads: tuple[int, int]
    outer: bool = False


ARC_STEP = math.pi / 32  # rad: a return's arc has a point every 5.6 degrees (as a buffer's default)


def _turn_cross(a, v, b):
    """> 0 where a -> v -> b turns left."""
    return (v[0] - a[0]) * (b[1] - v[1]) - (v[1] - a[1]) * (b[0] - v[0])


def _arc(o, r, frm, to):
    """Points strictly between frm and to on the circle (o, r), the short way round."""
    a0 = math.atan2(frm[1] - o[1], frm[0] - o[0]); a1 = math.atan2(to[1] - o[1], to[0] - o[0])
    d = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
    m = max(1, math.ceil(abs(d) / ARC_STEP))
    return [(o[0] + r * math.cos(a0 + d * i / m), o[1] + r * math.sin(a0 + d * i / m)) for i in range(1, m)]


def _ring_between(c, s0, s1):
    """A ring's own vertices strictly between positions s0 < s1, where a position is
    (segment index k, fraction t along c[k] -> c[k+1])."""
    n = len(c); k0, k1 = s0[0], s1[0]
    out, k = [], (k0 + 1) % n
    steps = (k1 - k0) % n
    for _ in range(steps):
        out.append(c[k]); k = (k + 1) % n
    return out


# m: a grown outline's concave vertex is only a first guess at the circle's centre (its arcs are chorded,
# and a curved leg's offset is a polyline): up to ~1 cm off measured (mainline 17, a T into a loop road,
# where a 1 cm gate lost the corner). Candidates within this are refined and checked exactly.
FILLET_NEAR = 0.05


def _nearest_on(c, k, o):
    """(fraction along, point) of ring segment c[k] -> c[k+1] nearest o."""
    q0, q1 = c[k], c[(k + 1) % len(c)]
    dx, dy = q1[0] - q0[0], q1[1] - q0[1]; L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((o[0] - q0[0]) * dx + (o[1] - q0[1]) * dy) / L2))
    return t, (q0[0] + dx * t, q0[1] + dy * t)


def _local_minima(c, near, below):
    """The ring's points nearest a centre, one per contact: a segment's nearest point inside it,
    or a vertex nearest on both its segments (listed once); only those closer than `below`."""
    n = len(c); out = []
    for d, k, t, q in near:
        if d >= below:
            continue
        if 1e-12 < t < 1 - 1e-12:
            out.append((d, k, t, q))
        elif t >= 1 - 1e-12 and near[(k + 1) % n][2] <= 1e-12:
            out.append((d, k, 1.0, c[(k + 1) % n]))
    return out


LEG_TURN = math.radians(5)   # contacts whose outline directions differ less than this lie on one leg


def _leg_pairs(c, minima):
    """Candidate contact pairs, one on each leg (their outline directions differ by more than
    LEG_TURN), nearest each other along the outline first: a curved leg (a polyline bending round
    the circle) gives several near-equal contacts, and only one pair fits the circle clear of it."""
    n = len(c)
    def heading(k):
        q0, q1 = c[k], c[(k + 1) % n]
        return math.atan2(q1[1] - q0[1], q1[0] - q0[0])
    def apart(a, b):
        return abs((heading(a[1]) - heading(b[1]) + math.pi) % (2 * math.pi) - math.pi)
    def gap(a, b):
        d = (b[1] - a[1]) % n
        return min(d, n - d)
    pairs = [(a, b) for i, a in enumerate(minima) for b in minima[i + 1:] if apart(a, b) >= LEG_TURN]
    return sorted(pairs, key=lambda ab: (gap(*ab), ab[0][1], ab[1][1]))


def _same_leg(c, j, k):
    """Ring segments j and k (neighbours) run within LEG_TURN of each other's direction."""
    n = len(c)
    def heading(i):
        q0, q1 = c[i], c[(i + 1) % n]
        return math.atan2(q1[1] - q0[1], q1[0] - q0[0])
    return abs((heading(j) - heading(k) + math.pi) % (2 * math.pi) - math.pi) < LEG_TURN


def _fillet_contacts(c, o0, r):
    """The circle of radius r near centre o0 that touches the ring once on each leg and nowhere
    comes closer than r: refined so it lies exactly r from both contacts (each step solves the two
    tangent-line conditions). Returns (centre, [(segment, fraction, point)] x2 in ring order), or None."""
    n = len(c)
    near0 = [(math.dist(_nearest_on(c, k, o0)[1], o0), k) + _nearest_on(c, k, o0) for k in range(n)]
    for a, b in _leg_pairs(c, _local_minima(c, near0, r + FILLET_NEAR)):
        o, ks = o0, (a[1], b[1])
        for _ in range(16):
            # on a curved leg the contact slides as the centre moves: follow it onto a neighbouring
            # segment of the same leg (one turning less than LEG_TURN) when that one is nearer
            ks = tuple(min([k] + [j for j in ((k - 1) % n, (k + 1) % n) if _same_leg(c, j, k)],
                           key=lambda j: math.dist(_nearest_on(c, j, o)[1], o)) for k in ks)
            rows, rhs = [], []
            for k in ks:
                t, q = _nearest_on(c, k, o); d = math.dist(q, o)
                if d < 1e-9:
                    break
                nx, ny = (o[0] - q[0]) / d, (o[1] - q[1]) / d
                rows.append((nx, ny)); rhs.append(r + q[0] * nx + q[1] * ny)
            if len(rows) < 2:
                break
            det = rows[0][0] * rows[1][1] - rows[0][1] * rows[1][0]
            if abs(det) < 1e-9:
                break
            o2 = ((rhs[0] * rows[1][1] - rows[0][1] * rhs[1]) / det, (rows[0][0] * rhs[1] - rhs[0] * rows[1][0]) / det)
            moved = math.dist(o2, o); o = o2
            if moved < 1e-10:
                break
        contacts = [(k,) + _nearest_on(c, k, o) for k in ks]
        if all(abs(math.dist(q, o) - r) < 1e-6 for _, _, q in contacts) and \
                min(math.dist(_nearest_on(c, k, o)[1], o) for k in range(n)) > r - 1e-6:
            return o, sorted(contacts, key=lambda x: (x[0], x[1]))
    return None


def _fillets(local, p, keep, r, bend):
    """Each inside corner of two roads' union `local`, rounded by a circle of radius r, built from
    the union's own outline: the circle's centre is the concave vertex of local grown by r (it lies
    r from both legs, straight or curved); the fill runs along the outline's own vertices between
    the two points the circle touches, and back round the arc. So the fill and the road share their
    edge exactly. A bend's outer V (both road ends' square caps) is filled from the two cap corners
    round the joint point instead."""
    polys, sectors, seen = [], [], []
    grown = local.buffer(r, quad_segs=32)
    centres = []
    for g in getattr(grown, "geoms", [grown]):
        for ring in [g.exterior, *g.interiors]:
            c = list(ring.coords)[:-1]; n = len(c)
            for k in range(n):
                a, v, b = c[k - 1], c[k], c[(k + 1) % n]
                if math.dist(v, p) <= keep and (_turn_cross(a, v, b) > 0) != ring.is_ccw:
                    centres.append(v)
    for g in getattr(local, "geoms", [local]):
        for ring in [g.exterior, *g.interiors]:
            c = list(ring.coords)[:-1]; n = len(c)
            if bend:
                for k in range(n):
                    if math.dist(c[k], p) < 1e-3 and (_turn_cross(c[k - 1], c[k], c[(k + 1) % n]) > 0) != ring.is_ccw:
                        a, b = c[k - 1], c[(k + 1) % n]            # the caps' outer corners
                        ra, rb = math.dist(a, p), math.dist(b, p)
                        a0 = math.atan2(a[1] - p[1], a[0] - p[0]); a1 = math.atan2(b[1] - p[1], b[0] - p[0])
                        d = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
                        m = max(1, math.ceil(abs(d) / ARC_STEP))
                        arc = [(p[0] + (ra + (rb - ra) * i / m) * math.cos(a0 + d * i / m),
                                p[1] + (ra + (rb - ra) * i / m) * math.sin(a0 + d * i / m)) for i in range(1, m)]
                        poly = Polygon([p, a, *arc, b])
                        if poly.is_valid and poly.area >= RETURN_MIN_AREA and poly.intersection(local).area < 1e-6:
                            sectors.append((poly, p, max(ra, rb), a, b, True))
            for o in centres:
                contacts = _fillet_contacts(c, o, r)
                if contacts is None:
                    continue
                o, contacts = contacts
                if any(math.dist(o, s) < 1e-6 for s in seen):   # another guess refined to the same circle
                    continue
                seen.append(o)
                (k0, t0, q0), (k1, t1, q1) = contacts
                fwd = [q0, *_ring_between(c, (k0, t0), (k1, t1)), q1]
                back = [q1, *_ring_between(c, (k1, t1), (k0, t0)), q0]
                path = min(fwd, back, key=lambda pts: LineString(pts).length)
                pts = [x for i, x in enumerate(path) if i == 0 or math.dist(x, path[i - 1]) > 1e-9]
                ring = pts + _arc(o, r, pts[-1], pts[0])
                if len(ring) < 3:      # two contacts a hair apart on a curved leg: nothing to fill
                    continue
                poly = Polygon(ring)
                if poly.is_valid and poly.area >= RETURN_MIN_AREA and poly.intersection(local).area < 1e-6 * poly.area + 1e-9:
                    polys.append((poly, o, r, pts[0], pts[-1], False))
    # a bend's outer V is the sector's
    return sectors + [f for f in polys if all(f[0].intersection(q[0]).area < 1e-6 for q in sectors)]


def junctions(net: StreetNetwork) -> list[Meeting]:
    """Every place two roads meet (a road end at another road, or two roads crossing), with
    its curb returns.

    For each meeting, only the two roads' swept surfaces inside a disc around it are considered,
    and only corners within a smaller disc are rounded (_fillets): so the rounding is local. Two
    roads running side by side elsewhere never merge. Each fill is built from the roads' own
    outline, so it shares the road edge exactly (no notch where they meet). A bend's outer corner
    is a sector between the two road ends' square caps. Sorted by meeting point and road ids, for
    determinism."""
    roads = sorted(net.roads, key=lambda r: r.id)
    lines = {rd.id: LineString(rd.points) for rd in roads}
    swept = {rd.id: lines[rd.id].buffer(rd.width / 2, cap_style="flat") for rd in roads}
    found: dict[tuple, tuple[Pt, Road, Road]] = {}
    for rd in roads:
        if rd.closed:
            continue
        for p in (rd.points[0], rd.points[-1]):
            for other in roads:
                if other.id != rd.id and lines[other.id].distance(Point(p)) < JOINT_SNAP:
                    key = (round(p[0], 1), round(p[1], 1), min(rd.id, other.id), max(rd.id, other.id))
                    found.setdefault(key, (p, rd, other))
    for i, a in enumerate(roads):                     # two roads crossing, neither ending there
        for b in roads[i + 1:]:
            x = lines[a.id].intersection(lines[b.id])
            for g in getattr(x, "geoms", [x]):
                if g.geom_type == "Point" and not _ends_at((g.x, g.y), a) and not _ends_at((g.x, g.y), b):
                    found.setdefault((round(g.x, 1), round(g.y, 1), a.id, b.id), ((g.x, g.y), a, b))
    out = []
    for key in sorted(found):
        p, a, b = found[key]
        kind = "cross" if not _ends_at(p, a) else ("t" if not _ends_at(p, b) else "bend")
        r = min(CURB_RETURN[a.cls], CURB_RETURN[b.cls])
        keep = (a.width + b.width) / 2 + 2 * r
        local = unary_union([swept[a.id], swept[b.id]]).intersection(Point(p).buffer(keep + r))
        corners = []
        for poly, o, rad, e0, e1, outer in _fillets(local, p, keep, r, kind == "bend"):
            on = tuple(min((a, b), key=lambda rd: swept[rd.id].exterior.distance(Point(e))).id for e in (e0, e1))
            corners.append(Corner(poly, o, rad, (e0, e1), on, outer))
        out.append(Meeting(p, a, b, kind, tuple(c.fill for c in corners), tuple(corners)))
    return out


def _ends_at(p: Pt, rd: Road) -> bool:
    return not rd.closed and min(math.dist(p, rd.points[0]), math.dist(p, rd.points[-1])) < JOINT_SNAP


def curb_returns(net: StreetNetwork) -> list[Polygon]:
    """The pavement that rounds each corner where a road end meets another road (junctions)."""
    return [f for m in junctions(net) for f in m.fills]


def corners(net: StreetNetwork) -> list[Corner]:
    """Every rounded corner with its geometry, in curb_returns' order."""
    return [c for m in junctions(net) for c in m.corners]


@dataclass(frozen=True)
class Mouth:
    """Where one arm of a road opens into a junction: the chord across it between its two curb
    returns' ends (left and right of the road's point order). Stop bars and crosswalks line up
    with it; grade.ramp_sites' crossing ramps sit just outside it."""
    road: int
    meeting: Pt
    left: Pt
    right: Pt


def mouths(net: StreetNetwork) -> list[Mouth]:
    """Every junction arm with a curb return on both sides (a T's side road; each arm of a
    crossing). Sorted by meeting point and road, for determinism."""
    out = {}
    for m in junctions(net):
        ends = {}
        for c in m.corners:
            if c.outer:
                continue
            for rid, e in zip(c.roads, c.ends):
                line = LineString(net.roads[rid].points)
                s, s0 = line.project(Point(e)), line.project(Point(m.point))
                foot = line.interpolate(s)
                a, b = line.interpolate(max(s - 0.5, 0.0)), line.interpolate(min(s + 0.5, line.length))
                side = 1 if (b.x - a.x) * (e[1] - foot.y) - (b.y - a.y) * (e[0] - foot.x) > 0 else -1
                ends.setdefault((rid, s >= s0), {})[side] = e
        for (rid, ahead), by in ends.items():
            if 1 in by and -1 in by:
                out[(round(m.point[0], 3), round(m.point[1], 3), rid, ahead)] = Mouth(rid, m.point, by[1], by[-1])
    return [out[k] for k in sorted(out)]


# Road markings (Streets v1; Sam: main roads only, Dec 5). US practice (MUTCD 2009, ch. 3A-3B):
# normal lines 4-6 in wide; a double line is two normal lines with a discernible space; yellow
# separates opposing traffic, white marks the edge of the travelled way.
MARKED = {"arterial": ("centre", "edge"), "collector": ("centre",), "local": ()}
LINE_WIDTH = 0.12      # m (~5 in)
DOUBLE_GAP = 0.12      # m between the two yellow lines
EDGE_INSET = 0.45      # m from the curb face to the edge line's centre: the gutter pan stays outside
LINE_MIN = 1.0         # m: a clipped piece shorter than this is dropped
# Junction approaches (MUTCD 3B.16, 3B.18): a stop line 12-24 in wide across the approach lanes,
# 4 ft or more back from the crosswalk (or the intersection); crosswalks at least 6 ft wide, as
# two transverse lines or as continental bars 12-24 in wide parallel to traffic.
STOP_BAR = 0.45        # m wide (along the road)
STOP_BACK = 1.2        # m from the crosswalk's back edge, or from the mouth when there is none
CROSSWALK_WIDTH = 3.0  # m along the road (10 ft)
CROSSWALK_FROM = 0.3   # m from the mouth to the crosswalk's near edge
CROSSWALK_LINE = 0.3   # m: each transverse line of a two-line crosswalk
CROSSWALK_BAR = 0.6    # m: each continental bar, across the road
CROSSWALK_PITCH = 1.2  # m between continental bar centres
CROSSWALK_SHARE = 0.5  # share of marked junctions with crosswalks (chosen per junction, deterministic)
CURB_KEEP = 0.3        # m: transverse paint stops this short of the curb face
TRANSVERSE_MIN = 0.05 # m²: a clipped transverse piece smaller than this is dropped
MOUTH_BAND = 0.35      # m: a return vertex this close to a road's edge line is on that road's edge
MARKING_SURFACE = {"centre": "paint_yellow", "edge": "paint_white", "stop_bar": "paint_white",
                   "crosswalk": "paint_white"}
MARKING_ZONE = "Marking"
MARKING_LIFT = 0.005   # m above the asphalt: no z-fighting at street-camera distances


@dataclass(frozen=True)
class Marking:
    road: int
    kind: str              # centre | edge | stop_bar | crosswalk
    surface: str           # paint_yellow | paint_white
    polygons: tuple[Polygon, ...]


def junction_mouth(m: Meeting, rd: Road) -> float:
    """How far along `rd` from the meeting point its mouth is: the chord between the tangent points
    where the curb returns leave its edges (the farthest return vertex on either edge, measured
    along the road). Without returns on that road (an acute side, or none fit), the other road's
    half width: the lines then stop at its edge, as before."""
    line = LineString(rd.points)
    other = m.b if rd.id == m.a.id else m.a
    t0 = line.project(Point(m.point))
    reach = 0.0
    for f in m.fills:
        for x, y in f.exterior.coords:
            q = Point(x, y)
            if abs(line.distance(q) - rd.width / 2) < MOUTH_BAND:
                reach = max(reach, abs(line.project(q) - t0))
    return reach if reach > 0 else other.width / 2


@dataclass(frozen=True)
class Arm:
    """One approach into a meeting: `road`, the arc length `t` of its mouth, and `d` (+1: traffic
    toward the meeting drives along the road's points, -1: against)."""
    road: Road
    t: float
    d: int


def junction_arms(m: Meeting) -> list[Arm]:
    """Every approach into `m`, each ending at its junction mouth: one per road that ends there,
    two per road that passes through. Ordered by road id then direction."""
    out = []
    for rd in sorted((m.a, m.b), key=lambda r: r.id):
        line = LineString(rd.points)
        t0, s = line.project(Point(m.point)), junction_mouth(m, rd)
        out += [Arm(rd, min(max(t0 - d * s, 0.0), line.length), d) for d in sorted(_approaches(m, rd), reverse=True)]
    return out


def junction_box(m: Meeting) -> Polygon:
    """The pavement inside a meeting's mouths: each road's surface between its mouths (either side
    of the meeting point, junction_mouth) and the curb returns."""
    parts = list(m.fills)
    for rd in (m.a, m.b):
        line = LineString(rd.points)
        t0, s = line.project(Point(m.point)), junction_mouth(m, rd)
        window = substring(line, max(t0 - s, 0.0), min(t0 + s, line.length))
        parts.append(window.buffer(rd.width / 2, cap_style="flat"))
    return unary_union(parts)


def _minor(m: Meeting) -> list[Road]:
    """The roads whose approaches stop: the lower class; at a tie, the ending road at a T and both
    at a crossing (all-way)."""
    rank = {"local": 0, "collector": 1, "arterial": 2}
    ra, rb = rank[m.a.cls], rank[m.b.cls]
    if ra != rb:
        return [m.a if ra < rb else m.b]
    return [m.a] if m.kind == "t" else [m.a, m.b]


def _approaches(m: Meeting, rd: Road) -> list[int]:
    """The directions (+1: along the points, -1: against) in which traffic on `rd` drives toward
    the meeting: one where the road ends there, both where it passes through."""
    line = LineString(rd.points)
    t0 = line.project(Point(m.point))
    return [d for d, room in ((1, t0), (-1, line.length - t0)) if room > JOINT_SNAP]


def _band(line: LineString, t: float, along: float, a: float, b: float, d: int) -> Polygon:
    """A rectangle on `line` from `t` to `t - d*along` (away from the meeting), spanning offsets a
    to b to the left of the line, squared to the road's direction at its middle (a curve doesn't
    skew it)."""
    tm = min(max(t - d * along / 2, 0.0), line.length)
    p0, p1 = line.interpolate(max(tm - 0.5, 0.0)), line.interpolate(min(tm + 0.5, line.length))
    ux, uy = p1.x - p0.x, p1.y - p0.y
    n = math.hypot(ux, uy) or 1.0
    ux, uy = ux / n, uy / n
    c = line.interpolate(tm)
    h = along / 2
    return Polygon([(c.x + ux * i * h - uy * o, c.y + uy * i * h + ux * o) for i, o in ((-1, a), (1, a), (1, b), (-1, b))])


def _chosen(m: Meeting) -> float:
    """A deterministic draw in [0, 1) for this junction: its rounded point and road ids."""
    key = f"{m.point[0]:.1f},{m.point[1]:.1f},{m.a.id},{m.b.id}".encode()
    return zlib.crc32(key) / 2 ** 32


def _approach_paint(m: Meeting, rd: Road, crosswalk: str | None) -> tuple[list[Polygon], list[Polygon], float]:
    """Stop bars and crosswalk pieces on `rd`'s approaches to `m`, and how far back from the
    meeting its lines end (the stop bar's back edge)."""
    line = LineString(rd.points)
    t0 = line.project(Point(m.point))
    s = junction_mouth(m, rd)
    half = rd.width / 2 - CURB_KEEP
    inner = DOUBLE_GAP / 2 + LINE_WIDTH            # past the double centre line
    bars, walks = [], []
    back = s + CROSSWALK_FROM + CROSSWALK_WIDTH if crosswalk else s
    for d in _approaches(m, rd):
        t = t0 - d * back
        lo, hi = (-half, -inner) if d == 1 else (inner, half)       # right of the direction of travel
        bars.append(_band(line, t - d * STOP_BACK, STOP_BAR, lo, hi, d))
        tw = t0 - d * (s + CROSSWALK_FROM)
        if crosswalk == "lines":
            walks += [_band(line, tw, CROSSWALK_LINE, -half, half, d),
                      _band(line, tw - d * (CROSSWALK_WIDTH - CROSSWALK_LINE), CROSSWALK_LINE, -half, half, d)]
        elif crosswalk == "continental":
            n = int((2 * half - CROSSWALK_BAR) // CROSSWALK_PITCH) + 1
            first = -(n - 1) * CROSSWALK_PITCH / 2
            for k in range(n):
                c = first + k * CROSSWALK_PITCH
                walks.append(_band(line, tw, CROSSWALK_WIDTH, c - CROSSWALK_BAR / 2, c + CROSSWALK_BAR / 2, d))
    return bars, walks, back + STOP_BACK + STOP_BAR


def road_markings(net: StreetNetwork) -> list[Marking]:
    """Painted lines on the arterial and collectors, and stop bars and crosswalks where a road
    meets one of them. Each approach's lines end at its junction mouth (junction_mouth: the chord
    between the curb returns' tangent points), or behind its stop bar; the through road's centre
    line carries on across a T (MUTCD) and its edge lines break across the mouth. Stop bars go on
    the minor approaches (_minor); crosswalks across them at CROSSWALK_SHARE of the junctions,
    continental or two-line by the same draw. A road leaving the map: its lines run to the map
    edge and stop there, flush. Sorted by road and kind."""
    world = map_box(net)
    lines = {rd.id: LineString(surface_points(net, rd, rd.width / 2)) for rd in net.roads}
    swept = {rd.id: lines[rd.id].buffer(rd.width / 2, cap_style="flat").intersection(world) for rd in net.roads}
    stops: dict[int, list] = {rd.id: [] for rd in net.roads}     # what each road's lines stop at
    mouths: dict[int, list] = {rd.id: [] for rd in net.roads}    # where each road's edge lines break
    extra: dict[tuple[int, str], list] = {}                      # stop bars and crosswalks per road
    for m in junctions(net):
        if m.kind == "bend" or not (MARKED[m.a.cls] or MARKED[m.b.cls]):
            if m.kind == "t":
                stops[m.a.id] += [swept[m.b.id], *m.fills]
                mouths[m.b.id].append(unary_union([swept[m.a.id], *m.fills]).buffer(LINE_WIDTH))
            continue
        draw = _chosen(m)
        crosswalk = None if draw >= CROSSWALK_SHARE else ("continental" if draw < CROSSWALK_SHARE / 2 else "lines")
        minor = _minor(m)
        ending = [m.a] if m.kind == "t" else [m.a, m.b]
        for rd in {r.id: r for r in ending + minor}.values():
            line = LineString(rd.points)
            t0 = line.project(Point(m.point))
            if rd in minor:
                bars, walks, reach = _approach_paint(m, rd, crosswalk)
                extra.setdefault((rd.id, "stop_bar"), []).extend(bars)
                extra.setdefault((rd.id, "crosswalk"), []).extend(walks)
            else:
                reach = junction_mouth(m, rd)
            window = substring(line, max(t0 - reach, 0.0), min(t0 + reach, line.length))
            stops[rd.id].append(window.buffer(rd.width, cap_style="flat"))
        if m.kind == "t" and m.b not in minor:
            mouths[m.b.id].append(unary_union([swept[m.a.id], *m.fills]).buffer(LINE_WIDTH))
    out = []
    for rd in sorted(net.roads, key=lambda r: r.id):
        line = lines[rd.id]
        half = DOUBLE_GAP / 2 + LINE_WIDTH / 2
        offsets = {"centre": (half, -half), "edge": (rd.width / 2 - EDGE_INSET, -(rd.width / 2 - EDGE_INSET))}
        for kind in MARKED[rd.cls]:
            strips = [line.offset_curve(d).buffer(LINE_WIDTH / 2, cap_style="flat") for d in offsets[kind]]
            paint = unary_union(strips).intersection(swept[rd.id])
            block = stops[rd.id] + (mouths[rd.id] if kind == "edge" else [])
            if block:
                paint = paint.difference(unary_union(block))
            parts = tuple(sorted((g for g in getattr(paint, "geoms", [paint])
                                  if g.geom_type == "Polygon" and g.area >= LINE_WIDTH * LINE_MIN),
                                 key=lambda g: g.bounds))
            if parts:
                out.append(Marking(rd.id, kind, MARKING_SURFACE[kind], parts))
        for kind in ("stop_bar", "crosswalk"):
            pieces = [g.intersection(swept[rd.id]) for g in extra.get((rd.id, kind), [])]
            parts = tuple(sorted((g for p in pieces for g in getattr(p, "geoms", [p])
                                  if g.geom_type == "Polygon" and g.area > TRANSVERSE_MIN), key=lambda g: g.bounds))
            if parts:
                out.append(Marking(rd.id, kind, MARKING_SURFACE[kind], parts))
    return out


def flat_triangles(fill: Polygon) -> list[list[Pt]]:
    """A flat piece (curb return, painted line) as counter-clockwise triangles (constrained
    Delaunay): the pieces are concave, which a single n-gon face would leave to each renderer's
    fan triangulation."""
    import shapely
    from shapely.geometry.polygon import orient
    tris = []
    for t in shapely.constrained_delaunay_triangles(fill).geoms:
        if t.area > 1e-9:
            tris.append([tuple(map(float, c)) for c in orient(t, 1.0).exterior.coords[:-1]])
    return tris
