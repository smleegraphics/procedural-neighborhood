"""Small 2D helpers on plain (x, y) tuples. Heavier geometry uses shapely."""
from __future__ import annotations

import math

Pt = tuple[float, float]


def qbez(a: Pt, c: Pt, b: Pt, n: int) -> list[Pt]:
    """Quadratic Bezier from a to b with control c, n segments."""
    out = []
    for i in range(n + 1):
        t = i / n
        m = 1 - t
        out.append((m * m * a[0] + 2 * m * t * c[0] + t * t * b[0],
                    m * m * a[1] + 2 * m * t * c[1] + t * t * b[1]))
    return out


def bilinear(q: list[Pt], u: float, v: float) -> Pt:
    """Map unit coords into quad q (q0→q1 is v=0, q3→q2 is v=1)."""
    return ((1 - v) * ((1 - u) * q[0][0] + u * q[1][0]) + v * ((1 - u) * q[3][0] + u * q[2][0]),
            (1 - v) * ((1 - u) * q[0][1] + u * q[1][1]) + v * ((1 - u) * q[3][1] + u * q[2][1]))


def project(p: Pt, pts: list[Pt]) -> tuple[Pt, float]:
    """Closest point on polyline pts to p, and its distance."""
    best, bd = pts[0], math.inf
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        dx, dy = bx - ax, by - ay
        ll = dx * dx + dy * dy
        u = 0.0 if ll == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / ll))
        c = (ax + u * dx, ay + u * dy)
        d = math.hypot(c[0] - p[0], c[1] - p[1])
        if d < bd:
            best, bd = c, d
    return best, bd


def signed_area(poly: list[Pt]) -> float:
    return sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(poly, poly[1:] + poly[:1])) / 2


def inset_quad(q: list[Pt], m: float) -> list[Pt]:
    """Move each edge of quad q inward by m and intersect neighbouring edges."""
    s = 1.0 if signed_area(q) > 0 else -1.0
    lines = []
    for i, p in enumerate(q):
        n = q[(i + 1) % 4]
        dx, dy = n[0] - p[0], n[1] - p[1]
        ll = math.hypot(dx, dy)
        nx, ny = -dy / ll * s, dx / ll * s
        lines.append(((p[0] + nx * m, p[1] + ny * m), (dx, dy)))
    out = []
    for i, (a0, ad) in enumerate(lines):
        b0, bd = lines[(i + 3) % 4]
        det = bd[0] * ad[1] - bd[1] * ad[0]
        if abs(det) < 1e-9:
            out.append(a0)
            continue
        t = ((a0[0] - b0[0]) * ad[1] - (a0[1] - b0[1]) * ad[0]) / det
        out.append((b0[0] + bd[0] * t, b0[1] + bd[1] * t))
    return out


def segments_cross(a: Pt, b: Pt, c: Pt, d: Pt, eps: float = 1e-6) -> bool:
    """True if segments ab and cd cross at a point interior to both (touching doesn't count)."""
    def o(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return o(c, d, a) * o(c, d, b) < -eps and o(a, b, c) * o(a, b, d) < -eps


def polyline_length(pts: list[Pt]) -> float:
    return sum(math.dist(p, q) for p, q in zip(pts, pts[1:]))


ARC_STEP = 0.5          # metres of arc per output point on a curve of the least radius; wider curves use the
                        # same turn per point (longer chords). The 2 m three-point measure (min_radius) reads a
                        # chorded arc up to ARC_STEP²/16 tight (1.6% at 0.5 m), see streets.RADIUS_TOL
SIMPLIFY_TOL = 0.25     # metres: a sampled curve is reduced to its corners before filleting
MIN_SEGMENT = 0.1       # metres: no centreline segment is shorter (a sliver twists the road sweep's faces)
RADIUS_SPACING = 2.0    # metres between the three points a radius is measured through


def _turn(a: Pt, b: Pt, c: Pt) -> float:
    """Signed deflection at b, radians (left positive)."""
    ux, uy, vx, vy = b[0] - a[0], b[1] - a[1], c[0] - b[0], c[1] - b[1]
    return math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)


def _meet(p: Pt, d: Pt, q: Pt, e: Pt) -> tuple[float, float] | None:
    """Parameters (s, t) with p + s·d = q + t·e, or None for parallel lines."""
    det = d[0] * -e[1] + e[0] * d[1]
    if abs(det) < 1e-12:
        return None
    rx, ry = q[0] - p[0], q[1] - p[1]
    return (rx * -e[1] + e[0] * ry) / det, (d[0] * ry - d[1] * rx) / det


def fillet(pts: list[Pt], radius: float, closed: bool = False) -> tuple[list[Pt], int, int]:
    """A centreline whose every corner is a circular arc of at least `radius`, as roads are designed:
    each corner (point of intersection, PI) gets a curve whose tangents run R·tan(Δ/2) along its two
    legs, R being the larger of `radius` and the curve that takes half of each leg (so a gently sampled
    curve keeps its own radius). Where two curves' tangents overlap on a short leg and both turn the same way, the two PIs
    merge into one at the intersection of the outer legs, with the summed deflection. Open ends stay
    where they are. A leg that still can't hold both tangents (next to a fixed end, or between curves
    turning opposite ways: a reverse curve needs room) loses its smaller corner, which is straightened.
    No curve is ever tighter than `radius`.

    Returns (points, corners merged, corners straightened). A closed ring is given with
    pts[0] == pts[-1] and returned the same way."""
    from shapely.geometry import LineString
    v = [tuple(p) for p in LineString(pts).simplify(SIMPLIFY_TOL, preserve_topology=False).coords]
    if closed:
        v = v[:-1]
    v = [p for i, p in enumerate(v) if i == 0 or math.dist(p, v[i - 1]) > 1e-9]
    n_min = 3 if closed else 2
    if len(v) < n_min:
        return [tuple(p) for p in pts], 0, 0
    merged = dropped = 0

    def natural(i):
        """The largest curve whose tangents take half of each leg: a gently sampled curve keeps its
        own radius; only corners tighter than `radius` are opened up."""
        d = abs(_turn(v[i - 1], v[i], v[(i + 1) % len(v)]))
        if d < 1e-12:
            return radius
        half = min(math.dist(v[i - 1], v[i]), math.dist(v[i], v[(i + 1) % len(v)])) / 2
        return max(radius, half / math.tan(d / 2))

    r = [radius if not closed and i in (0, len(v) - 1) else natural(i) for i in range(len(v))]

    def corners():
        return range(len(v)) if closed else range(1, len(v) - 1)

    def tangent(i):
        if not closed and i in (0, len(v) - 1):
            return 0.0
        d = _turn(v[i - 1], v[i], v[(i + 1) % len(v)])
        return r[i] * math.tan(abs(d) / 2)

    while len(v) >= n_min:
        legs = range(len(v)) if closed else range(len(v) - 1)
        worst, wk = 1e-9, None
        for k in legs:
            a, b = k, (k + 1) % len(v)
            over = tangent(a) + tangent(b) - math.dist(v[a], v[b])
            if over > worst:
                worst, wk = over, k
        if wk is None:
            break
        a, b = wk, (wk + 1) % len(v)
        inner = closed or (0 < a and b < len(v) - 1)
        if inner and len(v) > n_min:
            p0, p3 = v[a - 1], v[(b + 1) % len(v)]
            da, db = _turn(p0, v[a], v[b]), _turn(v[a], v[b], p3)
            d_in = (v[a][0] - p0[0], v[a][1] - p0[1])
            d_out = (p3[0] - v[b][0], p3[1] - v[b][1])
            st = _meet(p0, d_in, p3, (-d_out[0], -d_out[1]))
            if da * db > 0 and abs(da + db) < math.pi * 0.95 and st and st[0] > 0 and st[1] > 0:
                x = (p0[0] + st[0] * d_in[0], p0[1] + st[0] * d_in[1])
                keep = min(a, b)
                v[keep] = x
                del v[max(a, b)], r[max(a, b)]
                r[keep] = natural(keep)
                merged += 1
                continue
        if len(v) <= n_min:
            v = v[:1] + v[-1:] if not closed else v
            break
        bends = [i for i in (a, b) if closed or 0 < i < len(v) - 1]
        i = min(bends, key=lambda j: (abs(_turn(v[j - 1], v[j], v[(j + 1) % len(v)])), j))
        del v[i], r[i]
        for j in (i - 1, i % len(v)):              # the neighbours' legs changed
            if closed or 0 < j < len(v) - 1:
                r[j] = natural(j)
        dropped += 1

    out: list[Pt] = [] if closed else [v[0]]
    for i in corners():
        p, q, s = v[i - 1], v[i], v[(i + 1) % len(v)]
        d = _turn(p, q, s)
        t = r[i] * math.tan(abs(d) / 2)
        if t < 1e-9:
            out.append(q)
            continue
        li, lo = math.dist(p, q), math.dist(q, s)
        u = ((q[0] - p[0]) / li, (q[1] - p[1]) / li)
        w = ((s[0] - q[0]) / lo, (s[1] - q[1]) / lo)
        t1 = (q[0] - u[0] * t, q[1] - u[1] * t)
        sg = 1.0 if d > 0 else -1.0
        c = (t1[0] - sg * u[1] * r[i], t1[1] + sg * u[0] * r[i])
        a0 = math.atan2(t1[1] - c[1], t1[0] - c[0])
        steps = max(1, math.ceil(radius * abs(d) / ARC_STEP))   # the same turn per point on every curve
        out += [(c[0] + r[i] * math.cos(a0 + d * j / steps), c[1] + r[i] * math.sin(a0 + d * j / steps))
                for j in range(steps + 1)]
    last = out[0] if closed else v[-1]          # the closing point, or the fixed end, exactly
    kept: list[Pt] = []
    for p in out:
        if not kept or math.dist(p, kept[-1]) >= MIN_SEGMENT:
            kept.append(p)
    while len(kept) > 1 and math.dist(kept[-1], last) < MIN_SEGMENT:
        kept.pop()
    kept.append(last)
    return kept, merged, dropped


def min_radius(pts: list[Pt], closed: bool = False, spacing: float = RADIUS_SPACING) -> tuple[float, Pt]:
    """The tightest radius along a centreline, measured as a vehicle sees it: the circle through
    three points `spacing` apart along the line, at every step of `spacing`. Returns (radius, where)."""
    import numpy as np
    from shapely.geometry import LineString
    line = LineString(pts)
    n = max(2, int(line.length // spacing))
    s = np.linspace(0.0, line.length, n + 1)
    p = np.array([line.interpolate(x).coords[0] for x in s])
    if closed:
        p = np.vstack([p[-2:-1], p])          # wrap: the point before the start (p[-1] == p[0])
    if len(p) < 3:
        return math.inf, tuple(pts[0])
    a, b, c = p[:-2], p[1:-1], p[2:]
    ab, bc, ca = (np.linalg.norm(x - y, axis=1) for x, y in ((a, b), (b, c), (c, a)))
    cross = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    rad = np.where(cross > 1e-12, ab * bc * ca / (2 * np.maximum(cross, 1e-12)), np.inf)
    i = int(np.argmin(rad))
    return float(rad[i]), (float(b[i][0]), float(b[i][1]))
