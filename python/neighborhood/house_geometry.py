"""Closed shells for a house's boxes: gable, hip and shed roof slabs, gable-end prisms, posts.

Plain geometry, Z-up, metres. Every function returns closed shells: lists of faces, each face a
list of (x, y, z) points ordered counter-clockwise seen from outside (right-hand normal points
out). A house is a set of such shells, so every edge is matched by one running the other way,
which is what the USD solid check tests (`usd_checks._solid_problems`).

The walls themselves are not built here: Houdini extrudes each part's footprint up to its eaves
(nbhd::houses). Everything above the eaves is built here because a gable can't be made by
extruding a footprint, and an exact, tested roof is simpler than a node trick per roof type.

Roofs sit on the walls: the slab's underside passes through the top of the wall line, its top is
`thickness` higher, and it reaches `overhang` past the walls (gables: past the gable ends too).
"""
from __future__ import annotations

import math

Pt = tuple[float, float]
P3 = tuple[float, float, float]
Face = list[P3]
Shell = list[Face]


def frame(axis: Pt) -> tuple[Pt, Pt]:
    """Orthonormal (a, c) with a along `axis` and c 90° counter-clockwise from it."""
    n = math.hypot(*axis)
    a = (axis[0] / n, axis[1] / n)
    return a, (-a[1], a[0])


def extents(footprint: list[Pt], a: Pt, c: Pt) -> tuple[float, float, float, float]:
    """The rectangle's range along a and along c."""
    s = [p[0] * a[0] + p[1] * a[1] for p in footprint]
    t = [p[0] * c[0] + p[1] * c[1] for p in footprint]
    return min(s), max(s), min(t), max(t)


def _w(a: Pt, c: Pt, s: float, t: float, z: float) -> P3:
    return (a[0] * s + c[0] * t, a[1] * s + c[1] * t, z)


def ridge_height(span: float, pitch_deg: float) -> float:
    """Rise from the eaves to the ridge of a gable or hip roof over `span` (wall to wall)."""
    return span / 2 * math.tan(math.radians(pitch_deg))


def roof_faces(footprint: list[Pt], kind: str, axis: Pt, pitch_deg: float, eave: float,
               overhang: float, thickness: float) -> list[Face]:
    """The roof's top surface (faces up). gable/hip: ridge along `axis` (hip: the long side);
    shed: falls in direction `axis`, its low edge at the eaves on the downhill wall."""
    k = math.tan(math.radians(pitch_deg))
    o = overhang
    a, c = frame(axis)
    a0, a1, c0, c1 = extents(footprint, a, c)
    top = eave + thickness                      # roof top above the wall line
    if kind == "shed":
        z = lambda s: top + (a1 - s) * k
        s0, s1 = a0, a1 + o                     # no overhang on the uphill (house) side
        return [[_w(a, c, s0, c0 - o, z(s0)), _w(a, c, s1, c0 - o, z(s1)),
                 _w(a, c, s1, c1 + o, z(s1)), _w(a, c, s0, c1 + o, z(s0))]]
    if kind == "hip" and (a1 - a0) < (c1 - c0):  # a hip's ridge runs along the long side
        a, c = c, (-a[0], -a[1])     # still right-handed: c is a turned 90° counter-clockwise
        a0, a1, c0, c1 = extents(footprint, a, c)
    half = (c1 - c0) / 2
    cm = (c0 + c1) / 2
    ze, zr = top - o * k, top + half * k
    S0, S1, T0, T1 = a0 - o, a1 + o, c0 - o, c1 + o
    if kind == "gable":
        return [[_w(a, c, S0, T0, ze), _w(a, c, S1, T0, ze), _w(a, c, S1, cm, zr), _w(a, c, S0, cm, zr)],
                [_w(a, c, S0, cm, zr), _w(a, c, S1, cm, zr), _w(a, c, S1, T1, ze), _w(a, c, S0, T1, ze)]]
    if kind == "hip":
        R0, R1 = a0 + half, a1 - half
        faces = [[_w(a, c, S0, T0, ze), _w(a, c, S1, T0, ze), _w(a, c, R1, cm, zr), _w(a, c, R0, cm, zr)],
                 [_w(a, c, S1, T1, ze), _w(a, c, S0, T1, ze), _w(a, c, R0, cm, zr), _w(a, c, R1, cm, zr)],
                 [_w(a, c, S0, T1, ze), _w(a, c, S0, T0, ze), _w(a, c, R0, cm, zr)],
                 [_w(a, c, S1, T0, ze), _w(a, c, S1, T1, ze), _w(a, c, R1, cm, zr)]]
        return [_dedupe(f) for f in faces]
    raise ValueError(f"unknown roof kind {kind!r}")


def slab(top: list[Face], thickness: float) -> Shell:
    """A closed slab under a surface: the surface, a copy `thickness` lower facing down, and
    a fascia face along every boundary edge, in that order (the top faces first)."""
    key = lambda p: tuple(round(v, 6) for v in p)
    directed = {(key(a), key(b)) for f in top for a, b in zip(f, f[1:] + f[:1])}
    down = lambda p: (p[0], p[1], p[2] - thickness)
    shell = [list(f) for f in top] + [[down(p) for p in reversed(f)] for f in top]
    for f in top:
        for a, b in zip(f, f[1:] + f[:1]):
            if (key(b), key(a)) not in directed:           # boundary edge
                shell.append([b, a, down(a), down(b)])
    return shell


def gable_prism(footprint: list[Pt], axis: Pt, pitch_deg: float, eave: float, thickness: float) -> Shell:
    """The wall triangle under a gable roof at both ends, as one closed prism along the ridge.
    Its sloped sides lie on the roof slab's underside."""
    a, c = frame(axis)
    a0, a1, c0, c1 = extents(footprint, a, c)
    cm = (c0 + c1) / 2
    zr = eave + ridge_height(c1 - c0, pitch_deg)
    tri = [(c0, eave), (c1, eave), (cm, zr)]
    ends = [[_w(a, c, s, t, z) for t, z in tri] for s in (a0, a1)]
    faces = [ends[0], ends[1]]
    for (t0, z0), (t1, z1) in zip(tri, tri[1:] + tri[:1]):
        faces.append([_w(a, c, a0, t0, z0), _w(a, c, a1, t0, z0), _w(a, c, a1, t1, z1), _w(a, c, a0, t1, z1)])
    return orient_convex(faces)


def box(footprint: list[Pt], z0: float, z1: float) -> Shell:
    """A closed prism over a convex outline from z0 to z1."""
    n = len(footprint)
    faces = [[(x, y, z0) for x, y in footprint], [(x, y, z1) for x, y in footprint]]
    for i in range(n):
        (x0, y0), (x1, y1) = footprint[i], footprint[(i + 1) % n]
        faces.append([(x0, y0, z0), (x1, y1, z0), (x1, y1, z1), (x0, y0, z1)])
    return orient_convex(faces)


def orient_convex(faces: list[Face]) -> Shell:
    """Turn every face of a convex shell to face away from the shell's centre."""
    pts = [p for f in faces for p in f]
    cx, cy, cz = (sum(p[i] for p in pts) / len(pts) for i in range(3))
    out = []
    for f in faces:
        n = newell(f)
        fx, fy, fz = (sum(p[i] for p in f) / len(f) for i in range(3))
        out.append(list(f) if n[0] * (fx - cx) + n[1] * (fy - cy) + n[2] * (fz - cz) >= 0 else list(reversed(f)))
    return out


def newell(f: Face) -> P3:
    """Area-weighted normal of a planar polygon (right-hand rule)."""
    nx = ny = nz = 0.0
    for (x0, y0, z0), (x1, y1, z1) in zip(f, f[1:] + f[:1]):
        nx += (y0 - y1) * (z0 + z1)
        ny += (z0 - z1) * (x0 + x1)
        nz += (x0 - x1) * (y0 + y1)
    return nx, ny, nz


def _dedupe(f: Face) -> Face:
    out = []
    for p in f:
        if not out or math.dist(out[-1], p) > 1e-9:
            out.append(p)
    if len(out) > 1 and math.dist(out[0], out[-1]) <= 1e-9:
        out.pop()
    return out
