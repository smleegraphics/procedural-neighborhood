"""Dormers (PLAN §4.2 v2): gable dormers on the front slope of a colonial's main roof.

A dormer is a box of cheek walls standing on the roof, its face DORMER_SETBACK in from the front
wall line, reaching back into the roof until its own ridge is under the main roof; a gable roof
over it, ridge running into the main roof; and a small window (kit piece `window_dormer`) in its
face. Everything behind the face and below the roof surface is inside the attic, so the shells
are simple closed boxes and prisms (no cut-outs: Isaac). One, two or three per house, spaced
symmetrically about the front door (colonial doors are centred), clear of the roof's ends
(chimney, rakes). Whether a house has dormers and how many it wants come from its own stream
(`house.dormers`, set by plan_houses); how many fit is decided here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from . import house_geometry as hg
from .houses import ROOF_THICKNESS, House

Pt = tuple[float, float]

DORMER_ODDS = {"stone_colonial": 0.3, "clapboard_colonial": 0.45}   # a house has dormers
DORMER_WANT = ((1, 0.2), (2, 0.4), (3, 0.4))   # how many it wants: (count, weight)
DORMER_WIDTH = 1.5        # cheek to cheek, metres
DORMER_WALL = 1.15        # face height from the roof surface to the dormer's eaves
DORMER_PITCHES = (45.0, 40.0, 35.0)   # the dormer's own roof: the steepest whose ridge stays under the main roof
RIDGE_CLEAR = 0.3         # in plan, from the dormer's ridge end to the main ridge, at least
DORMER_OVERHANG = 0.1
DORMER_SETBACK = 0.7      # face in from the main front wall line, in plan
DORMER_GAP = 1.0          # between dormers, at least
DORMER_SPACING = 3.2      # centre to centre, at most
END_CLEAR = 1.8           # roof end (rake, chimney) to the nearest cheek, at least
WINDOW_SINK = 0.05        # the cheek box starts this far below the roof surface at the face


@dataclass(frozen=True)
class Dormer:
    centre: Pt            # the face's centre on the plan, at the face line
    facing: Pt            # out of the face (the main roof's downhill direction at the front)
    along: Pt             # along the face
    depth: float          # face to back, in plan
    base: float           # roof surface height at the face
    eave: float           # the dormer's eave height
    pitch: float          # the dormer's roof pitch, degrees


def want_dormers(style: str, r) -> int:
    """How many dormers a house of this style wants, from its own random stream."""
    if r.random() >= DORMER_ODDS.get(style, 0.0):
        return 0
    counts, weights = zip(*DORMER_WANT)
    return r.choices(counts, weights)[0]


def dormers(house: House) -> list[Dormer]:
    """The dormers that fit, up to house.dormers, on the main block's front slope."""
    main = next((p for p in house.parts if p.kind == "main"), None)
    if not house.dormers or main is None or main.roof != "gable":
        return []
    a, c = hg.frame(main.roof_axis)                       # a: along the ridge, c: across it
    a0, a1, c0, c1 = hg.extents(main.footprint, a, c)
    cm, half = (c0 + c1) / 2, (c1 - c0) / 2
    f = house.front_door.facing
    sgn = 1.0 if f[0] * c[0] + f[1] * c[1] > 0 else -1.0
    k = math.tan(math.radians(main.pitch_deg))
    roof_z = lambda d: main.eave_height + ROOF_THICKNESS + (half - d) * k      # top surface, d in from the centre line
    d_face = half - DORMER_SETBACK
    base = roof_z(d_face)
    eave = base + DORMER_WALL
    for pitch in DORMER_PITCHES:
        ridge = eave + ROOF_THICKNESS + hg.ridge_height(DORMER_WIDTH, pitch)
        d_back = half - (ridge - main.eave_height - ROOF_THICKNESS) / k      # where the main roof covers the ridge
        if d_back >= RIDGE_CLEAR and d_face - d_back >= 0.5:
            break
    else:                                                                    # roof too shallow or too small
        return []
    door_s = house.front_door.center[0] * a[0] + house.front_door.center[1] * a[1]
    lo, hi = a0 + END_CLEAR + DORMER_WIDTH / 2, a1 - END_CLEAR - DORMER_WIDTH / 2
    for n in range(house.dormers, 0, -1):
        spacing = min(DORMER_SPACING, (hi - lo) / max(1, n - 1)) if n > 1 else 0.0
        if n > 1 and spacing < DORMER_WIDTH + DORMER_GAP:
            continue
        centres = [door_s + (i - (n - 1) / 2) * spacing for i in range(n)]
        if lo - 1e-9 <= centres[0] and centres[-1] <= hi + 1e-9:
            facing = (sgn * c[0], sgn * c[1])
            return [Dormer(hg._w(a, c, s, cm + sgn * d_face, 0.0)[:2], facing, a, d_face - d_back, base, eave, pitch)
                    for s in centres]
    return []


def _outline(d: Dormer, width: float, depth: float) -> list[Pt]:
    """The dormer's plan rectangle, counter-clockwise: from the face back `depth`, `width` wide."""
    (x, y), f, g = d.centre, d.facing, d.along
    pts = [(x + g[0] * u - f[0] * v, y + g[1] * u - f[1] * v) for u, v in
           ((-width / 2, 0.0), (width / 2, 0.0), (width / 2, depth), (-width / 2, depth))]
    area = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(pts, pts[1:] + pts[:1]))
    return pts if area > 0 else pts[::-1]


def dormer_shells(house: House) -> list[tuple[str, str | tuple[str, ...], hg.Shell]]:
    """(USD mesh, surface, shell) per dormer piece: cheek walls and gable end (Walls; trim on stone
    houses, whose dormers are painted wood; wall on clapboard ones), roof slab (Roof: top roof, its
    soffit and edges trim)."""
    cheeks = "trim" if house.style == "stone_colonial" else "wall"
    out = []
    for d in dormers(house):
        plan = _outline(d, DORMER_WIDTH, d.depth)
        axis = (-d.facing[0], -d.facing[1])               # ridge runs back into the main roof
        out.append(("Walls", cheeks, hg.box(plan, d.base - WINDOW_SINK, d.eave)))
        out.append(("Walls", cheeks, hg.gable_prism(plan, axis, d.pitch, d.eave, ROOF_THICKNESS)))
        top = hg.roof_faces(plan, "gable", axis, d.pitch, d.eave, DORMER_OVERHANG, ROOF_THICKNESS)
        slab = hg.slab(top, ROOF_THICKNESS)
        out.append(("Roof", ("roof",) * len(top) + ("trim",) * (len(slab) - len(top)), slab))
    return out


def dormer_windows(house: House, window_height: float) -> list[tuple[Pt, float, Pt]]:
    """(plan position, bottom height, facing) of each dormer's window, centred in its face."""
    return [(d.centre, d.base + (DORMER_WALL - window_height) / 2, d.facing) for d in dormers(house)]
