"""House details on top of the shells (PLAN §4.2 v2): chimneys, and the Tudor's half-timbering
over a stone ground floor. All real, opaque closed shells (no decals or cut-outs: Isaac), in
the house's Walls mesh, tagged by surface so the export binds the house's finishes:

- **Chimney** (surface stone): an interior end chimney, a stone stack rising from inside the
  attic through the roof at the main block's end away from the garage (Tudor: away from the
  front gable), with a cap. Ranches put it on the hip roof's ridge. Inside the walls, so the
  house's footprint and everything Yard Layout reads are unchanged.
- **Tudor stone base** (surface stone): a veneer STONE_T proud of the ground-floor walls of the
  main block and front gable, cut around every window and door.
- **Tudor half-timber** (surface trim: the Tudor's dark-stained trim): on the upper storey a
  sole plate over the stone, a top plate under the eaves and studs between them, skipping the
  windows; in each gable end, studs up to the roof line.

- **Gutters and downspouts** (surface trim): a gutter under every eave edge of every roof, and
  a downspout from one end of it down the wall to just above the ground (never on it: the
  ground belongs to Yard Layout), where no other part's roof is in the way.
- **Door surround** (surface trim, all but Tudor): flat pilasters either side of the front door
  and a head board over it.
- **Corner boards** (surface trim, clapboard): at the ends of every wall.

Random draws (whether a chimney) come from the lot's own stream (WORKSTREAMS 12d).
"""
from __future__ import annotations

import math

from shapely.geometry import Point, Polygon

from . import house_geometry as hg
from .house_dormers import dormer_shells
from .house_facades import KIT, _segments, kit_items
from .houses import ROOF_THICKNESS, House, Part, house_shells
from .rng import stream

Pt = tuple[float, float]

CHIMNEY_ODDS = {"stone_colonial": 1.0, "tudor_revival": 1.0, "clapboard_colonial": 0.85, "stone_ranch": 0.6}
CHIMNEY_WIDTH = 1.2      # across the ridge, metres
CHIMNEY_DEPTH = 0.6      # along the ridge
CHIMNEY_INSET = 0.15     # gable wall to the stack
CHIMNEY_ABOVE = {"stone_colonial": 0.9, "tudor_revival": 1.5, "clapboard_colonial": 0.9, "stone_ranch": 0.8}
CAP_OVER = 0.05          # the cap's lip past the stack
CAP = 0.1                # cap thickness

STONE_T = 0.04           # stone veneer, proud of the wall
TIMBER_T = 0.025         # timbers, proud of the stucco
PLATE = 0.18             # sole and top plate height
STUD = 0.14              # stud width
STUD_SPACING = 0.75      # metres between studs, about
WINDOW_MARGIN = 0.04     # stud edge to a window's casing, at least

Shells = list[tuple[str, str | tuple[str, ...], tuple[float, float, float], hg.Shell]]   # surface: one, or one per face


def built_shells(house: House, storey_height: float, seed: int) -> Shells:
    """Every closed shell built over the extruded walls: the house's own (houses.house_shells) and
    its details. Houdini cooks these, and the house's height is their top."""
    return house_shells(house) + detail_shells(house, storey_height, seed)


def detail_shells(house: House, storey_height: float, seed: int) -> Shells:
    """(USD mesh, surface, colour, shell) for every detail of the house; colours are the
    surfaces' average colours (the viewport preview)."""
    stone = house.look.stone.color if house.look else (0.3, 0.3, 0.3)
    trim = house.trim_color if house.look else (0.1, 0.1, 0.1)
    items = kit_items(house, storey_height)
    out: Shells = [("Walls", "stone", stone, s) for s in chimneys(house, seed)]
    out += [("Walls", "trim", trim, s) for s in gutters(house)]
    if house.style == "tudor_revival":
        out += [("Walls", "stone", stone, s) for s in stone_base(house, storey_height, items)]
        out += [("Walls", "trim", trim, s) for s in half_timber(house, storey_height, items)]
    else:
        out += [("Walls", "trim", trim, s) for s in door_surround(house, items)]
    if house.style == "clapboard_colonial":
        out += [("Walls", "trim", trim, s) for s in corner_boards(house)]
    colour = {"wall": house.wall_color if house.look else trim, "trim": trim}
    out += [(mesh, surface, house.roof_color if mesh == "Roof" else colour[surface], s)
            for mesh, surface, s in dormer_shells(house)]
    return out


# --- chimneys ---------------------------------------------------------------------------------

def _centroid(pts: list[Pt]) -> Pt:
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


def chimneys(house: House, seed: int) -> list[hg.Shell]:
    """At most one chimney: a stack and its cap (two shells), or none."""
    r = stream(seed, f"house_chimney:{house.lot}")
    if r.random() >= CHIMNEY_ODDS[house.style]:
        return []
    main = next(p for p in house.parts if p.kind == "main")
    away_from = next((p for p in house.parts if p.kind == ("front_gable" if house.style == "tudor_revival" else "garage")),
                     None)
    a, c = hg.frame(main.roof_axis)
    a0, a1, c0, c1 = hg.extents(main.footprint, a, c)
    if main.roof == "hip" and (a1 - a0) < (c1 - c0):          # the hip's ridge runs along the long side
        a, c = c, (-a[0], -a[1])
        a0, a1, c0, c1 = hg.extents(main.footprint, a, c)
    cm, half = (c0 + c1) / 2, (c1 - c0) / 2
    # the end away from the garage (or the Tudor's front gable): the larger s if that's farther
    ref = _centroid(away_from.footprint) if away_from else _centroid(main.footprint)
    ref_s = ref[0] * a[0] + ref[1] * a[1]
    far_end = a1 if abs(a1 - ref_s) >= abs(a0 - ref_s) else a0
    sign = 1.0 if far_end == a1 else -1.0
    if main.roof == "gable":
        s = far_end - sign * (CHIMNEY_INSET + CHIMNEY_DEPTH / 2)
    else:                                                       # hip: on the ridge, half way to its end
        r0, r1 = a0 + half, a1 - half
        s = (r0 + r1) / 2 + sign * max(0.0, (r1 - r0) / 4)
    ridge_top = main.eave_height + ROOF_THICKNESS + hg.ridge_height(c1 - c0, main.pitch_deg)
    top = ridge_top + CHIMNEY_ABOVE[house.style]

    def rect(s_half: float, t_half: float) -> list[Pt]:
        return [hg._w(a, c, s + ds, cm + dt, 0.0)[:2] for ds, dt in
                ((-s_half, -t_half), (s_half, -t_half), (s_half, t_half), (-s_half, t_half))]

    stack = hg.box(_ccw(rect(CHIMNEY_DEPTH / 2, CHIMNEY_WIDTH / 2)), main.eave_height, top)
    cap = hg.box(_ccw(rect(CHIMNEY_DEPTH / 2 + CAP_OVER, CHIMNEY_WIDTH / 2 + CAP_OVER)), top, top + CAP)
    return [stack, cap]


def _ccw(pts: list[Pt]) -> list[Pt]:
    area = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(pts, pts[1:] + pts[:1]))
    return pts if area > 0 else pts[::-1]


# --- walls: openings, boards ------------------------------------------------------------------

def _board(a: Pt, d: Pt, n: Pt, s0: float, s1: float, z0: float, z1: float, proud: float) -> hg.Shell:
    """A board on the wall line from a: along d from s0 to s1, up from z0 to z1, out along n
    from just inside the wall (so it never leaves a crack) to `proud` in front of it."""
    o0 = -0.01
    pts = [(a[0] + d[0] * s + n[0] * o, a[1] + d[1] * s + n[1] * o) for s, o in ((s0, o0), (s1, o0), (s1, proud), (s0, proud))]
    return hg.box(_ccw(pts), z0, z1)


def _walls(house: House, kinds: tuple[str, ...]):
    """(part, a, d, n, length) for every outside wall of the house's parts of these kinds."""
    walled = [p for p in house.parts if p.kind != "porch"]
    for part in walled:
        if part.kind not in kinds:
            continue
        others = [o for o in walled if o is not part]
        for a, b in _segments(part, others):
            length = math.dist(a, b)
            d = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
            yield part, a, d, (d[1], -d[0]), length


def _openings(items, a: Pt, d: Pt, n: Pt, length: float) -> list[tuple[float, float, float, float]]:
    """(s0, s1, z0, z1) of every kit item on this wall line (windows and doors; shutters too)."""
    out = []
    for it in items:
        x, y, z = it.position
        if abs((x - a[0]) * n[0] + (y - a[1]) * n[1]) > 1e-6 or abs(it.facing[0] * n[0] + it.facing[1] * n[1] - 1) > 1e-6:
            continue
        s = (x - a[0]) * d[0] + (y - a[1]) * d[1]
        w, h = KIT[it.piece].width, KIT[it.piece].height
        if -w / 2 < s < length + w / 2:
            out.append((s - w / 2, s + w / 2, z, z + h))
    return out


def stone_base(house: House, storey_height: float, items) -> list[hg.Shell]:
    """The Tudor's stone ground floor: veneer boxes covering each wall of the main block and front
    gable from the ground to the first floor, with every opening left clear."""
    out = []
    for part, a, d, n, length in _walls(house, ("main", "front_gable")):
        top = min(storey_height, part.eave_height)
        holes = [o for o in _openings(items, a, d, n, length) if o[2] < top]
        s0, s1 = -STONE_T, length + STONE_T                         # wrap the corners
        cuts = sorted({s0, s1} | {max(s0, min(s1, v)) for o in holes for v in o[:2]})
        for lo, hi in zip(cuts, cuts[1:]):
            if hi - lo < 1e-6:
                continue
            mid = (lo + hi) / 2
            gaps = sorted((o[2], min(o[3], top)) for o in holes if o[0] < mid < o[1])
            z = 0.0
            for g0, g1 in gaps + [(top, top)]:
                if g0 - z > 1e-6:
                    out.append(_board(a, d, n, lo, hi, z, g0, STONE_T))
                z = max(z, g1)
    return out


def half_timber(house: House, storey_height: float, items) -> list[hg.Shell]:
    """Upper-storey timbers on the main block and front gable, and studs in their gable ends."""
    out = []
    for part, a, d, n, length in _walls(house, ("main", "front_gable")):
        eave = part.eave_height
        holes = _openings(items, a, d, n, length)
        if eave - storey_height > 2 * PLATE + 0.5:                 # an upper storey to timber
            z0, z1 = storey_height, eave
            out.append(_board(a, d, n, 0.0, length, z0, z0 + PLATE, TIMBER_T))
            out.append(_board(a, d, n, 0.0, length, z1 - PLATE, z1, TIMBER_T))
            for s in _stud_positions(length):
                lo, hi = s - STUD / 2, s + STUD / 2
                if any(lo < o[1] + WINDOW_MARGIN and o[0] - WINDOW_MARGIN < hi and o[3] > z0 for o in holes):
                    continue
                out.append(_board(a, d, n, lo, hi, z0 + PLATE, z1 - PLATE, TIMBER_T))
        if part.roof == "gable" and abs(d[0] * part.roof_axis[0] + d[1] * part.roof_axis[1]) < 1e-6:
            out += _gable_studs(part, a, d, n, length)
    return out


def _stud_positions(length: float, spacing: float = STUD_SPACING) -> list[float]:
    """Stud centres from end to end of a wall, about `spacing` apart, one at each end."""
    k = max(1, round((length - STUD) / spacing))
    return [STUD / 2 + (length - STUD) * i / k for i in range(k + 1)]


def _gable_studs(part: Part, a: Pt, d: Pt, n: Pt, length: float) -> list[hg.Shell]:
    """Studs in a gable end's triangle, each up to the roof's underside above it."""
    ax, cx = hg.frame(part.roof_axis)
    _, _, c0, c1 = hg.extents(part.footprint, ax, cx)
    k = math.tan(math.radians(part.pitch_deg))
    cm, half = (c0 + c1) / 2, (c1 - c0) / 2
    out = []
    for s in _stud_positions(length)[1:-1]:                         # the corners have the wall's
        lo, hi = s - STUD / 2, s + STUD / 2
        ts = [(a[0] + d[0] * v) * cx[0] + (a[1] + d[1] * v) * cx[1] for v in (lo, hi)]
        top = part.eave_height + (half - max(abs(t - cm) for t in ts)) * k - 0.02
        if top - part.eave_height > 0.3:
            out.append(_board(a, d, n, lo, hi, part.eave_height, top, TIMBER_T))
    return out


# --- trim: door surround, corner boards --------------------------------------------------------

PILASTER = 0.09          # door surround's side boards, metres wide (they end where a coach light begins)
HEAD = 0.22              # its head board's height above the door
TRIM_T = 0.03            # trim boards, proud of the wall
CORNER = 0.12            # corner board width


def door_surround(house: House, items) -> list[hg.Shell]:
    """Pilasters either side of the front door's casing and a head board over them."""
    door = next(it for it in items if it.piece == "front_door")
    f, (x, y, z) = door.facing, door.position
    d = (-f[1], f[0])
    w, h = KIT["front_door"].width / 2, KIT["front_door"].height
    a = (x - d[0] * (w + PILASTER), y - d[1] * (w + PILASTER))       # the surround's left end, on the wall line
    span = 2 * (w + PILASTER)
    return [_board(a, d, f, 0.0, PILASTER, z, z + h, TRIM_T),
            _board(a, d, f, span - PILASTER, span, z, z + h, TRIM_T),
            _board(a, d, f, -0.03, span + 0.03, z + h, z + h + HEAD, TRIM_T + 0.01)]


def corner_boards(house: House) -> list[hg.Shell]:
    """A board up each end of every outside wall of the walled parts, ground to eaves."""
    out = []
    for part, a, d, n, length in _walls(house, ("main", "side_wing", "rear_wing", "garage")):
        w = min(CORNER, length / 2)
        out += [_board(a, d, n, 0.0, w, 0.0, part.eave_height, TRIM_T),
                _board(a, d, n, length - w, length, 0.0, part.eave_height, TRIM_T)]
    return out


# --- gutters and downspouts --------------------------------------------------------------------

GUTTER_W = 0.12          # out from the fascia
GUTTER_H = 0.12
SPOUT = 0.07             # downspout section
SPOUT_FOOT = 0.15        # the downspout stops this far above the ground
SPOUT_IN = 0.1           # downspout's distance in from the wall's corner


def gutters(house: House) -> list[hg.Shell]:
    """Gutters along every eave edge (the roof's lowest horizontal edges) and one downspout each."""
    t, o = ROOF_THICKNESS, house.eave_overhang
    parts = house.parts + house.outbuildings
    roofs = {id(p): _roof_reach(p, o) for p in parts}
    out = []
    for p in parts:
        top = hg.roof_faces(p.footprint, p.roof, p.roof_axis, p.pitch_deg, p.eave_height, o, t)
        for (q0, q1), out_dir in _eave_edges(top):
            z_top = q0[2] - 0.03
            length = math.dist(q0[:2], q1[:2])
            d = ((q1[0] - q0[0]) / length, (q1[1] - q0[1]) / length)
            out.append(_board(q0[:2], d, out_dir, 0.0, length, z_top - GUTTER_H, z_top, GUTTER_W))
            if p.kind != "porch":                                   # a porch has no wall to run down
                out += _downspout(p, q0, d, out_dir, length, z_top - GUTTER_H, o,
                                  [r for k, r in roofs.items() if k != id(p)])
    return out


def _roof_reach(p: Part, o: float):
    """The plan outline a part's roof covers (its footprint grown by the overhang)."""
    return Polygon(p.footprint).buffer(o, join_style="mitre")


def _eave_edges(top: list[hg.Face]):
    """((p, q), outward plan direction) for each roof boundary edge that is horizontal at the
    roof's lowest height: the eaves (rake edges slope; ridges are not boundary edges)."""
    key = lambda v: tuple(round(c, 6) for c in v)
    edges = {(key(a), key(b)) for f in top for a, b in zip(f, f[1:] + f[:1])}
    low = min(v[2] for f in top for v in f)
    out = []
    for f in top:
        cx = sum(v[0] for v in f) / len(f); cy = sum(v[1] for v in f) / len(f)
        for a, b in zip(f, f[1:] + f[:1]):
            if (key(b), key(a)) in edges or abs(a[2] - low) > 1e-6 or abs(b[2] - low) > 1e-6:
                continue
            length = math.dist(a[:2], b[:2])
            if length < 1e-6:
                continue
            n = ((b[1] - a[1]) / length, -(b[0] - a[0]) / length)
            if (a[0] - cx) * n[0] + (a[1] - cy) * n[1] < 0:
                n = (-n[0], -n[1])
            out.append(((a, b), n))
    return out


def _downspout(part: Part, q0, d: Pt, n: Pt, length: float, z_top: float, o: float, other_roofs) -> list[hg.Shell]:
    """From the gutter near one end of the eave down the wall below, at the first end whose spot
    is under no other part's roof; none if neither end is clear."""
    body = Polygon(part.footprint)
    for s in (o + SPOUT_IN, length - o - SPOUT_IN - SPOUT):
        if s < 0 or s + SPOUT > length:
            continue
        at = (q0[0] + d[0] * (s + SPOUT / 2) - n[0] * (o - SPOUT / 2 - 0.01),
              q0[1] + d[1] * (s + SPOUT / 2) - n[1] * (o - SPOUT / 2 - 0.01))
        if body.contains(Point(at)) or any(r.contains(Point(at)) for r in other_roofs):
            continue
        wall_out = o - 0.01                                           # from the eave edge in to the wall
        return [hg.box(_ccw(_rect(q0, d, n, s, s + SPOUT, -wall_out, -wall_out + SPOUT)), SPOUT_FOOT, z_top),   # down the wall
                hg.box(_ccw(_rect(q0, d, n, s, s + SPOUT, -wall_out + SPOUT, GUTTER_W / 2)), z_top - SPOUT, z_top)]  # out to the gutter
    return []


def _rect(a, d: Pt, n: Pt, s0: float, s1: float, o0: float, o1: float) -> list[Pt]:
    return [(a[0] + d[0] * s + n[0] * k, a[1] + d[1] * s + n[1] * k) for s, k in ((s0, o0), (s1, o0), (s1, o1), (s0, o1))]
