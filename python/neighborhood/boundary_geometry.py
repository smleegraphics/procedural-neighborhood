"""Real geometry for yard boundaries (walls, fences, hedges) along yards.Boundary lines.

The layout (yards.py) decides where each run goes and its kind's height and width; this module
builds what stands there. Walls and hedges are swept along the line, one mesh per run. Fences
are posts and panels (fence_layout), instanced in the USD: a panel spans post centre to post
centre, from the prototype of the nearest length rung stretched at most ±3%, so every run keeps
its exact length with no cut pieces or gaps:

- picket_fence: square posts every POST_SPACING, two rails, pointed pickets with gaps.
- iron_fence, pool_fence: square posts, bottom and top rails, 16 mm bars 11 cm apart.
- privacy_fence: posts, rails and vertical boards with gaps, each board one real plank of the
  raw_plank_wall photo (its own strip and offset) and its own weathering tint.
- chain_link: round-ish posts, a top rail, and a cut-out mesh panel (alpha texture).
- stone_wall: the swept wall with a cap course.
- low_hedge, tall_hedge: the swept body with a rounded top.

Points are Z up metres in world space (yards' frame); fence prototypes are in their own frame. UVs are in metres along the run (u) and
up (v), so a texture keeps its scale on every run. Pieces are closed boxes and prisms, wound
outwards. Pure numpy, no Houdini; tested.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

import numpy as np
import shapely

from .prop_kit import Part, box
from .yards import BOUNDARIES, Boundary

POST_SPACING = 2.4     # metres between fence posts (8 ft panels)
GROUND_CLEAR = 0.05    # metres: rails, boards and panels start this far above the ground

# Privacy fence boards (1x6 dog-ear boards are 5.5 in = 0.14 m wide, ~0.75 in thick).
BOARD_W, BOARD_GAP, BOARD_T = 0.14, 0.006, 0.018
# raw_plank_wall (Poly Haven, 1.87 m square, planks running along u): the clean plank strips,
# rows of the 1024 px colour map between measured seams (Dec 6; seam rows from the row-mean
# luminance). Strips with a missed seam or short offcuts (408-514, 832-884) are left out.
PLANK_TILE = 1.87
PLANK_ROWS = ((23, 78), (78, 128), (128, 184), (184, 242), (247, 302), (302, 356), (356, 408), (514, 565),
              (565, 619), (619, 676), (676, 728), (728, 779), (779, 832), (884, 940), (940, 990))
PLANK_INSET = 4                # px kept clear of each seam
BOARD_BRIGHT = 0.12            # +- share a board's brightness varies
BOARD_GREY = 0.6               # most a board is weathered toward silver-grey (0..1)
GREY = np.array([0.80, 0.95, 1.25])   # what full weathering multiplies the warm photo by (toward grey)


@dataclass(frozen=True)
class FenceStyle:
    post: float                 # post side, metres
    rails: tuple[float, ...]    # rail centre heights as shares of the fence height
    rail: tuple[float, float]   # rail (height, thickness across the line)
    infill: str                 # pickets | bars | boards | panel | none
    pitch: float = 0.0          # pickets or bars: centre to centre
    bar: float = 0.0            # picket width or bar side
    material: str = ""          # BOUNDARY_MATERIALS key of the posts, rails and infill
    panel_material: str = ""    # chain link: the mesh panel's material


FENCES: dict[str, FenceStyle] = {
    "picket_fence": FenceStyle(0.09, (0.25, 0.72), (0.07, 0.035), "pickets", 0.14, 0.08, "painted_wood"),
    "iron_fence": FenceStyle(0.05, (0.08, 0.9), (0.03, 0.03), "bars", 0.11, 0.016, "iron"),
    "pool_fence": FenceStyle(0.05, (0.08, 0.9), (0.03, 0.03), "bars", 0.11, 0.016, "iron"),
    "privacy_fence": FenceStyle(0.09, (0.15, 0.85), (0.09, 0.04), "boards", material="privacy_boards"),
    "chain_link": FenceStyle(0.05, (0.97,), (0.04, 0.04), "panel", material="galvanised", panel_material="chain_link"),
}
BUILT_KINDS = frozenset(FENCES) | {"stone_wall", "low_hedge", "tall_hedge"}   # every kind build() makes
WALL_CAP = (0.06, 0.03)          # cap course: height, overhang each side (metres)
HEDGE_ROUND = 0.45               # share of a hedge's height taken by its rounded top (0.45: soft clipped corners, Dec 6)
HEDGE_SEGMENTS = 4               # segments of the rounded top's profile (4: a soft clipped edge, Dec 6)


def _frame(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    n = float(np.hypot(*d))
    t = d / n
    return a, t, np.array([-t[1], t[0]]), n


def _oriented_box(origin, t, nrm, s0, s1, o0, o1, z0, z1, u0: float = 0.0) -> Part:
    """A box s0..s1 along the tangent t from origin, o0..o1 across it (along nrm), z0..z1 up.
    UVs in metres: the long faces (u0 + distance along, height), the ends (across, height), top and
    bottom (u0 + distance along, across)."""
    p = box(s0, s1, o0, o1, z0, z1)
    loc = p.points
    xy = origin + np.outer(loc[:, 0], t) + np.outer(loc[:, 1], nrm)
    face = np.repeat(np.arange(6), 4)            # prop_kit._BOX_FACES order: ±X ends, ±Y sides, ±Z
    uv = np.where((face < 2)[:, None], loc[:, [1, 2]],
                  np.where((face < 4)[:, None], np.column_stack([u0 + loc[:, 0], loc[:, 2]]),
                           np.column_stack([u0 + loc[:, 0], loc[:, 1]])))
    return Part(np.column_stack([xy, loc[:, 2]]), p.tris, uv)


def _picket(origin, t, nrm, s, w, depth, z0, z1) -> Part:
    """A pointed picket: a pentagon profile (in the run's plane) extruded `depth` across it."""
    tip = min(w * 0.6, (z1 - z0) * 0.2)
    prof = [(s - w / 2, z0), (s + w / 2, z0), (s + w / 2, z1 - tip), (s, z1), (s - w / 2, z1 - tip)]
    n = len(prof)
    pts, uv = [], []
    for o in (-depth / 2, depth / 2):
        for a, z in prof:
            xy = origin + a * t + o * nrm
            pts.append((xy[0], xy[1], z))
            uv.append((a, z))
    tris = []
    for i in range(1, n - 1):
        tris.append((0, i, i + 1))
        tris.append((n, n + i + 1, n + i))
    for i in range(n):
        j = (i + 1) % n
        tris += [(i, n + i, n + j), (i, n + j, j)]
    return _outward(Part(np.array(pts), np.array(tris, dtype=np.int64), np.array(uv)))


def _stations(length: float, spacing: float) -> list[float]:
    k = max(1, math.ceil(length / spacing - 1e-9))
    return [length * i / k for i in range(k + 1)]


def _segments(line):
    """(origin, tangent, normal, length, distance along the run at its start) per segment."""
    out, run = [], 0.0
    for a, b in zip(line[:-1], line[1:]):
        o, t, n, L = _frame(a, b)
        if L > 1e-6:
            out.append((o, t, n, L, run))
            run += L
    return out


def _board(origin, t, nrm, s0, s1, z0, z1, rows, u_off, tint) -> Part:
    """One vertical board s0..s1 along the run, BOARD_T thick, mapped to one plank of the photo:
    u (along the plank's grain) runs up the board in tile repeats from u_off, v spans `rows`."""
    p = _oriented_box(origin, t, nrm, s0, s1, -BOARD_T / 2, BOARD_T / 2, z0, z1)
    loc_s = (p.points[:, :2] - origin) @ t
    v0, v1 = (1 - (rows[1] - PLANK_INSET) / 1024, 1 - (rows[0] + PLANK_INSET) / 1024)
    across = np.clip((loc_s - s0) / max(s1 - s0, 1e-9), 0, 1)
    uv = np.column_stack([u_off + p.points[:, 2] / PLANK_TILE, v0 + across * (v1 - v0)])
    return Part(p.points, p.tris, uv, np.tile(tint, (len(p.points), 1)))


def _board_tint(rng) -> np.ndarray:
    bright = 1.0 + rng.uniform(-BOARD_BRIGHT, BOARD_BRIGHT)
    grey = rng.uniform(0.0, BOARD_GREY) ** 1.5            # most boards little weathered, a few silvered
    return bright * ((1 - grey) + grey * GREY)


# Fences are instanced (boundary_usd): a post prototype per kind and panel prototypes per kind,
# length rung and variant. A panel spans post centre to post centre; its prototype is the rung
# nearest its length, stretched along the run to fit, so ends meet exactly at the posts.
PANEL_RATIO = 1.06          # rung lengths step by this ratio: any panel is within sqrt(1.06) = ±2.96% of one
PANEL_VARIANTS = {"privacy_fence": 4}   # board layouts per rung (each board's plank and weathering); others 1


@dataclass(frozen=True)
class Post:
    xy: tuple[float, float]
    yaw: float              # degrees, the segment's direction


@dataclass(frozen=True)
class Panel:
    xy: tuple[float, float]     # its start post's centre
    yaw: float                  # degrees, along the run
    length: float               # post centre to post centre, metres
    rung: int
    variant: int

    @property
    def stretch(self) -> float:
        return self.length / rung_length(self.rung)


def rung_length(k: int) -> float:
    return POST_SPACING * PANEL_RATIO ** k


def rung_of(length: float) -> int:
    return int(round(math.log(length / POST_SPACING) / math.log(PANEL_RATIO)))


def fence_layout(line, kind: str, seed: int = 0) -> tuple[list[Post], list[Panel]]:
    """Posts (a corner's once) and the panels between them along one line. `seed` picks each
    panel's variant, never the same as the panel before it."""
    rng = np.random.default_rng(seed)
    nv = PANEL_VARIANTS.get(kind, 1)
    posts, panels, seen, prev = [], [], set(), -1
    for o, t, n, L, _ in _segments(line):
        yaw = math.degrees(math.atan2(t[1], t[0]))
        st = _stations(L, POST_SPACING)
        for s in st:
            xy = tuple(float(v) for v in np.round(o + s * t, 6))
            if xy not in seen:
                seen.add(xy)
                posts.append(Post(xy, yaw))
        for a, b in zip(st[:-1], st[1:]):
            v = 0
            if nv > 1:
                v = int(rng.integers(nv - 1))
                v += v >= prev                       # skip the previous panel's variant
            prev = v
            xy = tuple(float(c) for c in np.round(o + a * t, 6))     # its start post's point exactly
            panels.append(Panel(xy, yaw, b - a, rung_of(b - a), v))
    return posts, panels


def post_part(kind: str) -> dict[str, Part]:
    """A kind's post, centred on the origin, standing on z = 0."""
    k, st = BOUNDARIES[kind], FENCES[kind]
    hp, t, n = st.post / 2, np.array([1.0, 0.0]), np.array([0.0, 1.0])
    p = _oriented_box(np.zeros(2), t, n, -hp, hp, -hp, hp, 0.0, k.height + 0.02)
    return {st.material: _frame_uv(p, st)}


def _frame_uv(p: Part, st: FenceStyle) -> Part:
    """A board fence's frame shares the boards' photo, whose UVs are tile repeats (_board)."""
    return Part(p.points, p.tris, p.uv / PLANK_TILE) if st.infill == "boards" else p


def panel_part(kind: str, rung: int, variant: int = 0) -> dict[str, Part]:
    """{material: Part} for one panel prototype: rails and infill from x = 0 to rung_length(rung)
    (post centre to post centre), across y, up z. Privacy boards are seeded by (kind, rung,
    variant), so every scene shares the same prototypes."""
    k, st = BOUNDARIES[kind], FENCES[kind]
    L, h = rung_length(rung), k.height
    o, t, n = np.zeros(2), np.array([1.0, 0.0]), np.array([0.0, 1.0])
    rng = np.random.default_rng(zlib.crc32(f"{kind}/{rung}/{variant}".encode()))
    parts: dict[str, list[Part]] = {st.material: []}
    rh, rt = st.rail
    for share in st.rails:
        zc = share * h
        parts[st.material].append(_frame_uv(_oriented_box(o, t, n, 0.0, L, -rt / 2, rt / 2, zc - rh / 2, zc + rh / 2), st))
    if st.infill in ("pickets", "bars"):
        m = max(1, int((L - st.post) // st.pitch))
        free = L - st.post
        for i in range(m):
            s = st.post / 2 + free * (i + 0.5) / m
            if st.infill == "pickets":
                parts[st.material].append(_picket(o, t, n, s, st.bar, 0.02, GROUND_CLEAR, h))
            else:
                b = st.bar / 2
                parts[st.material].append(_oriented_box(o, t, n, s - b, s + b, -b, b, GROUND_CLEAR, h))
    elif st.infill == "boards":                     # on the run's +normal face of the rails
        nb = max(1, math.ceil((L + BOARD_GAP) / (BOARD_W + BOARD_GAP)))
        w = (L + BOARD_GAP) / nb - BOARD_GAP
        off = st.rail[1] / 2 + BOARD_T / 2
        for i in range(nb):
            s0 = i * (w + BOARD_GAP)
            rows = PLANK_ROWS[int(rng.integers(len(PLANK_ROWS)))]
            parts[st.material].append(_board(o + off * n, t, n, s0, s0 + w, GROUND_CLEAR, h,
                                             rows, float(rng.uniform()), _board_tint(rng)))
    elif st.infill == "panel":
        parts.setdefault(st.panel_material, []).append(
            _oriented_box(o, t, n, 0.0, L, -0.004, 0.004, GROUND_CLEAR, st.rails[0] * h))
    return {m: _join(ps) for m, ps in parts.items()}


def place(p: Part, xy, yaw: float, stretch: float = 1.0) -> Part:
    """`p` stretched along x, turned by yaw (degrees) and moved to xy: what an instance shows."""
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    x = p.points[:, 0] * stretch
    pts = np.column_stack([xy[0] + c * x - s * p.points[:, 1], xy[1] + s * x + c * p.points[:, 1], p.points[:, 2]])
    return Part(pts, p.tris, p.uv, p.tint)


def fence(line, kind: str, seed: int = 0) -> dict[str, Part]:
    """{material: Part} for one fence run in world space: its instances merged (what the USD shows;
    for tests and anything that wants the run as one mesh)."""
    posts, panels = fence_layout(line, kind, seed)
    acc: dict[str, list[Part]] = {}
    post = post_part(kind)
    for q in posts:
        for m, p in post.items():
            acc.setdefault(m, []).append(place(p, q.xy, q.yaw))
    for q in panels:
        for m, p in panel_part(kind, q.rung, q.variant).items():
            acc.setdefault(m, []).append(place(p, q.xy, q.yaw, q.stretch))
    return {m: _join(ps) for m, ps in acc.items()}


def _join(ps) -> Part:
    acc = Part.empty()
    for p in ps:
        acc = acc + p
    return acc


def _mitre_offsets(line) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Per vertex: (point, unit bisector normal to the left, scale 1/cos(half turn)) for a mitred sweep."""
    pts = [np.asarray(p, float) for p in line]
    out = []
    for i, p in enumerate(pts):
        ns = []
        if i > 0:
            ns.append(_frame(pts[i - 1], p)[2])
        if i < len(pts) - 1:
            ns.append(_frame(p, pts[i + 1])[2])
        m = sum(ns)
        m = m / (np.hypot(*m) or 1.0)
        c = float(np.dot(m, ns[0])) or 1.0
        out.append((p, m, 1.0 / max(c, 0.2)))
    return out


def sweep(line, profile: list[tuple[float, float]]) -> Part:
    """A closed solid: `profile` (offset left of the line, z; counter-clockwise seen with the line
    running into the page) swept along the open polyline with mitred corners, capped at both ends.
    UVs: u = distance along the line, v = distance round the profile."""
    rows = _mitre_offsets(line)
    run = np.concatenate([[0.0], np.cumsum([np.hypot(*(rows[i + 1][0] - rows[i][0])) for i in range(len(rows) - 1)])])
    prof = np.asarray(profile, float)
    n = len(prof)
    ring_v = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(np.vstack([prof, prof[:1]]), axis=0).T))])
    pts, uv = [], []
    for (p, m, sc), u in zip(rows, run):
        for j in range(n + 1):                              # seam point repeats for the UVs
            off, z = prof[j % n]
            xy = p + m * off * sc
            pts.append((xy[0], xy[1], z))
            uv.append((u, ring_v[j]))
    # Wind everything from the ring's orientation about the run's direction (Newell normal): a
    # ring counter-clockwise about +t makes the quads below face in, and its fan face +t.
    ring0 = np.array(pts[:n])
    t0 = np.append(rows[1][0] - rows[0][0], 0.0)
    newell = np.sum(np.cross(ring0, np.roll(ring0, -1, axis=0)), axis=0)
    ccw = float(np.dot(newell, t0)) > 0
    tris = []
    w = n + 1
    for i in range(len(rows) - 1):
        for j in range(n):
            a, b = i * w + j, i * w + j + 1
            c, d = a + w, b + w
            tris += [(a, d, c), (a, b, d)] if ccw else [(a, c, d), (a, d, b)]
    side = Part(np.array(pts), np.array(tris, dtype=np.int64), np.array(uv))
    caps = Part.empty()
    for i, start in ((0, True), (len(rows) - 1, False)):
        p, m, sc = rows[i]
        cp = np.array([(*(p + m * off * sc), z) for off, z in prof])
        flip = start == ccw                      # the start cap faces -t, the end cap +t
        t = [(0, j + 1, j) if flip else (0, j, j + 1) for j in range(1, n - 1)]
        caps = caps + Part(cp, np.array(t, dtype=np.int64), prof.copy())
    return _outward(side + caps)


def _outward(p: Part) -> Part:
    """The same closed piece, wound so its faces point out (positive signed volume)."""
    return p if _signed_volume(p) >= 0 else Part(p.points, p.tris[:, ::-1].copy(), p.uv)


def _signed_volume(p: Part) -> float:
    a, b, c = (p.points[p.tris[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def wall(line, kind: str) -> dict[str, Part]:
    k = BOUNDARIES[kind]
    hw, ch, co = k.width / 2, *WALL_CAP
    body = sweep(line, [(-hw, 0.0), (hw, 0.0), (hw, k.height - ch), (-hw, k.height - ch)])
    cap = sweep(line, [(-hw - co, k.height - ch), (hw + co, k.height - ch), (hw + co, k.height), (-hw - co, k.height)])
    return {"stone": body, "stone_cap": cap}


HEDGE_STEP = 0.6         # metres between rows of a hedge's sweep (5 m study, Dec 6: denser looked the same)
HEDGE_SIDE_ROWS = 0      # extra rows up each straight side (each lets the side bulge)
HEDGE_LUMP = 0.12        # metres: how far the surface moves in and out (6 cm did not read at 5 m)
HEDGE_LUMP_SCALE = 0.6   # metres: the largest lump's noise scale; finer octaves stop at HEDGE_STEP
HEDGE_TONE = 0.25        # +- share the leaf colour varies by


def densify(line, step: float):
    """The polyline with extra points so no segment is longer than `step` (corners kept)."""
    out = [tuple(line[0])]
    for a, b in zip(line[:-1], line[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        k = max(1, math.ceil(float(np.hypot(*(b - a))) / step))
        out += [tuple(a + (b - a) * i / k) for i in range(1, k + 1)]
    return out


def _noise(p: np.ndarray, scale: float, seed: int, finest: float = 0.0) -> np.ndarray:
    """Smooth deterministic value noise in -1..1 at world points (n, 3): up to three sine octaves
    with seeded phases (no unordered state, the same on every machine), none finer than `finest`
    metres (detail the points can't show only adds noise between them)."""
    rng = np.random.default_rng(seed)
    out = np.zeros(len(p))
    for octave in range(3):
        if octave and scale / 2 ** octave < finest:
            break
        k = (2 ** octave) / scale
        d = rng.normal(size=(3, 3))
        ph = rng.uniform(0, 2 * math.pi, 3)
        out += sum(np.sin(p @ d[i] * k + ph[i]) for i in range(3)) / (3 * 2 ** octave)
    return np.clip(out / 1.2, -1.0, 1.0)


def hedge_profile(kind: str, inset: float = 0.0) -> list[tuple[float, float]]:
    """The hedge's cross-section (across, up), counter-clockwise from the bottom left: sides and
    quarter-ellipse shoulders up to a flat top, `inset` metres in from the kind's size."""
    k = BOUNDARIES[kind]
    hw, h = k.width / 2 - inset, k.height - inset
    r = HEDGE_ROUND * h
    rx = min(r, hw * 0.8)
    right = [(hw - rx + rx * math.cos(a), h - r + r * math.sin(a))
             for a in np.linspace(0, math.pi / 2, HEDGE_SEGMENTS + 1)]
    side = [(hw, (h - r) * (i + 1) / (HEDGE_SIDE_ROWS + 1)) for i in range(HEDGE_SIDE_ROWS)]
    return [(-hw, 0.0), (hw, 0.0)] + side + right + [(-x, z) for x, z in reversed(right)] + [(-x, z) for x, z in reversed(side)]


def hedge(line, kind: str, seed: int = 0, inset: float = 0.0, lump_scale: float = 1.0) -> dict[str, Part]:
    """The hedge's body: hedge_profile swept densely and pushed in and out by smooth noise (not on
    the ground row; `lump_scale` x HEDGE_LUMP), so the silhouette is leafy, not a box. Part.tint
    carries a per-point leaf tone; Part.uv is metres along the run and round the profile."""
    h = BOUNDARIES[kind].height - inset
    r = HEDGE_ROUND * h
    body = sweep(densify(line, HEDGE_STEP), hedge_profile(kind, inset))
    p = body.points.copy()
    centre_xy = p[:, :2]
    n = _noise(p, HEDGE_LUMP_SCALE, seed, HEDGE_STEP)
    lift = np.clip(p[:, 2] / 0.15, 0.0, 1.0)                  # the ground row stays put
    # push along the outward horizontal direction (from the nearest point of the line) and up on top
    ls = shapely.LineString(line)
    near = shapely.get_coordinates(shapely.line_interpolate_point(ls, shapely.line_locate_point(ls, shapely.points(centre_xy))))
    out = centre_xy - near
    norm = np.hypot(out[:, 0], out[:, 1])
    out = np.where(norm[:, None] > 1e-6, out / np.maximum(norm, 1e-6)[:, None], 0.0)
    top = (p[:, 2] > h - r).astype(float)
    lump = HEDGE_LUMP * lump_scale
    p[:, :2] += out * (n * lump * lift)[:, None]
    p[:, 2] += top * (n - 1.0) / 2.0 * lump                # the top only dips: the hedge keeps its height
    tone = 1.0 + HEDGE_TONE * _noise(p, HEDGE_LUMP_SCALE / 2, seed + 1, HEDGE_STEP)
    return {"hedge": Part(p, body.tris, body.uv, np.outer(tone, np.ones(3)))}


def build(b: Boundary, seed: int = 0) -> dict[str, Part]:
    """{material: Part} for every line of one boundary (`seed`: a hedge's lumps)."""
    if b.kind in FENCES:
        fn = lambda line, kind: fence(line, kind, seed)      # noqa: E731
    elif b.kind == "stone_wall":
        fn = wall
    elif b.kind in ("low_hedge", "tall_hedge"):
        fn = lambda line, kind: hedge(line, kind, seed)      # noqa: E731
    else:
        raise ValueError(f"no geometry for boundary kind {b.kind!r}")
    acc: dict[str, Part] = {}
    for line in b.lines:
        for m, p in fn(line, b.kind).items():
            acc[m] = acc[m] + p if m in acc else p
    return acc
