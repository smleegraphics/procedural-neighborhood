"""How the pavement has worn: one map-sized pair of grey maps the road material multiplies its
base colour and roughness by (mtlx_looks.author_mtlx `wear`). Material only: no geometry.

What a residential street shows after some years (by eye from street photos; amounts tuned by
eye in Karma, not measured):
- wheel paths: two tyre tracks per lane, polished darker and smoother;
- the gutter side: lighter and dustier, a little rougher;
- large faint tone patches (different batches, sun and oil);
- repaved patches: rectangles across a lane, fresher (darker, smoother) with dark sealed seams,
  never inside a junction;
- junctions: tracks and patches stop at each junction mouth (streets.junction_box); the box gets
  its own soft, darker polish and faint curved turning tracks between the approaches' lanes;
- where cracks are (`crack`, 0..1): wheel paths, the centre joint and near the edges, gated by
  large noise so whole stretches are sound; none on repaved patches. The cracks themselves are a
  fine tiling texture (road_cracks) the material shows in proportion to this mask.

Baked in Python from the street network, seeded per road (rng.stream), so the same seed always
paints the same wear. Pixels are WEAR_RES metres; the maps cover the map's roads plus a neutral
margin, and the material clamps outside them (road extensions past the map edge stay unworn).
Encoding: grey g in 0..255 means a multiplier of WEAR_LO + g/255 * (WEAR_HI - WEAR_LO); the
crack mask is g/255.
"""
from __future__ import annotations

import hashlib
import io
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from shapely.geometry import LineString, Polygon

from . import road_cracks
from .rng import stream
from .streets import StreetNetwork, junction_arms, junction_box, junctions

WEAR_RES = 0.15            # metres per pixel
WEAR_MARGIN = 3.0          # metres of neutral border round the roads (the material clamps)
WEAR_LO, WEAR_HI = 0.5, 1.5

TRACK_FROM_LANE = 0.85     # m: each tyre track either side of a lane's centre (a car's half track)
TRACK_WIDTH = 0.6          # m
GUTTER = 0.8               # m from each edge: the dusty side
TRACK_VALUE, TRACK_ROUGH = 0.80, 0.78      # polished: darker, smoother
GUTTER_VALUE, GUTTER_ROUGH = 1.15, 1.06    # dust: lighter, rougher
TONE_CELL = 14.0           # m: size of the faint tone patches
TONE = 0.10                # ± value
PATCH_EVERY = 60.0         # m of road per repaved patch, on average
PATCH_LEN = (3.0, 12.0)    # m along the road
PATCH_VALUE, PATCH_ROUGH = 0.82, 0.92
SEAM_VALUE = 0.65
JUNCTION_VALUE, JUNCTION_ROUGH = 0.93, 0.92    # the box: softly polished all over
JUNCTION_BLUR = 1.2        # m
TURN = 0.45                # turning tracks' strength, of a straight track's
TURN_HANDLE = 0.55         # bezier handle, of the chord between the two mouths
THROUGH_DOT = -0.85        # arms this close to opposite are straight through: no turning track
CRACK_TRACK, CRACK_JOINT, CRACK_EDGE = 1.0, 0.85, 0.75   # crack mask strength where each lies
CRACK_TRACK_WIDTH = 0.8    # m: the band round each wheel path that cracks
CRACK_JOINT_WIDTH = 0.5    # m: round the centre (paving lane joint)
CRACK_EDGE_FROM, CRACK_EDGE_WIDTH = 0.45, 0.6           # m from the edge, band width
CRACK_GATE_CELL = 11.0     # m: large noise: whole stretches cracked or sound
CRACK_GATE = (0.35, 0.6)   # its smoothstep: below the first nothing, above the second fully
CRACK_SPOT_CELL = 2.5      # m: smaller noise breaking the bands up
CRACK_JUNCTION = 0.7       # crack mask inside junctions: no band runs across; patches instead
CRACK_JUNCTION_CELL = 1.6  # m: those patches, well under the crack tile, so its repeat doesn't show
CRACK_JUNCTION_RAMP = (0.5, 0.62)   # of that noise: about a third of the box cracks
CRACK_EDGE_RAMP = (0.12, 0.35)   # the noise says where, not how faint: ramped to 0..1 over this range, so a
                                 # cracked stretch shows full-contrast cracks and the rest none


@dataclass(frozen=True)
class WearMap:
    """The baked maps' repo paths (under assets/) and where they sit: world `origin` (x, y of the
    image's bottom-left) and `size` (metres)."""
    value: str
    rough: str
    origin: tuple[float, float]
    size: tuple[float, float]
    crack: str | None = None          # where the cracks show (0..1), same footprint
    crack_value: str | None = None    # the crack detail tile (road_cracks), TILE_M square, repeating
    crack_rough: str | None = None
    crack_tile: float = road_cracks.TILE_M

    def st_transform(self, tile: tuple[float, float], offset: tuple[float, float]) -> tuple[tuple[float, float], tuple[float, float]]:
        """(scale, shift) taking a mesh's st (world XY / tile + offset, mtlx_looks.layer_st) to this
        map's uv: uv = st * scale + shift."""
        scale = tuple(t / s for t, s in zip(tile, self.size))
        shift = tuple((-o * t - x0) / s for o, t, x0, s in zip(offset, tile, self.origin, self.size))
        return (round(scale[0], 9), round(scale[1], 9)), (round(shift[0], 9), round(shift[1], 9))


def _at(line: LineString, t: float, n: float) -> tuple[float, float]:
    """The point `n` metres left of `line` at arc length `t` (local tangent)."""
    t = min(max(t, 0.0), line.length)
    a, b = line.interpolate(max(t - 0.25, 0.0)), line.interpolate(min(t + 0.25, line.length))
    ux, uy = b.x - a.x, b.y - a.y
    k = (ux * ux + uy * uy) ** 0.5 or 1.0
    p = line.interpolate(t)
    return p.x - uy / k * n, p.y + ux / k * n


def _encode(m: np.ndarray) -> np.ndarray:
    return np.clip(np.round((m - WEAR_LO) / (WEAR_HI - WEAR_LO) * 255), 0, 255).astype(np.uint8)


def _bez(p0, p1, p2, p3, n: int = 24) -> list[tuple[float, float]]:
    t = np.linspace(0, 1, n)[:, None]
    a, b, c, d = (np.asarray(q, dtype=np.float64) for q in (p0, p1, p2, p3))
    return [tuple(q) for q in (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t * t * c + t ** 3 * d]


def _tangent(line: LineString, t: float) -> tuple[float, float]:
    a, b = line.interpolate(max(t - 0.25, 0.0)), line.interpolate(min(t + 0.25, line.length))
    ux, uy = b.x - a.x, b.y - a.y
    k = (ux * ux + uy * uy) ** 0.5 or 1.0
    return ux / k, uy / k


def turning_paths(m) -> list[LineString]:
    """The lane-centre paths of every turn through meeting `m`: a cubic from each approach's
    incoming lane at its mouth to every other approach's outgoing lane, leaving and arriving along
    the roads. Straight-through pairs are left out (the box's polish covers them)."""
    arms = junction_arms(m)
    out = []
    for A in arms:
        la = LineString(A.road.points)
        ua = tuple(A.d * c for c in _tangent(la, A.t))                 # into the meeting
        p0 = _at(la, A.t, -A.d * A.road.width / 4)                       # right of travel
        for B in arms:
            if B is A:
                continue
            lb = LineString(B.road.points)
            ub = tuple(B.d * c for c in _tangent(lb, B.t))
            if ua[0] * ub[0] + ua[1] * ub[1] < THROUGH_DOT:
                continue                                                 # straight on
            p3 = _at(lb, B.t, B.d * B.road.width / 4)                    # its outgoing lane
            h = TURN_HANDLE * ((p3[0] - p0[0]) ** 2 + (p3[1] - p0[1]) ** 2) ** 0.5
            out.append(LineString(_bez(p0, (p0[0] + ua[0] * h, p0[1] + ua[1] * h),
                                       (p3[0] + ub[0] * h, p3[1] + ub[1] * h), p3)))
    return out


def bake(net: StreetNetwork, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float], tuple[float, float]]:
    """(value, rough, crack) images (uint8, row 0 at the top = north), origin, size."""
    xs = [x for rd in net.roads for x, _ in rd.points]
    ys = [y for rd in net.roads for _, y in rd.points]
    pad = max(rd.width for rd in net.roads) / 2 + WEAR_MARGIN
    x0, y0 = min(xs) - pad, min(ys) - pad
    w, h = int(np.ceil((max(xs) + pad - x0) / WEAR_RES)), int(np.ceil((max(ys) + pad - y0) / WEAR_RES))

    def px(pts):
        return [((x - x0) / WEAR_RES, (y0 + h * WEAR_RES - y) / WEAR_RES) for x, y in pts]

    def mask():
        return Image.new("L", (w, h), 0)

    meets = [m for m in junctions(net) if m.kind != "bend"]          # a bend is one road continuing
    boxes = [junction_box(m) for m in meets]
    track, gutter, patch, seam, junction, turn = mask(), mask(), mask(), mask(), mask(), mask()
    cband = mask()
    dt, dg, dp, ds, dj, du, dc = (ImageDraw.Draw(m) for m in (track, gutter, patch, seam, junction, turn, cband))
    for b in boxes:
        for g in getattr(b, "geoms", [b]):
            dj.polygon(px(g.exterior.coords), fill=255)
    for m in meets:
        for path in turning_paths(m):
            for t in (-TRACK_FROM_LANE, TRACK_FROM_LANE):
                c = path.offset_curve(t)
                if not c.is_empty:
                    du.line(px(c.coords), fill=255, width=max(1, round(TRACK_WIDTH / WEAR_RES)), joint="curve")
    no_patch = [b.buffer(1.0) for b in boxes]
    for rd in sorted(net.roads, key=lambda r: r.id):
        line = LineString(rd.points)
        half = rd.width / 2
        for lane in (-half / 2, half / 2):
            for t in (-TRACK_FROM_LANE, TRACK_FROM_LANE):
                c = line.offset_curve(lane + t)
                if not c.is_empty:
                    dt.line(px(c.coords), fill=255, width=max(1, round(TRACK_WIDTH / WEAR_RES)), joint="curve")
                    dc.line(px(c.coords), fill=round(255 * CRACK_TRACK), width=max(1, round(CRACK_TRACK_WIDTH / WEAR_RES)), joint="curve")
        for side in (-1, 1):
            c = line.offset_curve(side * (half - GUTTER / 2))
            if not c.is_empty:
                dg.line(px(c.coords), fill=255, width=max(1, round(GUTTER / WEAR_RES)), joint="curve")
            c = line.offset_curve(side * (half - CRACK_EDGE_FROM))
            if not c.is_empty:
                dc.line(px(c.coords), fill=round(255 * CRACK_EDGE), width=max(1, round(CRACK_EDGE_WIDTH / WEAR_RES)), joint="curve")
        dc.line(px(line.coords), fill=round(255 * CRACK_JOINT), width=max(1, round(CRACK_JOINT_WIDTH / WEAR_RES)), joint="curve")
        r = stream(seed, f"road_wear:{rd.id}")
        L = line.length
        for _ in range(int(L / PATCH_EVERY + r.random())):           # a repaved rectangle across one lane (or both)
            t, ln = r.uniform(0, max(L - 1, 0)), r.uniform(*PATCH_LEN)
            lane = r.choice((-1, 1))
            inner, outer = (0.0, lane * (half - 0.3)) if r.random() < 0.7 else (-(half - 0.3), half - 0.3)
            t1 = min(t + ln, L)
            quad = [_at(line, t, inner), _at(line, t1, inner), _at(line, t1, outer), _at(line, t, outer)]
            q = Polygon(quad)
            if any(q.intersects(b) for b in no_patch):                   # never inside a junction
                continue
            dp.polygon(px(quad), fill=255)
            ds.polygon(px(quad), outline=255, width=1)

    def f(m: Image.Image, blur_m: float) -> np.ndarray:
        if blur_m:
            m = m.filter(ImageFilter.GaussianBlur(blur_m / WEAR_RES))
        return np.asarray(m, dtype=np.float32) / 255.0

    tr, gu, pa, se = f(track, 0.25), f(gutter, 0.4), f(patch, 0.05), f(seam, 0.0)
    box = f(junction, 0.0)
    outside = 1 - f(junction, 0.3)                       # tracks and gutters fade out at the mouths
    tr = np.maximum(tr * outside, TURN * f(turn, 0.35) * f(junction, 0.15))
    gu = gu * outside
    jpol = f(junction, JUNCTION_BLUR)
    rt = stream(seed, "road_wear:tone")
    cells = rt.getrandbits(32)
    g = np.random.default_rng(cells).random((max(2, int(h * WEAR_RES / TONE_CELL) + 2), max(2, int(w * WEAR_RES / TONE_CELL) + 2)))
    tone = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), dtype=np.float32) / 255.0
    value = (1 + TONE * (2 * tone - 1)) * (1 + (TRACK_VALUE - 1) * tr) * (1 + (GUTTER_VALUE - 1) * gu)
    rough = (1 + (TRACK_ROUGH - 1) * tr) * (1 + (GUTTER_ROUGH - 1) * gu)
    value = value * (1 + (PATCH_VALUE - 1) * pa) * (1 + (SEAM_VALUE - 1) * se)
    rough = rough * (1 + (PATCH_ROUGH - 1) * pa)
    value = value * (1 + (JUNCTION_VALUE - 1) * jpol)
    rough = rough * (1 + (JUNCTION_ROUGH - 1) * jpol)
    rc = stream(seed, "road_wear:crack")

    def noise(cell):
        n = np.random.default_rng(rc.getrandbits(32)).random((max(2, int(h * WEAR_RES / cell) + 2), max(2, int(w * WEAR_RES / cell) + 2)))
        return np.asarray(Image.fromarray((n * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), dtype=np.float32) / 255.0

    lo, hi = CRACK_GATE
    gate = np.clip((noise(CRACK_GATE_CELL) - lo) / (hi - lo), 0, 1)
    gate = gate * gate * (3 - 2 * gate)
    spots = np.clip(0.4 + 1.2 * noise(CRACK_SPOT_CELL), 0, 1)
    a, b = CRACK_EDGE_RAMP
    ramp = lambda m: np.clip((m - a) / (b - a), 0, 1)
    ja, jb = CRACK_JUNCTION_RAMP
    jpatch = np.clip((noise(CRACK_JUNCTION_CELL) - ja) / (jb - ja), 0, 1)
    crack = ramp(gate * spots) * (f(cband, 0.15) * outside + CRACK_JUNCTION * jpatch * f(junction, 0.3)) * (1 - pa)
    border = max(1, int(WEAR_MARGIN / 2 / WEAR_RES))      # neutral edge: clamped samples outside are unworn
    for m, v in ((value, 1.0), (rough, 1.0), (crack, 0.0)):
        m[:border], m[-border:], m[:, :border], m[:, -border:] = v, v, v, v
    crack8 = np.clip(np.round(crack * 255), 0, 255).astype(np.uint8)
    return _encode(value), _encode(rough), crack8, (x0, y0), (w * WEAR_RES, h * WEAR_RES)


def _write(img: np.ndarray, folder: Path, stem: str) -> Path:
    """<folder>/<stem>_<content hash>.png, unless it exists (shared by repeat cooks, as the sky)."""
    buf = io.BytesIO()
    Image.fromarray(img, "L").save(buf, "PNG", compress_level=6)   # optimize=True: 5.2 s CPU for 10% smaller
    data = buf.getvalue()
    path = folder / f"{stem}_{hashlib.sha256(data).hexdigest()[:16]}.png"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    return path


def write_wear(net: StreetNetwork, seed: int, repo_assets: Path, folder: str) -> WearMap:
    """Bake and save the maps (and the seed's crack tile) under repo_assets/folder; their repo
    paths, origin and size."""
    value, rough, crack, origin, size = bake(net, seed)
    out = repo_assets / folder
    rel = lambda q: q.relative_to(repo_assets).as_posix()
    v, r, c = _write(value, out, "road_wear_value"), _write(rough, out, "road_wear_rough"), _write(crack, out, "road_wear_crack")
    cv, cr = road_cracks.write_tile(seed, out)
    return WearMap(rel(v), rel(r), (round(origin[0], 6), round(origin[1], 6)), (round(size[0], 6), round(size[1], 6)),
                   rel(c), rel(cv), rel(cr))
