"""Garden plants (foundation shrubs, perennials, flowers) as small kit pieces built from the
downloads: what each kind is, how big it really grows, and the geometry steps of the build
(scripts/build/build_plants.py) that are worth testing without Houdini.

Every kind ships 1-3 variants (the separate plants its download has; one-plant downloads vary
by yaw and scale per instance) under a fixed triangle budget, opaque: leaves drawn on alpha cards
are cut to their outline (`clip_cards`), so Isaac draws solid triangles (no alpha cut-outs, V2
rule 3) and the depth sensors see the leaf, not the card. A kind is scaled so each variant's
height is the plant's real one (`Kind.height`): several downloads come in centimetres or
arbitrary units, and the library records height, spread and typical leaf size so a test can hold
them to real-world bands (the Dec 6 tree fix: a library oak had 0.5 m leaves).

Scene use (yards.py / plant_usd.py): unlabelled filler, so one PointInstancer per lot over the
shared prototypes (WORKSTREAMS 12e).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
LIBRARY_DIR = "assets/plants"
LIBRARY_FILE = "library.json"

SHRUB, PERENNIAL, FLOWER = "shrub", "perennial", "flower"     # roles: back of a bed to its front


ROUNDED, UPRIGHT = "rounded", "upright"     # a shrub's habit: mounds mass anywhere; columns only at corners and ends
FILL_RES = 0.01                             # metres: the raster mesh_fill measures on


def mesh_fill(points, tris, res: float = FILL_RES) -> tuple[float, float]:
    """How solid a plant reads: the share of its bounding disc (top) and of its bounding front
    ellipse (side: the mean of the X and Y views) its triangles cover. Most downloads are
    see-through cards, so spacing plants by their bounds leaves mulch showing (Dec 7: beds
    measured 72% covered by bounding discs, 35% by their meshes). numpy only: runs in hython."""
    import numpy as np
    P = np.asarray(points, float); T = np.asarray(tris, int)
    spread = float(np.ptp(P[:, :2], axis=0).max()); height = float(np.ptp(P[:, 2]))

    def cover(a: int, b: int) -> float:
        lo = P[:, [a, b]].min(0); n = np.ceil(np.ptp(P[:, [a, b]], axis=0) / res).astype(int) + 1
        grid = np.zeros((n[0], n[1]), bool)
        for t in T:
            q = (P[t][:, [a, b]] - lo) / res
            i0, j0 = np.floor(q.min(0)).astype(int); i1, j1 = np.ceil(q.max(0)).astype(int) + 1
            ii, jj = np.meshgrid(np.arange(i0, i1) + 0.5, np.arange(j0, j1) + 0.5, indexing="ij")
            (x0, y0), (x1, y1), (x2, y2) = q
            d = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(d) < 1e-12:
                continue
            l0 = ((y1 - y2) * (ii - x2) + (x2 - x1) * (jj - y2)) / d
            l1 = ((y2 - y0) * (ii - x2) + (x0 - x2) * (jj - y2)) / d
            inside = (l0 >= 0) & (l1 >= 0) & (l0 + l1 <= 1)
            grid[i0:i1, j0:j1] |= inside[: n[0] - i0, : n[1] - j0]
        return grid.sum() * res * res

    top = cover(0, 1) / (math.pi * (spread / 2) ** 2)
    side = (cover(0, 2) + cover(1, 2)) / 2 / (math.pi * (spread / 2) * (height / 2))
    return round(min(top, 1.0), 3), round(min(side, 1.0), 3)


@dataclass(frozen=True)
class Kind:
    """One plant kind. `source`: the download, relative to the downloads folder. Mesh nodes whose
    name holds a string of `include` (all, if empty) and none of `exclude` are kept; they are
    grouped into plants by footprint (`plants`), and up to MAX_VARIANTS of those become the
    variants (`pick_plants`). `height`: (low, high) real height in metres of a garden specimen;
    variants are scaled into it (a variant already in it keeps its size, so a download in metres
    stays true). `leaf`: (low, high) real size, metres, of the plant's separate foliage pieces as modelled
    (leaves, or florets / sprigs where the model's pieces are those: see each kind), checked by
    library_problems; None where the download fuses its leaves into one surface (photo scans), so
    there are no pieces to measure (its height and spread are still checked)."""
    name: str
    role: str
    source: str
    credit: str                                     # licence line for ASSETS credits
    height: tuple[float, float]
    leaf: tuple[float, float] | None              # real size of its separate foliage pieces; None: not measurable
    budget: int                                     # triangles per variant
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    yaw: float = 0.0                                # degrees about Z after the Y-up -> Z-up turn
    alpha_tex_px: int = 512                         # cut-out mask resolution for clip_cards
    form: str = ROUNDED                             # ROUNDED or UPRIGHT: where a bed may use it (plant_beds)
    note: str = ""


# Heights: mature but maintained specimens in a Main Line foundation bed (RHS / Missouri Botanical
# Garden plant finder ranges, trimmed to what a pruned garden plant shows). Leaf: blade length.
KINDS: tuple[Kind, ...] = (
    Kind("hydrangea", SHRUB, "sketchfab-plants/B2_hydrangea.glb", "CC-BY 4.0 (Sketchfab B2)",
         (0.9, 1.5), (0.08, 0.25), 2000, note="leaf band includes its flower heads (15-25 cm), cut from the same atlas"),
    Kind("euonymus", SHRUB, "sketchfab-plants/B5_euonymus.glb", "CC-BY 4.0 (Sketchfab B5)",
         (0.7, 1.2), (0.02, 0.08), 2000, exclude=("tekstura_travinki",), form=UPRIGHT),     # its ground-grass disc
    Kind("rose", SHRUB, "sketchfab-plants/B1_rose_bush.glb", "CC-BY 4.0 (Sketchfab B1)",
         (0.9, 1.5), (0.02, 0.09), 2000, note="pieces: leaflets 2-6 cm and blooms 6-9 cm"),
    Kind("lilac", SHRUB, "sketchfab-plants/B6_lilac_pack.glb", "CC-BY 4.0 (Sketchfab B6)",
         (2.4, 4.6), (0.008, 0.12), 8000, include=("_LOD0_",),       # the pack's LOD0 (LOD1 cards read as bare twigs)
         # 8000: a 3-4 m specimen, ~35 per scene; at a foundation shrub's 3000 the cut was 32 px and it read as twigs
         note="back corners and lot lines, not under windows; pieces: florets ~1 cm to leaves 12 cm", form=UPRIGHT),
    Kind("shrub_02", SHRUB, "polyhaven-plants/shrub_02/shrub_02.gltf", "CC0 (Poly Haven)",
         (0.9, 1.7), (0.05, 0.25), 2000, note="pieces: leafy sprigs (its atlas draws sprigs, not single leaves)"),
    # Dense mass shrubs and a filler fern (Sam, Dec 7: beds too sparse and uniform; CC0, Poly Haven).
    Kind("searsia", SHRUB, "polyhaven-plants/searsia_lucida/searsia_lucida_2k.gltf", "CC0 (Poly Haven)",
         (0.6, 1.6), None, 3000, note="Searsia lucida, a dense evergreen shrub; kept as a pruned foundation/mass shrub"),
    Kind("shrub_04", SHRUB, "polyhaven-plants/shrub_04/shrub_04_2k.gltf", "CC0 (Poly Haven)",
         (0.15, 0.6), None, 2000, note="a low dense mounding shrub: mass filler between groups"),
    Kind("fern", PERENNIAL, "polyhaven-plants/fern_02/fern_02_2k.gltf", "CC0 (Poly Haven)",
         (0.25, 0.9), None, 1500, note="shade filler; a young or clipped fern is 25-30 cm"),
    Kind("lupine", PERENNIAL, "sketchfab-plants/B4_lupine.glb", "CC-BY 4.0 (Sketchfab B4)",
         (0.6, 1.1), (0.03, 0.10), 2500),
    Kind("stachys", PERENNIAL, "sketchfab-plants/B3_stachys_hummelo.glb", "CC-BY 4.0 (Sketchfab B3)",
         (0.3, 0.6), None, 1000, note="photo scan: leaves fused into one surface"),
    Kind("shrub_03", PERENNIAL, "polyhaven-plants/shrub_03/shrub_03.gltf", "CC0 (Poly Haven)",
         (0.25, 0.5), (0.01, 0.06), 1000),
    Kind("calendula", FLOWER, "sketchfab-plants/B7_calendula.glb", "CC-BY 4.0 (Sketchfab B7)",
         (0.3, 0.6), (0.04, 0.15), 800),
    Kind("margarita", FLOWER, "sketchfab-plants/B8_margarita.glb", "CC-BY 4.0 (Sketchfab B8)",
         (0.3, 0.8), (0.03, 0.10), 800),
    Kind("gazania", FLOWER, "polyhaven-plants/flower_gazania/flower_gazania.gltf", "CC0 (Poly Haven)",
         (0.1, 0.3), None, 800, note="photo scan: leaves fused", include=("_f_LOD0", "_g_LOD0", "_h_LOD0")),   # the three in bloom
    Kind("empodium", FLOWER, "polyhaven-plants/flower_empodium/flower_empodium.gltf", "CC0 (Poly Haven)",
         (0.15, 0.3), None, 800, note="photo scan: leaves fused"),
)
KIND_BY_NAME = {k.name: k for k in KINDS}
MAX_VARIANTS = 3


def keeps(kind: Kind, node: str) -> bool:
    return (not kind.include or any(s in node for s in kind.include)) and not any(s in node for s in kind.exclude)


def plants(boxes: dict[str, tuple[np.ndarray, np.ndarray]]) -> list[list[str]]:
    """Mesh nodes grouped into separate plants: nodes whose footprints (x, y boxes, Z up) overlap
    are one plant (a stem, its leaves and flowers). Downloads put several plants, or several
    LODs, side by side. Groups sorted by their first node name."""
    names = sorted(boxes)
    parent = {n: n for n in names}

    def find(n):
        while parent[n] != n:
            n = parent[n]
        return n
    for i, a in enumerate(names):
        (alo, ahi) = boxes[a]
        for b in names[i + 1:]:
            blo, bhi = boxes[b]
            if (alo[:2] < bhi[:2]).all() and (blo[:2] < ahi[:2]).all():
                parent[find(b)] = find(a)
    groups: dict[str, list[str]] = {}
    for n in names:
        groups.setdefault(find(n), []).append(n)
    return sorted(groups.values(), key=lambda g: g[0])


def pick_plants(heights: list[float], n: int = MAX_VARIANTS) -> list[int]:
    """Indices of up to `n` plants spread over the download's range of heights: shortest,
    median, tallest (the variety a bed needs), in that order."""
    order = sorted(range(len(heights)), key=lambda i: (heights[i], i))
    if len(order) <= n:
        return order
    picks = [order[round(k * (len(order) - 1) / (n - 1))] for k in range(n)]
    return list(dict.fromkeys(picks))


# --- geometry ------------------------------------------------------------------------------------

def unit_scale(heights: list[float], band: tuple[float, float]) -> float:
    """One factor for a whole download (it has one unit): 1 if its median plant is already in the
    kind's real height band (a download in metres keeps its size), else the factor that brings
    the median plant to the band's middle (centimetres, arbitrary units). Plants of one download
    keep their sizes relative to each other: a pack's sapling stays a sapling."""
    h = float(np.median(heights))
    lo, hi = band
    return 1.0 if lo <= h <= hi else (lo + hi) / 2 / h


def in_band(heights: list[float], scale: float, band: tuple[float, float]) -> list[int]:
    """Indices of the plants whose scaled height is a real garden specimen of the kind."""
    lo, hi = band
    return [i for i, h in enumerate(heights) if lo - 1e-6 <= h * scale <= hi + 1e-6]


def mask_outline(mask: np.ndarray, tol_px: float = 1.0):
    """A boolean mask (row 0 = image top) as one shapely geometry in UV (0..1, v up): the union
    of its pixel runs, simplified by `tol_px` pixels."""
    from shapely.geometry import box
    from shapely.ops import unary_union
    h, w = mask.shape
    boxes = []
    for y in np.nonzero(mask.any(1))[0]:
        row = np.nonzero(mask[y])[0]
        breaks = np.nonzero(np.diff(row) > 1)[0]
        for a, b in zip(np.r_[0, breaks + 1], np.r_[breaks, len(row) - 1]):
            boxes.append(box(row[a] / w, 1 - (y + 1) / h, (row[b] + 1) / w, 1 - y / h))
    return unary_union(boxes).simplify(tol_px / max(w, h), preserve_topology=True)


def clip_cards(points: np.ndarray, uv: np.ndarray, tris: np.ndarray, outline,
               normals: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Cut alpha cards to the leaves drawn on them: each triangle's UV triangle is intersected
    with `outline` (mask_outline, in the texture's 0..1 square; UVs wrap) and the pieces inside
    are triangulated and mapped back to 3D by barycentric coordinates. A triangle wholly inside
    is kept as it is, one wholly outside dropped. Returns new (points, uv, tris, normals), one
    vertex per triangle corner."""
    import shapely
    from shapely.geometry import Polygon
    from shapely.prepared import prep
    keep = prep(outline)
    P, U, N = [], [], []
    for t in tris:
        q = uv[t]
        shift = np.floor(q.mean(0))                       # wrapped UVs: test in the unit square
        q0 = q - shift
        tri = Polygon(q0)
        if tri.area <= 0:
            continue
        if keep.contains(tri):
            pieces = [q0]
        elif not keep.intersects(tri):
            continue
        else:
            cut = tri.intersection(outline)
            polys = [g for g in getattr(cut, "geoms", [cut]) if g.geom_type == "Polygon" and g.area > 0]
            pieces = [np.asarray(c.exterior.coords[:3]) for p in polys
                      for c in shapely.constrained_delaunay_triangles(p).geoms if c.area > 0]
        # barycentric weights of each piece corner in the source triangle (UV space)
        a, b, c = q0
        m = np.array([b - a, c - a]).T
        if abs(np.linalg.det(m)) < 1e-14:
            continue
        inv = np.linalg.inv(m)
        for pc in pieces:
            l12 = (pc - a) @ inv.T
            w = np.column_stack([1 - l12.sum(1), l12])
            p3 = w @ points[t]
            # keep the source triangle's winding (front face)
            src_n = np.cross(points[t[1]] - points[t[0]], points[t[2]] - points[t[0]])
            if np.dot(np.cross(p3[1] - p3[0], p3[2] - p3[0]), src_n) < 0:
                w, p3, pc = w[::-1], p3[::-1], pc[::-1]
            P.append(p3)
            U.append(pc + shift)
            if normals is not None:
                n = w @ normals[t]
                N.append(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12))
    if not P:
        z = np.zeros((0, 3))
        return z, np.zeros((0, 2)), np.zeros((0, 3), int), None if normals is None else z
    pts = np.concatenate(P)
    return (pts, np.concatenate(U), np.arange(len(pts)).reshape(-1, 3),
            None if normals is None else np.concatenate(N))


def components(tris: np.ndarray, n_points: int, points: np.ndarray | None = None) -> np.ndarray:
    """Connected-component label per triangle (triangles sharing a vertex, or a vertex position
    when `points` is given: clipped cards and glTF splits duplicate corners)."""
    if points is not None:
        _, idx = np.unique(np.round(points, 6), axis=0, return_inverse=True)
        tris = idx.reshape(-1)[tris]
        n_points = int(idx.max()) + 1 if len(idx) else 0
    parent = np.arange(n_points)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b, c in tris:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[find(rc)] = ra
    return np.array([find(t[0]) for t in tris])


def share_budget(tris: list[int], areas: list[float], budget: int, floor: int = 4) -> list[int]:
    """Triangles each part keeps of `budget`, in proportion to its surface area (what is seen),
    never more than it has (the surplus goes to the others, again by area) nor fewer than
    `floor` (or all it has)."""
    keep = [0] * len(tris)
    open_ = [i for i in range(len(tris)) if tris[i] > 0]
    left = budget
    while open_ and left > 0:
        a = sum(areas[i] for i in open_) or float(len(open_))
        capped = [i for i in open_ if (areas[i] or 1.0) / a * left >= tris[i]]
        if not capped:
            for i in open_:
                keep[i] = max(min(floor, tris[i]), int((areas[i] or 1.0) / a * left))
            break
        for i in capped:
            keep[i] = tris[i]
            left -= tris[i]
            open_.remove(i)
    return keep


def drop_smallest(points: np.ndarray, tris: np.ndarray, budget: int) -> np.ndarray:
    """Triangles to keep so at most `budget` remain: whole separate pieces dropped, smallest area
    first (PolyReduce can't collapse a leaf of two triangles, so many-leaved plants stop above
    their target; the smallest leaves are the ones nobody sees). Returns a boolean mask."""
    keep = np.ones(len(tris), bool)
    if len(tris) <= budget:
        return keep
    lab = components(tris, len(points), points)
    v = points[tris]
    area = 0.5 * np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
    ks, inv = np.unique(lab, return_inverse=True)
    piece_area = np.bincount(inv, area)
    piece_tris = np.bincount(inv)
    over = len(tris) - budget
    for i in np.lexsort((ks, piece_area)):                  # smallest first, ties by label
        if over <= 0:
            break
        keep[inv == i] = False
        over -= piece_tris[i]
    return keep


def leaf_size(points: np.ndarray, tris: np.ndarray) -> float:
    """Typical leaf length, metres: the median longest extent of the mesh's separate pieces (a
    leaf, or a cut card's leaf), ignoring pieces bigger than a third of the plant (stems, a
    whole-plant shell)."""
    if not len(tris):
        return 0.0
    lab = components(tris, len(points), points)
    plant = float(np.ptp(points[:, 2])) or 1.0
    sizes = []
    for k in np.unique(lab):
        p = points[tris[lab == k].reshape(-1)]
        s = float(np.ptp(p, axis=0).max())
        if s < plant / 3:
            sizes.append(s)
    return float(np.median(sizes)) if sizes else 0.0


# Kinds Sam picked that aren't built, and why (tests/test_plants: every other kind must appear).
DROPPED = {
    "sorrel": "F10: 2-6 cm tall, reads as specks on the mulch from the street; with Sam "
              "(alternative offered: a dense groundcover edging at the bed front)",
}


# --- albedo ------------------------------------------------------------------------------------

# Same band as the houses (house_materials.ALBEDO_BAND): linear Rec.709 luminance between real
# black paint and fresh white paint. MIN_CHANNEL: no real pigment reflects less than about 1% in
# any channel (a red petal still returns some green and blue); below it a material reads as a
# flat, over-saturated swatch in Karma and RTX.
ALBEDO_BAND = (0.04, 0.85)
MIN_CHANNEL = 0.01
LUMA = np.array([0.2126, 0.7152, 0.0722])


def albedo_fit(mean: np.ndarray) -> tuple[float, float]:
    """(t, k) bringing a material's mean linear colour into the band: first mix every texel `t`
    of the way to its own grey (c + t (Y(c) - c)) until the mean's weakest channel reaches
    MIN_CHANNEL, then scale by `k` until its luminance is in ALBEDO_BAND. (0, 1): already fine."""
    m = np.asarray(mean, float)
    y = float(m @ LUMA)
    t = 0.0
    lo_ch = float(m.min())
    if lo_ch < MIN_CHANNEL and y > lo_ch:
        t = min(1.0, (MIN_CHANNEL - lo_ch) / (y - lo_ch))
    lo, hi = ALBEDO_BAND
    k = lo / y if y < lo else hi / y if y > hi else 1.0
    return round(t, 4), round(k, 4)


def apply_albedo(rgb: np.ndarray, t: float, k: float) -> np.ndarray:
    """albedo_fit's correction on linear colours (..., 3)."""
    c = np.asarray(rgb, float)
    y = (c @ LUMA)[..., None]
    return np.clip((c + t * (y - c)) * k, 0.0, 1.0)


# --- library -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Variant:
    """One built plant: its asset (relative to assets/plants), size as built (metres, base at
    z = 0, centred on its trunk), triangles, and the measured typical leaf size."""
    kind: str
    name: str
    usd: str
    files: tuple[str, ...]
    tris: int
    height: float
    spread: float                                   # largest horizontal extent
    leaf: float
    proxy: tuple[float, float]                      # stand-in mound: radius, height
    albedo: tuple[tuple[str, float, float], ...] = ()   # per material: (name, linear luminance, weakest channel)
    fill: tuple[float, float] = ()                  # mesh_fill: (top, side) share of its bounds it covers


@dataclass(frozen=True)
class Library:
    variants: tuple[Variant, ...] = field(default_factory=tuple)

    def of(self, kind: str) -> list[Variant]:
        return [v for v in self.variants if v.kind == kind]


def library_path(repo: Path = REPO) -> Path:
    return repo / LIBRARY_DIR / LIBRARY_FILE


@lru_cache(maxsize=4)
def _load(path: str, mtime: float) -> Library:
    rows = json.loads(Path(path).read_text())["variants"]
    return Library(tuple(Variant(**{**r, "files": tuple(r["files"]), "proxy": tuple(r["proxy"]),
                                    "albedo": tuple(tuple(a) for a in r.get("albedo", ())),
                                    "fill": tuple(r.get("fill", ()))}) for r in rows))


def library(repo: Path = REPO) -> Library:
    p = library_path(repo)
    if not p.exists():
        return Library()
    return _load(str(p), p.stat().st_mtime)


def write_library(variants: list[Variant], repo: Path = REPO) -> Path:
    p = library_path(repo)
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(v) for v in sorted(variants, key=lambda v: (v.kind, v.name))]
    p.write_text(json.dumps({"variants": rows}, indent=1) + "\n")
    return p


def library_problems(lib: Library) -> list[str]:
    """Each kind built (1-3 variants: as many separate plants as its download has), inside its triangle budget and its real height and leaf
    bands (spread: no wider than twice the height, the widest a pruned garden plant gets)."""
    out = []
    for k in KINDS:
        vs = lib.of(k.name)
        if not 1 <= len(vs) <= MAX_VARIANTS:
            out.append(f"{k.name}: {len(vs)} variants, want 1-{MAX_VARIANTS}")
        for v in vs:
            if v.tris > k.budget:
                out.append(f"{v.name}: {v.tris} triangles over {k.budget}")
            if not k.height[0] - 1e-3 <= v.height <= k.height[1] + 1e-3:
                out.append(f"{v.name}: {v.height:.2f} m tall, real {k.height}")
            if k.leaf is not None and not k.leaf[0] <= v.leaf <= k.leaf[1]:
                out.append(f"{v.name}: leaves {v.leaf * 100:.1f} cm, real {k.leaf[0] * 100:.0f}-{k.leaf[1] * 100:.0f} cm")
            for name, y, ch in v.albedo:
                if not ALBEDO_BAND[0] - 1e-3 <= y <= ALBEDO_BAND[1] + 1e-3 or ch < MIN_CHANNEL - 1e-3:
                    out.append(f"{v.name}: {name} albedo {y:.3f}, weakest channel {ch:.3f}")
            if len(v.fill) != 2 or not all(0 < f <= 1 for f in v.fill):
                out.append(f"{v.name}: no measured fill (scripts/build/measure_plant_fill.py)")
            if v.spread > 2 * v.height + 0.3:
                out.append(f"{v.name}: {v.spread:.2f} m wide for {v.height:.2f} m tall")
    return out
