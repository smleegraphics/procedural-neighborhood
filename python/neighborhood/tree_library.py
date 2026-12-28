"""Tree library (docs/PLAN.md §4.4 v1): the species, their shapes and budgets, and the
manifest the Trees stage reads. Plain Python; the geometry is grown in Houdini with the
SideFX Labs tree tools (neighborhood_houdini.tree_library) and saved as one USD file per
(species, variant) under assets/trees/, so making scenes doesn't need Labs.

Each prototype is a whole tree at its natural size, trunk base at the origin, Z-up,
metres. The full tree is /Tree/Render (purpose render: /Tree/Render/Bark and
/Tree/Render/Leaves meshes); /Tree/Proxy (purpose proxy) is a low-detail stand-in (a closed
crown hull of ~PROXY_CROWN_TRIS triangles plus a trunk) that the Houdini GL viewport draws
instead, while Karma, Isaac and other renderers draw the render purpose. The stand-in's
meshes live in a second root prim, /Lowpoly, with no purpose of its own, which /Tree/Proxy
references: the deep surroundings ring references /Lowpoly directly as its rendered geometry.
The Trees stage scales instances by target height / model height (uniform), so crowns keep
their proportions.

Variants differ in shape, not only in random branching: a species gives a Range for any
Labs parameter, and each variant draws its own value from its own stream
(variant_parms). Leaves are solid geometry (Isaac probe, Dec 5: nested leaf instancers
don't scale; opaque leaves render faster than alpha cards in Isaac realtime and stop depth,
LiDAR and segmentation exactly): Labs' simple leaf with a flat colour, or pieces (leaves,
needle sprays) traced from a photographed atlas (trace_pieces) that keep the photo's colour.

v1 starts with one species per family (breadth first); the Main Line list (red maple,
white oak, tulip poplar, dogwood, white pine, Norway spruce, azalea, boxwood) fills in
once each family works end to end.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath

import numpy as np

from neighborhood.texture_sets import luminance

from neighborhood.rng import stream

RGB = tuple[float, float, float]
Box = tuple[tuple[float, float, float], tuple[float, float, float]]   # (lo xyz, hi xyz), metres
BOUNDS_GRID = 1e-4           # recorded boxes are rounded outward to this (0.1 mm)

LIBRARY_DIR = Path("assets") / "trees"          # relative to the repo, and to each scene folder
MANIFEST = "library.json"
TEXTURES = "textures"        # library subfolder holding the colour maps the trees reference
LEAF_TINT = "leafTint"       # float4 primvar that multiplies a tree's leaf texture (PointInstancer rings)
LEAF_TINT_READER = "Looks/Leaf/Tint"   # the leaf material's tint reader, below the model's root: its
                                       # fallback is the tint where no primvar is set (trees.py's classes)
BARK_TRIS = 15000            # polyreduce target for trunk + branches, per prototype
LEAF_TRIS_MAX = 200000       # solid leaves; Isaac probe: copies of one tree stay near-free
RENDER = "/Tree/Render"      # the full tree (purpose render)
PROXY = "/Tree/Proxy"        # the stand-in (purpose proxy), a reference to LOWPOLY
LOWPOLY = "/Lowpoly"         # the stand-in's meshes, purpose-neutral (the deep ring renders it)
PROXY_CROWN_TRIS = 800       # polyreduce target for the stand-in's crown hull
PROXY_TRIS_MAX = 1000        # crown + trunk
PROXY_BUILDER = 2            # bump when the stand-in builder changes what it writes (2: trunk from the DBH)
PROXY_SOURCE = "neighborhood:proxySource"   # customData on LOWPOLY: what it was built from
PROXY_BOUNDS = 0.6           # metres: stand-in box sides within this of the full tree's. The hull grows
                             # each leaf by its sphere (0.45 m) plus up to a voxel; measured worst 0.45 m


@dataclass(frozen=True)
class Range:
    """A Labs parameter that varies per variant: uniform in [lo, hi]; integers if both are ints."""
    lo: float
    hi: float

    def __post_init__(self):
        if self.hi < self.lo:
            raise ValueError(f"Range({self.lo}, {self.hi}): hi < lo")


@dataclass(frozen=True)
class Ramp:
    """A Labs ramp parameter set whole: linear keys (position, value), positions 0..1 in
    order. Set key by key, a ramp keeps the default's other keys (measured Dec 6: setting
    two keys of the 5-key Length Ramp gave branches 0.01x the tree's height)."""
    keys: tuple[tuple[float, float], ...]

    def __post_init__(self):
        pos = [k for k, _ in self.keys]
        if len(pos) < 2 or pos != sorted(pos) or pos[0] < 0 or pos[-1] > 1:
            raise ValueError(f"Ramp keys {self.keys}: need 2+ positions in order within 0..1")


@dataclass(frozen=True)
class Exclude:
    """An atlas piece left out of the library, named by a pixel inside it (alpha map's
    resolution, x right, y down) and why: e.g. a dried leaf in an otherwise green atlas."""
    at: tuple[int, int]
    reason: str


@dataclass(frozen=True)
class LeafAtlas:
    """Leaves or sprays traced from a photographed atlas (CC0, Poly Haven) as solid triangles
    (trace_pieces). Both files come from the texture source folder; only `colour` ships with
    the library (alpha is for tracing). Pixel sizes are at the alpha map's own resolution."""
    colour: str                                 # sRGB colour map
    alpha: str                                  # mask: leaf where alpha > 0.5 (8- or 16-bit)
    open_px: int = 0                            # cut strips thinner than ~2x this off pieces (petioles, twig strips)
    close_px: int = 0                           # fill gaps narrower than ~2x this (between needles: fewer triangles)
    tol_px: float = 1.5                         # outline tolerance: detail and gaps finer than this close
    min_frac: float = 0.001                     # smaller pieces (of the atlas area) are specks
    max_frac: float = 0.2                       # bigger ones are bark or unused UV space
    upright: bool = False                       # pieces drawn stem down (sprays): frame = the atlas's vertical
    exclude: tuple[Exclude, ...] = ()           # pieces not to use; each must name a traced piece
    mean: RGB = (1.0, 1.0, 1.0)                 # atlas_mean of the kept pieces (linear RGB); the build re-measures it


@dataclass(frozen=True)
class Density:
    """How full a species' crowns are. Leaves grow only on the last branch level, so extra
    leaves stack onto the same clumps: bigger leaves fill the crown for free, more leaves
    cost triangles for a few points (Dec 5: Oak v0 38% -> 50% side coverage at 130k leaf
    tris with leaves x1.6 larger; 53% at 200k with 1.5x as many as well)."""
    leaf_scale: float = 1.0          # x the variant's leaf size
    leaves: float = 1.0              # x leaf count (the leaf node distance is divided by this)
    min_coverage: float = 0.0        # side coverage every variant reached when the preset was tuned


# A crown up to this far under its preset's floor is a warning (into check_library's `warnings`),
# not a problem: Dec 7, thinner trunks left every variant 0.4-2 points under, with the leaves no
# closer in (Oak v0 mean leaf radius +0.9%, leaf area +0.7%), cause unverified.
COVERAGE_SLACK = 0.02
DENSITY_DEFAULT = "A"                # bigger leaves, no extra cost. B (1.5x the leaves) was dropped Dec 6:
                                     # +1-3 points of side coverage for +25-46% leaf triangles


@dataclass(frozen=True)
class Species:
    name: str                                   # USD-safe: also the prototype kind in variety.py
    family: str                                 # broadleaf | conifer | shrub
    variants: int
    bark_rgb: RGB                               # used without a bark texture
    leaf_rgb: RGB                               # used without a leaf atlas
    leaf_spacing: float                         # Labs leaf generator "Leaf Node Distance", metres
    # Labs parameters per node role (trunk, branch1, branch2, twig, leaves): a value, a
    # Range drawn per variant, or a whole Ramp. A "twig" role adds a third branch level.
    # Unknown names fail loudly.
    labs: dict[str, dict[str, float | Range | Ramp]] = field(default_factory=dict)
    leaf_on: str = ""                           # branch roles that carry leaves ("" = the last level)
    leaf_atlas: LeafAtlas | None = None
    bark_texture: str = ""                      # sRGB colour map, tiled along the branches
    density: dict[str, Density] = field(default_factory=lambda: {DENSITY_DEFAULT: Density()})
    leaf_albedo: float | None = None            # the real leaf's mean reflectance, linear luminance, cited at LEAF_*
    height_dbh: tuple[float, float] | None = None   # open-grown height / trunk diameter at 1.3 m (HEIGHT_DBH_*)


def leaf_scale(s: Species) -> RGB:
    """What a species' leaf texture is multiplied by so its mean luminance lands on the real
    leaf's: brightness from measured leaf spectra, hue and detail from the photo (the ground's
    albedo principle, texture_sets.TextureSet.gain). Hue is the photo's, not the spectra's: lab
    spectra are total reflectance, including the leaf's flat surface sheen, and the renderer adds
    its own specular, so spectral hue counts the sheen twice (Dec 6: oak blue x1.66, read teal).
    Applied through the texture's `scale`, which the per-tree tint also drives: trees.py
    multiplies it into each tree's tint, and the library material's tint fallback is this, so a
    tree without a tint is calibrated too."""
    if s.leaf_atlas is None or s.leaf_albedo is None:
        return (1.0, 1.0, 1.0)
    k = round(s.leaf_albedo / luminance(s.leaf_atlas.mean), 4)
    return (k, k, k)


def leaf_color(s: Species) -> RGB:
    """A species' leaf colour as rendered (linear albedo): its leaf texture's mean times its
    calibration (leaf_scale), so its luminance is the real leaf's. For flat stand-ins that must
    match the trees (the surroundings' tree line)."""
    k = leaf_scale(s)
    return tuple(round(m * c, 4) for m, c in zip(s.leaf_atlas.mean, k))


def coverage(tris: np.ndarray, grid: float = 0.05) -> tuple[float, float]:
    """How much of the crown's silhouette the leaf triangles fill: (side, below). `tris`:
    (T, 3, 3) Z-up metres. Each triangle is sampled on a fixed barycentric pattern and
    marked on a `grid`-metre raster; the silhouette is the convex hull of the projected
    vertices. Side is the mean of the views along X and along Y."""
    from shapely import contains_xy
    from shapely.geometry import MultiPoint

    tris = _split_to(np.asarray(tris, float), 6 * grid)   # the sample pattern spans 6 steps per edge

    def view(axes) -> float:
        p2 = tris[:, :, axes]
        samples = np.einsum("sk,tkd->tsd", _BARY, p2).reshape(-1, 2)
        hull = MultiPoint(p2.reshape(-1, 2)).convex_hull
        if hull.area < grid * grid:                   # edge-on: no silhouette to fill
            return 0.0
        x0, y0, x1, y1 = hull.bounds
        gx, gy = np.arange(x0, x1, grid) + grid / 2, np.arange(y0, y1, grid) + grid / 2
        inside = contains_xy(hull, *np.meshgrid(gx, gy))
        cells = np.zeros(inside.shape, bool)
        ix = ((samples[:, 0] - x0) / grid).astype(int).clip(0, len(gx) - 1)
        iy = ((samples[:, 1] - y0) / grid).astype(int).clip(0, len(gy) - 1)
        cells[iy, ix] = True
        return float((cells & inside).sum() / max(inside.sum(), 1))
    return (view([0, 2]) + view([1, 2])) / 2, view([0, 1])


def _split_to(tris: np.ndarray, longest: float) -> np.ndarray:
    """Split triangles into four (edge midpoints) until no edge is longer than `longest`."""
    while True:
        edges = np.linalg.norm(tris - np.roll(tris, 1, axis=1), axis=2).max(axis=1)
        big = edges > longest
        if not big.any():
            return tris
        a, b, c = tris[big, 0], tris[big, 1], tris[big, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        tris = np.concatenate([tris[~big], np.stack([a, ab, ca], 1), np.stack([ab, b, bc], 1),
                               np.stack([ca, bc, c], 1), np.stack([ab, bc, ca], 1)])


_BARY = np.array([(1 - a / 6 - b / 6, a / 6, b / 6) for a in range(7) for b in range(7 - a)])




def crown_reach(points: np.ndarray) -> float:
    """Furthest any point of the tree reaches from the trunk axis (Z through the origin):
    the clearance a tree needs whichever way it is turned. Labs crowns are lopsided, so this
    is 4-19% more than half the crown's width (Dec 5 library)."""
    return float(np.hypot(points[:, 0], points[:, 1]).max())


def variant_parms(s: Species, variant: int) -> dict[str, dict[str, float]]:
    """Labs parameters for one variant: fixed values as given; each Range drawn from the
    variant's own stream in sorted (role, name) order, so variants and species never
    share draws."""
    rng = stream(variant, f"tree_library/{s.name}/shape")
    out: dict[str, dict[str, float]] = {}
    for role in sorted(s.labs):
        out[role] = {}
        for name in sorted(s.labs[role]):
            v = s.labs[role][name]
            if isinstance(v, Range):
                if isinstance(v.lo, int) and isinstance(v.hi, int):
                    v = rng.randint(v.lo, v.hi)
                else:
                    v = round(rng.uniform(v.lo, v.hi), 4)
            out[role][name] = v
    return out


def alpha_mask(values: np.ndarray, full_scale: float) -> np.ndarray:
    """Leaf where alpha > 0.5. `full_scale` is the map's 1.0 (255 for 8-bit, 65535 for
    16-bit): Poly Haven alpha maps are 16-bit, and squeezing them into 8 bits by clipping
    (PIL's convert("L")) counts any non-zero alpha as leaf (measured Dec 5: tree_small_02
    63% leaf instead of 53.5%). An RGB map carries alpha in every channel."""
    v = np.asarray(values, float)
    if v.ndim == 3:
        v = v[..., 0]
    return v > 0.5 * full_scale


@dataclass(frozen=True)
class Piece:
    """One traced atlas piece (a leaf or a spray), in atlas pixels (row 0 = image top):
    solid triangles, and the frame that stands it on its stem: `base` (stem end) and
    `tip` on its long axis."""
    triangles: np.ndarray                        # (T, 3, 2) pixel (x, y), one winding throughout
    base: tuple[float, float]
    tip: tuple[float, float]
    size: tuple[int, int]                        # atlas (width, height) in pixels

    def leaf_xz(self, xy: np.ndarray) -> np.ndarray:
        """Pixel points → the leaf's plane: stem at the origin, tip at (0, 1), aspect kept."""
        b, t = np.array(self.base), np.array(self.tip)
        axis = t - b
        length = float(np.hypot(*axis))
        along = axis / length
        across = np.array([-along[1], along[0]])
        d = np.asarray(xy, float) - b
        return np.stack([d @ across, d @ along], -1) / length

    def uv(self, xy: np.ndarray) -> np.ndarray:
        """Pixel points → atlas UV (v up)."""
        w, h = self.size
        xy = np.asarray(xy, float)
        return np.stack([xy[..., 0] / w, 1 - xy[..., 1] / h], -1)


def trace_pieces(mask: np.ndarray, atlas: LeafAtlas) -> list[Piece]:
    """Each piece of an atlas mask as solid triangles that follow its outline, holes kept:
    the gaps between a spray's needles stay open where they are wider than `tol_px`.

    A closing (dilate, then erode, by `close_px`) first fills narrow gaps: each gap left
    open costs a hole's worth of triangles. An opening (erode, then dilate, by `open_px`)
    then cuts thin strips off the pieces: atlases often overlap leaves with petiole and twig
    strips that would join them. Pieces are 4-connected; specks, huge regions and pieces
    touching the atlas's edge (bark strips, padding) are skipped. Outline: the piece's pixel
    runs, unioned, simplified by `tol_px`, then a constrained Delaunay triangulation.
    Frame: `upright` pieces stand on the middle of their bottom row; others on their long
    (principal) axis, stem at the narrower end (a Y-shaped spray's long axis is a diagonal,
    so sprays are upright). Order: by first pixel, top-left first. Pieces holding an
    `atlas.exclude` point are left out; a point that names no traced piece is an error (the
    atlas or the tracing changed under the list)."""
    import shapely
    from shapely.geometry import box
    from shapely.ops import unary_union

    m = np.asarray(mask, bool)
    h, w = m.shape
    if atlas.close_px:
        c = m.copy()
        for _ in range(atlas.close_px):
            c = c | _shift_all(c, np.logical_or)
        for _ in range(atlas.close_px):
            c = c & _shift_all(c, np.logical_and)
        m = m | c
    if atlas.open_px:
        e = m.copy()
        for _ in range(atlas.open_px):
            e = e & _shift_all(e, np.logical_and)
        for _ in range(atlas.open_px):
            e = e | _shift_all(e, np.logical_or)
        m = m & e
    label, n = _label(m)
    excluded = {}                                             # label -> Exclude
    for e in atlas.exclude:
        x, y = e.at
        if not (0 <= x < w and 0 <= y < h) or not label[y, x]:
            raise ValueError(f"exclude {e.at} ({e.reason}) is not on a piece of {atlas.alpha}")
        excluded[int(label[y, x])] = e
    pieces, used = [], set()
    for k in range(1, n + 1):
        piece = label == k
        count = int(piece.sum())
        ys, xs = np.nonzero(piece)
        if not atlas.min_frac * h * w <= count <= atlas.max_frac * h * w:
            continue
        if ys.min() == 0 or xs.min() == 0 or ys.max() == h - 1 or xs.max() == w - 1:
            continue
        if k in excluded:
            used.add(k)
            continue
        boxes = []
        for y in np.unique(ys):
            row = np.nonzero(piece[y])[0]
            breaks = np.nonzero(np.diff(row) > 1)[0]
            boxes += [box(row[a], y, row[b] + 1, y + 1) for a, b in zip(np.r_[0, breaks + 1], np.r_[breaks, len(row) - 1])]
        # Collinear run corners go first, so the ring starts on a true corner (Douglas-Peucker
        # keeps its start point and would otherwise cut the real corner next to it).
        outline = unary_union(boxes).simplify(0).simplify(atlas.tol_px, preserve_topology=True)
        if outline.geom_type != "Polygon":                 # simplification split it: keep the main part
            outline = max(outline.geoms, key=lambda g: g.area)
        tris = np.array([t.exterior.coords[:3] for t in shapely.constrained_delaunay_triangles(outline).geoms
                         if t.area > 0])
        if not len(tris):
            continue
        cross = ((tris[:, 1, 0] - tris[:, 0, 0]) * (tris[:, 2, 1] - tris[:, 0, 1])
                 - (tris[:, 1, 1] - tris[:, 0, 1]) * (tris[:, 2, 0] - tris[:, 0, 0]))
        tris[cross < 0] = tris[cross < 0][:, ::-1]           # one winding throughout
        corners = tris.reshape(-1, 2)
        if atlas.upright:
            stem_x = float(np.nonzero(piece[ys.max()])[0].mean() + 0.5)
            base, tip = (stem_x, float(corners[:, 1].max())), (stem_x, float(corners[:, 1].min()))
        else:
            pts = np.stack([xs + 0.5, ys + 0.5], -1)
            centre = pts.mean(0)
            axis = np.linalg.svd(pts - centre, full_matrices=False)[2][0]
            along = (pts - centre) @ axis
            end = 0.2 * (along.max() - along.min())
            if (along < along.min() + end).sum() > (along > along.max() - end).sum():   # the stem is the narrower end
                axis = -axis
            ends = (corners - centre) @ axis                  # the outline's extent: the shape spans 0..1
            base, tip = tuple(centre + ends.min() * axis), tuple(centre + ends.max() * axis)
        pieces.append(Piece(tris, base, tip, (w, h)))
    if unused := [excluded[k].at for k in excluded if k not in used]:
        raise ValueError(f"exclude {unused} name pieces {atlas.alpha} doesn't trace (specks, too big or on its edge)")
    return pieces


def atlas_mean(colour: np.ndarray, mask: np.ndarray, atlas: LeafAtlas) -> RGB:
    """Mean linear RGB of the atlas's kept pieces: the alpha mask's pixels (not the closed or
    opened outline) in the pieces trace_pieces keeps. `colour`: sRGB, 0..255, (h, w, 3) at the
    alpha map's resolution."""
    m = np.asarray(mask, bool)
    label, _ = _label(m)
    keep = np.zeros(m.shape, bool)
    for p in trace_pieces(m, atlas):
        corners = p.triangles.reshape(-1, 2)
        x0, y0 = np.floor(corners.min(0)).astype(int)
        x1, y1 = np.ceil(corners.max(0)).astype(int)
        inside = label[y0:y1, x0:x1]
        ks, n = np.unique(inside[inside > 0], return_counts=True)
        keep |= label == ks[n.argmax()]                      # the label that fills the piece's box
    c = np.asarray(colour, float)[keep & m] / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return tuple(round(float(v), 4) for v in lin.mean(0))


def _shift_all(m: np.ndarray, op) -> np.ndarray:
    """`op` of a mask's four neighbours (outside the image counts as empty)."""
    p = np.pad(m, 1)
    return op(op(p[:-2, 1:-1], p[2:, 1:-1]), op(p[1:-1, :-2], p[1:-1, 2:]))


def _label(m: np.ndarray) -> tuple[np.ndarray, int]:
    """4-connected pieces, numbered from 1 in order of their first pixel (row-major)."""
    h, w = m.shape
    label = np.zeros((h, w), np.int32)
    n = 0
    for y0, x0 in zip(*np.nonzero(m)):
        if label[y0, x0]:
            continue
        n += 1
        label[y0, x0] = n
        todo = [(y0, x0)]
        while todo:
            y, x = todo.pop()
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < h and 0 <= xx < w and m[yy, xx] and not label[yy, xx]:
                    label[yy, xx] = n
                    todo.append((yy, xx))
    return label, n


# Real leaf reflectance (linear luminance Y): USGS Spectral Library 7 (splib07a, Kokaly et al.
# 2017, doi:10.5066/F7RR1WDJ), lab spectra integrated under D65 with the CIE 1931 2-degree
# observer into linear sRGB (colour-science 0.4.7; Dec 6).
# - Oak: Oak-Leaf-1, a fresh, dark green, sunlit leaf on an absorbing bench: Y 0.139.
# - Spruce: Engelmann spruce needles ES-Needls-1 (stacked): Y 0.095. Blue spruce DW92-5 is
#   the same (0.096).
# - Azalea: MY ESTIMATE, the median of five single green broadleaf leaves (Oak-Leaf-1, Aspen-1
#   green-top, Aspen Leaf-A, Maple DW92-1, Walnut sun leaf: Y 0.064-0.139): 0.095. No
#   Rhododendron spectrum is in the library; its Ericaceae relative Manzanita (ARVI-7 leaves,
#   Y 0.205) has grey-green waxy leaves, unlike an azalea's.
# Known bias: these are total reflectance, so they include the surface sheen the renderer adds
# again as specular; the diffuse share is lower by an amount these spectra can't pin (blue floor
# 0.03-0.10), so leaves may read ~20-30% bright. docs/IDEAS.md: diffuse/specular-separated data.
# Open-grown height / trunk diameter at 1.3 m (Dec 7, rules of thumb, not yet fitted to the USDA
# Urban Tree Database's per-species equations, McPherson et al. 2016, RDS-2016-0005): a 20 m
# street oak has a trunk of about 0.5-0.8 m; a 15 m spruce about 0.25-0.4 m. Before this the
# library's oaks were 18-23 and its spruces ~20, trunks 1.2-4x too thick.
HEIGHT_DBH_OAK = (25.0, 45.0)
HEIGHT_DBH_SPRUCE = (40.0, 75.0)
DBH_HEIGHT = 1.3           # metres: breast height (US forestry uses 1.37 m; 1.3 elsewhere)

LEAF_OAK = 0.139
LEAF_SPRUCE = 0.095
LEAF_BROADLEAF = 0.095

SPECIES: dict[str, Species] = {s.name: s for s in (
    # Look tuned with Sam (Dec 5): a third twig level carries the leaves, 3-8 per twig node,
    # so the crown is dense and clumpy. Leaves: tree_small_02's single leaves (~8 tris each),
    # cut free of the petiole strips its atlas overlaps them with (open_px).
    Species("Oak", "broadleaf", 6, (0.28, 0.22, 0.17), (0.16, 0.32, 0.09), 0.03,
            {"trunk": {"trunk_length": Range(8.0, 13.0), "rad": Range(0.33, 0.42)},     # height/DBH 27-45 (rad 0.4-0.6 gave 18-23)
             "branch1": {"num_lat": Range(7, 11), "lat_angle": Range(45.0, 70.0), "lat_length": Range(0.6, 0.9)},
             "branch2": {"num_lat": Range(8, 12), "lat_angle": Range(40.0, 60.0), "lat_length": Range(0.45, 0.65)},
             "twig": {"num_lat": Range(10, 14), "branches_per_node": Range(2, 4),
                      "lat_angle": Range(35.0, 55.0), "lat_length": Range(0.25, 0.35)},
             "leaves": {"lat_length": Range(0.26, 0.34), "lat_length_rand": 0.35, "branches_per_node": 5,
                        "lat_branches_rand": 1, "lat_branches_min": 3, "lat_branches_max": 8}},
            leaf_on="twig",
            leaf_atlas=LeafAtlas("tree_small_02_leaves_diff_1k.jpg", "tree_small_02_leaves_alpha_1k.png",
                                 open_px=12, tol_px=6.0, mean=(0.1339, 0.1774, 0.0425)),
            bark_texture="bark_brown_02_diff_1k.jpg",
            density={"A": Density(1.6, 1.0, 0.48)},                  # measured Dec 6
            leaf_albedo=LEAF_OAK, height_dbh=HEIGHT_DBH_OAK),
    # Needle sprays from fir_tree_01 (~100 tris each, gaps between needles kept as holes;
    # closing 4 px fills the finest ones: 775 -> ~100 tris a spray).
    # Shape against a Norway / blue spruce (Dec 6): whorls of 5 (Radial pattern), branches
    # 75-85 deg from the trunk at every height (angle ramp off; Labs' Branching Angle isn't
    # measured from the trunk: 160 gives ~80 deg), length tapering 1 -> 0.05 up the trunk
    # after a short bare base, so the crown is a cone ~0.45x as wide as it is tall.
    Species("Spruce", "conifer", 3, (0.25, 0.19, 0.15), (0.10, 0.22, 0.10), 1.1,
            {"trunk": {"trunk_length": 14.0, "rad": 0.14},      # rad 0.35 gave height/DBH ~20
             "branch1": {"num_lat": 22, "lat_phy_pattern": 2, "branches_per_node": 5, "angle_ramp_toggle": 0,
                         "lat_angle": 160, "lat_length": 0.42,
                         "lat_length_ramp": Ramp(((0.0, 0.0), (0.08, 1.0), (1.0, 0.05)))},
             "branch2": {"lat_angle": 55, "lat_length": 0.5}},
            leaf_atlas=LeafAtlas("fir_tree_01_twig_diff_1k.jpg", "fir_tree_01_twig_alpha_1k.png",
                                 close_px=4, tol_px=4.0, min_frac=0.002, upright=True, mean=(0.0784, 0.1097, 0.0285)),
            bark_texture="pine_bark_diff_1k.jpg",
            density={"A": Density(4.0, 1.0, 0.75)},     # measured Dec 6: 184-188k leaf tris, 75.5-80.5% side
            leaf_albedo=LEAF_SPRUCE, height_dbh=HEIGHT_DBH_SPRUCE),
    Species("Azalea", "shrub", 3, (0.30, 0.24, 0.18), (0.13, 0.28, 0.08), 0.07,
            {"trunk": {"trunk_length": 1.4, "rad": 0.06},
             "branch1": {"num_lat": 6, "lat_angle": 40, "lat_length": 1.0, "branches_per_node": 4, "lat_branch_start": 0.0},
             "branch2": {"lat_angle": 50, "lat_length": 0.7}},
            # 4 of shrub_04's 10 leaves are dried (Dec 6): 62-100% of their pixels redder than
            # green, against 2-26% for the six green ones. Mean sRGB of each, as the reason.
            leaf_atlas=LeafAtlas("shrub_04_diff_1k.jpg", "shrub_04_alpha_1k.png", tol_px=4.0, upright=True,
                                 exclude=(Exclude((422, 292), "dried, orange: sRGB 0.74 0.51 0.39, 100% red > green"),
                                          Exclude((666, 479), "browning: sRGB 0.48 0.45 0.31, 62% red > green"),
                                          Exclude((495, 507), "dried, brown: sRGB 0.44 0.39 0.28, 88% red > green"),
                                          Exclude((102, 842), "dried, brown: sRGB 0.59 0.51 0.37, 100% red > green")),
                                 mean=(0.2172, 0.2352, 0.1026)),
            density={"A": Density(2.4, 1.0, 0.75)},                  # measured Dec 6 (2.4: green pieces only)
            leaf_albedo=LEAF_BROADLEAF),
)}


def file_name(species: str, variant: int) -> str:
    return f"{species}_v{variant}.usdc"


def scene_files(models) -> dict[str, str]:
    """The files a scene using these (species, variant) models needs, for
    scene_assets.record_assets: {scene path: path under the repo's assets/}. The library's
    layout is kept (models reference ./textures/<file>), so the copies resolve as they are."""
    lib = PurePosixPath(*LIBRARY_DIR.parts[1:])                 # trees, under assets/
    files = {}
    for species, variant in sorted(set(models)):
        s = SPECIES[species]
        for f in [file_name(species, variant)] + [f"{TEXTURES}/{t}" for t in
                                                  (s.bark_texture, s.leaf_atlas.colour if s.leaf_atlas else "") if t]:
            files[(PurePosixPath(LIBRARY_DIR.parts[0]) / lib / f).as_posix()] = (lib / f).as_posix()
    return files


@dataclass(frozen=True)
class Prototype:
    species: str
    variant: int
    file: str                                   # relative to the library folder
    height: float                               # metres, ground to crown top
    crown_diameter: float                       # metres, widest horizontal extent of the crown
    bark_tris: int
    leaf_tris: int
    seed: int                                   # Labs seed used to grow it
    crown_reach: float                          # metres: furthest point from the trunk axis (clearance)
    density: str = DENSITY_DEFAULT              # the species' Density preset it was grown with
    coverage_side: float = 0.0                  # share of the crown's side silhouette its leaves fill
    coverage_below: float = 0.0                 # the same, seen from below
    render_bounds: Box | None = None            # the full tree's box (RENDER's points), rounded out to BOUNDS_GRID
    proxy_bounds: Box | None = None             # the stand-in's box (LOWPOLY's points), likewise
    dbh: float = 0.0                            # metres: trunk diameter at DBH_HEIGHT (trunk_dbh), 0 = not measured


def write_manifest(folder: Path, prototypes: list[Prototype]) -> Path:
    path = Path(folder) / MANIFEST
    rows = sorted((asdict(p) for p in prototypes), key=lambda r: (r["species"], r["variant"]))
    path.write_text(json.dumps({"prototypes": rows}, indent=1) + "\n")
    return path


def load_manifest(folder: Path) -> list[Prototype]:
    data = json.loads((Path(folder) / MANIFEST).read_text())
    box = lambda b: None if b is None else tuple(tuple(float(x) for x in corner) for corner in b)
    return [Prototype(**{**r, "render_bounds": box(r.get("render_bounds")), "proxy_bounds": box(r.get("proxy_bounds"))})
            for r in data["prototypes"]]


def points_bounds(stage, root: str) -> Box:
    """Box of every mesh's points under `root` (the library's meshes carry no transforms of their
    own), rounded outward to BOUNDS_GRID. What instancers use for their extents instead of
    composing the models (surroundings: composing them per scene write was slow)."""
    from pxr import Usd, UsdGeom
    pts = np.concatenate([np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), dtype=np.float64)
                          for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.IsA(UsdGeom.Mesh)])
    lo = np.floor(pts.min(0) / BOUNDS_GRID) * BOUNDS_GRID
    hi = np.ceil(pts.max(0) / BOUNDS_GRID) * BOUNDS_GRID
    return tuple(round(float(x), 4) for x in lo), tuple(round(float(x), 4) for x in hi)


def file_bounds(file: Path) -> tuple[Box, Box] | None:
    """(render_bounds, proxy_bounds) of a library file; None if it lacks the render/proxy layout."""
    from pxr import Usd
    stage = Usd.Stage.Open(str(file))
    if not (stage.GetPrimAtPath(RENDER) and stage.GetPrimAtPath(LOWPOLY)):
        return None
    return points_bounds(stage, RENDER), points_bounds(stage, LOWPOLY)


def _tint_fallback(file: Path) -> RGB | None:
    """The leaf material's tint fallback (r, g, b) in a library file; None if it can't be read."""
    if not file.is_file() or file.stat().st_size == 0:
        return None
    from pxr import Usd, UsdShade
    stage = Usd.Stage.Open(str(file))
    reader = stage.GetPrimAtPath("/Tree/Looks/Leaf/Tint") if stage else None
    if not reader:
        return None
    value = UsdShade.Shader(reader).GetInput("fallback").Get()
    return None if value is None else tuple(float(x) for x in value)[:3]


def trunk_dbh(heights, radii, z: float = DBH_HEIGHT) -> float:
    """Trunk diameter at height z from the trunk's skeleton: its points' heights and the radius
    Labs sweeps the bark round (the trunk generator's second output). Exact, unlike fitting the
    bark mesh, where branches leaving the trunk and the reduction's sparse rings mislead a fit
    (Dec 7: 0.06-3.2 m for 0.6-0.8 m trunks). 0 if the trunk doesn't reach z."""
    h, r = np.asarray(heights, float), np.asarray(radii, float)
    order = np.argsort(h)
    h, r = h[order], r[order]
    if len(h) < 2 or not h[0] <= z <= h[-1]:
        return 0.0
    return 2.0 * float(np.interp(z, h, r))


def proxy_source(stage) -> str:
    """What a stand-in is built from: the builder version and a sha256 of the full tree's
    points (bark and leaves). Stored on LOWPOLY, so check_library sees a regrown tree whose
    stand-in wasn't rebuilt."""
    import hashlib
    from pxr import UsdGeom
    h = hashlib.sha256(str(PROXY_BUILDER).encode())
    for part in ("Bark", "Leaves"):
        pts = UsdGeom.Mesh(stage.GetPrimAtPath(f"{RENDER}/{part}")).GetPointsAttr().Get()
        h.update(np.asarray(pts, dtype=np.float32).tobytes())
    return h.hexdigest()


def check_purposes(file: Path) -> list[str]:
    """The file's render/proxy layout (module docstring): purposes, the stand-in's reference,
    its budget, that it was built from this tree, and that its box matches the tree's."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(file))
    render, proxy, low = (stage.GetPrimAtPath(p) for p in (RENDER, PROXY, LOWPOLY))
    if not (render and proxy and low):
        return [f"{file.name}: needs {RENDER}, {PROXY} and {LOWPOLY}: regrow, or rebuild stand-ins (--proxies)"]
    problems = []
    for prim, want in ((render, "render"), (proxy, "proxy"), (low, "default")):
        got = UsdGeom.Imageable(prim).ComputePurpose()
        if got != want:
            problems.append(f"{file.name}: {prim.GetPath()} purpose {got}, expected {want}")
    if UsdGeom.Imageable(render).GetProxyPrimRel().GetTargets() != [proxy.GetPath()]:
        problems.append(f"{file.name}: {RENDER} proxyPrim doesn't point to {PROXY}")
    meshes = [p for p in Usd.PrimRange(low) if p.IsA(UsdGeom.Mesh)]
    if not meshes or not all(UsdGeom.Mesh(m).GetExtentAttr().HasAuthoredValue() for m in meshes):
        problems.append(f"{file.name}: {LOWPOLY} meshes missing or without extents")
    tris = sum(n - 2 for m in meshes for n in UsdGeom.Mesh(m).GetFaceVertexCountsAttr().Get())
    if tris > PROXY_TRIS_MAX:
        problems.append(f"{file.name}: stand-in {tris} tris over budget {PROXY_TRIS_MAX}")
    if low.GetCustomDataByKey(PROXY_SOURCE) != proxy_source(stage):
        problems.append(f"{file.name}: stand-in built from another tree (or builder): rebuild stand-ins (--proxies)")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
    full, stand = (cache.ComputeWorldBound(p).ComputeAlignedRange() for p in (render, proxy))
    size = full.GetSize()
    for k, axis in enumerate("xyz"):
        off = max(abs(stand.GetMin()[k] - full.GetMin()[k]), abs(stand.GetMax()[k] - full.GetMax()[k]))
        if off > PROXY_BOUNDS:
            problems.append(f"{file.name}: stand-in box off by {off:.2f} m in {axis} (tree {size[k]:.2f} m)")
    return problems


def check_library(folder: Path, warnings: list[str] | None = None) -> list[str]:
    """Every species and variant present, files exist, sizes sane, within budget, the
    render/proxy layout right (check_purposes), and the leaf material's tint fallback is the
    species' leaf_scale (the files match the code)."""
    problems = []
    protos = {(p.species, p.variant): p for p in load_manifest(folder)}
    for s in SPECIES.values():
        for v in range(s.variants):
            p = protos.get((s.name, v))
            if p is None:
                problems.append(f"{s.name} v{v}: missing from the manifest")
                continue
            if not (Path(folder) / p.file).is_file():
                problems.append(f"{s.name} v{v}: {p.file} not found")
            if p.height <= 0 or p.crown_diameter <= 0:
                problems.append(f"{s.name} v{v}: bad size {p.height} x {p.crown_diameter}")
            if p.bark_tris > BARK_TRIS * 1.2:
                problems.append(f"{s.name} v{v}: bark {p.bark_tris} tris over budget {BARK_TRIS}")
            if p.leaf_tris > LEAF_TRIS_MAX:
                problems.append(f"{s.name} v{v}: leaves {p.leaf_tris} tris over budget {LEAF_TRIS_MAX}")
            if p.crown_reach < p.crown_diameter / 2 - 1e-3:
                problems.append(f"{s.name} v{v}: crown reach {p.crown_reach} under half its width")
            if (Path(folder) / p.file).is_file() and (Path(folder) / p.file).stat().st_size:
                problems.extend(check_purposes(Path(folder) / p.file))
                bounds = file_bounds(Path(folder) / p.file)
                if bounds is not None and (p.render_bounds, p.proxy_bounds) != bounds:
                    problems.append(f"{s.name} v{v}: recorded render/proxy bounds don't match {p.file}: rebuild stand-ins (--proxies)")
            fallback = _tint_fallback(Path(folder) / p.file)
            if fallback is not None and not np.allclose(fallback, leaf_scale(s), atol=1e-4):
                problems.append(f"{s.name} v{v}: leaf tint fallback {fallback} isn't leaf_scale {leaf_scale(s)}: regrow")
            if s.height_dbh:
                lo, hi = s.height_dbh
                if p.dbh <= 0:
                    problems.append(f"{s.name} v{v}: no trunk diameter recorded: regrow")
                elif not lo <= p.height / p.dbh <= hi:
                    problems.append(f"{s.name} v{v}: height/DBH {p.height / p.dbh:.0f} (DBH {p.dbh:.2f} m) "
                                    f"outside {lo:.0f}-{hi:.0f}")
            preset = s.density.get(p.density)
            if preset is None:
                problems.append(f"{s.name} v{v}: unknown density preset {p.density!r}")
            elif p.coverage_side < preset.min_coverage:
                note = (f"{s.name} v{v}: crown {p.coverage_side:.1%} covered, density {p.density} "
                        f"reached {preset.min_coverage:.0%}")
                if preset.min_coverage - p.coverage_side > COVERAGE_SLACK:
                    problems.append(note)
                elif warnings is not None:
                    warnings.append(note)
    return problems
