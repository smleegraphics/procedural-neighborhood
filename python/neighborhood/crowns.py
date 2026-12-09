"""Trees as partly see-through occluders for the cameras' coverage rays (Cameras v2, PLAN §4.6).

A tree blocks a sight line in two ways:
- its trunk (and any low stems), opaque from the ground up to where the leaves begin;
- its crown, a volume a ray crosses with transmittance exp(-σ·L), L = the length of the ray
  inside the crown.

Both come from the library model the tree instances (tree_library), scaled and turned like
the instance (lean, ≤ 2°, is ignored):
- Crown volume: the leaves' outline as a radius per height band and per heading sector around
  the trunk (a robust high percentile of the leaf points' distance from the trunk axis).
- σ is calibrated per model so this volume reproduces the leaf cover measured on the real
  leaf mesh (tree_library.coverage: the share of the crown's silhouette the leaves fill, seen
  from the side and from below, recorded per model in library.json as coverage_side and
  coverage_below): the mean of 1 - exp(-σ·L) over that silhouette's cells equals the measured
  share. Rays steeper than 45° use the from-below σ.
- Trunk: the bark's cross-section between TRUNK_SAMPLE heights (the bark points there, each
  grown by TRUNK_GROW and merged), extruded from the ground to the crown's base. Library trunks
  aren't always one stem at the origin (Oak v0 forks low), so no single cylinder fits them.

Nothing is guessed per species: every number comes from the model files.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

BANDS = 16                 # crown height bands
SECTORS = 16               # heading sectors around the trunk
RADIUS_PCT = 99            # percentile of leaf distance from the axis taken as the crown's edge in a cell
TRUNK_SAMPLE = (0.8, 1.6)  # metres (model): heights where the trunk is sampled, above the root flare
TRUNK_GROW = 0.05          # metres (model): each bark point's radius when merging them into the cross-section
LEAF_BASE_PCT = 2          # percentile of leaf heights: where the crown starts (the trunk is opaque below)
STEP = 0.25                # metres along a ray between crown samples
CAL_GRID = 0.25            # metres: calibration raster (side and below views)
STEEP = math.radians(45)   # rays steeper than this use the from-below σ
RENDER = "/Tree/Render"


@dataclass(frozen=True)
class Crown:
    """One library model's occluder, in model metres (trunk base at the origin, +Z up)."""
    height: float
    base: float                         # where the leaves begin; the trunk is opaque below
    radius: np.ndarray                  # (BANDS, SECTORS) crown edge distance from the axis
    trunk: object                       # shapely geometry: the bark cross-section (model x, y)
    sigma_side: float                   # per metre
    sigma_below: float

    def inside(self, local: np.ndarray) -> np.ndarray:
        """Which model-space points (..., 3) lie in the crown volume."""
        z = local[..., 2]
        band = np.clip(((z - self.base) / (self.height - self.base) * BANDS).astype(int), 0, BANDS - 1)
        sector = (np.floor(np.arctan2(local[..., 1], local[..., 0]) / (2 * math.pi) * SECTORS).astype(int)) % SECTORS
        r = np.hypot(local[..., 0], local[..., 1])
        return (z >= self.base) & (z <= self.height) & (r <= self.radius[band, sector])


def _mesh_points(stage, path: str) -> np.ndarray:
    from pxr import UsdGeom
    return np.array(UsdGeom.Mesh(stage.GetPrimAtPath(path)).GetPointsAttr().Get(), dtype=float)


def crown(file: Path, coverage_side: float, coverage_below: float) -> Crown:
    """The occluder for one library file, derived from the file and its measured cover each time
    either changes (cached per process on the file's size and modification time, so a model
    re-grown while Houdini is open is re-read)."""
    st = Path(file).stat()
    return _crown(Path(file), st.st_size, st.st_mtime_ns, coverage_side, coverage_below)


@lru_cache(maxsize=None)
def _crown(file: Path, _size: int, _mtime: int, coverage_side: float, coverage_below: float) -> Crown:
    from pxr import Usd
    stage = Usd.Stage.Open(str(file))
    leaves, bark = _mesh_points(stage, f"{RENDER}/Leaves"), _mesh_points(stage, f"{RENDER}/Bark")
    height = float(leaves[:, 2].max())
    base = float(np.percentile(leaves[:, 2], LEAF_BASE_PCT))
    band = np.clip(((leaves[:, 2] - base) / (height - base) * BANDS).astype(int), 0, BANDS - 1)
    sector = (np.floor(np.arctan2(leaves[:, 1], leaves[:, 0]) / (2 * math.pi) * SECTORS).astype(int)) % SECTORS
    r = np.hypot(leaves[:, 0], leaves[:, 1])
    radius = _cell_percentile(band * SECTORS + sector, r, BANDS * SECTORS).reshape(BANDS, SECTORS)
    import shapely
    ring = bark[(bark[:, 2] >= TRUNK_SAMPLE[0]) & (bark[:, 2] <= TRUNK_SAMPLE[1]), :2]
    ring = np.unique(np.round(ring / TRUNK_GROW), axis=0) * TRUNK_GROW     # points closer than the growth merge anyway
    trunk = shapely.union_all(shapely.buffer(shapely.points(ring), TRUNK_GROW, quad_segs=2))
    shape = Crown(height, base, radius, trunk, 0.0, 0.0)
    side = (_sigma(shape, leaves, (0, 2), 1, coverage_side) + _sigma(shape, leaves, (1, 2), 0, coverage_side)) / 2
    below = _sigma(shape, leaves, (0, 1), 2, coverage_below)
    return Crown(height, base, radius, trunk, side, below)


def _sigma(shape: Crown, leaves: np.ndarray, axes: tuple[int, int], along: int, measured: float) -> float:
    """σ that makes the volume's mean opacity over the leaves' silhouette (as tree_library.coverage
    measures it: the convex hull of the projected leaves) equal the measured cover."""
    from shapely import contains_xy
    from shapely.geometry import MultiPoint
    hull = MultiPoint(_outline_points(leaves[:, list(axes)])).convex_hull
    x0, y0, x1, y1 = hull.bounds
    gx, gy = np.meshgrid(np.arange(x0, x1, CAL_GRID) + CAL_GRID / 2, np.arange(y0, y1, CAL_GRID) + CAL_GRID / 2)
    keep = contains_xy(hull, gx, gy)
    gx, gy = gx[keep], gy[keep]
    lo, hi = leaves[:, along].min(), leaves[:, along].max()
    ts = np.arange(lo, hi, STEP) + STEP / 2
    pts = np.zeros((len(gx), len(ts), 3))
    pts[..., axes[0]], pts[..., axes[1]], pts[..., along] = gx[:, None], gy[:, None], ts[None, :]
    chord = shape.inside(pts).sum(axis=1) * STEP
    if measured <= 0:
        return 0.0
    lo_s, hi_s = 0.0, 50.0
    for _ in range(60):                                   # mean(1 - exp(-σL)) rises with σ: bisect
        mid = (lo_s + hi_s) / 2
        if np.mean(1 - np.exp(-mid * chord)) < measured:
            lo_s = mid
        else:
            hi_s = mid
    return round((lo_s + hi_s) / 2, 5)


def _cell_percentile(cell: np.ndarray, value: np.ndarray, cells: int) -> np.ndarray:
    """Per cell, the RADIUS_PCT percentile of `value` (nearest rank; 0 for an empty cell)."""
    order = np.lexsort((value, cell))
    cell, value = cell[order], value[order]
    start = np.searchsorted(cell, np.arange(cells))
    count = np.bincount(cell, minlength=cells)
    rank = start + np.clip(np.ceil(RADIUS_PCT / 100 * count).astype(int) - 1, 0, None)
    return np.where(count > 0, value[np.minimum(rank, len(value) - 1)], 0.0)


def _outline_points(p2: np.ndarray) -> np.ndarray:
    """The few points that decide the convex hull of many: the extremes of each thin row (every
    hull vertex is a row's leftmost or rightmost point when rows are thinner than any gap)."""
    row = np.round(p2[:, 1] / (CAL_GRID / 5))
    x = p2[:, 0] - p2[:, 0].min()
    order = np.argsort(row * (x.max() + 1.0) + x, kind="stable")     # by row, then x within the row
    r = row[order]
    first = np.r_[True, r[1:] != r[:-1]]
    last = np.r_[r[1:] != r[:-1], True]
    return p2[order[first | last]]


class Trees:
    """The plan's trees as occluders: per tree, its library model's Crown, position, scale, yaw."""

    def __init__(self, trees, folder: Path | None = None):
        import shapely
        from shapely import affinity
        from .trees import LIBRARY, library
        folder = folder or LIBRARY
        models = {(p.species, p.variant): p for ps in library(folder).values() for p in ps}
        self.trees = [t for t in trees if (t.species, t.variant) in models]
        self.crowns = [crown(folder / models[(t.species, t.variant)].file,
                             models[(t.species, t.variant)].coverage_side,
                             models[(t.species, t.variant)].coverage_below) for t in self.trees]
        self.xy = np.array([t.position for t in self.trees], dtype=float).reshape(-1, 2)
        self.scale = np.array([t.scale for t in self.trees], dtype=float)
        # Each trunk's cross-section in the world, as the instance turns and scales it.
        self.trunks = [affinity.translate(affinity.rotate(affinity.scale(c.trunk, t.scale, t.scale, origin=(0, 0)),
                                                          t.yaw_deg, origin=(0, 0)), *t.position)
                       for c, t in zip(self.crowns, self.trees)]
        shapely.prepare(self.trunks)
        self.reach = np.array([max(c.radius.max() * t.scale,
                                   max(math.dist(t.position, q) for q in np.asarray(tr.envelope.exterior.coords)))
                               for c, t, tr in zip(self.crowns, self.trees, self.trunks)]).reshape(-1)

    def transmittance(self, origin, pts: np.ndarray) -> np.ndarray:
        """For each sight line origin → pts[i], the share of light that gets through every tree
        on it (0 = blocked by a trunk or a dense crown, 1 = no tree in the way)."""
        import shapely
        o = np.asarray(origin, dtype=float)
        out = np.ones(len(pts))
        if not len(pts) or not len(self.trees):
            return out
        lo, hi = np.minimum(pts[:, :2].min(axis=0), o[:2]), np.maximum(pts[:, :2].max(axis=0), o[:2])
        near = np.flatnonzero(((self.xy + self.reach[:, None]) >= lo).all(axis=1) & ((self.xy - self.reach[:, None]) <= hi).all(axis=1))
        d = pts - o
        d2 = d[:, :2]
        len2 = np.maximum((d2 ** 2).sum(axis=1), 1e-12)
        steep = np.arctan2(-d[:, 2], np.sqrt(len2)) > STEEP
        for i in near:
            c, s, t = self.crowns[i], self.scale[i], self.trees[i]
            # The part of each segment within the tree's reach (2D circle), as t0..t1 along it.
            w = o[:2] - self.xy[i]
            b = (w * d2).sum(axis=1)
            disc = b * b - len2 * ((w ** 2).sum() - self.reach[i] ** 2)
            hit = disc > 0
            if not hit.any():
                continue
            root = np.sqrt(np.where(hit, disc, 0.0))
            t0 = np.clip((-b - root) / len2, 0.0, 1.0)
            t1 = np.clip((-b + root) / len2, 0.0, 1.0)
            idx = np.flatnonzero(hit & (t1 > t0))
            if not len(idx):
                continue
            # Trunk: the part of the sight line below the crown's base crosses the bark's cross-section.
            top = c.base * s
            # The sight line is below `top` for t >= tz going down, t <= tz going up (z = o.z + t·d.z).
            dz = d[idx, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                tz = (top - o[2]) / dz
            below_from = np.where(dz < 0, tz, np.where(dz > 0, -np.inf, np.where(o[2] <= top, -np.inf, np.inf)))
            below_to = np.where(dz > 0, tz, np.inf)
            a, e = np.maximum(t0[idx], below_from), np.minimum(t1[idx], below_to)
            low = np.flatnonzero(a < e)
            if len(low):
                ends = np.stack([o[:2] + a[low, None] * d2[idx[low]], o[:2] + e[low, None] * d2[idx[low]]], axis=1)
                blocked = shapely.intersects(shapely.linestrings(ends), self.trunks[i])
                out[idx[low[blocked]]] = 0.0
            # Crown: sample the segment inside the reach every STEP metres, in model space.
            seg = (t1[idx] - t0[idx]) * np.sqrt(len2[idx] + d[idx, 2] ** 2)
            n = np.maximum(np.ceil(seg / STEP).astype(int), 1)
            k = int(n.max())
            frac = (np.arange(k)[None, :] + 0.5) / n[:, None]                      # (R, k)
            valid = np.arange(k)[None, :] < n[:, None]
            tt = t0[idx, None] + frac * (t1[idx] - t0[idx])[:, None]
            p = o + tt[..., None] * d[idx, None, :] - np.array([*self.xy[i], 0.0])
            yaw = math.radians(t.yaw_deg)
            cy, sy = math.cos(yaw), math.sin(yaw)
            local = np.stack([(cy * p[..., 0] + sy * p[..., 1]), (-sy * p[..., 0] + cy * p[..., 1]), p[..., 2]], axis=-1) / s
            length = (c.inside(local) & valid).sum(axis=1) * (seg / n)
            # A scaled instance scales its leaves too: the same cover over a chord s times longer, so σ / s.
            sigma = np.where(steep[idx], c.sigma_below, c.sigma_side) / s
            out[idx] *= np.exp(-sigma * length)
        return out
