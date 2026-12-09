"""Trees as partly see-through occluders (crowns.py): calibrated to the measured leaf cover,
opaque trunks, scale-invariant, and folded into the cameras' coverage."""
import math

import numpy as np
import pytest

from neighborhood import crowns
from neighborhood.crowns import CAL_GRID, STEP, Trees, crown
from neighborhood.trees import LIBRARY, Tree, library

MODELS = [p for ps in library().values() for p in ps]


def _tree(p, xy=(0.0, 0.0), scale=1.0, yaw=0.0) -> Tree:
    return Tree("yard", "Broadleaf", xy, p.height * scale, p.crown_diameter * scale, "test",
                species=p.species, variant=p.variant, scale=scale, yaw_deg=yaw)


@pytest.mark.parametrize("p", MODELS, ids=lambda p: f"{p.species}_v{p.variant}")
def test_crown_reproduces_the_measured_leaf_cover(p):
    """Side rays across the leaves' silhouette, through the calibrated volume, block the share the
    leaf mesh was measured to fill (library.json coverage_side), and the trunk is a real section."""
    c = crown(LIBRARY / p.file, p.coverage_side, p.coverage_below)
    assert 0 < c.sigma_side < 50 and 0 < c.sigma_below < 50, (c.sigma_side, c.sigma_below)   # 50 = unreachable
    assert 0 <= c.base < c.height and c.radius.max() > 0 and c.trunk.area > 0
    from pxr import Usd
    leaves = crowns._mesh_points(Usd.Stage.Open(str(LIBRARY / p.file)), f"{crowns.RENDER}/Leaves")
    from shapely import contains_xy
    from shapely.geometry import MultiPoint
    hull = MultiPoint(leaves[:, [0, 2]]).convex_hull                         # the exact hull, not the outline shortcut
    x0, z0, x1, z1 = hull.bounds
    gx, gz = np.meshgrid(np.arange(x0, x1, CAL_GRID) + CAL_GRID / 2, np.arange(z0, z1, CAL_GRID) + CAL_GRID / 2)
    keep = contains_xy(hull, gx, gz)
    ys = np.arange(leaves[:, 1].min(), leaves[:, 1].max(), STEP) + STEP / 2
    pts = np.zeros((keep.sum(), len(ys), 3))
    pts[..., 0], pts[..., 2], pts[..., 1] = gx[keep][:, None], gz[keep][:, None], ys[None, :]
    opacity = np.mean(1 - np.exp(-c.sigma_side * c.inside(pts).sum(axis=1) * STEP))
    assert abs(opacity - p.coverage_side) < 0.05, (opacity, p.coverage_side)   # σ_side is the mean of the X and Y views


def test_trunk_blocks_crown_attenuates_open_air_passes():
    oak = next(p for p in MODELS if p.species == "Oak" and p.variant == 2)    # a single straight stem at the origin
    t = Trees([_tree(oak)])
    c = t.crowns[0]
    cam = (-25.0, 0.0, 2.6)
    low = c.base * 0.5
    got = t.transmittance(cam, np.array([
        [25.0, 0.0, 2.6 - (2.6 - low) * 2],     # passes the trunk at half the crown base: blocked
        [-25.0, 40.0, 0.0],                     # nowhere near the tree
        [25.0, 0.0, 2.6 + 2 * (c.height * 0.6 - 2.6)],   # through the middle of the crown
    ]))
    assert got[0] == 0.0 and got[1] == 1.0
    assert 0.0 < got[2] < 0.5, got[2]          # 10+ m of oak crown lets little through


def test_transmittance_is_scale_and_yaw_consistent():
    """A tree twice the size seen from twice as far (same angles) lets the same light through;
    turning the tree turns its crown with it."""
    oak = next(p for p in MODELS if p.species == "Oak" and p.variant == 1)
    cam, pts = np.array([-20.0, 3.0, 2.6]), np.array([[15.0, -2.0, 9.0], [18.0, 4.0, 6.0], [12.0, 1.0, 12.0]])
    one, two = Trees([_tree(oak)]), Trees([_tree(oak, scale=2.0)])
    a, b = one.transmittance(cam, pts), two.transmittance(2 * cam, 2 * pts)
    assert np.allclose(a, b, atol=0.03), (a, b)
    turned = Trees([_tree(oak, yaw=90.0)])
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])    # +90° about Z
    assert np.allclose(turned.transmittance(cam @ rot.T, pts @ rot.T), a, atol=0.03)


def test_cameras_count_trees_in_their_coverage():
    """Seed 7: some cameras lose view to trees, none gains, and the manifest says how much."""
    from conftest import stages
    from neighborhood.params import LayoutParams
    from neighborhood.scene import _cameras
    plan = stages(LayoutParams(seed=7), "cameras")
    loss = np.array([c.tree_loss for c in plan.cameras])
    assert (loss >= -1e-9).all() and (loss > 0.01).any()
    lossy = next(c for c in plan.cameras if c.tree_loss > 0.01)
    m = _cameras([lossy])[lossy.name]
    assert m["tree_loss_pct"] == round(100 * lossy.tree_loss, 1) and m["coverage_pct"] == round(100 * lossy.coverage, 1)


def test_calibration_follows_the_library():
    """Nothing is a checked-in constant: σ is re-solved from the model file and its measured cover,
    so a re-grown library (props-models' tree fix) recalibrates itself, and denser measured
    cover gives a denser crown."""
    p = next(p for p in MODELS if p.species == "Oak")
    thin, thick = (crown(LIBRARY / p.file, cov, p.coverage_below) for cov in (0.3, 0.6))
    assert thin.sigma_side < thick.sigma_side
    assert thin.radius is not None and np.array_equal(thin.radius, thick.radius)   # the shape comes from the leaves alone
