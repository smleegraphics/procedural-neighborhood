"""Through Houdini: where a road leaves the map, its exported mesh meets the map edge at the ring
extensions' height (grade.RING_ROAD_Z, the height grade.road_z rises to there), to 1 mm, at every exit.

Seed 8 (mainline) has the steepest exit measured on 30 plans: the arterial at 17.8 degrees. A level
sweep left one side of such an exit ~16 mm low (scripts/edits/streets_map_clip.py: road_heights).
"""
import numpy as np
import pytest
from pxr import Usd, UsdGeom

from neighborhood.params import LayoutParams
from neighborhood.plan import plan_stages
from neighborhood.streets import edge_ends
from neighborhood.grade import RING_ROAD_Z

from houdini_run import HAVE_HYTHON, run_hython

pytestmark = [pytest.mark.houdini, pytest.mark.skipif(not HAVE_HYTHON, reason="Houdini (hython) not installed")]

SEED = 8
ON_EDGE = 1e-3      # metres: a mesh point this close to the map edge lies on it
STEP = 1e-3         # metres: the largest height step allowed where the road meets an extension


def test_every_exit_meets_the_extensions_flush(tmp_path):
    run = run_hython(["-m", "neighborhood_houdini", "generate", "-o", str(tmp_path), "--seed", str(SEED)])
    assert run.returncode == 0, run.stdout + run.stderr
    net = plan_stages(LayoutParams(seed=SEED), ("net",))["net"]
    hx, hy = net.width / 2, net.depth / 2
    stage = Usd.Stage.Open(str(tmp_path / "scene.usda"))
    pts = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if prim.IsA(UsdGeom.Mesh) and "/Roads/" in path and "Extensions" not in path and "Marking" not in path:
            xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            pts += [tuple(xf.Transform(p)) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()]
    p = np.array(pts)
    assert len(p)
    for e in edge_ends(net):
        rd = net.roads[e.road]
        on_x = abs(abs(e.point[0]) - hx) < 1e-6
        near = (np.abs(p[:, 0] - e.point[0]) < ON_EDGE if on_x else np.abs(p[:, 1] - e.point[1]) < ON_EDGE)
        near &= (np.abs(p[:, 1] - e.point[1]) < rd.width if on_x else np.abs(p[:, 0] - e.point[0]) < rd.width)
        assert near.sum() >= 2, (e.road, e.end, "no road mesh on the map edge")
        step = np.abs(p[near, 2] - RING_ROAD_Z).max()
        assert step <= STEP, (e.road, e.end, f"{step * 1000:.1f} mm off the extensions' height")
