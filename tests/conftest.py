"""Shared test set-up: per-seed cases that run in parallel, and Houdini tests kept on one worker.

Parallel runs (pytest-xdist): `pytest -n auto` (pytest.ini sets `--dist loadgroup`).
- Many-seed checks are one test per (road network, seed), so workers share them out evenly
  instead of one test looping over 20 seeds. Every case for the same settings carries the same
  xdist group, so one worker runs them back to back and can build that plan once (make_plan's memo
  on the settings, feat/cook-speed), whichever module the check lives in.
- Tests marked `houdini` all go to one group: hython runs one at a time (Indie licence, and
  each export is already a heavy job on this machine).
Every test writes only under its own `tmp_path`; nothing writes into the repo.
"""
import os
from types import SimpleNamespace

# USD in the venv runs single-threaded, set before anything imports pxr. usd-core 24.3 (it matches
# Houdini 20.5's USD) crashed inside its own worker threads in long serial runs of
# test_scene_usd: a detached Work_AsyncMoveDestroyHelper freeing a crate writer's packing map
# ("pointer being freed was not allocated") and TBB task-steal segfaults, while the main thread
# recomposed a stage in parallel after an edit (Dec 6: 5 crash reports). A loop of write_scene +
# check_scene in one process with default threads hung at iteration 37 (docs/HURDLES.md).
# hython is left alone: houdini_run.hython_env removes the variable again (TEST_SET_PXR_LIMIT).
TEST_SET_PXR_LIMIT = "NBHD_TEST_SET_PXR_WORK_THREAD_LIMIT"
if "PXR_WORK_THREAD_LIMIT" not in os.environ:
    os.environ["PXR_WORK_THREAD_LIMIT"] = "1"
    os.environ[TEST_SET_PXR_LIMIT] = "1"

import pytest  # noqa: E402

from neighborhood.params import ROAD_NETWORKS, LayoutParams  # noqa: E402
from neighborhood.plan import build_stages, plan_stages  # noqa: E402

HOUDINI_GROUP = "houdini"


def _view(params: LayoutParams, results: dict) -> SimpleNamespace:
    """Stage results as a plan-like view (plan.yards, plan.net, ...; traffic as households and agents)."""
    if "traffic" in results:
        results = {**results, "households": results["traffic"][0], "agents": results["traffic"][1]}
    return SimpleNamespace(params=params, **results)


def stages(params: LayoutParams, *names: str) -> SimpleNamespace:
    """Only the plan stages a test needs (and what they take), shared through the stage memo:
    a test of yards doesn't build trees, mobility or the surroundings. Read-only, like make_plan."""
    return _view(params, plan_stages(params, names))


def fresh_stages(params: LayoutParams, *names: str) -> SimpleNamespace:
    """The same stages built now, unshared: the other side of a determinism check."""
    return _view(params, build_stages(params, names))


def seed_cases(seeds, networks=ROAD_NETWORKS):
    """(road_network, seed) params, one per plan, grouped by plan for xdist."""
    return [pytest.param(network, seed, id=f"{network}-{seed}",
                         marks=pytest.mark.xdist_group(f"plan-{network}-{seed}"))
            for network in networks for seed in seeds]


def pytest_addoption(parser):
    parser.addoption("--sweep", action="store_true",
                     help="also run the many-seed sweeps (marker sweep): on demand, and before merging "
                          "changes to street, lot or mobility geometry (README.md, Tests)")


@pytest.hookimpl(tryfirst=True)   # before xdist reads xdist_group into the node id
def pytest_collection_modifyitems(config, items):
    skip = pytest.mark.skip(reason="many-seed sweep: run with --sweep")
    for item in items:
        if item.get_closest_marker("houdini"):
            item.add_marker(pytest.mark.xdist_group(HOUDINI_GROUP))
        if item.get_closest_marker("sweep") and not config.getoption("--sweep"):
            item.add_marker(skip)
