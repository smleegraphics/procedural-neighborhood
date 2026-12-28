"""Run hython on the code of the checkout these tests live in.

Why: Sam's Houdini user prefs hold a package (packages/neighborhood.json, written by
scripts/setup.sh in the main folder) that sets NEIGHBORHOOD to the main folder and PREPENDS its
python/ and .deps/hython to PYTHONPATH. A plain hython started from a worktree therefore
imported main's package (and setting PYTHONPATH or NEIGHBORHOOD doesn't help: the package
overrides NEIGHBORHOOD and prepends ahead of PYTHONPATH; HDAs could even come from one folder
and Python from the other).

So every hython the tests start gets its own prefs folder (no user packages: neither Sam's
neighborhood package nor any other, e.g. an MCP server that autostarts) and a package folder
holding this checkout's package, made from houdini/neighborhood.json.in the same way setup.sh
makes Sam's. The first run checks that the neighborhood modules and the nbhd HDAs really load
from this checkout and stops the run if not.

One exception, an allowlist: packages that only add SideFX's own tools (SideFX Labs, which the
tree library is grown with) are copied in from the user's packages when the user has them
installed. They change no PYTHONPATH and no NEIGHBORHOOD, so they can't pull in another
checkout's code.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HYTHON = os.environ.get(
    "HYTHON", "/Applications/Houdini/Houdini20.5.684/Frameworks/Houdini.framework/Versions/Current/Resources/bin/hython")
HAVE_HYTHON = shutil.which(HYTHON) is not None
PREFS = REPO / ".hython-prefs"        # gitignored; Houdini keeps its caches here between runs
TEMPLATE = REPO / "houdini" / "neighborhood.json.in"
ALLOWED_PACKAGES = ("SideFXLabs*.json",)   # user packages the tests' hython also loads (see above)

PROBE = """
import hou, neighborhood, neighborhood_houdini
print("MODULE", neighborhood.__file__)
print("MODULE", neighborhood_houdini.__file__)
for f in sorted(hou.hda.loadedFiles()):
    if "/nbhd_" in f:
        print("HDA", f)
"""


def user_packages(env=os.environ, hython: str = HYTHON) -> Path | None:
    """The packages folder of the Houdini user prefs this hython would use without the tests'
    override: $HOUDINI_USER_PREF_DIR if set (a worker's private prefs), else the macOS default."""
    version = re.search(r"Houdini(\d+\.\d+)\.", hython)
    if not version:
        return None
    prefs = env.get("HOUDINI_USER_PREF_DIR")
    prefs = (Path(prefs.replace("__HVER__", version[1])) if prefs
             else Path.home() / "Library" / "Preferences" / "houdini" / version[1])
    return prefs / "packages"


def _write(target: Path, text: str) -> None:
    """Write atomically, and only on a change: xdist workers may race."""
    if not target.exists() or target.read_text() != text:
        tmp = target.with_name(f".{target.name}.{os.getpid()}")
        tmp.write_text(text)
        tmp.replace(target)


def _write_package() -> Path:
    """This checkout's package, and the allowlisted user packages, in PREFS/packages."""
    packages = PREFS / "packages"
    packages.mkdir(parents=True, exist_ok=True)
    _write(packages / "neighborhood.json", TEMPLATE.read_text().replace("@REPO@", str(REPO)))
    src = user_packages()
    allowed = {p.name: p for pattern in ALLOWED_PACKAGES for p in (src.glob(pattern) if src and src.is_dir() else [])}
    for stale in packages.glob("*.json"):
        if stale.name != "neighborhood.json" and stale.name not in allowed:
            stale.unlink(missing_ok=True)          # uninstalled since the last run
    for name, p in sorted(allowed.items()):
        _write(packages / name, p.read_text())
    return packages


def hython_env() -> dict[str, str]:
    env = dict(os.environ)
    if env.pop("NBHD_TEST_SET_PXR_WORK_THREAD_LIMIT", None):    # conftest's venv-only USD limit
        env.pop("PXR_WORK_THREAD_LIMIT", None)
    env["HOUDINI_USER_PREF_DIR"] = str(PREFS / "houdini__HVER__")   # Houdini fills in the version
    env["HOUDINI_PACKAGE_DIR"] = str(_write_package())
    return env


def loaded_elsewhere(probe_output: str, repo: Path = REPO) -> list[str] | None:
    """Modules and nbhd HDAs from PROBE's output that load from outside `repo`; None when the
    output shows no HDAs at all (the probe didn't get that far)."""
    lines = probe_output.splitlines()
    if not any(l.startswith("HDA ") for l in lines):
        return None
    loaded = [l.split(" ", 1)[1] for l in lines if l.startswith(("MODULE ", "HDA "))]
    return [f for f in loaded if not Path(f).resolve().is_relative_to(repo)]


@lru_cache(maxsize=None)
def _check_own_code() -> None:
    run = subprocess.run([HYTHON, "-c", PROBE], env=hython_env(), capture_output=True, text=True, timeout=300)
    foreign = loaded_elsewhere(run.stdout)
    if run.returncode != 0 or foreign is None or foreign:
        raise RuntimeError(
            f"hython isn't running this checkout's code ({REPO}). Loaded from elsewhere: {foreign or 'n/a'}\n"
            f"(HYTHON={HYTHON}. Missing .deps/hython? run scripts/setup.sh)\n{run.stdout}{run.stderr}")


def run_hython(args: list[str], timeout: float = 600, **kw) -> subprocess.CompletedProcess:
    """hython <args> on this checkout's code; output captured as text."""
    _check_own_code()
    return subprocess.run([HYTHON, *args], env=hython_env(), capture_output=True, text=True, timeout=timeout, **kw)
