"""run_husk's supervisor: a stuck render dies at its timeout, and when its caller dies, however.

A `sleep` with a duration no other process uses stands in for a hung husk, so pgrep finds
exactly it. No Houdini needed.
"""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from neighborhood.husk import GRACE, HuskTimeout, supervised

PYTHON = Path(__file__).resolve().parents[1] / "python"


def _alive(marker: str) -> bool:
    return subprocess.run(["pgrep", "-f", marker], capture_output=True).returncode == 0


def _gone_within(marker: str, seconds: float) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if not _alive(marker):
            return True
        time.sleep(0.2)
    return False


def test_passes_the_exit_code_and_output_through():
    run = supervised(["/bin/sh", "-c", "echo rendered; echo warn >&2; exit 3"], timeout=30)
    assert (run.returncode, run.stdout.strip(), run.stderr.strip()) == (3, "rendered", "warn")


def test_a_stuck_render_is_killed_at_its_timeout():
    marker = "sleep 3601.25"
    t = time.time()
    with pytest.raises(HuskTimeout, match="killed after 2 s"):
        supervised(marker.split(), timeout=2)
    assert time.time() - t < 2 + GRACE + 3
    assert _gone_within(marker, 2)


def test_a_render_dies_with_its_caller_even_on_sigkill():
    marker = "sleep 3602.25"
    caller = subprocess.Popen([sys.executable, "-c",
                               "import sys; sys.path.insert(0, sys.argv[1]);"
                               "from neighborhood.husk import supervised;"
                               f"supervised({marker.split()!r}, timeout=600)", str(PYTHON)])
    end = time.time() + 10
    while not _alive(marker) and time.time() < end:
        time.sleep(0.2)
    assert _alive(marker), "the stand-in never started"
    os.kill(caller.pid, signal.SIGKILL)               # no handler, no atexit: only the supervisor can act
    caller.wait()
    assert _gone_within(marker, GRACE + 5)


def test_a_chatty_render_never_blocks_on_its_output():
    """Far more output than a pipe buffer (64 KB) holds: it finishes, and the tail comes back."""
    run = supervised(["/bin/sh", "-c", "i=0; while [ $i -lt 20000 ]; do echo progress line $i; i=$((i+1)); done; echo done"],
                     timeout=60)
    assert run.returncode == 0 and run.stdout.splitlines()[-1] == "done"


def test_husk_never_inherits_a_usd_thread_limit(monkeypatch):
    """PXR_WORK_THREAD_LIMIT=1 (conftest's, for the venv's USD) livelocks Karma; husk sets its own
    threads. The rest of the environment passes through."""
    from neighborhood.husk import husk_env
    monkeypatch.setenv("PXR_WORK_THREAD_LIMIT", "1")
    monkeypatch.setenv("NBHD_TEST_SET_PXR_WORK_THREAD_LIMIT", "1")
    monkeypatch.setenv("NBHD_PASS_THROUGH", "kept")
    run = supervised(["/bin/sh", "-c", 'echo "${PXR_WORK_THREAD_LIMIT-unset} ${NBHD_PASS_THROUGH-}"'],
                     timeout=30, env=husk_env())
    assert run.stdout.strip() == "unset kept"
