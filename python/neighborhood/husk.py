"""Every Karma render (husk) runs through run_husk: the right environment, a hard timeout, and no
orphan can outlive its job.

Houdini 20.5.684's Karma livelocks mid-frame when husk inherits PXR_WORK_THREAD_LIMIT=1
(docs/HURDLES.md, Dec 7): render threads spin in TBB waiting on a nested lazy shader resolve
that no worker is left to run, at full CPU, forever. tests/conftest.py sets that limit for the
venv's own USD, and every husk a test started inherited it. Measured on one scene: 16-17 s
with it unset, killed at 150 s with it set, twice each. husk_env() drops it: husk's threads are
set by its own --threads.

A hung husk also hung its caller, and when the caller was killed (a tool timeout, a stopped
test run) the husk was reparented to launchd and kept every core busy for hours. So any hang
that's left is bounded too:

run_husk starts husk under a small /bin/sh supervisor that leads its own process group and,
once a second, checks three things:
- husk finished: exit with husk's code;
- the deadline passed: kill the group, exit TIMED_OUT;
- the parent (the Python process that called run_husk) is gone, however it died, SIGKILL
  included: kill the group, exit ORPHANED.
macOS has no parent-death signal, so polling is the portable way. The caller also kills the
group itself if its own wait outlives the deadline, and on any exception (KeyboardInterrupt
included) while it waits.
"""
from __future__ import annotations

import os
import signal
import subprocess
import tempfile
from pathlib import Path

BIN = "/Applications/Houdini/Houdini20.5.684/Frameworks/Houdini.framework/Versions/Current/Resources/bin"
HUSK = f"{BIN}/husk"
# The Python process's USD thread limit (tests/conftest.py), and conftest's marker that it set it.
INHERITED_LIMITS = ("PXR_WORK_THREAD_LIMIT", "NBHD_TEST_SET_PXR_WORK_THREAD_LIMIT")
TIMED_OUT, ORPHANED = 124, 125      # the supervisor's exit codes (124 as coreutils `timeout`)
GRACE = 5                           # seconds between TERM and KILL

# $1 parent pid, $2 timeout (s), $3 grace (s); the rest is the command. Runs as the group leader.
_SUPERVISOR = r'''
parent=$1; limit=$2; grace=$3; shift 3
"$@" &
child=$!
end=$(( $(date +%s) + limit ))
stop() { kill -TERM -- -$$ 2>/dev/null; sleep "$grace"; kill -KILL "$child" 2>/dev/null; exit "$1"; }
trap '' TERM
while kill -0 "$child" 2>/dev/null; do
  kill -0 "$parent" 2>/dev/null || stop 125
  [ "$(date +%s)" -ge "$end" ] && stop 124
  sleep 1
done
wait "$child"
'''


class HuskTimeout(RuntimeError):
    """husk ran past its timeout and was killed."""


def husk_env() -> dict[str, str]:
    """This process's environment without a USD thread limit: husk sets its own threads, and a
    limit of 1 livelocks Karma."""
    return {k: v for k, v in os.environ.items() if k not in INHERITED_LIMITS}


def supervised(cmd: list[str], timeout: float, cwd: str | Path | None = None,
               capture: bool = True, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """Run `cmd` under the supervisor (any command: tests use a stand-in for husk). Raises
    HuskTimeout when it is killed at the deadline; otherwise returns its CompletedProcess. Output
    goes to files, never pipes, so a chatty render can't block on a full pipe; with `capture`,
    stdout and stderr are returned as text (the last TAIL lines of each), otherwise they pass
    through to this process's own."""
    limit = max(1, int(round(timeout)))
    with tempfile.TemporaryDirectory(prefix="husk-") as tmp:
        out_f = open(Path(tmp) / "out.log", "w+") if capture else None
        err_f = open(Path(tmp) / "err.log", "w+") if capture else None
        try:
            p = subprocess.Popen(["/bin/sh", "-c", _SUPERVISOR, "husk-supervisor", str(os.getpid()), str(limit), str(GRACE), *cmd],
                                 cwd=cwd, env=env, start_new_session=True, stdout=out_f, stderr=err_f)
            try:
                p.wait(timeout=limit + GRACE + 30)              # the supervisor's own deadline comes first
            except BaseException:
                _kill_group(p)
                raise
            out, err = (_tail(_read(f)) for f in (out_f, err_f))
        finally:
            for f in (out_f, err_f):
                if f:
                    f.close()
    if p.returncode == TIMED_OUT:
        raise HuskTimeout(f"{Path(cmd[0]).name} killed after {limit} s: {' '.join(cmd[1:])}\n{out}{err}")
    return subprocess.CompletedProcess(cmd, p.returncode, out if capture else None, err if capture else None)


def run_husk(args: list[str], timeout: float, cwd: str | Path | None = None, capture: bool = True,
             check: bool = False) -> subprocess.CompletedProcess:
    """husk `args` with a hard `timeout` (seconds) and its own process group, killed on timeout
    or when this process dies. `check`: raise CalledProcessError on a non-zero exit."""
    run = supervised([HUSK, *args], timeout, cwd, capture, husk_env())
    if check and run.returncode != 0:
        raise subprocess.CalledProcessError(run.returncode, run.args, run.stdout, run.stderr)
    return run


def _kill_group(p: subprocess.Popen) -> None:
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait()


TAIL = 200    # lines of husk's output kept for the caller and for HuskTimeout


def _read(f) -> str:
    if f is None:
        return ""
    f.flush()
    f.seek(0)
    return f.read()


def _tail(text: str | None, lines: int = TAIL) -> str:
    return "" if not text else "\n".join(text.splitlines()[-lines:]) + "\n"
