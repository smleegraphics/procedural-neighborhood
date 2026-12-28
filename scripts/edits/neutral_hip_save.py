"""Re-save the demo hip from a neutral folder, so it holds no absolute home paths.

    .venv/bin/python scripts/edits/neutral_hip_save.py [path/to/houdini/neighborhood.hiplc]

Why: at every save Houdini writes $HIP, $HIPFILE, $JOB, $POSE and each HDA's library path into
the hip as absolute paths. Saved from the repo they name the user, and a saved HDA library
path that exists is loaded ahead of the package (measured: the old preview-mode worktree).
After this save those paths point at NEUTRAL, which is deleted, so the package always wins.
Without the package the HDAs can't run anyway (they import the repo's Python, which only the
package puts on the path), so setup.sh stays required.
scripts/package.py fails on a home path in a shipped hip; this is the fix.

How (close Houdini first: it refuses to run while the Houdini app is open):
1. Copy the hip's checkout (houdini/, python/, .deps/hython) to NEUTRAL (/tmp/neighborhood-generator).
2. Start hython with prefs and a package under NEUTRAL and JOB set there (HOME is left alone:
   Houdini's login licensing reads it). hou.allowEnvironmentToOverwriteVariable, called before the
   load, makes $JOB and $POSE take the session's values instead of those saved in the hip (Houdini
   help: hom/hou/allowEnvironmentToOverwriteVariable); measured: $JOB = NEUTRAL and $POSE =
   NEUTRAL/prefs/houdini20.5/poselib (from the prefs folder, not the POSE variable).
3. Load the hip, check every nbhd node's HDA comes from NEUTRAL/houdini/otls (the package),
   save, and check the saved file holds no home path.
4. Copy the saved hip back over the given one. Node parameters and positions are untouched.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

NEUTRAL = Path("/tmp/neighborhood-generator")
HYTHON = os.environ.get(
    "HYTHON", "/Applications/Houdini/Houdini20.5.684/Frameworks/Houdini.framework/Versions/Current/Resources/bin/hython")
HOME_PATH_RE = re.compile(rb"/Users/[^/\s\"']+|/home/[^/\s\"']+")   # as scripts/package.py
HOUDINI_APP_RE = r"/MacOS/(houdini|houdinifx|houdinicore|happrentice)( |$)"
INNER = "NBHD_NEUTRAL_HIP_INNER"


def outer(hip: Path) -> int:
    if subprocess.run(["pgrep", "-f", HOUDINI_APP_RE], capture_output=True).returncode == 0:
        raise SystemExit("Houdini is open: save and close it first (it would save its own paths back)")
    checkout = hip.resolve().parents[1]
    if NEUTRAL.exists():
        shutil.rmtree(NEUTRAL)
    shutil.copytree(checkout / "houdini", NEUTRAL / "houdini")
    shutil.copytree(checkout / "python", NEUTRAL / "python", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(checkout / ".deps" / "hython", NEUTRAL / ".deps" / "hython")
    packages = NEUTRAL / "prefs" / "packages"
    packages.mkdir(parents=True)
    template = (NEUTRAL / "houdini" / "neighborhood.json.in").read_text()
    (packages / "neighborhood.json").write_text(template.replace("@REPO@", str(NEUTRAL)))
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "NEIGHBORHOOD")}
    env.update({INNER: "1", "JOB": str(NEUTRAL),
                "HOUDINI_USER_PREF_DIR": str(NEUTRAL / "prefs" / "houdini__HVER__"),
                "HOUDINI_PACKAGE_DIR": str(packages)})
    neutral_hip = NEUTRAL / "houdini" / hip.name
    run = subprocess.run([HYTHON, str(Path(__file__).resolve()), str(neutral_hip)], env=env, cwd=NEUTRAL)
    if run.returncode:
        raise SystemExit(f"neutral save failed; {hip} not changed (work folder left in {NEUTRAL})")
    shutil.copyfile(neutral_hip, hip)
    shutil.rmtree(NEUTRAL)
    print(f"re-saved {hip} from {NEUTRAL}: no home paths")
    return 0


def inner(hip: Path) -> int:
    import hou
    for var in ("JOB", "POSE"):            # must come before the load (see the module docstring)
        hou.allowEnvironmentToOverwriteVariable(var, True)
    hou.hipFile.load(str(hip), suppress_save_prompt=True, ignore_load_warnings=True)
    otls = NEUTRAL / "houdini" / "otls"
    wrong = []
    for node in hou.node("/").allSubChildren():
        if node.type().nameComponents()[1] != "nbhd":
            continue
        d = node.type().definition()
        lib = d.libraryFilePath() if d else "no definition"
        if not Path(lib).resolve().is_relative_to(otls.resolve()):
            wrong.append(f"{node.path()}: {lib}")
    if wrong:
        print("nbhd nodes not defined by the checkout's otls/:\n  " + "\n  ".join(wrong), file=sys.stderr)
        return 1
    for var in ("JOB", "POSE"):
        print(f"${var} = {hou.text.expandString('$' + var)}")
    hou.hipFile.save(str(hip))
    hits = HOME_PATH_RE.findall(hip.read_bytes())
    if hits:
        print(f"{len(hits)} home path(s) still in the saved hip", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if os.environ.get(INNER):
        sys.exit(inner(Path(args[0])))
    default = Path(__file__).resolve().parents[2] / "houdini" / "neighborhood.hiplc"
    sys.exit(outer(Path(args[0]) if args else default))
