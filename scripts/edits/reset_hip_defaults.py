"""Put every nbhd HDA parameter in a hip back to its HDA default, except the listed overrides.

    ../hython-<worktree>.sh scripts/edits/reset_hip_defaults.py [hip] [--apply]

Lists what differs from the HDA defaults and isn't in houdini/hip_overrides.json (rules:
neighborhood_houdini.hip_defaults). With --apply it reverts those parameters and saves the hip;
spare parameters are reported, never deleted. Headless only: it refuses to run inside a
Houdini session, so it never touches Sam's open scene. Idempotent: a second --apply changes
nothing. Afterwards run check_layout (reverting parameters must move no node).
"""
import sys
from pathlib import Path

import hou

from neighborhood_houdini import hip_defaults as H

REPO = Path(__file__).resolve().parents[2]


def main(argv: list[str]) -> int:
    if hou.isUIAvailable():
        raise SystemExit("run this headless with hython, not inside a Houdini session")
    apply = "--apply" in argv
    hips = [a for a in argv if not a.startswith("--")]
    hip = Path(hips[0]) if hips else REPO / "houdini" / "neighborhood.hiplc"
    hou.hipFile.load(str(hip), suppress_save_prompt=True, ignore_load_warnings=True)
    overrides = H.load_overrides()
    bad, stale = H.unlisted(H.differences(H.nbhd_nodes()), overrides)
    for line in stale:
        print("stale override:", line)
    if not bad:
        print(f"{hip.name}: every nbhd parameter is at its HDA default or a listed override")
        return 0
    for d in bad:
        print(("reverting " if apply and d.kind != "spare" else "differs   ") + str(d))
    if apply:
        changed = sum(H.revert(d) for d in bad)
        if changed:
            hou.hipFile.save(str(hip))
        print(f"reverted {changed}, saved {hip}" if changed else "nothing reverted")
        if any(d.kind == "spare" for d in bad):
            print("spare parameters left in place: remove them by hand or list them as overrides")
    else:
        print("(dry run: add --apply to revert, or list intended values in houdini/hip_overrides.json)")
    return 0


sys.exit(main(sys.argv[1:]))
