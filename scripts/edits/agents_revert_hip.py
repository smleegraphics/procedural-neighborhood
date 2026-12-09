"""Revert the hip's pinned Loop Length on the cars_people node, so the scene uses the HDA
default (LayoutParams.loop_seconds, 120 s: the shortest real route through a map exit takes
~2 min). Idempotent.

    ../hython-v1-agents.sh scripts/edits/agents_revert_hip.py [--save]

The hip stores an explicit value for every HDA instance parameter, so a new HDA default never
reaches an existing scene (HURDLES: "The hip pins HDA parameter values"); the demo hip pinned
60 s. Moves no nodes. Run only on a worktree's hip, never the main folder's (Sam's live
Houdini). After merging, Sam reloads the hip in the live session before saving it, or the open
session writes the old value back.

Without --save it only reports what would change.
"""
import sys

import hou

HIP = "houdini/neighborhood.hiplc"
REVERT = ["loop_seconds"]

hou.hipFile.load(HIP, suppress_save_prompt=True, ignore_load_warnings=True)
nodes = sorted((n for n in hou.node("/obj").allSubChildren() if n.type().nameComponents()[2] == "cars_people"),
               key=lambda n: n.path())
before = {n.path(): tuple(n.position()) for n in hou.node("/obj").allSubChildren()}
changed = []
for node in nodes:
    for name in REVERT:
        parm = node.parm(name)
        if parm is None or parm.isAtDefault():
            continue
        changed.append((node.path(), name, parm.eval(), parm.parmTemplate().defaultValue()[0]))
        parm.revertToDefaults()
moved = [p for p, xy in before.items() if hou.node(p) and tuple(hou.node(p).position()) != xy]
assert not moved, f"moved: {moved}"
for row in changed:
    print("%-32s %-14s %8.2f -> %8.2f" % row)
print(f"{len(changed)} parameters reverted" if changed else "nothing to revert")
if changed and "--save" in sys.argv:
    hou.hipFile.save(HIP)
    print("saved", HIP)
