"""Cameras HDA edit (re-runnable): the Night Mode toggle on nbhd::cameras.

    hython scripts/edits/cameras_night_mode.py     (through tests/houdini_run.run_hython for a worktree)

Adds `camera_night_mode` (LayoutParams field, same name, so sops.params_from_node picks it up) after
`camera_fov`. Default and help come from params.py, so they can't drift. Only the export reads it
(plan.EXPORT_SETTINGS): the environment layer gets the cameras' night-mode exposure (night_usd).
Parameters only: no node inside the HDA is added or moved. Idempotent. Saves the HDA in this checkout.
"""
import dataclasses

import hou

from neighborhood.params import LayoutParams

HDA = "nbhd::cameras"
NAME, AFTER = "camera_night_mode", "camera_fov"


def main() -> None:
    f = next(f for f in dataclasses.fields(LayoutParams) if f.name == NAME)
    t = hou.ToggleParmTemplate(NAME, "Night Mode", default_value=bool(f.default), help=f.metadata["desc"])
    d = hou.node("/obj").createNode("geo").createNode(HDA).type().definition()
    g = d.parmTemplateGroup()
    if g.find(NAME) is not None:
        g.replace(NAME, t)
    else:
        g.insertAfter(AFTER, t)
    d.setParmTemplateGroup(g)
    n = hou.node("/obj").createNode("geo").createNode(HDA)
    assert n.parm(NAME).eval() == f.default, n.parm(NAME).eval()
    print(NAME, "default:", n.parm(NAME).eval(), "saved", d.libraryFilePath())


main()
