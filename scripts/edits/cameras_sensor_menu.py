"""Cameras v2 HDA edit (re-runnable): the Sensor preset menu on nbhd::cameras.

    ../hython-<worktree>.sh scripts/edits/cameras_sensor_menu.py

Adds `camera_sensor` (LayoutParams field, same name, so sops.params_from_node picks it up)
just before `camera_fov`. Menu items, labels, default and help come from sensors.py and
params.py, so they can't drift. Field Of View is greyed out for fixed-lens presets (it only
sets a varifocal lens). Parameters only: no node inside the HDA is added or moved.
Idempotent: an existing parameter is replaced in place. Saves the HDA in this checkout.
"""
import dataclasses

import hou

from neighborhood.params import LayoutParams
from neighborhood.sensors import DEFAULT, KEYS, SENSORS

HDA = "nbhd::cameras"
NAME, BEFORE = "camera_sensor", "camera_fov"


def template() -> hou.MenuParmTemplate:
    f = next(f for f in dataclasses.fields(LayoutParams) if f.name == NAME)
    t = hou.MenuParmTemplate(NAME, "Sensor", KEYS, tuple(SENSORS[k].label for k in KEYS),
                             default_value=KEYS.index(DEFAULT))
    t.setHelp(f.metadata["desc"])
    return t


def main() -> None:
    n = hou.node("/obj").createNode("geo").createNode(HDA)
    d = n.type().definition()
    g = d.parmTemplateGroup()
    if g.find(NAME) is not None:
        g.replace(NAME, template())
    else:
        g.insertBefore(BEFORE, template())
    # One braced group = all its tests must hold: disabled while the menu is on none of the varifocal presets.
    fov = g.find(BEFORE)
    fov.setConditional(hou.parmCondType.DisableWhen,
                       "{ " + " ".join(f"{NAME} != {k}" for k in KEYS if SENSORS[k].focal_length_mm is None) + " }")
    g.replace(BEFORE, fov)
    d.setParmTemplateGroup(g)
    n2 = hou.node("/obj").createNode("geo").createNode(HDA)
    assert n2.parm(NAME).evalAsString() == DEFAULT, n2.parm(NAME).evalAsString()
    print("menu:", n2.parm(NAME).menuItems(), "default:", n2.parm(NAME).evalAsString())
    print("fov disable when:", n2.parm(BEFORE).parmTemplate().conditionals())
    print("saved", d.libraryFilePath())


main()
