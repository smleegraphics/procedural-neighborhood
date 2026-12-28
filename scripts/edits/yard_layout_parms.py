"""Yard Layout HDA edit (re-runnable): the yard and street-edge settings on nbhd::yard_layout.

    ../hython-<worktree>.sh scripts/edits/yard_layout_parms.py

Why: LayoutParams has had these yard settings since Yard Layout v1 (sidewalks, stone walls,
curbless lanes, patios, pools, props, paved share), but nbhd::yard_layout had no parameters, so
every scene, the demo hip, generate --set and the presets all got the defaults. Adding them under
the same names lets sops.params_from_node pick them up (the HDA's parameters are read by name);
label, default, range and help come from params.py so the two can't drift. With the defaults the
output is unchanged.
Parameters only: no node inside the HDA is added or moved. Idempotent: an existing parameter is
replaced in place with the current definition. Saves the HDA in this checkout.
"""
import dataclasses

import hou

from neighborhood.params import LayoutParams

HDA = "nbhd::yard_layout"
LABELS = {
    "sidewalk_share": "Sidewalk Share", "one_sided_sidewalk_share": "One-Sided Sidewalk Share",
    "stone_wall_share": "Stone Wall Share", "curbless_share": "Curbless Lane Share",
    "patio_share": "Patio Share", "pool_share": "Pool Share", "drive_lamp_share": "Drive Lamp Share",
    "hoop_share": "Hoop Share", "shed_share": "Shed Share", "play_set_share": "Play Set Share",
    "max_paved_share": "Max Paved Share",
}


def template(f: dataclasses.Field) -> hou.ParmTemplate:
    m = f.metadata
    t = hou.FloatParmTemplate(f.name, LABELS[f.name], 1, default_value=(f.default,), min=m["min"], max=m["max"],
                              min_is_strict=True, max_is_strict=True)
    t.setHelp(m["desc"])
    return t


def main() -> None:
    fields = {f.name: f for f in dataclasses.fields(LayoutParams)}
    d = hou.node("/obj").createNode("geo").createNode(HDA).type().definition()
    g = d.parmTemplateGroup()
    for name in LABELS:
        if g.find(name) is not None:
            g.replace(name, template(fields[name]))
        else:
            g.append(template(fields[name]))
    d.setParmTemplateGroup(g)
    n = hou.node("/obj").createNode("geo").createNode(HDA)
    print(HDA, {name: n.parm(name).eval() for name in LABELS}, "saved", d.libraryFilePath())


main()
