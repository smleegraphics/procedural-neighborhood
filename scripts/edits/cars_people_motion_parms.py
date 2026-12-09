"""Cars & People v1 HDA edit (re-runnable): the motion, car-mix and parking controls, and the
loop length's default (120 s: the shortest real route through a map exit takes 119-223 s).

    ../hython-<worktree>.sh scripts/edits/cars_people_motion_parms.py

Adds LayoutParams fields to nbhd::cars_people's interface (same names, so sops.params_from_node
picks them up; label, default and range come from params.py, so the two can't drift). Parameters
only: no node inside the HDA is added or moved. Idempotent: an existing parameter is replaced
in place with the current definition. Saves the HDA in this checkout.
"""
import dataclasses

import hou

from neighborhood.params import LayoutParams

HDA = "nbhd::cars_people"
# Existing parameters whose definition (default, help) follows params.py; replaced in place.
UPDATE = ["loop_seconds"]
# folder label -> fields, in order; None = top level, after loop_seconds
WANT = {
    None: ["sample_hz", "agent_physics"],
    "Cars": ["car_speed_scale", "car_mix_sedan", "car_mix_hatchback", "car_mix_suv", "car_mix_suv_large",
             "car_mix_minivan", "car_mix_pickup", "car_paint_neutral_share", "kerb_parking_share", "kerb_parked_share"],
    "People": ["walk_speed", "people_skinned"],
}
LABELS = {"loop_seconds": "Loop Length (s)", "sample_hz": "Motion Keys Per Second", "agent_physics": "Kinematic Bodies And Mass",
          "car_speed_scale": "Speed (share of limit)", "car_mix_sedan": "Mix: Sedans", "car_mix_hatchback": "Mix: Hatchbacks",
          "car_mix_suv": "Mix: Compact SUVs", "car_mix_suv_large": "Mix: Large SUVs", "car_mix_minivan": "Mix: Minivans",
          "car_mix_pickup": "Mix: Pickups", "car_paint_neutral_share": "Neutral Paint Share",
          "kerb_parking_share": "Streets With Kerb Parking", "kerb_parked_share": "Kerb Spaces Taken",
          "walk_speed": "Walking Pace (m/s)", "people_skinned": "Skinned (walk/idle)"}
TOGGLES = {"agent_physics", "people_skinned"}   # 0/1 fields shown as checkboxes


def template(f: dataclasses.Field) -> hou.ParmTemplate:
    m, label = f.metadata, LABELS[f.name]
    if f.name in TOGGLES:
        t = hou.ToggleParmTemplate(f.name, label, default_value=bool(f.default))
    elif isinstance(f.default, int):
        t = hou.IntParmTemplate(f.name, label, 1, default_value=(f.default,), min=m["min"], max=m["max"],
                                min_is_strict=True, max_is_strict=True)
    else:
        t = hou.FloatParmTemplate(f.name, label, 1, default_value=(f.default,), min=m["min"], max=m["max"],
                                  min_is_strict=True, max_is_strict=True)
    t.setHelp(m["desc"])
    return t


def main() -> None:
    fields = {f.name: f for f in dataclasses.fields(LayoutParams)}
    n = hou.node("/obj").createNode("geo").createNode(HDA)
    d = n.type().definition()
    g = d.parmTemplateGroup()
    for name in UPDATE:
        g.replace(name, template(fields[name]))
    for folder, names in WANT.items():
        after = "loop_seconds" if folder is None else None
        for name in names:
            t = template(fields[name])
            if g.find(name) is not None:
                g.replace(name, t)
            elif folder is None:
                g.insertAfter(after, t)
            else:
                f = next(x for x in g.entries() if x.type() == hou.parmTemplateType.Folder and x.label() == folder)
                g.appendToFolder(f, t)
            after = name
    d.setParmTemplateGroup(g)
    n2 = hou.node("/obj").createNode("geo").createNode(HDA)
    for name in sorted(TOGGLES):
        p = n2.parm(name)
        assert p.evalAsString() in ("1", "on"), (name, p.evalAsString())
    print("toggle evalAsString:", p.evalAsString(), "loop default:", n2.parm("loop_seconds").eval())
    print("saved", d.libraryFilePath())


main()
