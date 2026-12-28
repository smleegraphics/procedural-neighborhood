"""Night HDA edits (re-runnable): `night_lights` on nbhd::environment, `night_pools` on nbhd::streets.

    hython scripts/edits/night_parms.py     (through tests/houdini_run.run_hython for a worktree)

- night_lights (LayoutParams; 0 … 1, default 1): how bright the town's faked lights are after dark
  (night.py). On Environment, after Cloud Cover: only environment.usda reads it, so changing it, like
  the time, rewrites only that file.
- night_pools (toggle, default from LayoutParams: on since Isaac's check, Dec 8): the ground
  graphs add the baked light pools. On Streets, as ground_normals, because the export dresses the roads
  from Streets' output (ROADS) and the yards from Yard Layout's (YARDS): only Streets reaches both.
The Python SOPs read both by name (sops.params_from_node). Idempotent. Saves both HDAs in this checkout.
"""
import dataclasses

import hou

from neighborhood.params import LayoutParams

FIELDS = {f.name: f for f in dataclasses.fields(LayoutParams)}


def environment() -> None:
    f = FIELDS["night_lights"]
    definition = hou.node("/obj").createNode("geo").createNode("nbhd::environment").type().definition()
    group = definition.parmTemplateGroup()
    t = hou.FloatParmTemplate("night_lights", "Night Lights", 1, default_value=(f.default,),
                              min=f.metadata["min"], max=f.metadata["max"], min_is_strict=True, max_is_strict=True,
                              help=f.metadata["desc"])
    if group.find("night_lights") is None:
        group.insertAfter("cloud_cover", t)
    else:
        group.replace("night_lights", t)
    definition.setParmTemplateGroup(group)
    print("environment parms:", [t.name() for t in definition.parmTemplateGroup().entries()])


def streets() -> None:
    f = FIELDS["night_pools"]
    definition = hou.node("/obj").createNode("geo").createNode("nbhd::streets").type().definition()
    group = definition.parmTemplateGroup()
    t = hou.ToggleParmTemplate("night_pools", "Night Light Pools", default_value=bool(f.default), help=f.metadata["desc"])
    if group.find("night_pools") is None:
        group.appendToFolder(group.find("streets"), t)
    else:
        group.replace("night_pools", t)
    definition.setParmTemplateGroup(group)
    print("streets:", [t.name() for t in definition.parmTemplateGroup().find("streets").parmTemplates()])


environment()
streets()
