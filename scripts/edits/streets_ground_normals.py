"""Ground normal maps HDA edit (re-runnable): nbhd::streets gets the `ground_normals` toggle.

    ../hython-<worktree>.sh scripts/edits/streets_ground_normals.py

LayoutParams.ground_normals (on by default: Sam, Dec 7) makes the ground's MaterialX graphs read their
NormalGL maps (mtlx_looks.author_mtlx). It goes on NBHD Streets, the first HDA in the chain, because
the export dresses the roads from Streets' own output (ROADS) and the yards from Yard Layout's
(YARDS): only a setting made on Streets reaches both. A toggle, at the end of the Streets folder,
default on (the LayoutParams default; the demo hip keeps it: no hip override). The Python SOPs read it by name
(sops.params_from_node; a toggle reads as on/off). Idempotent: running it again changes nothing.
Saves the HDA in this checkout.
"""
import dataclasses

import hou

from neighborhood.params import LayoutParams

NAME = "ground_normals"
FOLDER = "streets"


def main() -> None:
    field = {f.name: f for f in dataclasses.fields(LayoutParams)}[NAME]
    node = hou.node("/obj").createNode("geo").createNode("nbhd::streets")
    definition = node.type().definition()
    group = definition.parmTemplateGroup()
    template = hou.ToggleParmTemplate(NAME, "Ground Normal Maps", default_value=bool(field.default),
                                      help=field.metadata["desc"])
    if group.find(NAME) is None:
        group.appendToFolder(group.find(FOLDER), template)
    else:
        group.replace(NAME, template)
    definition.setParmTemplateGroup(group)
    print("saved:", [t.name() for t in definition.parmTemplateGroup().find(FOLDER).parmTemplates()])


main()
