"""Surroundings v1 HDA edit (re-runnable): nbhd::surroundings gets `surroundings_near`.

    ../hython-<worktree>.sh scripts/edits/surroundings_near.py

Ring trees are full library models up to this far past the map edge and low-detail proxies
behind (LayoutParams.surroundings_near; docs/PLAN.md §4.4). The parameter goes after
ring_tree_cover with the LayoutParams default and range; the Python SOP reads it by name
(sops.params_from_node). Idempotent: running it again changes nothing. Saves the HDA in this checkout.
"""
import dataclasses

import hou

from neighborhood.params import LayoutParams

NAME = "surroundings_near"
AFTER = "ring_tree_cover"


def main() -> None:
    field = {f.name: f for f in dataclasses.fields(LayoutParams)}[NAME]
    node = hou.node("/obj").createNode("geo").createNode("nbhd::surroundings")
    definition = node.type().definition()
    group = definition.parmTemplateGroup()
    template = hou.FloatParmTemplate(NAME, "Near Ring (Real Trees)", 1, default_value=(field.default,),
                                     min=field.metadata["min"], max=field.metadata["max"],
                                     min_is_strict=True, max_is_strict=True, help=field.metadata["desc"])
    if group.find(NAME) is None:
        group.insertAfter(AFTER, template)
    else:
        group.replace(NAME, template)
    definition.setParmTemplateGroup(group)
    print("saved:", [t.name() for t in definition.parmTemplateGroup().entries()])


main()
