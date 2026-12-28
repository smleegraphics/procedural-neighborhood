"""Streets HDA edit (re-runnable): nbhd::streets gets `exit_turnaround`.

    ../hython-<worktree>.sh scripts/edits/streets_exit_turnaround.py

How far past the map edge each road running off the map ends in its turning circle
(LayoutParams.exit_turnaround; docs/PLAN.md §4.4). It is a street setting because every reader
of the extensions works from the street network that carries it (StreetNetwork.exit_turnaround):
their pavement (layout layer), the off-map lanes (mobility) and the surroundings. The parameter
goes after bulb_radius with the LayoutParams default and range; the Python SOP reads it by name
(sops.params_from_node). Parameters only: no node is added or moved. Idempotent: running it
again changes nothing. Saves the HDA in this checkout.
"""
import dataclasses

import hou

from neighborhood.params import LayoutParams

NAME = "exit_turnaround"
AFTER = "bulb_radius"


def main() -> None:
    field = {f.name: f for f in dataclasses.fields(LayoutParams)}[NAME]
    node = hou.node("/obj").createNode("geo").createNode("nbhd::streets")
    definition = node.type().definition()
    group = definition.parmTemplateGroup()
    template = hou.FloatParmTemplate(NAME, "Exit Turnaround (m past edge)", 1, default_value=(field.default,),
                                     min=field.metadata["min"], max=field.metadata["max"],
                                     min_is_strict=True, max_is_strict=True, help=field.metadata["desc"])
    if group.find(AFTER) is None:
        raise SystemExit(f"nbhd::streets has no {AFTER} parameter to put {NAME} after")
    if group.find(NAME) is None:
        group.insertAfter(group.find(AFTER), template)
    else:
        group.replace(NAME, template)
    definition.setParmTemplateGroup(group)
    check = hou.node("/obj").createNode("geo").createNode("nbhd::streets").parm(NAME)
    print("saved; exit_turnaround default:", check.eval(), "file:", definition.libraryFilePath())


main()
