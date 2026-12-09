"""Presets HDA edit (re-runnable): NBHD Streets' Preset menu and Apply Preset button.

    ../hython-<worktree>.sh scripts/edits/streets_presets.py

Parameters only, at the top of nbhd::streets after the Detail and Viewport Trees controls: no node
inside the HDA is added or moved, and no other parameter's default changes. The menu lists
presets/*.json (neighborhood_houdini.presets.menu, so a new preset file shows up without editing
the HDA) and defaults to (none). Choosing one changes nothing until Apply Preset, which sets the
preset (seed included) on the whole chain and every other layout setting back to its HDA default
(neighborhood_houdini.presets.apply, the same function headless generate --preset uses).
Idempotent: an existing parameter is replaced in place. Saves the HDA in this checkout.
"""
import hou

MENU_SCRIPT = "from neighborhood_houdini import presets\nreturn presets.menu()"
APPLY = "from neighborhood_houdini import presets; presets.apply_from_node(kwargs['node'])"
AFTER = ("viewport_trees", "back_to_preview")     # the first that exists


def main() -> None:
    d = hou.node("/obj").createNode("geo").createNode("nbhd::streets").type().definition()
    g = d.parmTemplateGroup()
    menu = hou.StringParmTemplate("preset", "Preset", 1, default_value=("",),
                                  item_generator_script=MENU_SCRIPT,
                                  item_generator_script_language=hou.scriptLanguage.Python,
                                  menu_type=hou.menuType.Normal)
    menu.setHelp("Saved settings in presets/*.json: a kind of neighbourhood at a date and time, with the seed "
                 "it is shown with. Choose one, then press Apply Preset.")
    menu.setJoinWithNext(True)
    button = hou.ButtonParmTemplate("apply_preset", "Apply Preset", script_callback=APPLY,
                                    script_callback_language=hou.scriptLanguage.Python)
    button.setHelp("Set the chosen preset (and its seed) on every NBHD HDA and every other layout setting back "
                   "to its default. The same as generate --preset.")
    if g.find("preset") is not None:
        g.replace("preset", menu)
        g.replace("apply_preset", button)
    else:
        anchor = next((g.find(a) for a in AFTER if g.find(a) is not None), None)
        if anchor is None:
            raise SystemExit(f"nbhd::streets has none of {AFTER} to put the Preset menu after")
        g.insertAfter(anchor, menu)
        g.insertAfter(g.find("preset"), button)
    d.setParmTemplateGroup(g)
    print("saved", d.libraryFilePath(), [t.name() for t in d.parmTemplateGroup().entries()][:8])


main()
