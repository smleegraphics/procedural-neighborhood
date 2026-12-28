"""NBHD Streets HDA edit (re-runnable): the Viewport trees menu (Light | Full), next to Detail.

    ../hython-<worktree>.sh scripts/edits/streets_viewport_trees.py

Viewport only: the menu sets the Scene Viewer's purpose display (neighborhood_houdini.viewport),
so Full draws the library trees' full models and Light their stand-ins; nothing in the scene
changes. Its callback and the HDA's OnLoaded script (re-applies the menu when the hip loads)
call viewport.apply_from_node. Parm interface and an event script only: no node inside the HDA
is added or moved. Idempotent. Saves the HDA in this checkout.
"""
import hou

from neighborhood_houdini.viewport import TREES_PARM

HDA = "nbhd::streets"
CALL = "from neighborhood_houdini import viewport; viewport.apply_from_node(kwargs['node'])"
ONLOADED = ("# Re-apply NBHD Streets' Viewport trees menu to the Scene Viewers (viewer state isn't saved\n"
            "# with the scene); the code lives in the tested package.\n" + CALL + "\n")


def main() -> None:
    n = hou.node("/obj").createNode("geo").createNode(HDA)
    d = n.type().definition()
    g = d.parmTemplateGroup()
    menu = hou.MenuParmTemplate(TREES_PARM, "Viewport Trees", ("light", "full"), ("Light", "Full"), default_value=0,
                                script_callback=CALL, script_callback_language=hou.scriptLanguage.Python)
    menu.setHelp("Which tree models the viewport draws, in Full Build: Light = each tree's low-poly stand-in "
                 "(fast), Full = the full trees Karma and Isaac render (slower). Viewport only: the exported "
                 "scene is the same either way. Sets the Scene Viewer's Display Options › Purpose (render / "
                 "proxy). Preview's trees are already low-poly and don't change.")
    if g.find(TREES_PARM) is not None:
        g.replace(TREES_PARM, menu)
    else:
        g.insertAfter(g.find("back_to_preview"), menu)
    d.setParmTemplateGroup(g)
    sections = d.sections()
    if "OnLoaded" in sections and sections["OnLoaded"].contents() != ONLOADED:
        raise SystemExit("NBHD Streets already has a different OnLoaded script: merge by hand")
    d.addSection("OnLoaded", ONLOADED)
    d.setExtraFileOption("OnLoaded/IsPython", True)
    print("saved", d.libraryFilePath(), [t.name() for t in d.parmTemplateGroup().entries()][:6])


main()
