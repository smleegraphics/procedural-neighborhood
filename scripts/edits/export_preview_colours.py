"""USD export HDA edit (re-runnable): Preview's roads and blocks keep their colour.

    ../hython-<worktree>.sh scripts/edits/export_preview_colours.py

`import_roads` imports only the attributes it lists. Without Cd, Preview's road ribbons and
block fills (which have no materials: road_looks keys on `surface`, which proxies lack) drew
in the viewport's default grey, one flat colour. The full build's road SOP has no Cd, so adding
it changes nothing there. Idempotent; saves the HDA in this checkout; moves no node.
"""
import hou

HDA = "nbhd::usd_export"


def main() -> None:
    n = hou.node("/obj").createNode("geo").createNode(HDA)
    n.allowEditingOfContents()
    imp = n.node("stage/import_roads")
    attribs = imp.parm("attribs").evalAsString().split()
    if "Cd" not in attribs:
        attribs.insert(1, "Cd")
        imp.parm("attribs").set(" ".join(attribs))
    n.type().definition().updateFromNode(n)
    print("import_roads attribs:", imp.parm("attribs").evalAsString())
    print("saved", n.type().definition().libraryFilePath())


main()
