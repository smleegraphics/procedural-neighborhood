"""Yard tile heading, export HDA edit (re-runnable): yard meshes carry their tile frame.

    ../hython-<worktree>.sh scripts/edits/yards_tile_heading.py

nbhd::usd_export: import_yards brings in the yard SOP's `heading` prim attribute (yards.Zone.heading:
degrees from world X of the tile rows; a patio's run along its house wall), so usd_looks.dress_ground
can turn each mesh's st into it. No node is added or moved. Idempotent: running it again changes
nothing. Saves the HDA in this checkout.
"""
import hou

HDA = "nbhd::usd_export"


def main() -> None:
    n = hou.node("/obj").createNode("geo").createNode(HDA)
    n.allowEditingOfContents()
    imp = n.node("stage/import_yards")
    attribs = imp.parm("attribs").eval().split()
    print("import_yards attribs before:", " ".join(attribs))
    if "heading" not in attribs:
        attribs.append("heading")
    imp.parm("attribs").set(" ".join(attribs))
    n.type().definition().updateFromNode(n)
    print("import_yards attribs after:", imp.parm("attribs").eval(), "| saved", n.type().definition().libraryFilePath())


main()
