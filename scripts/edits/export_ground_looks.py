"""Yard Layout v1 export HDA edit (re-runnable): materials, labels and colliders on the ground.

    ../hython-<worktree>.sh scripts/edits/export_ground_looks.py

Inside nbhd::usd_export's stage network, adds one Python LOP `ground_looks` in free space (no
existing node moves) between import_yards and dressing_layer; it calls
neighborhood_houdini.export.cook_dressing_lop (materials, SemanticsLabelsAPI labels, colliders:
neighborhood.usd_looks). Idempotent: running it again changes nothing. Saves the HDA in this checkout.
"""
import hou

HDA = "nbhd::usd_export"
CODE = ("# Materials, semantic labels and colliders on ground and dressing meshes; the code lives in the tested package.\n"
        "from neighborhood_houdini import export\n"
        "export.cook_dressing_lop(hou.pwd())\n")


def main() -> None:
    n = hou.node("/obj").createNode("geo").createNode(HDA)
    n.allowEditingOfContents()
    stage = n.node("stage")
    imp, layer = stage.node("import_yards"), stage.node("dressing_layer")
    looks = stage.node("ground_looks")
    if looks is None:
        looks = stage.createNode("pythonscript", "ground_looks")
        x = max(c.position()[0] for c in stage.children() if c != looks) + 2.5
        looks.setPosition(hou.Vector2(x, (imp.position()[1] + layer.position()[1]) / 2))
    looks.parm("python").set(CODE)
    looks.setInput(0, imp)
    layer.setInput(0, looks)
    n.type().definition().updateFromNode(n)
    print("saved", n.type().definition().libraryFilePath())


main()
