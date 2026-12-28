"""USD export HDA edit (re-runnable): the input-wiring check runs once, on the viewport branch.

    ../hython-<worktree>.sh scripts/edits/export_check_wiring.py

Each authoring Python LOP used to run export.check_inputs, which reads every export input, so
every LOP recooked on any setting change. The LOPs now read only their own SOP; this adds one
pass-through Python LOP `check_wiring` between `layers` and `preview_yup` (the viewport branch,
not the write path: write() runs the check itself), placed in free space (no existing node
moves). Idempotent: running it again changes nothing. Saves the HDA in this checkout.
"""
import hou

HDA = "nbhd::usd_export"
NAME = "check_wiring"
CODE = ("# A mis-wired input shows as an error here; the code lives in the tested package.\n"
        "from neighborhood_houdini import export\n"
        "export.cook_check_wiring_lop(hou.pwd())\n")


def main() -> None:
    n = hou.node("/obj").createNode("geo").createNode(HDA)
    n.allowEditingOfContents()
    stage = n.node("stage")
    layers, yup = stage.node("layers"), stage.node("preview_yup")
    check = stage.node(NAME)
    if check is None:
        check = stage.createNode("pythonscript", NAME)
        x = max(c.position()[0] for c in stage.children() if c != check) + 2.5
        check.setPosition(hou.Vector2(x, (layers.position()[1] + yup.position()[1]) / 2))
    check.parm("python").set(CODE)
    check.setInput(0, layers)
    yup.setInput(0, check)
    n.type().definition().updateFromNode(n)
    print("saved", n.type().definition().libraryFilePath())


main()
