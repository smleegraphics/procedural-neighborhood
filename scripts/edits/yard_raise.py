"""Yard Layout v1 HDA edit (re-runnable): raise curbs and yard dressing.

    ../hython-<worktree>.sh scripts/edits/yard_raise.py

Adds one polyextrude `raise` inside nbhd::yard_layout, in free space (no existing node moves):
plan → raise → OUT_yards. It extrudes the prims in group `raised` (curbs, walls, fences, hedges,
mailboxes; sops.cook_yards) up by their `height` prim attribute and closes the bottom, so each
is a closed solid. Idempotent: running it again changes nothing. Saves the HDA in this checkout.
"""
import hou

HDA = "nbhd::yard_layout"


def main() -> None:
    n = hou.node("/obj").createNode("geo").createNode(HDA)
    n.allowEditingOfContents()
    plan, out = n.node("plan"), n.node("OUT_yards")
    r = n.node("raise")
    if r is None:
        r = n.createNode("polyextrude::2.0", "raise")
        x = max(c.position()[0] for c in n.children() if c != r) + 2.5
        r.setPosition(hou.Vector2(x, (plan.position()[1] + out.position()[1]) / 2))
    r.parm("group").set("raised")
    r.parm("dist").set(1.0)
    r.parm("outputback").set(1)
    r.parm("uselocalzscaleattrib").set(1)
    r.parm("localzscaleattrib").set("height")
    r.setComment("Curbs, walls, fences, hedges, mailboxes: flat outlines raised by their height attribute")
    r.setInput(0, plan)
    out.setInput(0, r)
    n.type().definition().updateFromNode(n)
    print("saved", n.type().definition().libraryFilePath())


main()
