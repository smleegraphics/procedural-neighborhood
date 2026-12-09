"""Streets v1 HDA edit (re-runnable): curb returns join the road surface.

    ../hython-<worktree>.sh scripts/edits/streets_curb_returns.py

Adds one blast `returns_only` inside nbhd::streets, in free space (no existing node moves):
plan → returns_only → surface (merge). It keeps the prims in group `returns`: the rounded
inside corners at junctions, already triangulated and facing up (sops.write_streets).
Idempotent: running it again changes nothing. Saves the HDA in this checkout.
"""
import hou

HDA = "nbhd::streets"


def main() -> None:
    n = hou.node("/obj").createNode("geo").createNode(HDA)
    n.allowEditingOfContents()
    plan, merge = n.node("plan"), n.node("surface")
    b = n.node("returns_only")
    if b is None:
        b = n.createNode("blast", "returns_only")
        x = max(c.position()[0] for c in n.children() if c != b) + 2.0
        b.setPosition(hou.Vector2(x, n.node("road_surface").position()[1]))
    b.parm("group").set("returns")
    b.parm("grouptype").set("prims")
    b.parm("negate").set(1)
    b.setComment("Curb returns: rounded inside corners at junctions (streets.curb_returns)")
    b.setInput(0, plan)
    if b not in merge.inputs():
        merge.setNextInput(b)
    n.type().definition().updateFromNode(n)
    print("saved", n.type().definition().libraryFilePath(), [i.name() for i in merge.inputs()])


main()
