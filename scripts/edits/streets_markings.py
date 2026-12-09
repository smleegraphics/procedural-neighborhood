"""Streets v1 HDA edit (re-runnable): painted road markings join the road surface output.

    ../hython-<worktree>.sh scripts/edits/streets_markings.py

Inside nbhd::streets, in free space (no existing node moves): a blast `markings_only` keeps the
plan's group `markings` (sops.write_streets: lines as triangles 5 mm up, with their own surface and
zone), and a merge `with_markings` joins them after road_tags, so road_tags' surface="road" never
overwrites the paint: road_tags → with_markings ← markings_only, with_markings → OUT_surface.
Idempotent: running it again changes nothing. Saves the HDA in this checkout.
"""
import hou


def main() -> None:
    n = hou.node("/obj").createNode("geo").createNode("nbhd::streets")
    n.allowEditingOfContents()
    plan, tags, out = n.node("plan"), n.node("road_tags"), n.node("OUT_surface")
    b = n.node("markings_only")
    if b is None:
        b = n.createNode("blast", "markings_only")
        x = max(c.position()[0] for c in n.children() if c != b) + 2.0
        b.setPosition(hou.Vector2(x, n.node("road_surface").position()[1]))
    b.parm("group").set("markings")
    b.parm("grouptype").set("prims")
    b.parm("negate").set(1)
    b.setComment("Painted lines on the arterial and collectors (streets.road_markings)")
    b.setInput(0, plan)
    m = n.node("with_markings")
    if m is None:
        m = n.createNode("merge", "with_markings")
        m.setPosition(hou.Vector2(b.position()[0], out.position()[1] + 0.9))
    m.setInput(0, tags)
    m.setInput(1, b)
    out.setInput(0, m)
    n.type().definition().updateFromNode(n)
    print("saved; OUT_surface <-", out.inputs()[0].name(), "<-", [i.name() for i in m.inputs()])


main()
