"""USD export HDA edit (re-runnable): the viewport preview gives the sun its own exposure.

    ../hython-<worktree>.sh scripts/edits/export_gl_sun.py

Houdini GL draws a distant light ~3x darker than its physical level, a dome light at it
(environment.GL_DISTANT_STOPS). The preview branch's one Light LOP `preview_exposure` set a
single exposure on both the sun and the sky, so the sun can't be corrected alone. This adds a
Light LOP `preview_sun_exposure` (edit, the sun only, exposure from the ENVIRONMENT SOP's
preview_sun_exposure) between `preview_yup` and `preview_exposure`, and narrows
`preview_exposure` to the sky. `preview_exposure` stays the end of the branch (Sam's display
node). The new node is placed in free space (no existing node moves). Viewport branch only:
export.write doesn't read it. Idempotent. Saves the HDA in this checkout.
"""
import hou

HDA = "nbhd::usd_export"
NAME = "preview_sun_exposure"
SUN, SKY = "/World/Environment/Sun", "/World/Environment/Sky"
EXPOSURE = "xn__inputsexposure_vya"            # the Light LOP's inputs:exposure parameter


def main() -> None:
    n = hou.node("/obj").createNode("geo").createNode(HDA)
    n.allowEditingOfContents()
    stage = n.node("stage")
    yup, sky = stage.node("preview_yup"), stage.node("preview_exposure")
    sun = stage.node(NAME)
    if sun is None:
        # An exact copy of the sky's edit (edit existing prims, only exposure set), then the sun's own.
        x = max(c.position()[0] for c in stage.children()) + 2.5
        sun = hou.copyNodesTo([sky], stage)[0]
        sun.setName(NAME)
        sun.setPosition(hou.Vector2(x, (yup.position()[1] + sky.position()[1]) / 2))
    sun.parm("primpattern").set(SUN)
    sun.parm(EXPOSURE).setExpression('detail("../../ENVIRONMENT", "preview_sun_exposure", 0)')
    sky.parm("primpattern").set(SKY)
    sun.setInput(0, yup)
    sky.setInput(0, sun)
    sky.setDisplayFlag(True)                   # the copy takes the display flag: give it back
    n.type().definition().updateFromNode(n)
    print("saved", n.type().definition().libraryFilePath())


main()
