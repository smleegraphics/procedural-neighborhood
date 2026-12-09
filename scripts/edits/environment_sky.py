"""Time of day v1 HDA edits (re-runnable): physical sky image and cloud cover.

    ../hython-<worktree>.sh scripts/edits/environment_sky.py

nbhd::environment: a `cloud_cover` parameter (0 clear … 1 overcast) after Local Time. Its
Python SOP reads every HDA parameter through `hda_parms`, so nothing else changes there.

nbhd::usd_export, stage network, in free space (no existing node moves):
- a Python LOP `sky_look` right after the Dome Light LOP `sky`: the dome's image, as a
  lat-long turned to Z-up, its asset record, and the haze colour over on surroundings' Hazed
  material (export.cook_sky_look_lop);
- `sky`'s colour no longer reads the removed `sky_color` attribute: it is white, the image
  carries the colour;
- `sun`'s angle reads the ENVIRONMENT SOP's `sun_angle` (wider under cloud: softer shadows).
Idempotent: running it again changes nothing. Saves both HDAs in this checkout.
"""
import hou

SKY_CODE = ("# The sky dome's image (lat-long EXR), its asset record and the haze colour; the code lives in the tested package.\n"
            "from neighborhood_houdini import export\n"
            "export.cook_sky_look_lop(hou.pwd())\n")
SUN_ANGLE_EXPR = 'detail("../../ENVIRONMENT", "sun_angle", 0)'


def environment() -> None:
    n = hou.node("/obj").createNode("geo").createNode("nbhd::environment")
    definition = n.type().definition()
    group = definition.parmTemplateGroup()
    if group.find("cloud_cover") is None:
        t = hou.FloatParmTemplate(
            "cloud_cover", "Cloud Cover", 1, default_value=(0.0,), min=0.0, max=1.0,
            min_is_strict=True, max_is_strict=True,
            help="Cloud cover, 0 clear … 1 overcast: dims the sun, greys the sky, softens shadows")
        group.insertAfter("hour", t)
        definition.setParmTemplateGroup(group)
    print("environment parms:", [t.name() for t in definition.parmTemplateGroup().entries()])


def export() -> None:
    n = hou.node("/obj").createNode("geo").createNode("nbhd::usd_export")
    n.allowEditingOfContents()
    stage = n.node("stage")
    sky, sun = stage.node("sky"), stage.node("sun")

    for parm in sky.parms():                     # colour: white, no longer from sky_color
        try:
            expr = parm.expression()
        except hou.OperationFailed:
            continue
        if "sky_color" in expr:
            parm.deleteAllKeyframes()
            parm.set(1.0)
    # The sky is seen, not only lit by: Karma (and Houdini's viewport) hide a dome light from the
    # camera unless karma:light:renderlightgeo is on (measured Dec 6: husk drew a black, alpha-0 sky).
    for parm in sky.parms():
        if "renderlightgeo" in parm.name():
            parm.set("set" if "_control" in parm.name() else 1)
    angle = sun.parm("xn__inputsangle_zta")
    angle.setExpression(SUN_ANGLE_EXPR, hou.exprLanguage.Hscript)

    tex = stage.node("sky_look")
    if tex is None:
        tex = stage.createNode("pythonscript", "sky_look")
        x = max(c.position()[0] for c in stage.children() if c != tex) + 2.5
        tex.setPosition(hou.Vector2(x, sky.position()[1] - 0.5))
    tex.parm("python").set(SKY_CODE)
    tex.setComment("The sky's lat-long image and the matching haze colour (sky.py)")
    for out in list(sky.outputConnections()):    # sky → sky_look → whatever read sky
        if out.outputNode() != tex:
            out.outputNode().setInput(out.inputIndex(), tex)
    tex.setInput(0, sky)
    n.type().definition().updateFromNode(n)
    print("sky_look <-", tex.inputs()[0].name(), "->", [o.name() for o in tex.outputs()],
          "| sun angle:", angle.expression())


environment()
export()
