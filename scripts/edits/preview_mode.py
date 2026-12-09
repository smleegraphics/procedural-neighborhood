"""Preview mode HDA edit (re-runnable): NBHD Streets' Detail menu and Cook Full Build button,
and in each HDA a `preview` Python SOP plus a `detail` switch per output.

    ../hython-<worktree>.sh scripts/edits/preview_mode.py

- nbhd::streets gets `detail` (Full Build | Preview; default Full Build, so headless generate
  and the tests build the scene) and two buttons, Cook Full Build and Preview, that set it.
- Each HDA in PREVIEWED gets, in free space (no existing node moves):
  - `preview`: a Python SOP calling sops.cook_preview, fed by the HDA's first input, with the
    same `hda_parms` expression as the HDA's `plan` SOP (so its settings and recooks match);
  - per output node, a switch `detail_<output>`: input 0 = what fed the output (the full
    build), input 1 = `preview`. Streets reads its own menu (0 full, 1 preview); the others
    read the detail level their input carries (sops.DETAIL_ATTRIB). A switch cooks only the
    input it shows, so in Preview the full build doesn't cook.
HDAs left out (Lots, House Placement, Cameras, Environment) cook their full build in both modes:
it is cheap, and it passes the detail level on (sops._set_params).
Idempotent: running it again changes nothing. Saves the HDAs in this checkout.
"""
import hou

from neighborhood_houdini.sops import DETAIL_ATTRIB, HDA_PARMS

PREVIEWED = ["streets", "houses", "yard_layout", "trees", "cars_people", "surroundings"]
CODE = ("# Preview proxy (NBHD Streets' Detail = Preview); the full build is the `plan` branch.\n"
        "from neighborhood_houdini import sops\n"
        "sops.cook_preview(hou.pwd())\n")
STREETS_INDEX = 'ch("../detail")'
INPUT_INDEX = f'strcmp(details(opinputpath("..", 0), "{DETAIL_ATTRIB}"), "preview") == 0'


def streets_parms(hda: hou.HDADefinition) -> None:
    g = hda.parmTemplateGroup()
    menu = hou.MenuParmTemplate("detail", "Detail", ("full", "preview"), ("Full Build", "Preview"), default_value=0)
    menu.setHelp("Preview draws layout proxies (road ribbons, block outlines, house boxes, tree stand-ins that are not the final "
                 "placement; no yards, "
                 "cars or surroundings) from the cheap plan stages, so seed and setting changes show fast. "
                 "Full Build cooks the scene the export writes. Write USD refuses a preview.")
    full = hou.ButtonParmTemplate("cook_full", "Cook Full Build",
                                  script_callback="kwargs['node'].parm('detail').set('full')",
                                  script_callback_language=hou.scriptLanguage.Python)
    full.setHelp("Switch to Full Build: every HDA cooks the real scene (about 10 s for seed 7).")
    back = hou.ButtonParmTemplate("back_to_preview", "Preview",
                                  script_callback="kwargs['node'].parm('detail').set('preview')",
                                  script_callback_language=hou.scriptLanguage.Python)
    back.setJoinWithNext(False)
    full.setJoinWithNext(True)
    for t in (menu, full, back):
        if g.find(t.name()) is not None:
            g.replace(t.name(), t)
    first = g.entries()[0]
    if g.find("detail") is None:
        g.insertBefore(first, menu)
        g.insertAfter(menu, full)
        g.insertAfter(full, back)
    hda.setParmTemplateGroup(g)


def add_preview(n: hou.Node, stage: str) -> list[str]:
    plan = n.node("plan") or next(c for c in n.children() if c.type().name() == "python" and c.parm(HDA_PARMS))
    pv = n.node("preview")
    if pv is None:
        pv = n.createNode("python", "preview")
        xs = [c.position()[0] for c in n.children() if c != pv]
        pv.setPosition(hou.Vector2(max(xs) + 3.0, plan.position()[1]))
    pv.parm("python").set(CODE)
    if pv.parm(HDA_PARMS) is None:
        pv.addSpareParmTuple(plan.parm(HDA_PARMS).parmTemplate())
    pv.parm(HDA_PARMS).setExpression(plan.parm(HDA_PARMS).expression(), hou.exprLanguage.Python)
    if n.indirectInputs():
        pv.setInput(0, n.indirectInputs()[0])
    pv.setComment("Preview proxy: sops.cook_preview")
    done = []
    for out in [c for c in n.children() if c.type().name() == "output"]:
        name = f"detail_{out.name()}"
        sw = n.node(name)
        if sw is None:
            sw = n.createNode("switch", name)
            sw.setPosition(hou.Vector2(out.position()[0] + 1.5, out.position()[1] + 0.9))
            sw.setInput(0, out.inputs()[0])
        sw.setInput(1, pv)
        sw.parm("input").setExpression(STREETS_INDEX if stage == "streets" else INPUT_INDEX, hou.exprLanguage.Hscript)
        sw.setComment("0 full build, 1 preview")
        out.setInput(0, sw)
        done.append(f"{out.name()} <- {name} <- [{sw.inputs()[0].name()}, preview]")
    return done


def main() -> None:
    geo = hou.node("/obj").createNode("geo")
    for stage in PREVIEWED:
        n = geo.createNode(f"nbhd::{stage}")
        d = n.type().definition()
        n.allowEditingOfContents()
        if stage == "streets":
            streets_parms(d)
            n = geo.createNode(f"nbhd::{stage}")       # an instance with the new parms
            n.allowEditingOfContents()
        print(stage, add_preview(n, stage))
        d.updateFromNode(n)


main()
