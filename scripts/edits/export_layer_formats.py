"""USD export HDA edit (re-runnable): layer save paths come from neighborhood.scene.

    ../hython-<worktree>.sh scripts/edits/export_layer_formats.py

Inside nbhd::usd_export's stage network, each `<concern>_layer` Configure Layer node saves to
`<outdir>/LAYERS[concern]` and the `write` ROP to `<outdir>/SCENE_FILE`, by Python expression, so
file names and formats (.usdc binary vs .usda text: the extension decides) are set only in
scene.py. Only these save-path parms change; no node is created or moved. Idempotent: running it
again changes nothing. Saves the HDA in this checkout.
"""
import hou

from neighborhood.scene import LAYERS, SCENE_FILE

HDA = "nbhd::usd_export"


def _expr(name_code: str) -> str:
    return ("from neighborhood import scene\n"
            f"return hou.ch('../../outdir') + '/' + {name_code}\n")


def main() -> None:
    n = hou.node("/obj").createNode("geo").createNode(HDA)
    n.allowEditingOfContents()
    stage = n.node("stage")
    targets = [(stage.node(f"{key}_layer"), "savepath", _expr(f"scene.LAYERS[{key!r}]")) for key in LAYERS]
    targets.append((stage.node("write"), "lopoutput", _expr("scene.SCENE_FILE")))
    missing = [key for key, (node, *_) in zip([*LAYERS, "write"], targets) if node is None]
    if missing:
        raise SystemExit(f"nbhd::usd_export has no node for: {', '.join(missing)}")
    for node, parm, code in targets:
        p = node.parm(parm)
        p.deleteAllKeyframes()
        p.setExpression(code, hou.exprLanguage.Python)
    n.parm("outdir").set("/tmp/nbhd_check")
    for (node, parm, _), want in zip(targets, [*LAYERS.values(), SCENE_FILE]):
        got = node.parm(parm).eval()
        assert got == f"/tmp/nbhd_check/{want}", (node.path(), got)
    n.parm("outdir").revertToDefaults()
    n.type().definition().updateFromNode(n)
    print("saved", n.type().definition().libraryFilePath())


main()
