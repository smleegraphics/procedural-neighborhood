"""HDA edit (re-runnable): every nbhd HDA parameter that is a live setting says so in its help.

    ../hython-<worktree>.sh scripts/edits/live_parm_help.py

Generated from params.py, never hand-written: a parameter named like a LayoutParams field gets
that field's description as its help, followed by LIVE_NOTE when the field is live (params
`live` metadata: a running Isaac Sim can change it without Houdini, neighborhood.live). Only help
text changes: no default, range, node or wiring. Idempotent. Saves each changed HDA in this
checkout and prints what changed.
"""
import dataclasses

import hou

from neighborhood.params import LayoutParams

LIVE_NOTE = ("Live: the scene agent can change this in a running Isaac Sim without Houdini "
             "(it rewrites only the {layer} layer; README, Scene agent).")


def help_for(f: dataclasses.Field) -> str:
    desc = f.metadata["desc"]
    return f"{desc}\n\n{LIVE_NOTE.format(layer=f.metadata['live'])}" if f.metadata["live"] else desc


def main() -> None:
    fields = {f.name: f for f in dataclasses.fields(LayoutParams)}
    geo = hou.node("/obj").createNode("geo")
    for t in sorted(hou.sopNodeTypeCategory().nodeTypes().values(), key=lambda t: t.name()):
        if not t.name().startswith("nbhd::") or t.definition() is None:
            continue
        d = t.definition()
        g = d.parmTemplateGroup()
        changed = []
        for name, f in fields.items():
            pt = g.find(name)
            if pt is None or not f.metadata["live"]:
                continue
            want = help_for(f)
            if pt.help() != want:
                pt.setHelp(want)
                g.replace(name, pt)
                changed.append(name)
        if changed:
            d.setParmTemplateGroup(g)
            print(f"{t.name()}: live note on {', '.join(changed)} ({d.libraryFilePath()})")
    n = 0
    for t in hou.sopNodeTypeCategory().nodeTypes().values():
        if t.name().startswith("nbhd::") and t.definition() is not None:
            node = geo.createNode(t.name())
            for name, f in fields.items():
                p = node.parm(name)
                if p is not None and f.metadata["live"]:
                    assert "Live:" in p.parmTemplate().help(), (t.name(), name)
                    n += 1
    print(f"{n} live parameters carry the note")


main()
