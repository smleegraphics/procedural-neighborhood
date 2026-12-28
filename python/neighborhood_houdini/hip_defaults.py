"""Does the demo hip leave every nbhd HDA parameter at its HDA default, except listed overrides?

A value set on a node instance in the hip silently wins over the HDA's default (and over
LayoutParams' default, which the HDA mirrors): change a default in code and the demo scene
keeps the old value. So every difference must be listed, with a reason, in
houdini/hip_overrides.json, or the test fails (tests/test_hip_defaults.py) and
scripts/edits/reset_hip_defaults.py puts it back.

What counts as a difference, per parameter of every nbhd::* node the hip owns (nodes inside a
locked HDA belong to that HDA's definition, not the hip):
- a value other than the HDA default ("make current value default" on an instance doesn't
  count: that's a per-node temporary default, not the HDA's);
- an expression, channel reference or keyframes, unless the HDA's own default is that same
  expression (a link is an expression: ch("../x"));
- a spare parameter: it isn't in the HDA definition at all, so it has no default. The reset
  script reports these but doesn't delete them: a person decides.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import hou

NAMESPACE = "nbhd"
OVERRIDES = Path(__file__).resolve().parents[2] / "houdini" / "hip_overrides.json"


@dataclass(frozen=True)
class Difference:
    node: str        # node path
    parm: str
    value: str       # the evaluated value, or the expression text
    default: str     # the HDA default (value or expression), "" for a spare parameter
    kind: str        # "value" | "expression" | "spare"

    def __str__(self) -> str:
        return f"{self.node} {self.parm} = {self.value} ({self.kind}; HDA default {self.default or 'none'})"


def _expression(p: hou.Parm) -> str | None:
    try:
        return p.expression()
    except hou.OperationFailed:     # no expression or keyframes on this parameter
        return None


def _default(p: hou.Parm) -> str:
    t = p.parmTemplate()
    i = p.componentIndex()
    if t.type() == hou.parmTemplateType.String:
        exprs = t.defaultExpression()
        if exprs and exprs[i]:
            return exprs[i]
        return t.defaultValue()[i]
    if hasattr(t, "defaultExpression") and t.defaultExpression() and t.defaultExpression()[i]:
        return t.defaultExpression()[i]
    d = t.defaultValue()
    d = d[i] if isinstance(d, tuple) else d
    if t.type() == hou.parmTemplateType.Menu:
        return t.menuItems()[d]
    return str(d)


def _value(p: hou.Parm) -> str:
    """The evaluated value as text; a menu by its token ("preview"), not its index, so a listed
    override stays readable and survives the menu being reordered."""
    if p.parmTemplate().type() == hou.parmTemplateType.Menu:
        return p.evalAsString()
    return str(p.eval())


def nbhd_nodes(root: hou.Node | None = None) -> list[hou.Node]:
    """Every nbhd::* node the hip owns, in path order."""
    root = root or hou.node("/")
    return sorted((n for n in root.allSubChildren()
                   if n.type().nameComponents()[1] == NAMESPACE and not n.isInsideLockedHDA()),
                  key=lambda n: n.path())


def differences(nodes: list[hou.Node]) -> list[Difference]:
    out = []
    for n in nodes:
        for p in n.parms():
            if p.isSpare():
                out.append(Difference(n.path(), p.name(), _value(p), "", "spare"))
                continue
            if p.isAtDefault(compare_temporary_defaults=False, compare_expressions=True):
                continue
            expr = _expression(p)
            out.append(Difference(n.path(), p.name(), expr if expr is not None else _value(p),
                                  _default(p), "expression" if expr is not None else "value"))
    return out


def load_overrides(path: Path = OVERRIDES) -> dict[tuple[str, str], dict]:
    """(node, parm) → {"value": ..., "reason": ...} from the tracked list."""
    entries = json.loads(path.read_text())["overrides"] if path.exists() else []
    return {(e["node"], e["parm"]): e for e in entries}


def unlisted(diffs: list[Difference], overrides: dict[tuple[str, str], dict]) -> tuple[list[Difference], list[str]]:
    """Differences the override list doesn't cover (missing, or listed with another value),
    and listed overrides that no longer match anything (stale entries)."""
    bad = [d for d in diffs if overrides.get((d.node, d.parm), {}).get("value") != d.value]
    seen = {(d.node, d.parm) for d in diffs}
    stale = [f"{node} {parm}: listed as {e['value']!r} but the hip is at the HDA default"
             for (node, parm), e in sorted(overrides.items()) if (node, parm) not in seen]
    return bad, stale


def revert(diff: Difference) -> bool:
    """Back to the HDA default. Spare parameters are left alone (returns False)."""
    if diff.kind == "spare":
        return False
    p = hou.parm(f"{diff.node}/{diff.parm}")
    p.deleteAllKeyframes()          # drops an expression or keyframes, if any
    p.revertToDefaults()
    return True
