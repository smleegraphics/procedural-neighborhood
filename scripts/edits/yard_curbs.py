"""Yard Layout v2 HDA edit (re-runnable): curbs, gutters and shoulders swept along the road edge;
skirts under the verge.

    ../hython-<worktree>.sh scripts/edits/yard_curbs.py

Inside nbhd::yard_layout, new nodes only, in free space (no existing node moves; one existing
wire changes: `raise` now reads `no_runs` instead of `plan`; the build feeds the full-build input
of preview_mode's `detail_OUT_yards` switch, so Preview never cooks it):

    plan ─ runs_only (blast: keep curb_runs) ─ runs_clean ─ run_attribs_to_points ─┐
    plan ─ profiles_only (blast: keep curb_profiles) ──────────────────────────────── sweep_curbs ─ run_attribs_to_prims ─┐
    plan ─ no_runs (blast: drop both) ─ raise ─ skirts ─ skirts_out ───────┴ curbs_merge ─ build_attribs ─ OUT_yards

- sweep_curbs (Sweep 2.0): each run (sops.cook_yards) swept with the cross-section its prim
  `profile` names; up = +Y; the point `scale` attribute scales each section (curbs lowered at
  drives, joints); closed sections capped where a run ends; prim attributes copied from the run,
  `grime` from the section (the attribute-copy fields stay at their defaults: see main()).
- runs_clean (Attribute Delete): drops the runs' own `grime` (cook_yards writes it on every
  point; the runs only carry the default 1), so the swept points take the sections' grime.
- run_attribs_to_points / run_attribs_to_prims (Attribute Promote): the runs' name, zone,
  surface, lot_id and Cd ride through the sweep as point attributes and come back as prim
  attributes (the sweep's attribute-copy fields stay at their defaults, which carry point
  attributes only; see main()).
- skirts (PolyExtrude): every prim in group `skirted` (verge grass, sidewalks) gets side walls
  `skirt` metres down its outline (front face dropped, the original kept), so where the ground
  beside it is lower (ramp, apron, lowered curb) no gap shows.
- skirts_out (Reverse): a downward extrude leaves the kept face facing down and the walls facing
  in; reversing the extrude's back and side groups turns the face up and the walls out.
- build_attribs (Attribute Delete): `scale`, `profile` and `skirt` only drive these nodes; they
  don't go on to the USD.
Idempotent: running it again changes nothing. Saves the HDA in this checkout.
"""
import hou

HDA = "nbhd::yard_layout"
RUN_ATTRIBS = "name zone surface lot_id Cd"


def _node(parent, kind, name, x, y):
    n = parent.node(name)
    if n is None:
        n = parent.createNode(kind, name)
        n.setPosition(hou.Vector2(x, y))
    return n


def _blast(parent, name, group, keep, x, y):
    b = _node(parent, "blast", name, x, y)
    b.parm("group").set(group)
    b.parm("grouptype").set("prims")
    b.parm("negate").set(1 if keep else 0)
    return b


def main() -> None:
    n = hou.node("/obj").createNode("geo").createNode(HDA)
    n.allowEditingOfContents()
    plan, raise_, out = n.node("plan"), n.node("raise"), n.node("OUT_yards")
    x0 = max(c.position()[0] for c in n.children()) + 3.0       # a free column right of everything
    y0 = plan.position()[1]

    runs = _blast(n, "runs_only", "curb_runs", True, x0, y0 - 1.5)
    profiles = _blast(n, "profiles_only", "curb_profiles", True, x0 + 2.5, y0 - 1.5)
    no_runs = _blast(n, "no_runs", "curb_runs curb_profiles", False, x0 + 5.0, y0 - 1.5)
    for b, comment in ((runs, "Curb, gutter and shoulder runs along the road edge (sops.cook_yards)"),
                       (profiles, "Their cross-sections (curbs.PROFILES)"),
                       (no_runs, "Everything else: yard zones, verge pieces, dressing")):
        b.setComment(comment)
        b.setInput(0, plan)

    clean = _node(n, "attribdelete", "runs_clean", x0, y0 - 2.25)
    clean.setInput(0, runs)
    clean.parm("ptdel").set("grime")
    clean.setComment("The sections carry grime; on the runs too, the sweep collapses to the origin")
    to_points = _node(n, "attribpromote", "run_attribs_to_points", x0, y0 - 2.75)
    to_points.setInput(0, clean)
    to_points.parm("inname").set(RUN_ATTRIBS)
    to_points.parm("inclass").set("primitive")
    to_points.parm("outclass").set("point")
    sweep = _node(n, "sweep::2.0", "sweep_curbs", x0 + 1.25, y0 - 3.0)
    sweep.setInput(0, to_points)
    sweep.setInput(1, profiles)
    sets = {
        "surfaceshape": "input",           # the second input's cross-sections
        "surfacetype": "quads",
        "copyorder": "attrib",             # one per run, chosen by attribute
        "crosssectionattrib": "profile",
        "upvectortype": "y",
        "transformbyattribs": 1,           # point `scale`
        "endcaptype": "single",
        "computeuvs": 0,                   # st comes from world XY at export (usd_looks)
    }
    for k, v in sets.items():
        parm = sweep.parm(k)
        if parm is None:
            raise RuntimeError(f"sweep::2.0 has no parm {k!r}")
        if parm.parmTemplate().type() == hou.parmTemplateType.Menu and v not in parm.menuItems():
            raise RuntimeError(f"sweep {k}: {v!r} not in {parm.menuItems()}")
        parm.set(v)
    for k in ("attribsfrombackbone", "attribsfromcrosssection"):
        # Left at their defaults: any other value (even "") put every output point at the origin
        # (Houdini 20.5.684, measured Dec 7). The defaults already carry the runs' prim attributes
        # and the sections' grime.
        sweep.parm(k).revertToDefaults()
    to_prims = _node(n, "attribpromote", "run_attribs_to_prims", x0 + 1.25, y0 - 3.75)
    to_prims.setInput(0, sweep)
    to_prims.parm("inname").set(RUN_ATTRIBS)
    to_prims.parm("inclass").set("point")
    to_prims.parm("outclass").set("primitive")
    to_prims.parm("method").set("first")        # one run per swept prim: every point agrees
    sweep.setComment("Curbs, gutters, shoulders: each run swept with its cross-section, scaled per point")

    skirts = _node(n, "polyextrude::2.0", "skirts", x0 + 5.0, y0 - 3.0)
    skirts.setInput(0, no_runs if raise_ is None else raise_)
    for k, v in (("group", "skirted"), ("dist", -1.0), ("outputfront", 0), ("outputback", 1), ("outputside", 1),
                 ("uselocalzscaleattrib", 1), ("localzscaleattrib", "skirt"),
                 ("outputbackgrp", 1), ("backgrp", "skirt_back"), ("outputsidegrp", 1), ("sidegrp", "skirt_side")):
        skirts.parm(k).set(v)
    skirts.setComment("Verge grass and sidewalks: side walls `skirt` m down, so a lower neighbour shows no gap")

    flip = _node(n, "reverse", "skirts_out", x0 + 5.0, y0 - 3.75)
    flip.setInput(0, skirts)
    flip.parm("group").set("skirt_back skirt_side")
    flip.setComment("Downward extrude: kept face up again, walls facing out")

    merge = _node(n, "merge", "curbs_merge", x0 + 3.0, y0 - 4.5)
    merge.setInput(0, flip)
    merge.setInput(1, to_prims)
    tidy = _node(n, "attribdelete", "build_attribs", x0 + 3.0, y0 - 5.25)
    tidy.setInput(0, merge)
    tidy.parm("ptdel").set("scale")
    tidy.parm("primdel").set("profile skirt")
    tidy.setComment("Build-only attributes; not exported")

    raise_.setInput(0, no_runs)
    # The build feeds the output's full-build side: preview_mode.py puts a `detail_OUT_yards` switch
    # before OUT_yards (input 0 the full build, 1 the preview proxy). Wiring OUT_yards straight to the
    # build bypassed it, so Preview cooked the curb sweep (test_preview).
    sw = n.node(f"detail_{out.name()}")
    if sw is not None:
        sw.setInput(0, tidy)
        out.setInput(0, sw)
    else:
        out.setInput(0, tidy)
    n.type().definition().updateFromNode(n)
    print("saved", n.type().definition().libraryFilePath())


main()
