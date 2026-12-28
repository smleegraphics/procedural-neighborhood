"""The demo hip leaves every nbhd HDA parameter at its HDA default, except the overrides listed
(with a reason) in houdini/hip_overrides.json (rules: neighborhood_houdini.hip_defaults)."""
import json
import textwrap

import pytest

from houdini_run import HAVE_HYTHON, REPO, run_hython

pytestmark = [pytest.mark.houdini, pytest.mark.skipif(not HAVE_HYTHON, reason="Houdini (hython) not installed")]
HIP = REPO / "houdini" / "neighborhood.hiplc"


def _check(plant: str = "") -> dict:
    code = textwrap.dedent(f"""
        import json, hou
        hou.hipFile.load({str(HIP)!r}, suppress_save_prompt=True, ignore_load_warnings=True)
        from neighborhood_houdini import hip_defaults as H
        {plant}
        bad, stale = H.unlisted(H.differences(H.nbhd_nodes()), H.load_overrides())
        print("RESULT", json.dumps({{"bad": [str(d) for d in bad], "stale": stale}}))
    """)
    run = run_hython(["-c", code])
    assert run.returncode == 0, run.stdout + run.stderr
    return json.loads(next(l for l in run.stdout.splitlines() if l.startswith("RESULT"))[7:])


def test_hip_parameters_are_at_hda_defaults_or_listed_overrides():
    r = _check()
    assert r["bad"] == [], "differ from the HDA default and aren't in houdini/hip_overrides.json " \
                           "(list them with a reason, or run scripts/edits/reset_hip_defaults.py --apply):\n" + "\n".join(r["bad"])
    assert r["stale"] == [], "\n".join(r["stale"])


def test_planted_values_expressions_links_and_spares_are_caught():
    plant = "; ".join([
        'hou.node("/obj/neighborhood/cars_people").parm("walkers").set(3)',
        'hou.node("/obj/neighborhood/trees").parm("woods_spacing").setExpression("3+4")',
        'hou.node("/obj/neighborhood/cameras").parm("camera_fov").setExpression(\'ch("../trees/woods_spacing")\')',
        'n = hou.node("/obj/neighborhood/houses"); g = n.parmTemplateGroup(); '
        'g.append(hou.FloatParmTemplate("extra", "Extra", 1)); n.setParmTemplateGroup(g)',
        'hou.node("/obj/neighborhood/streets").parm("seed").set(1)',     # the listed override, now stale
    ])
    r = _check(plant)
    bad = "\n".join(r["bad"])
    for want in ("cars_people walkers = 3 (value", "trees woods_spacing = 3+4 (expression",
                 'cameras camera_fov = ch("../trees/woods_spacing") (expression', "houses extra = 0.0 (spare"):
        assert want in bad, bad
    assert any("streets seed" in s for s in r["stale"]), r["stale"]


def _export_wiring(plant: str = "") -> list[str]:
    """usd_export's inputs in the shipped hip, against export.EXPORT_INPUTS (no cook: the type
    of the node wired to each input, which in the shipped hip is the stage's HDA itself)."""
    code = textwrap.dedent(f"""
        import json, hou
        hou.hipFile.load({str(HIP)!r}, suppress_save_prompt=True, ignore_load_warnings=True)
        from neighborhood_houdini.export import EXPORT_INPUTS
        {plant}
        e = hou.node("/obj/neighborhood/usd_export")
        inputs = e.inputs() + (None,) * len(EXPORT_INPUTS)
        bad = []
        for i, want in enumerate(EXPORT_INPUTS):
            src = inputs[i]
            got = src.type().nameComponents()[2] if src is not None else None
            if got != want:
                bad.append(f"input {{i + 1}} should be nbhd::{{want}}, got {{src.path() if src else 'nothing'}}")
        print("RESULT", json.dumps(bad))
    """)
    run = run_hython(["-c", code])
    assert run.returncode == 0, run.stdout + run.stderr
    return json.loads(next(l for l in run.stdout.splitlines() if l.startswith("RESULT"))[7:])


def test_every_usd_export_input_is_wired_to_its_hda():
    """Headless export reads the stages in Python, so a missing wire in the hip only shows in
    Houdini (every LOP under usd_export/stage errors): the shipped hip must have them all."""
    assert _export_wiring() == []


def test_a_missing_export_wire_is_caught():
    bad = _export_wiring('hou.node("/obj/neighborhood/usd_export").setInput(4, None)')
    assert bad == ["input 5 should be nbhd::yard_layout, got nothing"], bad
