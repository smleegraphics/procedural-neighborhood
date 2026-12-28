"""End to end through Houdini: the headless command writes valid, deterministic USD.

Runs hython (≈10 s per scene); skipped where Houdini isn't installed. Run alone with
`pytest -m houdini`. Interactive = headless was checked by hashing a scene written with
the HDA's Write USD button against one from this command (docs/HURDLES.md, Dec 4).
"""
import hashlib
import textwrap
from pathlib import Path

import pytest

from neighborhood.scene import LAYERS, MANIFEST_FILE, SCENE_FILE, SKY_TEXTURE

from houdini_run import HAVE_HYTHON, run_hython

pytestmark = [pytest.mark.houdini, pytest.mark.skipif(not HAVE_HYTHON, reason="Houdini (hython) not installed")]


def generate(out: Path, *args: str) -> dict[str, str]:
    run = run_hython(["-m", "neighborhood_houdini", "generate", "-o", str(out), *args])
    assert run.returncode == 0, run.stdout + run.stderr
    assert "checks ok" in run.stdout, run.stdout
    return {f.relative_to(out).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(out.rglob("*")) if f.is_file()}


@pytest.mark.smoke
def test_one_export_passes_its_checks(tmp_path):
    """The fast tier's smoke export: one scene end to end, `checks ok` (asserted in generate)."""
    files = generate(tmp_path, "--seed", "7")
    assert SCENE_FILE in files and set(LAYERS.values()) <= set(files)


def test_a_plan_with_a_houseless_lot_passes_its_checks(tmp_path):
    """Seed 7 on the smallest map has a houseless lot on a stone-wall street: the checks take its
    no_house_reason and its street wall (Dec 7: KeyError 'prim', then a Dressing/manifest mismatch)."""
    generate(tmp_path, "--seed", "7", "--set", "map_width=400", "--set", "map_depth=300")


def test_gardens_match_the_manifest_when_tree_settings_change(tmp_path):
    """The garden plants keep out from under the tree crowns, and the tree settings join the HDA
    chain at Trees, after Yard Layout: the export must author them with the Trees settings, as the
    manifest does (export.SETTINGS_FROM). Read at the YARDS SOP, these settings put one more plant
    on lots 14 and 23 than the manifest counts (Dec 8, the wooded_lanes_morning preset: five lots)."""
    generate(tmp_path, "--seed", "7", "--set", "map_width=400", "--set", "map_depth=300",
             "--set", "yard_trees_max=4", "--set", "street_tree_share=1.0")


def test_same_settings_give_identical_files_and_each_setting_rewrites_only_its_layers(tmp_path):
    a = generate(tmp_path / "a", "--seed", "4", "--road-network", "postwar")
    b = generate(tmp_path / "b", "--seed", "4", "--road-network", "postwar")
    c = generate(tmp_path / "c", "--seed", "5", "--road-network", "postwar")
    d = generate(tmp_path / "d", "--seed", "4", "--road-network", "postwar", "--set", "hour=9", "--set", "cloud_cover=0.6")
    assert {f for f in a if "/" not in f} == {SCENE_FILE, MANIFEST_FILE, *LAYERS.values()}
    assert any(f.startswith("assets/trees/") and f.endswith(".usdc") for f in a)        # tree models copied in
    for f in [SCENE_FILE, *LAYERS.values()]:                                             # binary where named .usdc
        assert (tmp_path / "a" / f).read_bytes().startswith(b"PXR-USDC") == f.endswith(".usdc"), f
    assert a == b
    env = LAYERS["environment"]
    assert all(a[f] != c[f] for f in LAYERS.values() if f != env) and a[env] == c[env]   # the seed doesn't move the sun
    assert [f for f in LAYERS.values() if a[f] != d[f]] == [env]                         # time and weather rewrite one layer
    assert a[SKY_TEXTURE] != d[SKY_TEXTURE] and a[SKY_TEXTURE] == c[SKY_TEXTURE]          # ...and the sky's image


def test_unknown_setting_is_refused(tmp_path):
    """A key that is provably not a LayoutParams field (a real name like pool_share broke this
    once it became a setting)."""
    import dataclasses

    from neighborhood.params import LayoutParams
    fields = {f.name for f in dataclasses.fields(LayoutParams)}
    unknown = "not_a_setting"
    while unknown in fields:
        unknown += "_x"
    run = run_hython(["-m", "neighborhood_houdini", "generate", "-o", str(tmp_path), "--set", f"{unknown}=0.3"])
    assert run.returncode != 0 and f"unknown setting {unknown!r}" in run.stdout + run.stderr


def test_hda_insides_are_loaded_when_the_scene_opens():
    """houdini/scripts/456.py: diving into usd_export in a freshly opened scene shows its
    network, not "Contents Not Loaded" (Houdini loads locked HDA insides lazily)."""
    hip = Path(__file__).resolve().parents[1] / "houdini" / "neighborhood.hiplc"
    code = ("import hou; hou.hipFile.load(%r, suppress_save_prompt=True, ignore_load_warnings=True); "
            "print('CHILDREN', len(hou.node('/obj/neighborhood/usd_export').children()))" % str(hip))
    run = run_hython(["-c", code])
    counts = [int(l.split()[1]) for l in run.stdout.splitlines() if l.startswith("CHILDREN")]
    assert counts and counts[0] > 0, run.stdout + run.stderr


def test_lops_recook_only_for_their_own_stage_and_miswiring_still_errors():
    """Each authoring LOP reads only the SOP it depends on, so a Trees setting leaves the house
    LOPs alone (they once all read every input through the wiring check). ground_looks does
    recook: it reads its settings from the TREES SOP (export.SETTINGS_FROM, #112), because the
    garden plants it authors keep out from under the tree crowns. Measured Dec 8: with
    SETTINGS_FROM emptied it doesn't recook, so that read is the only reason. The check now
    runs in one LOP on the viewport branch: swapping two inputs still raises there."""
    hip = Path(__file__).resolve().parents[1] / "houdini" / "neighborhood.hiplc"
    code = textwrap.dedent(f"""
        import hou
        hou.setFps(60)
        hou.hipFile.load({str(hip)!r}, suppress_save_prompt=True, ignore_load_warnings=True)
        net = hou.node("/obj/neighborhood"); ex = net.node("usd_export"); st = ex.node("stage")
        net.node("streets").parm("detail").set("full")      # the demo hip opens in Preview
        st.displayNode().stage()
        watch = ["house_kit", "ground_looks", "matte", "trees"]
        before = {{n: st.node(n).cookCount() for n in watch}}
        net.node("trees").parm("street_tree_share").set(0.3)
        st.displayNode().stage()
        for n in watch:
            print("COOKED", n, st.node(n).cookCount() > before[n])
        a, b = ex.inputs()[1], ex.inputs()[2]
        ex.setInput(1, b); ex.setInput(2, a)
        try:
            st.displayNode().stage()
        except hou.Error:
            pass
        print("MISWIRED", any("wired wrong" in e for e in st.node("check_wiring").errors()))
    """)
    run = run_hython(["-c", code])
    out = run.stdout + run.stderr
    assert run.returncode == 0, out
    # ground_looks True: garden plants depend on the Trees settings (export.SETTINGS_FROM)
    for lop, cooked in (("house_kit", False), ("ground_looks", True), ("matte", False), ("trees", True)):
        assert f"COOKED {lop} {cooked}" in out, out
    assert "MISWIRED True" in out, out


def test_an_input_that_fails_to_cook_is_named_with_its_error():
    """An upstream HDA that raises (seed 42, Dec 7: a turn in mobility) leaves its SOP with no
    geometry. check_inputs names that input and its error instead of crashing on None."""
    hip = Path(__file__).resolve().parents[1] / "houdini" / "neighborhood.hiplc"
    code = textwrap.dedent(f"""
        import hou
        from neighborhood_houdini import export
        hou.setFps(60)
        hou.hipFile.load({str(hip)!r}, suppress_save_prompt=True, ignore_load_warnings=True)
        net = hou.node("/obj/neighborhood"); ex = net.node("usd_export")
        bad = net.createNode("python", "fails")
        bad.parm("python").set("raise ValueError('junction node 17: no turn fits')")
        k = export.EXPORT_INPUTS.index("cars_people")
        ex.setInput(k, bad)
        try:
            export.check_inputs(ex)
            print("RAISED none")
        except hou.NodeError as e:
            print("RAISED", str(e).replace(chr(10), " | "))
    """)
    run = run_hython(["-c", code])
    out = run.stdout + run.stderr
    assert run.returncode == 0, out
    line = next(l for l in run.stdout.splitlines() if l.startswith("RAISED"))
    assert "input 9 (/obj/neighborhood/fails) failed to cook" in line, out
    assert "junction node 17: no turn fits" in line, out


def test_the_hour_rewrites_only_the_environment_layer_and_its_sky(tmp_path):
    """Live time of day: seed 7 at 3 pm, 8 pm and 11 pm with the night pools on. Every file but
    environment.usda and the sky image is byte-identical, and the manifests differ only in their
    environment block, so re-authoring just the environment layer moves a scene to any hour: the
    lights' schedules are per instance and timeless, the hour and night amount live on /World.
    One exception, from before night: the root layer's Kit exposure (customLayerData
    renderSettings, which Kit reads from the root layer only) follows the metered EV."""
    import json
    from pxr import Sdf
    hours = {"day": "15", "nine": "20", "late": "23"}
    files = {k: generate(tmp_path / k, "--seed", "7", "--set", f"hour={h}", "--set", "night_pools=1")
             for k, h in hours.items()}
    env = LAYERS["environment"]

    def timeless(f: str) -> bool:
        return f not in (env, "manifest.json", SCENE_FILE) and not f.startswith("assets/environment/")
    for k in ("day", "late"):
        assert set(files[k]) == set(files["nine"])
        assert [f for f in files["nine"] if timeless(f) and files[k][f] != files["nine"][f]] == [], k
        assert files[k][env] != files["nine"][env]
        root = {j: Sdf.Layer.FindOrOpen(str(tmp_path / j / SCENE_FILE)) for j in (k, "nine")}
        bare = {}
        for j, layer in root.items():
            data = dict(layer.customLayerData)
            data.pop("renderSettings", None)                  # layers are cached: "nine" is stripped once
            layer.customLayerData = data
            bare[j] = layer.ExportToString()
        assert bare[k] == bare["nine"], k
        man = {j: json.loads((tmp_path / j / "manifest.json").read_text()) for j in (k, "nine")}
        assert {f for f in man[k] if man[k][f] != man["nine"][f]} <= {"environment", "params"}, k
        assert {f for f in man[k]["params"] if man[k]["params"][f] != man["nine"]["params"][f]} == {"hour"}, k
    assert any(f.startswith("assets/textures/night/pools_") for f in files["nine"])
    lay = {k: Sdf.Layer.FindOrOpen(str(tmp_path / k / env)) for k in hours}
    assert lay["nine"].GetPrimAtPath("/World/Environment/Moon")

    def inp(k: str, name: str) -> float:
        return lay[k].GetAttributeAtPath(f"/World.primvars:{name}").default
    assert inp("nine", "night_scale") == 1.0 and inp("day", "night_scale") == 0.0
    assert inp("late", "night_pool_windows") < inp("nine", "night_pool_windows")     # downstairs off by 11
    assert inp("late", "night_pool_fixtures") == inp("nine", "night_pool_fixtures") > 0   # streetlights stay
    # Night mode (on by default): every security camera gets its gain in the environment layer, by night only.
    nine = json.loads((tmp_path / "nine" / "manifest.json").read_text())
    cams = [c["prim"] for lot in nine["lots"] for c in lot.get("cameras", {}).values()]
    stops = nine["environment"]["camera_night_stops"]
    assert cams and stops > 1.0
    for c in cams:
        assert "OmniRtxCameraExposureAPI_1" in lay["nine"].GetPrimAtPath(c).GetInfo("apiSchemas").GetAddedOrExplicitItems()
        assert lay["nine"].GetAttributeAtPath(f"{c}.exposure:iso").default == pytest.approx(100 * 2 ** stops, rel=1e-3)
        assert lay["day"].GetPrimAtPath(c) is None                        # daylight: nothing authored
