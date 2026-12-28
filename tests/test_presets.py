"""Presets (presets/*.json, neighborhood.presets): 10+ of them, each valid under the same rules as
--set, and each one's plan builds."""
import json
import textwrap

import pytest

from neighborhood import presets
from neighborhood.house_facades import check_facades
from neighborhood.houses import check_houses
from neighborhood.plan import plan_stages

from houdini_run import HAVE_HYTHON, REPO, run_hython

NAMES = presets.names()


def _write(folder, name, data):
    (folder / f"{name}.json").write_text(json.dumps(data))


def test_there_are_at_least_ten_presets_each_with_a_description():
    assert len(NAMES) >= 10, NAMES
    for n in NAMES:
        assert len(presets.load(n).description) > 40, n


@pytest.mark.parametrize("name", NAMES)
def test_every_preset_validates_and_round_trips(name):
    p = presets.load(name)
    params = p.params()
    assert all(getattr(params, k) == v for k, v in p.settings.items())


def test_presets_are_distinct():
    seen = {}
    for n in NAMES:
        key = json.dumps(presets.load(n).settings, sort_keys=True)
        assert key not in seen, f"{n} has the same settings as {seen.get(key)}"
        seen[key] = n


def test_top_level_seed_and_road_network_and_overrides_win(tmp_path):
    _write(tmp_path, "p", {"description": "x", "seed": 5, "road_network": "postwar", "settings": {"walkers": 3}})
    p = presets.load("p", tmp_path)
    assert p.settings == {"walkers": 3, "seed": 5, "road_network": "postwar"}
    out = presets.resolve(p, {"seed": 9, "walkers": "12", "hour": "8.5"})    # --set gives text
    assert out == {"walkers": 12, "seed": 9, "road_network": "postwar", "hour": 8.5}
    assert presets.resolve(None, {"home_density": "1.2"}) == {"home_density": 1.2}


@pytest.mark.parametrize("data, message", [
    ({"description": "x", "settings": {"home_densty": 1.0}}, "unknown setting 'home_densty' .did you mean 'home_density'"),
    ({"description": "x", "settings": {"seed": 3}}, "seed goes at the top level"),
    ({"description": "x", "settings": {"home_density": 9.0}}, r"home_density=9.0 outside \[0.5, 1.6\]"),
    ({"description": "x", "settings": {"lot_frontage_min": 50.0}}, "lot_frontage_min > lot_frontage_max"),
    ({"description": "x", "road_network": "radial"}, "road_network='radial' not in"),
    ({"description": "x", "settings": {"road_network": "postwar"}}, "road_network goes at the top level"),
    ({"description": "x", "settings": {"walkers": 2.5}}, "walkers=2.5 should be int"),
    ({"description": "x", "settings": {"walkers": True}}, "should be int"),
    ({"description": "x", "home_density": 1.0}, "home_density: put it in settings"),
    ({"settings": {}}, "needs a description"),
])
def test_bad_presets_fail_loudly(tmp_path, data, message):
    _write(tmp_path, "bad", data)
    with pytest.raises(ValueError, match=f"preset 'bad': .*{message}"):
        presets.load("bad", tmp_path)


def test_bad_overrides_and_missing_presets_fail_loudly(tmp_path):
    with pytest.raises(ValueError, match="did you mean 'walkers'"):
        presets.resolve(None, {"walker": "3"})
    with pytest.raises(ValueError, match="isn't a number"):
        presets.resolve(None, {"walkers": "lots"})
    with pytest.raises(ValueError, match=r"outside \[0, 80\]"):
        presets.resolve(None, {"walkers": "200"})
    _write(tmp_path, "leafy", {"description": "x"})
    with pytest.raises(ValueError, match="no preset 'leafyy' .did you mean 'leafy'"):
        presets.load("leafyy", tmp_path)


# The street-to-house stages for every preset, with the houses' own checks (the yard, tree and
# traffic stages are covered by their own many-seed tests; the full chain for every preset is run
# headless in the PR). Small houses (under ~9 m) fail the door-landing check: keep presets above.
@pytest.mark.parametrize("name", NAMES)
def test_every_presets_houses_plan_builds(name):
    r = plan_stages(presets.load(name).params(), ["houses", "edges"])
    assert len(r["houses"]) >= 10, f"{name}: only {len(r['houses'])} houses"
    p = presets.load(name).params()
    assert check_houses(r["placements"], r["houses"]) + check_facades(r["houses"], p.storey_height) == []


@pytest.mark.houdini
@pytest.mark.skipif(not HAVE_HYTHON, reason="Houdini (hython) not installed")
def test_every_preset_applies_to_the_demo_chain():
    """Every preset's settings land on an HDA parameter of the demo chain (a LayoutParams field
    no HDA exposes can't be set by a preset, --set or the Preset menu), and applying one sets them."""
    code = textwrap.dedent(f"""
        import hou
        from neighborhood import presets
        from neighborhood_houdini.presets import apply, chain
        hou.hipFile.load({str(REPO / "houdini" / "neighborhood.hiplc")!r}, suppress_save_prompt=True, ignore_load_warnings=True)
        nodes = chain(hou.node("/obj"))[:-1]
        for name in presets.names():
            s = presets.load(name).settings
            apply(nodes, s)
            parm = lambda k: next(n.parm(k) for n in nodes if n.parm(k) is not None)
            # a menu parm (road_network) evaluates to its index: compare text settings as text
            got = {{k: parm(k).evalAsString() if isinstance(v, str) else parm(k).eval() for k, v in s.items()}}
            bad = {{k: (v, got[k]) for k, v in s.items() if (abs(got[k] - v) > 1e-6 if isinstance(v, float) else got[k] != v)}}
            print("PRESET", name, "ok" if not bad else bad)
    """)
    run = run_hython(["-c", code])
    assert run.returncode == 0, run.stdout + run.stderr
    lines = [l for l in run.stdout.splitlines() if l.startswith("PRESET")]
    assert len(lines) == len(NAMES) and all(l.endswith(" ok") for l in lines), "\n".join(lines)
