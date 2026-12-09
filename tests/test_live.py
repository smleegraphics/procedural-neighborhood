"""Live settings (neighborhood.live, params' `live` flags): which settings a running Isaac may
change without Houdini, and that a live change equals a fresh export.

- The flags agree with the plan's stage dependencies (fast, no Houdini).
- Each live setting rewrites only its own layer (+ the sky image, scene.usda's exposure metadata
  and its manifest fields): exported twice, files diffed (Houdini).
- live.apply gives the files a fresh export at the new values gives (Houdini).
- Every setting, exported changed, to classify them all (Houdini, ~80 exports: --sweep).
Small map (the smallest the settings allow) to keep exports at ~10 s.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from pxr import Sdf

from neighborhood.params import LIVE, LIVE_LAYERS, LayoutParams, schema
from neighborhood.plan import EXPORT_SETTINGS, STAGES
from neighborhood.scene import LAYERS, MANIFEST_FILE, SCENE_FILE, SKY_TEXTURE

from houdini_run import HAVE_HYTHON, run_hython

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "isaac" / "exts" / "neighborhood.agent"))
from nbhd_agent.layer_sync import sync_layer  # noqa: E402

SMALL = ("--set", "map_width=400", "--set", "map_depth=300")
SEED = "3"          # small map with a house on every lot (seed 7 here has a houseless lot, which trips two
                    # export checks on main: reported)
# What each live layer's settings may change, besides the layer itself.
ALLOWED = {"environment": {LAYERS["environment"], SKY_TEXTURE, SCENE_FILE + ":renderSettings",
                           MANIFEST_FILE + ":params", MANIFEST_FILE + ":environment"},
           "security": {LAYERS["security"], MANIFEST_FILE + ":params", MANIFEST_FILE + ":cameras"}}


# ---------------------------------------------------------------- fast: flags vs the plan's stages

def _downstream(stage: str) -> set[str]:
    out, todo = {stage}, [stage]
    while todo:
        s = todo.pop()
        for name, st in STAGES.items():
            if s in st.inputs and name not in out:
                out.add(name)
                todo.append(name)
    return out


def test_live_flags_match_the_stages_each_setting_reaches():
    """A setting can only be live if every plan stage it reaches authors that one live layer
    (environment -> environment.usda, cameras -> security.usdc); the export-diff tests below
    check the files."""
    layer_of_stage = {"environment": "environment", "cameras": "security"}
    for f in dataclasses.fields(LayoutParams):
        reached = set().union(*(_downstream(n) for n, st in STAGES.items() if f.name in st.reads))
        layers = {layer_of_stage.get(s) for s in reached}
        could_be = layers.pop() if len(layers) == 1 and reached and f.name not in EXPORT_SETTINGS else None
        assert f.metadata["live"] in (None, could_be), f"{f.name}: flagged {f.metadata['live']}, reaches {sorted(reached)}"
        if could_be and not f.metadata["live"]:
            pytest.fail(f"{f.name} reaches only the {could_be} layer: flag it live (and test it below)")


def test_schema_says_live_or_structural():
    props = schema()["properties"]
    assert all(p["x-change"] in ("structural", *(f"live:{l}" for l in LIVE_LAYERS)) for p in props.values())
    assert {n for n, p in props.items() if p["x-change"] != "structural"} == {n for v in LIVE.values() for n in v}


# ---------------------------------------------------------------- Houdini: exports diffed

def export(out: Path, *sets: str) -> Path:
    args = [a for kv in sets for a in ("--set", kv)]
    run = run_hython(["-m", "neighborhood_houdini", "generate", "--seed", SEED, *SMALL, *args, "-o", str(out)])
    assert run.returncode == 0 and "checks ok" in run.stdout, run.stdout[-2000:] + run.stderr[-2000:]
    return out


def _manifest_parts(m: dict) -> dict:
    """The manifest split into what live settings may change and the rest."""
    m = json.loads(json.dumps(m))
    cams = {l["id"]: l.pop("cameras", None) for l in m["lots"]}
    cams["count"] = m["counts"].pop("cameras")
    return {"params": m.pop("params"), "environment": m.pop("environment"), "cameras": cams, "rest": m}


def changed_files(a: Path, b: Path) -> set[str]:
    """What differs between two exports: file names, scene.usda split into its render settings
    and the rest, the manifest into params / environment / cameras / rest."""
    def files(d):
        return {f.relative_to(d).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
                for f in sorted(d.rglob("*")) if f.is_file()}
    fa, fb = files(a), files(b)
    out = {f for f in fa.keys() | fb.keys() if fa.get(f) != fb.get(f)} - {SCENE_FILE, MANIFEST_FILE}
    la, lb = Sdf.Layer.OpenAsAnonymous(str(a / SCENE_FILE)), Sdf.Layer.OpenAsAnonymous(str(b / SCENE_FILE))
    ra, rb = dict(la.customLayerData), dict(lb.customLayerData)
    if ra.pop("renderSettings", None) != rb.pop("renderSettings", None):
        out.add(SCENE_FILE + ":renderSettings")
    la.customLayerData, lb.customLayerData = ra, rb
    if la.ExportToString() != lb.ExportToString():
        out.add(SCENE_FILE)
    ma, mb = (_manifest_parts(json.loads((d / MANIFEST_FILE).read_text())) for d in (a, b))
    out |= {f"{MANIFEST_FILE}:{k}" for k in ma if ma[k] != mb[k]}
    return out


def _other_value(name: str, default):
    """Candidate values for a one-setting change, nearest first."""
    m = LayoutParams.__dataclass_fields__[name].metadata
    if m["choices"]:
        return [c for c in m["choices"] if c != default]
    lo, hi = m["min"], m["max"]
    span = hi - lo
    cands = [default + span * k for k in (0.25, -0.25, 0.1, -0.1)] + [hi, lo]
    if isinstance(default, int):
        cands = [int(round(c)) for c in cands]
    else:
        cands = [round(c, 3) for c in cands]
    return [c for c in dict.fromkeys(cands) if c != default and lo <= c <= hi]


def one_change(name: str) -> str | None:
    """A valid `name=value` differing from the small map's value, or None."""
    base = LayoutParams(seed=int(SEED), map_width=400.0, map_depth=300.0)
    for v in _other_value(name, getattr(base, name)):
        try:
            base.replace(**{name: v})
        except ValueError:
            continue
        return f"{name}={v}"
    return None


@pytest.fixture(scope="module")
def base_export(tmp_path_factory):
    if not HAVE_HYTHON:
        pytest.skip("Houdini (hython) not installed")
    return export(tmp_path_factory.mktemp("live") / "base")


@pytest.mark.parametrize("layer, name", [(l, n) for l in LIVE_LAYERS for n in LIVE[l]])
@pytest.mark.houdini
@pytest.mark.skipif(not HAVE_HYTHON, reason="Houdini (hython) not installed")
def test_live_setting_rewrites_only_its_layer(base_export, tmp_path, layer, name):
    change = one_change(name)
    diff = changed_files(base_export, export(tmp_path / "x", change))
    assert diff, f"{change} changed nothing"
    assert diff <= ALLOWED[layer], f"{change} also changed {sorted(diff - ALLOWED[layer])}"


@pytest.mark.houdini
@pytest.mark.skipif(not HAVE_HYTHON, reason="Houdini (hython) not installed")
def test_live_camera_change_equals_a_fresh_export(base_export, tmp_path):
    from neighborhood import live
    changes = {"camera_fov": 112.0, "camera_height": 2.4}
    fresh = export(tmp_path / "fresh", *(f"{k}={v}" for k, v in changes.items()))
    scene = tmp_path / "live"
    shutil.copytree(base_export, scene)
    r = live.apply(scene, changes)
    assert r["layers"] == [LAYERS["security"]]
    # every camera attribute equal (sync finds nothing to do), and the manifest byte-equal
    got = Sdf.Layer.OpenAsAnonymous(str(scene / LAYERS["security"]))
    want = Sdf.Layer.OpenAsAnonymous(str(fresh / LAYERS["security"]))
    counts = sync_layer(got, want)
    assert not any(counts.values()), counts
    assert (scene / MANIFEST_FILE).read_text() == (fresh / MANIFEST_FILE).read_text()
    assert changed_files(scene, fresh) == set()


SUN_MATRIX_TOL = 1e-6   # Houdini float32 rotation vs live double (see _env_equal)


def _env_equal(live_dir: Path, fresh_dir: Path) -> None:
    """A live time change against a fresh export: the environment layer attribute-equal (sync
    finds nothing to do) once the sky's file name is set aside (live names it by content, so Isaac
    reloads it); the same sky pixels; the same exposure; the same manifest but for that name."""
    got = Sdf.Layer.OpenAsAnonymous(str(live_dir / LAYERS["environment"]))
    want = Sdf.Layer.OpenAsAnonymous(str(fresh_dir / LAYERS["environment"]))
    sky = got.GetAttributeAtPath("/World/Environment/Sky.inputs:texture:file").default.path
    got.GetAttributeAtPath("/World/Environment/Sky.inputs:texture:file").default = Sdf.AssetPath("./" + SKY_TEXTURE)
    want_data = dict(want.GetPrimAtPath("/World").customData)
    got.GetPrimAtPath("/World").customData = want_data           # the export's asset record (copy bookkeeping)
    # The export's Sun comes from Houdini's Distant Light LOP, which builds its rotation in float32
    # (~3e-8 off live's double). Same direction; the export moving to live.py makes it exact (IDEAS).
    sun = "/World/Environment/Sun.xformOp:transform"
    if want.GetAttributeAtPath(sun):
        a, b = got.GetAttributeAtPath(sun).default, want.GetAttributeAtPath(sun).default
        assert all(abs(a[i][j] - b[i][j]) < SUN_MATRIX_TOL for i in range(4) for j in range(4)), (a, b)
        got.GetAttributeAtPath(sun).default = b
    counts = sync_layer(got, want)
    assert not any(counts.values()), (counts, got.ExportToString()[:3000])
    # the same pixels (the file's bytes depend on the zlib build: hython's differs from the venv's)
    from neighborhood.exr import read_rgb
    assert np.array_equal(read_rgb(live_dir / sky.lstrip("./")), read_rgb(fresh_dir / SKY_TEXTURE))
    rs = [dict(Sdf.Layer.OpenAsAnonymous(str(d / SCENE_FILE)).customLayerData)["renderSettings"] for d in (live_dir, fresh_dir)]
    assert rs[0] == rs[1]
    m = [json.loads((d / MANIFEST_FILE).read_text()) for d in (live_dir, fresh_dir)]
    assert m[0]["environment"].pop("sky_texture") == sky.lstrip("./")
    m[1]["environment"].pop("sky_texture")
    assert m[0] == m[1]


@pytest.mark.parametrize("hour", [12.0, 20.25, 22.5])
@pytest.mark.houdini
@pytest.mark.skipif(not HAVE_HYTHON, reason="Houdini (hython) not installed")
def test_live_time_change_equals_a_fresh_export(base_export, tmp_path, hour):
    """Noon, dusk and night (sun down, moon up, lights on) from the base's 3 PM."""
    from neighborhood import live
    fresh = export(tmp_path / "fresh", f"hour={hour}")
    scene = tmp_path / "live"
    shutil.copytree(base_export, scene)
    r = live.apply(scene, {"hour": hour})
    assert set(r["layers"]) == {LAYERS["environment"], SCENE_FILE}
    _env_equal(scene, fresh)


@pytest.mark.sweep
@pytest.mark.houdini
@pytest.mark.skipif(not HAVE_HYTHON, reason="Houdini (hython) not installed")
def test_classify_every_setting(base_export, tmp_path):
    """Every setting changed alone; what it rewrites. Live flags must hold; a structural setting
    that turns out to rewrite only one live layer is reported (it could be made live)."""
    report, wrong = {}, []
    for f in dataclasses.fields(LayoutParams):
        if f.name in ("seed", "map_width", "map_depth"):
            report[f.name] = "structural (the layout itself)"
            continue
        change = one_change(f.name)
        if change is None:
            report[f.name] = "no other valid value"
            continue
        run = run_hython(["-m", "neighborhood_houdini", "generate", "--seed", SEED, *SMALL, "--set", change,
                          "-o", str(tmp_path / f.name)])
        if run.returncode != 0 or "checks ok" not in run.stdout:
            report[f.name] = f"{change}: export refused"
            continue
        diff = changed_files(base_export, tmp_path / f.name)
        shutil.rmtree(tmp_path / f.name)
        report[f.name] = sorted(diff)
        live = f.metadata["live"]
        if live and not diff <= ALLOWED[live]:
            wrong.append(f"{change}: flagged live:{live} but changed {sorted(diff - ALLOWED[live])}")
        if not live and diff and any(diff <= ALLOWED[l] for l in LIVE_LAYERS):
            wrong.append(f"{change}: structural but changed only {sorted(diff)}")
    (tmp_path / "live_classification.json").write_text(json.dumps(report, indent=1, sort_keys=True))
    print("LIVE_CLASSIFICATION", json.dumps(report, sort_keys=True))     # run with -s to keep it
    assert not wrong, "\n".join(wrong)


@pytest.mark.parametrize("month, day", [(10, 15), (6, 21), (12, 21)])
def test_named_times_are_where_the_sun_says(month, day):
    """sun_hours finds each named time where the sun model puts it (to the minute), in order."""
    import datetime
    from neighborhood import live
    from neighborhood.environment import TIMEZONE, YEAR, sun_position
    h = live.sun_hours(month, day)
    assert h["sunrise"] < h["noon"] < h["sunset"] < h["dusk"] < h["night"]
    for name, el in live.SUN_AT.items():
        m = round(h[name] * 60)
        t = datetime.datetime(YEAR, month, day, m // 60, m % 60, tzinfo=TIMEZONE)
        assert abs(sun_position(t)[1] - el) < 0.25, (name, sun_position(t)[1])


def _light_layer(intensity: float, angle: float, tex: str) -> Sdf.Layer:
    layer = Sdf.Layer.CreateAnonymous(".usda")
    sky = Sdf.CreatePrimInLayer(layer, "/World/Environment/Sky")
    sky.specifier, sky.typeName = Sdf.SpecifierDef, "DomeLight"
    Sdf.AttributeSpec(sky, "inputs:intensity", Sdf.ValueTypeNames.Float).default = intensity
    Sdf.AttributeSpec(sky, "inputs:texture:file", Sdf.ValueTypeNames.Asset).default = Sdf.AssetPath(tex)
    sun = Sdf.CreatePrimInLayer(layer, "/World/Environment/Sun")
    sun.specifier, sun.typeName = Sdf.SpecifierDef, "DistantLight"
    Sdf.AttributeSpec(sun, "inputs:angle", Sdf.ValueTypeNames.Float).default = angle
    return layer


def test_sync_layer_matches_the_new_file():
    """A cloud_cover change's light values (Dec 8 case): after sync_layer the open layer equals the file."""
    dst = _light_layer(7980.5, 0.53, "./assets/environment/sky.exr")
    src = _light_layer(10839.3, 7.159, "./assets/environment/sky_f63c.exr")
    n = sync_layer(dst, src)
    assert n["values_set"] == 3 and n["prims_added"] == n["prims_removed"] == 0
    assert dst.ExportToString().split("\n", 2)[2] == src.ExportToString().split("\n", 2)[2]


def test_sync_layer_writes_values_through_the_typed_setter(monkeypatch):
    """Values go through AttributeSpec.default, never SetInfo("default"): in Kit 110 / USD 0.25 SetInfo keeps a
    Python float as a double on a float attr, RTX's typed read fails and the lights go out (mean RGB 91.7 -> 0.0,
    measured on the GPU box Dec 8; docs/HURDLES.md). The Mac's pxr casts either way, so this checks the call."""
    dst = _light_layer(7980.5, 0.53, "./assets/environment/sky.exr")
    src = _light_layer(10839.3, 7.159, "./assets/environment/sky.exr")
    calls = []
    real = Sdf.AttributeSpec.SetInfo
    monkeypatch.setattr(Sdf.AttributeSpec, "SetInfo", lambda self, k, v: (calls.append(k), real(self, k, v))[1])
    sync_layer(dst, src)
    assert "default" not in calls
    assert dst.GetAttributeAtPath("/World/Environment/Sun.inputs:angle").default == pytest.approx(7.159)
