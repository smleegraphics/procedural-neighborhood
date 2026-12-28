"""The stage memo (neighborhood.plan): each stage's result is shared between plans whose
settings agree on that stage's key, and a stage can only read the settings it declares.

Sharing is only safe if shared results are exactly what a fresh build gives and no caller
changes them; the Houdini test runs a full export and then compares the shared plan with a
fresh build, byte for byte.
"""
import copy
import dataclasses
import pickle
import textwrap

import pytest

from neighborhood import plan as P
from neighborhood.params import LayoutParams
from neighborhood.plan import EXPORT_SETTINGS, KEY_FIELDS, STAGES, build_plan, clear_plan_cache, make_plan, plan_stages
from neighborhood.scene import manifest_json

from houdini_run import HAVE_HYTHON, run_hython


def _stub(name: str, reads: frozenset):
    """A cheap stand-in for a stage: deterministic in exactly its declared settings (read through
    the StageSettings guard) and its inputs, so the memo's keys, sharing and re-runs are tested on
    the real stage graph without building geometry."""
    def run(*args):
        inputs, settings = args[:-1], args[-1]
        token = (name, tuple((f, getattr(settings, f)) for f in sorted(reads)), inputs)
        return (token, token) if name == "traffic" else token    # traffic is (households, agents)
    return run


@pytest.fixture
def stub_stages(monkeypatch):
    for name, st in list(STAGES.items()):
        monkeypatch.setitem(STAGES, name, dataclasses.replace(st, run=_stub(name, st.reads)))
    clear_plan_cache()
    yield
    clear_plan_cache()             # no stub results left in the shared memo for later tests


def test_a_shared_partly_reused_plan_equals_a_fresh_build_and_readers_leave_it_alone():
    """The real stages: a plan whose upstream stages come from the memo (an `hour` change re-runs
    only environment: the surroundings carry un-hazed colours) pickles the same as a fresh build, and writing the
    manifest leaves the shared plan unchanged. (Every stage's own determinism is tested in its
    module; the Houdini test below checks a full export leaves the shared plan unchanged.)"""
    clear_plan_cache()
    base = LayoutParams(seed=7)
    a = make_plan(base)
    before = pickle.dumps(a)
    assert make_plan(LayoutParams(seed=7)).yards is a.yards               # equal settings share
    manifest_json(a)
    assert pickle.dumps(a) == before                                      # readers leave it alone
    P.runs.clear()
    changed = dataclasses.replace(base, hour=9.0)
    plan = make_plan(changed)
    assert set(P.runs) == {"environment"}
    assert pickle.dumps(plan) == pickle.dumps(build_plan(changed))


def test_stages_are_in_chain_order_and_every_setting_is_read_by_some_stage():
    seen = []
    for name, st in STAGES.items():
        assert set(st.inputs) <= set(seen), name
        seen.append(name)
    fields = {f.name for f in dataclasses.fields(LayoutParams)}
    stage_reads = set().union(*(st.reads for st in STAGES.values()))
    assert stage_reads | EXPORT_SETTINGS == fields and not stage_reads & EXPORT_SETTINGS


def _another(value):
    """A different valid value of a setting's type."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, str):
        return value + "_x"
    return value + 1 if isinstance(value, int) else value + 0.125


@pytest.mark.parametrize("field", sorted(set().union(*(st.reads for st in STAGES.values()))))
def test_a_change_reruns_exactly_the_stages_keyed_on_it(stub_stages, field):
    """Every setting a stage reads (stubbed stages: the memo, not the geometry)."""
    base = LayoutParams(seed=7)
    make_plan(base)
    P.runs.clear()
    changed = copy.copy(base)       # set past validation: any other value will do for the stubs
    object.__setattr__(changed, field, _another(getattr(base, field)))
    plan = make_plan(changed)
    assert set(P.runs) == {name for name in STAGES if field in KEY_FIELDS[name]}
    assert pickle.dumps(plan) == pickle.dumps(build_plan(changed))


def test_a_stage_reading_an_undeclared_setting_fails(stub_stages, monkeypatch):
    """The guard that keeps the declared settings honest: reading anything else raises."""
    st = STAGES["ground"]
    monkeypatch.setitem(STAGES, "ground", dataclasses.replace(st, run=lambda *a: a[-1].pool_share))
    with pytest.raises(AttributeError, match="'ground' reads setting 'pool_share'"):
        build_plan(LayoutParams(seed=7))


def test_plan_stages_runs_only_what_is_asked_for(stub_stages):
    r = plan_stages(LayoutParams(seed=7), ("net", "lots"))
    assert set(r) == {"net", "lots"} and set(P.runs) == {"net", "lots"}


def test_clear_drops_shared_results(stub_stages):
    a = make_plan(LayoutParams(seed=7))
    assert make_plan(LayoutParams(seed=7)).yards is a.yards
    clear_plan_cache()
    assert make_plan(LayoutParams(seed=7)).yards is not a.yards


@pytest.mark.houdini
@pytest.mark.skipif(not HAVE_HYTHON, reason="Houdini (hython) not installed")
def test_a_full_export_leaves_the_shared_plan_unchanged(tmp_path):
    """Every Houdini stage and the export read the shared plan; afterwards it still pickles to
    the same bytes as a fresh build, and asking for it again runs no stage."""
    code = textwrap.dedent(f"""
        import json, pickle
        from pathlib import Path
        from neighborhood_houdini.__main__ import DEMO_HIP, generate
        from neighborhood.params import LayoutParams
        from neighborhood import plan as P
        problems = generate(DEMO_HIP, {{"seed": "7"}}, Path({str(tmp_path)!r}))
        p = LayoutParams.from_dict(json.loads(Path({str(tmp_path)!r}, "manifest.json").read_text())["params"])
        P.runs.clear()
        shared = P.make_plan(p)
        print("HIT", not P.runs)
        print("SAME", pickle.dumps(shared) == pickle.dumps(P.build_plan(p)))
        print("PROBLEMS", len(problems))
    """)
    run = run_hython(["-c", code], timeout=900)
    out = run.stdout
    assert run.returncode == 0, out + run.stderr
    assert "HIT True" in out and "SAME True" in out and "PROBLEMS 0" in out, out + run.stderr
