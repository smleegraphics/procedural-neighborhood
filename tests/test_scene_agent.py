"""Scene agent (python/scene_agent, isaac/exts/neighborhood.agent): config and topologies, tool routing,
the agent loop, scene hand-off and the reload watchdog. No GPU, no Houdini, no API key: Isaac is the
fake server (the extension's own channel code with fake handlers), Houdini and rsync are mocked, and
the model is a scripted fake client.
"""
from __future__ import annotations

import base64
import json
import subprocess
import types
from pathlib import Path

import pytest
from pxr import Sdf, Usd, UsdGeom, UsdLux

from scene_agent import config as cfgmod
from scene_agent import scenes, sync
from scene_agent.fake_isaac import FakeIsaac
from scene_agent.loop import Agent, tool_result_block
from scene_agent.tools import Session, ToolResult, load_tool_specs

REPO = Path(__file__).resolve().parents[1]
TOPOLOGIES = REPO / "agent" / "topologies"


# ---------------------------------------------------------------- fixtures

def make_scene(d: Path, hour: str = "15:00", homes: bytes = b"homes v1", shutter: float = 1000.0) -> Path:
    """A tiny export: scene.usda (environment sublayer + Isaac exposure), environment.usda with a sky
    texture, a homes layer, manifest.json with two lots of cameras."""
    d.mkdir(parents=True)
    (d / "assets" / "environment").mkdir(parents=True)
    (d / "assets" / "environment" / "sky.exr").write_bytes(f"sky at {hour}".encode())
    env = Usd.Stage.CreateNew(str(d / "environment.usda"))
    sky = UsdLux.DomeLight.Define(env, "/World/Environment/Sky")
    sky.CreateTextureFileAttr().Set(Sdf.AssetPath("./assets/environment/sky.exr"))
    env.GetRootLayer().Save()
    (d / "homes.usdc").write_bytes(homes)
    sec = Usd.Stage.CreateNew(str(d / "security.usdc"))
    for lot in (41, 42):
        for n in ("FrontDoor", "Drive", "Back"):
            cam = UsdGeom.Camera.Define(sec, f"/World/Lots/Lot_{lot:04d}/Cameras/{n}")
            cam.CreateFocalLengthAttr(1.6166)
            cam.CreateHorizontalApertureAttr(5.6)
    sec.GetRootLayer().Save()
    root = Sdf.Layer.CreateNew(str(d / "scene.usda"))
    root.subLayerPaths.append("./environment.usda")
    root.customLayerData = {"renderSettings": {"rtx:post:tonemap:cameraShutter": shutter}}
    root.Save()
    lots = []
    for lot in (41, 42):
        cams = {n: {"prim": f"/World/Lots/Lot_{lot:04d}/Cameras/{n}", "guards": [g], "coverage_pct": 50.0, "covered": True,
                    "position": [lot, 0.0, 2.6], "sensor": {"label": "2 MP"}}
                for n, g in (("FrontDoor", "FrontDoor"), ("Drive", "Drive"), ("Back", "Patio"))}
        lots.append({"id": lot, "kind": "street_front", "road": 1, "cameras": cams, "house": {"style": "colonial"}})
    (d / "manifest.json").write_text(json.dumps({"lots": lots, "environment": {"local_time": hour},
                                                 "params": {"seed": 3, "hour": 15.0}}))
    return d


@pytest.fixture
def fake():
    f = FakeIsaac(port=0).start()
    yield f
    f.stop()


def cfg_with(tmp_path, *sets, topology: str | None = None) -> cfgmod.Config:
    return cfgmod.load(TOPOLOGIES / topology if topology else None, env={},
                       overrides=[f"scenes.dir={tmp_path / 'scenes'}", f"scenes.presets_dir={tmp_path / 'presets'}",
                                  f"agent.image_dir={tmp_path / 'images'}", "agent.warm_plan=false", *sets])


def fake_isaac_cfg(tmp_path, fake, *sets):
    return cfg_with(tmp_path, "isaac.backend=kit", f"isaac.port={fake.port}", "sync.mode=shared",
                    "isaac.load_timeout_s=3", "isaac.hang_after_s=1", "isaac.restart_wait_s=5", *sets)


def quiet(*_a, **_k):
    pass


# ---------------------------------------------------------------- config and topologies

@pytest.mark.parametrize("name, generator, isaac, mode", [
    ("one_machine.toml", True, True, "shared"),
    ("mac_remote_isaac.toml", True, True, "rsync"),
    ("isaac_only.toml", False, True, "shared"),
    ("houdini_only.toml", True, False, "none"),
])
def test_topology_files_parse(name, generator, isaac, mode):
    c = cfgmod.load(TOPOLOGIES / name, env={})
    assert (c.has_generator, c.has_isaac, c["sync"]["mode"]) == (generator, isaac, mode)
    assert c["agent"]["model"] == "claude-opus-5-5"


def test_env_and_cli_overrides_in_order():
    c = cfgmod.load(TOPOLOGIES / "mac_remote_isaac.toml", env={"NBHD_AGENT_ISAAC_PORT": "9001"},
                    overrides=["isaac.load_timeout_s=30"])
    assert c["isaac"]["port"] == 9001 and c["isaac"]["load_timeout_s"] == 30.0
    c = cfgmod.load(TOPOLOGIES / "mac_remote_isaac.toml", env={"NBHD_AGENT_ISAAC_PORT": "9001"},
                    overrides=["isaac.port=9002"])
    assert c["isaac"]["port"] == 9002


@pytest.mark.parametrize("sets, message", [
    (["generator.backend=maya"], "choose one of"),
    (["isaac.port=abc"], "is not a int"),
    (["isaac.colour=red"], "unknown setting"),
    (["isaac.backend=kit", "sync.mode=rsync"], "needs sync.remote"),
    (["sync.mode=shared"], "nothing to sync to"),
    (["isaac"], "section.key=value"),
])
def test_bad_config_is_explained(sets, message):
    with pytest.raises(cfgmod.ConfigError, match=message):
        cfgmod.load(None, env={}, overrides=sets)


def test_credentials_never_in_config():
    for p in TOPOLOGIES.glob("*.toml"):
        text = p.read_text().lower()
        assert "api_key" not in text and "sk-ant" not in text
    assert "api_key" not in json.dumps(cfgmod.DEFAULTS).lower()


# ---------------------------------------------------------------- which tools are on

def enabled(tmp_path, topology, *sets, make_dirs=True):
    if make_dirs:
        (tmp_path / "scenes").mkdir(exist_ok=True)
        (tmp_path / "presets").mkdir(exist_ok=True)
    c = cfg_with(tmp_path, *sets, topology=topology)
    s = Session(c, avail=cfgmod.availability(c, check_files=False) if not make_dirs else None, log=quiet)
    return {t["name"] for t in s.enabled()}, s.disabled()


def test_houdini_only_has_no_live_tools(tmp_path):
    on, off = enabled(tmp_path, "houdini_only.toml", f"generator.hython={subprocess.__file__}")
    assert {"generate", "render", "set_camera", "list_settings", "list_cameras", "find_lots", "list_presets"} <= on
    assert {"show_camera", "set_visible", "fly"} <= set(off)
    assert "set_time_of_day" in on                                # live: rewrites the scene's files here
    assert "no Isaac Sim configured" in off["fly"]


def test_isaac_only_has_no_generate(tmp_path):
    on, off = enabled(tmp_path, "isaac_only.toml")
    assert {"show_camera", "set_visible", "fly", "set_camera", "load_scene"} <= on
    assert "generate" in off and "Houdini" in off["generate"]


def test_missing_hython_is_the_reason(tmp_path):
    on, off = enabled(tmp_path, "one_machine.toml", "generator.hython=/nope/hython")
    assert "generate" not in on and "/nope/hython not found" in off["generate"]
    assert "render" in on                                 # Isaac still renders


def test_no_scenes_folder_turns_off_scene_tools(tmp_path):
    c = cfg_with(tmp_path, topology="houdini_only.toml")
    s = Session(c, log=quiet)
    assert "list_streets" in s.disabled() and "does not exist" in s.disabled()["list_streets"]


def test_every_tool_has_a_handler_and_a_clean_schema():
    specs = load_tool_specs()
    names = [t["name"] for t in specs]
    assert len(names) == len(set(names))
    for t in specs:
        assert hasattr(Session, f"t_{t['name']}"), t["name"]
        assert set(t["backends"]) <= {"local", "presets", "generator", "isaac", "core"}
        assert set(t.get("requires", [])) <= {"live"}
        sch = t["input_schema"]
        assert sch["type"] == "object" and sch["additionalProperties"] is False
        assert set(sch.get("required", [])) <= set(sch["properties"])


def test_unavailable_tool_call_says_why(tmp_path):
    c = cfg_with(tmp_path, topology="houdini_only.toml")
    r = Session(c, log=quiet).call("fly", {"waypoints": [[0, 0, 3], [1, 0, 3]]})
    assert r.is_error and "no Isaac Sim configured" in r.data["error"]


# ---------------------------------------------------------------- B: against the fake Isaac

def test_explore_beats_against_fake_isaac(tmp_path, fake):
    make_scene(tmp_path / "scenes" / "seed3")
    s = Session(fake_isaac_cfg(tmp_path, fake), log=quiet)
    r = s.call("load_scene", {"scene": "seed3"})
    assert not r.is_error and r.data["isaac"]["opened"].endswith("seed3/scene.usda")
    cams = s.call("list_cameras", {"lot": 42}).data["cameras"]
    assert [c["name"] for c in cams] == ["Back", "Drive", "FrontDoor"]
    back = s.call("describe_camera", {"camera": "/World/Lots/Lot_0042/Cameras/Back"}).data
    assert back["guards"] == ["Patio"] and back["sensor"] == "2 MP"
    shot = s.call("show_camera", {"camera": "/World/Lots/Lot_0042/Cameras/Back"})
    assert shot.images and shot.images[0].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert not s.call("set_visible", {"group": "traffic", "visible": False}).is_error
    assert fake.state["hidden"] == {"traffic"}
    r = s.call("fly", {"waypoints": [[0, 0, 3], [50, 0, 3], [50, 50, 3]], "seconds_per_leg": 1})
    assert not r.is_error and r.data["frames"] == 120 and r.images
    bad = s.call("show_camera", {"camera": "/World/Nope"})
    assert bad.is_error and "no camera" in bad.data["error"]


def test_live_camera_change_reaches_the_open_scene(tmp_path, fake, monkeypatch):
    """set_camera: live.apply rewrites the security layer here (stand-in below; tests/test_live.py
    checks the real one against exports), Isaac syncs its open layer in place, a picture comes back."""
    scene = make_scene(tmp_path / "scenes" / "seed3")
    from neighborhood import live

    def apply(sc, changes):                              # what live.apply does to the files, for a 2.5 mm lens
        layer = Sdf.Layer.FindOrOpen(str(sc / "security.usdc"))
        for lot in (41, 42):
            for n in ("FrontDoor", "Drive", "Back"):
                layer.GetAttributeAtPath(f"/World/Lots/Lot_{lot:04d}/Cameras/{n}.focalLength").default = 2.5
        layer.Save()
        m = json.loads((sc / "manifest.json").read_text())
        for l in m["lots"]:
            for c in l["cameras"].values():
                c["coverage_pct"], c["covered"] = 40.0, False
        (sc / "manifest.json").write_text(json.dumps(m))
        return {"params": changes, "layers": ["security.usdc"], "manifest": ["lots[].cameras"]}

    monkeypatch.setattr(live, "apply", apply)
    s = Session(fake_isaac_cfg(tmp_path, fake), log=quiet)
    s.call("load_scene", {"scene": "seed3"})
    s.call("show_camera", {"camera": "/World/Lots/Lot_0042/Cameras/Back"})
    r = s.call("set_camera", {"fov": 112.0})
    assert not r.is_error, r.data
    assert r.data["params"] == {"camera_fov": 112.0} and r.images
    assert r.data["coverage"] == {"before": {"cameras": 6, "mean_coverage_pct": 50.0, "below_minimum": 0},
                                  "after": {"cameras": 6, "mean_coverage_pct": 40.0, "below_minimum": 6}}
    assert r.data["isaac"]["layers"]["security.usdc"]["values_set"] == 6       # six values, nothing resynced
    assert fake.layers["security.usdc"].GetAttributeAtPath(
        "/World/Lots/Lot_0042/Cameras/Back.focalLength").default == pytest.approx(2.5)
    assert fake.log[-2]["cmd"] == "refresh_layers"
    bad = s.call("set_camera", {})
    assert bad.is_error and "nothing to change" in bad.data["error"]


def test_structural_change_is_refused_live(tmp_path):
    from neighborhood import live
    with pytest.raises(ValueError, match="not live.*seed"):
        live.check_live({"seed": 4, "camera_fov": 115.0})
    live.check_live({"camera_fov": 115.0, "camera_height": 2.4, "camera_sensor": "4mp_2p8mm"})


def test_list_settings_marks_live_and_structural(tmp_path):
    s = Session(cfg_with(tmp_path, topology="houdini_only.toml"), log=quiet)
    rows = {r["name"]: r for r in s.call("list_settings", {}).data["settings"]}
    assert rows["camera_fov"]["change"] == "live:security" and rows["hour"]["change"] == "live:environment"
    assert rows["seed"]["change"] == "structural" and rows["home_density"]["change"] == "structural"
    live_only = s.call("list_settings", {"kind": "live"}).data["settings"]
    assert {r["name"] for r in live_only} == {"camera_fov", "camera_sensor", "camera_height", "hour", "month", "day", "night_lights",
                                              "cloud_cover"}


def test_reload_hang_restarts_isaac(tmp_path, fake):
    make_scene(tmp_path / "scenes" / "seed3")
    restarts = []

    def run(cmd, **kw):                       # the restart command: here, the fake's own restart
        restarts.append(cmd)
        scene = cmd.split("--scene ")[1].strip("'")
        fake.restart(scene)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    c = fake_isaac_cfg(tmp_path, fake, "isaac.restart_cmd=restart-isaac --scene {scene}")
    s = Session(c, run=run, log=quiet)
    fake.hang_on = "seed3"
    r = s.call("load_scene", {"scene": "seed3"})
    assert not r.is_error, r.data
    assert r.data["isaac"]["how"] == "restarted Isaac with the scene" and "hung" in r.data["isaac"]["why"]
    assert restarts and restarts[0].startswith("restart-isaac --scene ")
    fake.hang_on = None
    assert not s.call("show_camera", {"camera": "/World/Lots/Lot_0041/Cameras/FrontDoor"}).is_error


def test_reload_hang_without_restart_cmd_explains(tmp_path, fake):
    make_scene(tmp_path / "scenes" / "seed3")
    s = Session(fake_isaac_cfg(tmp_path, fake), log=quiet)
    fake.hang_on = "seed3"
    r = s.call("load_scene", {"scene": "seed3"})
    assert r.is_error and "hung" in r.data["error"] and "--enable neighborhood.agent" in r.data["error"]


def test_slow_load_is_not_called_a_hang(tmp_path):
    f = FakeIsaac(port=0, slow_open_s=2.5).start()
    try:
        make_scene(tmp_path / "scenes" / "seed3")
        s = Session(fake_isaac_cfg(tmp_path, f, "isaac.load_timeout_s=1", "isaac.hang_after_s=30"), log=quiet)
        r = s.call("load_scene", {"scene": "seed3"})
        assert r.is_error and "still loading" in r.data["error"]
    finally:
        f.stop()


def test_isaac_down_is_explained(tmp_path):
    make_scene(tmp_path / "scenes" / "seed3")
    c = cfg_with(tmp_path, "isaac.backend=kit", "isaac.port=1", "isaac.connect_timeout_s=1")
    r = Session(c, log=quiet).call("show_camera", {"camera": "/World/Lots/Lot_0041/Cameras/Back"})
    assert r.is_error and "not reachable" in r.data["error"] and "ssh tunnel" in r.data["error"]


# ---------------------------------------------------------------- A and the hand-off

def test_generate_syncs_and_loads(tmp_path, fake):
    (tmp_path / "presets").mkdir()
    (tmp_path / "presets" / "postwar_culdesacs_dusk.json").write_text(json.dumps(
        {"description": "postwar", "settings": {"road_network": "postwar", "home_density": 1.3}}))
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        if "generate" in cmd:
            make_scene(Path(cmd[cmd.index("-o") + 1]))
        return subprocess.CompletedProcess(cmd, 0, "ok\n", "")

    c = fake_isaac_cfg(tmp_path, fake, "generator.backend=hython", f"generator.hython={subprocess.__file__}")
    s = Session(c, run=run, log=quiet)
    r = s.call("generate", {"preset": "postwar_culdesacs_dusk", "seed": 21, "settings": {"home_density": 1.6}})
    assert not r.is_error, r.data
    gen = calls[0]
    assert gen[1:4] == ["-m", "neighborhood_houdini", "generate"]
    assert "home_density=1.6" in gen and "road_network=postwar" in gen and "seed=21" in gen
    assert r.data["generated"] == "postwar_culdesacs_dusk_21"
    assert fake.state["scene"].endswith("postwar_culdesacs_dusk_21/scene.usda")


def test_rsync_hand_off(tmp_path):
    scene = make_scene(tmp_path / "scenes" / "seed3")
    c = cfg_with(tmp_path, "isaac.backend=kit", "sync.mode=rsync", "sync.remote=gpu", "sync.remote_dir=/home/u/isaac/scenes",
                 "sync.isaac_dir=/work/scenes")
    assert sync.isaac_path(c, scene) == "/work/scenes/seed3/scene.usda"
    seen = []
    out = sync.push(c, scene, run=lambda cmd, **kw: seen.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    assert seen[0][0] == "rsync" and seen[0][-1] == "gpu:/home/u/isaac/scenes/seed3/" and out["isaac_path"].startswith("/work")
    with pytest.raises(sync.SyncError, match="rsync to gpu failed"):
        sync.push(c, scene, run=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 23, "", "permission denied"))
    shared = cfg_with(tmp_path, "isaac.backend=kit", "sync.mode=shared")
    assert sync.isaac_path(shared, scene) == str(scene.resolve() / "scene.usda")


def test_karma_render_without_isaac(tmp_path):
    make_scene(tmp_path / "scenes" / "seed3")
    def run(cmd, **kw):
        Path(cmd[4]).write_bytes(b"\x89PNG\r\n\x1a\nfake")
        return subprocess.CompletedProcess(cmd, 0, "", "")
    c = cfg_with(tmp_path, topology="houdini_only.toml")
    s = Session(c, run=run, log=quiet)
    s.call("load_scene", {"scene": "seed3"})
    r = s.call("render", {"camera": "/World/Lots/Lot_0042/Cameras/Back"})
    assert not r.is_error and r.data["renderer"] == "Karma" and r.images


# ---------------------------------------------------------------- the agent loop (scripted fake model)

def block(**kw):
    return types.SimpleNamespace(**kw)


class FakeModel:
    """Returns scripted responses; records each request."""

    def __init__(self, script):
        self.script, self.requests = list(script), []
        self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(create=self.create))

    def create(self, **req):
        self.requests.append(json.loads(json.dumps(req, default=lambda o: o.__dict__)))
        return self.script.pop(0)


def test_agent_loop_runs_tools_and_returns_images(tmp_path, fake):
    make_scene(tmp_path / "scenes" / "seed3")
    s = Session(fake_isaac_cfg(tmp_path, fake), log=quiet)
    s.call("load_scene", {"scene": "seed3"})
    model = FakeModel([
        block(stop_reason="tool_use", content=[
            block(type="text", text="Looking."),
            block(type="tool_use", id="t1", name="list_cameras", input={"lot": 42}),
            block(type="tool_use", id="t2", name="show_camera", input={"camera": "/World/Lots/Lot_0042/Cameras/Back"}),
            block(type="tool_use", id="t3", name="generate", input={"preset": "x"})]),
        block(stop_reason="end_turn", content=[block(type="text", text="That's the patio camera.")]),
    ])
    said = []
    agent = Agent(s, client=model, on_text=said.append)
    assert agent.ask("Show me the backyard camera at Lot 42") == "That's the patio camera."
    req = model.requests[0]
    assert req["model"] == "claude-opus-5-5" and req["thinking"] == {"type": "adaptive"}
    assert "generate" not in {t["name"] for t in req["tools"]}            # isaac-only session: no Houdini
    assert "tool off: generate: no Houdini configured" in req["system"]       # the model can tell the user why
    results = model.requests[1]["messages"][-1]
    assert results["role"] == "user" and [b["tool_use_id"] for b in results["content"]] == ["t1", "t2", "t3"]
    show = results["content"][1]["content"]
    assert show[1]["type"] == "image" and base64.b64decode(show[1]["source"]["data"])[:4] == b"\x89PNG"
    assert results["content"][2]["is_error"] is True and "Houdini" in results["content"][2]["content"][0]["text"]
    assert said == ["Looking.", "That's the patio camera."]


def test_agent_loop_stops_on_refusal_and_turn_cap(tmp_path):
    c = cfg_with(tmp_path, "agent.max_turns=2", topology="houdini_only.toml")
    s = Session(c, log=quiet)
    said = []
    Agent(s, client=FakeModel([block(stop_reason="refusal", content=[])]), on_text=said.append).ask("x")
    assert said == ["(the model declined this request)"]
    loop = [block(stop_reason="tool_use", content=[block(type="tool_use", id=f"t{i}", name="list_presets", input={})])
            for i in range(2)]
    said = []
    Agent(s, client=FakeModel(loop), on_text=said.append).ask("x")
    assert said[-1] == "(stopped after 2 model calls)"


def test_tool_result_block_shapes(tmp_path):
    png = tmp_path / "a.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n")
    b = tool_result_block("id1", ToolResult({"x": 1}, [png]))
    assert b["type"] == "tool_result" and b["content"][0] == {"type": "text", "text": '{"x": 1}'}
    assert b["content"][1]["source"]["media_type"] == "image/png" and "is_error" not in b


# ---------------------------------------------------------------- streets and corner lots from the plan

def test_streets_and_corner_lots_from_the_plan(tmp_path):
    """A manifest's params rebuild the plan: street ends and corner lots for the fly and corner-lot beats."""
    from neighborhood.params import LayoutParams
    from neighborhood.plan import stage_result
    from scene_agent import plan_data
    p = LayoutParams(seed=3, road_network="postwar")
    lots = stage_result(p, "lots")
    d = tmp_path / "s"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({"params": p.to_dict(), "streets": [],
                                                 "lots": [{"id": l.id, "kind": l.kind, "road": l.road} for l in lots]}))
    st = plan_data.streets(d, height=4.0)
    assert any(s["class"] == "arterial" for s in st)
    assert any(s["end"]["kind"] == "cul-de-sac" for s in st)
    assert all(w[2] == 4.0 and len(w) == 3 for s in st for w in s["waypoints_start_to_end"])
    corners = plan_data.lots(d, corner=True)
    assert corners and all(len(c["roads"]) >= 2 for c in corners)
    assert len(corners) < len(lots)
    from scene_agent.rehearse import route_to_culdesac
    route = route_to_culdesac(st)
    assert len(route) >= 2
    bad = json.loads((d / "manifest.json").read_text())
    bad["lots"][0]["kind"] = "estate" if bad["lots"][0]["kind"] != "estate" else "flag"
    e = tmp_path / "e"
    e.mkdir()
    (e / "manifest.json").write_text(json.dumps(bad))
    with pytest.raises(plan_data.PlanMismatch, match="different code"):
        plan_data.streets(e)


def test_attach_reuses_the_scene_isaac_has_open(tmp_path, fake):
    """`scene_agent tool --scene X` (Session.attach): if Isaac already has X open it is not reopened
    (a reopen resets hidden groups, the camera and a fly); another scene open -> it loads X."""
    make_scene(tmp_path / "scenes" / "seed3")
    make_scene(tmp_path / "scenes" / "seed4")
    s = Session(fake_isaac_cfg(tmp_path, fake), log=quiet)
    s.call("load_scene", {"scene": "seed3"})
    s.call("set_visible", {"group": "traffic", "visible": False})
    opens = lambda: sum(e["cmd"] == "open_scene" for e in fake.log)
    assert opens() == 1
    s2 = Session(fake_isaac_cfg(tmp_path, fake), log=quiet)          # a fresh one-off call
    r = s2.attach("seed3")
    assert opens() == 1 and r["isaac"]["how"].startswith("already open"), r
    assert s2.scene.name == "seed3"
    s2.attach("seed4")
    assert opens() == 2


def test_night_on_a_scene_without_night_lights_says_so(tmp_path, fake):
    """A scene exported before the night system only darkens after dark: set_time_of_day says so
    (and how to get them: re-export) instead of silently showing no lights. By day: no note."""
    make_scene(tmp_path / "scenes" / "seed3")                   # the fixture has no Glow material
    s = Session(fake_isaac_cfg(tmp_path, fake), log=quiet)
    s.call("load_scene", {"scene": "seed3"})
    from neighborhood import live
    assert not live.has_night_lights(tmp_path / "scenes" / "seed3")
    night = s.call("set_time_of_day", {"at": "night"})
    assert not night.is_error, night.data
    assert next(iter(night.data)) == "warning"                 # first in the result
    assert "without the night lights" in night.data["warning"]
    day = s.call("set_time_of_day", {"hour": 12.0})
    assert "warning" not in day.data


def test_a_live_change_never_syncs_the_root_layer(tmp_path):
    """Kit's open root layer also holds what Kit authors at runtime (the viewport's render product
    under /Render). Syncing it to scene.usda on disk deleted that and crashed RTX (Dec 8, 4 of 8
    night switches). refresh_files leaves the root layer alone and hands back its render settings."""
    from nbhd_agent.layer_sync import refresh_files
    root_file = tmp_path / "scene.usda"
    disk = Sdf.Layer.CreateNew(str(root_file))
    disk.customLayerData = {"renderSettings": {"rtx:post:tonemap:cameraShutter": 1013.6}}
    disk.Save()
    open_root = Sdf.Layer.FindOrOpen(str(root_file))
    Sdf.CreatePrimInLayer(open_root, "/Render/OmniverseKit/HydraTextures/ViewportTexture_0")   # Kit's, at runtime
    disk2 = Sdf.Layer.OpenAsAnonymous(str(root_file))
    disk2.customLayerData = {"renderSettings": {"rtx:post:tonemap:cameraShutter": 0.161}}
    disk2.Export(str(root_file))                                   # the live change rewrites the file
    out = refresh_files({"scene.usda": open_root}, ["scene.usda"], root="scene.usda")
    assert open_root.GetPrimAtPath("/Render/OmniverseKit/HydraTextures/ViewportTexture_0")
    assert out["scene.usda"]["settings_only"]
    assert out["scene.usda"]["fresh"].customLayerData["renderSettings"]["rtx:post:tonemap:cameraShutter"] == 0.161


def test_a_change_that_adds_or_removes_prims_is_structural(tmp_path):
    """structural_changes: a dry run on copies says which rewritten layers would add or remove
    prims (a light appearing at sunrise cost RTX +3.3 GB at once on the L4, Dec 8): those reopen.
    Value changes don't; the open layer is never touched by the check."""
    from nbhd_agent.layer_sync import structural_changes
    f = tmp_path / "environment.usda"
    disk = Sdf.Layer.CreateNew(str(f))
    sun = Sdf.CreatePrimInLayer(disk, "/World/Environment/Sun")
    Sdf.AttributeSpec(sun, "inputs:intensity", Sdf.ValueTypeNames.Float).default = 1.0
    disk.Save()
    open_env = Sdf.Layer.OpenAsAnonymous(str(f))
    disk.GetAttributeAtPath("/World/Environment/Sun.inputs:intensity").default = 2.0
    disk.Save()
    assert structural_changes({"environment.usda": open_env}, ["environment.usda"], paths={"environment.usda": f}) == []
    Sdf.CreatePrimInLayer(disk, "/World/Environment/Moon")
    disk.Save()
    assert structural_changes({"environment.usda": open_env}, ["environment.usda"], paths={"environment.usda": f}) == ["environment.usda"]
    assert not open_env.GetPrimAtPath("/World/Environment/Moon")          # dry run only
    assert open_env.GetAttributeAtPath("/World/Environment/Sun.inputs:intensity").default == 1.0
