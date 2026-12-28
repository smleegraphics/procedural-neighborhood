"""Scene agent command line (README, "Scene agent").

    PYTHONPATH=python .venv/bin/python -m scene_agent status   --config agent/topologies/mac_remote_isaac.toml
    PYTHONPATH=python .venv/bin/python -m scene_agent chat     --config ... [--prompt "..."] [--fake-isaac]
    PYTHONPATH=python .venv/bin/python -m scene_agent tool     --config ... list_cameras '{"lot": 42}'
    PYTHONPATH=python .venv/bin/python -m scene_agent rehearse --config ... --scene SCENE   (demo beats, no model, fake Isaac)
    PYTHONPATH=python .venv/bin/python -m scene_agent fake-isaac [--port 8899] [--hang-on NAME]
"""
from __future__ import annotations

import argparse
import json
import sys

from . import config as config_mod
from .tools import Session, ToolResult


def _cfg(a, extra: list[str] = ()) -> config_mod.Config:
    return config_mod.load(a.config, overrides=list(a.set) + list(extra))


def _print_tool(name: str, args: dict, r: ToolResult) -> None:
    flag = "ERROR " if r.is_error else ""
    text = json.dumps(r.data, default=str)
    print(f"  [{flag}{name} {json.dumps(args)[:120]}] {text[:300]}{'...' if len(text) > 300 else ''}")
    for p in r.images:
        print(f"    image: {p}")


def _start_fake(a, cfg_over: list[str]):
    from .fake_isaac import FakeIsaac
    fake = FakeIsaac(port=0, hang_on=getattr(a, "hang_on", None)).start()
    cfg_over += ["isaac.backend=kit", "isaac.host=127.0.0.1", f"isaac.port={fake.port}", "sync.mode=shared", "sync.isaac_dir=",
                 f"isaac.restart_cmd={sys.executable} -m scene_agent fake-isaac-restart --port {fake.port} --scene {{scene}}",
                 "isaac.restart_wait_s=20", "isaac.load_timeout_s=8", "isaac.hang_after_s=3"]
    print(f"(rehearsal: fake Isaac on 127.0.0.1:{fake.port}; pictures are placeholder cards)")
    return fake


def cmd_status(a) -> int:
    cfg = _cfg(a)
    s = Session(cfg)
    print(s.describe_topology())
    if cfg.has_isaac:
        try:
            print("isaac ping:", s.isaac.ping())
        except Exception as e:  # noqa: BLE001
            print(f"isaac ping: FAILED: {e}")
    return 0


def cmd_tool(a) -> int:
    over: list[str] = []
    fake = _start_fake(a, over) if a.fake_isaac else None
    s = Session(_cfg(a, over))
    if a.scene:
        print(s.attach(a.scene))                      # reuses the scene if Isaac has it open
    r = s.call(a.name, json.loads(a.args or "{}"))
    _print_tool(a.name, json.loads(a.args or "{}"), r)
    if fake:
        fake.stop()
    return 1 if r.is_error else 0


def cmd_chat(a) -> int:
    from .loop import Agent
    over: list[str] = []
    fake = _start_fake(a, over) if a.fake_isaac else None
    s = Session(_cfg(a, over))
    print(s.describe_topology(), "\n")
    if a.scene:
        r = s.call("load_scene", {"scene": a.scene})
        _print_tool("load_scene", {"scene": a.scene}, r)
    agent = Agent(s, on_text=lambda t: print(f"\nagent> {t}\n"), on_tool=_print_tool)
    prompts = a.prompt or []
    try:
        if prompts:
            for p in prompts:
                print(f"you> {p}")
                agent.ask(p)
        else:
            while True:
                try:
                    p = input("you> ").strip()
                except EOFError:
                    break
                if p in ("quit", "exit"):
                    break
                if p:
                    agent.ask(p)
    finally:
        if fake:
            fake.stop()
    return 0


def cmd_rehearse(a) -> int:
    from .rehearse import rehearse
    return rehearse(a)


def cmd_fake_isaac(a) -> int:
    from .fake_isaac import serve_forever
    serve_forever(a.port, a.hang_on, a.slow_open)
    return 0


def cmd_fake_restart(a) -> int:
    from .isaac_client import IsaacClient
    r = IsaacClient("127.0.0.1", a.port).request("__restart__", timeout_s=10, scene=a.scene)
    print(r)
    return 0 if r.get("ok") else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scene_agent")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--config", help="agent TOML (agent/topologies/*.toml); default: built-in defaults")
        p.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
        return p

    common(sub.add_parser("status", help="what runs where, which tools are on, is Isaac reachable"))
    t = common(sub.add_parser("tool", help="call one tool directly (no model)"))
    t.add_argument("name")
    t.add_argument("args", nargs="?", help="JSON arguments")
    t.add_argument("--scene", help="load this scene first")
    t.add_argument("--fake-isaac", action="store_true")
    c = common(sub.add_parser("chat", help="talk to the agent (needs your Anthropic credentials)"))
    c.add_argument("--prompt", action="append", help="send these prompts in order, then exit")
    c.add_argument("--scene", help="load this scene first")
    c.add_argument("--fake-isaac", action="store_true", help="rehearsal: a fake Isaac in this process")
    c.add_argument("--hang-on", help="with --fake-isaac: opening a scene whose path contains this hangs")
    r = common(sub.add_parser("rehearse", help="run the demo beats' tool calls against a fake Isaac (no model)"))
    r.add_argument("--scene", required=True)
    r.add_argument("--generate", action="store_true", help="beat 4 really runs Houdini (minutes); default: skipped")
    f = sub.add_parser("fake-isaac", help="serve a fake Isaac for rehearsals")
    f.add_argument("--port", type=int, default=8899)
    f.add_argument("--hang-on")
    f.add_argument("--slow-open", type=float, default=0.0)
    fr = sub.add_parser("fake-isaac-restart", help="the fake Isaac's restart command")
    fr.add_argument("--port", type=int, default=8899)
    fr.add_argument("--scene")
    a = ap.parse_args(argv)
    if not hasattr(a, "fake_isaac"):
        a.fake_isaac = False
    try:
        return {"status": cmd_status, "tool": cmd_tool, "chat": cmd_chat,
                "rehearse": cmd_rehearse, "fake-isaac": cmd_fake_isaac, "fake-isaac-restart": cmd_fake_restart}[a.cmd](a)
    except config_mod.ConfigError as e:
        print(f"config error: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
