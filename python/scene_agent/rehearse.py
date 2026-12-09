"""Dry-run the demo beats (docs/internal/DEMO_SCRIPT.md) on a Mac: the tool calls each beat needs, against a fake
Isaac, with no model and no GPU. Checks the plumbing and the data (cameras, streets, corner
lots, live camera changes, the reload watchdog and restart); the model's wording is rehearsed with `chat --fake-isaac`.
"""
from __future__ import annotations

import sys
import time

from . import config as config_mod
from .fake_isaac import FakeIsaac
from .tools import Session


def route_to_culdesac(streets: list[dict]) -> list[list[float]]:
    """Waypoints from the arterial (the main street) to the nearest cul-de-sac, through junctions."""
    by_id = {s["road"]: s for s in streets}
    start = next((s for s in streets if s["class"] == "arterial"), streets[0])
    frontier, seen = [[start["road"]]], {start["road"]}
    while frontier:
        path = frontier.pop(0)
        road = by_id[path[-1]]
        if road["end"]["kind"] == "cul-de-sac" and len(path) > 1:
            return _chain([by_id[r] for r in path])
        nbrs = [r for r, s in by_id.items() if r not in seen
                and (path[-1] in s["start"].get("roads", []) or path[-1] in s["end"].get("roads", []))]
        for r in nbrs:
            seen.add(r)
            frontier.append(path + [r])
    return start["waypoints_start_to_end"]


def _chain(roads: list[dict]) -> list[list[float]]:
    """Join the roads' waypoints: the main road only up to the point nearest the next road's start."""
    out: list[list[float]] = []
    for i, r in enumerate(roads):
        wp = r["waypoints_start_to_end"]
        if i + 1 < len(roads):
            nxt = roads[i + 1]["waypoints_start_to_end"][0]
            k = min(range(len(wp)), key=lambda j: (wp[j][0] - nxt[0]) ** 2 + (wp[j][1] - nxt[1]) ** 2)
            wp = wp[: k + 1] if i else wp[max(0, k - 4): k + 1]       # the main road: its last ~100 m
        out += wp
    return out


def rehearse(a) -> int:
    fake = FakeIsaac(port=0).start()
    over = list(a.set) + ["isaac.backend=kit", f"isaac.port={fake.port}", "sync.mode=shared", "sync.isaac_dir=",
                          f"isaac.restart_cmd={sys.executable} -m scene_agent fake-isaac-restart --port {fake.port} --scene {{scene}}",
                          "isaac.load_timeout_s=6", "isaac.hang_after_s=2", "isaac.restart_wait_s=20"]
    s = Session(config_mod.load(a.config, overrides=over), log=lambda m: print(f"    ({m})"))
    results: list[tuple[str, bool, str]] = []

    def step(beat: str, name: str, args: dict, check=lambda r: True):
        t = time.monotonic()
        r = s.call(name, args)
        ok = not r.is_error and check(r)
        msg = str(r.data)[:160]
        print(f"  {'ok  ' if ok else 'FAIL'} {name} {args if len(str(args)) < 80 else '{...}'}  ({time.monotonic() - t:.1f} s) {msg}")
        results.append((beat, ok, name))
        return r

    try:
        print(f"setup: load {a.scene}")
        step("setup", "load_scene", {"scene": a.scene})

        print("\nBeat 1: a lot with a backyard camera (chosen from the scene, as the agent would), that camera, hide traffic and people")
        lots = step("1", "find_lots", {"limit": 500}, lambda r: r.data["count"] > 0).data.get("lots", [])
        lot = next((l["lot"] for l in lots if "Back" in l.get("cameras", {})), None)
        if lot is None:
            raise SystemExit("no lot in this scene has a Back camera: pick another scene")
        cams = step("1", "list_cameras", {"lot": lot}, lambda r: any(c["name"] == "Back" for c in r.data["cameras"])).data["cameras"]
        back = next(c["prim"] for c in cams if c["name"] == "Back")
        step("1", "describe_camera", {"camera": back}, lambda r: "guards" in r.data)
        step("1", "show_camera", {"camera": back}, lambda r: bool(r.images))
        step("1", "set_visible", {"group": "traffic", "visible": False})
        step("1", "set_visible", {"group": "people", "visible": False})

        print("\nBeat 2: dusk, night, then a wider lens (all live: files rewritten here, layers synced in Isaac)")
        start = s.call("list_settings", {"kind": "live"}).data["settings"]
        was = {x["name"]: x.get("current", x["default"]) for x in start}
        step("2", "set_time_of_day", {"at": "dusk"}, lambda r: "hour" in r.data.get("params", {}) and bool(r.images))
        step("2", "set_time_of_day", {"at": "night"}, lambda r: bool(r.images))
        step("2", "set_camera", {"fov": 130.0}, lambda r: "camera_fov" in r.data.get("params", {}) and bool(r.images))
        step("2", "set_camera", {"fov": was["camera_fov"]}, lambda r: bool(r.images))       # back as it was
        step("2", "set_time_of_day", {"hour": was["hour"]}, lambda r: bool(r.images))

        print("\nBeat 3: fly down the main street toward the cul-de-sac")
        st = step("3", "list_streets", {}).data.get("streets", [])
        if st:
            wp = route_to_culdesac(st)
            step("3", "fly", {"waypoints": wp, "seconds_per_leg": 2}, lambda r: r.data.get("frames", 0) > 0)

        print("\nBeat 4: new denser postwar neighbourhood at dusk; reload (with a forced hang -> restart); corner lot")
        step("4", "list_presets", {}, lambda r: any("postwar" in p["preset"] for p in r.data["presets"]))
        if a.generate:
            g = step("4", "generate", {"preset": "postwar_culdesacs_dusk", "seed": 21, "settings": {"home_density": 1.5}})
            new_scene = g.data.get("generated", a.scene)
        else:
            print("  skip generate (pass --generate to run Houdini); reloading the same scene instead")
            new_scene = a.scene
        fake.hang_on = new_scene                         # the reload hangs Kit: the watchdog must restart it
        step("4", "load_scene", {"scene": new_scene}, lambda r: "restarted" in str(r.data))
        fake.hang_on = None
        corners = step("4", "find_lots", {"corner": True, "kind": "street_front"}, lambda r: r.data["count"] > 0).data.get("lots", [])
        if corners:
            cam = corners[0]["cameras"].get("FrontDoor")
            step("4", "show_camera", {"camera": cam}, lambda r: bool(r.images))
    finally:
        fake.stop()
    bad = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(bad)}/{len(results)} steps ok" + (f"; failed: {[(b, n) for b, _, n in bad]}" if bad else ""))
    return 1 if bad else 0
