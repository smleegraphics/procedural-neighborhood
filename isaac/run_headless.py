"""Headless Isaac Sim with the scene agent extension: no viewer, the agent drives it and gets PNGs back.

Inside the Isaac Sim 6.0 container (repo mounted at /work/repo):
    /isaac-sim/python.sh /work/repo/isaac/run_headless.py --scene /work/scenes/seed7/scene.usda [--port 8899] [--res 1280x720]

It enables isaac/exts/neighborhood.agent and keeps Kit updating until the agent sends "quit".
For the live viewer instead, see README.md "Scene agent" (runheadless.sh --ext-folder ... --enable neighborhood.agent).
"""
import argparse
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", default="")
ap.add_argument("--host", default="127.0.0.1", help="anything but loopback is UNAUTHENTICATED")
ap.add_argument("--port", type=int, default=8899)
ap.add_argument("--res", default="1280x720")
a = ap.parse_args()
w, h = (int(v) for v in a.res.split("x"))

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": w, "height": h})

import carb  # noqa: E402
import omni.kit.app  # noqa: E402

s = carb.settings.get_settings()
s.set("/exts/neighborhood.agent/host", a.host)
s.set("/exts/neighborhood.agent/port", a.port)
s.set("/exts/neighborhood.agent/scene", a.scene)
mgr = omni.kit.app.get_app().get_extension_manager()           # run_probes.py uses the manager; add_path is UNVERIFIED on 6.0
mgr.add_path(str(Path(__file__).resolve().parent / "exts"))
mgr.set_extension_enabled_immediate("neighborhood.agent", True)
print("[neighborhood.agent] headless app ready", flush=True)
while app.is_running():
    app.update()
app.close()
