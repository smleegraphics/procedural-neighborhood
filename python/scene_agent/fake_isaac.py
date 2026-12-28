"""A stand-in for Isaac Sim with the neighborhood.agent extension: the same channel code
(isaac/exts/neighborhood.agent/nbhd_agent/channel.py), fake handlers over the local scene files.

Used by the tests and by the rehearsal mode (python -m scene_agent fake-isaac), so the demo script
can be dry-run on a Mac with no GPU: every command answers like the extension does, and "renders"
are placeholder cards that say what Isaac would show.

    python -m scene_agent fake-isaac --port 8899 [--hang-on NAME] [--slow-open 2]

--hang-on NAME makes opening any scene whose path contains NAME stop the frame pump (Kit's main
thread hung), so the client's watchdog and the restart fallback can be rehearsed;
`python -m scene_agent fake-isaac-restart --scene PATH` is the matching restart command.
"""
from __future__ import annotations

import json
import os
import struct
import sys
import threading
import time
import zlib
from pathlib import Path

from pxr import Sdf

from .config import REPO

sys.path.insert(0, str(REPO / "isaac" / "exts" / "neighborhood.agent"))
from nbhd_agent.channel import Runner, Server, frames  # noqa: E402
from nbhd_agent.layer_sync import refresh_files, structural_changes  # noqa: E402

GROUPS = ("traffic", "people", "parked_cars", "trees", "surroundings")


def png_bytes(w: int, h: int, rgb=(40, 44, 52), lines: list[str] = ()) -> bytes:
    """A placeholder frame: a card with text if Pillow is installed, else a plain colour."""
    try:
        from io import BytesIO
        from PIL import Image, ImageDraw
        im = Image.new("RGB", (w, h), rgb)
        d = ImageDraw.Draw(im)
        for i, t in enumerate(lines):
            d.text((24, 24 + 22 * i), t, fill=(235, 235, 235))
        buf = BytesIO()
        im.save(buf, "PNG")
        return buf.getvalue()
    except ImportError:
        raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))

        def chunk(t, d):
            return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


class FakeIsaac:
    def __init__(self, port: int = 0, hang_on: str | None = None, slow_open_s: float = 0.0,
                 image_size=(640, 360), fps: float = 120.0):
        self.state = {"scene": None, "camera": "/OmniverseKit_Persp", "hidden": set()}
        self.layers: dict = {}
        self.paths: dict = {}
        self.hang_on, self.slow_open_s, self.size, self.fps = hang_on, slow_open_s, image_size, fps
        self.paused = threading.Event()             # set = Kit's main thread "hung": no steps
        self.log: list[dict] = []
        self.runner = Runner(self.handlers())
        self.server = _FakeServer(self, port)
        self._stop = threading.Event()

    # ---------------------------------------------------------------- lifecycle

    def start(self) -> "FakeIsaac":
        self.server.start()
        threading.Thread(target=self._pump, daemon=True, name="fake-kit-updates").start()
        return self

    @property
    def port(self) -> int:
        return self.server.port

    def stop(self) -> None:
        self._stop.set()
        self.server.stop()

    def _pump(self) -> None:
        while not self._stop.is_set():
            if not self.paused.is_set():
                self.runner.step()
            time.sleep(1.0 / self.fps)

    def restart(self, scene: str | None) -> None:
        """What restarting Isaac with a startup scene does: fresh state, then the scene opens."""
        self.runner = Runner(self.handlers())
        self.server.runner = self.runner
        self.state.update({"scene": None, "camera": "/OmniverseKit_Persp", "hidden": set()})
        self.paused.clear()
        if scene:            # a fresh process opens it at startup (the hang came from the old process's state)
            self.state["scene"] = scene
            self._open_layers()

    def _open_layers(self) -> None:
        """What Kit holds open: the scene's layers as they were when it opened (the live ones;
        the fake doesn't need the heavy ones)."""
        d = self._scene_dir()
        self.layers = {f.name: Sdf.Layer.OpenAsAnonymous(str(f)) for f in
                       (d / "scene.usda", d / "security.usdc", d / "environment.usda") if f.exists()}
        self.paths = {name: d / name for name in self.layers}   # anonymous copies don't know their file

    # ---------------------------------------------------------------- handlers (mirror kit_commands.py)

    def _scene_dir(self) -> Path:
        if not self.state["scene"]:
            raise RuntimeError("no stage open")
        return Path(self.state["scene"]).parent

    def _manifest(self) -> dict:
        p = self._scene_dir() / "manifest.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def _lens(self, camera: str) -> str:
        """The camera's lens as the open security layer has it (so a live change shows on the card)."""
        layer = self.layers.get("security.usdc")
        spec = layer.GetPrimAtPath(camera) if layer else None
        if not spec or "focalLength" not in spec.attributes:
            return "-"
        a = spec.attributes
        return f"focal {a['focalLength'].default:.3f} mm, aperture {a['horizontalAperture'].default:.2f} mm"

    def handlers(self):
        st = self.state

        def note(cmd, a):
            self.log.append({"cmd": cmd, **{k: v for k, v in a.items() if k != "cmd"}})

        def scene_info(a):
            note("scene_info", a)
            yield from ()
            return {"scene": st["scene"], "camera": st["camera"]}

        def open_scene(a):
            note("open_scene", a)
            if not os.path.exists(a["path"]):
                return {"ok": False, "error": f"no file {a['path']} on the Isaac machine (sync it first)"}
            if self.hang_on and self.hang_on in a["path"]:
                self.paused.set()                    # Kit hangs inside open_stage: no more frames
                yield
            t = time.monotonic()
            while time.monotonic() - t < self.slow_open_s:
                yield
            st.update(scene=a["path"], hidden=set(), camera="/OmniverseKit_Persp")
            self._open_layers()
            return {"scene": a["path"], "open_s": round(time.monotonic() - t, 1)}

        def list_cameras(a):
            note("list_cameras", a)
            yield from ()
            cams = [c["prim"] for l in self._manifest().get("lots", []) for c in (l.get("cameras") or {}).values()]
            return {"count": len(cams), "cameras": cams}

        def describe_camera(a):
            note("describe_camera", a)
            yield from ()
            for l in self._manifest().get("lots", []):
                for name, c in (l.get("cameras") or {}).items():
                    if c.get("prim") == a["camera"]:
                        return {"lot": l.get("id"), "name": name, **{k: v for k, v in c.items() if k != "sensor"}}
            return {"ok": False, "error": f"{a['camera']} is not in this scene's manifest"}

        def show_camera(a):
            note("show_camera", a)
            cams = {c["prim"] for l in self._manifest().get("lots", []) for c in (l.get("cameras") or {}).values()}
            if a["camera"] not in cams and a["camera"] != "/AgentCam":
                return {"ok": False, "error": f"no camera at {a['camera']}"}
            yield from frames(2)
            st["camera"] = a["camera"]
            return {"camera": a["camera"]}

        def render(a):
            note("render", a)
            if a.get("camera"):
                st["camera"] = a["camera"]
            yield from frames(3)
            import base64
            lens = self._lens(st["camera"])
            lines = ["FAKE ISAAC (rehearsal)", f"scene: {Path(st['scene'] or '-').parent.name}",
                     f"camera: {st['camera']}", f"lens: {lens}",
                     f"hidden: {', '.join(sorted(st['hidden'])) or 'nothing'}"]
            shade = (70, 110, 150)
            png = png_bytes(*self.size, rgb=shade, lines=lines)
            return {"path": "/tmp/fake.png", "camera": st["camera"], "capture_s": 0.01,
                    **({"png_base64": base64.b64encode(png).decode()} if a.get("return_image", True) else {})}

        def refresh_layers(a):
            note("refresh_layers", a)
            structural = structural_changes(self.layers, a["files"], root="scene.usda", paths=self.paths)
            if structural:                                  # as Kit: reopen, keeping hidden groups and camera
                self._open_layers()
                yield from frames(2)
                return {"layers": {}, "how": "reopened (prims added or removed)", "structural": structural,
                        "restored": {"hidden": len(st["hidden"]), "camera": st["camera"]}}
            try:
                out = refresh_files(self.layers, a["files"], self.paths, root="scene.usda")
            except KeyError as e:
                return {"ok": False, "error": str(e.args[0])}
            for counts in out.values():
                counts.pop("fresh")
            yield from frames(2)
            return {"layers": out}

        def set_visible(a):
            note("set_visible", a)
            if a["group"] not in GROUPS:
                return {"ok": False, "error": f"unknown group {a['group']!r}", "groups": list(GROUPS)}
            yield from frames(1)
            (st["hidden"].discard if a["visible"] else st["hidden"].add)(a["group"])
            return {"group": a["group"], "visible": a["visible"], "prims": 1}

        def fly(a):
            note("fly", a)
            if len(a["waypoints"]) < 2:
                return {"ok": False, "error": "need at least two waypoints"}
            n = (len(a["waypoints"]) - 1) * int(a.get("frames_per_leg", 90))
            yield from frames(min(n, 30))                 # rehearsal: don't actually take the flight's time
            st["camera"] = "/AgentCam"
            return {"frames": n, "seconds": round(n / 60, 2), "fps": 60.0, "camera": "/AgentCam"}

        def list_scenes(a):
            note("list_scenes", a)
            yield from ()
            d = Path(a["dir"])
            return {"scenes": [{"scene": p.parent.name} for p in sorted(d.glob("*/scene.usda"))]}

        return {"scene_info": scene_info, "open_scene": open_scene, "list_cameras": list_cameras,
                "describe_camera": describe_camera, "show_camera": show_camera, "render": render,
                "refresh_layers": refresh_layers, "set_visible": set_visible, "fly": fly, "list_scenes": list_scenes}


class _FakeServer(Server):
    """The extension's server, plus a "__restart__" command answered off the (maybe hung) main thread."""

    def __init__(self, fake: FakeIsaac, port: int):
        super().__init__(fake.runner, "127.0.0.1", port, log=lambda m: None)
        self.fake = fake

    def handle(self, cmd: dict) -> dict:
        if cmd.get("cmd") == "__restart__":
            self.fake.restart(cmd.get("scene"))
            return {"ok": True, "cmd": "__restart__", "scene": self.fake.state["scene"]}
        return super().handle(cmd)


def serve_forever(port: int, hang_on: str | None, slow_open_s: float) -> None:
    f = FakeIsaac(port, hang_on=hang_on, slow_open_s=slow_open_s).start()
    print(f"fake Isaac (rehearsal) listening on 127.0.0.1:{f.port}"
          + (f"; opening a scene containing {hang_on!r} hangs it" if hang_on else ""), flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        f.stop()
