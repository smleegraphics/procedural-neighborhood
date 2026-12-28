"""Kit extension: start the command server and run one command step per Kit update.

Works in any Kit app that loads it: the Isaac Sim GUI, the WebRTC streaming app (runheadless.sh)
and a headless SimulationApp (isaac/run_headless.py). Settings: /exts/neighborhood.agent/{host,port,scene}.
"""
from __future__ import annotations

import carb
import omni.ext
import omni.kit.app

from .channel import Runner, Server
from .kit_commands import HANDLERS

SETTINGS = "/exts/neighborhood.agent"


def _log(msg: str) -> None:
    carb.log_warn(f"[neighborhood.agent] {msg}")      # warn level: visible in the default Kit log


class AgentExtension(omni.ext.IExt):
    def on_startup(self, ext_id):
        s = carb.settings.get_settings()
        host = s.get(f"{SETTINGS}/host") or "127.0.0.1"
        port = int(s.get(f"{SETTINGS}/port") or 8899)
        self.runner = Runner(HANDLERS)
        self._sub = self._subscribe_updates()
        scene = s.get(f"{SETTINGS}/scene") or ""
        if scene:
            self.runner.inbox.put(({"cmd": "open_scene", "path": scene}, _Discard()))
        self.server = Server(self.runner, host, port, log=_log).start()

    def _subscribe_updates(self):
        """One runner step per Kit update. Kit 106.5+ has carb.eventdispatcher's global update event;
        older Kits have the update event stream. Which one works on Isaac Sim 6.0 is UNVERIFIED (probe P2)."""
        try:
            import carb.eventdispatcher
            sub = carb.eventdispatcher.get_eventdispatcher().observe_event(
                event_name=omni.kit.app.GLOBAL_EVENT_UPDATE, on_event=lambda _e: self.runner.step(),
                observer_name="neighborhood.agent")
            _log("stepping on carb.eventdispatcher GLOBAL_EVENT_UPDATE")
            return sub
        except Exception as e:  # noqa: BLE001
            _log(f"eventdispatcher unavailable ({e}); using the update event stream")
            sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
                lambda _e: self.runner.step(), name="neighborhood.agent")
            return sub

    def on_shutdown(self):
        self.server.stop()
        self._sub = None


class _Discard:
    """Reply sink for commands the extension queues itself (startup scene)."""

    def put(self, reply):
        _log(f"startup: {reply}")
