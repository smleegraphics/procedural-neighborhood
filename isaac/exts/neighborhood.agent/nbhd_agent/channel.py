"""The scene agent's command channel: a loopback socket server and a one-step-per-frame runner.

Pure Python (no omni, no pxr), so the Kit extension and the Mac's tests share it: the tests run
this exact server with fake handlers as a stand-in for Isaac Sim.

Protocol: one JSON object per line each way. A request is {"cmd": name, ...args}; the reply is
{"ok": bool, "cmd": name, ...}. Two commands are answered by the socket thread itself, so they
work while Kit's main thread is busy or hung:
  ping   -> {"ok": true, "frame_age_s": seconds since the last Kit update, "busy": current cmd or null}
  status -> ping plus the handler names and the protocol version
Every other command is queued and run on Kit's main thread (USD and Kit are not thread-safe):
a handler is a generator; each `yield` waits one Kit update, so a render or a stage load can
wait frames without freezing the app. A handler returns its reply dict.

A command that runs past its own deadline gets {"ok": false, "error": "timeout"} while it keeps
running (Kit can't be interrupted mid-call); the client then decides whether Isaac is hung by
pinging (frame_age_s).
"""
from __future__ import annotations

import json
import queue
import socket
import threading
import time
from typing import Callable, Generator, Iterable

PROTOCOL = 1
DEFAULT_PORT = 8899
DEFAULT_TIMEOUT_S = 120.0
Handler = Callable[[dict], Generator[None, None, dict]]


class Runner:
    """Queue of commands; step() advances the current one by one frame. Call step() once per Kit update."""

    def __init__(self, handlers: dict[str, Handler]):
        self.handlers = dict(handlers)
        self.inbox: "queue.Queue[tuple[dict, queue.Queue]]" = queue.Queue()
        self.current: tuple[Generator, queue.Queue, dict, float] | None = None
        self.last_frame = time.monotonic()

    @property
    def busy(self) -> str | None:
        return self.current[2].get("cmd") if self.current else None

    def frame_age(self) -> float:
        return time.monotonic() - self.last_frame

    def step(self) -> None:
        self.last_frame = time.monotonic()
        if self.current is None:
            try:
                cmd, reply = self.inbox.get_nowait()
            except queue.Empty:
                return
            fn = self.handlers.get(cmd.get("cmd"))
            if fn is None:
                reply.put({"ok": False, "cmd": cmd.get("cmd"), "error": f"unknown command {cmd.get('cmd')!r}",
                           "known": sorted(self.handlers)})
                return
            try:
                self.current = (fn(cmd), reply, cmd, time.monotonic())
            except Exception as e:                                       # bad arguments, before the first frame
                reply.put({"ok": False, "cmd": cmd.get("cmd"), "error": f"{type(e).__name__}: {e}"})
                return
        gen, reply, cmd, t0 = self.current
        try:
            next(gen)
        except StopIteration as stop:
            r = dict(stop.value or {})
            r.setdefault("ok", True)
            r["cmd"], r["wall_s"] = cmd["cmd"], round(time.monotonic() - t0, 3)
            reply.put(r)
            self.current = None
        except Exception as e:                                           # a failing command must not kill Kit
            reply.put({"ok": False, "cmd": cmd.get("cmd"), "error": f"{type(e).__name__}: {e}"})
            self.current = None

    def submit(self, cmd: dict, timeout: float) -> dict:
        reply: queue.Queue = queue.Queue()
        self.inbox.put((cmd, reply))
        try:
            return reply.get(timeout=timeout)
        except queue.Empty:
            return {"ok": False, "cmd": cmd.get("cmd"), "error": "timeout", "timeout_s": timeout,
                    "frame_age_s": round(self.frame_age(), 2), "busy": self.busy}


class Server:
    """Accepts connections on host:port; each line is a command for the Runner."""

    def __init__(self, runner: Runner, host: str = "127.0.0.1", port: int = DEFAULT_PORT,
                 log: Callable[[str], None] = print):
        self.runner, self.host, self.port, self.log = runner, host, port, log
        self._sock: socket.socket | None = None
        self._stop = threading.Event()

    def start(self) -> "Server":
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((self.host, self.port))
        self.port = s.getsockname()[1]                    # port 0 = any free port (tests)
        s.listen(8)
        s.settimeout(0.5)
        self._sock = s
        threading.Thread(target=self._accept, name="nbhd-agent-accept", daemon=True).start()
        if self.host not in ("127.0.0.1", "localhost", "::1"):
            self.log(f"WARNING: listening on {self.host}:{self.port} with NO authentication; anyone who can "
                     "reach this port can drive Isaac Sim")
        self.log(f"listening on {self.host}:{self.port}")
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._sock:
            self._sock.close()

    def _accept(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except (socket.timeout, OSError):
                continue
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn: socket.socket) -> None:
        with conn, conn.makefile("rwb") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    reply = self.handle(json.loads(line))
                except json.JSONDecodeError as e:
                    reply = {"ok": False, "error": f"bad JSON: {e}"}
                try:
                    f.write((json.dumps(reply) + "\n").encode())
                    f.flush()
                except OSError:
                    return

    def handle(self, cmd: dict) -> dict:
        name = cmd.get("cmd")
        info = {"ok": True, "cmd": name, "frame_age_s": round(self.runner.frame_age(), 2), "busy": self.runner.busy}
        if name == "ping":
            return info
        if name == "status":
            return {**info, "protocol": PROTOCOL, "commands": sorted(self.runner.handlers)}
        return self.runner.submit(cmd, float(cmd.get("timeout_s", DEFAULT_TIMEOUT_S)))


def frames(n: int) -> Iterable[None]:
    """`yield from frames(n)` inside a handler waits n Kit updates."""
    for _ in range(max(0, int(n))):
        yield
