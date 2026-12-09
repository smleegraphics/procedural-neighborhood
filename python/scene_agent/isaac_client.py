"""Client for the neighborhood.agent Kit extension (isaac/exts/neighborhood.agent): JSON lines over TCP.

The host is reached directly (same machine, or a LAN host the user opted into) or through an
ssh tunnel the user started (ssh -N -L 8899:127.0.0.1:8899 <gpu host>); either way it is just
host:port here.
"""
from __future__ import annotations

import json
import socket
import time


class IsaacUnreachable(ConnectionError):
    pass


class IsaacClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 8899, connect_timeout_s: float = 5.0,
                 command_timeout_s: float = 120.0):
        self.host, self.port = host, int(port)
        self.connect_timeout_s, self.command_timeout_s = connect_timeout_s, command_timeout_s

    def request(self, cmd: str, timeout_s: float | None = None, **args) -> dict:
        """Send one command; wait for its reply. The server's own deadline (timeout_s) is a little
        shorter than the socket's, so a slow command comes back as {"error": "timeout"}, not a dropped socket."""
        t = float(timeout_s if timeout_s is not None else self.command_timeout_s)
        msg = {"cmd": cmd, **args, "timeout_s": t}
        try:
            with socket.create_connection((self.host, self.port), timeout=self.connect_timeout_s) as s:
                s.settimeout(t + 15.0)
                s.sendall((json.dumps(msg) + "\n").encode())
                buf = b""
                while not buf.endswith(b"\n"):
                    chunk = s.recv(1 << 20)
                    if not chunk:
                        break
                    buf += chunk
        except (ConnectionRefusedError, socket.timeout, OSError) as e:
            raise IsaacUnreachable(f"Isaac Sim's agent extension is not reachable at {self.host}:{self.port} "
                                   f"({type(e).__name__}: {e}). Is Isaac running with the extension enabled, "
                                   "and is the ssh tunnel up?") from e
        if not buf:
            raise IsaacUnreachable(f"{self.host}:{self.port} closed the connection without a reply")
        return json.loads(buf)

    def ping(self) -> dict:
        return self.request("ping", timeout_s=5.0)

    def wait_until_up(self, wait_s: float, poll_s: float = 5.0) -> dict | None:
        """Poll until the extension answers a ping with a fresh frame (Kit updating), or give up."""
        end = time.monotonic() + wait_s
        while time.monotonic() < end:
            try:
                r = self.ping()
                if r.get("frame_age_s", 1e9) < 10:
                    return r
            except IsaacUnreachable:
                pass
            time.sleep(poll_s)
        return None
