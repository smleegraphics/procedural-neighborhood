"""The agent: a Claude tool-use loop (Messages API, manual loop) over the Session's enabled tools.

Credentials are the user's own, resolved by the anthropic SDK from the environment
(ANTHROPIC_API_KEY, or a profile from `ant auth login`); nothing is read from or written to the
repo. Tests pass a fake client with the same .beta.messages.create surface, so they make no API calls.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Callable

from .tools import Session, ToolResult

FALLBACK_BETA = "server-side-fallback-2026-07-01"
IMAGE_MAX_BYTES = 3_500_000          # base64 grows by 4/3; the API's per-image cap is 5 MB

SYSTEM = """You drive a procedural suburban neighbourhood generator (Houdini) and/or a live NVIDIA Isaac Sim \
scene of it, through tools. Each exported scene has lots (numbered, e.g. Lot 42 = /World/Lots/Lot_0042) with \
houses, yards, cars, people and three security cameras per house (FrontDoor, Drive, Back). Its manifest says \
what each camera guards.

How to work:
- Answer from tool results, never from guesses. When a tool returns a picture, look at it and say briefly what \
is visible.
- Keep replies short: one or two sentences, then the result. This runs on a screen recording.
- To pick a preset or settings, say which and why in one line before generating. Generating takes minutes.
- To fly along a street: list_streets, choose the roads (the arterial is the main road; a cul-de-sac is an end \
of a local road), chain their waypoints in driving order (reverse a list to go the other way) and call fly.
- If something is unavailable in this setup, say so plainly and why (see below), and offer what can be done.
- If a tool result has a "warning", tell the user first, in plain words, before anything else about that result.

This setup:
{topology}
"""


def _tool_defs(session: Session) -> list[dict]:
    return [{"name": s["name"], "description": s["description"], "input_schema": s["input_schema"]}
            for s in session.enabled()]


def _image_block(path: Path) -> dict | None:
    data = path.read_bytes()
    if len(data) > IMAGE_MAX_BYTES:
        return None
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                        "data": base64.standard_b64encode(data).decode()}}


def tool_result_block(tool_use_id: str, r: ToolResult) -> dict:
    content: list[dict] = [{"type": "text", "text": json.dumps(r.data, default=str)[:20000]}]
    for p in r.images:
        img = _image_block(p)
        content.append(img or {"type": "text", "text": f"(image {p} too large to attach)"})
    block = {"type": "tool_result", "tool_use_id": tool_use_id, "content": content}
    if r.is_error:
        block["is_error"] = True
    return block


def make_client():
    """The real Anthropic client (imported only when the agent actually talks to the API)."""
    try:
        import anthropic
    except ImportError as e:
        raise SystemExit("the agent needs the Anthropic SDK: pip install -r requirements-agent.txt") from e
    return anthropic.Anthropic()


class Agent:
    def __init__(self, session: Session, client: Any = None, on_text: Callable[[str], None] = print,
                 on_tool: Callable[[str, dict, ToolResult], None] | None = None):
        self.s, self.client = session, client or make_client()
        self.on_text, self.on_tool = on_text, on_tool or (lambda n, a, r: None)
        self.messages: list[dict] = []
        a = session.cfg["agent"]
        self.model, self.effort, self.max_turns, self.max_tokens = a["model"], a["effort"], a["max_turns"], a["max_tokens"]
        self.system = SYSTEM.format(topology=session.describe_topology())

    def _create(self):
        return self.client.beta.messages.create(
            model=self.model, max_tokens=self.max_tokens, system=self.system, tools=_tool_defs(self.s),
            messages=self.messages, thinking={"type": "adaptive"}, output_config={"effort": self.effort},
            betas=[FALLBACK_BETA], fallbacks="default")

    def ask(self, text: str) -> str:
        """One user turn: loop through tool calls until the model answers. Returns the final text."""
        self.messages.append({"role": "user", "content": text})
        final = ""
        for _ in range(self.max_turns):
            resp = self._create()
            self.messages.append({"role": "assistant", "content": resp.content})   # keep every block (thinking too)
            texts = [b.text for b in resp.content if getattr(b, "type", None) == "text" and b.text]
            if texts:
                final = "\n".join(texts)
                self.on_text(final)
            if resp.stop_reason == "refusal":
                self.on_text("(the model declined this request)")
                return final
            if resp.stop_reason == "max_tokens":
                self.on_text("(reply cut off at max_tokens)")
                return final
            if resp.stop_reason != "tool_use":
                return final
            results = []
            for b in resp.content:
                if getattr(b, "type", None) != "tool_use":
                    continue
                args = b.input if isinstance(b.input, dict) else {}
                r = self.s.call(b.name, args)
                self.on_tool(b.name, args, r)
                results.append(tool_result_block(b.id, r))
            self.messages.append({"role": "user", "content": results})               # all results in one message
        self.on_text(f"(stopped after {self.max_turns} model calls)")
        return final
