"""Where each part of the scene agent runs: one TOML file, overridable by environment and command line.

Three independent parts, each optional:
- agent: the Claude tool loop (this process). Credentials come from the environment
  (ANTHROPIC_API_KEY, or an `ant auth login` profile); never from this file.
- generator: Houdini (hython) on this machine, for generate and Karma renders; or "none".
- isaac: a running Isaac Sim with the neighborhood.agent extension at host:port, reached directly
  or through an ssh tunnel the user sets up; or "none".
Scenes move from the generator to Isaac through [sync]: "shared" (Isaac sees the same files,
maybe under another path), "rsync" (copied over ssh), or "none" (Isaac only has what it has).

Overrides, strongest last: the file, then NBHD_AGENT_<SECTION>_<KEY> environment variables,
then --set section.key=value on the command line.
"""
from __future__ import annotations

import copy
import dataclasses
import os
import shutil
import tomllib
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
HYTHON_DEFAULT = "/Applications/Houdini/Houdini20.5.684/Frameworks/Houdini.framework/Versions/Current/Resources/bin/hython"
ENV_PREFIX = "NBHD_AGENT_"

DEFAULTS: dict[str, dict[str, Any]] = {
    "agent": {"model": "claude-opus-5-5", "effort": "medium", "max_turns": 40, "max_tokens": 16000,
              "image_dir": "out/agent_images", "warm_plan": True},
    "scenes": {"dir": "out", "presets_dir": "presets"},
    "generator": {"backend": "none", "hython": HYTHON_DEFAULT, "render": "karma", "timeout_s": 3600.0,
                  "python": ".venv/bin/python"},
    "isaac": {"backend": "none", "host": "127.0.0.1", "port": 8899, "connect_timeout_s": 5.0,
              "command_timeout_s": 120.0, "load_timeout_s": 600.0, "hang_after_s": 90.0, "restart_cmd": "",
              "restart_wait_s": 300.0},
    "sync": {"mode": "none", "isaac_dir": "", "remote": "", "remote_dir": "", "rsync": "rsync",
             "live_timeout_s": 120.0},   # a live change pushes a few small files: past this, it's stuck
}
CHOICES = {("generator", "backend"): ("hython", "none"), ("generator", "render"): ("karma", "none"),
           ("isaac", "backend"): ("kit", "none"), ("sync", "mode"): ("shared", "rsync", "none")}


class ConfigError(ValueError):
    pass


@dataclasses.dataclass
class Config:
    data: dict[str, dict[str, Any]]
    source: str = "(defaults)"

    def __getitem__(self, section: str) -> dict[str, Any]:
        return self.data[section]

    def path(self, section: str, key: str) -> Path:
        """A path setting; relative paths are relative to the repo."""
        p = Path(os.path.expanduser(str(self.data[section][key])))
        return p if p.is_absolute() else REPO / p

    @property
    def has_generator(self) -> bool:
        return self["generator"]["backend"] == "hython"

    @property
    def has_isaac(self) -> bool:
        return self["isaac"]["backend"] == "kit"

    @property
    def scenes_dir(self) -> Path:
        return self.path("scenes", "dir")

    @property
    def presets_dir(self) -> Path:
        return self.path("scenes", "presets_dir")


def _coerce(section: str, key: str, value: Any) -> Any:
    if section not in DEFAULTS:
        raise ConfigError(f"unknown section [{section}]; known: {', '.join(DEFAULTS)}")
    if key not in DEFAULTS[section]:
        raise ConfigError(f"unknown setting {section}.{key}; known: {', '.join(DEFAULTS[section])}")
    default = DEFAULTS[section][key]
    try:
        if isinstance(default, bool):
            v = value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes", "on")
        elif isinstance(default, int):
            v = int(value)
        elif isinstance(default, float):
            v = float(value)
        else:
            v = str(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{section}.{key}: {value!r} is not a {type(default).__name__}") from None
    allowed = CHOICES.get((section, key))
    if allowed and v not in allowed:
        raise ConfigError(f"{section}.{key} = {v!r}; choose one of {', '.join(allowed)}")
    return v


def load(path: str | Path | None = None, env: dict[str, str] | None = None,
         overrides: list[str] | tuple[str, ...] = ()) -> Config:
    data = copy.deepcopy(DEFAULTS)
    source = "(defaults)"
    if path:
        p = Path(path)
        if not p.exists():
            raise ConfigError(f"no config file {p}")
        raw = tomllib.loads(p.read_text())
        for section, values in raw.items():
            if not isinstance(values, dict):
                raise ConfigError(f"{section} must be a [section]")
            for k, v in values.items():
                data.setdefault(section, {})
                data[section][k] = _coerce(section, k, v)
        source = str(p)
    env = os.environ if env is None else env
    for name, value in env.items():
        if not name.startswith(ENV_PREFIX):
            continue
        rest = name[len(ENV_PREFIX):].lower()
        section = next((s for s in DEFAULTS if rest.startswith(s + "_")), None)
        if section is None:
            raise ConfigError(f"{name}: no section matches; use {ENV_PREFIX}<SECTION>_<KEY>")
        key = rest[len(section) + 1:]
        data[section][key] = _coerce(section, key, value)
    for item in overrides:
        if "=" not in item or "." not in item.split("=", 1)[0]:
            raise ConfigError(f"--set {item!r}: use section.key=value")
        lhs, value = item.split("=", 1)
        section, key = lhs.split(".", 1)
        data[section][key] = _coerce(section, key, value)
    cfg = Config(data, source)
    validate(cfg)
    return cfg


def validate(cfg: Config) -> None:
    sync = cfg["sync"]
    if sync["mode"] == "rsync" and not (sync["remote"] and sync["remote_dir"]):
        raise ConfigError("sync.mode = rsync needs sync.remote (an ssh host) and sync.remote_dir")
    if sync["mode"] != "none" and not cfg.has_isaac:
        raise ConfigError(f"sync.mode = {sync['mode']} but isaac.backend = none: nothing to sync to")
    host = cfg["isaac"]["host"]
    if cfg.has_isaac and not host:
        raise ConfigError("isaac.host is empty")


@dataclasses.dataclass
class Availability:
    backends: dict[str, bool]
    reasons: dict[str, str]          # why a backend is off


def availability(cfg: Config, check_files: bool = True) -> Availability:
    """Which backends this configuration offers, and why each missing one is missing.
    'local' = exported scenes on this machine; 'presets' = the presets folder; 'core' = always;
    'live' = the neighborhood package (live setting changes run its code, no Houdini)."""
    b, why = {}, {}
    if cfg.has_generator:
        hython = cfg["generator"]["hython"]
        ok = not check_files or (Path(hython).exists() or shutil.which(hython) is not None)
        b["generator"] = ok
        if not ok:
            why["generator"] = f"generator.hython {hython} not found on this machine"
    else:
        b["generator"] = False
        why["generator"] = "no Houdini configured (generator.backend = none): generating and Karma renders are off"
    b["isaac"] = cfg.has_isaac
    if not cfg.has_isaac:
        why["isaac"] = "no Isaac Sim configured (isaac.backend = none): the live viewport tools are off"
    b["local"] = not check_files or cfg.scenes_dir.exists()
    if not b["local"]:
        why["local"] = f"no exported scenes on this machine ({cfg.scenes_dir} does not exist)"
    b["presets"] = not check_files or cfg.presets_dir.exists()
    if not b["presets"]:
        why["presets"] = (f"no presets folder at {cfg.presets_dir}: this checkout has no presets/ (they arrive with "
                          f"the presets PR), or set scenes.presets_dir to a checkout that has them")
    b["core"] = True                                  # needs nothing but this package
    try:                                              # live changes run the generator's own Python (no Houdini)
        import neighborhood.live  # noqa: F401
        b["live"] = True
    except ImportError as e:
        b["live"] = False
        why["live"] = f"the neighborhood package can't be imported here ({e}): use the repo's .venv"
    return Availability(b, why)
