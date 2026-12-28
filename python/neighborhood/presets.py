"""Presets: saved settings in presets/<name>.json, each a recognisably different kind of place at a
date and time (docs/PLAN.md §6).

    {"description": "Postwar cul-de-sacs at dusk: ...",
     "seed": 21, "road_network": "postwar",
     "settings": {"style_weight_stone_ranch": 4.0, "hour": 19.9}}

`settings` holds LayoutParams fields; anything not listed is its default. `seed` and `road_network`
are optional and sit at the top level (the seed picks the one neighbourhood the preset is shown
with; road_network is the street pattern, the preset's biggest choice). Explicit command-line
values win over the preset (`resolve`). Every key and value is checked against LayoutParams: an
unknown name is an error naming the closest field, a value outside its range is an error.
"""
from __future__ import annotations

import dataclasses
import difflib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .params import LayoutParams

PRESETS = Path(__file__).resolve().parents[2] / "presets"
TOP_LEVEL = ("seed", "road_network")      # LayoutParams fields a preset holds at the top level, not in `settings`
FIELDS = {f.name: f for f in dataclasses.fields(LayoutParams)}


@dataclass(frozen=True)
class Preset:
    name: str
    description: str
    settings: dict[str, Any] = field(default_factory=dict)   # LayoutParams fields, seed and road_network included when set

    def params(self, overrides: dict[str, Any] | None = None) -> LayoutParams:
        """The preset's LayoutParams, `overrides` on top."""
        return LayoutParams(**resolve(self, overrides))


def names(folder: Path = PRESETS) -> list[str]:
    """Every preset, by file name, sorted."""
    return sorted(p.stem for p in folder.glob("*.json"))


def closest_field(name: str) -> str:
    """' (did you mean X?)' for the LayoutParams field nearest `name`, or ''."""
    near = difflib.get_close_matches(name, FIELDS, n=1, cutoff=0.5)
    return f" (did you mean {near[0]!r}?)" if near else ""


def coerce(key: str, value: Any) -> Any:
    """`value` as the type of LayoutParams field `key`; text (from --set) is converted, JSON values
    must already have the right type (an int is fine for a float field)."""
    if key not in FIELDS:
        raise ValueError(f"unknown setting {key!r}{closest_field(key)}")
    kind = type(FIELDS[key].default)
    if isinstance(value, str) and kind is not str:
        try:
            return kind(float(value))
        except ValueError:
            raise ValueError(f"{key}={value!r} isn't a number") from None
    if kind is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if not isinstance(value, kind) or isinstance(value, bool):
        raise ValueError(f"{key}={value!r} should be {kind.__name__}")
    return value


def check(settings: dict[str, Any]) -> LayoutParams:
    """LayoutParams from `settings` (every other field at its default): ranges and cross-field rules."""
    return LayoutParams(**settings)


def load(name: str, folder: Path = PRESETS) -> Preset:
    """The preset presets/<name>.json, checked. Raises ValueError naming the preset and the problem."""
    path = folder / f"{name}.json"
    if not path.exists():
        near = difflib.get_close_matches(name, names(folder), n=1)
        hint = f" (did you mean {near[0]!r}?)" if near else ""
        raise ValueError(f"no preset {name!r}{hint}; presets: {', '.join(names(folder))}")
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise ValueError(f"preset {name!r}: not valid JSON: {e}") from None
    try:
        return _parse(name, data)
    except ValueError as e:
        raise ValueError(f"preset {name!r}: {e}") from None


def _parse(name: str, data: Any) -> Preset:
    if not isinstance(data, dict):
        raise ValueError("want a JSON object")
    extra = sorted(set(data) - {"description", "settings", *TOP_LEVEL})
    if extra:
        hint = "; " + "; ".join(f"{k}: put it in settings" for k in extra if k in FIELDS) if any(k in FIELDS for k in extra) else ""
        raise ValueError(f"unknown top-level keys {extra}; want description, settings, {', '.join(TOP_LEVEL)}{hint}")
    description = data.get("description")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("needs a description saying what makes it distinct")
    raw = data.get("settings", {})
    if not isinstance(raw, dict):
        raise ValueError("settings must be an object of setting: value")
    settings = {}
    for k, v in raw.items():
        if k in TOP_LEVEL:
            raise ValueError(f"{k} goes at the top level, not in settings")
        settings[k] = coerce(k, v)
    for k in TOP_LEVEL:
        if k in data:
            settings[k] = coerce(k, data[k])
    check(settings)
    return Preset(name, description.strip(), settings)


def resolve(preset: Preset | None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """The settings to apply: the preset's, then `overrides` (typed or text, e.g. --set) on top.
    Checked as a whole, so an override that breaks a cross-field rule fails here."""
    out = dict(preset.settings) if preset else {}
    for k, v in (overrides or {}).items():
        out[k] = coerce(k, v)
    check(out)
    return out
