"""Applying settings and presets (neighborhood.presets) to the nbhd HDA chain: one place, used by
headless generate and by NBHD Streets' Preset menu, so the two can't drift."""
from __future__ import annotations

import hou

from neighborhood import presets

NAMESPACE = "nbhd"
CHAIN = ("streets", "lots", "house_placement", "houses", "yard_layout", "trees", "cars_people", "cameras",
         "environment", "surroundings", "usd_export")   # nbhd::<name>::<version> HDAs, in chain order


def chain(root: hou.Node) -> list[hou.Node]:
    """The single instance of each chain HDA under `root` (any version), in chain order."""
    out = []
    for name in CHAIN:
        found = [n for n in root.allSubChildren() if n.type().nameComponents()[1:3] == (NAMESPACE, name)]
        if len(found) != 1:
            raise ValueError(f"expected exactly one {NAMESPACE}::{name} node under {root.path()}, found {len(found)}")
        out.append(found[0])
    return out


def set_setting(nodes: list[hou.Node], key: str, value) -> None:
    """Set a LayoutParams field (typed, neighborhood.presets.coerce) on the first chain HDA that has it."""
    parms = [n.parm(key) for n in nodes if n.parm(key) is not None]
    if not parms:
        raise ValueError(f"no HDA in the chain has a {key!r} parameter")
    parms[0].set(presets.coerce(key, value))


def apply(nodes: list[hou.Node], settings: dict, keep: tuple[str, ...] = ()) -> None:
    """Every LayoutParams parameter on the chain back to its HDA default (except `keep`), then
    `settings` on top: a preset gives the same scene whatever was set before."""
    for n in nodes:
        for name in presets.FIELDS:
            p = n.parm(name)
            if p is not None and name not in keep:
                p.revertToDefaults()
    for key, value in settings.items():
        set_setting(nodes, key, value)


def apply_from_node(streets: hou.Node) -> None:
    """NBHD Streets' Apply Preset button: the preset chosen in its Preset menu, on the chain around
    it. The preset's seed is applied too (the one it is shown with); (none) does nothing."""
    name = streets.parm("preset").evalAsString()
    if not name:
        return
    try:
        apply(chain(streets.parent()), presets.load(name).settings)
    except ValueError as e:
        raise hou.Error(str(e))


def menu() -> list[str]:
    """NBHD Streets' Preset menu items (token, label, ...): (none) and every presets/*.json."""
    items = ["", "(none)"]
    for name in presets.names():
        items += [name, name.replace("_", " ").capitalize()]
    return items
