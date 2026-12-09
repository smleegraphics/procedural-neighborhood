"""Viewport-only display settings set from HDA parms: no scene change, so the export can't differ.

NBHD Streets' "Viewport trees" menu (Light | Full) picks which of each library tree's two
children Houdini GL draws (tree_library.py: /Tree/Render, purpose render; /Tree/Proxy, purpose
proxy). Purpose can't be edited by a LOP here: the trees are instances, and USD refuses opinions
inside an instance. So the menu sets the Scene Viewer's own purpose display, the setting
Display Options › Purpose shows: Light = proxy on, render off (Houdini's default); Full = render
on, proxy off. Only the trees carry render/proxy purposes (colliders are guide, left alone).
It is viewer state, not stage state, and Houdini only takes it in a viewer showing a LOP network:
a viewer elsewhere (e.g. /obj when the hip loads), a new viewer, or the Display Options toggles
can differ from the menu until it is set again (NBHD Streets' OnLoaded re-applies it to any LOP
viewer the hip opens with).
"""
from __future__ import annotations

TREE_MODES = ("light", "full")
TREES_PARM = "viewport_trees"


def tree_purposes(mode: str) -> dict[str, bool]:
    """Which purposes the viewer draws for a Viewport trees mode."""
    if mode not in TREE_MODES:
        raise ValueError(f"viewport trees mode {mode!r}: one of {TREE_MODES}")
    full = mode == "full"
    return {"render": full, "proxy": not full}


def apply_tree_purposes(mode: str) -> int:
    """Set the purpose display of every Scene Viewer showing a LOP network (the only views where
    USD purposes exist) for `mode`; the number of viewers set. Houdini refuses the setting in other
    views ("Specified view is not a scene graph view", e.g. /obj when the hip loads): those are
    skipped, and pick the mode up when the menu is next set. Without a UI (hython, tests) there
    are no viewers: nothing to do."""
    import hou
    if not hou.isUIAvailable():
        return 0
    show = tree_purposes(mode)
    viewers = [p for p in hou.ui.paneTabs() if p.type() == hou.paneTabType.SceneViewer
               and p.pwd().childTypeCategory() == hou.lopNodeTypeCategory()]
    for v in viewers:
        v.showRenderPurpose(show["render"])
        v.showProxyPurpose(show["proxy"])
    return len(viewers)


def apply_from_node(node) -> int:
    """NBHD Streets' callback and OnLoaded script: apply its Viewport trees menu."""
    return apply_tree_purposes(node.parm(TREES_PARM).evalAsString())
