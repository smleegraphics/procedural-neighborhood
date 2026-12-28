"""NBHD Streets' Viewport trees menu (neighborhood_houdini.viewport): viewport only."""
import json

import pytest

from houdini_run import HAVE_HYTHON, run_hython
from neighborhood_houdini.viewport import TREE_MODES, TREES_PARM, tree_purposes


def test_light_draws_the_stand_ins_and_full_the_full_trees():
    """Light is Houdini's own default (proxy on, render off); Full swaps them. Guide is untouched."""
    assert tree_purposes("light") == {"render": False, "proxy": True}
    assert tree_purposes("full") == {"render": True, "proxy": False}
    with pytest.raises(ValueError):
        tree_purposes("medium")


@pytest.mark.houdini
@pytest.mark.skipif(not HAVE_HYTHON, reason="Houdini (hython) not installed")
def test_streets_carries_the_menu_and_reapplies_it_on_load():
    code = (
        "import hou, json\n"
        "n = hou.node('/obj').createNode('geo').createNode('nbhd::streets')\n"
        f"p = n.parm('{TREES_PARM}')\n"
        "d = n.type().definition()\n"
        "from neighborhood_houdini import viewport\n"
        "print('OUT', json.dumps({'items': list(p.parmTemplate().menuItems()), 'value': p.evalAsString(),\n"
        "    'callback': p.parmTemplate().scriptCallback(), 'onloaded': d.sections()['OnLoaded'].contents(),\n"
        "    'python': d.extraFileOptions().get('OnLoaded/IsPython'), 'headless': viewport.apply_from_node(n)}))\n")
    run = run_hython(["-c", code])
    assert run.returncode == 0, run.stderr[-2000:]
    got = json.loads(next(l for l in run.stdout.splitlines() if l.startswith("OUT "))[4:])
    assert tuple(got["items"]) == TREE_MODES and got["value"] == "light"
    assert "viewport.apply_from_node" in got["callback"] and "viewport.apply_from_node" in got["onloaded"]
    assert got["python"] is True
    assert got["headless"] == 0          # no UI, no viewers: nothing set, nothing fails
