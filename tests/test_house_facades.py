"""Facades: every window, shutter and door sits on its house's walls, under the eaves, apart
from the others; every house gets windows; the check catches planted faults."""
import dataclasses

import pytest

import neighborhood.house_facades as F
from neighborhood.house_facades import FACADE_RULES, KIT, check_facades, kit_items
from neighborhood.params import ROAD_NETWORKS, LayoutParams
from conftest import stages, fresh_stages


@pytest.fixture(scope="module", params=ROAD_NETWORKS)
def plan(request):
    return stages(LayoutParams(seed=7, road_network=request.param), "houses")


def test_items_fit_their_walls_and_every_house_has_windows_and_doors(plan):
    sh = plan.params.storey_height
    assert check_facades(plan.houses, sh) == []
    for h in plan.houses:
        items = kit_items(h, sh)
        pieces = [i.piece for i in items]
        assert FACADE_RULES[h.style].window in pieces
        assert pieces.count("front_door") == pieces.count("back_door") == 1
        assert sum(p.startswith("garage_door") for p in pieces) == (1 if h.garage else 0)
        if h.garage:
            assert h.look.garage_piece in pieces
        assert set(pieces) <= set(KIT)
        shutters = [p for p in pieces if p.startswith("shutter")]
        if FACADE_RULES[h.style].shutters:
            assert len(shutters) % 2 == 0 and shutters and set(shutters) == {h.look.shutter_piece}
        else:
            assert not shutters
        rule = FACADE_RULES[h.style]
        assert pieces.count(rule.door_light) == (2 if rule.light_pair else 1)


def test_same_house_same_items(plan):
    sh = plan.params.storey_height
    again = fresh_stages(plan.params, "houses")
    assert [kit_items(h, sh) for h in plan.houses[:10]] == [kit_items(h, sh) for h in again.houses[:10]]


def test_check_catches_an_item_off_the_wall_or_overlapping(plan, monkeypatch):
    sh = plan.params.storey_height
    h = plan.houses[0]
    good = kit_items(h, sh)
    win = next(i for i in good if i.piece.startswith("window"))
    x, y, z = win.position
    off = dataclasses.replace(win, position=(x + 3 * win.facing[0], y + 3 * win.facing[1], z))
    monkeypatch.setattr(F, "kit_items", lambda house, s: good + [off])
    assert any("on no wall" in m for m in F.check_facades([h], sh))
    monkeypatch.setattr(F, "kit_items", lambda house, s: good + [win])
    assert any("overlaps" in m for m in F.check_facades([h], sh))
    high = dataclasses.replace(win, position=(x, y, 50.0))
    monkeypatch.setattr(F, "kit_items", lambda house, s: good + [high])
    assert any("under the eaves" in m for m in F.check_facades([h], sh))


def _on_front(h, items, piece):
    """(offset along the front wall from the door, height) of each `piece` on the front door's wall."""
    f = h.front_door
    out = []
    for i in items:
        x, y, z = i.position
        if i.piece == piece and abs((x - f.center[0]) * f.facing[0] + (y - f.center[1]) * f.facing[1]) < 1e-6:
            out.append((round(-(x - f.center[0]) * f.facing[1] + (y - f.center[1]) * f.facing[0], 3), z))
    return out


def test_colonial_fronts_are_symmetric_about_the_centre_door(plan):
    """Colonials: windows (and shutters) mirror about the front door on every floor, every
    front has windows beside the door downstairs, and one over the door upstairs."""
    sh = plan.params.storey_height
    colonials = [h for h in plan.houses if FACADE_RULES[h.style].centre_door]
    assert colonials
    for h in colonials:
        items = kit_items(h, sh)
        for piece in ("window", "shutter"):
            got = _on_front(h, items, piece)
            for z in {z for _, z in got}:
                xs = sorted(x for x, zz in got if zz == z)
                assert xs == sorted(-x for x in xs), (h.lot, piece, z, xs)
        wins = _on_front(h, items, "window")
        assert any(z < sh for _, z in wins), h.lot
        assert any(abs(x) < 1e-6 and z > sh for x, z in wins), h.lot
