"""Facades: where every window, door and shutter of a house goes, as kit items (PLAN §4.2).

A kit item is one instance of a shared piece: which piece, where its bottom-centre sits on the
wall, and which way it faces. Houdini copies the piece's prototype onto each item (packed
instances), so a street of houses holds a handful of prototypes, not a model per house.

The rules split each part's walls:
- **Walls:** every wall of a walled part (not the porch), less the stretches it shares with the
  house's other parts. A detached garage's walls count too.
- **Storeys:** a wall gets a row of windows per storey that fits under its eaves.
- **Bays:** a row is split into bays about the style's spacing apart; each bay gets a window
  (with a shutter either side for shuttered styles) unless it would overlap a door. Colonial
  fronts are laid out about the centre door instead: matching windows either side, and one over
  the door upstairs.
- **Doors:** the front, back and garage doors are items too, at the doors the house fixed; a
  coach light (two on colonials) beside the front door.

Placeholder sizes live in KIT; real pieces (step 5) keep each piece's width and height.
Deterministic: no random draws yet (variety comes in step 6).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import shapely
from shapely.geometry import LineString, Polygon

from .house_dormers import DORMER_WIDTH, dormer_windows, dormers
from .houses import PORCH_DECK, Door, House, Part

Pt = tuple[float, float]
P3 = tuple[float, float, float]


@dataclass(frozen=True)
class Piece:
    width: float      # along the wall, metres
    height: float
    depth: float      # out of the wall (the placeholder sits half in, half out)
    color: tuple[float, float, float]


KIT: dict[str, Piece] = {
    "window": Piece(0.9, 1.4, 0.12, (0.10, 0.12, 0.14)),
    "window_dormer": Piece(0.7, 0.9, 0.12, (0.10, 0.12, 0.14)),
    "window_wide": Piece(1.6, 1.4, 0.12, (0.10, 0.12, 0.14)),
    "shutter": Piece(0.45, 1.4, 0.06, (0.08, 0.14, 0.10)),
    "shutter_panel": Piece(0.45, 1.4, 0.06, (0.08, 0.14, 0.10)),
    "coach_lantern": Piece(0.26, 0.56, 0.30, (0.04, 0.04, 0.04)),
    "coach_sconce": Piece(0.16, 0.34, 0.18, (0.04, 0.04, 0.04)),
    "front_door": Piece(1.0, 2.1, 0.12, (0.30, 0.08, 0.06)),
    "back_door": Piece(0.9, 2.1, 0.12, (0.80, 0.80, 0.78)),
    "garage_door": Piece(4.8, 2.2, 0.10, (0.66, 0.66, 0.63)),
    "garage_door_plain": Piece(4.8, 2.2, 0.10, (0.66, 0.66, 0.63)),
}


@dataclass(frozen=True)
class FacadeRule:
    window: str           # KIT piece for a bay
    bay: float            # metres between window centres, about
    shutters: bool
    centre_door: bool = False   # the front wall's windows are laid out symmetrically about the front door
    door_light: str = ""        # KIT piece beside the front door
    light_pair: bool = False    # one each side of the door, else one on its right


FACADE_RULES: dict[str, FacadeRule] = {
    "stone_colonial": FacadeRule("window", 2.8, True, centre_door=True, door_light="coach_lantern", light_pair=True),
    "clapboard_colonial": FacadeRule("window", 2.6, True, centre_door=True, door_light="coach_lantern", light_pair=True),
    "tudor_revival": FacadeRule("window_wide", 3.2, False, door_light="coach_lantern"),
    "stone_ranch": FacadeRule("window_wide", 3.4, False, door_light="coach_sconce"),
}

SILL = 0.9            # floor to the bottom of a window, metres
HEAD_ROOM = 0.25      # top of a window to its storey's ceiling / the eaves, at least
END_GAP = 0.6         # wall end to the nearest window's edge, at least
DOOR_GAP = 0.4        # door edge to the nearest window's edge, at least
SHUTTER_GAP = 0.03    # window edge to its shutter
LIGHT_GAP = 0.1       # door casing to its coach light
LIGHT_TOP = 2.0       # a coach light's top above the door's floor, metres (the door is 2.1 high)


@dataclass(frozen=True)
class KitItem:
    piece: str        # a KIT name
    position: P3      # bottom-centre of the piece, on the wall line
    facing: Pt        # unit outward normal of its wall


def _segments(part: Part, others: list[Part]) -> list[tuple[Pt, Pt]]:
    """The part's outside walls, counter-clockwise, less what it shares with the other parts."""
    shared = shapely.union_all([Polygon(o.footprint) for o in others]).buffer(1e-3) if others else None
    pts = part.footprint
    out = []
    for a, b in zip(pts, pts[1:] + pts[:1]):
        line = LineString([a, b])
        if shared is not None:
            line = line.difference(shared)
        for g in shapely.get_parts(line):
            if g.length > 1e-6:
                c = list(g.coords)
                # keep a → b direction (difference may flip a piece)
                p, q = c[0], c[-1]
                if (q[0] - p[0]) * (b[0] - a[0]) + (q[1] - p[1]) * (b[1] - a[1]) < 0:
                    p, q = q, p
                out.append((tuple(p), tuple(q)))
    return out


def _door_spans(a: Pt, d: Pt, n: Pt, length: float, doors: list[Door]) -> list[tuple[float, float]]:
    """Stretches (along the wall from a) that the doors on this wall line take, plus clearance."""
    spans = []
    for door in doors:
        c = door.center
        s = (c[0] - a[0]) * d[0] + (c[1] - a[1]) * d[1]
        off = abs((c[0] - a[0]) * n[0] + (c[1] - a[1]) * n[1])
        if off < 1e-3 and -door.width / 2 < s < length + door.width / 2:
            spans.append((s - door.width / 2 - DOOR_GAP, s + door.width / 2 + DOOR_GAP))
    return spans


def _door_along(a: Pt, d: Pt, n: Pt, length: float, door: Door) -> float | None:
    """Where `door` sits along this wall (metres from a), or None if it isn't on this wall."""
    spans = _door_spans(a, d, n, length, [door])
    return (spans[0][0] + spans[0][1]) / 2 if spans else None


def _centred_bays(door: float, door_width: float, length: float, bay: float,
                  slot: float) -> tuple[list[float], list[float]] | None:
    """A front laid out about its centre door (colonials): the same windows either side of the
    door, as many per side as fit the narrower side at about `bay` apart, and on the floors above
    the same plus one over the door. `slot` is a window's width with its shutters. Returns window
    centres along the wall (metres from its start) for the ground floor and for the floors above,
    or None if not even one window a side fits."""
    side = min(door, length - door) - END_GAP                 # door centre to the nearer wall end, less the gap
    clear = max(door_width / 2 + DOOR_GAP, slot / 2)          # to the first window's edge: past the door below
    room = side - clear                                       # and the window over the door above
    if room < slot:
        return None
    per_side = min(max(1, round(room / bay)), int(room // slot))
    offs = [clear + room * (j + 0.5) / per_side for j in range(per_side)]
    ground = sorted([door - o for o in offs] + [door + o for o in offs])
    return ground, sorted(ground + [door])


def kit_items(house: House, storey_height: float) -> list[KitItem]:
    """Every window, shutter and door of the house, in a fixed order."""
    rule = FACADE_RULES[house.style]
    win = KIT[rule.window]
    shutter_piece = house.look.shutter_piece if house.look else "shutter"
    shutter = KIT[shutter_piece]
    slot = win.width + (2 * (shutter.width + SHUTTER_GAP) if rule.shutters else 0.0)
    walled = [p for p in house.parts if p.kind != "porch"]
    porches = [Polygon(p.footprint) for p in house.parts if p.kind == "porch"]
    garage_door = [house.garage.door] if house.garage else []
    all_doors = [house.front_door, house.back_door] + garage_door
    items: list[KitItem] = []

    for buildings in (walled, house.outbuildings):
        for part in buildings:
            others = [o for o in buildings if o is not part]
            storeys = max(1, round(part.eave_height / storey_height))
            for a, b in _segments(part, others):
                length = math.dist(a, b)
                d = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
                n = (d[1], -d[0])                               # outward: footprints are counter-clockwise
                blocked = _door_spans(a, d, n, length, all_doors)
                door_at = _door_along(a, d, n, length, house.front_door) if rule.centre_door else None
                wall_shutters = rule.shutters and part.kind != "garage"
                if door_at is None:
                    usable = length - 2 * END_GAP
                    bays = int(usable // rule.bay) if usable >= slot else 0
                    if bays == 0 and usable >= slot:
                        bays = 1
                    ground = upper = [END_GAP + usable * (i + 0.5) / bays for i in range(bays)]
                else:
                    # a front too narrow for shuttered windows beside its door has none: bare windows
                    shuttered = _centred_bays(door_at, house.front_door.width, length, rule.bay, slot)
                    ground, upper = shuttered or _centred_bays(door_at, house.front_door.width, length, rule.bay,
                                                               win.width) or ([], [])
                    wall_shutters = wall_shutters and shuttered is not None
                for k in range(storeys):
                    z = k * storey_height + SILL
                    if z + win.height + HEAD_ROOM > min((k + 1) * storey_height, part.eave_height) + 1e-9:
                        continue
                    for s in (ground if k == 0 else upper):
                        half = (slot if wall_shutters else win.width) / 2
                        lo, hi = s - half, s + half
                        if k == 0 and any(lo < h and l < hi for l, h in blocked):
                            continue
                        at = lambda off: (a[0] + d[0] * (s + off), a[1] + d[1] * (s + off))
                        items.append(KitItem(rule.window, (*at(0.0), z), n))
                        if wall_shutters:
                            off = win.width / 2 + SHUTTER_GAP + shutter.width / 2
                            items += [KitItem(shutter_piece, (*at(-off), z), n), KitItem(shutter_piece, (*at(off), z), n)]

    def door_item(piece: str, door: Door) -> KitItem:
        on_porch = any(p.buffer(1e-3).contains(shapely.Point(door.landing)) for p in porches)
        return KitItem(piece, (door.center[0], door.center[1], PORCH_DECK if on_porch else 0.0), door.facing)

    front = door_item("front_door", house.front_door)
    items.append(front)
    if rule.door_light:
        light = KIT[rule.door_light]
        f, (x, y, z) = house.front_door, front.position
        along = (-f.facing[1], f.facing[0])                  # to the door's right, seen from outside
        off = f.width / 2 + LIGHT_GAP + light.width / 2
        walls = [Polygon(p.footprint).exterior for p in walled]

        def on_wall(side: int) -> bool:   # the light's whole width on the door's wall (a door near a corner has no room)
            ends = [shapely.Point(x + along[0] * (side * off + e * light.width / 2),
                                  y + along[1] * (side * off + e * light.width / 2)) for e in (-1, 0, 1)]
            return any(all(w.distance(q) < 1e-6 for q in ends) for w in walls)

        # A pair where both fit, else the one side that fits; a single light on the right, else the left.
        sides = [sd for sd in ((-1, 1) if rule.light_pair else (1, -1)) if on_wall(sd)]
        for side in sides if rule.light_pair else sides[:1]:
            items.append(KitItem(rule.door_light, (x + along[0] * side * off, y + along[1] * side * off,
                                                   z + LIGHT_TOP - light.height), f.facing))
    items.append(door_item("back_door", house.back_door))
    if house.garage:
        items.append(door_item(house.look.garage_piece if house.look else "garage_door", house.garage.door))
    items += [KitItem("window_dormer", (*at, z), facing)                   # last: earlier items keep their names
              for at, z, facing in dormer_windows(house, KIT["window_dormer"].height)]
    return items


def check_facades(houses: list[House], storey_height: float) -> list[str]:
    """Every item sits on one of its house's walls (or a dormer's face), inside it and under its
    eaves, and no two items on a wall overlap."""
    problems = []
    for h in houses:
        buildings = [p for p in h.parts if p.kind != "porch"] + h.outbuildings
        rings = [(Polygon(p.footprint).exterior, 0.0, p.eave_height) for p in buildings]   # (wall line, floor, eaves)
        rings += [(LineString([(d.centre[0] - d.along[0] * DORMER_WIDTH / 2, d.centre[1] - d.along[1] * DORMER_WIDTH / 2),
                               (d.centre[0] + d.along[0] * DORMER_WIDTH / 2, d.centre[1] + d.along[1] * DORMER_WIDTH / 2)]),
                   d.base, d.eave) for d in dormers(h)]
        placed: dict[tuple, list[tuple[float, float, float, float]]] = {}
        for it in kit_items(h, storey_height):
            piece = KIT[it.piece]
            x, y, z = it.position
            on = [w for w in rings if w[0].distance(shapely.Point(x, y)) < 1e-6]
            if not on:
                problems.append(f"lot {h.lot}: {it.piece} at {x:.2f},{y:.2f} is on no wall")
                continue
            ring = on[0][0]
            ends = [shapely.Point(x - it.facing[1] * s * piece.width / 2, y + it.facing[0] * s * piece.width / 2)
                    for s in (-1, 1)]
            if any(ring.distance(e) > 1e-6 for e in ends):
                problems.append(f"lot {h.lot}: {it.piece} runs off its wall")
            floor, top = min(w[1] for w in on), max(w[2] for w in on)
            if z < floor - 1e-9 or z + piece.height > top + 1e-6:
                problems.append(f"lot {h.lot}: {it.piece} at height {z:.2f} doesn't fit under the eaves ({top:.2f})")
            key = (round(it.facing[0], 4), round(it.facing[1], 4),
                   round(x * it.facing[0] + y * it.facing[1], 3))           # the wall's line
            along = -x * it.facing[1] + y * it.facing[0]
            box = (along - piece.width / 2, along + piece.width / 2, z, z + piece.height)
            for o in placed.get(key, []):
                if box[0] < o[1] - 1e-6 and o[0] < box[1] - 1e-6 and box[2] < o[3] - 1e-6 and o[2] < box[3] - 1e-6:
                    problems.append(f"lot {h.lot}: {it.piece} at {x:.2f},{y:.2f} overlaps another item")
                    break
            placed.setdefault(key, []).append(box)
    return problems
