"""The house kit's pieces as parts: the boards, sashes, panes, panels and slats each piece is
made of, for Houdini to model (scripts/assets/build_house_kit.py) and tests to check.

Every part is an axis-aligned box in the piece's frame: front faces +X (out of the wall), width
along Y, bottom-centre on the wall line at the origin. A piece fills KIT's width × height
exactly; its depth is how far it stands out from the wall. Parts are named by what they are
(casing, sill, sash, glass, muntin, panel, slat, knob), which becomes the mesh's material slot.

Period detail, Main Line houses of the 1910s–50s:
- window: a 6-over-6 double-hung sash in a flat casing, with a sill;
- window_wide: a picture window, a fixed centre pane between two 2-over-2 side sashes;
- front_door: a six-panel door in a casing; back_door: half-glass, two panels below;
- garage_door: four sections, shallow raised panels, a row of lights in the top section;
  garage_door_plain: the same without the lights;
- shutter: two louvered panels in a frame; shutter_panel: two raised panels in a frame;
- coach_lantern: a black wall lantern on an arm; coach_sconce: a flat box sconce (glass opaque:
  no transparency for Isaac).
"""
from __future__ import annotations

from dataclasses import dataclass

from .house_facades import KIT


@dataclass(frozen=True)
class Box:
    part: str
    x: tuple[float, float]    # out of the wall
    y: tuple[float, float]    # along the wall
    z: tuple[float, float]    # up


CASING = 0.09          # trim board width
CASING_OUT = 0.03      # trim stands this far off the wall
SILL = 0.05            # sill height
SILL_OUT = 0.06
SASH = 0.05            # sash stile and rail width
SASH_X = (0.012, 0.035)
GLASS_X = (0.004, 0.012)
MUNTIN = 0.02
MUNTIN_X = (0.012, 0.028)


def _grid(y0, y1, z0, z1, cols, rows) -> list[Box]:
    """Muntins dividing a pane into cols × rows lights."""
    out = []
    for i in range(1, cols):
        y = y0 + (y1 - y0) * i / cols
        out.append(Box("muntin", MUNTIN_X, (y - MUNTIN / 2, y + MUNTIN / 2), (z0, z1)))
    for j in range(1, rows):
        z = z0 + (z1 - z0) * j / rows
        out.append(Box("muntin", MUNTIN_X, (y0, y1), (z - MUNTIN / 2, z + MUNTIN / 2)))
    return out


def _sash(y0, y1, z0, z1, cols, rows) -> list[Box]:
    """A sash: frame of stiles and rails, glass behind, muntins across the opening."""
    s = SASH
    return [Box("sash", SASH_X, (y0, y0 + s), (z0, z1)), Box("sash", SASH_X, (y1 - s, y1), (z0, z1)),
            Box("sash", SASH_X, (y0 + s, y1 - s), (z0, z0 + s)), Box("sash", SASH_X, (y0 + s, y1 - s), (z1 - s, z1)),
            Box("glass", GLASS_X, (y0, y1), (z0, z1))] + _grid(y0 + s, y1 - s, z0 + s, z1 - s, cols, rows)


def _casing(w, h, bottom=SILL) -> tuple[list[Box], tuple[float, float, float, float]]:
    """Side and head casing over a sill (or the ground, bottom=0); returns the opening y0, y1, z0, z1."""
    c, hw = CASING, w / 2
    out = [Box("casing", (0, CASING_OUT), (-hw, -hw + c), (bottom, h)),
           Box("casing", (0, CASING_OUT), (hw - c, hw), (bottom, h)),
           Box("casing", (0, CASING_OUT), (-hw + c, hw - c), (h - c, h))]
    if bottom:
        out.append(Box("sill", (0, SILL_OUT), (-hw, hw), (0, bottom)))
    return out, (-hw + c, hw - c, bottom, h - c)


def window(w, h) -> list[Box]:
    parts, (y0, y1, z0, z1) = _casing(w, h)
    mid = (z0 + z1) / 2
    return parts + _sash(y0, y1, z0, mid + SASH / 2, 3, 2) + _sash(y0, y1, mid - SASH / 2, z1, 3, 2)


def window_wide(w, h) -> list[Box]:
    parts, (y0, y1, z0, z1) = _casing(w, h)
    side = (y1 - y0) * 0.25
    return (parts + _sash(y0, y0 + side, z0, z1, 1, 2) + _sash(y1 - side, y1, z0, z1, 1, 2)
            + _sash(y0 + side, y1 - side, z0, z1, 1, 1))


def _panels(y0, y1, z0, z1, cols, rows, part="panel", gap=0.07, x=(0.04, 0.055)) -> list[Box]:
    """Raised panels on a slab, in cols × rows with `gap` between and around them; `x`: their depth
    range out of the wall (on a door slab by default)."""
    pw = (y1 - y0 - gap * (cols + 1)) / cols
    ph = (z1 - z0 - gap * (rows + 1)) / rows
    return [Box(part, x, (y0 + gap + i * (pw + gap), y0 + gap + i * (pw + gap) + pw),
                (z0 + gap + j * (ph + gap), z0 + gap + j * (ph + gap) + ph))
            for i in range(cols) for j in range(rows)]


def _door(w, h, glass_top: bool) -> list[Box]:
    parts, (y0, y1, z0, z1) = _casing(w, h, bottom=0.0)
    slab = Box("door", (0.0, 0.04), (y0, y1), (z0, z1))
    knob = Box("knob", (0.04, 0.10), (y1 - 0.12, y1 - 0.07), (0.95, 1.0))
    if not glass_top:
        return parts + [slab, knob] + _panels(y0, y1, z0, z1, 2, 3)
    split = z0 + (z1 - z0) * 0.48
    lower = Box("door", (0.0, 0.04), (y0, y1), (z0, split))
    rails = [Box("door", (0.0, 0.04), (y0, y0 + 0.1), (split, z1)), Box("door", (0.0, 0.04), (y1 - 0.1, y1), (split, z1)),
             Box("door", (0.0, 0.04), (y0 + 0.1, y1 - 0.1), (z1 - 0.1, z1))]
    glass = Box("glass", (0.01, 0.02), (y0 + 0.1, y1 - 0.1), (split, z1 - 0.1))
    return (parts + [lower, knob, glass] + rails + _panels(y0, y1, z0, split, 2, 1)
            + [Box("muntin", (0.02, 0.035), b.y, b.z) for b in _grid(y0 + 0.1, y1 - 0.1, split, z1 - 0.1, 2, 2)])


def front_door(w, h) -> list[Box]:
    return _door(w, h, glass_top=False)


def back_door(w, h) -> list[Box]:
    return _door(w, h, glass_top=True)


GARAGE_PANEL = (0.04, 0.047)   # raised panels' depth: shallow stamped steel (deeper ones read glossy in raking sun)


def _garage_door(w, h, lights: bool) -> list[Box]:
    parts, (y0, y1, z0, z1) = _casing(w, h, bottom=0.0)
    out = parts
    sec = (z1 - z0) / 4
    for k in range(4):
        a, b = z0 + k * sec, z0 + (k + 1) * sec
        out.append(Box("door", (0.0, 0.04), (y0, y1), (a + 0.005, b - 0.005)))   # grooves between sections
        glass = lights and k == 3
        out += _panels(y0, y1, a, b, 4, 1, part="glass" if glass else "panel", gap=0.1,
                       x=(0.01, 0.02) if glass else GARAGE_PANEL)
    return out


def garage_door(w, h) -> list[Box]:
    return _garage_door(w, h, lights=True)


def garage_door_plain(w, h) -> list[Box]:
    return _garage_door(w, h, lights=False)


def shutter(w, h) -> list[Box]:
    f, hw = 0.06, w / 2
    frame = [Box("shutter", (0, 0.035), (-hw, -hw + f), (0, h)), Box("shutter", (0, 0.035), (hw - f, hw), (0, h)),
             Box("shutter", (0, 0.035), (-hw + f, hw - f), (0, f)), Box("shutter", (0, 0.035), (-hw + f, hw - f), (h - f, h)),
             Box("shutter", (0, 0.035), (-hw + f, hw - f), (h / 2 - f / 2, h / 2 + f / 2))]
    slats = []
    for z0, z1 in ((f, h / 2 - f / 2), (h / 2 + f / 2, h - f)):
        n = int((z1 - z0) // 0.05)
        for i in range(n):
            z = z0 + (z1 - z0) * i / n
            slats.append(Box("slat", (0.005, 0.03), (-hw + f, hw - f), (z, z + (z1 - z0) / n * 0.7)))
    return frame + slats


def shutter_panel(w, h) -> list[Box]:
    """A panelled shutter: the louvered shutter's frame with a raised panel in each half."""
    f, hw = 0.06, w / 2
    frame = [b for b in shutter(w, h) if b.part == "shutter"]
    board = [Box("shutter", (0, 0.015), (-hw + f, hw - f), (f, h - f))]      # behind the panels, inside the frame
    return frame + board + _panels(-hw + f, hw - f, f, h - f, 1, 2, part="slat", gap=0.07, x=(0.015, 0.03))   # gap clears the mid rail


def coach_lantern(w, h) -> list[Box]:
    """A wall lantern beside the front door: a backplate and arm holding a four-post lantern with
    (opaque) glass, a stepped roof and finials top and bottom."""
    hw, m = w / 2, "metal"
    x0, x1 = 0.04, 0.30                                      # the lantern, out from the wall
    posts = [Box(m, (x, x + 0.02), (y, y + 0.02), (0.08, 0.40))
             for x in (x0 + 0.01, x1 - 0.03) for y in (-hw + 0.03, hw - 0.05)]
    return posts + [
        Box(m, (0.155, 0.185), (-0.015, 0.015), (0.0, 0.04)),            # bottom finial
        Box(m, (x0, x1), (-hw, hw), (0.04, 0.08)),                       # base
        Box("lamp_glass", (x0 + 0.02, x1 - 0.02), (-hw + 0.025, hw - 0.025), (0.08, 0.40)),
        Box(m, (x0, x1), (-hw, hw), (0.40, 0.45)),                       # roof
        Box(m, (x0 + 0.04, x1 - 0.04), (-hw + 0.04, hw - 0.04), (0.45, 0.50)),
        Box(m, (0.155, 0.185), (-0.015, 0.015), (0.50, h)),              # top finial
        Box(m, (0.0, 0.02), (-0.05, 0.05), (0.12, 0.44)),                # backplate
        Box(m, (0.02, x0 + 0.01), (-0.015, 0.015), (0.24, 0.28))]        # arm


def coach_sconce(w, h) -> list[Box]:
    """A plain box sconce flat on the wall (ranches): backplate, base, glass, two front posts, cap."""
    hw, m = w / 2, "metal"
    return [Box(m, (0.0, 0.02), (-0.05, 0.05), (0.04, h - 0.04)),
            Box(m, (0.02, 0.18), (-hw, hw), (0.0, 0.04)),
            Box("lamp_glass", (0.03, 0.17), (-hw + 0.01, hw - 0.01), (0.04, h - 0.06)),
            Box(m, (0.15, 0.17), (-hw + 0.01, -hw + 0.03), (0.04, h - 0.06)),
            Box(m, (0.15, 0.17), (hw - 0.03, hw - 0.01), (0.04, h - 0.06)),
            Box(m, (0.02, 0.18), (-hw, hw), (h - 0.06, h))]


BUILDERS = {"window": window, "window_dormer": window, "window_wide": window_wide, "front_door": front_door, "back_door": back_door,
            "garage_door": garage_door, "garage_door_plain": garage_door_plain, "shutter": shutter, "shutter_panel": shutter_panel,
            "coach_lantern": coach_lantern, "coach_sconce": coach_sconce}
assert set(BUILDERS) == set(KIT)

# Part colours until the materials pass (linear RGB): white trim and sashes, dark glass.
PART_COLORS = {"casing": (0.85, 0.85, 0.82), "sill": (0.85, 0.85, 0.82), "sash": (0.85, 0.85, 0.83),
               "glass": (0.05, 0.07, 0.09), "muntin": (0.85, 0.85, 0.83), "panel": None, "door": None,
               "knob": (0.55, 0.45, 0.25), "shutter": None, "slat": None,
               "metal": (0.04, 0.04, 0.04), "lamp_glass": (0.20, 0.18, 0.13)}   # black iron, opaque amber glass


# Painted parts take their house's colour: the USD prototypes leave their displayColor unset, and
# each kit instance carries the colour on its root (house_looks.author_house_kits).
PAINTED = frozenset(part for part, c in PART_COLORS.items() if c is None)


def parts(piece: str) -> list[Box]:
    k = KIT[piece]
    return BUILDERS[piece](k.width, k.height)


def color(piece: str, part: str) -> tuple[float, float, float]:
    """A part's colour: its own, or the piece's (doors, panels, shutters take KIT's colour)."""
    return PART_COLORS[part] or KIT[piece].color


def _hull(name: str, ps: list[Box]) -> Box:
    return Box(name, (min(b.x[0] for b in ps), max(b.x[1] for b in ps)),
               (min(b.y[0] for b in ps), max(b.y[1] for b in ps)), (min(b.z[0] for b in ps), max(b.z[1] for b in ps)))


def bounds(piece: str) -> Box:
    """The box holding all of a piece's parts (its part name is the piece's)."""
    return _hull(piece, parts(piece))


def part_bounds(piece: str) -> list[Box]:
    """One box per kind of part (casing, door, knob, glass, ...), holding every part of that kind,
    in the order the kinds first appear. A coarse solid that keeps each kind's depth off the wall:
    the piece's one bounding box would make a flush door as deep as its knob (0.1 m, not 0.04)."""
    kinds: dict[str, list[Box]] = {}
    for b in parts(piece):
        kinds.setdefault(b.part, []).append(b)
    return [_hull(k, ps) for k, ps in kinds.items()]


def placed_corners(box: Box, position: tuple[float, float, float], facing: tuple[float, float]) -> list[tuple[float, float]]:
    """A piece-frame box's footprint in the world, counter-clockwise, for a kit item at `position`
    facing `facing`: x out along facing, y along (-facing.y, facing.x) (Copy to Points turns the
    piece's +Z to the item's N with +Y up, so its width axis is up × N), bottom-centre at position."""
    (px, py, _), (fx, fy) = position, facing
    return [(px + fx * x - fy * y, py + fy * x + fx * y)        # (x, y) → world is a rotation: order kept
            for x, y in ((box.x[0], box.y[0]), (box.x[1], box.y[0]), (box.x[1], box.y[1]), (box.x[0], box.y[1]))]
