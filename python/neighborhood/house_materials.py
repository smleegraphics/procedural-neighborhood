"""House finishes: which texture and which colour each house's walls, trim and roof get (step 6).

A finish is a CC0 texture set (assets/houses/textures, ASSETS.md) and a target colour: the
average colour the finished surface should have. Materials multiply the texture by
`target / texture mean`, so a pale-yellow clapboard image painted sage averages sage. The
palettes are small, so a scene holds one material per (texture set, colour) actually used,
all sharing the same image files; no per-house material.

Picks use the shared variety module: one item per house and surface, its own stream per lot,
neighbours within NEIGHBOUR_RADIUS rarely sharing a finish.

Texture facts (measured, not tuned):
- tile: the ground size one image covers, metres (along, up). Poly Haven publishes each
  set's dimensions; WoodSiding009 (ambientCG publishes none) shows 8 boards on a 2:1 image,
  taken at the common 4-inch (0.1016 m) clapboard exposure.
- mean: the colour image's average in linear RGB (scripts/assets/measure_house_textures.py,
  OpenImageIO, sRGB decoded); a test re-measures them.
- rough_map: the roughness image's 2nd and 98th percentile, measured the same way;
  roughness: the real-world range it is remapped into (texture_sets.TextureSet), by surface
  kind below. The downloaded maps span whatever their capture gave (castle_wall_slates 0.18-0.84
  reads too glossy for stone; roof_slates_03 is a flat 1.0).
"""
from __future__ import annotations

from dataclasses import dataclass

from .texture_sets import TextureSet
from .variety import Item, Spec, assign

RGB = tuple[float, float, float]
# Real-world roughness by surface kind (typical PBR values for weathered exterior materials).
ROUGH_STONE = (0.70, 0.90)
ROUGH_CLAPBOARD = (0.50, 0.70)      # painted wood, satin
ROUGH_STUCCO = (0.80, 0.95)
ROUGH_SLATE = (0.60, 0.80)
ROUGH_SHINGLE = (0.80, 0.95)        # asphalt shingle (grey_roof_01 stands in)
TEXTURE_ROOT = "houses/textures"           # under the repo's assets/
CLAPBOARD_EXPOSURE = 0.1016                # metres of each board showing (4 inches)


def _ph(name: str, res: str, size: float, mean: RGB, roughness, rough_map, irregular: bool, albedo: float,
        up: float | None = None) -> TextureSet:
    """up: the tile's height when the maps were cropped off square (default: size)."""
    return TextureSet(f"{name}_diff_{res}.jpg", f"{name}_nor_gl_{res}.jpg", f"{name}_rough_{res}.jpg", (size, size if up is None else up),
                      mean, roughness, rough_map, irregular, albedo)


# albedo: each set's own mean luminance, so the set stays as photographed: finishes set the colour
# (Finish: tint = target / mean), and the house path doesn't read albedo.
TEXTURE_SETS: dict[str, TextureSet] = {
    "castle_wall_slates": _ph("castle_wall_slates", "2k", 2.5, (0.281, 0.232, 0.155), ROUGH_STONE, (0.18, 0.84), False, 0.237),   # coursed
    "rustic_stone_wall_02": _ph("rustic_stone_wall_02", "2k", 1.5, (0.253, 0.182, 0.112), ROUGH_STONE, (0.62, 0.82), True, 0.192),    # random rubble
    "stone_wall_04": _ph("stone_wall_04", "2k", 1.7, (0.176, 0.152, 0.132), ROUGH_STONE, (0.89, 0.98), False, 0.156),   # coursed
    "white_stucco_02": _ph("white_stucco_02", "1k", 1.8, (0.425, 0.42, 0.402), ROUGH_STUCCO, (0.87, 0.92), True, 0.420),
    # Ridge strip cropped off: 2048 x 1836 px, so 3.0 m wide by 3.0 * 1836 / 2048 m (scripts/assets/crop_roof_slates.py).
    "roof_slates_03": _ph("roof_slates_03", "2k", 3.0, (0.162, 0.156, 0.138), ROUGH_SLATE, (1.0, 1.0), False, 0.156,
                          up=3.0 * 1836 / 2048),
    "grey_roof_01": _ph("grey_roof_01", "1k", 8.0, (0.109, 0.106, 0.097), ROUGH_SHINGLE, (0.49, 1.0), False, 0.106),
    "WoodSiding009": TextureSet("WoodSiding009_1K_Color.jpg", "WoodSiding009_1K_NormalGL.jpg",
                                "WoodSiding009_1K_Roughness.jpg", (16 * CLAPBOARD_EXPOSURE, 8 * CLAPBOARD_EXPOSURE),
                                (0.59, 0.535, 0.35), ROUGH_CLAPBOARD, (0.68, 0.83), False, 0.533),
}


@dataclass(frozen=True)
class Finish:
    texture: str      # a TEXTURE_SETS key, or "" for plain paint (trim)
    color: RGB        # target average colour, linear RGB

    @property
    def tint(self) -> RGB:
        """What the texture is multiplied by to average `color` (plain paint: the colour)."""
        if not self.texture:
            return self.color
        m = TEXTURE_SETS[self.texture].mean
        return tuple(round(c / mc, 4) for c, mc in zip(self.color, m))


def _shade(texture: str, k: RGB) -> Finish:
    """The texture's own colour, warmed, cooled, darkened or lightened by k."""
    m = TEXTURE_SETS[texture].mean
    return Finish(texture, tuple(round(a * b, 4) for a, b in zip(m, k)))


# Palettes (Sam's OK, docs/DRAFT-houses-variety.md). Linear RGB.
STONE_WARMTH: tuple[RGB, ...] = ((0.92, 0.97, 1.06), (1.0, 1.0, 1.0), (1.06, 1.0, 0.9))    # cool, as is, warm
ROOF_SHADE: tuple[RGB, ...] = ((0.8, 0.8, 0.8), (1.0, 1.0, 1.0), (1.25, 1.25, 1.25))      # dark, as is, light
PAINTS: tuple[RGB, ...] = ((0.80, 0.80, 0.77),    # white
                           (0.80, 0.74, 0.58),    # cream
                           (0.82, 0.72, 0.42),    # pale yellow
                           (0.45, 0.52, 0.40),    # sage
                           (0.45, 0.53, 0.60),    # grey-blue
                           (0.62, 0.63, 0.62))    # pale grey
STUCCO: tuple[RGB, ...] = ((0.70, 0.68, 0.63), (0.72, 0.66, 0.55), (0.65, 0.60, 0.50))   # white, warm white, cream
STONES = ("castle_wall_slates", "rustic_stone_wall_02", "stone_wall_04")
STONE_WEIGHTS = (0.6, 0.2, 0.2)            # the schist-grey stone is the Main Line's

STONE_PLAIN = Finish(STONES[0], TEXTURE_SETS[STONES[0]].mean)   # stucco and clapboard houses' chimneys, Tudor base

WALL_FINISHES: dict[str, tuple[tuple[Finish, ...], tuple[float, ...]]] = {}
for _style in ("stone_colonial", "stone_ranch"):
    WALL_FINISHES[_style] = (tuple(_shade(s, k) for s in STONES for k in STONE_WARMTH),
                             tuple(w for w in STONE_WEIGHTS for _ in STONE_WARMTH))
WALL_FINISHES["clapboard_colonial"] = (tuple(Finish("WoodSiding009", c) for c in PAINTS), (1.0,) * len(PAINTS))
WALL_FINISHES["tudor_revival"] = (tuple(Finish("white_stucco_02", c) for c in STUCCO), (1.0,) * len(STUCCO))

ROOF_TEXTURE = {"stone_colonial": "roof_slates_03", "clapboard_colonial": "roof_slates_03",
                "tudor_revival": "roof_slates_03", "stone_ranch": "grey_roof_01"}
ROOF_FINISHES: dict[str, tuple[Finish, ...]] = {s: tuple(_shade(t, k) for k in ROOF_SHADE) for s, t in ROOF_TEXTURE.items()}

# Trim (porch posts and deck): plain paint per style, as before.
TRIM: dict[str, Finish] = {"stone_colonial": Finish("", (0.82, 0.81, 0.77)),
                           "clapboard_colonial": Finish("", (0.85, 0.85, 0.83)),
                           "tudor_revival": Finish("", (0.12, 0.09, 0.07)),
                           "stone_ranch": Finish("", (0.80, 0.79, 0.75))}

NEIGHBOUR_RADIUS = 30.0     # metres: the houses either side and across the street
# house_tone: at ±1 a style's lightest finish is this much likelier than its darkest (and the
# reverse at -1); finishes between are scaled by where their luminance falls in the style's range.
TONE_RATIO = 4.0


def luminance(c: RGB) -> float:
    """Relative luminance of a linear-RGB colour (Rec. 709 weights)."""
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def toned(finishes: tuple[Finish, ...], weights, tone: float) -> tuple[float, ...]:
    """`weights` biased towards the lighter (tone > 0) or darker (tone < 0) finishes. Each is
    scaled by TONE_RATIO ** (tone × z), z = its luminance's place in the finishes' own range
    (-0.5 darkest … 0.5 lightest), so every style shifts alike however close its finishes are.
    At tone 0 every factor is exactly 1.0: the weights, and so the picks, are unchanged."""
    lum = [luminance(f.color) for f in finishes]
    lo, hi = min(lum), max(lum)
    z = [((v - (lo + hi) / 2) / (hi - lo)) if hi > lo else 0.0 for v in lum]
    return tuple(w * TONE_RATIO ** (tone * zi) for w, zi in zip(weights, z))


# Every house and kit colour's linear luminance sits in ALBEDO_BAND: no darker than real black
# paint, no lighter than fresh white paint (tests/test_house_materials.py).
ALBEDO_BAND = (0.04, 0.85)

# Front doors and shutters (Sam's OK, docs/DRAFT-houses-variety.md): painted kit parts, linear RGB.
DOOR_PAINTS: tuple[RGB, ...] = ((0.04, 0.04, 0.04),    # black (real black paint: ~0.04, see ALBEDO_BAND)
                                (0.35, 0.03, 0.02),    # red
                                (0.03, 0.04, 0.11),    # navy
                                (0.02, 0.07, 0.04),    # dark green
                                (0.18, 0.02, 0.03),    # burgundy
                                (0.80, 0.80, 0.77),    # white
                                (0.30, 0.15, 0.06))    # natural wood
SHUTTER_PAINTS: tuple[RGB, ...] = ((0.04, 0.04, 0.04),   # black
                                   (0.02, 0.07, 0.04),   # dark green
                                   (0.03, 0.04, 0.11),   # navy
                                   (0.20, 0.26, 0.32),   # grey-blue
                                   (0.18, 0.02, 0.03))   # burgundy
# Garage doors (and back doors): quieter than the front door, never brighter than the trim.
GARAGE_PAINTS: tuple[RGB, ...] = ((0.66, 0.66, 0.63),   # white (painted steel)
                                  (0.52, 0.47, 0.38),   # almond
                                  (0.36, 0.37, 0.36),   # grey
                                  (0.13, 0.08, 0.05),   # dark brown (stained)
                                  (0.06, 0.06, 0.06))   # charcoal
GARAGE_PAINT_WEIGHTS = (0.4, 0.2, 0.15, 0.15, 0.1)
GARAGE_PIECES = ("garage_door", "garage_door_plain")   # with a row of lights, without (house_facades.KIT)
GARAGE_PIECE_WEIGHTS = (0.5, 0.5)
SHUTTER_PIECES = ("shutter", "shutter_panel")           # louvered, panelled (house_facades.KIT)
SHUTTER_PIECE_WEIGHTS = (0.6, 0.4)


@dataclass(frozen=True)
class Look:
    walls: Finish
    roof: Finish
    trim: Finish
    door: RGB = DOOR_PAINTS[1]              # front door paint
    shutter: RGB = SHUTTER_PAINTS[1]        # shutter paint
    shutter_piece: str = SHUTTER_PIECES[0]  # which shutter (louvered or panelled)
    garage: RGB = GARAGE_PAINTS[0]          # garage and back door paint
    garage_piece: str = GARAGE_PIECES[0]    # which garage door (lights or plain)
    stone: Finish | None = None             # chimneys and the Tudor's ground floor: a stone house's own walls

    def __post_init__(self):
        if self.stone is None:
            object.__setattr__(self, "stone", self.walls if self.walls.texture in STONES else STONE_PLAIN)


def pick_looks(seed: int, houses: list[tuple[int, str, tuple[float, float]]], tone: float = 0.0) -> dict[int, Look]:
    """A look per house, from (lot id, style, centre) in a stable order; `tone` is
    LayoutParams.house_tone (see toned)."""
    specs, items = {}, []
    for lot, style, centre in houses:
        finishes, weights = WALL_FINISHES[style]
        roofs = ROOF_FINISHES[style]
        specs[f"walls_{style}"] = Spec(1, len(finishes), yaw_jitter_deg=0.0, repeat_radius=NEIGHBOUR_RADIUS,
                                       finish_weights={"": toned(finishes, weights, tone)})
        specs[f"roof_{style}"] = Spec(1, len(roofs), yaw_jitter_deg=0.0, repeat_radius=NEIGHBOUR_RADIUS,
                                      finish_weights={"": toned(roofs, (1.0,) * len(roofs), tone)})
        items += [Item(f"Lot_{lot:04d}/Walls", f"walls_{style}", centre), Item(f"Lot_{lot:04d}/Roof", f"roof_{style}", centre),
                  Item(f"Lot_{lot:04d}/FrontDoor", "front_door", centre), Item(f"Lot_{lot:04d}/Shutters", "shutters", centre),
                  Item(f"Lot_{lot:04d}/GarageDoor", "garage_door", centre)]
    specs["front_door"] = Spec(1, len(DOOR_PAINTS), yaw_jitter_deg=0.0, repeat_radius=NEIGHBOUR_RADIUS)
    specs["shutters"] = Spec(len(SHUTTER_PIECES), len(SHUTTER_PAINTS), yaw_jitter_deg=0.0, repeat_radius=NEIGHBOUR_RADIUS,
                             variant_weights={"": SHUTTER_PIECE_WEIGHTS})
    specs["garage_door"] = Spec(len(GARAGE_PIECES), len(GARAGE_PAINTS), yaw_jitter_deg=0.0, repeat_radius=NEIGHBOUR_RADIUS,
                                variant_weights={"": GARAGE_PIECE_WEIGHTS}, finish_weights={"": GARAGE_PAINT_WEIGHTS})
    picks = assign(seed, "house_finish", items, specs)
    out = {}
    for (lot, style, _), wall, roof, door, shutters, garage in zip(houses, *(picks[k::5] for k in range(5))):
        out[lot] = Look(WALL_FINISHES[style][0][wall.finish], ROOF_FINISHES[style][roof.finish], TRIM[style],
                        DOOR_PAINTS[door.finish], SHUTTER_PAINTS[shutters.finish], SHUTTER_PIECES[shutters.variant],
                        GARAGE_PAINTS[garage.finish], GARAGE_PIECES[garage.variant])
    return out


def material_name(f: Finish) -> str:
    """One material per (texture, colour) a scene uses, named by both."""
    if not f.texture:
        return "Paint_" + "_".join(f"{round(c * 1000):03d}" for c in f.color)
    finishes = [x for x in _all_textured() if x.texture == f.texture]
    return f"{f.texture}_{finishes.index(f)}"


def _all_textured() -> list[Finish]:
    seen = []
    for fs, _ in WALL_FINISHES.values():
        seen += [f for f in fs if f not in seen]
    for fs in ROOF_FINISHES.values():
        seen += [f for f in fs if f not in seen]
    return seen


def texture_files(texture: str) -> list[str]:
    t = TEXTURE_SETS[texture]
    return [f"{TEXTURE_ROOT}/{texture}/{name}" for name in (t.color, t.normal, t.rough)]


def wall_colors() -> tuple[RGB, ...]:
    """Every wall finish's average colour, sorted: what distant houses are painted (surroundings)."""
    return tuple(sorted({f.color for fs, _ in WALL_FINISHES.values() for f in fs}))
