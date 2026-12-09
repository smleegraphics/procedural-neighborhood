"""Which CC0 texture each ground surface uses (PLAN §4.3 step 9; files in assets/yards/textures).

A surface (lawn, concrete, ...) has one or more candidate texture sets. Each owner (a lot, or a
road's verge) picks one per surface through the shared variety module, keyed by
"<owner>/<surface>", so a lot's front and back lawns match, a patio keeps one paving, and
neighbours within REPEAT_RADIUS differ while another candidate is left. Surfaces not listed
here keep their flat colour (usd_looks.SURFACE_LOOKS).

Picked by eye from a contact sheet of every candidate set (Dec 5; the rejected downloads were
removed Dec 8: leafy_grass and sparse_grass read as dormant brown grass, Concrete040 as tan
exposed aggregate, PavingStones053 is a grass-grid paver, Asphalt025C a black sealcoat):
- lawn: Grass001, Grass004;
- concrete: Concrete034, Concrete046;
- asphalt: Asphalt031 (grey), Asphalt033 (warm);
- flagstone: PavingStones054, precast_stone_paving;
- bluestone: precast_stone_paving tinted blue-grey (cut square slabs);
- brick: rectangular_paving and patterned_paving (basketweave), tinted brick red;
- pavers: patio_tiles, patterned_paving, square_brick_paving.

`mean` is each colour map's measured average (linear RGB, sRGB decoded with OpenImageIO, as
v1-houses measures). A tint is target / mean, so it moves a set's average onto the target and
keeps its detail; it goes through usd_looks.author_textured's one tint path.
"""
from __future__ import annotations

from dataclasses import dataclass

from .texture_sets import RGB, TextureSet

TEXTURE_ROOT = "yards/textures"      # under the repo's assets/
STREAM = "yards"                     # scene folder: assets/textures/yards/<set>/
REPEAT_RADIUS = 40.0                 # metres: owners closer than this don't share a texture


Range = tuple[float, float]


# Irregular sets (no grid, courses or stones of a set size) get a second, turned and rescaled
# sample to break the repeat: grass, asphalt and concrete. Flagstone and pavers would ghost (two
# stone sizes blended), so they rely on macro noise only.
IRREGULAR = ("Grass", "Asphalt", "Concrete", "Gravel", "WoodChips")


def _acg(name: str, res: str, tile: Range, mean: RGB, roughness: Range, rough_map: Range, albedo: float) -> TextureSet:
    return TextureSet(f"{name}_{res}-JPG_Color.jpg", f"{name}_{res}-JPG_NormalGL.jpg",
                      f"{name}_{res}-JPG_Roughness.jpg", tile, mean, roughness, rough_map,
                      name.startswith(IRREGULAR), albedo)


def _ph(name: str, res: str, tile: Range, mean: RGB, roughness: Range, rough_map: Range, albedo: float) -> TextureSet:
    return TextureSet(f"{name}_diff_{res}.jpg", f"{name}_nor_gl_{res}.jpg", f"{name}_rough_{res}.jpg", tile, mean,
                      roughness, rough_map, name.startswith(IRREGULAR), albedo)


# Real-world roughness ranges (lo, hi) each set's map is remapped into (texture_sets.TextureSet).
# Values from the Dec 5 brief (typical PBR roughness for dry outdoor surfaces: grass near-diffuse;
# concrete, asphalt and pavers rough but less so). Not checked against a measured source; tuned
# by eye in Karma (before/after renders, Dec 5).
GRASS: Range = (0.80, 1.00)
CONCRETE: Range = (0.60, 0.90)
ASPHALT: Range = (0.70, 0.95)
PAVERS: Range = (0.60, 0.85)
MULCH: Range = (0.85, 1.00)
GRAVEL: Range = (0.75, 0.95)       # my call (the brief has none): loose crushed stone, rougher than pavers
# rough_map: the map's measured 2nd and 98th percentile (raw .r, OpenImageIO, Dec 5).
# albedo: the surface's real mean reflectance (linear luminance) the colour map is scaled to, so a
# photo's exposure no longer sets brightness (texture_sets.TextureSet.gain). Sources (Dec 5):
# - asphalt: 0.04-0.05 new, 0.09-0.18 weathered (Wikipedia albedo table; PVsyst via Sandia PVPMC;
#   NREL); grey-card render of the old road measured 0.19, reading as concrete (Streets).
# - concrete: 0.25-0.35 aged (PVsyst via Sandia; studio-397 PBR chart 0.2-0.3).
# - concrete pavers 0.23 (measured in situ, arXiv 2408.08317).
# - grass: published 0.15-0.26 is broadband solar, including near-infrared where leaves are bright;
#   visible reflectance is lower. 0.12 is MY ESTIMATE, not from a source: between the two lawn
#   photos' own means (0.093, 0.147), which equalises them.
# - gravel 0.25 and mulch: my estimates (no source found); mulch is tinted to MULCH_BROWN anyway.
ASPHALT_WORN, ASPHALT_DARK = 0.12, 0.09
CONCRETE_AGED, PAVER, GRASS_VIS, GRAVEL_A = 0.30, 0.23, 0.12, 0.25


# tile: metres one repeat covers (along x, along y), set from the pattern's real size: a
# paving slab ~0.6 m, a brick ~0.2 m; grass, asphalt and concrete 2-3 m so the repeat doesn't show.
TEXTURE_SETS: dict[str, TextureSet] = {
    "Grass001": _acg("Grass001", "2K", (3.0, 3.0), (0.061, 0.110, 0.023),
        GRASS, (0.37, 0.73), GRASS_VIS),
    "Grass004": _acg("Grass004", "2K", (3.0, 3.0), (0.129, 0.164, 0.035),
        GRASS, (0.09, 0.50), GRASS_VIS),
    "Concrete034": _acg("Concrete034", "1K", (4.0, 2.0), (0.482, 0.482, 0.482),
        CONCRETE, (0.49, 0.58), CONCRETE_AGED),   # 1024 x 512
    "Concrete046": _acg("Concrete046", "1K", (2.5, 2.5), (0.609, 0.616, 0.487),
        CONCRETE, (0.39, 0.58), CONCRETE_AGED),
    "Asphalt031": _acg("Asphalt031", "2K", (3.0, 3.0), (0.199, 0.199, 0.199),
        ASPHALT, (0.34, 0.69), ASPHALT_WORN),
    "Asphalt033": _acg("Asphalt033", "2K", (3.0, 3.0), (0.094, 0.085, 0.065),
        ASPHALT, (0.67, 0.89), ASPHALT_DARK),
    "PavingStones054": _acg("PavingStones054", "1K", (2.0, 3.0), (0.269, 0.229, 0.138),
        PAVERS, (0.42, 0.72), PAVER),   # 683 x 1024
    "precast_stone_paving": _ph("precast_stone_paving", "1k", (2.4, 2.4), (0.176, 0.135, 0.085),
        PAVERS, (0.72, 0.92), PAVER),
    "rectangular_paving": _ph("rectangular_paving", "1k", (1.6, 1.6), (0.215, 0.151, 0.093),
        PAVERS, (0.82, 0.89), PAVER),
    "patterned_paving": _ph("patterned_paving", "1k", (1.2, 1.2), (0.101, 0.090, 0.080),
        PAVERS, (0.91, 0.93), PAVER),
    "square_brick_paving": _ph("square_brick_paving", "1k", (1.0, 1.0), (0.128, 0.097, 0.060),
        PAVERS, (0.82, 0.88), PAVER),
    "WoodChips002": _acg("WoodChips002", "1K", (1.5, 1.5), (0.691, 0.457, 0.269),
        MULCH, (0.49, 0.72), 0.0555),   # 1024 x 512
    "Gravel022": _acg("Gravel022", "1K", (1.5, 1.5), (0.226, 0.214, 0.173),
        GRAVEL, (0.34, 0.54), GRAVEL_A),
    "Gravel023": _acg("Gravel023", "1K", (1.5, 1.5), (0.707, 0.681, 0.627),
        GRAVEL, (0.35, 0.54), GRAVEL_A),
    "patio_tiles": _ph("patio_tiles", "1k", (2.0, 2.0), (0.445, 0.223, 0.095),
        PAVERS, (0.62, 0.66), PAVER),
}

# Target colours (linear sRGB) of tinted variants. Sources (Dec 5):
# - BRICK_RED: "Brick" in the Physically Based database (api.physicallybased.info/materials),
#   colour [0.262, 0.095, 0.061]. A curated PBR value, not a spectral measurement.
# - BLUESTONE, MULCH_BROWN: MY ESTIMATES. No published measured colour found: USGS/ECOSTRESS spectra
#   need a download (not yet approved), and no CIELAB measurement of either was found.
BRICK_RED: RGB = (0.262, 0.095, 0.061)
BLUESTONE: RGB = (0.12, 0.13, 0.15)        # estimate: blue-grey Pennsylvania sandstone
MULCH_BROWN: RGB = (0.08, 0.05, 0.03)      # estimate: dark shredded-hardwood mulch


@dataclass(frozen=True)
class Variant:
    """One material: one or two texture sets blended by world noise (mtlx_looks.author_mtlx),
    and the average colour layer 0 is tinted to (None = as photographed). The tint is a primvar,
    so variants that share sets share a material."""
    sets: tuple[str, ...]
    target: RGB | None = None

    @property
    def name(self) -> str:
        return "_".join(self.sets)

    @property
    def base_tint(self) -> RGB:
        """target / layer 0's mean after its albedo gain (the builder applies the gain first)."""
        if self.target is None:
            return (1.0, 1.0, 1.0)
        tex = TEXTURE_SETS[self.sets[0]]
        return tuple(round(t / (m * tex.gain), 4) for t, m in zip(self.target, tex.mean))


# Surface → its material variants. Where a surface used to alternate sets per lot (lawn, concrete,
# asphalt), one material now blends both by low-frequency noise, so there's no seam at lot lines;
# lots differ by tint and texture offset instead. Patterned pavings keep one set per variant.
SURFACE_MATERIALS: dict[str, tuple[Variant, ...]] = {
    "lawn": (Variant(("Grass001", "Grass004")),),
    "grass": (Variant(("Grass001", "Grass004")),),
    "concrete": (Variant(("Concrete034", "Concrete046")),),
    "asphalt": (Variant(("Asphalt031", "Asphalt033")),),
    # Roads: one set, Asphalt031 at the worn albedo (0.12, aged residential asphalt), with only the
    # slow macro drift. A street is one pour: its tone shifts gradually, never in the sharp-edged
    # 10-25 m patches the two-set layer mask makes (calibrated, still 1.22x patch to patch; Sam's
    # top visual complaint). Drives and lawns keep two sets. Roads get their own material now. No
    # sealcoat black: it reads as a driveway, not a street (Streets, Dec 5).
    "road": (Variant(("Asphalt031",)),),
    "flagstone": (Variant(("PavingStones054",)), Variant(("precast_stone_paving",))),
    "bluestone": (Variant(("precast_stone_paving",), BLUESTONE),),
    "brick": (Variant(("rectangular_paving",), BRICK_RED), Variant(("patterned_paving",), BRICK_RED)),
    # Verge: the township's mown strip, the lawn material tinted drier (shares its material).
    "verge_grass": (Variant(("Grass001", "Grass004")),),
    "mulch": (Variant(("WoodChips002",), MULCH_BROWN),),
    "gravel": (Variant(("Gravel022", "Gravel023")),),
    "pavers": (Variant(("patio_tiles",)), Variant(("patterned_paving",)), Variant(("square_brick_paving",))),
}

# Per-owner colour shifts on top of a variant's base tint (multipliers, linear RGB): a lawn a
# little greener or drier, a drive freshly sealed (near-black sealcoat) or faded.
TINTS: dict[str, tuple[RGB, ...]] = {
    "lawn": ((1.0, 1.0, 1.0), (0.90, 1.0, 0.85), (1.08, 1.03, 0.90)),
    "grass": ((1.0, 1.0, 1.0), (0.90, 1.0, 0.85), (1.08, 1.03, 0.90)),
    "asphalt": ((1.0, 1.0, 1.0), (0.45, 0.45, 0.46), (1.06, 1.02, 0.94)),
    "concrete": ((1.0, 1.0, 1.0), (0.92, 0.92, 0.90), (1.04, 1.03, 1.0)),
    "road": ((1.0, 1.0, 1.0), (0.90, 0.90, 0.90), (1.05, 1.03, 0.98)),
    "verge_grass": ((1.12, 1.05, 0.80), (1.05, 1.0, 0.85), (1.15, 1.08, 0.78)),   # drier, yellower than lawns
}
DEFAULT_TINTS: tuple[RGB, ...] = ((1.0, 1.0, 1.0), (0.93, 0.93, 0.93), (1.06, 1.04, 1.0))


@dataclass(frozen=True)
class Look:
    variant: Variant
    tint: RGB                     # base tint x the owner's shift
    offsets: tuple[tuple[float, float], ...]   # per layer, in repeats


def pick_looks(seed: int, owners: list[tuple[str, str, tuple[float, float]]]) -> dict[str, Look]:
    """(owner, surface, plan position) in a stable order → "<owner>/<surface>" → Look, for every
    surface with a material; others are left out. Variant x tint through the shared variety
    module (neighbours within REPEAT_RADIUS differ while another pair is left); offsets from
    the owner's own stream."""
    from .rng import stream
    from .variety import Item, Spec, assign
    items = [Item(f"{o}/{s}", s, pos) for o, s, pos in owners if s in SURFACE_MATERIALS]
    specs = {s: Spec(variants=len(v), finishes=len(TINTS.get(s, DEFAULT_TINTS)), yaw_jitter_deg=0.0,
                     repeat_radius=REPEAT_RADIUS) for s, v in SURFACE_MATERIALS.items()}
    out = {}
    for it, p in zip(items, assign(seed, "ground_look", items, specs)):
        v = SURFACE_MATERIALS[it.kind][p.variant]
        shift = TINTS.get(it.kind, DEFAULT_TINTS)[p.finish]
        r = stream(seed, f"ground_st:{it.key}")
        offsets = tuple((round(r.random(), 4), round(r.random(), 4)) for _ in v.sets)
        out[it.key] = Look(v, tuple(round(b * c, 4) for b, c in zip(v.base_tint, shift)), offsets)
    return out
