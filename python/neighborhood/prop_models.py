"""Real yard props that replace the blockout boxes: Poly Haven (CC0) and Sketchfab (CC-BY)
models, and procedural kit pieces (prop_kit) for kinds no model fits.

Built once by `scripts/build/build_props.py` (hython, for PIL) into assets/props/; scenes
reference them. yards.py stays the source of truth for what goes where and how big
(PropKind sizes); this module decides how each prop looks.

Asset layout (assets/props/):

    library.json                the manifest: one row per model (kinds, source, bounds, tris)
    <model>/<model>.usda        the interface: /Prop with its materials and collider; it
                                payloads its meshes from
    <model>/geom.usdc           one Mesh per material, a single "st" UV set
    textures/<source>/<file>    1K textures

Prop frame: metres, Z up, front along +X (a Prop's heading), the footprint's bounding box
centred on the origin, the base on z = 0.

Fit: a "box" model is scaled to its kind's height, then each footprint axis toward the
kind's box by at most MAX_STRETCH either way (more would visibly distort it); what remains is
reported by `fit_problems`. "height" scales uniformly to the kind's height (an umbrella pole);
"footprint" uniformly to the largest size whose footprint fits the kind's, its height left free
(a lounger with its back raised, a grill with its lid open, a canopy's disc). A kit ("exact")
model is built to size and never scaled.

Parts: a source can give one part of a download to a kind (an umbrella's pole and its canopy
are separate props in the layout): "pole" keeps the triangles within POLE_RADIUS of the
vertical axis, "canopy" what is off the axis in its upper half (a base stand is dropped).
Each part sits on z = 0 in its own model; the canopy's
instance is lifted to its kind's base (PropKind.base).

Finish: every prop instance carries its colour (the finish's, else its kind's) twice, as
constant primvars on its instance root (WORKSTREAMS 12e(2), 12e(5)): `finish` float4
(rgb / FINISH_GREY, 1) into UsdUVTexture inputs:scale of textured finish materials, whose
albedo the build neutralised to grey with mean FINISH_GREY; and `finish_rgb` color3f into the
diffuseColor of untextured finish materials.

Collider: a Cube round the model's bounds with purpose guide AND visibility invisible, so no
viewer that draws guides shows a box over the model. PhysX colliding with an invisible prim is
unverified in Isaac (on the Isaac run list).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path, PurePosixPath

import numpy as np

from .rng import stream
from .yards import FINISHES, PROPS, Prop, Yard

REPO = Path(__file__).resolve().parents[2]
LIBRARY_DIR = PurePosixPath("assets/props")
MANIFEST = "library.json"
TEXTURES = "textures"
ROOT_PRIM = "Prop"
MAX_STRETCH = 1.25        # largest extra scale of one footprint axis over the height fit, either way
FOOTPRINT_TOL = 0.10      # share of a kind's depth/width a fitted model may stick out past its box
UNDERSIZE_TOL = 0.30      # share it may fall short by (inside its box it never collides; much smaller looks sparse)
FIT_SLACK = 0.03          # metres either way always allowed: a pole's few cm are modelling detail, not a misfit
HEAD_HEIGHT = 2.0         # metres: an exact model's footprint is measured below this (a hoop's board overhangs above)
FINISH_GREY = 0.75        # linear mean of a neutralised finish albedo
FINISH_DETAIL = 0.5       # share of the albedo's own contrast a neutralised texture keeps
FINISH = "finish"         # float4 primvar → UsdUVTexture inputs:scale
FINISH_RGB = "finish_rgb" # color3f primvar → diffuseColor
STREAM = "props"
POLE_RADIUS = 0.06        # metres from the axis: an umbrella's pole (part "pole")
CANOPY_FROM = 0.5         # share of an umbrella's height its canopy starts above (below: the pole and its stand)
FITS = ("box", "height", "footprint", "exact")


@dataclass(frozen=True)
class Source:
    """Where one model comes from and how to bring it into the prop frame."""
    name: str                          # model name: folder under assets/props
    kinds: tuple[str, ...]             # PROPS keys it serves
    origin: str                        # polyhaven | sketchfab | kit
    ref: str                           # Poly Haven id | Sketchfab uid | prop_kit.BUILDERS key
    title: str
    author: str
    license: str
    url: str
    yaw: float = 0.0                   # degrees about Z (after Y up → Z up) that turn its front to +X
    unit: float = 1.0                  # metres per file unit
    finish: tuple[str, ...] = ("*",)   # glTF material names that take the finish ("*" = every one)
    keep: tuple[str, ...] = ()         # only mesh nodes whose name contains one of these
    drop: tuple[str, ...] = ()         # leave out mesh nodes whose name contains one of these
    fit: str = "box"                   # one of FITS
    part: str | None = None            # pole | canopy: one part of the download (see the module docstring)

    def include(self, node: str) -> bool:
        if self.keep and not any(k in node for k in self.keep):
            return False
        return not any(d in node for d in self.drop)

    def finishes(self, material: str) -> bool:
        return "*" in self.finish or material in self.finish


PH = "https://polyhaven.com/a/"
SF = "https://sketchfab.com/3d-models/"
SOURCES: tuple[Source, ...] = (
    Source("ph_monobloc_chair", ("chair",), "polyhaven", "plastic_monobloc_chair_01", "Plastic Monobloc Chair 01",
           "Poly Haven", "CC0", PH + "plastic_monobloc_chair_01", yaw=90.0),
    Source("ph_painted_chair", ("chair",), "polyhaven", "painted_wooden_chair_01", "Painted Wooden Chair 01",
           "Poly Haven", "CC0", PH + "painted_wooden_chair_01", yaw=90.0),
    Source("ph_round_table", ("table", "bistro_table"), "polyhaven", "round_wooden_table_02", "Round Wooden Table 02",
           "Poly Haven", "CC0", PH + "round_wooden_table_02"),
    Source("ph_side_table", ("side_table",), "polyhaven", "side_table_01", "Side Table 01",
           "Poly Haven", "CC0", PH + "side_table_01"),
    # Sketchfab, CC BY 4.0 (credit in ASSETS.md). Grills and loungers keep their own look (no
    # finish: the layout gives a grill none, and a lounger's finish would tint its cushion too).
    Source("sf_gas_grill", ("grill",), "sketchfab", "bf4c7bcb6d184667822986614a7c5e97", "Gas Grill", "wendyanna",
           "CC BY 4.0", SF + "gas-grill-bf4c7bcb6d184667822986614a7c5e97", yaw=90.0, finish=()),
    Source("sf_propane_grill", ("grill",), "sketchfab", "cef10222f7fa40e183d0ee8e35652ed5", "Propane Grill",
           "ghostbusterjeffrey", "CC BY 4.0", SF + "propane-grill-cef10222f7fa40e183d0ee8e35652ed5", yaw=90.0,
           finish=(), fit="footprint"),        # lid open: its height is the lid's, not the grill's
    Source("sf_sun_lounger", ("lounger",), "sketchfab", "974e74f55bbd4dc9a85c4a48fc987a18", "Sun lounger 3D",
           "rodestrela", "CC BY 4.0", SF + "sun-lounger-3d-974e74f55bbd4dc9a85c4a48fc987a18", yaw=90.0, unit=0.01,
           fit="footprint"),                   # back raised: taller than the kind's flat box
    Source("sf_teak_lounger", ("lounger",), "sketchfab", "a150189e9a92485897ed2dcfc1856c17", "teak sun lounger",
           "nonsenseblve", "CC BY 4.0", SF + "teak-sun-lounger-a150189e9a92485897ed2dcfc1856c17", yaw=90.0,
           finish=(), fit="footprint"),
    Source("sf_us_mailbox", ("mailbox",), "sketchfab", "132c790ac74c42a0bb1a5fc7e3d43d7e", "Home US Mailbox",
           "Glowbox 3D", "CC BY 4.0", SF + "home-us-mailbox-132c790ac74c42a0bb1a5fc7e3d43d7e", yaw=90.0, finish=()),
    Source("sf_rural_mailbox", ("mailbox", "mailbox_white"), "sketchfab", "52cd14f6b8f54bb6bb26d728c02fd9e2",
           "Mailbox LP", "yevheniia", "CC BY 4.0", SF + "mailbox-lp-52cd14f6b8f54bb6bb26d728c02fd9e2",
           drop=("spiderweb",)),
    Source("sf_market_umbrella_pole", ("umbrella_pole",), "sketchfab", "d6c9705a4f8e421ea473196ab9910088",
           "White outdoor Umbrella", "Ngo.Phuoc.Truong", "CC BY 4.0",
           SF + "white-outdoor-umbrella-d6c9705a4f8e421ea473196ab9910088", finish=(), fit="height", part="pole"),
    Source("sf_market_umbrella_canopy", ("umbrella_canopy",), "sketchfab", "d6c9705a4f8e421ea473196ab9910088",
           "White outdoor Umbrella", "Ngo.Phuoc.Truong", "CC BY 4.0",
           SF + "white-outdoor-umbrella-d6c9705a4f8e421ea473196ab9910088", fit="footprint", part="canopy"),
    Source("sf_patio_umbrella_pole", ("umbrella_pole",), "sketchfab", "258d0f6f96274a06b806e6f0ca399a8c",
           "Outdoor umbrella", "Khoa Nguyen", "CC BY 4.0", SF + "outdoor-umbrella-258d0f6f96274a06b806e6f0ca399a8c",
           keep=("Cylinder_Patio",), finish=(), fit="height", part="pole"),
    Source("sf_patio_umbrella_canopy", ("umbrella_canopy",), "sketchfab", "258d0f6f96274a06b806e6f0ca399a8c",
           "Outdoor umbrella", "Khoa Nguyen", "CC BY 4.0", SF + "outdoor-umbrella-258d0f6f96274a06b806e6f0ca399a8c",
           keep=("Cylinder_Patio",), fit="footprint", part="canopy"),
    Source("sf_garden_shed", ("shed",), "sketchfab", "9211065317ae4705b4b42bcb336585a4", "Wooden Garden Shed",
           "Poligonik", "CC BY 4.0", SF + "wooden-garden-shed-9211065317ae4705b4b42bcb336585a4", yaw=90.0,
           finish=()),                         # door on the file's +Z: turned to +X
    Source("sf_play_set", ("play_set",), "sketchfab", "d53382042f2f424e83f5e4368866fb96",
           "Backyard playset (scanned with Dot3D + Claude)", "DotProduct", "CC BY 4.0",
           SF + "backyard-playset-scanned-with-dot3d-claude-d53382042f2f424e83f5e4368866fb96", finish=()),
    Source("kit_lamp_post", ("lamp_post",), "kit", "lamp_post", "Lantern post (procedural)", "this repo", "CC0", "",
           fit="exact"),
    Source("kit_hoop", ("hoop",), "kit", "hoop", "Basketball hoop (procedural)", "this repo", "CC0", "", fit="exact"),
    Source("kit_table_long", ("table_long",), "kit", "table_long", "Slatted dining table (procedural)", "this repo",
           "CC0", "", fit="exact"),
    Source("kit_pool_gate", ("pool_gate",), "kit", "pool_gate", "Pool gate leaf (procedural)", "this repo", "CC0", "",
           fit="exact"),
)
SOURCE = {s.name: s for s in SOURCES}


def _part_sets(sources: tuple[Source, ...]) -> dict[str, tuple[str, ...]]:
    """kind → the kinds cut as parts from the same downloads as it (an umbrella's pole and canopy):
    one prop in pieces, which a lot takes from a single download (`pick`)."""
    by_ref: dict[str, set[str]] = {}
    for s in sources:
        if s.part:
            by_ref.setdefault(s.ref, set()).update(s.kinds)
    out: dict[str, tuple[str, ...]] = {}
    for kinds in by_ref.values():
        group = tuple(sorted(kinds))
        for k in group:
            if out.get(k, group) != group:
                raise ValueError(f"kind {k!r} is a part of two different sets: {out[k]} and {group}")
            out[k] = group
    return out


PART_SETS = _part_sets(SOURCES)


@dataclass(frozen=True)
class Model:
    """A built model: one row of library.json."""
    name: str
    kinds: tuple[str, ...]
    file: str                          # <model>/<model>.usda, under assets/props
    files: tuple[str, ...]             # every file it needs, under assets/props
    tris: int
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    ground_min: tuple[float, float]    # footprint below HEAD_HEIGHT
    ground_max: tuple[float, float]
    fit: str = "box"

    @property
    def size(self) -> tuple[float, float, float]:
        return tuple(b - a for a, b in zip(self.bounds_min, self.bounds_max))


# --- the library ---------------------------------------------------------------------------------

def library_path(repo: Path = REPO) -> Path:
    return repo / LIBRARY_DIR / MANIFEST


@lru_cache(maxsize=4)
def _load(path: str, mtime: float) -> tuple[Model, ...]:
    rows = json.loads(Path(path).read_text())["models"]
    return tuple(Model(**{**r, "kinds": tuple(r["kinds"]), "files": tuple(r["files"]),
                          "bounds_min": tuple(r["bounds_min"]), "bounds_max": tuple(r["bounds_max"]),
                          "ground_min": tuple(r["ground_min"]), "ground_max": tuple(r["ground_max"])})
                 for r in rows)


def library(repo: Path = REPO) -> tuple[Model, ...]:
    """The built models whose files are all present (an un-pulled or missing model is skipped,
    so its kind falls back to the box), and of a part (PART_SETS) only those whose download has
    every part of its set built, so `pick` always finds a whole set. Empty if nothing is built."""
    p = library_path(repo)
    if not p.is_file():
        return ()
    lib_dir = p.parent
    built = tuple(m for m in _load(str(p), p.stat().st_mtime) if all((lib_dir / f).is_file() for f in m.files))
    return tuple(m for m in built if _whole_set(m, built))


def _whole_set(model: Model, lib: tuple[Model, ...]) -> bool:
    """A part model counts only beside a model of every other kind of its set from its own download."""
    src = SOURCE.get(model.name)
    if src is None or not src.part:
        return True
    want = {k2 for k in model.kinds for k2 in PART_SETS[k]}
    have = {k for m in lib if (s := SOURCE.get(m.name)) and s.ref == src.ref for k in m.kinds}
    return want <= have


def models_for(kind: str, lib: tuple[Model, ...]) -> list[Model]:
    return sorted((m for m in lib if kind in m.kinds), key=lambda m: m.name)


def modelled_kinds(lib: tuple[Model, ...] | None = None) -> frozenset[str]:
    """The prop kinds a real model replaces; the rest stay boxes (yards.solids)."""
    lib = library() if lib is None else lib
    return frozenset(k for m in lib for k in m.kinds)


def write_library(models: list[Model], repo: Path = REPO) -> Path:
    p = library_path(repo)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"models": [asdict(m) for m in sorted(models, key=lambda m: m.name)]}, indent=1) + "\n")
    return p


# --- fit and pick --------------------------------------------------------------------------------

def kind_box(kind: str) -> tuple[float, float, float]:
    """(depth along the heading, width across it, height) of a kind's box."""
    k = PROPS[kind]
    d, w, h = k.size
    return (d, d, h) if k.disc else (d, w, h)


def fit_scale(model: Model, kind: str) -> tuple[float, float, float]:
    """Scale (x, y, z) that fits a model to a kind (see the module docstring)."""
    if model.fit == "exact":
        return (1.0, 1.0, 1.0)
    d, w, h = kind_box(kind)
    ex, ey, ez = model.size
    if model.fit == "height":
        return (h / ez,) * 3
    if model.fit == "footprint":
        s = min(d / ex, w / ey)
        return (s, s, s)
    s = h / ez
    sx = s * min(max(d / (ex * s), 1 / MAX_STRETCH), MAX_STRETCH)
    sy = s * min(max(w / (ey * s), 1 / MAX_STRETCH), MAX_STRETCH)
    return (sx, sy, s)


def fitted_footprint(model: Model, kind: str) -> tuple[float, float]:
    """(depth, width) the model covers once fitted: its whole box, or (exact, height) its footprint
    below HEAD_HEIGHT (measured before fitting)."""
    sx, sy, _ = fit_scale(model, kind)
    if model.fit in ("exact", "height"):    # what stands on the ground; above head height may overhang
        return ((model.ground_max[0] - model.ground_min[0]) * sx, (model.ground_max[1] - model.ground_min[1]) * sy)
    return (model.size[0] * sx, model.size[1] * sy)


def fitted_height(model: Model, kind: str) -> float:
    return model.size[2] * fit_scale(model, kind)[2]


def fit_problems(lib: tuple[Model, ...]) -> list[str]:
    """Every model's fitted footprint at most FOOTPRINT_TOL past each kind's box it serves, and at
    most UNDERSIZE_TOL short of it (or FIT_SLACK either way, whichever is more)."""
    out = []
    for m in lib:
        for k in m.kinds:
            d, w, _ = kind_box(k)
            fd, fw = fitted_footprint(m, k)
            for what, got, want in (("depth", fd, d), ("width", fw, w)):
                over, under = max(want * FOOTPRINT_TOL, FIT_SLACK), max(want * UNDERSIZE_TOL, FIT_SLACK)
                if got > want + over + 1e-6 or got < want - under - 1e-6:
                    out.append(f"{m.name} as {k}: {what} {got:.2f} m, kind {want:.2f} m")
    return out


def pick(seed: int, lot: int, kind: str, lib: tuple[Model, ...]) -> Model | None:
    """The model a lot uses for a kind: one draw per (lot, kind) from its own stream (12d), so a
    lot's chairs match and nothing upstream reshuffles it. A part of a set (PART_SETS: an
    umbrella's pole and canopy) is drawn once per (lot, set) as a download, and each kind takes
    its part from that download, so the pieces of one prop always match. None if the kind has
    no model."""
    ms = models_for(kind, lib)
    if not ms:
        return None
    group = PART_SETS.get(kind)
    if group is None:
        return ms[stream(seed, f"{STREAM}/{lot}/{kind}").randrange(len(ms))]
    refs = sorted({SOURCE[m.name].ref for m in ms})    # library() keeps only whole sets
    ref = refs[stream(seed, f"{STREAM}/{lot}/{'+'.join(group)}").randrange(len(refs))]
    return next(m for m in ms if SOURCE[m.name].ref == ref)


def prop_color(p: Prop) -> tuple[float, float, float]:
    return FINISHES[p.finish][1] if p.finish else PROPS[p.kind].color


@dataclass(frozen=True)
class Placed:
    """One prop as a model instance: what authoring and the manifest both need."""
    path_name: str                     # Dressing child name
    model: Model
    position: tuple[float, float, float]
    yaw: float                         # degrees
    scale: tuple[float, float, float]
    color: tuple[float, float, float]
    label: str


def placed(seed: int, yard: Yard, lib: tuple[Model, ...]) -> list[Placed]:
    """The yard's props that a model replaces, in the yard's order."""
    out = []
    for p in yard.props:
        m = pick(seed, yard.lot, p.kind, lib)
        if m is None:
            continue
        out.append(Placed(p.name, m, (p.position[0], p.position[1], PROPS[p.kind].base),
                          math.degrees(math.atan2(p.heading[1], p.heading[0])), fit_scale(m, p.kind),
                          prop_color(p), PROPS[p.kind].label))
    return out


def scene_files(models) -> dict[str, str]:
    """{scene path: path under the repo's assets/} for scene_assets.record_assets. The library's
    layout is kept, so the copies resolve as they are."""
    lib = PurePosixPath(*LIBRARY_DIR.parts[1:])
    return {(PurePosixPath(LIBRARY_DIR.parts[0]) / lib / f).as_posix(): (lib / f).as_posix()
            for m in sorted(set(models), key=lambda m: m.name) for f in m.files}


# --- texture neutralising (pure numpy; the build does the image IO) -------------------------------

def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def neutralise(rgb: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """An sRGB albedo (h, w, 3) in 0..1 → grey sRGB whose linear mean (over `mask`, the texels
    the model uses) is FINISH_GREY, keeping FINISH_DETAIL of its contrast. Tinted by a finish
    colour / FINISH_GREY it averages to exactly that colour."""
    lin = srgb_to_linear(rgb)
    lum = lin @ np.array([0.2126, 0.7152, 0.0722])
    sel = lum[mask] if mask is not None and mask.any() else lum
    mean = float(sel.mean()) or 1.0
    grey = FINISH_GREY * (1.0 + FINISH_DETAIL * (lum / mean - 1.0))
    return np.repeat(linear_to_srgb(grey)[..., None], 3, axis=2)


# --- into the prop frame (pure numpy; used by the build) ------------------------------------------

def frame_transform(yaw: float, unit: float) -> np.ndarray:
    """3x3: glTF Y up → Z up ((x, y, z) → (x, -z, y)), metres, then `yaw` degrees about Z."""
    zup = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
    a = math.radians(yaw)
    rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    return unit * rz @ zup


def centre(points: list[np.ndarray]) -> np.ndarray:
    """The offset that puts the parts' footprint box centre on the origin and their base on z = 0."""
    p = np.concatenate(points)
    lo, hi = p.min(0), p.max(0)
    return np.array([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])


def part_mask(points: np.ndarray, tris: np.ndarray, part: str | None) -> np.ndarray:
    """Which triangles belong to `part` (prop frame, centred on the axis, base on z = 0): "pole" =
    centroid within POLE_RADIUS of the vertical axis, "canopy" = off the axis in the upper
    CANOPY_FROM share of the height; a base stand (off the axis, low) is in neither. None = all."""
    if part is None:
        return np.ones(len(tris), bool)
    c = points[tris].mean(axis=1)
    near = np.hypot(c[:, 0], c[:, 1]) < POLE_RADIUS
    if part == "pole":
        return near
    if part == "canopy":
        return ~near & (c[:, 2] > CANOPY_FROM * points[:, 2].max())
    raise ValueError(f"unknown part {part!r}")
