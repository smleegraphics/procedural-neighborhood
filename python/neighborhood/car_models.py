"""Real car models (CC-BY, Sketchfab) that replace the stand-in boxes, one or more per car class.

Built once by `scripts/build/build_cars.py` (hython) into assets/cars/; scenes reference them.
This module holds everything that is not Houdini: which source model serves which class, how a
model is fitted to its class (vehicles.py stays the source of truth for sizes), the paint mask
for the pack's baked-paint textures, the library manifest, and how a scene references a model.

Asset layout (assets/cars/):

    library.json                    the manifest: one row per model (class, fit, bounds, tris)
    <model>/<model>.usda            the interface: /Body and /Wheel, their materials and the
                                    body's collider; each payloads its meshes from
    <model>/body.usdc, wheel.usdc   the meshes (one Mesh per material, a single "st" UV set)
    textures/<source>/<file>        textures, shared by the models of one source (1K)

Frame (CLAUDE.md, vehicles.py): metres, Z up, nose along +X, wheels on z = 0, the middle of
the wheelbase at the origin, so the class's wheel_position() is where each hub sits. The wheel
asset has its hub at the origin and its axle along Y, outer face towards +Y (a left wheel);
right wheels are turned 180 degrees about Z by the car that uses them.

Fit: one uniform scale s puts the model's own hubs exactly at the class wheelbase; the track
is matched by an extra Y scale capped at MAX_Y_STRETCH (more would visibly distort the body);
the body moves in z so its hubs sit at the class's wheel radius, and the wheel asset is
scaled so its tyre has that radius. What remains (length, height) is reported, not forced.

Paint: every car's colour arrives as a constant float4 `primvars:paint` (rgb, 1) on its Body
instance root (WORKSTREAMS 12e(2): texture x colour = UsdUVTexture inputs:scale fed by a float4
primvar reader). Untextured paint reads the same primvar's rgb through a float3 reader of
`displayColor` (12e(5)).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath

import numpy as np

from .rng import stream
from .vehicles import CAR_CLASSES, CarClass

LIBRARY_DIR = PurePosixPath("assets/cars")          # relative to the repo root
MANIFEST = "library.json"
TEXTURES = "textures"
BODY, WHEEL = "Body", "Wheel"                       # root prims of each model's interface
PAINT_PRIMVAR = "paint"                             # float4 (rgb, 1), constant, on the Body instance root
MAX_Y_STRETCH = 0.08                                # track fit: Y scale at most +-8 % off uniform
TRIS_BUDGET = 30_000                                # body + 4 wheels
WHEEL_TRIS_MAX = 2_000                              # decimate wheels above this (a car shows 4)
TEXTURE_SIZE = 1024                                 # textures are resized to this (cars are ~5 m)
HUB_TOLERANCE = 0.02                                # metres: wheel centres vs class hubs (check)


@dataclass(frozen=True)
class Source:
    """One downloaded Sketchfab model (unzipped from <name>.zip)."""
    name: str               # zip stem
    fbx: str                # inside the unzipped folder
    unit: float             # metres per FBX unit (measured: the pack is mm, the Tucson cm)
    uid: str                # Sketchfab uid: <uid>.json beside the zip has author, licence, URL
    title: str
    author: str
    look: str               # how its materials are built: pack | dz | flat


SOURCES: dict[str, Source] = {s.name: s for s in (
    Source("generic-passenger-car-pack", "source/fab.fbx", 0.001, "20f9af9b8a404d5cb022ac6fe87f21f5",
           "Generic passenger car pack", "comrade1280", "pack"),
    Source("kiri-10-low-poly-model", "source/kiri10.fbx", 1.0, "7fd6e15785fa4aa9bfd6e31eb7c97ba6",
           "Kiri '10 - Low poly model", "DanielZhabotinsky", "dz"),
    Source("ace-11-low-poly-model", "source/MODERNHATCH.fbx", 1.0, "055ff8a21b8d4d279debca089e2fafcd",
           "Ace '11 - Low Poly model", "DanielZhabotinsky", "dz"),
    Source("urban-10-low-poly-model", "source/DUST09.fbx", 1.0, "2866efdfa943484391ef8313768e074d",
           "Urban '10 - Low poly model", "DanielZhabotinsky", "dz"),
    Source("2015-hyundai-tucson", "source/tucson-15.fbx", 0.01, "7674a3bd168a451daf73fc0a33d39589",
           "2015 Hyundai Tucson", "razor24", "flat"),
)}


@dataclass(frozen=True)
class CarModel:
    """One source car serving one class. `body`: the FBX object holding it when a file has
    several cars (the pack), else None (every non-wheel object). `front`: which way the nose
    points along the axis through the two axles, +1/-1 relative to the source's +X/+Z order
    (the pack has no FL/FR names and its cars lie both ways: set per car, checked on
    close-up renders: the tailgate or trunk must be at -X), or 0 = from the wheel object names.
    `paint`: the pack's baked paint colour (texture prefix + hue), or "" = no recolour."""
    name: str
    car_class: str
    source: str
    body: str | None = None
    front: int = 0
    paint_texture: str = ""                       # pack: the body colour texture (e.g. SedanYellow.png)
    texture_prefix: str = ""                      # pack: Sedan_ -> Sedan_Glossiness.png ...
    wheel_texture: str = ""                       # pack: the wheel set's texture prefix (wheel_A ...)
    keep_baked_paint: bool = False                # the hue mask can't find this paint (black)


MODELS: dict[str, CarModel] = {m.name: m for m in (
    CarModel("pack_sedan", "sedan", "generic-passenger-car-pack", "Sedan Body", front=1,
             paint_texture="SedanYellow.png", texture_prefix="Sedan", wheel_texture="Wheel_A"),
    CarModel("pack_wagon", "sedan", "generic-passenger-car-pack", "Wagon Body", front=1,
             paint_texture="WagonBlue.png", texture_prefix="Wagon", wheel_texture="Wheel_A"),
    CarModel("kiri10", "sedan", "kiri-10-low-poly-model"),
    CarModel("pack_hatchback", "hatchback", "generic-passenger-car-pack", "Hatchback Body", front=-1,
             paint_texture="HatchbackYellow.png", texture_prefix="Hatchback", wheel_texture="wheel_B"),
    CarModel("ace11", "hatchback", "ace-11-low-poly-model"),
    CarModel("urban10", "suv", "urban-10-low-poly-model"),
    CarModel("tucson15", "suv", "2015-hyundai-tucson"),
    CarModel("pack_suv", "suv_large", "generic-passenger-car-pack", "SUV Body", front=-1,
             paint_texture="SUVBlack.png", texture_prefix="SUV", wheel_texture="wheel_E",
             keep_baked_paint=True),
    CarModel("pack_minivan", "minivan", "generic-passenger-car-pack", "minivan body", front=1,
             paint_texture="MinivanRed.png", texture_prefix="Minivan", wheel_texture="wheel_D"),
    CarModel("pack_pickup", "pickup", "generic-passenger-car-pack", "Pickup Body", front=-1,
             paint_texture="PickupGreen.png", texture_prefix="Pickup", wheel_texture="wheel_E"),
)}


def models_for(car_class: str) -> list[CarModel]:
    return [m for m in MODELS.values() if m.car_class == car_class]


# --- fit ----------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Measured:
    """A source car measured in its own frame (metres, Z up, nose +X, mid-wheelbase at x=y=0)."""
    length: float
    width: float
    height: float           # ground (tyre bottom) to roof
    wheelbase: float
    track: float
    hub_z: float            # hub height above the ground = its tyre's radius on the ground
    wheel_radius: float     # the tyre's own radius (half its height)


@dataclass(frozen=True)
class Fit:
    scale: float            # uniform: model wheelbase -> class wheelbase
    y_scale: float          # extra factor on Y (track), within 1 +- MAX_Y_STRETCH
    z_shift: float          # metres added to the scaled body so its hubs sit at the class radius
    wheel_scale: float      # scale of the source wheel so its radius = class radius


def fit(m: Measured, c: CarClass) -> Fit:
    s = c.wheelbase / m.wheelbase
    y = float(np.clip(c.track / (s * m.track), 1 - MAX_Y_STRETCH, 1 + MAX_Y_STRETCH))
    return Fit(s, y, c.wheel_radius - s * m.hub_z, c.wheel_radius / m.wheel_radius)


def body_matrix(f: Fit) -> np.ndarray:
    """4x4 (column-vector) matrix: measured frame -> class frame for the body."""
    return np.array([[f.scale, 0, 0, 0], [0, f.scale * f.y_scale, 0, 0],
                     [0, 0, f.scale, f.z_shift], [0, 0, 0, 1.0]])


def proportion_report(m: Measured, f: Fit, c: CarClass) -> dict[str, float]:
    """Relative differences left after the fit (0.05 = the model is 5 % over the class)."""
    return {
        "length": f.scale * m.length / c.length - 1,
        "height": (f.scale * m.height + f.z_shift) / c.height - 1,
        "track": f.scale * f.y_scale * m.track / c.track - 1,
        "y_stretch": f.y_scale - 1,
        "hub_height": f.scale * m.hub_z / c.wheel_radius - 1,
    }


def car_frame(hubs: np.ndarray, front_sign: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    """From four hub centres (Z up, any yaw): (origin, forward unit vector, wheelbase, track).
    Axles pair the hubs whose in-pair distance sum is smallest (track < wheelbase). The forward
    direction runs from the axle pair whose mean is behind to the front one; `front_sign`
    picks which (+1: the axle with the larger projection on the source's main axis is front)."""
    h = np.asarray(hubs, float)
    pairs = min(((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)),
                key=lambda p: np.linalg.norm(h[p[0][0]] - h[p[0][1]]) + np.linalg.norm(h[p[1][0]] - h[p[1][1]]))
    a1, a2 = (h[list(p)].mean(0) for p in pairs)
    d = a1 - a2
    d[2] = 0.0
    main = 0 if abs(d[0]) >= abs(d[1]) else 1        # the source's main axis the car lies along
    if np.sign(d[main]) != np.sign(front_sign):
        d, a1, a2 = -d, a2, a1
    wb = float(np.linalg.norm(d))
    fwd = d / wb
    side = np.array([-fwd[1], fwd[0], 0.0])
    track = float(np.mean([abs(np.dot(h[i] - h[j], side)) for i, j in pairs]))
    origin = (a1 + a2) / 2
    origin[2] = 0.0
    return origin, fwd, wb, track


def frame_matrix(origin: np.ndarray, fwd: np.ndarray) -> np.ndarray:
    """4x4 matrix taking source (Z up) points into the car frame: origin -> 0, fwd -> +X."""
    yaw = np.arctan2(fwd[1], fwd[0])
    c, s = np.cos(-yaw), np.sin(-yaw)
    r = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    t = np.eye(4)
    t[:3, 3] = -np.asarray(origin, float)
    return r @ t


def apply(mat: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, float)
    return p @ mat[:3, :3].T + mat[:3, 3]


def apply_normals(mat: np.ndarray, n: np.ndarray) -> np.ndarray:
    inv_t = np.linalg.inv(mat[:3, :3]).T
    out = np.asarray(n, float) @ inv_t.T
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


# --- paint mask (the pack bakes each car's paint into its texture) -----------------------------

def paint_mask(rgb: np.ndarray, sat_min: float = 0.35, val_min: float = 0.06, hue_tol: float = 0.07
               ) -> tuple[np.ndarray, float]:
    """Pixels of the texture's dominant saturated hue: (bool mask HxW, that hue in 0..1).
    rgb: HxWx3 floats 0..1. The paint is the most common hue among saturated pixels (a car's
    body texture is mostly paint); trim, glass, rubber and chrome are unsaturated."""
    flat = rgb.reshape(-1, 3)
    mx, mn = flat.max(1), flat.min(1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    hsv_h = _hue(flat, mx, mn)
    cand = (sat >= sat_min) & (mx >= val_min)
    if cand.sum() < 0.02 * len(flat):
        return np.zeros(rgb.shape[:2], bool), 0.0
    hist, edges = np.histogram(hsv_h[cand], bins=72, range=(0, 1))
    k = int(np.argmax(hist))
    hue = float((edges[k] + edges[k + 1]) / 2)
    dh = np.abs(((hsv_h - hue) + 0.5) % 1.0 - 0.5)
    return (cand & (dh <= hue_tol)).reshape(rgb.shape[:2]), hue


def _hue(flat, mx, mn) -> np.ndarray:
    r, g, b = flat[:, 0], flat[:, 1], flat[:, 2]
    d = np.maximum(mx - mn, 1e-6)
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) / 6
    return np.where(mx - mn > 0, h, 0.0)


def neutralize(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Paint pixels -> grey of their brightness over the median paint brightness (median paint
    becomes white, so paint x colour = colour; darker shading stays darker). Other pixels kept."""
    out = rgb.copy()
    v = rgb.max(2)
    ref = float(np.median(v[mask])) if mask.any() else 1.0
    g = np.clip(v / max(ref, 1e-6), 0.0, 1.0)
    out[mask] = g[mask][:, None]
    return out


def paint_faces(mask: np.ndarray, face_uvs: list[np.ndarray], share: float = 0.5) -> np.ndarray:
    """Which faces are paint: their UV centroid and corners, sampled in the mask, mostly paint.
    face_uvs[i]: (n, 2) UVs of face i (V up, wrapped into 0..1)."""
    h, w = mask.shape
    out = np.zeros(len(face_uvs), bool)
    for i, uv in enumerate(face_uvs):
        pts = np.vstack([uv, uv.mean(0, keepdims=True), (uv + uv.mean(0)) / 2])
        u = np.clip(((pts[:, 0] % 1.0) * w).astype(int), 0, w - 1)
        v = np.clip(((1.0 - pts[:, 1] % 1.0) * h).astype(int), 0, h - 1)
        out[i] = mask[v, u].mean() >= share
    return out


# --- manifest ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class Built:
    """One built model, as library.json records it."""
    name: str
    car_class: str
    file: str                             # interface .usda, relative to the library folder
    files: list[str]                      # every file it needs, relative to the library folder
    body_tris: int
    wheel_tris: int
    bounds_min: list[float]               # the car with its 4 wheels, class frame (collider)
    bounds_max: list[float]
    hubs: dict[str, list[float]] = field(default_factory=dict)  # measured wheel centres (FL ...)
    wheel_radius: float = 0.0             # measured tyre radius of the wheel asset
    wheel_axis: list[float] = field(default_factory=list)       # measured axle direction
    fit: dict[str, float] = field(default_factory=dict)
    proportions: dict[str, float] = field(default_factory=dict)
    paint: str = ""                       # textured | flat | baked (kept the source colour)

    @property
    def tris(self) -> int:
        return self.body_tris + 4 * self.wheel_tris


def write_manifest(folder: Path, built: list[Built]) -> Path:
    path = Path(folder) / MANIFEST
    rows = sorted((asdict(b) for b in built), key=lambda r: r["name"])
    path.write_text(json.dumps({"models": rows}, indent=1) + "\n")
    return path


def load_manifest(folder: Path) -> list[Built]:
    path = Path(folder) / MANIFEST
    if not path.is_file():
        return []
    return [Built(**r) for r in json.loads(path.read_text())["models"]]


def library_folder(repo_root: Path | None = None) -> Path:
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    return root / LIBRARY_DIR


def available(folder: Path | None = None) -> dict[str, list[Built]]:
    """class -> its built models whose files are all present (the rest fall back to stand-ins)."""
    folder = Path(folder) if folder else library_folder()
    out: dict[str, list[Built]] = {}
    for b in load_manifest(folder):
        if all((folder / f).is_file() for f in b.files):
            out.setdefault(b.car_class, []).append(b)
    return {k: sorted(v, key=lambda b: b.name) for k, v in sorted(out.items())}


def pick(models: list, seed: int, agent_name: str):
    """A car's model among its class's (deterministic, a stream per car: WORKSTREAMS 12d)."""
    if len(models) == 1:
        return models[0]
    return models[stream(seed, f"cars/model/{agent_name}").randrange(len(models))]


def scene_files(built: list[Built]) -> dict[str, str]:
    """{scene path: repo path under assets/} for scene_assets.record_assets. The library's layout
    is kept (models reference ./body.usdc and ../textures/...), so the copies resolve as they are."""
    lib = PurePosixPath(*LIBRARY_DIR.parts[1:])                        # cars, under assets/
    return {(PurePosixPath(LIBRARY_DIR.parts[0]) / lib / f).as_posix(): (lib / f).as_posix()
            for b in built for f in sorted(b.files)}


def check_library(folder: Path) -> list[str]:
    """Every class has a model; files exist; hubs at the class's positions; wheel axle along Y;
    texture paths relative and resolving; triangle budget."""
    from pxr import Usd, UsdShade
    folder = Path(folder)
    problems = []
    built = load_manifest(folder)
    have = {b.car_class for b in built}
    problems += [f"{c}: no model" for c in CAR_CLASSES if c not in have]
    for b in built:
        c = CAR_CLASSES[b.car_class]
        missing = [f for f in b.files if not (folder / f).is_file()]
        if missing:
            problems.append(f"{b.name}: missing {missing}")
            continue
        for corner, (sx, sy) in {"FL": (1, 1), "FR": (1, -1), "RL": (-1, 1), "RR": (-1, -1)}.items():
            want = np.array([sx * c.wheelbase / 2, sy * c.track / 2, c.wheel_radius])
            got = np.array(b.hubs.get(corner, [np.inf] * 3))
            err = float(np.abs(got - want).max())
            # the Y stretch is capped: a track the cap can't reach is reported, not a failure
            if abs(b.proportions.get("y_stretch", 0)) >= MAX_Y_STRETCH - 1e-6:
                err = float(np.abs((got - want)[[0, 2]]).max())
            if err > HUB_TOLERANCE:
                problems.append(f"{b.name}: hub {corner} {got.round(3).tolist()} is {err:.3f} m off {want.round(3).tolist()}")
        if abs(b.wheel_radius - c.wheel_radius) > HUB_TOLERANCE:
            problems.append(f"{b.name}: wheel radius {b.wheel_radius:.3f} != class {c.wheel_radius}")
        ax = np.abs(np.asarray(b.wheel_axis, float))
        if ax.size != 3 or ax[1] < 0.99:
            problems.append(f"{b.name}: wheel axle {b.wheel_axis} is not along Y")
        if b.tris > TRIS_BUDGET:
            problems.append(f"{b.name}: {b.tris} tris over {TRIS_BUDGET}")
        stage = Usd.Stage.Open(str(folder / b.file))
        for prim in stage.Traverse():
            sh = UsdShade.Shader(prim)
            if not sh or sh.GetIdAttr().Get() != "UsdUVTexture":
                continue
            a = sh.GetInput("file").Get()
            if a is None or Path(a.path).is_absolute() or not a.path.startswith("."):
                problems.append(f"{b.name}: texture path {a} is not relative")
            elif not a.resolvedPath:
                problems.append(f"{b.name}: texture {a.path} does not resolve")
        for root in (BODY, WHEEL):
            if not stage.GetPrimAtPath(f"/{root}"):
                problems.append(f"{b.name}: no /{root}")
    return problems


def author_prototypes(stage, base: str, car_class: str, built: list[Built]) -> list[tuple[str, str, str]]:
    """Prototypes for a class's models under `base` (a class prim): per model the body, a left
    wheel and a right wheel (the same asset turned 180 degrees about Z, so its outer face points
    out on the right too and the car's spin op about Y still rolls it forward). References point
    at the repo library (Houdini shows them); the files are recorded and copied at export
    (scene_assets). Returns [(body, left wheel, right wheel)] in `built` order."""
    from pxr import UsdGeom

    from .scene_assets import record_assets, repo_ref
    lib = PurePosixPath(*LIBRARY_DIR.parts[1:])
    out = []
    for b in built:
        ref = repo_ref((lib / b.file).as_posix())
        body = f"{base}/{car_class}__{b.name}"
        UsdGeom.Xform.Define(stage, body).GetPrim().GetReferences().AddReference(ref, f"/{BODY}")
        left = f"{body}_wheel"
        UsdGeom.Xform.Define(stage, left).GetPrim().GetReferences().AddReference(ref, f"/{WHEEL}")
        right = f"{body}_wheel_R"
        UsdGeom.Xform.Define(stage, right)
        turned = UsdGeom.Xform.Define(stage, f"{right}/Turned")
        turned.AddRotateZOp().Set(180.0)
        turned.GetPrim().GetReferences().AddReference(ref, f"/{WHEEL}")
        out.append((body, left, right))
    record_assets(stage, scene_files(built))
    return out
