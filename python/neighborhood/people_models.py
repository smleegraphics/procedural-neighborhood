"""Real people (Microsoft Rocketbox, MIT) that replace the stand-in capsule people.

Built once by `scripts/build/build_people.py` (hython) into assets/people/; scenes reference them.
This module holds everything that is not Houdini: which avatars, the library manifest, the
seeded pick per person, the library checks, and how a scene references a model.

Asset layout (assets/people/):

    library.json                    the manifest: one row per avatar (sex, child, height, tris...)
    <avatar>/<avatar>.usda          the interface: /Person with its materials and a guide-purpose
                                    capsule collider; payloads its mesh from
    <avatar>/posed.usdc             the posed still mesh (no skinning): one Mesh per material
    <avatar>/textures/<file>        its textures (1K), paths relative to the interface

Frame (CLAUDE.md): metres, Z up, facing +X, feet on z = 0, the pelvis over the origin.

Posed = the avatar deformed once by its walk clip at mid-stride (heel strike, feet furthest
apart) and frozen: a still mesh any renderer draws (the Isaac fallback, people_skinned = 0).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

from .rng import stream

LIBRARY_DIR = PurePosixPath("assets/people")        # relative to the repo root
MANIFEST = "library.json"
ROOT = "Person"                                     # root prim of each interface
POSED = "posed.usdc"
SKEL = "skel.usdc"                                  # skinned: SkelRoot, Skeleton, meshes
WALK_FILE, IDLE_FILE = "walk.usdc", "idle.usdc"     # shared SkelAnimation clips (/Clip)
SKEL_ROOT = "Skel"                                  # /Person/Skel: the SkelRoot
ANIM = "Anim"                                       # /Person/Anim: the person's SkelAnimation (value clips)
RIG = "rig"                                         # variant set on /Person:
RIG_VARIANTS = ("posed", "skinned")                 # a still mesh (instanceable) | UsdSkel
TEXTURE_SIZE = 1024
TRIS_BUDGET = 15_000                                # per person
FEET_TOLERANCE = 0.01                               # metres: lowest point vs z = 0
STRIDE_RANGE = (1.1, 1.8)                           # metres per walk cycle (two steps), adult legs; x leg ratio
WALK_SPEED_RANGE = (0.6, 1.8)                       # m/s the clip itself walks at
COLLIDER_RADIUS = 0.25                              # capsule radius (agents_usd's stand-in uses the same)


@dataclass(frozen=True)
class Avatar:
    """One Rocketbox avatar: Assets/Avatars/<group>/<name>/Export/<name>.fbx."""
    name: str
    group: str               # Adults | Professions | Children
    sex: str                 # f | m: which clips it uses (Rocketbox clips come as f_ / m_)

    @property
    def child(self) -> bool:
        return self.group == "Children"


# Street-suitable, long sleeves and trousers (autumn), mixed as far as the catalogue allows
# (docs/design/agents-people.md; Rocketbox has no brown or dark-skinned women or girls).
AVATARS: dict[str, Avatar] = {a.name: a for a in (
    Avatar("Female_Adult_01", "Adults", "f"),
    Avatar("Female_Adult_04", "Adults", "f"),
    Avatar("Female_Adult_06", "Adults", "f"),
    Avatar("Female_Adult_09", "Adults", "f"),
    Avatar("Female_Adult_14", "Adults", "f"),
    Avatar("Business_Female_01", "Professions", "f"),
    Avatar("Male_Adult_03", "Adults", "m"),
    Avatar("Male_Adult_04", "Adults", "m"),
    Avatar("Male_Adult_08", "Adults", "m"),
    Avatar("Male_Adult_12", "Adults", "m"),
    Avatar("Male_Adult_17", "Adults", "m"),
    Avatar("Delivery_Male_01", "Professions", "m"),
    Avatar("Female_Child_01", "Children", "f"),
    Avatar("Male_Child_02", "Children", "m"),
)}

# The walk each sex uses (Rocketbox all_animations_max_motextr_xy; in-place speed on F01's rig:
# f_walk_neutral_01 1.21 m/s, m_walk_neutral_02 1.35 m/s, the nearest to walkers' 1.4 m/s).
WALK_CLIP = {"f": "f_walk_neutral_01", "m": "m_walk_neutral_02"}
# A waiting person's idle (all_animations_max_motextr_static: in place).
IDLE_CLIP = {"f": "f_idle_neutral_01", "m": "m_idle_neutral_01"}


@dataclass
class Built:
    """One built avatar, as library.json records it."""
    name: str
    sex: str
    child: bool
    file: str                       # the interface, relative to the library folder
    files: list[str]                # every file it needs, relative to the library folder
    tris: int
    height: float                   # metres, posed
    bounds_min: list[float]
    bounds_max: list[float]
    pose_clip: str                  # the clip and time (s) the posed mesh was frozen at
    pose_time: float
    skinned: bool = False           # skel.usdc, walk.usdc, idle.usdc built
    stride: float = 0.0             # metres per walk cycle on this avatar (root travel)
    walk_tc: float = 0.0            # walk cycle length, time codes (60 per second)
    idle_tc: float = 0.0            # idle clip length, time codes
    leg_ratio: float = 1.0          # leg length / the clip actor's (root motion scaled by it)


def write_manifest(folder: Path, built: list[Built]) -> Path:
    path = Path(folder) / MANIFEST
    rows = [asdict(b) for b in sorted(built, key=lambda b: b.name)]
    path.write_text(json.dumps({"models": rows}, indent=1) + "\n")
    return path


def load_manifest(folder: Path) -> list[Built]:
    path = Path(folder) / MANIFEST
    if not path.is_file():
        return []
    return [Built(**row) for row in json.loads(path.read_text())["models"]]


def library_folder(repo_root: Path | None = None) -> Path:
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    return root / LIBRARY_DIR


def available(folder: Path | None = None) -> list[Built]:
    """Built avatars whose files are all present, by name (none: people stay stand-ins)."""
    folder = Path(folder) if folder else library_folder()
    return sorted((b for b in load_manifest(folder) if all((folder / f).is_file() for f in b.files)),
                  key=lambda b: b.name)


def built(proto: str, folder: Path | None = None) -> Built:
    """The manifest row of a prototype (its prim name is the avatar's)."""
    name = proto.rsplit("/", 1)[-1]
    return next(b for b in load_manifest(Path(folder) if folder else library_folder()) if b.name == name)


def pick(models: list, seed: int, agent_name: str):
    """A person's avatar (deterministic, a stream per person: WORKSTREAMS 12d)."""
    if len(models) == 1:
        return models[0]
    return models[stream(seed, f"people/model/{agent_name}").randrange(len(models))]


def scene_files(built: list[Built]) -> dict[str, str]:
    """{scene path: repo path under assets/} for scene_assets.record_assets (layout kept)."""
    lib = PurePosixPath(*LIBRARY_DIR.parts[1:])                        # people, under assets/
    return {(PurePosixPath(LIBRARY_DIR.parts[0]) / lib / f).as_posix(): (lib / f).as_posix()
            for b in built for f in sorted(b.files)}


def check_library(folder: Path) -> list[str]:
    """Every avatar built; files exist; feet on z = 0 (facing +X is checked by the build);
    texture paths relative and resolving; one "st" UV set; triangle budget; no unlisted files."""
    from pxr import Usd, UsdGeom, UsdShade
    folder = Path(folder)
    problems = []
    built = {b.name: b for b in load_manifest(folder)}
    for name in AVATARS:
        if name not in built:
            problems.append(f"{name}: not built")
    listed = {f for b in built.values() for f in b.files} | {MANIFEST}
    for f in sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()):
        if f not in listed and not f.endswith(".DS_Store"):
            problems.append(f"unlisted file {f} (a stale or sync copy?)")
    for b in built.values():
        missing = [f for f in b.files if not (folder / f).is_file()]
        if missing:
            problems.append(f"{b.name}: missing {missing}")
            continue
        if b.tris > TRIS_BUDGET:
            problems.append(f"{b.name}: {b.tris} triangles > {TRIS_BUDGET}")
        if not b.skinned:
            problems.append(f"{b.name}: no skinned rig (people_skinned would show it posed)")
        elif not (STRIDE_RANGE[0] * b.leg_ratio < b.stride < STRIDE_RANGE[1] * b.leg_ratio
                  and WALK_SPEED_RANGE[0] < b.stride / b.walk_tc * 60 < WALK_SPEED_RANGE[1]):
            problems.append(f"{b.name}: walk stride {b.stride} m per {b.walk_tc} tc is not a person's "
                            f"(units or root lost?)")
        st = Usd.Stage.Open(str(folder / b.file))
        root = st.GetPrimAtPath(f"/{ROOT}")
        if not root:
            problems.append(f"{b.name}: no /{ROOT}")
            continue
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        box = cache.ComputeWorldBound(root).ComputeAlignedRange()
        if abs(box.GetMin()[2]) > FEET_TOLERANCE:
            problems.append(f"{b.name}: lowest point at z = {box.GetMin()[2]:.3f}, not on the ground")
        for p in st.Traverse():
            if p.IsA(UsdGeom.Mesh):
                pvs = [pv.GetPrimvarName() for pv in UsdGeom.PrimvarsAPI(p).GetPrimvars()
                       if pv.GetTypeName().role == "TextureCoordinate"]
                if pvs != ["st"]:
                    problems.append(f"{b.name}: {p.GetPath()} UV sets {pvs}, want exactly ['st']")
            if p.IsA(UsdShade.Shader):
                f = UsdShade.Shader(p).GetInput("file")
                if f and f.Get() is not None:
                    a = f.Get()
                    if Path(a.path).is_absolute():
                        problems.append(f"{b.name}: absolute texture path {a.path}")
                    elif not a.resolvedPath:
                        problems.append(f"{b.name}: texture {a.path} does not resolve")
    return problems


def author_prototypes(stage, base: str, built: list[Built], skinned: bool = False) -> list[str]:
    """One class prim per avatar under `base` (a class prim), each referencing the avatar's
    interface and choosing its "rig" variant (skinned when asked and built, else posed).
    References point at the repo library (Houdini shows them); the files are recorded and
    copied at export (scene_assets). Returns the prototype paths in `built` order."""
    from pxr import UsdGeom

    from .scene_assets import record_assets, repo_ref
    lib = PurePosixPath(*LIBRARY_DIR.parts[1:])
    out = []
    for b in built:
        proto = f"{base}/{b.name}"
        prim = UsdGeom.Xform.Define(stage, proto).GetPrim()
        prim.GetReferences().AddReference(repo_ref((lib / b.file).as_posix()), f"/{ROOT}")
        prim.GetVariantSets().AddVariantSet(RIG).SetVariantSelection(
            RIG_VARIANTS[1] if skinned and b.skinned else RIG_VARIANTS[0])
        out.append(proto)
    record_assets(stage, scene_files(built))
    return out


# --- walk and idle timing (skinned people) ------------------------------------------------------
#
# A person's skeleton plays two shared clips through USD value clips: the in-place walk cycle and
# an idle. The clip TIME comes from distance walked, not from stage time, so the feet keep pace
# with the root at any speed and stop when the person stops (no sliding by construction):
#     walk clip time = frac(phase0 + d(t) / stride) x cycle
# where stride is the avatar's measured travel per walk cycle, nudged so one lap is a whole
# number of cycles (the loop stays seamless). Stops of IDLE_MIN_S or longer (crosswalk waits)
# play the idle clip; shorter ones (turning round) hold the walk pose.

IDLE_MIN_S = 2.0                    # stops at least this long play the idle clip
STILL_M = 1e-3                      # metres per motion key: below this the person stands still
WALK, IDLE = 0, 1                   # clip indices (assetPaths order)


@dataclass(frozen=True)
class ClipSchedule:
    """USD value-clip metadata for one person: clipActive (stage time, clip index) and clipTimes
    (stage time, clip time), stage times in time codes; `stride` as used (metres per cycle)."""
    active: list[tuple[float, int]]
    times: list[tuple[float, float]]
    stride: float
    phase0: float = 0.0             # walk phase at time 0, cycles


def walked(x, y):
    """Cumulative distance walked at each motion key, metres."""
    import numpy as np
    p = np.stack([np.asarray(x, float), np.asarray(y, float)], 1)
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


def loop_stride(lap: float, stride: float) -> float:
    """The stride nearest `stride` that fits a whole number of cycles into `lap` metres."""
    if lap <= 0:
        return stride
    return lap / max(1, round(lap / stride))


def clip_schedule(x, y, hz: float, stride: float, cycle_tc: float, idle_tc: float,
                  phase0: float = 0.0, idle0: float = 0.0, tcps: float = 60.0) -> ClipSchedule:
    """Value clips for one person from their motion keys (x, y at `hz`, one loop).
    stride: measured metres per walk cycle; cycle_tc / idle_tc: clip lengths in time codes;
    phase0: walk phase at time 0 (cycles, seeded per person); idle0: idle start (time codes)."""
    import numpy as np
    d = walked(x, y)
    n = len(d)
    t = np.arange(n) / hz * tcps
    s = loop_stride(float(d[-1]), stride)
    phi = phase0 + d / s                                         # walk phase in cycles
    still = np.diff(d) < STILL_M                                 # step k -> k+1 stands still
    idle_step = np.zeros(n - 1, bool)                            # steps inside a long stop
    k = 0
    while k < n - 1:
        if still[k]:
            j = k
            while j < n - 1 and still[j]:
                j += 1
            if (j - k) / hz >= IDLE_MIN_S:
                idle_step[k:j] = True
            k = j
        else:
            k += 1
    active: list[tuple[float, int]] = []
    times: list[tuple[float, float]] = []

    def use(time, clip):
        if not active or active[-1][1] != clip:
            active.append((float(time), clip))

    def ramp(t0, t1, c0, c1, length):
        """Clip time going c0 -> c1 (unwrapped) over stage t0 -> t1, sawtooth at each wrap."""
        times.append((float(t0), float(c0 % length)))
        m = np.floor(c0 / length) + 1
        while m * length < c1 - 1e-9:
            tw = t0 + (m * length - c0) / (c1 - c0) * (t1 - t0)
            times.extend([(float(tw), float(length)), (float(tw), 0.0)])     # repeated time = jump
            m += 1
        end = c1 % length
        if abs(c1 - np.floor(c1 / length) * length) < 1e-9 and c1 > c0:
            end = length                                         # lands exactly on the wrap
        times.append((float(t1), float(end)))

    idle_clock = idle0
    for k in range(n - 1):
        if idle_step[k]:
            use(t[k], IDLE)
            c0 = idle_clock
            idle_clock += t[k + 1] - t[k]
            ramp(t[k], t[k + 1], c0, idle_clock, idle_tc)
        else:
            use(t[k], WALK)
            ramp(t[k], t[k + 1], phi[k] * cycle_tc, phi[k + 1] * cycle_tc, cycle_tc)
    # neighbouring ramps share their end/start time: drop exact duplicates, keep jumps
    out = [times[0]]
    for p in times[1:]:
        if p != out[-1]:
            out.append(p)
    return ClipSchedule(active, out, s, phase0)


def is_skinned(stage, proto: str) -> bool:
    """The prototype plays the skinned rig (author_prototypes chose it)."""
    vs = stage.GetPrimAtPath(proto).GetVariantSets().GetVariantSet(RIG)
    return vs.GetVariantSelection() == RIG_VARIANTS[1]


def author_walk(stage, path: str, b: Built, x, y, hz: float, seed: int, name: str) -> ClipSchedule:
    """The person at `path` (referencing a skinned prototype) plays walk and idle in step with
    its motion keys: per-person clip times over the avatar's shared clips (asset paths and
    prim path come from the avatar's interface). Phase and idle start are seeded per person,
    so neighbours don't step in unison."""
    from pxr import Usd
    r = stream(seed, f"people/clips/{name}")
    phase0, idle0 = r.random(), r.random() * b.idle_tc
    sched = clip_schedule(x, y, hz, b.stride, b.walk_tc, b.idle_tc, phase0, idle0)
    clips = Usd.ClipsAPI(stage.OverridePrim(f"{path}/{ANIM}"))
    clips.SetClipActive(sched.active)
    clips.SetClipTimes(sched.times)
    return sched


# --- turning about the planted foot (skinned people) --------------------------------------------
#
# The walk clip strides straight, in place; the person's root carries it along the path and turns
# it. Turning the root about the hips swings whichever foot is planted round them: the foot slides
# (its offset from the root) x (the angle turned), however slowly the turn is taken (Dec 8,
# test_skinned_feet_keep_pace_in_a_scene). So while the heading changes the root is moved as well,
# so the planted foot stays put: with f the planted foot's offset from the root (world axes) and
# theta the heading, the foot's velocity gains theta' x J f (J: a quarter turn) from the turn alone,
# and the root takes c' = -theta' x J f. Straight walking is untouched (theta' = 0). Only while
# walking: turning round at a walk's end the clip holds its pose (no stride to pivot on), and a
# half turn about a foot would carry the root ~0.6 m. The offset c this builds eases back to the
# path at PIVOT_RETURN while walking, and is solved over repeated laps so the loop stays seamless.

PIVOT_RETURN = 0.03                 # m/s the root eases back to its path while walking: well under the
                                    # planted foot's own straight-walk slip (~0.12 m/s)
PIVOT_LAPS = 8                      # laps run to settle the offset a lap starts with (it must end where it began)


_foot_tables: dict[str, object] = {}


def foot_table(b: Built, folder: Path | None = None):
    """Both feet over one walk cycle, from the avatar's own clip: (walk_tc + 1, 2, 3) positions in
    the person's root frame (facing +X, z up), left then right, each the mean of its Foot and Toe0
    joints, one row per clip time code. Built once per avatar."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdSkel
    key = b.name
    if key not in _foot_tables:
        st = Usd.Stage.CreateInMemory()
        st.SetTimeCodesPerSecond(60)
        prim = UsdGeom.Xform.Define(st, f"/{ROOT}").GetPrim()
        prim.GetReferences().AddReference(str(library_folder() if folder is None else folder) + "/" + b.file, f"/{ROOT}")
        prim.GetVariantSets().GetVariantSet(RIG).SetVariantSelection(RIG_VARIANTS[1])
        clips = Usd.ClipsAPI(st.OverridePrim(f"/{ROOT}/{ANIM}"))
        clips.SetClipActive([(0.0, WALK)])
        clips.SetClipTimes([(0.0, 0.0), (float(b.walk_tc), float(b.walk_tc))])
        root = st.GetPrimAtPath(f"/{ROOT}/{SKEL_ROOT}")
        cache = UsdSkel.Cache()
        cache.Populate(UsdSkel.Root(root), Usd.PrimDefaultPredicate)
        q = cache.GetSkelQuery(UsdSkel.Skeleton(root.GetChild("Skeleton")))
        joints = list(q.GetJointOrder())
        feet = [[joints.index(j) for j in joints if j.endswith((f"{side}_Foot", f"{side}_Toe0"))] for side in "LR"]
        xfc = UsdGeom.XformCache()
        rows = []
        for t in range(int(round(b.walk_tc)) + 1):
            tc = Usd.TimeCode(float(t))
            xfc.SetTime(tc)
            m = np.array(xfc.GetLocalToWorldTransform(root))
            sk = q.ComputeJointSkelTransforms(tc)
            rows.append([np.mean([(np.append(np.array(sk[i].ExtractTranslation()), 1.0) @ m)[:3] for i in side], 0)
                         for side in feet])
        _foot_tables[key] = np.array(rows)
    return _foot_tables[key]


def pivot_offsets(table, x, y, heading_deg, hz: float, sched: ClipSchedule, cycle_tc: float, tcps: float = 60.0):
    """Root offsets (frames, 2) at every time code of the loop (frame k at k / tcps seconds) that
    keep the planted foot put while the person turns (see above). x, y, heading_deg: the motion
    keys at `hz`, as the root plays them (linear between keys); sched: the person's clip schedule
    (its stride and phase give the walk phase at each frame)."""
    import numpy as np
    x, y, hd = (np.asarray(v, float) for v in (x, y, heading_deg))
    keys = np.arange(len(x)) / hz * tcps
    frames = np.arange(0.0, keys[-1] + 0.5)
    th = np.radians(np.interp(frames, keys, hd))
    d = np.interp(frames, keys, walked(x, y))
    clip_t = (sched.phase0 + d / sched.stride) % 1.0 * cycle_tc
    n_t = len(table) - 1
    feet = np.stack([np.stack([np.interp(clip_t, np.arange(n_t + 1), table[:, s, k]) for k in range(3)], -1)
                     for s in range(2)], 1)                                   # frames, 2, 3 (root frame)
    planted = feet[..., 2].argmin(1)
    f = feet[np.arange(len(frames)), planted, :2]
    c_, s_ = np.cos(th), np.sin(th)
    fw = np.stack([c_ * f[:, 0] - s_ * f[:, 1], s_ * f[:, 0] + c_ * f[:, 1]], -1)   # world axes
    dth = np.diff(th)
    walking = np.diff(d) > STILL_M / (tcps / hz)    # the clip strides on (not a standing turn round at an end)
    turn = -(dth * walking)[:, None] * np.stack([-fw[:-1, 1], fw[:-1, 0]], -1)   # -dtheta x J f, per frame step
    ease = PIVOT_RETURN / tcps * walking            # metres it may ease back per step
    start = np.zeros(2)
    for _ in range(PIVOT_LAPS):
        c = np.zeros((len(frames), 2))
        c[0] = start
        for k in range(len(frames) - 1):
            v = c[k] + turn[k]
            n = float(np.hypot(*v))
            c[k + 1] = v * max(0.0, 1.0 - ease[k] / n) if n > 0 else v
        if np.hypot(*(c[-1] - start)) < 1e-6:
            break
        start = c[-1]
    return frames, c
