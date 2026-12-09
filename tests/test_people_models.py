"""Real people (Rocketbox): the built library read back as USD, the seeded pick, the fallback."""
import pytest
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from neighborhood import agents_usd as au
from neighborhood import people_models as pm
from neighborhood.params import LayoutParams
from neighborhood.plan import make_plan
from neighborhood.scene import prim_path
from neighborhood.usd_author import PERSON_PROTOTYPE
from neighborhood.usd_looks import get_label

LIB = pm.library_folder()
BUILT = pm.load_manifest(LIB)
needs_library = pytest.mark.skipif(not BUILT, reason="assets/people not built (scripts/build/build_people.py)")


@needs_library
def test_library_passes_its_checks():
    """Every avatar built; files present; feet on z = 0; one "st" UV set; relative textures that
    resolve; under the triangle budget."""
    assert pm.check_library(LIB) == []


@needs_library
def test_each_avatar_is_a_person_sized_upright_mesh_facing_x():
    for b in BUILT:
        lo, hi = b.bounds_min, b.bounds_max
        assert lo[2] == pytest.approx(0.0, abs=pm.FEET_TOLERANCE)
        tall = (1.0, 1.5) if b.child else (1.55, 1.95)
        assert tall[0] < b.height < tall[1], b.name
        # mid-stride: the stride lies along x (facing +X), shoulders across y
        assert hi[0] - lo[0] > hi[1] - lo[1], b.name


@needs_library
def test_interface_has_guide_collider_and_payload():
    for b in BUILT:
        st = Usd.Stage.Open(str(LIB / b.file))
        col = st.GetPrimAtPath(f"/{pm.ROOT}/Collider")
        assert col.HasAPI(UsdPhysics.CollisionAPI)
        assert UsdGeom.Imageable(col).GetPurposeAttr().Get() == UsdGeom.Tokens.guide
        meshes = [p for p in st.Traverse() if p.IsA(UsdGeom.Mesh)]
        assert meshes, b.name
        for m in meshes:
            mat, _ = UsdShade.MaterialBindingAPI(m).ComputeBoundMaterial()
            assert mat, f"{b.name}: {m.GetPath()} unbound"


def test_pick_is_deterministic_and_per_person():
    models = [f"m{i}" for i in range(12)]
    a = [pm.pick(models, 7, f"Person_{k:03d}") for k in range(40)]
    assert a == [pm.pick(models, 7, f"Person_{k:03d}") for k in range(40)]
    assert len(set(a)) > 6                                  # spread, not one avatar
    assert pm.pick(models, 7, "Person_005") == pm.pick(models, 7, "Person_005")
    assert a != [pm.pick(models, 8, f"Person_{k:03d}") for k in range(40)]


def test_missing_library_falls_back_to_stand_ins(tmp_path, monkeypatch):
    assert pm.available(tmp_path) == []
    monkeypatch.setattr(pm, "available", lambda folder=None: [])
    st = Usd.Stage.CreateInMemory()
    assert au.author_person_prototype(st) == [PERSON_PROTOTYPE]
    assert st.GetPrimAtPath(f"{PERSON_PROTOTYPE}/Collider")


def test_missing_files_drop_an_avatar(tmp_path):
    b = pm.Built("X", "f", False, "X/X.usda", ["X/X.usda", "X/posed.usdc"], 1, 1.7, [0, 0, 0], [1, 1, 1.7], "c", 0.0)
    pm.write_manifest(tmp_path, [b])
    (tmp_path / "X").mkdir()
    (tmp_path / "X" / "X.usda").write_text("#usda 1.0\n")
    assert pm.available(tmp_path) == []                     # posed.usdc missing
    (tmp_path / "X" / "posed.usdc").write_bytes(b"")
    assert [m.name for m in pm.available(tmp_path)] == ["X"]


@needs_library
def test_people_in_a_scene_reference_real_avatars_deterministically():
    p = make_plan(LayoutParams(seed=7, moving_cars=0, walkers=6, people_skinned=0))   # posed: instanced
    people = [a for a in p.agents if a.kind == "person"]
    assert people

    def build():
        st = Usd.Stage.CreateInMemory()
        au.author_agents(st, "person", p.agents, p.params, prim_path)
        return st

    st = build()
    names = {b.name for b in pm.available()}
    for a in people:
        prim = st.GetPrimAtPath(prim_path(a.name))
        assert prim.IsInstance() and get_label(prim) == ["person"]
        refs = prim.GetMetadata("references").GetAddedOrExplicitItems()
        avatar = str(refs[0].primPath).rsplit("/", 1)[-1]
        assert avatar in names
        proto = prim.GetPrototype()
        meshes = [q for q in Usd.PrimRange(proto) if q.IsA(UsdGeom.Mesh)]
        assert meshes, f"{a.name}: avatar mesh did not compose"
    again = build()
    assert [str(again.GetPrimAtPath(prim_path(a.name)).GetMetadata("references").GetAddedOrExplicitItems()[0].primPath)
            for a in people] == [str(st.GetPrimAtPath(prim_path(a.name)).GetMetadata("references")
                                     .GetAddedOrExplicitItems()[0].primPath) for a in people]


# --- walk timing through real USD value clips ---------------------------------------------------

CYCLE_TC, IDLE_TC, HZ = 74.0, 600.0, 10.0


def _clip_stage(tmp_path, sched):
    """A stage whose animation reads the clip time back: each clip's sample value IS its time
    (walk) or 1000 + its time (idle), linear between, so USD's own value-clip evaluation is checked."""
    from pxr import Sdf, Vt, Gf, UsdSkel
    for name, length, base in (("walk", CYCLE_TC, 0.0), ("idle", IDLE_TC, 1000.0)):
        l = Sdf.Layer.CreateNew(str(tmp_path / f"{name}.usda"))
        s = Usd.Stage.Open(l)
        a = UsdSkel.Animation.Define(s, "/Clip")
        for k in (0.0, length):
            a.CreateTranslationsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(base + k, 0, 0)]), k)
        l.Save()
    st = Usd.Stage.CreateNew(str(tmp_path / "scene.usda"))
    st.SetTimeCodesPerSecond(60)
    a = UsdSkel.Animation.Define(st, "/Anim")
    c = Usd.ClipsAPI(a.GetPrim())
    c.SetClipAssetPaths([Sdf.AssetPath("./walk.usda"), Sdf.AssetPath("./idle.usda")])
    c.SetClipPrimPath("/Clip")
    c.SetClipActive(sched.active)
    c.SetClipTimes(sched.times)
    attr = a.GetTranslationsAttr()
    return lambda t, st=st: float(attr.Get(Usd.TimeCode(t))[0][0])       # st kept alive


def _walk(speeds, hz=HZ):
    """Straight walk along x: per-step speeds (m/s) -> x, y keys."""
    import numpy as np
    x = np.concatenate([[0.0], np.cumsum(np.asarray(speeds) / hz)])
    return x, np.zeros_like(x)


def test_walk_rate_matches_speed(tmp_path):
    """Clip seconds per real second = speed / stride x cycle: the feet keep pace (stated
    tolerance 1 %, the loop-fit nudge of the stride)."""
    stride, speed = 1.457, 1.4
    x, y = _walk([speed] * 1200)                                  # 120 s
    sched = pm.clip_schedule(x, y, HZ, stride, CYCLE_TC, IDLE_TC)
    assert abs(sched.stride / stride - 1) < 0.01
    clip = _clip_stage(tmp_path, sched)
    # mid-ramp samples, away from wraps: rate of clip time vs stage time
    rates = []
    for t in range(120, 7000, 97):
        a, b = clip(t), clip(t + 1)
        if b > a:                                                 # not across a wrap
            rates.append((b - a))                                 # clip codes per stage code
    want = speed / stride * CYCLE_TC / 60.0
    assert max(abs(r / want - 1) for r in rates) < 0.01


def test_long_stop_idles_and_resumes_the_walk_where_it_left(tmp_path):
    speeds = [1.4] * 100 + [0.0] * 50 + [1.4] * 100               # a 5 s crosswalk wait
    x, y = _walk(speeds)
    sched = pm.clip_schedule(x, y, HZ, 1.457, CYCLE_TC, IDLE_TC, phase0=0.3, idle0=40.0)
    clip = _clip_stage(tmp_path, sched)
    t_stop, t_go = 100 / HZ * 60, 150 / HZ * 60
    assert clip(t_stop + 30) >= 1000 and clip(t_go - 30) >= 1000            # idle playing
    assert clip(t_go - 30) - clip(t_stop + 30) == pytest.approx(t_go - t_stop - 60, abs=1e-3)   # idle runs in real time
    before, after = clip(t_stop - 1e-3), clip(t_go + 1e-3)
    assert before < 1000 and after < 1000
    assert after == pytest.approx(before, abs=0.05)               # the walk resumes in step


def test_short_stop_holds_the_walk_pose(tmp_path):
    speeds = [1.4] * 100 + [0.0] * 10 + [1.4] * 100               # 1 s turnaround
    x, y = _walk(speeds)
    sched = pm.clip_schedule(x, y, HZ, 1.457, CYCLE_TC, IDLE_TC)
    clip = _clip_stage(tmp_path, sched)
    held = [clip(t) for t in (600 + 5, 630, 655)]
    assert max(held) - min(held) < 1e-4 and held[0] < 1000
    assert [a for _, a in sched.active] == [pm.WALK]


def test_walk_loops_seamlessly(tmp_path):
    x, y = _walk([1.33] * 1200)
    sched = pm.clip_schedule(x, y, HZ, 1.457, CYCLE_TC, IDLE_TC, phase0=0.62)
    clip = _clip_stage(tmp_path, sched)
    end = 1200 / HZ * 60
    assert clip(end) % CYCLE_TC == pytest.approx(clip(0) % CYCLE_TC, abs=1e-3)


# --- skinned people in a scene ------------------------------------------------------------------

SKINNED = [b for b in BUILT if b.skinned]
needs_skinned = pytest.mark.skipif(not SKINNED, reason="no skinned avatars built")


def _people_stage(skinned: int):
    p = make_plan(LayoutParams(seed=7, moving_cars=0, walkers=6, people_skinned=skinned))
    st = Usd.Stage.CreateInMemory()
    st.SetTimeCodesPerSecond(60)
    au.author_agents(st, "person", p.agents, p.params, prim_path)
    return st, [a for a in p.agents if a.kind == "person"]


@needs_skinned
def test_skinned_people_play_their_own_clips():
    """Skinned: each person is NOT instanceable (Isaac skins only non-instanced SkelRoots), its
    SkelRoot's animation is its own /Anim, which composes the avatar's walk and idle clips
    (asset paths from the avatar file) with this person's clip times (from the scene)."""
    from pxr import UsdSkel
    st, people = _people_stage(1)
    skinned = 0
    for a in people:
        prim = st.GetPrimAtPath(prim_path(a.name))
        if not pm.is_skinned(st, str(prim.GetMetadata("references").GetAddedOrExplicitItems()[0].primPath)):
            assert prim.IsInstance()                      # avatars without skinned files stay posed
            continue
        skinned += 1
        assert not prim.IsInstance()
        root = prim.GetChild(pm.SKEL_ROOT)
        assert root.IsA(UsdSkel.Root)
        src = UsdSkel.BindingAPI(root).GetAnimationSourceRel().GetTargets()
        assert src == [prim.GetPath().AppendChild(pm.ANIM)]
        clips = Usd.ClipsAPI(prim.GetChild(pm.ANIM))
        assert [p.path for p in clips.GetClipAssetPaths()] == [f"./{pm.WALK_FILE}", f"./{pm.IDLE_FILE}"]
        assert len(clips.GetClipTimes()) > 10             # this person's own schedule
        assert UsdSkel.Animation(prim.GetChild(pm.ANIM)).GetRotationsAttr().Get(30.0)   # a clip resolves
    assert skinned


# The source walk clips' own stance-foot slip is ~10 cm/s (mocap heel-to-toe roll; measured on
# the clip actor); the retarget and the distance-driven timing must not add to it.
SLIP_MAX = 0.15                 # m/s, median over a walked stretch


@needs_skinned
def test_skinned_feet_keep_pace_in_a_scene():
    """End to end through the scene's composition (value clips, per-person times, the person's
    own transform): the skeleton really moves, and the planted foot stays put in world space."""
    import numpy as np
    from pxr import UsdSkel
    st, people = _people_stage(1)
    xfc = UsdGeom.XformCache()
    checked = 0
    for a in people:
        prim = st.GetPrimAtPath(prim_path(a.name))
        if prim.IsInstance():
            continue
        root = prim.GetChild(pm.SKEL_ROOT)
        cache = UsdSkel.Cache()
        cache.Populate(UsdSkel.Root(root), Usd.PrimDefaultPredicate)
        q = cache.GetSkelQuery(UsdSkel.Skeleton(root.GetChild("Skeleton")))
        J = list(q.GetJointOrder())
        feet = [[J.index(j) for j in J if j.endswith((f"{s}_Foot", f"{s}_Toe0"))] for s in "LR"]
        W, P = [], []
        for t in np.arange(0.0, 240.0):
            tc = Usd.TimeCode(float(t))
            xfc.SetTime(tc)
            M = np.array(xfc.GetLocalToWorldTransform(root))
            sk = q.ComputeJointSkelTransforms(tc)
            W.append([[(np.append(np.array(sk[i].ExtractTranslation()), 1) @ M)[:3] for i in side] for side in feet])
            P.append(M[3, :2])
        W, P = np.array(W), np.array(P)
        speed = np.linalg.norm(np.diff(P, axis=0), axis=1) * 60
        moving = speed > 0.5
        if moving.sum() < 60:
            continue
        reach = np.linalg.norm(W[:, 0, 0, :2] - P, axis=1)        # left foot from the hips, horizontally
        assert np.ptp(reach) > 0.2, f"{a.name}: the foot doesn't swing: rest pose shown"
        stance = W[:-1, :, :, 2].min(2).argmin(1)                 # the lower foot
        v = np.linalg.norm(np.diff(W[..., :2], axis=0), axis=-1).mean(-1) * 60
        slip = v[np.arange(len(v)), stance][moving]
        assert np.median(slip) < SLIP_MAX, f"{a.name}: planted foot slides {np.median(slip):.2f} m/s"
        checked += 1
        if checked == 3:
            break
    assert checked


@needs_skinned
def test_posed_switch_keeps_people_instanced():
    st, people = _people_stage(0)
    for a in people:
        prim = st.GetPrimAtPath(prim_path(a.name))
        assert prim.IsInstance()
        assert not any(p.GetName() == pm.ANIM for p in Usd.PrimRange(prim.GetPrototype()))


@needs_skinned
def test_turning_about_the_planted_foot_stays_within_a_body_of_the_path_and_loops():
    """The pivot offsets that keep the planted foot put through turns (pivot_offsets) move the
    root less than PERSON_RADIUS from its planned, collision-checked path, ease back to it, and
    end the loop where they began (seamless)."""
    import numpy as np
    from neighborhood.motion import PERSON_RADIUS
    p = make_plan(LayoutParams(seed=7, walkers=16, people_skinned=1))
    protos = [f"/P/{b.name}" for b in pm.available()]
    worst = 0.0
    for a in (a for a in p.agents if a.kind == "person"):
        b = pm.built(pm.pick(protos, 7, a.name))
        sched = pm.clip_schedule(a.motion.x, a.motion.y, p.params.sample_hz, b.stride, b.walk_tc, b.idle_tc, 0.3, 0.0)
        _, c = pm.pivot_offsets(pm.foot_table(b), a.motion.x, a.motion.y, a.motion.heading, p.params.sample_hz,
                                sched, b.walk_tc)
        n = np.hypot(*c.T)
        worst = max(worst, float(n.max()))
        assert n.max() < PERSON_RADIUS, (a.name, float(n.max()))
        assert np.hypot(*(c[-1] - c[0])) < 1e-6, a.name
    assert worst > 0.01                                       # turns do move the root

