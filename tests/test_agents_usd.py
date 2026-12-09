"""Cars and people in USD: the authored stage read back against the plan's samples."""
import math

import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from neighborhood import agents_usd as au
from neighborhood import car_models
from neighborhood.params import LayoutParams
from neighborhood.plan import make_plan
from neighborhood.scene import prim_path
from neighborhood.usd_looks import get_label
from neighborhood.vehicles import CAR_CLASSES


def _stage(params):
    p = make_plan(params)
    st = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    st.SetTimeCodesPerSecond(au.TIME_CODES_PER_SECOND)
    for kind in ("car", "person"):
        au.author_agents(st, kind, p.agents, p.params, prim_path)
    return p, st


@pytest.fixture(scope="module")
def scene():
    return _stage(LayoutParams(seed=7))


def _at(a, k, hz):
    return Usd.TimeCode(k / hz * au.TIME_CODES_PER_SECOND)


def test_movers_are_where_their_samples_say_at_every_key(scene):
    p, st = scene
    hz = p.params.sample_hz
    for a in [a for a in p.agents if a.motion is not None]:
        prim = st.GetPrimAtPath(prim_path(a.name))
        n = len(a.motion.x)
        for k in range(0, n, 37):
            m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(_at(a, k, hz))
            pos, fwd = m.ExtractTranslation(), m.TransformDir(Gf.Vec3d(1, 0, 0))
            assert math.hypot(pos[0] - a.motion.x[k], pos[1] - a.motion.y[k]) < 1e-3, (a.name, k)
            h = math.degrees(math.atan2(fwd[1], fwd[0]))
            assert abs((h - a.motion.heading[k] + 180) % 360 - 180) < 1e-3, (a.name, k)


def test_default_time_is_the_pose_at_time_zero(scene):
    p, st = scene
    for a in p.agents:
        m = UsdGeom.Xformable(st.GetPrimAtPath(prim_path(a.name))).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        pos = m.ExtractTranslation()
        assert math.hypot(pos[0] - a.position[0], pos[1] - a.position[1]) < 1e-3, a.name


def test_wheels_sit_on_the_ground_at_the_axles_and_turn_with_the_samples(scene):
    p, st = scene
    hz = p.params.sample_hz
    car = next(a for a in p.agents if a.state == "driving")
    c = CAR_CLASSES[car.car_class]
    root = prim_path(car.name)
    k = len(car.motion.x) // 3
    t = _at(car, k, hz)
    for corner in au.WHEELS:
        axle = st.GetPrimAtPath(f"{root}/Wheel_{corner}")
        pos = UsdGeom.Xformable(axle).ComputeLocalToWorldTransform(t).ExtractTranslation()
        assert pos[2] == pytest.approx(c.wheel_radius)
        tyre = st.GetPrimAtPath(f"{root}/Wheel_{corner}/Tyre")
        spin = UsdGeom.Xformable(tyre).GetOrderedXformOps()[-1].Get(t)
        assert spin == pytest.approx(car.motion.spin[corner][k])
        assert tyre.IsInstanceable()
    steer = UsdGeom.Xformable(st.GetPrimAtPath(f"{root}/Wheel_FL")).GetOrderedXformOps()[-1].Get(t)
    assert steer == pytest.approx(car.motion.steer_left[k])
    assert not UsdGeom.Xformable(st.GetPrimAtPath(f"{root}/Wheel_RL")).GetOrderedXformOps()[-1].GetOpName().startswith("xformOp:rotateZ")


def _size_in_own_frame(root):
    """Exact size of everything drawn under root, in root's frame: every gprim's extent
    corners taken through its transform relative to root."""
    t = Usd.TimeCode.Default()
    inv = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(t).GetInverse()
    lo, hi = [math.inf] * 3, [-math.inf] * 3
    for g in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not g.IsA(UsdGeom.Gprim) or UsdGeom.Imageable(g).ComputePurpose() != UsdGeom.Tokens.default_:
            continue
        m = UsdGeom.Xformable(g).ComputeLocalToWorldTransform(t) * inv
        (x0, y0, z0), (x1, y1, z1) = UsdGeom.Boundable(g).GetExtentAttr().Get()
        for corner in ((x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)):
            q = m.Transform(Gf.Vec3d(*corner))
            lo = [min(u, v) for u, v in zip(lo, q)]
            hi = [max(u, v) for u, v in zip(hi, q)]
    return [h - l for l, h in zip(lo, hi)]


def _expected_size(body, c):
    """A real model (car_models): its own box from the library manifest (collider and label
    box); a stand-in: its class's dimensions."""
    proto = body.GetMetadata("references").prependedItems[0].primPath.name      # <class>__<model> | <class>
    built = {b.name: b for b in car_models.load_manifest(car_models.library_folder())}
    if "__" in proto:
        b = built[proto.split("__", 1)[1]]
        return [hi - lo for lo, hi in zip(b.bounds_min, b.bounds_max)], 1e-3
    return [c.length, c.width, c.height], 0.05


def test_each_car_is_its_size_and_labelled_with_physics(scene):
    p, st = scene
    for a in [a for a in p.agents if a.kind == "car"][:40]:
        prim = st.GetPrimAtPath(prim_path(a.name))
        c = CAR_CLASSES[a.car_class]
        size = _size_in_own_frame(prim)
        want, tol = _expected_size(prim.GetChild("Body"), c)
        assert size == pytest.approx(want, abs=tol), a.name
        assert get_label(prim) == ["car"]
        assert prim.GetChild("Body").IsInstanceable()
        assert UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get() is True
        assert UsdPhysics.MassAPI(prim).GetMassAttr().Get() == pytest.approx(c.mass)


def test_people_are_labelled_instances_with_a_collider(scene):
    p, st = scene
    for a in [a for a in p.agents if a.kind == "person"]:
        prim = st.GetPrimAtPath(prim_path(a.name))
        skinned = prim.GetChild("Skel").IsValid()     # people_skinned: own skeleton, not instanceable (Isaac
        assert prim.IsInstanceable() != skinned and get_label(prim) == ["person"]   # skins only those)
        assert UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get() is True
    base = st.GetPrimAtPath(au.PERSON_PROTOTYPE)
    avatars = [c for c in base.GetAllChildren() if c.GetChild("Collider")]   # under a class: abstract
    for proto in [c.GetPath() for c in avatars] or [base.GetPath()]:     # real avatars, or the blockout
        col = st.GetPrimAtPath(f"{proto}/Collider")
        assert col.HasAPI(UsdPhysics.CollisionAPI) and UsdGeom.Imageable(col).GetPurposeAttr().Get() == UsdGeom.Tokens.guide


def test_no_mover_authors_visibility(scene):
    """Nothing is ever hidden (cars leaving the map turn round on real road), so no agent
    carries a visibility opinion a renderer or annotator could disagree about."""
    p, st = scene
    for a in p.agents:
        assert not UsdGeom.Imageable(st.GetPrimAtPath(prim_path(a.name))).GetVisibilityAttr().HasAuthoredValue(), a.name


def test_physics_switch_leaves_colliders_but_no_bodies():
    p, st = _stage(LayoutParams(seed=7, agent_physics=0, moving_cars=2, walkers=2))
    for a in p.agents:
        prim = st.GetPrimAtPath(prim_path(a.name))
        assert not prim.HasAPI(UsdPhysics.RigidBodyAPI) and not prim.HasAPI(UsdPhysics.MassAPI)
    some = next(a for a in p.agents if a.kind == "car")
    body = st.GetPrimAtPath(prim_path(some.name)).GetChild("Body")
    proto = st.GetPrimAtPath(body.GetMetadata("references").prependedItems[0].primPath)
    assert any(q.HasAPI(UsdPhysics.CollisionAPI) for q in Usd.PrimRange(proto, Usd.PrimAllPrimsPredicate))


def test_agents_stand_on_the_graded_ground():
    """With the plan's grade, every pose stands on grade.surface_z: cars on the sunk road,
    people on the sidewalks, ramps and road (grade.py)."""
    import numpy as np
    from neighborhood.grade import ROAD_Z, surface_z
    from neighborhood.plan import stage_result
    p = make_plan(LayoutParams(seed=7))
    grade = stage_result(p.params, "grade")
    st = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    for kind in ("car", "person"):
        au.author_agents(st, kind, p.agents, p.params, prim_path, grade)
    on_road = 0
    for a in p.agents:
        tr = UsdGeom.Xformable(st.GetPrimAtPath(prim_path(a.name))).GetOrderedXformOps()[0].GetAttr()
        xs, ys = (a.motion.x, a.motion.y) if a.motion is not None else ([a.position[0]], [a.position[1]])
        want = surface_z(grade, np.asarray(xs), np.asarray(ys))
        got = [tr.Get(_at(a, k, p.params.sample_hz))[2] for k in range(len(xs))] if a.motion is not None \
            else [tr.Get()[2]]
        assert np.allclose(got, want, atol=1e-6), a.name
        on_road += a.kind == "car" and np.isclose(got[0], ROAD_Z)
    assert on_road > 0


def test_the_manifest_puts_each_agent_where_it_is_authored():
    """The manifest's time-0 position (z = grade.surface_z) matches the authored pose to 1 mm."""
    import json
    from neighborhood.plan import stage_result
    from neighborhood.scene import manifest_json
    p = make_plan(LayoutParams(seed=7))
    st = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    st.SetTimeCodesPerSecond(au.TIME_CODES_PER_SECOND)
    for kind in ("car", "person"):
        au.author_agents(st, kind, p.agents, p.params, prim_path, stage_result(p.params, "grade"))
    listed = json.loads(manifest_json(p))["traffic"]["agents"]
    assert len(listed) == len(p.agents)
    for path, entry in listed.items():
        got = UsdGeom.Xformable(st.GetPrimAtPath(path)).GetOrderedXformOps()[0].GetAttr().Get(Usd.TimeCode(0))
        assert max(abs(got[i] - entry["position"][i]) for i in range(3)) <= 1e-3, (path, tuple(got), entry["position"])
