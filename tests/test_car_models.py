"""Real car models: the fit maths, the paint mask, and the built library read back as USD."""
import math

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from neighborhood import agents_usd as au
from neighborhood import car_models as cm
from neighborhood.traffic import Agent
from neighborhood.usd_author import CAR_PROTOTYPE
from neighborhood.vehicles import CAR_CLASSES

LIB = cm.library_folder()
BUILT = cm.load_manifest(LIB)
needs_library = pytest.mark.skipif(not BUILT, reason="assets/cars not built (scripts/build/build_cars.py)")


def _hubs(wb, track, yaw_deg, centre=(3.0, -2.0)):
    yaw = math.radians(yaw_deg)
    fwd, side = np.array([math.cos(yaw), math.sin(yaw), 0]), np.array([-math.sin(yaw), math.cos(yaw), 0])
    c = np.array([*centre, 0.3])
    return np.array([c + sx * wb / 2 * fwd + sy * track / 2 * side for sx in (1, -1) for sy in (1, -1)])


@pytest.mark.parametrize("yaw", [0.0, 37.0, 90.0, -125.0, 180.0])
def test_car_frame_recovers_wheelbase_track_and_heading(yaw):
    h = _hubs(2.8, 1.6, yaw)
    origin, fwd, wb, track = cm.car_frame(h[[2, 0, 3, 1]], 1)
    assert wb == pytest.approx(2.8) and track == pytest.approx(1.6)
    assert origin[:2] == pytest.approx([3.0, -2.0])
    main = 0 if abs(fwd[0]) >= abs(fwd[1]) - 1e-9 else 1
    assert fwd[main] > 0                         # front_sign +1: nose towards the main axis' +
    q = cm.apply(cm.frame_matrix(origin, fwd), h)
    assert sorted(np.round(np.abs(q[:, 0]), 6)) == pytest.approx([1.4] * 4)
    assert sorted(np.round(np.abs(q[:, 1]), 6)) == pytest.approx([0.8] * 4)


def test_fit_puts_hubs_on_the_class_and_caps_the_stretch():
    c = CAR_CLASSES["sedan"]
    m = cm.Measured(4.5, 1.8, 1.4, 2.6, 1.30, 0.31, 0.31)          # a narrow-track model
    f = cm.fit(m, c)
    assert f.scale * m.wheelbase == pytest.approx(c.wheelbase)
    assert f.y_scale == pytest.approx(1 + cm.MAX_Y_STRETCH)        # wanted more: capped
    assert f.scale * m.hub_z + f.z_shift == pytest.approx(c.wheel_radius)
    assert f.wheel_scale * m.wheel_radius == pytest.approx(c.wheel_radius)
    hub = cm.apply(cm.body_matrix(f), np.array([[m.wheelbase / 2, m.track / 2, m.hub_z]]))[0]
    assert hub[0] == pytest.approx(c.wheelbase / 2) and hub[2] == pytest.approx(c.wheel_radius)


def test_paint_mask_finds_the_paint_and_spares_trim():
    img = np.zeros((40, 40, 3))
    img[:20] = (0.8, 0.7, 0.05)                  # yellow paint
    img[20:30] = (0.05, 0.05, 0.05)              # black trim
    img[30:] = (0.7, 0.7, 0.7)                   # chrome
    img[5:10, :10] = (0.4, 0.35, 0.03)           # shaded paint
    mask, hue = cm.paint_mask(img)
    assert mask[:20].all() and not mask[20:].any()
    assert 0.1 < hue < 0.2
    out = cm.neutralize(img, mask)
    assert np.allclose(out[0, 20], 1.0) and out[6, 2, 0] == pytest.approx(0.5)
    assert np.allclose(out[35, 5], img[35, 5])
    uv = lambda v: np.array([[0.1, v], [0.2, v], [0.15, v + 0.02]])   # noqa: E731  (V up)
    assert cm.paint_faces(mask, [uv(0.8), uv(0.3)]).tolist() == [True, False]


def test_pick_is_deterministic_and_per_car():
    models = ["a", "b", "c"]
    picks = [cm.pick(models, 7, f"Car_{i:03d}") for i in range(60)]
    assert picks == [cm.pick(models, 7, f"Car_{i:03d}") for i in range(60)]
    assert set(picks) == set(models)
    assert cm.pick(["only"], 7, "x") == "only"


@needs_library
def test_library_passes_its_checks_and_covers_every_class():
    assert cm.check_library(LIB) == []
    assert set(cm.available(LIB)) == set(CAR_CLASSES)
    for b in BUILT:
        assert b.tris <= cm.TRIS_BUDGET, b.name


@needs_library
def test_each_model_asset_is_z_up_metres_one_uv_set_and_relative():
    for b in BUILT:
        st = Usd.Stage.Open(str(LIB / b.file))
        assert UsdGeom.GetStageUpAxis(st) == UsdGeom.Tokens.z and UsdGeom.GetStageMetersPerUnit(st) == 1.0
        for p in st.Traverse():
            if p.IsA(UsdGeom.Mesh):
                uvs = [pv.GetName() for pv in UsdGeom.PrimvarsAPI(p).GetPrimvars()
                       if pv.GetTypeName().role == "TextureCoordinate"]
                assert uvs == ["primvars:st"], (b.name, p.GetPath(), uvs)
        col = st.GetPrimAtPath(f"/{cm.BODY}/Collider")
        assert col.HasAPI(UsdPhysics.CollisionAPI) and UsdGeom.Imageable(col).GetPurposeAttr().Get() == UsdGeom.Tokens.guide
        wheel = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(
            st.GetPrimAtPath(f"/{cm.WHEEL}")).ComputeAlignedRange()
        c = CAR_CLASSES[b.car_class]
        mid, size = (wheel.GetMin() + wheel.GetMax()) / 2, wheel.GetSize()
        assert max(abs(v) for v in mid) < 0.03, (b.name, mid)       # hub at the origin (rim dish: ~cm off)
        assert size[2] / 2 == pytest.approx(c.wheel_radius, abs=cm.HUB_TOLERANCE)
        assert size[1] < size[0] and size[1] < size[2]               # thin along Y: the axle


@pytest.fixture(scope="module")
def showroom():
    """One parked car per built model, authored the way a scene authors them."""
    st = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(st, CAR_PROTOTYPE.rsplit("/", 2)[0])
    st.CreateClassPrim(CAR_PROTOTYPE.rsplit("/", 1)[0])
    st.CreateClassPrim(CAR_PROTOTYPE)
    cars = []
    for i, b in enumerate(BUILT):
        protos = {b.car_class: cm.author_prototypes(st, CAR_PROTOTYPE, b.car_class, [b])}
        a = Agent(f"Car_{i}", "car", "parked", None, (10.0 * i, 0.0), 0.0, color=(0.2, 0.4, 0.6), car_class=b.car_class)
        cars.append((b, au.author_car(st, f"/World/Traffic/{a.name}", a, protos, 10.0, True).GetPrim()))
    return st, cars


@needs_library
def test_wheels_sit_at_the_class_hubs_and_spin_about_y(showroom):
    st, cars = showroom
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    for b, car in cars:
        c = CAR_CLASSES[b.car_class]
        inv = UsdGeom.Xformable(car).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
        for corner in au.WHEELS:
            tyre = car.GetChild(f"Wheel_{corner}").GetChild("Tyre")
            box = cache.ComputeWorldBound(tyre)
            centre = inv.Transform(box.ComputeCentroid())
            want = au.wheel_position(c, corner)
            # the rim's dish puts the box centre a little outboard; x and z are exact
            assert abs(centre[0] - want[0]) < cm.HUB_TOLERANCE and abs(centre[2] - want[2]) < cm.HUB_TOLERANCE, (b.name, corner)
            assert abs(centre[1] - want[1]) < 0.05, (b.name, corner, centre[1], want[1])
            spin = UsdGeom.Xformable(tyre).GetOrderedXformOps()[-1]
            assert spin.GetOpType() == UsdGeom.XformOp.TypeRotateY


@needs_library
def test_right_wheels_face_outwards(showroom):
    """A right wheel is the left asset turned about Z: its outer (dished) side points to -Y."""
    st, cars = showroom
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    b, car = cars[0]
    inv = UsdGeom.Xformable(car).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
    off = {}
    for corner in ("FL", "FR"):
        tyre = car.GetChild(f"Wheel_{corner}").GetChild("Tyre")
        off[corner] = inv.Transform(cache.ComputeWorldBound(tyre).ComputeCentroid())[1] - au.wheel_position(
            CAR_CLASSES[b.car_class], corner)[1]
    assert off["FL"] == pytest.approx(-off["FR"], abs=1e-4)


@needs_library
def test_paint_is_a_float4_primvar_and_the_box_holds_the_car(showroom):
    st, cars = showroom
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    for b, car in cars:
        pv = UsdGeom.PrimvarsAPI(car.GetChild("Body")).GetPrimvar(cm.PAINT_PRIMVAR)
        assert pv.GetInterpolation() == UsdGeom.Tokens.constant and pv.Get() == Gf.Vec4f(0.2, 0.4, 0.6, 1.0)
        at = UsdGeom.Xformable(car).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
        r = cache.ComputeWorldBound(car).ComputeAlignedRange()     # the showroom's cars face +X
        lo, hi = r.GetMin() - at, r.GetMax() - at
        assert all(lo[i] >= b.bounds_min[i] - 1e-3 and hi[i] <= b.bounds_max[i] + 1e-3 for i in range(3)), b.name
