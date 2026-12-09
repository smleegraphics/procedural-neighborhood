"""Night (night.py, night_usd.py, environment's moon and twilight): schedules, determinism, the
pool maps, the time inputs (zero by day) and the Glow material's graph."""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdShade

from neighborhood import night
from neighborhood.environment import METER_CONSTANT, low_light_stops, plan_environment, twilight_sky_lux
from neighborhood.mtlx_looks import MTLX_NODES, mtlx_problems
from neighborhood.params import LayoutParams
from neighborhood.plan import build_stages, stage_result


@pytest.fixture(scope="module")
def seven():
    p = LayoutParams(seed=7)
    return p, stage_result(p, "houses"), stage_result(p, "house_lights"), stage_result(p, "streetlights"), stage_result(p, "net")


def test_window_patterns_are_deterministic(seven):
    p, houses, lights, streetlights, _ = seven
    fresh = build_stages(p, ("house_lights", "streetlights"))
    assert fresh["house_lights"] == lights and fresh["streetlights"] == streetlights
    other = stage_result(dataclasses.replace(p, seed=8), "house_lights")
    assert other != lights


def test_most_homes_light_a_third_to_two_thirds_some_are_dark(seven):
    p, houses, lights, _, _ = seven
    from neighborhood.house_facades import kit_items
    shares = []
    for h, hl in zip(houses, lights):
        assert hl.lot == h.lot
        n = sum(it.piece in night.WINDOW_PIECES for it in kit_items(h, p.storey_height))
        lit = sum(1 for g in hl.glows if kit_items(h, p.storey_height)[g.item].piece in night.WINDOW_PIECES)
        if hl.home and n:
            shares.append(lit / n)
        else:
            assert lit == 0
    dark = sum(not hl.home for hl in lights) / len(lights)
    assert 0.03 < dark < 0.3                                   # some dark houses
    assert 0.2 < float(np.median(shares)) < 0.6                # upstairs drawn less often than the peak share


def test_upstairs_comes_on_later_and_everything_but_a_few_goes_off_by_two(seven):
    _, _, lights, _, _ = seven
    win = [g for hl in lights for g in hl.glows if g.color[0] < 100]      # windows, not lamps (hundreds of nits)
    late_on = [g for g in win if g.schedule.on_clock > 0]
    assert late_on and all(6.0 <= g.schedule.on_clock <= 11.0 for g in late_on)
    all_night = [g for g in win if g.schedule.off_clock == night.ALL_NIGHT]
    assert 0 < len(all_night) < 0.1 * len(win)
    assert all(g.schedule.off_clock <= night.OFF_RANGE[1] for g in win if g not in all_night)


def test_window_glow_stays_in_its_stated_range(seven):
    """Lit windows glow at WINDOW_NITS (TV rooms dimmer by TV_DIM), from the room-light reasoning in
    night.py: tens of nits at most, three orders below a streetlight lens."""
    from neighborhood.environment import luminance
    _, _, lights, _, _ = seven
    lum = [luminance(g.color) for hl in lights for g in hl.glows if g.color[0] < 100]
    lo, hi = night.WINDOW_NITS
    assert (lo, hi) == pytest.approx((1.19, 4.77))
    assert lum and all(lo * night.TV_DIM * 0.99 <= v <= hi * 1.01 for v in lum)
    assert sum(v >= lo * 0.99 for v in lum) > 0.8 * len(lum)                # TVs are the few below lo


def test_colours_are_warm_mostly_with_a_few_cool_tvs(seven):
    _, _, lights, _, _ = seven
    win = [g.color for hl in lights for g in hl.glows if g.color[0] < 100]
    warm = sum(c[0] > c[2] for c in win)
    assert warm / len(win) > 0.8 and warm < len(win)          # some cool (TV) windows too


def test_kelvin_colours():
    warm, d65ish, cool = night.kelvin_rgb(2700), night.kelvin_rgb(6500), night.kelvin_rgb(9000)
    assert warm[0] > warm[1] > warm[2]
    assert abs(d65ish[0] - d65ish[2]) < 0.15                  # ~white near D65
    assert cool[2] > cool[0]


def test_streetlights_sparse_along_streets_off_the_pavement(seven):
    _, _, _, streetlights, net = seven
    from shapely.geometry import Point
    from neighborhood.lots import road_surface
    pave = road_surface(net)
    assert streetlights
    assert not any(pave.contains(Point(s.x, s.y)) for s in streetlights)
    length = sum(math.dist(a, b) for rd in net.roads for a, b in zip(rd.points, rd.points[1:]))
    spacing = length / len(streetlights)
    assert 30 < spacing < 70                                    # older Main Line suburbs: ~40-60 m
    for s in streetlights:                                      # the arm reaches over the road
        hx, hy = s.x + s.facing[0] * night.ARM, s.y + s.facing[1] * night.ARM
        assert pave.distance(Point(hx, hy)) < pave.distance(Point(s.x, s.y))


def test_time_inputs_are_zero_by_day_and_on_at_night():
    noon = night.night_inputs(plan_environment(LayoutParams(hour=12.0)), 12.0)
    assert noon["night_scale"] == 0.0 and noon["night_pool_fixtures"] == 0.0 and noon["night_pool_windows"] == 0.0
    nine = night.night_inputs(plan_environment(LayoutParams(hour=21.0)), 21.0)
    late = night.night_inputs(plan_environment(LayoutParams(hour=1.5)), 1.5)
    assert nine["night_scale"] == 1.0 and nine["night_pool_windows"] > 10 * late["night_pool_windows"]
    assert late["night_pool_fixtures"] == nine["night_pool_fixtures"] > 0     # streetlights and porch lights: dusk to dawn
    half = night.night_inputs(plan_environment(LayoutParams(hour=21.0, night_lights=0.5)), 21.0)
    assert half["night_scale"] == 0.5


def _lit(sch: night.Schedule, inputs: dict) -> float:
    """The Glow graph's weight, in numpy (night_usd's module doc)."""
    def ramp(v, lo, hi):
        return min(1.0, max(0.0, (v - lo) / (hi - lo)))
    return (ramp(sch.on_deg, inputs["night_dark"], inputs["night_dark_lo"]) *
            ramp(sch.on_clock, inputs["night_clock"], inputs["night_clock_lo"]) *
            ramp(sch.off_clock, inputs["night_clock"], inputs["night_clock_hi"]) * inputs["night_scale"])


def test_schedules_switch_by_hour():
    down = night.Schedule(2.0, 0.0, 10.75)          # on 2° after sunset, off 22:45
    up = night.Schedule(2.0, 8.25, 11.5)            # on 20:15, off 23:30
    at = {h: night.night_inputs(plan_environment(LayoutParams(hour=h)), h) for h in (12.0, 19.5, 21.0, 23.0, 1.0)}
    assert _lit(down, at[12.0]) == 0 and _lit(up, at[12.0]) == 0
    assert _lit(down, at[19.5]) == 1 and _lit(up, at[19.5]) == 0
    assert _lit(down, at[21.0]) == 1 and _lit(up, at[21.0]) == 1
    assert _lit(down, at[23.0]) == 0 and _lit(up, at[23.0]) == 1
    assert _lit(down, at[1.0]) == 0 and _lit(up, at[1.0]) == 0
    dawn = night.Schedule(1.0, 0.0, night.ALL_NIGHT)
    assert _lit(dawn, at[1.0]) == 1 and _lit(dawn, at[12.0]) == 0


def test_pool_map_bakes_inverse_square_pools():
    frame = night.PoolFrame((0.0, 0.0), (60.0, 60.0), 0.15)
    sl = night.Lamp(30.0, 30.0, 8.0, 5000.0, (1.0, 1.0, 1.0), night.Schedule(0, 0, 24), "down")
    img = night.bake_pools(frame, [sl])
    centre = img[200, 200, 1]
    assert centre == pytest.approx(5000 / math.pi / 64, rel=0.05)        # I0 / h² below the head
    r10 = img[200, 200 + round(10 / 0.15), 1]
    d = math.hypot(10, 8)
    assert r10 == pytest.approx(5000 / math.pi * (8 / d) ** 2 / d ** 2 * (1 - 100 / 32 ** 2) ** 2, rel=0.05)
    assert img[0].max() == 0 and img[:, -1].max() == 0                    # zero border: the material clamps
    wall = night.Lamp(30.0, 30.0, 2.0, 450.0, (1.0, 1.0, 1.0), night.Schedule(0, 0, 24), "wall", (1.0, 0.0))
    w = night.bake_pools(frame, [wall])
    assert w[200, 210, 1] > 0 and w[200, 190, 1] == 0                      # only in front of the wall
    enc = night._encode(img)
    assert enc.dtype == np.uint8 and enc.max() > 200


def test_environment_night_light_levels():
    night_env = plan_environment(LayoutParams(hour=22.0))
    assert night_env.sun_rotate_xyz_deg is None and night_env.moon_rotate_xyz_deg is not None
    moon_lux = night_env.moon_intensity * 0.805 * math.sin(math.radians(night_env.moon_elevation_deg))
    assert 0.05 < moon_lux < 0.3                                          # moonlit
    assert 1.5 <= night_env.exposure_ev100 <= 2.5                         # night as before (EV 1.5) or a little darker
    assert plan_environment(LayoutParams(hour=12.0)).moon_rotate_xyz_deg is None
    lux = [twilight_sky_lux(-e, 9000.0) for e in np.arange(0.0, 19.0, 0.5)]
    assert all(b < a for a, b in zip(lux, lux[1:-1]))
    assert twilight_sky_lux(-6.0, 9000.0) == pytest.approx(3.4) and twilight_sky_lux(-12.0, 9000.0) == pytest.approx(0.008)
    noon = plan_environment(LayoutParams(hour=12.0))
    assert noon.exposure_ev100 > 14                                       # daylight meters as before


def test_glow_material_uses_verified_nodes_only():
    from neighborhood.night_usd import author_glow_material
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    mat = author_glow_material(stage)
    ids = {UsdShade.Shader(c).GetIdAttr().Get() for c in Usd.PrimRange(mat.GetPrim()) if c.IsA(UsdShade.Shader)}
    assert {i for i in ids if i.startswith("ND_")} <= MTLX_NODES
    assert mtlx_problems(stage) == []


def test_kit_glass_binds_glow_and_lit_windows_carry_their_light(seven):
    from neighborhood.house_looks import author_house_kits
    from neighborhood.night_usd import GLOW
    p, houses, lights, _, _ = seven
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    author_house_kits(stage, houses[:3], p.storey_height, lights[:3])
    glass = stage.GetPrimAtPath("/World/Lots/_HouseKit/window/glass")
    assert UsdShade.MaterialBindingAPI(glass).GetDirectBinding().GetMaterialPath() == GLOW
    lit = [g for hl in lights[:3] for g in hl.glows]
    have = [q for q in stage.Traverse() if q.IsInstance() and UsdGeom.PrimvarsAPI(q).GetPrimvar("night_color")]
    assert len(have) == len(lit) > 0
    kids = have[0].GetFilteredChildren(Usd.TraverseInstanceProxies())
    bound = [UsdShade.MaterialBindingAPI(c).ComputeBoundMaterial()[0].GetPath() for c in kids
             if c.GetName() in ("glass", "lamp_glass")]
    assert bound and all(b == GLOW for b in bound)


@pytest.mark.parametrize("hour,cloud", [(12.0, 0.0), (15.0, 0.0), (12.0, 1.0), (15.0, 1.0), (17.5, 0.0)])
def test_daylight_exposure_is_the_plain_meter(hour, cloud):
    """Day exposure is unchanged by the low-light curve: exactly the incident meter's EV."""
    env = plan_environment(LayoutParams(hour=hour, cloud_cover=cloud))
    assert env.exposure_ev100 == math.log2(env.ground_illuminance / METER_CONSTANT)


def test_low_light_curve_darkens_dusk_and_night():
    """Below photopic light the picture is kept darker than the meter, more so as light falls
    (Ward 1994 anchored at CIE 191's 5 cd/m²): dusk ~1.4 stops darker, night near EV 2."""
    assert low_light_stops(100.0) == 0.0                                   # grey 5.7 nits: photopic
    lux = [50.0, 10.0, 1.0, 0.1, 0.01]
    stops = [low_light_stops(e) for e in lux]
    assert all(b > a for a, b in zip(stops, stops[1:])) and stops[0] > 0
    dusk = plan_environment(LayoutParams(hour=18.75))
    assert 1.0 < low_light_stops(dusk.ground_illuminance) < 2.0
    for h in (20.0, 21.0, 23.0):
        assert 1.5 <= plan_environment(LayoutParams(hour=h)).exposure_ev100 <= 2.5


# --- the security cameras' night mode (environment.camera_night_stops, night_usd.author_camera_night_mode)

@pytest.mark.parametrize("hour,cloud", [(12.0, 0.0), (15.0, 1.0), (17.0, 0.0)])
def test_night_mode_does_nothing_by_day(hour, cloud):
    assert plan_environment(LayoutParams(hour=hour, cloud_cover=cloud)).camera_night_stops(0.005) == 0.0


def test_night_mode_meters_the_light_the_camera_gets():
    """Above its rated minimum illumination the camera's auto exposure skips the low-light darkening:
    scene EV minus its gain is the plain incident meter, and the gain grows as the light falls."""
    dusk, nine = plan_environment(LayoutParams(hour=18.75)), plan_environment(LayoutParams(hour=21.0))
    assert 0.0 < dusk.camera_night_stops(0.005) < nine.camera_night_stops(0.005)
    for env in (dusk, nine):
        assert env.exposure_ev100 - env.camera_night_stops(0.005) == pytest.approx(
            math.log2(env.ground_illuminance / METER_CONSTANT), abs=1e-3)


def test_night_mode_gain_runs_out_at_the_rated_minimum_illumination():
    """Below min_lux the camera meters as if it had min_lux (less gain); never darker than the scene;
    no sourced limit = no night mode."""
    nine = plan_environment(LayoutParams(hour=21.0))
    e = nine.ground_illuminance
    full = nine.camera_night_stops(0.005)
    capped = nine.camera_night_stops(e * 4)                     # a camera rated 2 stops above tonight's light
    assert capped == pytest.approx(full - 2.0, abs=1e-3)
    assert nine.camera_night_stops(1e6) == 0.0 and nine.camera_night_stops(None) == 0.0


def test_every_sensor_preset_says_where_its_limit_comes_from():
    from neighborhood.sensors import SENSORS
    for s in SENSORS.values():
        assert s.min_lux_source and (s.min_lux is None or ("lux" in s.min_lux_source and "http" in s.min_lux_source))


def _camera_stage():
    stage = Usd.Stage.CreateInMemory()
    for name in ("Front", "Drive"):
        UsdGeom.Camera.Define(stage, f"/World/Lots/Lot_0001/Cameras/{name}")
    return stage


def test_night_mode_raises_only_the_named_cameras_iso():
    """Shutter and aperture equal Kit's global tonemapper (a renderer ignoring the camera draws the
    scene's picture); ISO carries the gain; other cameras are untouched; nothing by day."""
    from neighborhood.night_usd import CAMERA_EXPOSURE_API, author_camera_night_mode
    from neighborhood.usd_author import isaac_render_settings
    stage = _camera_stage()
    front = "/World/Lots/Lot_0001/Cameras/Front"
    assert author_camera_night_mode(stage, [front], 0.0, 2.1) == 0
    assert not stage.GetPrimAtPath(front).GetAttribute("exposure:iso")
    assert author_camera_night_mode(stage, [front], 5.5, 2.13) == 1
    cam, other = stage.GetPrimAtPath(front), stage.GetPrimAtPath("/World/Lots/Lot_0001/Cameras/Drive")
    assert CAMERA_EXPOSURE_API in cam.GetMetadata("apiSchemas").GetAddedOrExplicitItems()   # an unknown schema here
    kit = isaac_render_settings(2.13)
    assert cam.GetAttribute("exposure:fStop").Get() == kit["rtx:post:tonemap:fNumber"]
    assert cam.GetAttribute("exposure:time").Get() == pytest.approx(1 / kit["rtx:post:tonemap:cameraShutter"], rel=1e-3)
    assert cam.GetAttribute("exposure:iso").Get() == pytest.approx(100 * 2 ** 5.5, rel=1e-4)
    assert not other.GetAttribute("exposure:iso") and not other.HasMetadata("apiSchemas")


def test_night_mode_is_an_over_in_its_own_layer():
    """Authored into whichever layer is the edit target (the environment layer at export): only overs."""
    from pxr import Sdf
    from neighborhood.night_usd import author_camera_night_mode
    base = _camera_stage()
    env = Sdf.Layer.CreateAnonymous()
    stage = Usd.Stage.CreateInMemory()
    stage.GetRootLayer().subLayerPaths = [env.identifier, base.GetRootLayer().identifier]
    stage.SetEditTarget(env)
    author_camera_night_mode(stage, ["/World/Lots/Lot_0001/Cameras/Front"], 3.0, 2.0)
    spec = env.GetPrimAtPath("/World/Lots/Lot_0001/Cameras/Front")
    assert spec.specifier == Sdf.SpecifierOver and not base.GetRootLayer().GetPrimAtPath(
        "/World/Lots/Lot_0001/Cameras/Front").HasInfo("apiSchemas")


def _env_layer_stage():
    """An environment-like layer with something else in it (the /World time inputs), opened alone."""
    from pxr import Sdf
    from neighborhood.night_usd import author_night_inputs
    layer = Sdf.Layer.CreateAnonymous(".usda")
    stage = Usd.Stage.Open(layer)
    author_night_inputs(stage, {"night_scale": 1.0})
    return layer, stage


CAMS = ["/World/Lots/Lot_0001/Cameras/Front", "/World/Lots/Lot_0002/Cameras/Back"]


def test_clearing_night_mode_leaves_the_layer_as_if_never_written():
    """Night -> day in place: the overs and the parents they leave empty go; the rest stays."""
    from neighborhood.night_usd import author_camera_night_mode, clear_camera_night_mode
    layer, stage = _env_layer_stage()
    plain = layer.ExportToString()
    author_camera_night_mode(stage, CAMS, 6.0, 2.1)
    assert layer.GetPrimAtPath(CAMS[0]) and layer.GetPrimAtPath("/World/Lots")
    assert clear_camera_night_mode(layer) == 2
    assert layer.ExportToString() == plain and not layer.GetPrimAtPath("/World/Lots")


@pytest.mark.parametrize("first,then", [(6.0, 0.0), (0.0, 6.0), (6.0, 4.5)])
def test_refreshing_night_mode_matches_a_fresh_author(first, then):
    """A live change (live.apply) re-authors the overs in place: equal to authoring the new values fresh."""
    from neighborhood.night_usd import author_camera_night_mode, refresh_camera_night_mode
    layer, stage = _env_layer_stage()
    author_camera_night_mode(stage, CAMS, first, 2.1)
    refresh_camera_night_mode(stage, CAMS, then, 2.2)
    fresh, fstage = _env_layer_stage()
    author_camera_night_mode(fstage, CAMS, then, 2.2)
    assert layer.ExportToString() == fresh.ExportToString()


def test_live_night_mode_reads_the_manifest_cameras_and_the_setting():
    """live.refresh_night_mode: the manifest's security cameras at the new hour; off clears them."""
    from neighborhood.live import refresh_night_mode
    layer, _ = _env_layer_stage()
    manifest = {"lots": [{"cameras": {"Front": {"prim": CAMS[0]}}}, {"cameras": {"Back": {"prim": CAMS[1]}}}, {}]}
    nine = plan_environment(LayoutParams(hour=21.0))
    refresh_night_mode(layer, manifest, LayoutParams(hour=21.0), nine)
    want = 100 * 2 ** nine.camera_night_stops(0.005)
    assert all(layer.GetAttributeAtPath(f"{c}.exposure:iso").default == pytest.approx(want, rel=1e-4) for c in CAMS)
    refresh_night_mode(layer, manifest, LayoutParams(hour=21.0, camera_night_mode=0), nine)
    assert not layer.GetPrimAtPath("/World/Lots")
    refresh_night_mode(layer, manifest, LayoutParams(hour=12.0), plan_environment(LayoutParams(hour=12.0)))
    assert not layer.GetPrimAtPath("/World/Lots")
