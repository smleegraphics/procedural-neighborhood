"""Cameras v1: three per house on the walls, aimed at what they guard, with a clear lens and
the share of their guarded area they see measured against the solids around them."""
import dataclasses
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Polygon

from neighborhood import house_geometry as hg
from neighborhood.cameras import (CLEAR_MIN, CLEAR_REACH, COVERAGE_MIN, MOUNT_OUT, NAMES, SIDE_YARD, Camera, Obstacles,
                                  check_cameras, coverage_misses, clear_distance, coverage, first_hit, guarded_area, in_frame,
                                  look_at, near_blocked, near_misses, plan_cameras, frame_rays, in_view, near_grid, samples, _triangles)
from neighborhood import kit_pieces
from neighborhood.house_facades import kit_items
from neighborhood.near_field import NEAR_BLOCK_MAX, NEAR_REACH
from neighborhood.houses import walled
from neighborhood.params import LayoutParams
from neighborhood.yards import PROPS
from neighborhood.scene import _cameras
from neighborhood.sensors import DEFAULT, SENSORS

SENSOR_MM = SENSORS[DEFAULT].sensor_mm
focal_length = SENSORS[DEFAULT].focal_length
from conftest import fresh_stages, seed_cases, stages

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
import camera_nearfield  # noqa: E402

SEEDS = range(1, 11)
MISS_SHARE_MAX = 0.17   # cameras below COVERAGE_MIN, per plan: under patio umbrellas, fenced pools, wide lawns. Dec 28, 60 plans
                        # (seeds 1-20 x 3 networks) with the facade kit as solids: max 16.7 % (mainline 15); main's cameras on the
                        # same solids: max 21.5 %, and more misses than these in every plan (was 0.15 / 14.4 % before the kit was solid)
CAM_STAGES = ("cameras", "placements", "houses", "yards")


@pytest.mark.parametrize("road_network, seed", seed_cases(SEEDS))
def test_cameras_valid_for_many_seeds(road_network, seed):
    plan = stages(LayoutParams(seed=seed, road_network=road_network), "cameras")
    assert check_cameras(plan.houses, plan.cameras, plan.params)[:3] == []
    assert len(plan.cameras) == 3 * len(plan.houses)
    assert len(coverage_misses(plan.cameras)) <= MISS_SHARE_MAX * len(plan.cameras), coverage_misses(plan.cameras)


def test_lens_gives_the_field_of_view():
    for fov in (110.0, 120.0, 130.0):
        assert abs(math.degrees(2 * math.atan(5.6 / 2 / focal_length(fov))) - fov) < 0.01


def test_look_at_is_a_proper_rotation_looking_down_minus_z():
    m = look_at((0.0, 0.0, 3.0), (5.0, 5.0, 0.0))
    x, y, z = m[0:3], m[4:7], m[8:11]
    for a in (x, y, z):
        assert abs(math.hypot(*a) - 1) < 1e-9
    assert abs(sum(a * b for a, b in zip(x, y))) < 1e-9 and abs(x[2]) < 1e-9   # level horizon
    view = [-c for c in z]
    want = [5 / math.sqrt(59), 5 / math.sqrt(59), -3 / math.sqrt(59)]
    assert math.dist(view, want) < 1e-9


def test_each_camera_guards_its_zone_in_order_of_preference():
    plan = stages(LayoutParams(seed=7), *CAM_STAGES)
    zones = {y.lot: {z.name for z in y.zones} for y in plan.yards}
    porch = {h.lot for h in plan.houses if any(p.kind == "porch" for p in h.parts)}
    for c in plan.cameras:
        has = zones[c.lot]
        if c.name == "FrontDoor":
            want = (("Walk", "Porch") if c.lot in porch else ("Walk",)) if "Walk" in has else ("near:FrontLawn",)
            assert c.guards == want, (c.lot, c.guards)
        elif c.name == "Drive":
            assert c.guards == ("Drive",)
        else:
            want = ("Patio",) if "Patio" in has else ("PoolSurround", "Pool") if "PoolSurround" in has else ("near:BackLawn",)
            assert c.guards == want, (c.lot, c.guards)
        assert c.guarded_area > 0


def test_aim_keeps_the_far_edge_of_the_guarded_area_in_frame():
    """Everything guarded that lies ahead of the camera is within the frame's vertical extent."""
    plan = stages(LayoutParams(seed=7), *CAM_STAGES)
    tan_v = SENSOR_MM[1] / 2 / plan.cameras[0].focal_length_mm
    for c in plan.cameras:
        area = _area(plan, c)
        pts = samples(area)
        m = np.array(c.matrix).reshape(4, 4)
        v = pts - m[3, :3]
        y, depth = v @ m[1, :3], -(v @ m[2, :3])
        ahead = depth > 0
        assert (y[ahead] <= depth[ahead] * tan_v + 1e-6).all(), (c.lot, c.name)


def test_low_houses_get_cameras_under_the_eaves():
    plan = stages(LayoutParams(seed=7, storey_height=2.4, camera_height=3.0), "cameras")
    eaves = {h.lot: h.eave_height for h in plan.houses}
    assert all(c.position[2] <= eaves[c.lot] - 0.2 + 1e-9 for c in plan.cameras)


def test_check_catches_a_missing_camera_and_one_inside_the_house():
    plan = stages(LayoutParams(seed=7), "cameras")
    assert any("cameras" in m for m in check_cameras(plan.houses, plan.cameras[1:], plan.params))
    h = plan.houses[0]
    inner = walled(h).representative_point()       # footprints aren't rectangles any more
    first = next(c for c in plan.cameras if c.lot == h.lot)
    inside = dataclasses.replace(first, position=(inner.x, inner.y, first.position[2]))
    rest = [c for c in plan.cameras if c is not first]
    assert any("inside the house" in m for m in check_cameras(plan.houses, [inside] + rest, plan.params))


def test_low_coverage_is_reported_and_a_blocked_lens_fails():
    plan = stages(LayoutParams(seed=7), *CAM_STAGES)
    first = plan.cameras[0]
    rest = plan.cameras[1:]
    blind = dataclasses.replace(first, coverage=COVERAGE_MIN - 0.01)
    assert check_cameras(plan.houses, [blind] + rest, plan.params) == []
    assert any("sees 49%" in m for m in coverage_misses([blind]))
    assert _cameras([blind])[blind.name]["covered"] is False
    blocked = dataclasses.replace(first, clear=0.3)
    assert any("view blocked 0.30 m" in m for m in check_cameras(plan.houses, [blocked] + rest, plan.params))


# --- the measurements, on a hand-made scene ------------------------------------------------

class _Solids:
    """Stands in for Obstacles: the same triangles whatever is asked for."""

    def __init__(self, *boxes):
        self.tris = np.array([t for b in boxes for t in _triangles(hg.box(*b))], dtype=float).reshape(-1, 3, 3)

    def near(self, lo, hi):
        return self.tris


def _camera(pos=(0.0, 0.0, 2.6), target=(0.0, 6.0, 0.0)) -> Camera:
    return Camera(1, "FrontDoor", pos, target, look_at(pos, target), focal_length(120.0), SENSOR_MM,
                  ("Walk",), 0.0, 0.0, 0.0)


def _square(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def test_first_hit_finds_the_nearest_crossing():
    tris = _Solids((_square(-1, 2, 1, 3), 0.0, 5.0)).tris      # a 1 m thick wall from y 2 to 3
    t = first_hit(np.array([0.0, 0.0, 1.0]), np.array([[0.0, 10.0, 0.0], [0.0, -10.0, 0.0], [0.0, 10.0, 10.0]]), tris)
    assert abs(t[0] - 0.2) < 1e-9 and t[1] == np.inf
    assert abs(t[2] - 0.2) < 1e-9                                  # through its face at y 2, z 3


def test_clear_lens_measures_the_nearest_solid_in_view():
    cam = _camera()
    assert clear_distance(cam, _Solids()) == CLEAR_REACH
    post = _Solids((_square(-0.1, 0.3, 0.1, 0.5), 0.0, 3.0))    # a porch post 0.3 m in front of the lens
    assert 0.29 < clear_distance(cam, post) < 0.4
    behind = _Solids((_square(-2, -1.0, 2, -0.15), 0.0, 3.0))   # its own wall, behind it
    assert clear_distance(cam, behind) == CLEAR_REACH


def test_near_field_counts_how_much_of_the_frame_a_close_solid_takes():
    """A coach lantern's box (0.26 m wide, 0.56 m tall) 0.51 m in front of a level lens, as Isaac
    showed at Lot_0046's front door: it passes the clear-lens distance, but the near-field share
    is its footprint in the frame (half-widths a/(d·tan) on each axis, a 64 × 36 grid's worth
    of error) and over the limit; past NEAR_REACH it isn't near."""
    cam = _camera(target=(0.0, 6.0, 2.6))
    assert near_blocked(cam, _Solids()) == 0.0
    d, a, b = 0.51, 0.13, 0.28
    lantern = _Solids((_square(-a, d, a, d + 0.3), 2.6 - b, 2.6 + b))
    tan_h, tan_v = (m / 2 / cam.focal_length_mm for m in cam.aperture_mm)
    footprint = (a / d / tan_h) * (b / d / tan_v)                          # share of the frame, -1..1 on both axes
    assert clear_distance(cam, lantern) > CLEAR_MIN
    assert abs(near_blocked(cam, lantern) - footprint) < 2 / 64 * (b / d / tan_v) + 2 / 36 * (a / d / tan_h)
    assert near_blocked(cam, lantern) > NEAR_BLOCK_MAX
    far = _Solids((_square(-a, NEAR_REACH + 0.2, a, NEAR_REACH + 0.5), 2.6 - b, 2.6 + b))
    assert near_blocked(cam, far) == 0.0


def test_view_culling_and_early_give_up_change_no_measurement():
    """in_view drops only triangles no ray can hit, and near_blocked's early give-up only returns
    a lower bound above the threshold it was given: on seed 7's planned cameras, against the
    solids around them, both measures are what casting every ray at every triangle gives."""
    plan = stages(LayoutParams(seed=7), *CAM_STAGES)
    obstacles = Obstacles(plan.houses, plan.yards, plan.params)
    for c in plan.cameras[::9]:
        o = np.array(c.position)
        tris = obstacles.near(o - CLEAR_REACH, o + CLEAR_REACH)
        u, v = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(-1, 1, 7))
        d = frame_rays(c, u.ravel(), v.ravel()) * CLEAR_REACH
        assert np.array_equal(first_hit(o, d, tris), first_hit(o, d, in_view(c, tris, CLEAR_REACH)))
        dn = frame_rays(c, *near_grid()) * NEAR_REACH
        every = float((first_hit(o, dn, obstacles.near(o - NEAR_REACH, o + NEAR_REACH)) <= 1.0).mean())
        assert near_blocked(c, obstacles) == every
        assert every >= near_blocked(c, obstacles, give_up_above=0.0) > 0.0 or every == 0.0


def test_obstacles_hold_the_facade_kit_as_placed():
    """Every kit item the facade places is a solid, at its piece's bounds: a ray along a coach
    light's facing stops at its front, not at the wall behind it."""
    plan = stages(LayoutParams(seed=7), *CAM_STAGES)
    obstacles = Obstacles(plan.houses, plan.yards, plan.params)
    h, light = next((h, it) for h in plan.houses for it in kit_items(h, plan.params.storey_height) if it.piece == "coach_lantern")
    b = kit_pieces.bounds("coach_lantern")
    (x, y, z), (fx, fy) = light.position, light.facing
    origin = np.array([x + fx * 1.0, y + fy * 1.0, z + (b.z[0] + b.z[1]) / 2])     # 1 m out, level with its middle
    d = np.array([-fx, -fy, 0.0])
    t = first_hit(origin, d[None, :], obstacles.near(origin - 1.5, origin + 1.5))[0]
    assert abs(t - (1.0 - b.x[1])) < 1e-6
    assert b.x[1] > MOUNT_OUT                    # why it matters: it stands out past the camera's own mount


def test_obstacles_keep_a_flush_door_as_deep_as_its_leaf():
    """A door is a solid as deep as its leaf, not its knob: the piece's one bounding box made every
    door a 0.1 m slab (knob-deep), which blocked the frame's edge for cameras beside back doors."""
    plan = stages(LayoutParams(seed=7), *CAM_STAGES)
    obstacles = Obstacles(plan.houses, plan.yards, plan.params)
    door = next(it for h in plan.houses for it in kit_items(h, plan.params.storey_height) if it.piece == "back_door")
    leaf = max(b.x[1] for b in kit_pieces.parts("back_door") if b.part == "door")
    (x, y, z), (fx, fy) = door.position, door.facing
    origin = np.array([x + fx * 1.0, y + fy * 1.0, z + 1.5])                   # 1 m out, level with the glass, mid-door
    t = first_hit(origin, np.array([[-fx, -fy, 0.0]]), obstacles.near(origin - 1.5, origin + 1.5))[0]
    assert abs(t - (1.0 - leaf)) < 1e-6
    assert leaf < kit_pieces.bounds("back_door").x[1]


def test_planned_cameras_report_any_near_field_over_the_limit():
    """Every camera keeps its near field within the limit, measured as the planner does, or is
    reported (every mount tried was blocked: a patio umbrella by the back door), never silently."""
    plan = stages(LayoutParams(seed=7), *CAM_STAGES)
    obstacles = Obstacles(plan.houses, plan.yards, plan.params)
    reported = near_misses(plan.cameras)
    for c in plan.cameras:
        assert c.near_blocked == round(near_blocked(c, obstacles), 4)
        assert c.near_blocked <= NEAR_BLOCK_MAX or any(m.startswith(f"lot {c.lot} {c.name}:") for m in reported)


def test_no_camera_is_blocked_by_its_facade_kit():
    """The Dec 8 known limit: on seed 7, front-door cameras lost up to 42 % of the frame to their
    own coach lantern (scripts/analysis/camera_nearfield.py, which blames each near-field ray on
    what it hits first). Now no camera loses more than the limit to the facade kit, and the
    analysis agrees with the planner's own measure, ray for ray."""
    plan = stages(LayoutParams(seed=7), *CAM_STAGES)
    rows = camera_nearfield.measure(plan.params, plan.cameras)
    assert max(r["kit"] for r in rows) <= NEAR_BLOCK_MAX, max(rows, key=lambda r: r["kit"])
    assert [r["near"] for r in rows] == [c.near_blocked for c in plan.cameras]


def test_coverage_counts_what_a_fence_hides():
    cam = _camera()
    walk = [(Polygon(_square(-1, 2, 1, 10)), 0.0)]
    assert coverage(cam, walk, _Solids()) == 1.0
    fence = _Solids((_square(-3, 5.95, 3, 6.05), 0.0, 1.8))      # a privacy fence across the walk at y 6
    hidden = coverage(cam, walk, fence)
    # Sight lines from 2.6 m over a 1.8 m fence at y 6 reach the ground again at y 6 · 2.6 / 0.8 = 19.5 m:
    # everything from 6 to 10 m is hidden.
    assert abs(hidden - 4 / 8) < 0.07


def test_coverage_only_counts_what_is_in_frame():
    cam = _camera(target=(0.0, 6.0, 0.0))
    side = [(Polygon(_square(-1, -6, 1, -2)), 0.0)]          # behind the camera
    assert coverage(cam, side, _Solids()) == 0.0
    assert not in_frame(cam, np.array([[0.0, -3.0, 0.0]])).any()


def test_a_house_without_a_garage_gets_a_side_yard_camera():
    plan = stages(LayoutParams(seed=7), *CAM_STAGES)
    h = plan.houses[0]
    bare = dataclasses.replace(h, garage=None)
    yard = next(y for y in plan.yards if y.lot == h.lot)
    no_drive = dataclasses.replace(yard, zones=[z for z in yard.zones if z.name != "Drive"])
    pl = [p for p in plan.placements if p.lot == h.lot]
    cams = plan_cameras(pl, [bare], [no_drive], [], plan.params)
    assert sorted(c.name for c in cams) == sorted(("FrontDoor", SIDE_YARD, "Back"))
    side = next(c for c in cams if c.name == SIDE_YARD)
    if any(z.name == "SideYard" for z in yard.zones):
        assert side.guards == ("SideYard",) and side.guarded_area > 0
    assert not any("cameras" in m for m in check_cameras([bare], cams, plan.params))


def test_manifest_lists_each_cameras_lens_guarded_area_and_measurements():
    plan = stages(LayoutParams(seed=7), *CAM_STAGES)
    lot = plan.cameras[0].lot
    m = _cameras([c for c in plan.cameras if c.lot == lot])
    assert set(m) == set(NAMES)
    for c in m.values():
        assert {"position", "target", "focal_length_mm", "aperture_mm", "hfov_deg", "guards", "guarded_area_m2",
                "coverage_pct", "covered", "clear_m", "near_blocked_pct"} <= set(c)
        assert abs(c["hfov_deg"] - 120.0) < 0.05 and 0 <= c["coverage_pct"] <= 100
        s = c["sensor"]
        assert s["preset"] == DEFAULT and s["resolution_px"] == [1920, 1080] and s["sensor_mm"] == c["aperture_mm"]
        assert s["focal_length_mm"] == c["focal_length_mm"] and abs(s["hfov_deg"] - c["hfov_deg"]) < 0.01
        assert s["projection"] == "pinhole" and s["distortion"] is None and s["source"] and "isaac_asset" not in s


def test_sensor_presets_are_real_imagers():
    """Square pixels (sensor size / resolution agree on both axes), a plausible pixel pitch,
    a real lens, and an Isaac library path where the numbers came from Isaac's asset."""
    for key, s in SENSORS.items():
        px, py = (1000 * mm / n for mm, n in zip(s.sensor_mm, s.resolution_px))
        assert abs(px - py) < 0.01 * px and 1.0 < px < 4.0, (key, px, py)
        assert s.focal_length_mm is None or 1.5 < s.focal_length_mm < 8.0, key
        assert s.isaac_asset is None or (key.startswith("isaac_") and s.isaac_asset.startswith("/Isaac/Sensors/")), key
    assert SENSORS[DEFAULT].focal_length_mm is None, "the default stays v1's varifocal 1/2.8in camera"
    assert set(LayoutParams.__dataclass_fields__["camera_sensor"].metadata["choices"]) == set(SENSORS)


@pytest.mark.parametrize("key", [k for k in SENSORS if k != DEFAULT])
def test_every_sensor_preset_plans_valid_cameras(key):
    """A fixed-lens preset: every camera carries its lens and passes the checks; the Field
    Of View setting doesn't change it."""
    plan = stages(LayoutParams(seed=7, camera_sensor=key), "cameras")
    s = SENSORS[key]
    assert check_cameras(plan.houses, plan.cameras, plan.params) == []
    assert {(c.sensor, c.focal_length_mm, c.aperture_mm) for c in plan.cameras} == {(key, s.focal_length_mm, s.sensor_mm)}
    other = stages(LayoutParams(seed=7, camera_sensor=key, camera_fov=110.0), "cameras")
    assert [c.focal_length_mm for c in other.cameras] == [c.focal_length_mm for c in plan.cameras]
    m = _cameras(plan.cameras[:3])
    assert all(v["sensor"]["preset"] == key and v["sensor"].get("isaac_asset") == s.isaac_asset for v in m.values())


def test_cameras_are_deterministic():
    p = LayoutParams(seed=7)
    assert stages(p, "cameras").cameras == fresh_stages(p, "cameras").cameras


def _area(plan, cam):
    h = next(h for h in plan.houses if h.lot == cam.lot)
    pl = next(p for p in plan.placements if p.lot == cam.lot)
    yard = next(y for y in plan.yards if y.lot == cam.lot)
    return guarded_area(cam.name, h, pl, yard)[1]



def test_a_patio_umbrella_hides_the_ground_under_its_canopy():
    """Yard props are obstacles: a sample under the canopy is hidden from a camera above it."""
    plan = stages(LayoutParams(seed=7), *CAM_STAGES)
    yard = next(y for y in plan.yards if any(p.kind == "umbrella_canopy" for p in y.props))
    canopy = next(p for p in yard.props if p.kind == "umbrella_canopy")
    obstacles = Obstacles([], [yard], plan.params)
    x, y = canopy.position
    origin = np.array([x + 1.5, y, 2.6])                 # a camera just past the canopy's edge, above it
    under = np.array([[x - 0.9, y, 0.0]])                # the ground under the canopy's far side
    t = first_hit(origin, under - origin, obstacles.near(under.min(axis=0), origin))[0]
    kind = PROPS["umbrella_canopy"]
    assert kind.base <= (origin + t * (under[0] - origin))[2] <= kind.base + kind.size[2] + 1e-6   # stopped by the canopy


def test_detached_garage_drive_camera_mounts_on_the_corner_farther_from_the_house():
    """From the corner nearer the house, the house hides much of the side drive (Dec 7)."""
    import math
    from shapely.geometry import Point, Polygon
    plan = stages(LayoutParams(seed=7), "cameras")
    H = {h.lot: h for h in plan.houses}
    n = 0
    for c in plan.cameras:
        h = H[c.lot]
        if c.name != "Drive" or h.garage is None or h.garage.kind != "detached":
            continue
        front = sorted(h.garage.footprint, key=lambda q: math.dist(q, h.garage.door.center))[:2]
        body = Polygon(h.footprint)
        near, far = sorted(front, key=lambda q: body.distance(Point(q)))
        assert math.dist(c.position[:2], far) < math.dist(c.position[:2], near), c.lot
        n += 1
    assert n
