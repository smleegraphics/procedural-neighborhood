"""Layout parameters: defaults, validation and a JSON schema an agent can read.

Every tunable lives here with its range and a one-line description. Houdini HDA
parameters and presets map onto these fields by name.
"""
from __future__ import annotations

import dataclasses
import datetime
from dataclasses import dataclass, field
from typing import Any

from .sensors import DEFAULT as SENSOR_DEFAULT, KEYS as SENSOR_KEYS

ROAD_NETWORKS = ("mainline", "postwar", "older")


# Live settings (live.py) and the one layer each rewrites; every other setting is structural.
LIVE_LAYERS = ("environment", "security")


def _p(default, lo=None, hi=None, desc="", choices=None, live=None):
    """A setting: default, range or choices, description, and `live`: the layer it alone rewrites
    (LIVE_LAYERS), so a running Isaac can change it without Houdini; None = structural.
    tests/test_live.py checks every claim by exporting twice."""
    assert live in (None, *LIVE_LAYERS), live
    return field(default=default, metadata={"min": lo, "max": hi, "desc": desc, "choices": choices, "live": live})


@dataclass(frozen=True)
class LayoutParams:
    seed: int = _p(1, 0, 2**31 - 1, "Master seed. Same seed and settings give the same layout")
    map_width: float = _p(600.0, 400.0, 900.0, "Map size east-west, metres")
    map_depth: float = _p(420.0, 300.0, 700.0, "Map size north-south, metres (arterial on the south edge)")
    road_network: str = _p("mainline", desc="Street pattern mix: mainline (mixed), postwar (cul-de-sacs, loops), older (grids, estates)",
                           choices=ROAD_NETWORKS)
    home_density: float = _p(1.0, 0.5, 1.6, "Scales lot frontage: higher means narrower lots and more homes")
    green_blocks_max: int = _p(1, 0, 4, "Most superblocks that may be green (park or woods, no houses)")
    arterial_width: float = _p(14.0, 10.0, 18.0, "Arterial road width, curb to curb, metres")
    collector_width: float = _p(11.0, 8.0, 14.0, "Collector road width, metres")
    local_width: float = _p(8.0, 6.0, 10.0, "Local street width, metres")
    verge: float = _p(3.5, 1.0, 8.0, "Curb, grass strip and sidewalk between road edge and lot line, metres")
    bulb_radius: float = _p(13.0, 10.0, 18.0, "Cul-de-sac turnaround radius, metres")
    exit_turnaround: float = _p(40.0, 20.0, 360.0, "How far past the map edge each road running off the map ends in its turning circle, metres (centre). Through traffic turns round there, so farther means longer laps (fewer cars fit an exit into the loop); full ring trees round it hide it")
    lot_frontage_min: float = _p(24.0, 12.0, 60.0, "Narrowest lot frontage at density 1, metres")
    lot_frontage_max: float = _p(36.0, 15.0, 80.0, "Widest lot frontage at density 1, metres")
    lot_depth_min: float = _p(38.0, 20.0, 90.0, "Shallowest lot depth, metres")
    lot_depth_max: float = _p(55.0, 25.0, 120.0, "Deepest lot depth, metres")
    min_lot_area: float = _p(450.0, 150.0, 3000.0, "Lots smaller than this after clipping are dropped, m²")
    flag_lot_share: float = _p(1.0, 0.0, 1.0, "Share of the block-interior parts that could be flag lots which become one (0 none, 1 all); the rest stays open interior land")
    # House Placement. Starting values, not yet calibrated to Bryn Mawr (docs/PLAN.md §8, Saturday).
    setback_min: float = _p(8.0, 3.0, 30.0, "Smallest front setback, lot line to house front, metres")
    setback_max: float = _p(14.0, 3.0, 40.0, "Largest front setback, metres. Each side of a street picks one value")
    setback_jitter: float = _p(0.75, 0.0, 3.0, "Per-house variation around its street side's setback, ± metres")
    side_yard: float = _p(3.0, 1.0, 10.0, "Least clearance between a house and its side and rear lot lines, metres")
    rear_yard: float = _p(9.0, 1.0, 30.0, "Least clearance behind the house, metres")
    house_width_min: float = _p(11.0, 6.0, 30.0, "Narrowest house (along the street), metres")
    house_width_max: float = _p(17.0, 6.0, 40.0, "Widest house, metres")
    house_depth_min: float = _p(9.0, 6.0, 25.0, "Shallowest house, metres")
    house_depth_max: float = _p(13.0, 6.0, 30.0, "Deepest house, metres")
    drive_width: float = _p(3.5, 2.5, 6.0, "Driveway width, metres")
    # Style mix: relative weights (any scale; equal weights = each style equally likely).
    style_weight_stone_colonial: float = _p(1.0, 0.0, 10.0, "Relative weight of stone colonials in the house-style mix")
    style_weight_tudor_revival: float = _p(1.0, 0.0, 10.0, "Relative weight of Tudor revivals")
    style_weight_clapboard_colonial: float = _p(1.0, 0.0, 10.0, "Relative weight of clapboard colonials")
    style_weight_stone_ranch: float = _p(1.0, 0.0, 10.0, "Relative weight of stone ranches")

    # Yard Layout v1 (docs/PLAN.md §4.3). Street decisions are drawn once per road.
    sidewalk_share: float = _p(0.35, 0.0, 1.0, "How common sidewalks are: 0 none, 1 every street; older and bigger streets get them first")
    stone_wall_share: float = _p(0.1, 0.0, 1.0, "Share of streets whose lots all have a low stone frontage wall")
    one_sided_sidewalk_share: float = _p(0.3, 0.0, 1.0, "Of local streets with a sidewalk, the share with it on one side only")
    curbless_share: float = _p(0.35, 0.0, 1.0, "How common curbless lanes are (asphalt meets the lawn); loops and cul-de-sacs first, never main roads")
    patio_share: float = _p(0.75, 0.0, 1.0, "Share of houses that want a back patio (with table, chairs and a grill)")
    pool_share: float = _p(0.2, 0.0, 1.0, "Share of houses that want a pool (Bryn Mawr: ~20%); lots without room skip it")
    drive_lamp_share: float = _p(0.25, 0.0, 1.0, "Share of houses with a lantern post beside the drive")
    hoop_share: float = _p(0.1, 0.0, 1.0, "Share of houses with a basketball hoop beside the drive")
    shed_share: float = _p(0.3, 0.0, 1.0, "Share of houses that want a garden shed in a back corner; only back lawns of 120 m² or more get one")
    play_set_share: float = _p(0.2, 0.0, 1.0, "Share of houses that want a wooden play set; only back lawns with room for it and its clearances get one")
    ground_shading: str = _p("minimal", desc="Ground MaterialX graph: minimal (nodes verified in Isaac; one sample per layer) or full (adds rotated anti-repeat samples and per-layer tiling; verified in Isaac 6.0: ~+4% frame time, ~+170 s one-time shader compile)",
                             choices=("minimal", "full"))
    ground_normals: int = _p(1, 0, 1, "Ground relief: 1 = the ground's MaterialX graphs read their NormalGL maps (lawns, paving, roads); 0 = flat (colour and roughness only). Compiles in Isaac; real-scene check pending (docs/ISAAC_NORMALS_CHECK.md)")
    night_pools: int = _p(1, 0, 1, "Night light pools on the ground: 1 = lawns, drives, walks and verges show the baked pools of streetlights, porch lights and lit windows after dark; 0 = off (no pool maps, no emission in the ground graphs)")
    grass_creep: float = _p(0.08, 0.0, 0.1, "Metres a lawn's blades reach over a drive, walk or patio edge at most (0 = ruler-straight edges). Capped at 0.1 so a 1.2 m walk keeps 1.0 m clear, over the ADA's 36 in")
    max_paved_share: float = _p(0.35, 0.1, 1.0, "Most of a lot that house and paving may cover; over it the pool, then the patio, are dropped. Starting value: Lower Merion's per-district limits not yet looked up")

    # Houses (v0: one box with a hip roof per house).
    storey_height: float = _p(3.0, 2.4, 4.0, "Floor-to-floor height of one storey, metres")
    house_tone: float = _p(0.0, -1.0, 1.0, "Wall and roof finishes: -1 favours each style's darkest, 0 as designed, 1 its lightest (4x likelier than the other end at ±1)")

    # Trees (v0: cones and spheres placed into zones).
    street_tree_share: float = _p(0.6, 0.0, 1.0, "Share of street-tree spots along the verges that get a tree")
    yard_trees_max: int = _p(2, 0, 4, "Most trees in one front or back lawn")
    woods_spacing: float = _p(7.0, 4.0, 20.0, "Typical distance between trees in woods, metres")
    parkland_spacing: float = _p(18.0, 8.0, 40.0, "Typical distance between trees on open land too narrow for woods, metres")
    back_woods_depth: float = _p(25.0, 10.0, 80.0, "Back lawn farther than this behind the house grows woods, metres")

    # Cars and people (v0: static; every agent sits on a closed route that fits the loop).
    loop_seconds: float = _p(120.0, 20.0, 300.0, "Length of the seamless animation loop, seconds (any 60 s window is a clip; the shortest real route through a map exit takes ~2 min)")
    cars_home_share: float = _p(0.7, 0.0, 1.0, "Share of household cars parked at home")
    moving_cars: int = _p(10, 0, 60, "Cars driving on the roads")
    walkers: int = _p(16, 0, 80, "People walking out from their door and back")
    sample_hz: float = _p(10.0, 2.0, 60.0, "Motion keys per second over the loop (loop_seconds x sample_hz must be whole)")
    car_speed_scale: float = _p(1.0, 0.5, 1.3, "Drivers' desired speed as a share of the posted limit (local 25, collector 30, arterial 35 mph)")
    walk_speed: float = _p(1.4, 1.0, 1.8, "Typical walking pace, m/s (each walker within +-15 %)")
    car_mix_sedan: float = _p(0.30, 0.0, 1.0, "Weight of mid-size sedans in the car mix")
    car_mix_hatchback: float = _p(0.10, 0.0, 1.0, "Weight of compact hatchbacks")
    car_mix_suv: float = _p(0.25, 0.0, 1.0, "Weight of compact SUVs")
    car_mix_suv_large: float = _p(0.15, 0.0, 1.0, "Weight of mid-size 3-row SUVs")
    car_mix_minivan: float = _p(0.10, 0.0, 1.0, "Weight of minivans")
    car_mix_pickup: float = _p(0.10, 0.0, 1.0, "Weight of full-size pickups")
    car_paint_neutral_share: float = _p(0.78, 0.0, 1.0, "Share of cars in white, black, grey or silver (US paint surveys: ~75-80 %)")
    kerb_parking_share: float = _p(0.4, 0.0, 1.0, "Share of streets wide enough for it that allow parking along one kerb")
    kerb_parked_share: float = _p(0.35, 0.0, 1.0, "Share of legal kerb spaces with a car in them")
    agent_physics: int = _p(1, 0, 1, "1: cars and people get a kinematic rigid body and a mass (colliders are always on). "
                                     "Kinematic bodies on time-sampled transforms are pending the Isaac probe")
    people_skinned: int = _p(1, 0, 1, "1: people walk and idle (UsdSkel skinned avatars, feet in step with their speed). "
                                      "0: each person a still, posed mesh (instanced; for a renderer without UsdSkel)")

    # Surroundings (v0: ground to the horizon, roads running on, ring trees and houses, a tree line, hills, haze).
    hill_height: float = _p(40.0, 0.0, 150.0, "Height of the low hills in the far ring, metres")
    haze_distance: float = _p(6000.0, 1000.0, 30000.0, "Distance at which far colours are ~63% of the way to the sky colour, metres")
    ring_tree_cover: float = _p(0.55, 0.0, 1.0, "Share of tree spots filled in the ring around the map (the tree line is always solid)")
    surroundings_near: float = _p(400.0, 40.0, 400.0, "Ring trees are full tree models up to this far past the map edge, metres; low-detail proxies behind")

    # Security cameras (v0: three per house: front door, driveway corner, back).
    camera_height: float = _p(2.6, 2.2, 3.0, "Camera mount height, metres (kept 0.2 m under the eaves on low houses)", live="security")
    camera_sensor: str = _p(SENSOR_DEFAULT, desc="Camera sensor preset: a real imager and lens (sensors.py). "
                            "The default is varifocal (Field Of View sets its lens); the others have fixed lenses",
                            choices=SENSOR_KEYS, live="security")
    camera_fov: float = _p(120.0, 110.0, 130.0, "Camera horizontal field of view, degrees (varifocal sensor presets only)",
                            live="security")
    camera_night_mode: int = _p(1, 0, 1, "Night mode: 1 = after dusk the security cameras expose like a real auto-exposing "
                                "camera (brighter than the scene's night-photo exposure; the other cameras keep it); 0 = off")

    # Environment (v1: sun from the date and local clock time, physical sky, cloud cover).
    month: int = _p(10, 1, 12, "Month of the year (Bryn Mawr, PA)", live="environment")
    day: int = _p(15, 1, 31, "Day of the month", live="environment")
    hour: float = _p(15.0, 0.0, 24.0, "Local clock time in Bryn Mawr (daylight saving applies), hours: 15.5 = 3:30 pm",
                      live="environment")
    cloud_cover: float = _p(0.0, 0.0, 1.0, "Cloud cover, 0 clear … 1 overcast: dims the sun, greys the sky, softens shadows",
                             live="environment")
    night_lights: float = _p(1.0, 0.0, 1.0, "After dark: how bright the town's lights are (lit windows, porch lights, streetlights and their pools), 0 none … 1 full. By day it changes nothing",
                          live="environment")

    def __post_init__(self):
        errors = []
        for f in dataclasses.fields(self):
            v, m = getattr(self, f.name), f.metadata
            if m["choices"] and v not in m["choices"]:
                errors.append(f"{f.name}={v!r} not in {m['choices']}")
            if m["min"] is not None and not (m["min"] <= v <= m["max"]):
                errors.append(f"{f.name}={v!r} outside [{m['min']}, {m['max']}]")
        if self.lot_frontage_min > self.lot_frontage_max:
            errors.append("lot_frontage_min > lot_frontage_max")
        if self.lot_depth_min > self.lot_depth_max:
            errors.append("lot_depth_min > lot_depth_max")
        for lo, hi in (("setback_min", "setback_max"), ("house_width_min", "house_width_max"),
                       ("house_depth_min", "house_depth_max")):
            if getattr(self, lo) > getattr(self, hi):
                errors.append(f"{lo} > {hi}")
        if abs(self.loop_seconds * self.sample_hz - round(self.loop_seconds * self.sample_hz)) > 1e-6:
            errors.append(f"loop_seconds x sample_hz = {self.loop_seconds * self.sample_hz} isn't whole")
        if all(getattr(self, f.name) <= 0 for f in dataclasses.fields(self) if f.name.startswith("car_mix_")):
            errors.append("every car_mix_* weight is zero")
        if all(getattr(self, f.name) <= 0 for f in dataclasses.fields(self) if f.name.startswith("style_weight_")):
            errors.append("every style_weight_* is zero")
        try:
            datetime.date(2026, self.month, self.day)
        except ValueError:
            errors.append(f"month={self.month}, day={self.day} isn't a date")
        if errors:
            raise ValueError("Invalid layout parameters: " + "; ".join(errors))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LayoutParams":
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"Unknown layout parameters: {unknown}")
        return cls(**d)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def replace(self, **changes) -> "LayoutParams":
        return dataclasses.replace(self, **changes)


# The live settings by the layer they rewrite (live.py); the rest are structural.
LIVE: dict[str, tuple[str, ...]] = {layer: tuple(f.name for f in dataclasses.fields(LayoutParams)
                                                 if f.metadata["live"] == layer) for layer in LIVE_LAYERS}


def schema() -> dict[str, Any]:
    """JSON schema of LayoutParams, so an agent can discover what it may change."""
    props = {}
    for f in dataclasses.fields(LayoutParams):
        m = f.metadata
        t = {int: "integer", float: "number", str: "string"}[type(f.default)]
        p: dict[str, Any] = {"type": t, "default": f.default, "description": m["desc"]}
        if m["choices"]:
            p["enum"] = list(m["choices"])
        if m["min"] is not None:
            p["minimum"], p["maximum"] = m["min"], m["max"]
        # live: a running Isaac can change it (it rewrites only this layer); structural: regenerate
        p["x-change"] = f"live:{m['live']}" if m["live"] else "structural"
        props[f.name] = p
    return {"title": "LayoutParams", "type": "object", "properties": props, "additionalProperties": False}
