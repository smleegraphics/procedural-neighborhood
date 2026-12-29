"""Scene description: USD prim paths and the manifest, from the plan alone.

Houdini writes the geometry; this module decides what everything is called and what
the manifest says, so the names in the USD and in manifest.json come from one place.
"""
from __future__ import annotations

import dataclasses
import json

from . import __version__, realism, sensors
from .cameras import COVERAGE_MIN, Camera
from .houses import House
from .placement import Placement
from .curbs import gutter_areas
from .grade import surface_z
from .plan import Plan, stage_result
from .streets import curb_returns, road_markings
from .surroundings import near_trees
from .yards import PROPS, Yard

ROOT = "/World"
SCENE_FILE = "scene.usda"
MANIFEST_FILE = "manifest.json"
# Layer files, one per concern (docs/PLAN.md §5.1). Only layers whose stage exists are written.
# The extension picks the format: binary .usdc for layers of meshes, points, transforms or time
# samples (smaller, faster to write and to open); text .usda only for glue and tiny layers
# (scene.usda, the lights). Never .usdnc (Houdini Indie). nbhd::usd_export's save paths read
# these names (scripts/edits/export_layer_formats.py), so this is the one place they're set.
LAYERS = {"layout": "layout.usdc", "homes": "homes.usdc", "dressing": "dressing.usdc",
          "security": "security.usdc", "environment": "environment.usda", "vegetation": "vegetation.usdc",
          "traffic": "traffic.usdc", "pedestrians": "pedestrians.usdc", "surroundings": "surroundings.usdc"}


def road_name(road_id: int) -> str:
    return f"Roads/Road_{road_id:03d}"


def culdesac_name(index: int) -> str:
    return f"Roads/CulDeSac_{index:02d}"


def curb_return_name(index: int) -> str:
    """A rounded corner where a street meets another road, or two road ends meet (streets.curb_returns)."""
    return f"Roads/Return_{index:02d}"


def marking_name(road_id: int, kind: str) -> str:
    """Paint on one road (streets.road_markings): Roads/Markings/Road_007_Centre, Road_007_StopBar."""
    return f"Roads/Markings/Road_{road_id:03d}_{''.join(w.capitalize() for w in kind.split('_'))}"


def lot_name(lot_id: int) -> str:
    return f"Lots/Lot_{lot_id:04d}"


def lot_ground_name(lot_id: int) -> str:
    """The lot's ground: an Xform holding one mesh per yard zone (Yard Layout)."""
    return f"{lot_name(lot_id)}/Ground"


def zone_name(lot_id: int, zone: str) -> str:
    return f"{lot_ground_name(lot_id)}/{zone}"


def garden_name(lot_id: int, thing: str) -> str:
    """The lot's planting (plant_usd): Plants (instancer), WindowBoxes."""
    return f"{lot_name(lot_id)}/Garden/{thing}"


def dressing_name(lot_id: int, thing: str) -> str:
    """Something built on the lot's yard: Frontage, BackBoundary (walls, fences, hedges), Mailbox."""
    return f"{lot_name(lot_id)}/Dressing/{thing}"


def house_name(lot_id: int) -> str:
    """The lot's house: an Xform holding the Walls and Roof meshes (v0)."""
    return f"{lot_name(lot_id)}/House"


def kit_item_name(lot_id: int, piece: str, index: int) -> str:
    """One window, shutter or door of the lot's house: an instance of the kit piece's prototype
    (house_facades). index counts the house's kit items in order."""
    return f"{house_name(lot_id)}/Kit/{piece}_{index:03d}"


def terrain_name(piece: str) -> str:
    """A ground piece no road or lot owns: Terrain/Verge/Road_007/Curb, Terrain/OpenSpace/Block_003."""
    return f"Terrain/{piece}"


def camera_name(lot_id: int, camera: str) -> str:
    """One of the lot's security cameras: FrontDoor, Drive or Back (UsdGeom.Camera)."""
    return f"{lot_name(lot_id)}/Cameras/{camera}"


SURROUNDINGS = "Surroundings"   # Ground (the map's lawn material), FarGround, TreeLine (meshes), Trees, DeepTrees and Houses (PointInstancers), Looks; road extensions: Roads/Extensions
HAZED = "Surroundings/Looks/Hazed"   # surroundings' haze material; environment.usda sets its inputs:haze_color
TREES = "Vegetation/Trees"  # Scope: one instanceable reference per tree (Tree_0000, ...) to a library model
def car_name(index: int) -> str:
    """A car on the roads (Traffic v0: stopped in its lane; v1: driving)."""
    return f"Traffic/Car_{index:03d}"


def parked_car_name(lot_id: int, index: int) -> str:
    """A household car parked on its lot's driveway, 0 nearest the garage."""
    return f"{lot_name(lot_id)}/ParkedCars/Car_{index}"


def kerb_car_name(road_id: int, index: int) -> str:
    """A car parked at the kerb: the index-th legal space along its road."""
    return f"Traffic/Kerbside/Road_{road_id:03d}_Car_{index:02d}"


def person_name(index: int) -> str:
    return f"Pedestrians/Person_{index:03d}"


SUN = "Environment/Sun"     # UsdLux DistantLight; absent when the sun is below the horizon
MOON = "Environment/Moon"   # UsdLux DistantLight; only while the moon is up (sun below the horizon)
SKY = "Environment/Sky"     # UsdLux DomeLight, its image at SKY_TEXTURE
SKY_TEXTURE = "assets/environment/sky.exr"   # scene path (scene_assets) of the dome's lat-long image
MATTE = "Looks/Matte"       # UsdShade Material bound to /World: every surface uses it (layout layer)


def prim_path(name: str) -> str:
    """Names above are relative to the root prim."""
    return f"{ROOT}/{name}"


def manifest(plan: Plan) -> dict:
    """What was generated: settings, files, counts and one entry per lot.

    Deterministic: built from the plan only (no times, hosts or absolute paths), so the
    same settings always give byte-identical JSON.
    """
    params, net, lots, placements = plan.params, plan.net, plan.lots, plan.placements
    houses = {h.lot: h for h in plan.houses}
    households = {h.lot: {"cars": h.cars, "people": h.people, "cars_home": h.cars_home,
                          "parked": [prim_path(a.name) for a in plan.agents if a.state == "parked" and a.owner == h.lot]}
                  for h in plan.households}
    from .prop_models import library as props_library
    from .plant_models import library as plant_library
    from .plant_beds import crowns_by_lot, garden
    props_lib = props_library()
    plant_lib = plant_library()
    lot_crowns = crowns_by_lot(plan.trees, lots)
    gardens = {y.lot: garden(params.seed, y, houses.get(y.lot), params.storey_height, plant_lib,
                             lot.polygon, lot_crowns.get(y.lot, ()))
               for lot, y in zip(lots, plan.yards) if y.program}
    cameras: dict[int, list[Camera]] = {}
    for c in plan.cameras:
        cameras.setdefault(c.lot, []).append(c)
    return {
        "generator": {"name": "neighborhood-generator", "version": __version__},
        "params": params.to_dict(),
        "files": {"scene": SCENE_FILE, "layers": sorted(LAYERS.values())},
        "up_axis": "Z",
        "meters_per_unit": 1.0,
        "counts": {
            "roads": len(net.roads),
            "culdesacs": len(net.bulbs),
            "curb_returns": len(curb_returns(net)),
            "markings": len(road_markings(net)),
            "blocks": len(net.blocks),
            "lots": len(lots),
            "estate_lots": sum(lot.kind == "estate" for lot in lots),
            "flag_lots": sum(lot.kind == "flag" for lot in lots),
            "culdesac_lots": sum(lot.kind == "culdesac" for lot in lots),
            "houses": len(plan.houses),
            "zones": sum(len(y.zones) for y in plan.yards),
            "cameras": len(plan.cameras),
            "terrain_pieces": len(plan.ground),
            "boundaries": sum(len(y.boundaries) for y in plan.yards),
            "mailboxes": sum(PROPS[p.kind].label == "mailbox" for y in plan.yards for p in y.props),
            "patios": sum(z.name == "Patio" for y in plan.yards for z in y.zones),
            "pools": sum(z.name == "Pool" for y in plan.yards for z in y.zones),
            "streets_with_sidewalks": sum(e.sidewalk for e in plan.edges),
            "trees": len(plan.trees),
            "parked_cars": sum(a.state == "parked" for a in plan.agents),
            "driving_cars": sum(a.state == "driving" for a in plan.agents),
            "walkers": sum(a.kind == "person" for a in plan.agents),
            "ring_trees": len(plan.surroundings.trees),
            "ring_trees_near": len(near_trees(plan.surroundings)),
            "ring_houses": len(plan.surroundings.houses),
            "road_extensions": len(plan.surroundings.roads),
        },
        "surroundings": _surroundings(plan),
        "traffic": _traffic(plan),
        **({"vegetation": _vegetation(plan)} if plan.trees else {}),
        "environment": _environment(plan),
        "map": {"width_m": net.width, "depth_m": net.depth},
        "terrain": {**{p.name: {"prim": prim_path(terrain_name(p.name)), "kind": p.kind, "area_m2": round(p.area, 2)}
                       for p in plan.ground},
                    **{name: {"prim": prim_path(terrain_name(name)), "kind": "concrete", "area_m2": round(a, 2)}   # gutters: runs only
                       for name, a in sorted(gutter_areas(stage_result(plan.params, "curbs")).items())}},
        "blocks": [{"id": b.id, "pattern": b.pattern} for b in net.blocks],
        # How this layout compares with real Bryn Mawr (realism.BRYN_MAWR has the real figures).
        "realism": realism.measure(net, plan.lots, plan.placements, plan.params.verge),
        "streets": [{"road": e.road, "kind": e.kind, "sidewalk": e.sidewalk_side, "curb": e.curb,
                     "stone_wall": e.stone_wall}
                    for e in plan.edges],
        "lots": [
            {
                "id": lot.id,
                "prim": prim_path(lot_name(lot.id)),
                "kind": lot.kind,
                "block": lot.block,
                "road": lot.road,
                "area_m2": round(lot.area, 2),
                "frontage_m": round(lot.frontage, 2),
                "house": _house(pl, houses.get(lot.id)),
                "ground": _ground(yard),
                **({"yard": _yard(yard, params.seed, props_lib)} if yard.program or yard.boundaries or yard.props else {}),
                **({"garden": _garden(lot.id, gardens[lot.id])}
                   if lot.id in gardens and (gardens[lot.id].plants or gardens[lot.id].boxes) else {}),
                **({"cameras": _cameras(cameras[lot.id])} if lot.id in cameras else {}),
                **({"household": households[lot.id]} if lot.id in households else {}),
            }
            for lot, pl, yard in zip(lots, placements, plan.yards)
        ],
    }


def _traffic(plan: Plan) -> dict:
    """Every agent: where it is at time 0, its car class, and for movers the closed route it
    follows and how many motion keys it has (time k / sample_hz; see docs/PLAN.md §4.5)."""
    # Each agent stands on the ground under it at time 0: grade.surface_z, as agents_usd authors it.
    zs = surface_z(stage_result(plan.params, "grade"), [a.position[0] for a in plan.agents],
                   [a.position[1] for a in plan.agents]) if plan.agents else []
    z_of = {id(a): round(float(z), 3) for a, z in zip(plan.agents, zs)}

    def entry(a):
        e = {"kind": a.kind, "state": a.state, "owner": a.owner,
             "position": [a.position[0], a.position[1], z_of[id(a)]],
             "heading_deg": a.heading}
        if a.car_class:
            e["car_class"] = a.car_class
        if a.motion is not None:
            e["keys"] = len(a.motion.x)
        if a.route is not None:
            rt = a.route
            e["route"] = {"kind": rt.kind, "edges": len(rt.edges), "length_m": rt.length, "lap_s": rt.lap_s,
                          "speed_mps": rt.speed, "wait_s": rt.wait_s, "distance_m": a.distance}
        return e
    m = plan.mobility
    return {"loop_seconds": plan.params.loop_seconds, "sample_hz": plan.params.sample_hz,
            "agents": {prim_path(a.name): entry(a) for a in plan.agents},
            # Turns no car class can drive on the pavement: no car takes them (mobility.DroppedTurn).
            "dropped_turns": [{"node": d.node, "position": list(m.nodes[d.node].position),
                               "from_lane": d.from_lane, "to_lane": d.to_lane, "reason": d.reason}
                              for d in m.dropped_turns]}


def _surroundings(plan: Plan) -> dict:
    """The rings past the map edge (docs/PLAN.md §4.4): distances and what's in them."""
    from .surroundings import FAR, TREE_LINE
    from .usd_looks import mtlx_material_path
    s = plan.surroundings
    return {"prim": prim_path(SURROUNDINGS), "tree_line_m": TREE_LINE, "far_m": FAR,
            "near_trees_m": s.near, "haze_material": prim_path(HAZED),
            "ground_material": mtlx_material_path(s.ground_look.variant),     # the map's lawn, defined in its layers
            "map_half_size_m": list(s.half_size),
            "tree_line_min_height_m": round(min(s.band_tops), 3),
            "roads": sorted(prim_path(f"Roads/{r.name}") for r in s.roads)}     # extensions: with the map's roads


def _vegetation(plan: Plan) -> dict:
    """The trees: how many use each library model (file stem, e.g. Oak_v3), and of each shape
    and kind (street, yard, woods, parkland)."""
    from .tree_library import file_name

    def tally(key):
        out = {}
        for t in plan.trees:
            out[key(t)] = out.get(key(t), 0) + 1
        return dict(sorted(out.items()))
    return {"trees": prim_path(TREES), "by_model": tally(lambda t: file_name(t.species, t.variant).rsplit(".", 1)[0]),
            "by_shape": tally(lambda t: t.shape), "by_kind": tally(lambda t: t.kind)}


def _house(pl: Placement, house: House | None) -> dict:
    """The lot's house: placement and size; no_house_reason instead when nothing fits."""
    if house is None:
        return {"no_house_reason": pl.reason}
    return {"prim": prim_path(house_name(pl.lot)), "style": pl.style, "garage_side": pl.garage_side,
            "setback_m": round(pl.setback, 2), "width_m": round(pl.width, 2), "depth_m": round(pl.depth, 2),
            "storeys": house.storeys, "height_m": round(house.height, 2),
            "parts": [p.kind for p in house.parts],
            "doors": {"front": _xy(house.front_door.center), "back": _xy(house.back_door.center)},
            **({"garage": {"kind": house.garage.kind, "door": _xy(house.garage.door.center)}}
               if house.garage else {})}


def _xy(p) -> list[float]:
    return [round(p[0], 3), round(p[1], 3)]


def _ground(yard: Yard) -> dict:
    """The lot's yard zones: prim, surface kind and area (an estate drive's area includes
    the stretch outside the lot)."""
    return {z.name: {"prim": prim_path(zone_name(yard.lot, z.name)), "kind": z.kind, "area_m2": round(z.area, 2)}
            for z in yard.zones}


def _yard(yard: Yard, seed: int, props_lib) -> dict:
    """The lot's yard program (what was chosen) and what was built from it. A prop a real model
    replaces (prop_models) names its model and spans the model's fitted height. A houseless lot
    has no program but may still have dressing (a walled street's wall runs on across it), so
    program and dropped are listed only with a program, dressing always."""
    from .yards import BOUNDARIES, PROPS
    from .prop_models import fitted_height, pick
    from shapely.geometry import LineString

    def prop(p):
        k = PROPS[p.kind]
        m = pick(seed, yard.lot, p.kind, props_lib)
        return {"prim": prim_path(dressing_name(yard.lot, p.name)), "kind": p.kind, "label": k.label,
                "height_m": round(k.base + (fitted_height(m, p.kind) if m else k.size[2]), 3),
                "base_m": k.base, "position": _xy(p.position), **({"model": m.name} if m else {})}
    return {**({"program": dataclasses.asdict(yard.program), "dropped": list(yard.dropped)} if yard.program else {}),
            "dressing": {**{b.name: {"prim": prim_path(dressing_name(yard.lot, b.name)), "kind": b.kind,
                                     "label": BOUNDARIES[b.kind].label, "height_m": BOUNDARIES[b.kind].height,
                                     "length_m": round(sum(LineString(l).length for l in b.lines), 2)}
                             for b in yard.boundaries},
                         **{p.name: prop(p) for p in yard.props}}}


def _garden(lot_id: int, g) -> dict:
    """The lot's planting: how many plants of each kind (beds and window boxes), and boxes."""
    kinds: dict[str, int] = {}
    for q in g.plants:
        kinds[q.variant.kind] = kinds.get(q.variant.kind, 0) + 1
    return {"prim": prim_path(garden_name(lot_id, "")).rstrip("/"), "plants": len(g.plants),
            "kinds": dict(sorted(kinds.items())), "window_boxes": len(g.boxes)}


def _cameras(cams: list[Camera]) -> dict:
    """The lot's cameras: where each is, what it aims at, its lens (millimetres), what it guards
    and how much of it it sees, how far its view is clear and how much of it is blocked near the
    lens (cameras.py), and its sensor preset
    (sensors.py: imager, resolution, source)."""
    return {c.name: _camera(c) for c in cams}


def _camera(c: Camera) -> dict:
    lens = sensors.manifest(sensors.sensor(c.sensor), c.focal_length_mm)
    return {"prim": prim_path(camera_name(c.lot, c.name)), "position": list(c.position),
            "target": list(c.target), "focal_length_mm": c.focal_length_mm,
            "aperture_mm": list(c.aperture_mm),
            "hfov_deg": lens["hfov_deg"],   # through the lens model (a fisheye's real field, not its pinhole stand-in)
            "guards": list(c.guards), "guarded_area_m2": c.guarded_area,
            "coverage_pct": round(100 * c.coverage, 1), "tree_loss_pct": round(100 * c.tree_loss, 1),
            "covered": c.coverage >= COVERAGE_MIN,
            "clear_m": c.clear, "near_blocked_pct": round(100 * c.near_blocked, 1), "sensor": lens}


def _environment(plan: Plan) -> dict:
    env = plan.environment
    out = {"local_time": env.local_time, "sun_azimuth_deg": env.sun_azimuth_deg,
           "sun_elevation_deg": env.sun_elevation_deg, "sky": prim_path(SKY),
           "sky_intensity_nits": env.sky_intensity, "sky_texture": SKY_TEXTURE,
           "cloud_cover": env.cloud_cover, "haze_material": prim_path(HAZED), "haze_color": list(env.haze_color),
           "exposure_ev100": round(env.exposure_ev100, 3)}
    if env.sun_rotate_xyz_deg is not None:
        out["sun"] = prim_path(SUN)
        out["sun_intensity_lux"] = env.sun_intensity
        out["sun_angle_deg"] = env.sun_angle_deg
    if env.moon_rotate_xyz_deg is not None:
        out["moon"] = prim_path(MOON)
        out["moon_intensity_lux"] = env.moon_intensity
        out["moon_elevation_deg"] = env.moon_elevation_deg
        out["moon_azimuth_deg"] = round((env.sun_azimuth_deg + 180.0) % 360.0, 4)
    from .night import night_inputs
    out["night_lights"] = env.night_lights
    out["night_inputs"] = night_inputs(env, plan.params.hour)
    out["sky_display"] = list(env.sky_display)
    stops = env.camera_night_stops(sensors.sensor(plan.params.camera_sensor).min_lux)
    if plan.params.camera_night_mode and stops > 0:     # the cameras' night mode (night_usd)
        out["camera_night_stops"] = stops
    return out


def manifest_json(plan: Plan, stepped_drives: list[str] | None = None) -> str:
    """`stepped_drives`: drive meshes the written USD tilts (usd_checks.stepped_drives), counted
    as a warning; measured on the USD, so the export passes them in."""
    out = manifest(plan)
    if stepped_drives is not None:
        out["stepped_drives"] = sorted(stepped_drives)
    return json.dumps(out, indent=2, sort_keys=True) + "\n"
