"""Scene naming, the manifest, and the USD checks (plain pxr, no Houdini).

The checks are proven against small hand-built scenes: one valid, and one per planted fault.
"""
import dataclasses
import functools
import json
import os
import shutil

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

from neighborhood.params import LayoutParams
from neighborhood.usd_looks import dress_ground, mtlx_material_path
from neighborhood.plan import build_plan, make_plan
from neighborhood.surroundings import near_trees
from neighborhood.scene import (LAYERS, MANIFEST_FILE, MATTE, SCENE_FILE, HAZED, SKY_TEXTURE, SURROUNDINGS, house_name, lot_ground_name,
                                manifest, manifest_json, prim_path)
from neighborhood.cameras import look_at
from neighborhood.sensors import DEFAULT, SENSORS
from neighborhood.agents_usd import author_car, author_car_prototypes, author_person, author_person_prototype
from neighborhood.scene_assets import copy_assets, localize_layers, recorded_assets
from neighborhood.mesh_faces import split_folder
from neighborhood.traffic import Agent
from neighborhood.usd_author import (CAR_PROTOTYPE, PERSON_PROTOTYPE, author_camera,
                                     author_isaac_render_settings, author_matte, author_road_extensions, author_surroundings,
                                     author_tree_refs, bind_matte, author_isaac_light_rules, author_sky_texture, author_haze_color)
from neighborhood.trees import SHAPES
from neighborhood.usd_checks import check_scene, ground_cover_prims
from neighborhood.exr import encode_rgb
from neighborhood.scene_assets import asset_ref
from neighborhood.house_looks import SURFACE_PRIMVAR, dress_house_materials, dress_house_shells
from neighborhood.house_materials import Finish, Look

PAINT = Finish("", (0.6, 0.6, 0.6))

FOCAL, APERTURE = SENSORS[DEFAULT].focal_length(120.0), SENSORS[DEFAULT].sensor_mm
SQUARE_UP = [(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)]   # counter-clockwise seen from +Z


def plan(seed=7, **kw):
    return make_plan(LayoutParams(seed=seed, **kw))


# --- manifest -------------------------------------------------------------------

def test_manifest_is_deterministic_and_has_no_machine_details():
    a, b = manifest_json(plan(7)), manifest_json(build_plan(LayoutParams(seed=7)))
    assert a == b
    assert "/Users" not in a and "time" not in json.loads(a)


def test_manifest_counts_and_lot_prims_match_the_plan():
    pl = plan(4, road_network="postwar")
    net, lots = pl.net, pl.lots
    m = manifest(pl)
    assert m["counts"]["lots"] == len(lots) == len(m["lots"])
    assert m["counts"]["culdesacs"] == len(net.bulbs) > 0
    assert m["lots"][0]["prim"] == prim_path(f"Lots/Lot_{lots[0].id:04d}")
    assert lot_ground_name(lots[0].id).startswith("Lots/")
    assert m["counts"]["houses"] == len(pl.houses) == sum(1 for x in m["lots"] if "prim" in x["house"])
    assert m["lots"][0]["house"]["prim"] == prim_path(house_name(lots[0].id))


def test_a_houseless_lot_lists_its_street_wall_and_counts_no_roof():
    """Seed 7 on the smallest map has a houseless lot on a stone-wall street (lot 6). The wall
    runs on across it (yards._yard), so the manifest lists it as the lot's dressing, with no
    program; the ground cover takes no roof for it."""
    pl = plan(7, map_width=400.0, map_depth=300.0)
    m = manifest(pl)
    houseless = [(lot, y) for lot, y in zip(m["lots"], pl.yards) if "prim" not in lot["house"]]
    assert any(y.boundaries for _, y in houseless), "seed 7 at 400 x 300 no longer has a walled houseless lot"
    for lot, y in zip(m["lots"], pl.yards):     # every lot: the manifest lists exactly what was built
        assert sorted(lot.get("yard", {}).get("dressing", {})) == sorted([b.name for b in y.boundaries] +
                                                                         [q.name for q in y.props]), lot["id"]
    for lot, _ in houseless:
        assert "no_house_reason" in lot["house"] and "program" not in lot.get("yard", {})
    roofs = [q for q in ground_cover_prims(Usd.Stage.CreateInMemory(), m) if q.endswith("/House/Roof")]
    assert len(roofs) == len(pl.houses)


# --- a tiny valid scene, then planted faults -------------------------------------------

BOX = [(1, 1, 0), (9, 1, 0), (9, 9, 0), (1, 9, 0), (1, 1, 6), (9, 1, 6), (9, 9, 6), (1, 9, 6)]
WALLS = [(0, 3, 2, 1), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]   # floor + 4 sides, outward
ROOF = [(4, 5, 6, 7)]
HOUSE_HEIGHT = 6.0


def _mesh(stage, path, points, faces):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    return mesh


LOOP_SECONDS = 60.0   # the test scene's motion loop (manifest traffic.loop_seconds)


def write_scene(d, *, up="Z", lots=(1, 2), faces=SQUARE_UP, sublayer=f"./{LAYERS['layout']}", manifest_lots=None,
                houses=(1,), house_parts=("Walls", "Roof"), inside_out=False, hole=False, manifest_houses=None,
                zones=("Lawn",), manifest_zones=None, zone_area=100.0, sun_rotate=(-60.0, 0.0, -180.0), sun_normalize=True,
                sun_lux=70000.0, sky_nits=6000.0, manifest_sun_lux=None, sky_texture=SKY_TEXTURE, sky_edit=None, haze=None, manifest_haze=None, matte=True, matte_binding="lights_excluded", isaac_lights=True,
                isaac_settings=True, manifest_ev=14.0,
                manifest_sun=(180.0, 30.0), cameras=("Back", "Drive", "FrontDoor"), manifest_cameras=None,
                cam_shift=0.0, cam_target=None, cam_focal=None, split=True,
                trees=(("Oak", 0, (3.0, 14.0, 0.0), 0.6), ("Spruce", 1, (8.0, 14.0, 0.0), 0.9)),
                manifest_trees=None, agents=(("/World/Traffic/Car_000", "car", (30.0, 5.0), 90.0),
                                             ("/World/Pedestrians/Person_000", "person", (35.0, 5.0), 0.0)),
                manifest_agents=None, abstract_prototypes=True, surroundings="seed7", manifest_ring_trees=None,
                cam_far=None, dress_houses=True, end_time=None, manifest_extra=None):
    """scene.usda + its three layers + manifest.json shaped like the real export.

    Each lot's ground is one zone mesh per name in `zones` (the same square, for the checks
    it doesn't matter that they overlap); the layout layer holds only the lot prims."""
    # As export.write: each layer records the repo files it references, taken from what was
    # authored; they are copied in and the references made relative ONCE, at the end, after every
    # stage is released. Copying earlier deleted files (copy_assets replaces assets/) that layers
    # opened since still pointed at: a segfault in Stage.Open and a hang in CreateNew (Dec 6).
    files = {}
    if trees:                                        # library models, referenced from the repo for now
        files.update(_authored_tree_layer(d / LAYERS["vegetation"], author_tree_refs,
                                          [(sp, v, pos, k, 30.0, 1.0, 90.0, (1.1, 1.2, 1.0)) for sp, v, pos, k in trees]))
    else:
        Usd.Stage.CreateNew(str(d / LAYERS["vegetation"])).GetRootLayer().Save()
    # Surroundings: seed 7's, or a variant: "short" (ground reaching half as far), "no_road" (one fewer road).
    # As the export: repo references, files recorded, copied in, made relative.
    ring = None
    if surroundings:
        ring = _seed7_surroundings()
        if surroundings == "short":
            g = ring.ground
            ring = dataclasses.replace(ring, ground=dataclasses.replace(g, points=[(x / 2, y / 2, z) for x, y, z in g.points]))
    surr = Usd.Stage.CreateNew(str(d / LAYERS["surroundings"]))
    if ring:
        from neighborhood.scene_assets import record_assets, repo_ref
        from neighborhood.surroundings import scene_files as surroundings_files
        author_surroundings(surr, f"/World/{SURROUNDINGS}", ring, repo_ref("trees"))
        record_assets(surr, surroundings_files(ring))
        files.update(recorded_assets(surr))
    surr.GetRootLayer().Save()
    del surr

    homes = Usd.Stage.CreateNew(str(d / LAYERS["homes"]))
    for lot_id in houses:
        i = list(lots).index(lot_id) if lot_id in lots else 0
        pts = [(x + 20 * i, y, z) for x, y, z in BOX]
        for part, fs in (("Walls", WALLS[:-1] if hole else WALLS), ("Roof", ROOF)):
            if part in house_parts:
                m = _mesh(homes, f"/World/Lots/Lot_{lot_id:04d}/House/{part}", pts,
                          [f[::-1] for f in fs] if inside_out else fs)
                UsdGeom.PrimvarsAPI(m).CreatePrimvar(SURFACE_PRIMVAR, Sdf.ValueTypeNames.StringArray,
                                                     UsdGeom.Tokens.uniform).Set(["wall" if part == "Walls" else "roof"] * len(fs))
    # Dressed like the export's house_kit LOP: labels, colliders, materials (plain paint: no texture files needed).
    if dress_houses:
        dress_house_shells(homes)
        dress_house_materials(homes, {lot_id: Look(PAINT, PAINT, PAINT) for lot_id in houses},
                              lambda h: int(h.GetParent().GetName().split("_")[1]))
    homes.GetRootLayer().Save()

    layout = Usd.Stage.CreateNew(str(d / LAYERS["layout"]))
    UsdGeom.Xform.Define(layout, "/World/Roads")
    if matte:
        author_matte(layout, prim_path(MATTE))
    if surroundings:            # the road extensions go with the map's roads, dressed as them (export.cook_dressing_lop)
        exts = author_road_extensions(layout, "/World/Roads", _seed7().net)
        if surroundings == "no_road":
            layout.RemovePrim(exts[0])
        dress_ground(layout, seed=7)
        files.update(recorded_assets(layout))       # its textures, copied in at the end (as export.write)
    layout.GetRootLayer().Save()

    dressing = Usd.Stage.CreateNew(str(d / LAYERS["dressing"]))
    for i, lot_id in enumerate(lots):
        for zone in zones:
            mesh = _mesh(dressing, f"/World/Lots/Lot_{lot_id:04d}/Ground/{zone}",
                         [(x + 20 * i, y, z) for x, y, z in faces], [(0, 1, 2, 3)])
            pv = UsdGeom.PrimvarsAPI(mesh)
            pv.CreatePrimvar("lot_id", Sdf.ValueTypeNames.IntArray).Set(Vt.IntArray([lot_id]))
            if zone == "Lawn":      # tagged as Yard Layout tags it, so the dressing below gives it the map's lawn
                for name, value in (("zone", zone), ("surface", "lawn")):
                    pv.CreatePrimvar(name, Sdf.ValueTypeNames.StringArray, UsdGeom.Tokens.uniform).Set(Vt.StringArray([value]))
    dress_ground(dressing, seed=7)                  # as the export's ground_looks LOP: the lawn material the
    files.update(recorded_assets(dressing))         # surroundings' ground binds by path lives here
    dressing.GetRootLayer().Save()

    security = Usd.Stage.CreateNew(str(d / LAYERS["security"]))
    for name in cameras:   # all on lot 1, 2.6 m up, looking north and down at a point 6 m out
        pos, tgt = (5.0 + cam_shift, -5.0, 2.6), (5.0, 1.0, 0.0)
        author_camera(security, f"/World/Lots/Lot_0001/Cameras/{name}", look_at(pos, cam_target or tgt),
                      cam_focal or FOCAL, APERTURE)
        if cam_far is not None:
            UsdGeom.Camera(security.GetPrimAtPath(f"/World/Lots/Lot_0001/Cameras/{name}")).GetClippingRangeAttr().Set((0.05, cam_far))
    security.GetRootLayer().Save()


    traffic = Usd.Stage.CreateNew(str(d / LAYERS["traffic"]))
    pedestrians = Usd.Stage.CreateNew(str(d / LAYERS["pedestrians"]))
    for st, kind in ((traffic, "car"), (pedestrians, "person")):
        if kind == "car":
            proto = CAR_PROTOTYPE
            protos = author_car_prototypes(st, {"sedan"})
        else:
            proto, protos = PERSON_PROTOTYPE, author_person_prototype(st)
        if not abstract_prototypes:                  # drawn: the prototype and its group become real prims
            for path in (proto, proto.rsplit("/", 1)[0]):
                st.GetPrimAtPath(path).SetSpecifier(Sdf.SpecifierDef)
        for path, k, (x, y), h in agents:
            if k == kind:
                a = Agent(path, k, "parked" if k == "car" else "walking", None, (x, y), h, car_class="sedan")
                (author_car if k == "car" else author_person)(st, path, a, protos, 10.0, True)
        st.GetRootLayer().Save()
    files.update(recorded_assets(traffic))           # real car models
    files.update(recorded_assets(pedestrians))       # real people models
    del traffic, pedestrians, st

    environment = Usd.Stage.CreateNew(str(d / LAYERS["environment"]))
    sky = UsdLux.DomeLight.Define(environment, "/World/Environment/Sky")
    sky.CreateIntensityAttr(sky_nits)
    if sky_texture is not None:                  # as export.cook_sky_texture_lop does
        author_sky_texture(environment, "/World/Environment/Sky", sky_texture and asset_ref(sky_texture))
        if sky_edit:
            sky_edit(sky)
    if haze is not None:
        author_haze_color(environment, prim_path(HAZED), haze)
    if sun_rotate is not None:   # (-60, 0, -180): +Z towards azimuth 180 (south), elevation 30
        sun = UsdLux.DistantLight.Define(environment, "/World/Environment/Sun")
        UsdGeom.Xformable(sun).AddRotateXYZOp().Set(sun_rotate)
        sun.CreateNormalizeAttr(sun_normalize)
        sun.CreateIntensityAttr(sun_lux)
    environment.GetRootLayer().Save()

    scene = Usd.Stage.CreateNew(str(d / SCENE_FILE))
    scene.GetRootLayer().subLayerPaths.append(sublayer)
    scene.GetRootLayer().subLayerPaths.append(f"./{LAYERS['homes']}")
    scene.GetRootLayer().subLayerPaths.append(f"./{LAYERS['dressing']}")
    scene.GetRootLayer().subLayerPaths.append(f"./{LAYERS['environment']}")
    scene.GetRootLayer().subLayerPaths.append(f"./{LAYERS['security']}")
    scene.GetRootLayer().subLayerPaths.append(f"./{LAYERS['vegetation']}")
    scene.GetRootLayer().subLayerPaths.append(f"./{LAYERS['traffic']}")
    scene.GetRootLayer().subLayerPaths.append(f"./{LAYERS['pedestrians']}")
    scene.GetRootLayer().subLayerPaths.append(f"./{LAYERS['surroundings']}")
    UsdGeom.SetStageUpAxis(scene, up)
    UsdGeom.SetStageMetersPerUnit(scene, 1.0)
    scene.SetTimeCodesPerSecond(60)
    scene.SetStartTimeCode(0)                         # the playback range is the loop, as export.write sets it
    scene.SetEndTimeCode(LOOP_SECONDS * 60 if end_time is None else end_time)
    scene.SetDefaultPrim(scene.GetPrimAtPath("/World"))
    if isaac_settings:
        author_isaac_render_settings(scene.GetRootLayer(), 14.0)
    if matte and matte_binding == "lights_excluded":         # as export.write does
        bind_matte(scene, prim_path(MATTE), "/World")
    elif matte and matte_binding == "world":                  # the old way: inherited by the lights
        UsdShade.MaterialBindingAPI.Apply(scene.GetPrimAtPath("/World")).Bind(
            UsdShade.Material(scene.GetPrimAtPath(prim_path(MATTE))))
    if isaac_lights:                                            # as export.write does
        author_isaac_light_rules(scene)                         # writes into the layer defining each light
    scene.Save()
    del scene, homes, layout, dressing, security, environment   # no open stage while layers are localized
    copy_assets(d, files)
    if split:                       # as export.write does: faces every renderer triangulates alike
        split_folder(d)
    localize_layers(d, files)
    if sky_texture is not None:     # the sky image lands with the export's copy; copy_assets replaces assets/, so write it after
        (d / SKY_TEXTURE).parent.mkdir(parents=True, exist_ok=True)
        (d / SKY_TEXTURE).write_bytes(encode_rgb(np.full((4, 8, 3), 0.5)))

    ids = list(lots) if manifest_lots is None else manifest_lots
    with_house = list(houses) if manifest_houses is None else manifest_houses
    env = {"sky": "/World/Environment/Sky", "sun_azimuth_deg": manifest_sun[0], "sun_elevation_deg": manifest_sun[1],
           "sky_intensity_nits": 6000.0, "sky_texture": SKY_TEXTURE, "exposure_ev100": manifest_ev}
    if manifest_haze is not None:
        env.update(haze_material=prim_path(HAZED), haze_color=list(manifest_haze))
    if manifest_sun[1] > 0:
        env["sun"] = "/World/Environment/Sun"
        env["sun_intensity_lux"] = 70000.0 if manifest_sun_lux is None else manifest_sun_lux
    m = {"counts": {"roads": 0, "culdesacs": 0, "curb_returns": 0, "markings": 0, "lots": len(ids), "houses": len(with_house)}, "environment": env,
         "lots": [{"id": i, "prim": f"/World/Lots/Lot_{i:04d}",
                   "house": ({"prim": f"/World/Lots/Lot_{i:04d}/House", "height_m": HOUSE_HEIGHT}
                             if i in with_house else {"no_house_reason": "test"}),
                   "ground": {z: {"prim": f"/World/Lots/Lot_{i:04d}/Ground/{z}", "kind": "lawn", "area_m2": zone_area}
                              for z in (zones if manifest_zones is None else manifest_zones)}} for i in ids]}
    cam_names = cameras if manifest_cameras is None else manifest_cameras
    if cam_names and m["lots"] and m["lots"][0]["id"] == 1:
        m["lots"][0]["cameras"] = {n: {"prim": f"/World/Lots/Lot_0001/Cameras/{n}", "position": [5.0, -5.0, 2.6],
                                       "target": [5.0, 1.0, 0.0], "focal_length_mm": FOCAL,
                                       "aperture_mm": list(APERTURE)} for n in cam_names}
    listed = agents if manifest_agents is None else manifest_agents
    m["traffic"] = {"loop_seconds": LOOP_SECONDS, "agents": {p: {"kind": k, "state": "driving" if k == "car" else "walking",
                                                         "owner": None, "position": [x, y, 0.0], "heading_deg": h}
                                                     for p, k, (x, y), h in listed}}
    tree_models = [f"{t[0]}_v{t[1]}" for t in trees] if manifest_trees is None else manifest_trees
    if tree_models:
        m["vegetation"] = {"trees": "/World/Vegetation/Trees",
                           "by_model": {s: tree_models.count(s) for s in sorted(set(tree_models))}}
    if surroundings:
        full = _seed7_surroundings()
        m["counts"].update(ring_trees=len(full.trees) if manifest_ring_trees is None else manifest_ring_trees,
                           ring_trees_near=len(near_trees(full)),
                           ring_houses=len(full.houses), road_extensions=len(full.roads))
        m["surroundings"] = {"prim": f"/World/{SURROUNDINGS}", "map_half_size_m": list(full.half_size),
                             "roads": sorted(f"/World/Roads/{r.name}" for r in full.roads),
                             "ground_material": mtlx_material_path(full.ground_look.variant)}
    m.update(manifest_extra or {})
    (d / MANIFEST_FILE).write_text(json.dumps(m))
    return d


@functools.lru_cache(maxsize=1)
def _seed7():
    """Seed 7 with a near/deep split in the ring (the default puts every ring tree in the near band),
    so both ring instancers are written and checked."""
    return plan(7, surroundings_near=120.0)


def _seed7_surroundings():
    return _seed7().surroundings


def test_valid_scene_passes(tmp_path):
    assert check_scene(write_scene(tmp_path)) == []


@pytest.mark.parametrize("fault, kwargs, expect", [
    ("Y-up stage", {"up": "Y"}, "upAxis"),
    ("playback range isn't the loop", {"end_time": 0.0}, "time codes"),
    ("ground piece flipped (facing down)", {"faces": list(reversed(SQUARE_UP))}, "neither face up nor stand as walls"),
    ("tilted face (neither ground nor a skirt wall)", {"faces": [(0, 0, 0), (10, 0, 0), (10, 10, 10), (0, 10, 10)]},
     "neither face up nor stand as walls"),
    # an L-shaped lawn of 100 m² as one n-gon, left as the ROP wrote it (Isaac fans it from corner 0)
    ("concave face left unsplit", {"faces": [(0, 0, 0), (20, 0, 0), (20, 2.5, 0), (2.5, 2.5, 0), (2.5, 22.0, 0), (0, 22.0, 0)],
                                   "split": False}, "aren't convex and planar"),
    ("lot missing from the USD", {"manifest_lots": [1, 2, 3]}, "Lot_0003/Ground missing"),
    ("zone missing from the USD", {"manifest_zones": ["Lawn", "Walk"]}, "manifest lists"),
    ("extra zone in the USD", {"zones": ("Lawn", "Walk"), "manifest_zones": ["Lawn"]}, "manifest lists"),
    ("zone area differs", {"zone_area": 90.0}, "area 100.00"),
    ("sun pointing the wrong way", {"manifest_sun": (90.0, 30.0)}, "off the manifest's sun position"),
    ("sun light at night", {"manifest_sun": (300.0, -20.0)}, "below the horizon"),
    ("no sun light in daytime", {"sun_rotate": None}, "isn't a distant light"),
    ("sun intensity is the disc's radiance", {"sun_normalize": False}, "normalize off"),
    ("sun at the wrong light level", {"sun_lux": 34357.75}, "manifest says 7e+04"),
    ("sky at the old white = 1 level", {"sky_nits": 0.25}, "manifest says 6000"),
    ("sky with no image", {"sky_texture": None}, "manifest says './assets/environment/sky.exr'"),
    ("sky with an empty texture file", {"sky_texture": ""}, "manifest says './assets/environment/sky.exr'"),
    ("sky image missing from the folder", {"sky_texture": "assets/environment/other.exr"}, "is missing"),
    ("sky image read as a mirrored ball", {"sky_edit": lambda s: s.GetTextureFormatAttr().Set("mirroredBall")}, "want latlong"),
    ("sky dome left Y-up", {"sky_edit": lambda s: UsdGeom.Xformable(s).GetOrderedXformOps()[0].Set(Gf.Vec3f(0.0))}, "want +Z"),
    ("haze colour left at the material default", {"manifest_haze": (0.9, 0.5, 0.2)}, "manifest says (0.9"),
    ("haze colour from another time", {"manifest_haze": (0.9, 0.5, 0.2), "haze": (0.53, 0.7, 0.92)}, "manifest says (0.9"),
    ("sky image tinted", {"sky_edit": lambda s: s.GetColorAttr().Set(Gf.Vec3f(0.5, 0.7, 0.9))}, "tints its image"),
    ("no material", {"matte": False}, "Looks/Matte missing"),
    ("surroundings' lawn material absent from the map's layers", {"zones": ("Walk",), "manifest_zones": ["Walk"]},
     "Surroundings/Ground: its material"),
    ("material not bound", {"matte_binding": None}, "surfaces have no material"),
    ("material on the lights", {"matte_binding": "world"}, "lights have a material bound"),
    ("no Isaac camera exposure", {"isaac_settings": False}, "no Isaac render settings"),
    ("lights on Isaac's legacy units (sun π too bright)", {"isaac_lights": False}, "lack omni:rtx:usdluxVersion = 2505"),
    ("Isaac exposure for another light level", {"manifest_ev": 10.0}, "don't match the metered exposure"),
    ("camera missing", {"cameras": ("Back", "FrontDoor"), "manifest_cameras": ("Back", "Drive", "FrontDoor")}, "Cameras has"),
    ("camera moved", {"cam_shift": 0.5}, "manifest says [5.0"),
    ("camera aimed elsewhere", {"cam_target": (9.0, 1.0, 0.0)}, "away from its target"),
    ("wrong lens", {"cam_focal": 4.0}, "lens"),
    ("tree missing from the USD", {"manifest_trees": ["Oak_v0", "Oak_v0", "Spruce_v1"]}, "trees per model"),
    ("trees the manifest doesn't list", {"manifest_trees": []}, "manifest has no trees"),
    ("tree floating", {"trees": (("Oak", 0, (3.0, 14.0, 2.0), 0.6),)}, "not standing on the ground"),
    ("tree with no size", {"trees": (("Spruce", 0, (3.0, 14.0, 0.0), 0.0),)}, "with zero size"),
    ("tree inside a house", {"trees": (("Oak", 0, (5.0, 5.0, 0.0), 0.6),)}, "trunks inside or within"),
    ("tree against a wall", {"trees": (("Oak", 0, (5.0, 9.5, 0.0), 0.6),)}, "trunks inside or within"),
    ("car missing from the USD", {"agents": (("/World/Pedestrians/Person_000", "person", (35.0, 5.0), 0.0),),
                                  "manifest_agents": (("/World/Traffic/Car_000", "car", (30.0, 5.0), 90.0),
                                                      ("/World/Pedestrians/Person_000", "person", (35.0, 5.0), 0.0))},
     "Car_000 missing"),
    ("car the manifest doesn't list", {"manifest_agents": (("/World/Pedestrians/Person_000", "person", (35.0, 5.0), 0.0),)},
     "isn't in the manifest"),
    ("car moved", {"manifest_agents": (("/World/Traffic/Car_000", "car", (31.0, 5.0), 90.0),
                                      ("/World/Pedestrians/Person_000", "person", (35.0, 5.0), 0.0))}, "manifest says [31.0"),
    ("car turned", {"manifest_agents": (("/World/Traffic/Car_000", "car", (30.0, 5.0), 0.0),
                                       ("/World/Pedestrians/Person_000", "person", (35.0, 5.0), 0.0))}, "faces 90.0"),
    ("prototype drawn as a real prim", {"abstract_prototypes": False}, "abstract (class) prim"),
    ("house missing from the USD", {"manifest_houses": [1, 2]}, "Lot_0002/House missing"),
    ("house the manifest doesn't list", {"manifest_houses": []}, "manifest has no house"),
    ("house without a roof", {"house_parts": ("Walls",)}, "House/Roof missing"),
    ("house without labels, colliders or materials", {"dress_houses": False}, "House/Walls: label [], want ['wall']"),
    ("house inside out", {"inside_out": True}, "inside out"),
    ("house with a missing wall", {"hole": True}, "not closed"),
    ("surroundings ground too small", {"surroundings": "short"}, "expected 5000"),
    ("road extension missing", {"surroundings": "no_road"}, "road extensions in USD"),
    ("ring trees miscounted", {"manifest_ring_trees": 3}, "deep ring trees in USD"),
    ("camera can't see the hills", {"cam_far": 1000.0}, "far clip"),
])
def test_check_catches(tmp_path, fault, kwargs, expect):
    problems = check_scene(write_scene(tmp_path, **kwargs))
    assert any(expect in p for p in problems), (fault, problems)


def test_check_catches_an_absolute_path(tmp_path):
    other = tmp_path / "elsewhere"
    other.mkdir()
    write_scene(other)
    shutil.move(str(other / LAYERS["layout"]), str(tmp_path / f"abs_{LAYERS['layout']}"))
    problems = check_scene(write_scene(tmp_path, sublayer=str(tmp_path / f"abs_{LAYERS['layout']}")))
    assert any("absolute path" in p for p in problems), problems


def test_check_reports_a_missing_scene(tmp_path):
    assert check_scene(tmp_path) == [f"missing {tmp_path / SCENE_FILE}"]


def test_every_tree_shape_has_a_library_species():
    """Map and ring trees both become library models by shape (trees.SPECIES_FOR)."""
    from neighborhood.trees import SPECIES_FOR, library
    assert set(SPECIES_FOR) == set(SHAPES) and set(SPECIES_FOR.values()) <= set(library())


TREE_ROWS = [("Oak", 2, (3.0, 4.0, 0.0), 0.6, 30.0, 1.0, 90.0, (1.2, 1.3, 1.1)),
             ("Spruce", 0, (20.0, 4.0, 0.0), 0.8, 0.0, 0.0, 0.0, (1.0, 1.0, 1.0)),
             ("Oak", 2, (40.0, 4.0, 0.0), 0.5, 200.0, 0.0, 0.0, (1.0, 1.1, 0.9))]
COPIED = ["assets/trees/Oak_v2.usdc", "assets/trees/Spruce_v0.usdc",
          "assets/trees/textures/bark_brown_02_diff_1k.jpg", "assets/trees/textures/fir_tree_01_twig_diff_1k.jpg",
          "assets/trees/textures/pine_bark_diff_1k.jpg", "assets/trees/textures/tree_small_02_leaves_diff_1k.jpg"]


def _tree_assets(path, d, author, rows):
    """What the export does for trees: reference the repo's library, record the files used,
    then copy them into the scene folder and point the references at the copies. The layer
    is written to `path`; its stage is released before localize_layers edits it (as in
    export.write: no open stage may compose a layer while it is localized)."""
    from neighborhood.scene_assets import copy_assets, localize_layers
    files = _authored_tree_layer(path, author, rows)
    copy_assets(d, files)
    localize_layers(d, files)
    return sorted(files)


def _authored_tree_layer(path, author, rows):
    """Writes the trees layer (repo references) to `path`; returns its recorded files."""
    from neighborhood.scene_assets import record_assets, recorded_assets, repo_ref
    from neighborhood.tree_library import scene_files
    stage = Usd.Stage.CreateNew(str(path))
    author(stage, "/World/Vegetation/Trees", rows, repo_ref("trees"))
    record_assets(stage, scene_files((r[0], r[1]) for r in rows))
    stage.GetRootLayer().Save()
    return recorded_assets(stage)


def _written(tmp_path, author):
    path = tmp_path / LAYERS["vegetation"]
    copied = _tree_assets(path, tmp_path, author, TREE_ROWS)
    assert copied == COPIED and all((tmp_path / c).is_file() for c in copied)
    stage = Usd.Stage.Open(str(path))
    assert stage.GetRootLayer().externalReferences and \
        all(not os.path.isabs(r) for r in stage.GetRootLayer().externalReferences)
    return stage


def test_tree_refs_are_labelled_instanceable_tinted_and_load_relatively(tmp_path):
    """One instanceable reference per tree to its copied library model: labelled, tinted,
    placed and scaled; copies of one model and tint share a prototype."""
    from neighborhood.tree_library import LEAF_TINT, LEAF_TINT_READER
    from neighborhood.trees import library
    from neighborhood.usd_author import LABEL_ATTR, TREE_LABEL, author_tree_refs
    stage = _written(tmp_path, author_tree_refs)
    trees = stage.GetPrimAtPath("/World/Vegetation/Trees").GetChildren()
    assert [t.GetName() for t in trees] == ["Tree_0000", "Tree_0001", "Tree_0002"]
    assert all(t.IsInstance() for t in trees)
    assert all(list(t.GetAttribute(LABEL_ATTR).Get()) == [TREE_LABEL] for t in trees)
    assert "SemanticsLabelsAPI:class" in trees[0].GetPrimTypeInfo().GetAppliedAPISchemas()
    # the tint lives inside the shared prototype (the class's leaf reader), never on a copy's root:
    # a root primvar stops RTX sharing the model (Dec 8 probe)
    assert not any(UsdGeom.PrimvarsAPI(t).HasPrimvar(LEAF_TINT) for t in trees)
    reader = trees[0].GetPrototype().GetPrimAtPath(trees[0].GetPrototype().GetPath().AppendPath(LEAF_TINT_READER))
    assert tuple(reader.GetAttribute("inputs:fallback").Get()) == pytest.approx((1.2, 1.3, 1.1, 1.0))
    assert len({t.GetPrototype() for t in trees}) == len({(r[0], r[1], tuple(r[7])) for r in TREE_ROWS})
    assert trees[0].GetPrototype().GetChild("Render").GetChild("Leaves").IsA(UsdGeom.Mesh)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    top = cache.ComputeWorldBound(trees[2]).ComputeAlignedRange().GetMax()[2]      # no lean
    assert abs(top - 0.5 * library()["Oak"][2].height) < 0.01
    m = UsdGeom.Xformable(trees[1]).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    assert tuple(m.ExtractTranslation()) == pytest.approx((20.0, 4.0, 0.0))


def test_tree_point_instancer_format_still_writes(tmp_path):
    """The other format (PointInstancer), kept swappable: same rows, prototypes per model."""
    from neighborhood.trees import library
    from neighborhood.usd_author import author_library_trees
    bounds = {(p.species, p.variant): p.render_bounds for ps in library().values() for p in ps}
    stage = _written(tmp_path, lambda st, path, rows, lib: author_library_trees(st, path, rows, lib, bounds))
    inst = UsdGeom.PointInstancer(stage.GetPrimAtPath("/World/Vegetation/Trees"))
    assert [t.name for t in inst.GetPrototypesRel().GetTargets()] == ["Oak_v2_f0", "Spruce_v0_f0"]
    xf = inst.ComputeInstanceTransformsAtTime(Usd.TimeCode.Default(), Usd.TimeCode.Default())
    assert len(xf) == 3 and abs(Gf.Matrix4d(xf[0]).ExtractTranslation()[0] - 3.0) < 1e-4


# --- what the viewport draws and what renders (tree purposes) ----------------------------------

VIEWPORT = ("default", "proxy")    # Houdini GL's default (OpenGL ROP, measured: proxy on, render off)
RENDERER = ("default", "render")   # Karma, Isaac


def _drawn(prim, purposes):
    """Visible meshes under `prim` (through instances) whose computed purpose is in `purposes`."""
    return [p for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())
            if p.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(p).ComputePurpose() in purposes
            and UsdGeom.Imageable(p).ComputeVisibility() != UsdGeom.Tokens.invisible]


def _part(mesh):
    """Which part of a library tree a mesh belongs to: Render, Proxy, or Lowpoly (referenced alone)."""
    names = [p for p in str(mesh.GetPath()).split("/") if p in ("Render", "Proxy")]
    return names[-1] if names else "Lowpoly"


def test_viewport_draws_tree_stand_ins_and_renderers_the_full_trees(tmp_path):
    """Composed seed-7 scene (map trees + surroundings, as the export writes them): through the
    viewport's purposes every tree shows only its stand-in, through a renderer's only the full
    tree; every deep-ring prototype (the stand-in referenced alone) has geometry a renderer draws."""
    stage = Usd.Stage.Open(str(write_scene(tmp_path) / SCENE_FILE))
    roots = list(stage.GetPrimAtPath("/World/Vegetation/Trees").GetChildren())
    ring = UsdGeom.PointInstancer(stage.GetPrimAtPath(f"/World/{SURROUNDINGS}/Trees"))
    deep = UsdGeom.PointInstancer(stage.GetPrimAtPath(f"/World/{SURROUNDINGS}/DeepTrees"))
    roots += [stage.GetPrimAtPath(t) for t in ring.GetPrototypesRel().GetTargets()]
    assert len(roots) > 2
    for tree in roots:
        assert {_part(m) for m in _drawn(tree, VIEWPORT)} == {"Proxy"}, tree.GetPath()
        assert {_part(m) for m in _drawn(tree, RENDERER)} == {"Render"}, tree.GetPath()
    protos = [stage.GetPrimAtPath(t) for t in deep.GetPrototypesRel().GetTargets()]
    assert protos
    for proto in protos:
        meshes = _drawn(proto, RENDERER)
        assert meshes and {_part(m) for m in meshes} == {"Lowpoly"}, proto.GetPath()
        tris = sum(n - 2 for m in meshes for n in UsdGeom.Mesh(m).GetFaceVertexCountsAttr().Get())
        assert tris < 1000, (proto.GetPath(), tris)


def test_instancer_prototypes_never_count_as_ground():
    """A mesh inside a PointInstancer's prototypes doesn't cover the map, even where it lies over
    a hole: prototypes are models to copy, not geometry where they sit. (Before #57 the coverage
    check walked every mesh, and the ring's tree prototypes, ~1.4 M faces of leaves, cost 135 s of a
    seed-7 generate on feat/surroundings-v1, Dec 6.)"""
    from neighborhood.usd_checks import ground_cover_prims, ground_gap
    st = Usd.Stage.CreateInMemory()
    half = lambda path, x0: _mesh(st, path, [(x0, -5.0, 0.0), (x0 + 5, -5.0, 0.0), (x0 + 5, 5.0, 0.0), (x0, 5.0, 0.0)],
                                  [(0, 1, 2, 3)])
    lawn = "/World/Lots/Lot_0001/Ground/Lawn"
    half(lawn, -5.0)                                                       # the map's ground: the west half
    inst = UsdGeom.PointInstancer.Define(st, f"/World/{SURROUNDINGS}/Trees")
    proto = f"/World/{SURROUNDINGS}/Trees/Prototypes/Oak_v0_f0/Leaves"
    half(proto, 0.0)                                                       # a prototype over the east half
    inst.CreatePrototypesRel().SetTargets([proto.rsplit("/", 1)[0]])
    manifest = {"map": {"width_m": 10.0, "depth_m": 10.0},
                "lots": [{"id": 1, "prim": "/World/Lots/Lot_0001", "ground": {"Lawn": {"prim": lawn}}}],
                "surroundings": {"prim": f"/World/{SURROUNDINGS}", "roads": []}}
    assert proto not in ground_cover_prims(st, manifest)
    assert abs(ground_gap(st, UsdGeom.XformCache(), manifest) - 50.0) < 1e-6


def _prism(stage, path, section, length):
    """A closed solid: the (across, up) section swept straight along x for `length` metres."""
    n = len(section)
    pts = [(x, y, z) for x in (0.0, length) for y, z in section]
    faces = [list(range(n))[::-1], list(range(n, 2 * n))]
    faces += [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    m = UsdGeom.Mesh.Define(stage, path)
    m.GetPointsAttr().Set([Gf.Vec3f(*p) for p in pts])
    m.GetFaceVertexCountsAttr().Set([len(f) for f in faces])
    m.GetFaceVertexIndicesAttr().Set([i for f in faces for i in f])
    return m


@pytest.mark.parametrize("name, section, band", [
    # a battered granite curb: 15 cm wide, its road face leaning back; a sloped (14 degree) grass shoulder
    ("Curb", [(0.0, -0.05), (0.15, -0.05), (0.15, 0.15), (0.02, 0.15), (0.0, 0.10)], 0.15),
    ("Shoulder", [(0.0, -0.05), (0.6, -0.05), (0.6, 0.15), (0.0, 0.0)], 0.6),
])
def test_a_swept_solid_is_measured_by_its_footprint(name, section, band):
    """A raised solid's area is its plan footprint, whatever its section: the band it stands on.
    Its tops alone (faces with normal z >= UP_DOT_MIN) missed the battered face and the whole
    sloped shoulder top."""
    from neighborhood.usd_checks import _footprint, _is_raised
    st = Usd.Stage.CreateInMemory()
    m = _prism(st, f"/World/Terrain/Verge/Road_000/{name}", section, 10.0)
    assert _is_raised(m.GetPrim())
    assert _footprint(m, Gf.Matrix4d(1.0)) == pytest.approx(10.0 * band, abs=1e-6)


def test_a_sliver_narrower_than_the_plan_grid_isnt_judged_tilted(tmp_path):
    """Outlines are snapped to the plan's overlay grid (lots.GRID, 1 mm); split into triangles, a
    smooth edge's 1 mm step leaves slivers narrower than the grid whose direction is that rounding
    (wooded_lanes_morning drives: 0.04 mm wide, tilted 28 degrees). The face-up check skips them,
    and still catches a tilted face as wide as the grid."""
    from neighborhood.usd_checks import SLIVER_WIDTH
    w = 0.5 * SLIVER_WIDTH
    sliver = [(0, 0, 0), (10, 0, 0), (10, w, 0.6 * w), (0, w, 0.6 * w)]                 # 31 degrees, 0.5 mm wide
    assert not [p for p in check_scene(write_scene(tmp_path / "a", faces=sliver)) if "face up" in p]
    w = 2 * SLIVER_WIDTH
    wide = [(0, 0, 0), (10, 0, 0), (10, w, 0.6 * w), (0, w, 0.6 * w)]
    assert [p for p in check_scene(write_scene(tmp_path / "b", faces=wide)) if "face up" in p]


def test_a_stepped_drive_is_a_counted_warning_and_any_other_tilted_ground_still_fails(tmp_path):
    """A lot drive draped over a grade step tilts a few faces (a known limit): check_scene warns
    and the manifest lists it (stepped_drives); the same faces on any other ground still refuse."""
    from neighborhood.usd_checks import SLIVER_WIDTH, stepped_drives
    from pxr import Usd
    w = 2 * SLIVER_WIDTH
    tilted = [(0, 0, 0), (10, 0, 0), (10, w, 0.6 * w), (0, w, 0.6 * w)]
    drives = ["/World/Lots/Lot_0001/Ground/Drive", "/World/Lots/Lot_0002/Ground/Drive"]
    d = write_scene(tmp_path / "drive", faces=tilted, zones=("Drive",), manifest_zones=["Drive"],
                    manifest_extra={"stepped_drives": drives})
    assert stepped_drives(Usd.Stage.Open(str(d / "scene.usda"))) == drives
    notes = []
    assert not [p for p in check_scene(d, notes) if "face up" in p or "stepped_drives" in p]
    assert len([n for n in notes if "stepped drive" in n]) == 2
    # unlisted in the manifest: the count must match what the USD holds
    d = write_scene(tmp_path / "unlisted", faces=tilted, zones=("Drive",), manifest_zones=["Drive"])
    assert [p for p in check_scene(d) if "stepped_drives" in p]
    # a tilted lawn is still a failure, never a warning
    notes = []
    assert [p for p in check_scene(write_scene(tmp_path / "lawn", faces=tilted), notes) if "face up" in p]
    assert notes == []
