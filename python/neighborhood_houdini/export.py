"""USD export: the nbhd::usd_export HDA's "Write USD" button and the headless command.

Both call `write()`, so the interactive and headless routes run the same nodes and
write the same files.
"""
from __future__ import annotations

import json
from pathlib import Path

import hou
from pxr import Sdf, Usd

from neighborhood.mesh_faces import split_folder
from neighborhood.params import LayoutParams
from neighborhood.plan import make_plan, stage_result
from neighborhood.plan_checks import check_plan
from neighborhood.usd_canonical import save_canonical
from neighborhood.usd_checks import stepped_drives
from neighborhood.scene_assets import copy_assets, localize_layers, recorded_assets
from neighborhood.scene import LAYERS, MANIFEST_FILE, MATTE, MOON, ROOT, SCENE_FILE, HAZED, SKY, SKY_TEXTURE, manifest_json

from neighborhood.scene import prim_path
from neighborhood.scene import TREES
from neighborhood.agents_usd import author_agents, time_range
from neighborhood.live import author_security
from neighborhood.usd_author import (author_isaac_light_rules, author_isaac_render_settings, author_haze_color, author_matte, author_sky_texture, bind_matte,
                                      author_road_extensions, author_surroundings, author_tree_refs)
from neighborhood.scene_assets import GENERATED, REPO_ASSETS, record_assets, repo_ref
from neighborhood.sky import write_cached
from neighborhood.surroundings import scene_files as surroundings_files
from neighborhood.tree_library import scene_files
from neighborhood.scene import SURROUNDINGS

from .sops import DETAIL_ATTRIB, PARAMS_ATTRIB, PREVIEW, STAGE_ATTRIB

ROP = "stage/write"
# What each input of nbhd::usd_export must be, in order (the HDA's input labels).
EXPORT_INPUTS = ("streets", "lots", "house_placement", "houses", "yard_layout", "environment", "cameras",
                 "trees", "cars_people", "surroundings")


def cook_errors(node: hou.Node) -> str:
    """The errors of a node that failed to cook: its own, else those of the first node upstream
    that has any (an HDA can fail only because something it reads did)."""
    for n in (node, *node.inputAncestors()):
        if n.errors():
            return "; ".join(e.strip() for e in n.errors())
    return "no error message (the node returned no geometry)"


def check_inputs(export_node: hou.Node, allow_preview: bool = False) -> None:
    """Every input wired to the HDA it expects, told by the geometry's STAGE_ATTRIB (so a
    null or cache in between is fine). Raises with a plain message instead of letting a
    reader fail on a missing attribute: an input that failed to cook is named with its errors. Writing refuses a preview; the viewport's wiring
    check (allow_preview) shows one."""
    def label(stage):
        t = hou.nodeType(hou.sopNodeTypeCategory(), f"nbhd::{stage}")
        return t.description() if t else stage
    problems, failed = [], []
    inputs = export_node.inputs() + (None,) * len(EXPORT_INPUTS)
    for i, want in enumerate(EXPORT_INPUTS):
        src = inputs[i]
        if src is None:
            problems.append(f"input {i + 1} should be {label(want)}: not connected")
            continue
        geo = src.geometry()
        if geo is None:                # it failed to cook: its own error, not a wiring message
            failed.append(f"input {i + 1} ({src.path()}) failed to cook: {cook_errors(src)}")
            continue
        got = geo.attribValue(STAGE_ATTRIB) if geo.findGlobalAttrib(STAGE_ATTRIB) else ""
        if got != want:
            problems.append(f"input {i + 1} should be {label(want)}, got {label(got) if got else src.name()}")
    if failed:
        raise hou.NodeError("USD Export can't read its inputs:\n" + "\n".join(failed + problems))
    if problems:
        raise hou.NodeError("USD Export is wired wrong:\n" + "\n".join(problems))
    if allow_preview:
        return
    previews = [src.name() for src in export_node.inputs() if src is not None and src.geometry() is not None
                and src.geometry().findGlobalAttrib(DETAIL_ATTRIB) is not None
                and src.geometry().attribValue(DETAIL_ATTRIB) == PREVIEW]
    if previews:
        raise hou.NodeError("NBHD Streets' Detail is Preview: the inputs are layout proxies, not the scene. "
                            "Press Cook Full Build on NBHD Streets, then write.")


def _params(export_node: hou.Node) -> LayoutParams:
    """Settings the scene was made with, read from the connected stage furthest down the chain.

    Each stage passes its input's settings on with its own added, so the stage with the
    most stages upstream of it carries all of them. Measured by ancestry, not by input
    order, since the export's inputs aren't in chain order (Environment comes last in
    the chain but was added before Trees).
    """
    stages = [n for n in export_node.inputs()
              if n is not None and n.geometry() is not None and n.geometry().findGlobalAttrib(PARAMS_ATTRIB) is not None]
    if not stages:
        raise hou.NodeError(f"No input carries '{PARAMS_ATTRIB}': connect the NBHD chain.")
    last = max(stages, key=lambda n: len(n.inputAncestors()))
    return LayoutParams.from_dict(json.loads(last.geometry().attribValue(PARAMS_ATTRIB)))


def _sop_params(lop: hou.Node, sop: str) -> LayoutParams:
    """Settings carried by one of the export's SOP inputs (e.g. "YARDS"), for a Python LOP that
    authors from that SOP: reading only its own input keeps the LOP from recooking when an
    unrelated stage changes."""
    return LayoutParams.from_dict(json.loads(lop.node(f"../../{sop}").geometry().attribValue(PARAMS_ATTRIB)))


def _is_preview(lop: hou.Node, sop: str) -> bool:
    """Does the export's SOP input `sop` carry a Preview (NBHD Streets' Detail menu)? Then it
    holds layout proxies, and the Python LOP that authors from it must not build the full
    scene's parts: the viewport shows the proxies the SOP imports bring in, and a cook stays
    as cheap as the preview itself (no yards, traffic or surroundings plan)."""
    geo = lop.node(f"../../{sop}").geometry()
    return (geo is not None and geo.findGlobalAttrib(DETAIL_ATTRIB) is not None
            and geo.attribValue(DETAIL_ATTRIB) == PREVIEW)


def _author_preview_trees(stage: Usd.Stage, path: str, geo: hou.Geometry) -> None:
    """Preview's tree stand-ins: one PointInstancer with a prototype per kind
    (neighborhood.preview.stand_in_shape), placed from the TREES SOP's detail arrays (the SOP
    draws the same shapes as polygons). Arrays are read and written whole."""
    from pxr import Gf, UsdGeom, Vt
    from neighborhood.preview import STAND_IN_SIZE, stand_in_shape
    kinds = sorted(STAND_IN_SIZE)
    from .sops import STAND_IN_COLOURS, STAND_IN_KINDS, STAND_IN_POSITIONS
    flat = geo.attribValue(STAND_IN_POSITIONS)
    names = geo.attribValue(STAND_IN_KINDS)
    inst = UsdGeom.PointInstancer.Define(stage, path)
    protos = inst.CreatePrototypesRel()
    for kind in kinds:
        pts, counts, idx, parts = stand_in_shape(kind)
        mesh = UsdGeom.Mesh.Define(stage, f"{path}/Prototypes/{kind}")
        mesh.CreatePointsAttr([Gf.Vec3f(*q) for q in pts])
        mesh.CreateFaceVertexCountsAttr(counts)
        mesh.CreateFaceVertexIndicesAttr(idx)
        mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.uniform).Set([Gf.Vec3f(*STAND_IN_COLOURS[q]) for q in parts])
        protos.AddTarget(mesh.GetPath())
    # Houdini points are Y-up: (x, y, z) → stage (x, -z, y)
    inst.CreatePositionsAttr(Vt.Vec3fArray([Gf.Vec3f(flat[i], flat[i + 1], 0.0) for i in range(0, len(flat), 2)]))
    inst.CreateProtoIndicesAttr(Vt.IntArray([kinds.index(k) for k in names]))


def cook_check_wiring_lop(node: hou.Node) -> None:
    """Python LOP `check_wiring` inside nbhd::usd_export, on the viewport branch after `layers`:
    a mis-wired input shows as an error in the viewport. It reads every input (only a detail
    attribute each), so it recooks on any change, but no authoring LOP depends on it. write()
    runs the same check itself."""
    check_inputs(node.parent().parent(), allow_preview=True)


def _finish_composed(out: Path) -> dict[str, str]:
    """Edits that need every layer composed, saved; returns the files the layers reference
    (textures, library USDs: each LOP recorded its own on /World). The stage is released on
    return, before localize_layers edits the layers (see its docstring)."""
    stage = Usd.Stage.Open(str(out / SCENE_FILE))
    stage.Reload()                  # layers from an earlier export in this session may be cached
    # The matte binding keeps off the lights only with every layer composed; Isaac's light
    # units go on every light, in the layer that authors it.
    bind_matte(stage, prim_path(MATTE), ROOT)
    author_isaac_light_rules(stage)
    stage.Save()
    return recorded_assets(stage)


def _refold_split(out: Path, split: dict[str, dict[str, int]]) -> None:
    """Textures fitted to the faces as split (usd_looks.refold_ground), saved; the stage is
    released on return, as in _finish_composed."""
    from neighborhood.usd_looks import refold_ground
    stage = Usd.Stage.Open(str(out / SCENE_FILE))
    stage.Reload()
    refold_ground(stage, {mesh for meshes in split.values() for mesh in meshes})
    stage.Save()


def write(export_node: hou.Node) -> Path:
    """Write scene.usda, its layers and manifest.json to the node's Output Folder.

    The plan checks run here, not in the interactive cooks (they'd slow every preview), so
    both the Write USD button and headless generate refuse a scene that fails them."""
    out = Path(export_node.parm("outdir").eval())
    out.mkdir(parents=True, exist_ok=True)
    for name in [SCENE_FILE, MANIFEST_FILE, *LAYERS.values()]:   # no stale files from an earlier run
        (out / name).unlink(missing_ok=True)
    check_inputs(export_node)
    p = _params(export_node)
    plan = make_plan(p)
    problems = check_plan(plan)
    if problems:
        raise hou.OperationFailed(f"Scene checks failed ({len(problems)}), nothing written:\n" + "\n".join(problems[:20]))
    rop = export_node.node(ROP)
    rop.render()
    if rop.errors():
        raise hou.OperationFailed("USD write failed:\n" + "\n".join(rop.errors()))
    # Isaac Sim reads its camera exposure from the root layer's metadata; no LOP authors that.
    scene = Sdf.Layer.FindOrOpen(str(out / SCENE_FILE))
    scene.Reload(force=True)        # an earlier export in this session may have left it cached
    author_isaac_render_settings(scene, plan.environment.exposure_ev100)
    scene.startTimeCode, scene.endTimeCode = time_range(p)     # the loop the agents' samples cover
    scene.Save()
    files = _finish_composed(out)
    # The composed stage is gone now: localize_layers edits layers no open stage uses.
    copy_assets(out, files)
    # Convex, planar faces only: Isaac/RTX fans an n-gon from its first corner, so the ground's
    # concave pieces (curbs round returns, lawns round houses) drew far outside themselves.
    # Every file written, library copies included (the repo's own assets are left alone).
    split = split_folder(out)
    _refold_split(out, split)
    localize_layers(out, files)     # repo paths → ./assets/... (the ROP made them relative to the repo)
    for name in LAYERS.values():     # last edit: binary layers in canonical order (same settings, same bytes)
        if name.endswith(".usdc") and (out / name).exists():
            save_canonical(out / name)
    # Drives draped over a grade step tilt a few faces (a known limit): listed, and check_scene warns.
    stage = Usd.Stage.Open(str(out / SCENE_FILE))
    stepped = stepped_drives(stage)
    del stage
    (out / MANIFEST_FILE).write_text(manifest_json(plan, stepped_drives=stepped))
    return out


def cook_cameras_lop(node: hou.Node) -> None:
    """Python LOP `cameras` inside nbhd::usd_export (security layer): every camera, authored
    from the plan with the settings the CAMERAS SOP carries by live.author_security, the code a
    live camera change in Isaac runs (so both give the same layer). The SOP's lines are a
    preview; matrices don't go through its 32-bit attributes."""
    if _is_preview(node, "CAMERAS"):   # Preview has no cameras (placing them needs the yard layout)
        return
    p = _sop_params(node, "CAMERAS")   # read inputs before editableStage (Python LOP rule)
    cameras = stage_result(p, "cameras")
    author_security(node.editableStage(), cameras)


def cook_sky_look_lop(node: hou.Node) -> None:
    """Python LOP `sky_look` inside nbhd::usd_export, after the Dome Light LOP `sky`: what the
    sky looks like for the ENVIRONMENT SOP's settings, both made from the same sky model (sky.py):
    - the dome's image, saved under the repo's assets/generated/sky/ by content (shared by every
      export with the same sky) and referenced there so the viewport shows it; recorded, so
      write() copies it to SKY_TEXTURE and makes the path relative, like any asset (scene_assets);
    - the distance-haze colour, an over on surroundings' Hazed material (author_haze_color)."""
    p = _sop_params(node, "ENVIRONMENT")   # read inputs before editableStage (Python LOP rule)
    env = stage_result(p, "environment")
    cameras = [prim_path(c.attribValue("name")) for c in node.node("../../CAMERAS").geometry().prims()] \
        if p.camera_night_mode else []
    image = write_cached(env.sky_image(), REPO_ASSETS / GENERATED / "sky")
    repo_path = image.relative_to(REPO_ASSETS).as_posix()
    stage = node.editableStage()
    author_sky_texture(stage, prim_path(SKY), repo_ref(repo_path))
    record_assets(stage, {SKY_TEXTURE: repo_path})
    author_haze_color(stage, prim_path(HAZED), env.haze_color)
    # Night (night.py): the moon while it is up, and the time every night material reads (/World primvars).
    from neighborhood.night import night_inputs
    from neighborhood.night_usd import author_moon, author_night_inputs
    author_moon(stage, prim_path(MOON), env)
    author_night_inputs(stage, night_inputs(env, p.hour), ROOT)
    from neighborhood.night_usd import author_camera_night_mode
    from neighborhood.sensors import sensor as sensor_preset       # own import: the module's top-level ones change
    author_camera_night_mode(stage, cameras, env.camera_night_stops(sensor_preset(p.camera_sensor).min_lux),
                             env.exposure_ev100)


def cook_matte_lop(node: hou.Node) -> None:
    """Python LOP `matte` inside nbhd::usd_export (layout layer): the matte material. write()
    binds it in scene.usda, the one layer that sees where the lights are."""
    author_matte(node.editableStage(), prim_path(MATTE))


def cook_trees_lop(node: hou.Node) -> None:
    """Python LOP `trees` inside nbhd::usd_export: one labelled, instanceable reference per
    tree to its tree-library model, from the TREES SOP's points (attributes from
    sops.cook_trees). Houdini points are Y-up: (x, 0, -y) → (x, y, 0). References point at
    the repo's library so Houdini shows the trees; the files used are recorded, and write()
    copies them into the scene folder and makes the references relative (scene_assets).
    (author_library_trees is the PointInstancer format.)"""
    geo = node.node("../../TREES").geometry()    # read inputs before editableStage (Python LOP rule)
    if _is_preview(node, "TREES"):                # low-poly stand-ins, not the library trees
        if geo.findGlobalAttrib("stand_in_kinds") is not None and geo.attribValue("stand_in_kinds"):
            _author_preview_trees(node.editableStage(), f"{prim_path(TREES)}/PreviewStandIns", geo)
        return
    trees = [(p.attribValue("species"), p.attribValue("variant"),
              (p.position()[0], -p.position()[2], p.position()[1]), p.attribValue("scale"),
              p.attribValue("yaw"), p.attribValue("lean"), p.attribValue("lean_dir"), p.attribValue("tint"))
             for p in geo.points()]
    stage = node.editableStage()
    if trees:                                     # absent parts are not authored
        author_tree_refs(stage, prim_path(TREES), trees, repo_ref("trees"))
        record_assets(stage, scene_files((sp, v) for sp, v, *_ in trees))


def cook_agents_lop(node: hou.Node, kind: str) -> None:
    """Python LOPs `cars` and `people` inside nbhd::usd_export: every agent of this kind with
    its prototypes and its motion (neighborhood.agents_usd). Authored from the plan with the
    settings the AGENTS SOP carries, like the surroundings: time samples don't survive a trip
    through SOP points; the SOP is a preview of time 0."""
    if _is_preview(node, "AGENTS"):   # Preview has no cars or people (and no traffic plan to pay for)
        return
    p = _sop_params(node, "AGENTS")   # read inputs before editableStage (Python LOP rule)
    agents = stage_result(p, "traffic")[1]          # (households, agents): only the stages traffic needs
    grade = stage_result(p, "grade")                # the ground's heights under them
    stage = node.editableStage()
    author_agents(stage, kind, agents, p, prim_path, grade)


def cook_surroundings_lop(node: hou.Node) -> None:
    """Python LOP `surroundings` inside nbhd::usd_export: everything past the map edge,
    authored from the plan with the settings the SURROUNDINGS SOP carries (meshes with a
    colour per face don't survive a trip through SOP points; the SOP is a preview). Ring trees
    reference the repo's library (deep ones its /Lowpoly stand-ins), like the map's trees; write() copies the files
    recorded here and makes the references relative."""
    if _is_preview(node, "SURROUNDINGS"):   # Preview has no surroundings
        return
    p = _sop_params(node, "SURROUNDINGS")   # read inputs before editableStage (Python LOP rule)
    s = stage_result(p, "surroundings")
    stage = node.editableStage()
    author_surroundings(stage, f"/World/{SURROUNDINGS}", s, repo_ref("trees"))
    record_assets(stage, surroundings_files(s))


def cook_house_kit_lop(node: hou.Node) -> None:
    """Python LOP `house_kit` inside nbhd::usd_export (homes layer): labels and colliders on the
    house shells (house_looks), then every window, shutter and door as a labelled instanceable
    reference to its piece's class prim (usd_author). Authored from the plan with
    the settings the HOUSES SOP carries, like the surroundings: nbhd::houses' packed kit is the
    viewport preview of the same items (house_facades.kit_items), and prototypes become references
    to asset files in USD, not SOPs."""
    if _is_preview(node, "HOUSES"):   # Preview's house boxes have no shells to dress and no kit
        return
    p = _sop_params(node, "HOUSES")   # read inputs before editableStage (Python LOP rule)
    houses = stage_result(p, "houses")
    house_lights = stage_result(p, "house_lights")
    stage = node.editableStage()
    if not houses:                                # absent parts are not authored
        return
    from neighborhood.house_looks import author_house_kits, dress_house_materials, dress_house_shells
    dress_house_shells(stage)
    dress_house_materials(stage, {h.lot: h.look for h in houses},
                          lambda house: int(house.GetParent().GetName().split("_")[1]))   # Lot_NNNN/House
    author_house_kits(stage, houses, p.storey_height, house_lights)


# Settings travel down the HDA chain, each HDA adding its own: a SOP carries every setting up to
# its HDA and the defaults for the rest. A LOP that reads a stage depending on a later HDA's
# settings takes them from that later SOP (a superset of its own). YARDS → TREES: the garden
# plants keep out from under the tree crowns, so they depend on the Trees settings; read at the
# YARDS SOP, the trees were the default ones and the plants differed from the manifest's (Dec 8).
SETTINGS_FROM = {"YARDS": "TREES"}


def cook_dressing_lop(node: hou.Node, sop: str = "YARDS") -> None:
    """Python LOPs inside nbhd::usd_export: a material, a semantic label and a collider on every
    ground and dressing mesh on the input stage (neighborhood.usd_looks). `ground_looks` follows
    the yard SOP import (dressing layer); `road_looks` follows the road import (layout layer), so
    the pavement's look is authored in the layer that owns the pavement. `sop` is the export input
    the LOP authors from (YARDS or ROADS): it reads only that one, so it recooks only when it changes.
    Its settings come from SETTINGS_FROM[sop]: the yards' garden plants read the tree crowns
    (plant_beds.crowns_by_lot), and the tree settings join the chain only at Trees, after Yard Layout.
    `road_looks` first authors the roads' extensions past the map edge (usd_author.author_road_extensions),
    so they are dressed with the map's pavement: one owner, one look, continuous st."""
    from neighborhood.usd_looks import dress_ground
    preview = _is_preview(node, sop)   # Preview: no yards plan, props or boundaries (the seconds it skips)
    p = _sop_params(node, SETTINGS_FROM.get(sop, sop))   # read inputs before editableStage (Python LOP rule)
    yards = stage_result(p, "yards") if sop == "YARDS" and not preview else []
    house_lights = stage_result(p, "house_lights") if sop == "YARDS" and not preview else []
    houses = stage_result(p, "houses") if yards else []
    trees = stage_result(p, "trees") if yards else []
    lots = stage_result(p, "lots") if yards else []
    net = stage_result(p, "net") if sop == "ROADS" and not preview else None   # Preview has no surroundings
    wear = None
    if net is not None:     # the pavement's wheel paths, cracks and patches (road_wear), baked like the sky
        from neighborhood.road_wear import write_wear
        wear = write_wear(net, p.seed, REPO_ASSETS, f"{GENERATED}/road_wear")
    streetlights = stage_result(p, "streetlights") if net is not None else []
    pools = _night_pools(p, sop) if p.night_pools and not preview else None
    stage = node.editableStage()
    if net is not None:
        author_road_extensions(stage, prim_path("Roads"), net)
        from neighborhood.night_usd import author_streetlights
        author_streetlights(stage, streetlights)
    dress_ground(stage, p.seed, p.ground_shading, wear, p.ground_normals, pools)
    if not preview:
        author_yard_props(stage, p.seed, yards, houses, p.storey_height, trees, lots)
        from neighborhood.night import drive_lamps
        from neighborhood.night_usd import glow_drive_lamps
        glow_drive_lamps(stage, drive_lamps(yards, house_lights))


def _night_pools(p, sop: str):
    """The night pool maps for a ground LOP (night.py), baked like the sky and the wear: the roads'
    LOP (ROADS: only the street network is known there) bakes the streetlights; the yards' LOP
    every lamp and lit window. Same frame (road_wear's), so the two agree where they meet."""
    from neighborhood import night
    from neighborhood.mtlx_looks import Pools
    net = stage_result(p, "net")
    frame = night.pool_frame(net)
    streetlights = stage_result(p, "streetlights")
    folder = f"{GENERATED}/night"
    if sop == "ROADS":
        fixtures = night.write_pools(frame, night.fixture_lamps(streetlights, [], False), REPO_ASSETS, folder, "pools_streets")
        return Pools(fixtures, None, frame.origin, frame.size)
    house_lights = stage_result(p, "house_lights")
    yards = stage_result(p, "yards")
    fixtures = night.write_pools(frame, night.fixture_lamps(streetlights, house_lights, True, yards), REPO_ASSETS, folder,
                                 "pools_fixtures")
    windows = night.write_pools(frame, night.window_lamps(house_lights), REPO_ASSETS, folder, "pools_windows")
    return Pools(fixtures, windows, frame.origin, frame.size)


def author_yard_props(stage, seed: int, yards, houses=(), storey_height: float = 3.0, trees=(), lots=()) -> None:
    """The yard props a real model replaces and the boundaries built as real geometry (the yard
    SOP leaves both out, yards.solids): props as labelled, instanceable references under their
    lot's Dressing (neighborhood.prop_usd) to the repo's library, boundaries as one mesh per run
    (neighborhood.boundary_usd), and the garden beds' plants as one PointInstancer per lot
    (neighborhood.plant_beds, plant_usd); write() copies the recorded files into the scene folder."""
    from neighborhood import plant_models
    from neighborhood.plant_beds import crowns_by_lot, garden
    from neighborhood.plant_usd import author_plants, author_window_boxes
    from neighborhood.plant_usd import scene_files as plant_files
    from neighborhood import prop_models as pm
    from neighborhood.boundary_geometry import BUILT_KINDS
    from neighborhood.boundary_usd import LOOKS_BY_KEY, author_boundary, texture_files
    from neighborhood.prop_usd import author_props
    from neighborhood.scene import lot_name
    lib = pm.library()
    plib = plant_models.library()
    by_lot = {h.lot: h for h in houses}
    lot_crowns = crowns_by_lot(trees, lots)
    outline = {lot.id: lot.polygon for lot in lots}
    used, mats, planted = set(), {}, set()
    for y in yards:
        h = by_lot.get(y.lot)
        if h is not None and plib.variants:
            g = garden(seed, y, h, storey_height, plib, outline.get(y.lot), lot_crowns.get(y.lot, ()))
            author_window_boxes(stage, prim_path(lot_name(y.lot)), list(g.boxes))
            if author_plants(stage, prim_path(lot_name(y.lot)), list(g.plants), repo_ref("plants")):
                planted |= {q.variant for q in g.plants}
        props = pm.placed(seed, y, lib)
        if props:                                  # absent parts are not authored
            author_props(stage, prim_path(lot_name(y.lot)), props, repo_ref("props"))
            used |= {q.model for q in props}
        for b in y.boundaries:
            if b.kind in BUILT_KINDS:
                author_boundary(stage, y.lot, b, seed, mats, repo_ref)
    if used:
        record_assets(stage, pm.scene_files(used))
    if planted:
        record_assets(stage, plant_files(planted))
    if mats:
        record_assets(stage, texture_files(LOOKS_BY_KEY))
