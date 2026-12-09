"""Cook functions for the Python SOPs inside the nbhd:: HDAs.

Coordinates: the plan is 2D metres (x east, y north). Houdini is Y-up, so a plan point
(x, y) becomes (x, 0, -y): ground on XZ, north towards -Z. The USD export converts
to Z-up.

Parameters: each Python SOP has a string parm `hda_parms` whose Python expression
gathers the enclosing HDA's parameters as JSON. Expressions register dependencies, so
changing any HDA parameter recooks the SOP. (Reading the parent's parms directly from
module code does not: measured, the SOP kept its seed-1 result after seed changed to 7.)

Prim attribute `name` holds each piece's USD path below /World (from neighborhood.scene),
so the export can import it as-is and the manifest uses the same names.

Plan data travels between HDAs as the detail attribute `layout_params` (JSON of
LayoutParams). Each stage re-runs the earlier, deterministic plan steps it needs from
those parameters, so a stage's output always matches its input.
"""
from __future__ import annotations

import dataclasses
import importlib
import json

import hou
import numpy as np
from shapely.geometry import Point

import neighborhood.cameras
import neighborhood.environment
import neighborhood.exr
import neighborhood.fit
import neighborhood.geom
import neighborhood.grade
import neighborhood.ground
import neighborhood.houses
import neighborhood.lots
import neighborhood.params
import neighborhood.placement
import neighborhood.preview
import neighborhood.plan
import neighborhood.rng
import neighborhood.road_graph
import neighborhood.curbs
import neighborhood.scene
import neighborhood.sky
import neighborhood.streets
import neighborhood.street_edge
import neighborhood.trees
import neighborhood.surroundings
import neighborhood.mobility
import neighborhood.traffic
import neighborhood.yards
from neighborhood.geom import signed_area
from neighborhood.grade import CURB_REVEAL, road_z, slope_z, split_at_edge_ramp, split_graded, surface_z, with_ramp_points
from neighborhood.params import LayoutParams
from neighborhood.house_details import built_shells
from neighborhood.houses import wall_boxes
from neighborhood.house_facades import KIT, kit_items
from neighborhood.kit_pieces import color as kit_color, parts as kit_parts
from neighborhood.plan import plan_stages, stage_result
from neighborhood.scene import kit_item_name, curb_return_name, marking_name, camera_name, terrain_name, culdesac_name, house_name, lot_name, road_name, zone_name, dressing_name
from neighborhood.streets import (MARKING_LIFT, MARKING_ZONE, StreetNetwork, curb_returns, flat_triangles,
                                  map_box, road_markings, surface_points)
from neighborhood.yards import solids
from neighborhood.street_edge import CURB_HEIGHT
from neighborhood.environment import gl_preview_exposure
from neighborhood.curbs import BELOW, CLOSED, PROFILE_IDS, PROFILES
from neighborhood.ground import KINDS
from neighborhood.lots import _ccw
from shapely.geometry import Polygon
from neighborhood.mobility import NETWORK_COLORS, car_footprint
from neighborhood.traffic import PERSON_RADIUS
from neighborhood.surroundings import house_footprint, near_trees

PARAMS_ATTRIB = "layout_params"
STAGE_ATTRIB = "nbhd_stage"
# "preview" or "full": NBHD Streets' Detail menu, passed down the chain with the settings. In
# preview each HDA's `detail` switch shows its `preview` SOP (cook_preview) instead of the full
# build, so the full branch doesn't cook; the export refuses to write a preview.
DETAIL_ATTRIB = "nbhd_detail"
PREVIEW, FULL = "preview", "full"


def reload_code() -> None:
    """Pick up edits to the Python files without restarting Houdini (HDA "Reload code" button)."""
    import neighborhood.plan_checks
    import neighborhood.usd_author
    import neighborhood.usd_canonical
    import neighborhood.usd_checks
    import neighborhood_houdini.export
    import neighborhood_houdini.sops as me
    neighborhood.plan.clear_plan_cache()   # drop plans built by the old code, also for anything still holding the old make_plan
    for mod in (neighborhood.geom, neighborhood.fit, neighborhood.params, neighborhood.rng, neighborhood.streets, neighborhood.road_graph, neighborhood.street_edge,
                neighborhood.lots, neighborhood.placement, neighborhood.preview, neighborhood.houses, neighborhood.yards, neighborhood.ground, neighborhood.trees, neighborhood.mobility, neighborhood.traffic, neighborhood.cameras, neighborhood.exr, neighborhood.sky, neighborhood.environment, neighborhood.surroundings, neighborhood.grade, neighborhood.curbs, neighborhood.plan, neighborhood.plan_checks, neighborhood.scene, neighborhood.usd_author, neighborhood.usd_canonical, neighborhood.usd_checks, me,   # dependencies first
                neighborhood_houdini.export):
        importlib.reload(mod)


def _hpos(p) -> tuple[float, float, float]:
    return (p[0], 0.0, -p[1])


SKIRT_DEPTH = CURB_REVEAL + BELOW   # metres a verge piece's skirt drops: past the road, so no lower neighbour shows a gap
HDA_PARMS = "hda_parms"
HDA_PARMS_EXPR = ("import json\nreturn json.dumps({p.name(): p.evalAsString() "
                  "for p in hou.pwd().parent().parms()}, sort_keys=True)")


def params_from_node(sop: hou.Node, base: dict | None = None) -> LayoutParams:
    """LayoutParams from the enclosing HDA's parameters (same names), on top of `base`.

    Read through the SOP's own `hda_parms` parm (see module doc) so the dependency is tracked.
    """
    parm = sop.parm(HDA_PARMS)
    if parm is None:
        raise hou.NodeError(f"Missing '{HDA_PARMS}' parm (python expression: {HDA_PARMS_EXPR!r}).")
    hda = json.loads(parm.evalAsString() or "{}")
    values = dict(base or {})
    for f in dataclasses.fields(LayoutParams):
        if f.name not in hda:
            continue
        kind = type(f.default)
        raw = {"on": "1", "off": "0"}.get(hda[f.name], hda[f.name])   # toggles read as on/off
        values[f.name] = raw if kind is str else kind(float(raw))
    try:
        return LayoutParams.from_dict(values)
    except ValueError as e:
        raise hou.NodeError(str(e))


def _set_params(geo: hou.Geometry, p: LayoutParams, node: hou.Node) -> None:
    """The settings for downstream HDAs, which HDA made this geometry (STAGE_ATTRIB:
    e.g. "trees" for nbhd::trees) so the export can tell a miswired input, and the detail
    level (DETAIL_ATTRIB) the chain is cooking at."""
    for name in (PARAMS_ATTRIB, STAGE_ATTRIB, DETAIL_ATTRIB):
        if geo.findGlobalAttrib(name) is None:
            geo.addAttrib(hou.attribType.Global, name, "")
    geo.setGlobalAttribValue(PARAMS_ATTRIB, json.dumps(p.to_dict(), sort_keys=True))
    geo.setGlobalAttribValue(STAGE_ATTRIB, node.parent().type().nameComponents()[2])
    geo.setGlobalAttribValue(DETAIL_ATTRIB, detail_of(node))


def detail_of(node: hou.Node) -> str:
    """The chain's detail level as seen by a SOP inside an nbhd HDA: NBHD Streets' own Detail
    menu (read through hda_parms, so changing it recooks), else what its input carries.
    An input from before this attribute existed counts as full."""
    hda = json.loads(node.parm(HDA_PARMS).evalAsString() or "{}") if node.parm(HDA_PARMS) else {}
    if "detail" in hda:
        return hda["detail"]
    inputs = node.inputs()
    src = inputs[0].geometry() if inputs and inputs[0] is not None else None
    if src is not None and src.findGlobalAttrib(DETAIL_ATTRIB) is not None:
        return src.attribValue(DETAIL_ATTRIB) or FULL
    return FULL


def _hda_setting(node: hou.Node, name: str) -> str:
    """A display-only HDA parameter (not a LayoutParams field), read through `hda_parms`
    like the others so changing it recooks."""
    return json.loads(node.parm(HDA_PARMS).evalAsString() or "{}")[name]


def _attribs(geo: hou.Geometry, kind, defaults: dict) -> None:
    for name, default in defaults.items():
        if geo.findPrimAttrib(name) is None and kind == hou.attribType.Prim:
            geo.addAttrib(kind, name, default)
        elif geo.findPointAttrib(name) is None and kind == hou.attribType.Point:
            geo.addAttrib(kind, name, default)


def _polyline(geo: hou.Geometry, pts, closed: bool, height: float = 0.0, z_of=None) -> hou.Prim:
    """Open curve, or closed polygon facing up (+Y), `height` above the ground plane, or above
    `z_of(xs, ys)` (heights for arrays of plan points, e.g. grade.road_z) where given.

    Measured: a plan outline that is counter-clockwise (x east, y north) faces -Y once
    mapped to (x, 0, -y). So closed outlines are written clockwise in plan terms.
    """
    pts = list(pts)
    if closed and len(pts) > 1 and pts[0] == pts[-1]:
        pts = pts[:-1]
    if closed and signed_area(pts) > 0:
        pts.reverse()
    if z_of is not None:
        zs = z_of(np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
        points = geo.createPoints([(p[0], float(z) + height, -p[1]) for p, z in zip(pts, zs)])
    else:
        points = geo.createPoints([(x, y + height, z) for x, y, z in (_hpos(p) for p in pts)])
    poly = geo.createPolygon(is_closed=closed)
    for pt in points:
        poly.addVertex(pt)
    return poly


MAP_HALF_X, MAP_HALF_Y = "map_half_x", "map_half_y"   # detail: the map's half size (metres, plan x and y)


def write_streets(geo: hou.Geometry, net: StreetNetwork) -> None:
    """Road centrelines (group roads), disc centres (point group bulbs: cul-de-sacs and road
    joints, each with pscale = radius and road_class, copied onto its disc), block outlines
    (group blocks), the curb returns as finished up-facing triangles (group returns, one
    name per corner), and the painted lines as triangles MARKING_LIFT above the road (group
    markings, with their own surface and zone; they join the surface after road_tags).
    Every point stands at the road's height (grade.road_z: a curb below the verge, rising to the
    ring roads at the map edge), so the sweeps and copies built from them do too."""
    half = (net.width / 2, net.depth / 2)

    def rz(xs, ys):
        return road_z(half, xs, ys)
    _attribs(geo, hou.attribType.Prim, {"name": "", "road_id": -1, "road_class": "", "width": 0.0,
                                        "block_id": -1, "pattern": "", "surface": "", "zone": ""})
    _attribs(geo, hou.attribType.Point, {"pscale": 1.0, "name": "", "road_class": ""})
    for name, v in ((MAP_HALF_X, half[0]), (MAP_HALF_Y, half[1])):   # the HDA clips the road ribbon here
        geo.addAttrib(hou.attribType.Global, name, 0.0)
        geo.setGlobalAttribValue(name, float(v))
    roads, blocks = geo.createPrimGroup("roads"), geo.createPrimGroup("blocks")
    returns, markings = geo.createPrimGroup("returns"), geo.createPrimGroup("markings")
    bulbs = geo.createPointGroup("bulbs")
    for rd in net.roads:
        # Run on past the map edge where the road leaves it (the HDA clips the ribbon at the map box,
        # so it meets the edge flush, as lots.road_surface does).
        pts = rd.points if rd.closed else surface_points(net, rd, rd.width / 2)
        poly = _polyline(geo, with_ramp_points(pts, half), rd.closed, z_of=rz)
        poly.setAttribValue("name", road_name(rd.id))
        poly.setAttribValue("road_id", rd.id)
        poly.setAttribValue("road_class", rd.cls)
        poly.setAttribValue("width", rd.width)
        poly.setAttribValue("block_id", -1 if rd.block is None else rd.block)
        for v in poly.vertices():
            v.point().setAttribValue("pscale", rd.width)   # sweep scales the unit ribbon by pscale
        roads.add(poly)
    for b in net.blocks:
        poly = _polyline(geo, b.polygon, True)
        poly.setAttribValue("block_id", b.id)
        poly.setAttribValue("pattern", b.pattern)
        blocks.add(poly)
    for i, p in enumerate(net.bulbs):
        pt = geo.createPoint()
        pt.setPosition((p[0], float(rz(p[0], p[1])), -p[1]))
        pt.setAttribValue("pscale", net.bulb_radius)
        pt.setAttribValue("name", culdesac_name(i))   # copied onto the disc's primitive
        pt.setAttribValue("road_class", "culdesac_bulb")
        bulbs.add(pt)
    for i, fill in enumerate(curb_returns(net)):
        for tri in flat_triangles(fill):
            poly = _polyline(geo, tri, True, z_of=rz)
            poly.setAttribValue("name", curb_return_name(i))
            poly.setAttribValue("road_class", "curb_return")
            returns.add(poly)
    for mk in road_markings(net):
        for piece in [q for p_ in mk.polygons for q in split_at_edge_ramp(p_, half)]:
            for tri in flat_triangles(piece):
                poly = _polyline(geo, tri, True, MARKING_LIFT, z_of=rz)
                poly.setAttribValue("name", marking_name(mk.road, mk.kind))
                poly.setAttribValue("road_id", mk.road)
                poly.setAttribValue("road_class", "marking")
                poly.setAttribValue("surface", mk.surface)
                poly.setAttribValue("zone", MARKING_ZONE)
                markings.add(poly)


def cook_road_heights(node: hou.Node) -> None:
    """Python SOP inside nbhd::streets, after the map clips: every point of the swept road ribbon
    takes grade.road_z at its own position. The sweep keeps each cross-section level at its
    centreline point's height, so where a road crosses the edge rise at a slant one side sat up
    to ~16 mm off the surface (and off the ring extensions at the map edge, ROAD_LIFT)."""
    geo = node.geometry()
    half = (geo.attribValue(MAP_HALF_X), geo.attribValue(MAP_HALF_Y))
    p = np.asarray(geo.pointFloatAttribValues("P"), dtype=float).reshape(-1, 3)
    if len(p):
        p[:, 1] = road_z(half, p[:, 0], -p[:, 2])        # Houdini (x, y up, z) = plan (x, z, -y)
        geo.setPointFloatAttribValuesFromString("P", p.astype(np.float32).tobytes())


def cook_streets(node: hou.Node) -> None:
    """Python SOP inside nbhd::streets. Checks run on export only (neighborhood.plan_checks)."""
    p = params_from_node(node)
    net = stage_result(p, "net")
    geo = node.geometry()
    write_streets(geo, net)
    _set_params(geo, p, node)


def _upstream_params(node: hou.Node, what: str) -> LayoutParams:
    """Settings from the input's layout_params, with this HDA's own parameters on top."""
    inputs = node.inputs()
    if not inputs or inputs[0] is None:
        raise hou.NodeError(f"Connect the {what} output.")
    src = inputs[0].geometry()
    if src.findGlobalAttrib(PARAMS_ATTRIB) is None:
        raise hou.NodeError(f"Input has no '{PARAMS_ATTRIB}' detail attribute: connect {what}.")
    return params_from_node(node, json.loads(src.attribValue(PARAMS_ATTRIB)))


def _vec(p) -> tuple[float, float, float]:
    """Plan direction → Houdini direction (same mapping as points)."""
    return (p[0], 0.0, -p[1])


def cook_placement(node: hou.Node) -> None:
    """Python SOP inside nbhd::house_placement: footprints, driveways, detached garages and buildable areas."""
    p = _upstream_params(node, "NBHD Lots")
    r = plan_stages(p, ("net", "lots", "placements"))
    net, lots, placements = r["net"], r["lots"], r["placements"]

    geo = node.geometry()
    geo.clear()
    _attribs(geo, hou.attribType.Prim, {"lot_id": -1, "style": "", "garage_side": "", "setback": 0.0,
                                        "width": 0.0, "depth": 0.0, "no_house_reason": "", "garage_kind": ""})
    geo.addAttrib(hou.attribType.Prim, "facing", (0.0, 0.0, 0.0))
    groups = {g: geo.createPrimGroup(g) for g in ("footprints", "drives", "garages", "buildable")}
    for pl in placements:
        parts = [("buildable", pl.buildable)]
        if pl.footprint:
            parts += [("footprints", pl.footprint), ("drives", pl.drive), ("garages", pl.garage)]
        for group, outline in parts:
            if not outline:
                continue
            prim = _polyline(geo, outline, True)
            prim.setAttribValue("lot_id", pl.lot)
            prim.setAttribValue("style", pl.style)
            prim.setAttribValue("garage_side", pl.garage_side)
            prim.setAttribValue("setback", pl.setback)
            prim.setAttribValue("width", pl.width)
            prim.setAttribValue("depth", pl.depth)
            prim.setAttribValue("facing", _vec(pl.facing))
            prim.setAttribValue("no_house_reason", pl.reason)
            prim.setAttribValue("garage_kind", pl.garage_kind)
            groups[group].add(prim)
    _set_params(geo, p, node)


def cook_houses(node: hou.Node) -> None:
    """Python SOP inside nbhd::houses.

    - One outline per part, facing up, in the group `footprints`, with eave_height: the walls
      node extrudes these (a porch's is its deck).
    - Everything above the eaves as finished closed shells (neighborhood.house_details.built_shells):
      roof slabs, gable ends, porch posts; and the details (neighborhood.house_details: chimneys,
      the Tudor's stone base and half-timber). Not in `footprints`, so the extrude leaves them alone.
    Every prim has name = <house>/Walls or <house>/Roof (one USD mesh each), lot_id, style, Cd and
    house_surface = wall | trim | roof | stone (the export binds a material per surface; house_looks. Not
    `surface`: that primvar marks yard ground for usd_looks).
    - One point per kit item (neighborhood.house_facades), in the group `kit`: kit = the piece,
      N = the way it faces, up, name = <house>/Kit/<piece>_NNN, lot_id. The HDA copies the pieces onto them.
    """
    p = _upstream_params(node, "NBHD House Placement")
    houses = stage_result(p, "houses")

    geo = node.geometry()
    geo.clear()
    _attribs(geo, hou.attribType.Prim, {"name": "", "lot_id": -1, "style": "", "house_surface": "", "eave_height": 0.0})
    geo.addAttrib(hou.attribType.Prim, "Cd", (1.0, 1.0, 1.0))
    footprints = geo.createPrimGroup("footprints")

    def tag(prim, h, part, surface, colour):
        prim.setAttribValue("name", f"{house_name(h.lot)}/{part}")
        prim.setAttribValue("lot_id", h.lot)
        prim.setAttribValue("style", h.style)
        prim.setAttribValue("house_surface", surface)
        prim.setAttribValue("Cd", colour)

    for h in houses:
        for outline, height, surface, colour in wall_boxes(h):
            prim = _polyline(geo, outline, True)
            tag(prim, h, "Walls", surface, colour)
            prim.setAttribValue("eave_height", height)
            footprints.add(prim)
        for part, surface, colour, shell in built_shells(h, p.storey_height, p.seed):
            for i, face in enumerate(shell):     # surface: the shell's, or one per face (roof slabs)
                tag(_face(geo, face), h, part, surface if isinstance(surface, str) else surface[i], colour)

    _attribs(geo, hou.attribType.Point, {"kit": "", "name": "", "lot_id": -1})
    geo.addAttrib(hou.attribType.Point, "N", (0.0, 0.0, 0.0))
    geo.addAttrib(hou.attribType.Point, "up", (0.0, 1.0, 0.0))
    kit = geo.createPointGroup("kit")
    for h in houses:
        for i, item in enumerate(kit_items(h, p.storey_height)):
            x, y, z = item.position
            pt = geo.createPoint()
            pt.setPosition((x, z, -y))                     # Z-up plan → Houdini Y-up
            pt.setAttribValue("N", (item.facing[0], 0.0, -item.facing[1]))
            pt.setAttribValue("kit", item.piece)
            pt.setAttribValue("name", kit_item_name(h.lot, item.piece, i))
            pt.setAttribValue("lot_id", h.lot)
            kit.add(pt)
    _set_params(geo, p, node)


def cook_house_kit(node: hou.Node) -> None:
    """Python SOP inside nbhd::houses: the kit's pieces for the viewport, one box per part from
    neighborhood.kit_pieces (the same parts scripts/assets/build_house_kit.py models into the USD
    assets; the HDA bevels them after this node). Each piece faces +Z with its width along +X
    and its bottom-centre at the origin (Copy to Points turns +Z to the item's N).
    Prim attributes: kit = the piece (matched to the items' kit), part, Cd."""
    geo = node.geometry()
    geo.clear()
    _attribs(geo, hou.attribType.Prim, {"kit": "", "part": ""})
    geo.addAttrib(hou.attribType.Prim, "Cd", (1.0, 1.0, 1.0))
    for name in KIT:
        for b in kit_parts(name):
            # piece frame (x out, y along, z up) -> Houdini (X along, Y up, Z out)
            corners = [(y, z, x) for y in b.y for z in b.z for x in b.x]
            pts = [geo.createPoint() for _ in corners]
            for pt, c in zip(pts, corners):
                pt.setPosition(c)
            for quad in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
                poly = geo.createPolygon()
                for k in reversed(quad):          # Houdini's front face is clockwise
                    poly.addVertex(pts[k])
                poly.setAttribValue("kit", name)
                poly.setAttribValue("part", b.part)
                poly.setAttribValue("Cd", kit_color(name, b.part))


def _face(geo: hou.Geometry, face) -> hou.Prim:
    """A Z-up face, counter-clockwise seen from outside, as a Houdini polygon facing the same way.

    Houdini's front side is the clockwise one, and (x, y, z) → (x, z, -y) is a rotation, so the
    order is reversed (as `_polyline` does for outlines)."""
    poly = geo.createPolygon()
    for pt in geo.createPoints([(x, z, -y) for x, y, z in reversed(face)]):
        poly.addVertex(pt)
    return poly


def cook_yards(node: hou.Node) -> None:
    """Python SOP inside nbhd::yard_layout: each lot's ground as zone polygons, facing up,
    plus the ground no lot or road owns (Terrain/Verge/Road_NNN/{Curb, GrassStrip, Sidewalk},
    Terrain/OpenSpace/...; lot_id -1), plus what stands on the yards (walls, fences, hedges,
    the mailbox) as flat outlines.

    name = <lot>/Ground/<zone> or <lot>/Dressing/<thing> (pieces sharing a name become one
    mesh), with lot_id, zone (FrontLawn, Curb, Frontage, ...), surface (lawn, asphalt, a
    boundary kind, ...), height and Cd. The export derives each mesh's material and semantic
    label from zone and surface (neighborhood.usd_looks). Prims in group `raised` (dressing)
    are extruded `height` up by the HDA's polyextrude; the rest lie on the ground.

    Heights come from neighborhood.grade: drive aprons and curb ramps slope down to the road
    (their vertices at grade.surface_z; a drive is cut where its slope changes). Curbs, gutters
    and shoulders aren't outlines: they are runs along the road edge (open curves, group
    `curb_runs`, at the road's height, point `scale` = the section's across/up scale, prim
    `profile` = its cross-section's index) that the HDA sweeps with the cross-sections in group
    `curb_profiles` (curbs.PROFILES, in the XY plane, point `grime`). Verge grass and sidewalks
    are in group `skirted`: the HDA drops a skirt `skirt` metres down their outlines, so where
    the ground beside them is lower (a ramp, an apron, a lowered curb) no gap shows.
    """
    p = _upstream_params(node, "NBHD Houses")
    r = plan_stages(p, ("yards", "ground", "grade", "curbs"))
    grade = r["grade"]

    geo = node.geometry()
    geo.clear()
    _attribs(geo, hou.attribType.Prim, {"name": "", "lot_id": -1, "zone": "", "surface": "",
                                         "height": 0.0, "heading": 0.0})
    geo.addAttrib(hou.attribType.Prim, "Cd", (1.0, 1.0, 1.0))
    _attribs(geo, hou.attribType.Prim, {"profile": -1, "skirt": 0.0})
    geo.addAttrib(hou.attribType.Point, "scale", (1.0, 1.0, 1.0))
    _attribs(geo, hou.attribType.Point, {"grime": 1.0})
    raised, skirted = geo.createPrimGroup("raised"), geo.createPrimGroup("skirted")
    runs_group, profiles = geo.createPrimGroup("curb_runs"), geo.createPrimGroup("curb_profiles")

    def graded(xs, ys):
        return surface_z(grade, xs, ys)

    def add(outline, name, lot_id, zone, surface, color, height=0.0, base=0.0, heading=0.0, z_of=None):
        prim = _polyline(geo, outline, True, z_of=z_of)
        if base:   # a solid that starts above the ground (an umbrella's canopy); Houdini is Y-up
            for v in prim.vertices():
                x, _, z = v.point().position()
                v.point().setPosition((x, base, z))
        for k, v in (("name", name), ("lot_id", lot_id), ("zone", zone), ("surface", surface),
                     ("Cd", color), ("height", height), ("heading", heading)):
            prim.setAttribValue(k, v)
        if height > 0:
            raised.add(prim)
        return prim

    from neighborhood.boundary_geometry import BUILT_KINDS
    from neighborhood.prop_models import modelled_kinds
    modelled = modelled_kinds() | BUILT_KINDS   # real props and boundaries: authored by the export, not raised here
    for yard in r["yards"]:
        for z in yard.zones:
            for piece in z.polygons:
                if z.name == "Drive":          # the apron slopes across the verge
                    for part in split_graded(Polygon(piece), grade):
                        add(_ccw(part), zone_name(yard.lot, z.name), yard.lot, z.name, z.kind, z.color,
                            heading=z.heading, z_of=graded)
                else:
                    add(piece, zone_name(yard.lot, z.name), yard.lot, z.name, z.kind, z.color, heading=z.heading)
        for s in solids(yard, modelled):
            for outline in s.outlines:
                add(outline, dressing_name(yard.lot, s.name), yard.lot, s.name, s.kind, s.color, s.height, s.base)
    for piece in r["ground"]:          # verges and open space: Terrain/Verge/Road_007/GrassStrip, ...
        if piece.zone in ("Curb", "Shoulder"):
            continue                   # swept from their runs, below
        for outline in piece.polygons:
            prim = add(outline, terrain_name(piece.name), -1, piece.zone, piece.kind, piece.color,
                       z_of=slope_z(grade, Polygon(outline))
                       if piece.zone == "Ramp" else None)
            if piece.zone in ("GrassStrip", "Sidewalk"):
                prim.setAttribValue("skirt", SKIRT_DEPTH)
                skirted.add(prim)
    colours = {p_.name: p_.color for p_ in r["ground"]}
    for run in r["curbs"]:
        line = geo.createPolygon(is_closed=False)
        pts = geo.createPoints([(x, z + run.lift, -y) for x, y, z in run.points])
        for pt, (a, u) in zip(pts, run.scale):
            pt.setAttribValue("scale", (a, u, 1.0))
            line.addVertex(pt)
        color = colours.get(run.name, KINDS[run.zone][1] if run.zone in ("Gutter", "Shoulder") else KINDS["Sidewalk" if run.surface == "concrete" else "Curb"][1])
        for k, v in (("name", terrain_name(run.name)), ("lot_id", -1), ("zone", run.zone), ("surface", run.surface),
                     ("Cd", color), ("profile", PROFILE_IDS[run.profile])):
            line.setAttribValue(k, v)
        runs_group.add(line)
    for name, section in PROFILES.items():  # cross-sections in the XY plane, in PROFILE_IDS order
        line = geo.createPolygon(is_closed=name in CLOSED)
        for u, v, grime in section:
            pt = geo.createPoint()
            pt.setPosition((u, v, 0.0))
            pt.setAttribValue("grime", grime)
            line.addVertex(pt)
        line.setAttribValue("profile", PROFILE_IDS[name])
        profiles.add(line)
    _set_params(geo, p, node)


def cook_trees(node: hou.Node) -> None:
    """Python SOP inside nbhd::trees: one point per tree at its trunk base.

    Point attributes the export's `trees` LOP reads: species and variant (the library
    model), scale (uniform), yaw, lean, lean_dir (degrees); also shape (Broadleaf,
    Conifer), height, crown_diameter (metres), kind (street, yard, woods, parkland), zone
    (the prim it stands in), and pscale = crown radius for viewing.
    """
    p = _upstream_params(node, "NBHD Yard Layout")
    trees = stage_result(p, "trees")
    geo = node.geometry()
    geo.clear()
    _attribs(geo, hou.attribType.Point, {"shape": "", "kind": "", "zone": "", "height": 0.0,
                                         "crown_diameter": 0.0, "pscale": 0.0, "species": "", "variant": 0,
                                         "scale": 1.0, "yaw": 0.0, "lean": 0.0, "lean_dir": 0.0,
                                         "tint": (1.0, 1.0, 1.0)})
    for t in trees:
        pt = geo.createPoint()
        pt.setPosition(_hpos(t.position))
        for name, value in (("species", t.species), ("variant", t.variant), ("scale", t.scale), ("yaw", t.yaw_deg),
                            ("lean", t.lean_deg), ("lean_dir", t.lean_dir_deg), ("tint", t.tint)):
            pt.setAttribValue(name, value)
        pt.setAttribValue("shape", t.shape)
        pt.setAttribValue("kind", t.kind)
        pt.setAttribValue("zone", t.zone)
        pt.setAttribValue("height", t.height)
        pt.setAttribValue("crown_diameter", t.crown_diameter)
        pt.setAttribValue("pscale", t.crown_diameter / 2)
    _set_params(geo, p, node)


def cook_cars_people(node: hou.Node) -> None:
    """Python SOP inside nbhd::cars_people.

    Data (always there; the export's `cars` and `people` LOPs read it): one point per agent
    at its position (time 0) with name (prim name), kind (car | person), state (parked |
    driving | walking), heading (degrees, counter-clockwise from +x in the Z-up world),
    paint (body or shirt colour) and owner (household lot, -1 = through traffic). The paint
    isn't called Cd: a point Cd would override the face colours of everything merged with
    this node (houses, yards) with white.

    Drawing, chosen by the HDA's Show menu (agents | networks | both); never read downstream:
    - group `footprints`: each car's outline (its class's length x width) and each person's circle, in their paint;
    - group `network`: lanes, turns, walks and crossings as lines (prim attribute `edge_kind`;
      off-map turnarounds included), and parking slots as outlines (edge_kind `slot`),
      coloured by kind (mobility.NETWORK_COLORS).
    Drawing colours are prim Cd, like the other HDAs.
    """
    p = _upstream_params(node, "NBHD Trees")
    show = _hda_setting(node, "show")
    r = plan_stages(p, ("mobility", "traffic"))
    m = r["mobility"]
    agents = r["traffic"][1]
    geo = node.geometry()
    geo.clear()
    _attribs(geo, hou.attribType.Point, {"name": "", "kind": "", "state": "", "heading": 0.0, "owner": -1})
    geo.addAttrib(hou.attribType.Point, "paint", (1.0, 1.0, 1.0))
    geo.addAttrib(hou.attribType.Prim, "Cd", (1.0, 1.0, 1.0))
    _attribs(geo, hou.attribType.Prim, {"edge_kind": ""})
    for a in agents:
        pt = geo.createPoint()
        pt.setPosition(_hpos(a.position))
        pt.setAttribValue("name", a.name)
        pt.setAttribValue("kind", a.kind)
        pt.setAttribValue("state", a.state)
        pt.setAttribValue("heading", a.heading)
        pt.setAttribValue("owner", -1 if a.owner is None else a.owner)
        pt.setAttribValue("paint", a.color)

    def outline(pts, closed, colour, group, kind=""):
        line = _polyline(geo, pts, closed)
        line.setAttribValue("Cd", colour)
        line.setAttribValue("edge_kind", kind)
        group.add(line)

    if show in ("agents", "both"):
        footprints = geo.createPrimGroup("footprints")
        for a in agents:
            shape = car_footprint(a.position, a.heading, *a.size) if a.kind == "car" else Point(a.position).buffer(PERSON_RADIUS, 4)
            outline(shape.exterior.coords, True, a.color, footprints)
    if show in ("networks", "both"):
        network = geo.createPrimGroup("network")
        for kind, pts in [(e.kind, e.points) for e in m.edges] + [(w.kind, w.points) for w in m.walks]:
            outline(pts, False, NETWORK_COLORS[kind], network, kind)
        for s in m.slots:
            ring = list(car_footprint(s.position, s.heading, s.length).exterior.coords)
            outline(ring, False, NETWORK_COLORS["slot"], network, "slot")   # open ring: an outline, not a face
    _set_params(geo, p, node)


def cook_cameras(node: hou.Node) -> None:
    """Python SOP inside nbhd::cameras: one open line per camera, from the lens to its aim
    point on the ground, so mounts and aims can be seen on the houses.

    Prim attributes the export's `cameras` LOP reads: name = <lot>/Cameras/<camera>,
    lot_id, camera (FrontDoor, Drive, Back), xform (row-major 4×4 in the Z-up USD world,
    looking down -Z), focal_length and aperture (millimetres), sensor (preset key: its lens
    model). For the viewport: coverage
    (share of its guarded area seen, 0..1) and clear (metres free in front of the lens).
    """
    p = _upstream_params(node, "NBHD Cars & People")
    # Preview has no cameras: placing them needs the yard layout (~5 s for seed 7), the cost
    # Preview exists to skip. Cook Full Build places them.
    cameras = [] if detail_of(node) == PREVIEW else stage_result(p, "cameras")
    geo = node.geometry()
    geo.clear()
    _attribs(geo, hou.attribType.Prim, {"name": "", "lot_id": -1, "camera": "", "focal_length": 0.0,
                                         "sensor": "", "coverage": 0.0, "clear": 0.0})
    geo.addAttrib(hou.attribType.Prim, "xform", (0.0,) * 16)
    geo.addAttrib(hou.attribType.Prim, "aperture", (0.0, 0.0))
    for c in cameras:
        line = geo.createPolygon(is_closed=False)
        for x, y, z in (c.position, c.target):
            line.addVertex(geo.createPoint())
            line.vertices()[-1].point().setPosition((x, z, -y))   # Z-up world → Houdini Y-up
        line.setAttribValue("name", camera_name(c.lot, c.name))
        line.setAttribValue("lot_id", c.lot)
        line.setAttribValue("camera", c.name)
        line.setAttribValue("xform", c.matrix)
        line.setAttribValue("focal_length", c.focal_length_mm)
        line.setAttribValue("aperture", c.aperture_mm)
        line.setAttribValue("sensor", c.sensor)
        line.setAttribValue("coverage", c.coverage)
        line.setAttribValue("clear", c.clear)
    _set_params(geo, p, node)


def cook_surroundings(node: hou.Node) -> None:
    """Python SOP inside nbhd::surroundings: a preview of what lies past the map edge. The
    export's `surroundings` LOP authors the USD straight from the plan (meshes with a colour
    per face and two instancers), so nothing downstream reads this geometry but the settings.

    Drawn: Ground, TreeLine and the road extensions as polygons (prim Cd: their own colour,
    before haze; prim `name`); ring houses as footprint outlines in their wall colour; ring
    trees as points (point attributes shape, species, variant, height, crown_diameter, and
    near: 1 = a library model, 0 = a proxy)."""
    p = _upstream_params(node, "NBHD Environment")
    s = stage_result(p, "surroundings")
    geo = node.geometry()
    geo.clear()
    geo.addAttrib(hou.attribType.Prim, "Cd", (0.5, 0.5, 0.5))
    _attribs(geo, hou.attribType.Prim, {"name": ""})
    _attribs(geo, hou.attribType.Point, {"shape": "", "species": "", "variant": 0, "near": 0, "height": 0.0,
                                         "crown_diameter": 0.0})
    for surf in [s.ground, s.tree_line] + list(s.roads):
        pts = geo.createPoints([(x, z, -y) for x, y, z in surf.points])   # Z-up plan → Houdini Y-up
        for k, face in enumerate(surf.faces):
            poly = geo.createPolygon()
            for i in reversed(face):            # the plan's counter-clockwise faces up once mirrored into Y-up
                poly.addVertex(pts[i])
            poly.setAttribValue("name", f"Surroundings/{surf.name}")
            if surf.colors:
                poly.setAttribValue("Cd", surf.face_color(k))   # prim Cd: a point Cd would override the merge's colours
    for h in s.houses:
        line = _polyline(geo, house_footprint(h).exterior.coords, True)
        line.setAttribValue("Cd", h.wall_color)
        line.setAttribValue("name", "Surroundings/Houses")
    near = {id(t) for t in near_trees(s)}
    for t in s.trees:
        pt = geo.createPoint()
        pt.setPosition(_hpos(t.position))
        pt.setAttribValue("shape", t.shape)
        pt.setAttribValue("species", t.species)
        pt.setAttribValue("variant", t.variant)
        pt.setAttribValue("near", int(id(t) in near))
        pt.setAttribValue("height", t.height)
        pt.setAttribValue("crown_diameter", t.crown_diameter)
    _set_params(geo, p, node)


def cook_environment(node: hou.Node) -> None:
    """Python SOP inside nbhd::environment: no geometry, only detail attributes the export's
    light LOPs read: sun_up, sun_r (Euler XYZ, Z-up world), sun_intensity, sun_color,
    sun_angle, sky_intensity, and the viewport-only exposures for Houdini GL: preview_exposure
    (the sky) and preview_sun_exposure (the sun; GL draws distant lights darker, see
    environment.GL_DISTANT_STOPS). The sky's image and haze colour are authored by the export's
    `sky_look` LOP (export.cook_sky_look_lop)."""
    p = _upstream_params(node, "NBHD Cameras")
    env = stage_result(p, "environment")
    geo = node.geometry()
    geo.clear()
    values = {"sun_up": int(env.sun_rotate_xyz_deg is not None),
              "sun_r": tuple(env.sun_rotate_xyz_deg or (0.0, 0.0, 0.0)),
              "sun_intensity": env.sun_intensity, "sun_color": env.sun_color, "sun_angle": env.sun_angle_deg,
              "sky_intensity": env.sky_intensity,
              "preview_exposure": round(gl_preview_exposure(env.exposure_ev100, "dome"), 3),
              "preview_sun_exposure": round(gl_preview_exposure(env.exposure_ev100, "distant"), 3)}
    for name, value in values.items():
        geo.addAttrib(hou.attribType.Global, name, value)
        geo.setGlobalAttribValue(name, value)
    _set_params(geo, p, node)


def cook_lots(node: hou.Node) -> None:
    """Python SOP inside nbhd::lots: lot outlines (group lots) and driveways (group access)."""
    inputs = node.inputs()
    if not inputs or inputs[0] is None:
        raise hou.NodeError("Connect the Streets output.")
    src = inputs[0].geometry()
    if src.findGlobalAttrib(PARAMS_ATTRIB) is None:
        raise hou.NodeError(f"Input has no '{PARAMS_ATTRIB}' detail attribute: connect nbhd::streets.")
    p = params_from_node(node, json.loads(src.attribValue(PARAMS_ATTRIB)))
    r = plan_stages(p, ("net", "lots"))
    net, lots = r["net"], r["lots"]

    geo = node.geometry()
    geo.clear()   # a Python SOP starts from a copy of its input (the street plan); output lots only
    _attribs(geo, hou.attribType.Prim, {"name": "", "lot_id": -1, "lot_kind": "", "block_id": -1, "road_id": -1,
                                        "area": 0.0, "frontage": 0.0})
    lot_group, access_group = geo.createPrimGroup("lots"), geo.createPrimGroup("access")
    for lot in lots:
        poly = _polyline(geo, lot.polygon, True)
        drive = _polyline(geo, lot.access, False)
        for prim in (poly, drive):
            prim.setAttribValue("lot_id", lot.id)
            prim.setAttribValue("lot_kind", lot.kind)
            prim.setAttribValue("block_id", -1 if lot.block is None else lot.block)
            prim.setAttribValue("road_id", lot.road)
        poly.setAttribValue("name", lot_name(lot.id))   # the outline; its ground is exported as Yard Layout's zones
        poly.setAttribValue("area", lot.area)
        poly.setAttribValue("frontage", lot.frontage)
        lot_group.add(poly)
        access_group.add(drive)
    _set_params(geo, p, node)


# --- Preview (NBHD Streets' Detail = Preview) ---------------------------------------------------
# Each HDA's `preview` Python SOP calls cook_preview; its `detail` switch shows it instead of
# the full build. Proxies come from the cheap plan stages only, so a seed or settings change
# re-plans just what it needs and draws in well under the full build's time. Colours are prim Cd
# (a point Cd would override the merge's other colours).

PREVIEW_ROAD = (0.35, 0.35, 0.37)
PREVIEW_BLOCK = (0.55, 0.62, 0.45)
# Heights that keep the preview's flat layers apart: lot and placement outlines lie at 0, so
# block fill goes under them and road ribbons over them (coplanar faces z-fight in the viewport).
BLOCK_LIFT, ROAD_LIFT = -0.10, 0.10


def cook_preview(node: hou.Node) -> None:
    """Python SOP `preview` inside an nbhd HDA: that HDA's proxy, plus the settings and detail
    level for the next HDA (same attributes as the full build)."""
    stage = node.parent().type().nameComponents()[2]
    if stage == "streets":
        p = params_from_node(node)
    else:
        p = _upstream_params(node, "the NBHD chain")
    geo = node.geometry()
    geo.clear()
    geo.addAttrib(hou.attribType.Prim, "Cd", (1.0, 1.0, 1.0))
    _attribs(geo, hou.attribType.Prim, {"name": ""})
    draw = _PREVIEW.get(stage)
    if draw is not None:
        draw(geo, p)
    _set_params(geo, p, node)


def _preview_streets(geo: hou.Geometry, p: LayoutParams) -> None:
    """Road surfaces as flat ribbons (each centreline widened to its width, plus the
    cul-de-sac discs), and block outlines. No curb returns, markings or joints."""
    from shapely.geometry import LineString
    net = stage_result(p, "net")
    world = map_box(net)
    for rd in net.roads:
        line = LineString(rd.points if rd.closed else surface_points(net, rd, rd.width / 2))
        if line.length == 0:
            continue
        shape = line.buffer(rd.width / 2, cap_style=2, join_style=2, mitre_limit=3.0).intersection(world)
        for poly in getattr(shape, "geoms", [shape]):
            # a loop road's ribbon is a ring: triangles keep its hole open (one face can't)
            faces = flat_triangles(poly) if poly.interiors else [list(poly.exterior.coords)]
            for face in faces:
                prim = _polyline(geo, face, True, ROAD_LIFT)
                prim.setAttribValue("Cd", PREVIEW_ROAD)
                prim.setAttribValue("name", road_name(rd.id))
    for i, c in enumerate(net.bulbs):
        prim = _polyline(geo, Point(c).buffer(net.bulb_radius, 8).exterior.coords, True, ROAD_LIFT)
        prim.setAttribValue("Cd", PREVIEW_ROAD)
        prim.setAttribValue("name", culdesac_name(i))
    for i, b in enumerate(net.blocks):
        prim = _polyline(geo, b.polygon, True, BLOCK_LIFT)
        prim.setAttribValue("Cd", PREVIEW_BLOCK)
        prim.setAttribValue("name", f"PreviewBlocks/Block_{i:03d}")   # unnamed, the SOP import made /World/mesh_0


def _preview_houses(geo: hou.Geometry, p: LayoutParams) -> None:
    """One closed box per house part: its footprint extruded to its eave height (a porch to
    its deck), in the wall or trim colour. No roofs or windows."""
    for h in stage_result(p, "houses"):
        for outline, height, _surface, colour in wall_boxes(h):
            for face in _prism(outline, height):
                prim = _face(geo, face)
                prim.setAttribValue("Cd", colour)
                prim.setAttribValue("name", f"{house_name(h.lot)}/Walls")


def _prism(outline, height: float):
    """Faces (Z-up, counter-clockwise seen from outside) of `outline` extruded `height` up."""
    ring = list(outline)
    if len(ring) > 1 and ring[0] == ring[-1]:
        ring = ring[:-1]
    if signed_area(ring) < 0:
        ring.reverse()
    top = [(x, y, height) for x, y in ring]
    faces = [top]
    for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1]):
        faces.append([(x0, y0, 0.0), (x1, y1, 0.0), (x1, y1, height), (x0, y0, height)])
    return faces


# Tree stand-ins (neighborhood.preview): NOT the final placement; a grey-green so they don't pass
# for the real trees. Crown (diameter, height above ground) per kind, metres.


STAND_IN_COLOURS = {"trunk": (0.36, 0.27, 0.18), "crown": (0.36, 0.50, 0.30)}
STAND_IN_POSITIONS, STAND_IN_KINDS = "stand_in_positions", "stand_in_kinds"


def _preview_trees(geo: hou.Geometry, p: LayoutParams) -> None:
    """Tree stand-ins from the streets and lots alone (neighborhood.preview.tree_stand_ins): woods
    on a jittered grid at Woods Spacing, street trees along the verges at Street Tree Share, each a
    low-poly tree (neighborhood.preview.stand_in_shape) standing on the ground, named
    Preview/TreeStandIns/<kind>. Built with whole-array calls, not per point. The positions and
    kinds are also kept as detail arrays, from which the export instances the same shapes. The
    real trees need the yard layout (about 9 s for seed 7) and appear with Cook Full Build."""
    r = plan_stages(p, ("net", "lots"))
    trees = neighborhood.preview.tree_stand_ins(r["net"], r["lots"], p)
    shapes = {k: neighborhood.preview.stand_in_shape(k) for k in neighborhood.preview.STAND_IN_SIZE}
    positions, polys, colours, names = [], [], [], []
    for t in trees:
        pts, counts, idx, parts = shapes[t.kind]
        base = len(positions)
        x0, y0 = t.position
        positions.extend((x0 + x, z, -(y0 + y)) for x, y, z in pts)      # Z-up plan → Houdini Y-up
        at = 0
        for n, part in zip(counts, parts):
            polys.append(tuple(base + i for i in reversed(idx[at:at + n])))   # Houdini fronts wind clockwise
            at += n
            colours.extend(STAND_IN_COLOURS[part])
            names.append(f"Preview/TreeStandIns/{t.kind}")
    if polys:                     # the trees' proxy is alone in its geometry, so whole-array sets fit
        geo.createPoints(positions)
        geo.createPolygons(polys)
        geo.setPrimFloatAttribValues("Cd", colours)
        geo.setPrimStringAttribValues("name", names)
    geo.addArrayAttrib(hou.attribType.Global, STAND_IN_POSITIONS, hou.attribData.Float, 1)
    geo.addArrayAttrib(hou.attribType.Global, STAND_IN_KINDS, hou.attribData.String, 1)
    geo.setGlobalAttribValue(STAND_IN_POSITIONS, [c for t in trees for c in t.position])
    geo.setGlobalAttribValue(STAND_IN_KINDS, [t.kind for t in trees])


_PREVIEW = {"streets": _preview_streets, "houses": _preview_houses, "trees": _preview_trees}
