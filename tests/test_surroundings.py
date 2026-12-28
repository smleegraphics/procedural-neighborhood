"""Surroundings: the rings past the map edge (docs/PLAN.md §4.4). Plain Python, no Houdini."""
import dataclasses
import math

import pytest
from pxr import Sdf

from neighborhood.grade import RING_ROAD_Z
from neighborhood.params import LayoutParams
from neighborhood.surroundings import (FAR, RING_SPECIES, TREE_LINE, Surroundings, check_surroundings, deep_trees,
                                       edge_distance, edge_view_share, haze_weight, near_trees, plan_surroundings)
from neighborhood.surroundings import FOREST_COLOR, GROUND_DROP, GRASS_COLOR
from neighborhood.trees import library
from conftest import fresh_stages, seed_cases, stages


def plan(seed=7, **kw):
    return stages(LayoutParams(seed=seed, **kw), "surroundings", "cameras")


@pytest.mark.parametrize("network, seed", seed_cases((1, 4, 7, 9)))   # grouped with the other modules' plans
def test_valid_for_many_layouts(network, seed):
    p = plan(seed, road_network=network)
    assert check_surroundings(p.net, p.surroundings, p.cameras, p.params) == []


def test_deterministic():
    a, b = plan(7).surroundings, fresh_stages(LayoutParams(seed=7), "surroundings").surroundings
    assert a == b


def test_no_camera_sees_past_the_world():
    """Today's measured problem: most cameras saw past the map edge. With the surroundings, none do."""
    p = plan(7)
    half = p.surroundings.half_size
    before = [edge_view_share(c, None, half, samples=12) for c in p.cameras]
    after = [edge_view_share(c, p.surroundings, half, samples=12) for c in p.cameras]
    assert sum(x > 0 for x in before) > len(p.cameras) / 2
    assert max(after) == 0


@pytest.mark.parametrize("seed", [7, 3])
def test_every_road_meeting_the_edge_runs_on_without_a_gap_or_overlap(seed):
    """Each extension runs on past the tree line, and together with the map's own road surface it
    paves the road across the map edge with no gap (cars' corners would leave the pavement) and
    no overlap (two coplanar faces flicker), however the map road ends at the edge."""
    import shapely
    from shapely.geometry import LineString, Polygon
    from neighborhood.lots import road_surface
    from neighborhood.surroundings import road_ends
    p = plan(seed) if seed == 7 else stages(LayoutParams(seed=seed, road_network="mainline"), "surroundings")
    s, net = p.surroundings, p.net
    pave = road_surface(net)
    hw, hd = s.half_size
    assert s.roads
    for r, (_, _, end, u, width) in zip(s.roads, road_ends(net, (hw, hd))):
        faces = [Polygon([r.points[i][:2] for i in f]) for f in r.faces]
        ext = shapely.union_all(faces)
        assert max(edge_distance(x, y, s.half_size) for x, y, _ in r.points) > TREE_LINE
        assert ext.intersection(pave).area < 0.01, r.name                    # rounding only
        across = LineString([(end[0] - 10 * u[0], end[1] - 10 * u[1]), (end[0] + 10 * u[0], end[1] + 10 * u[1])])
        band = across.buffer(width / 2 - 0.05, cap_style="flat")             # the road across the edge
        gap = band.difference(shapely.union_all([pave, ext]).buffer(0.01))
        assert gap.area < 0.01, (r.name, gap.area)


def test_ground_reaches_far_and_hills_rise():
    p = plan(7)
    s = p.surroundings
    outer = s.ground.points[-len(s.angles):]
    assert min(edge_distance(x, y, s.half_size) for x, y, _ in outer) >= FAR - 1
    assert max(z for *_, z in outer) > 0.5 * p.params.hill_height
    flat = [z for x, y, z in s.ground.points if edge_distance(x, y, s.half_size) <= TREE_LINE + 10]
    assert max(flat) == -GROUND_DROP          # just below map level: the road extensions lie flush with the map roads, above it
    assert all(z == RING_ROAD_Z for r in s.roads for *_, z in r.points)


def test_haze_weight_grows_with_distance_and_colours_stay_unhazed():
    """The haze colour is the environment's (a material input); the surroundings carry only
    their own colours and a weight that grows with distance, so a time change never touches them."""
    p = plan(7)
    s, half = p.surroundings, p.surroundings.half_size
    assert 0 < haze_weight(100, p.params, half) < haze_weight(4000, p.params, half) < 1
    g = s.ground
    by_d = sorted(zip((edge_distance(x, y, half) for x, y, _ in g.points), g.haze))
    assert by_d[0][1] < by_d[-1][1]
    assert set(g.colors) == {GRASS_COLOR, FOREST_COLOR} and set(s.tree_line.colors) == {FOREST_COLOR}


def test_time_of_day_does_not_touch_the_surroundings():
    """No environment input: a different hour or cloud cover reuses the cached surroundings."""
    from neighborhood.plan import STAGES
    assert STAGES["surroundings"].inputs == ("net",)
    assert plan(7, hour=9).surroundings == plan(7, hour=18, cloud_cover=0.6).surroundings


def test_ring_trees_are_library_models_split_near_and_deep():
    p = plan(7, surroundings_near=120.0)            # the default (400 m) makes every ring tree a full one
    s = p.surroundings
    near, deep = near_trees(s), deep_trees(s)
    assert len(near) + len(deep) == len(s.trees) and near and deep
    assert max(edge_distance(*t.position, s.half_size) for t in near) <= s.near
    assert min(edge_distance(*t.position, s.half_size) for t in deep) > s.near
    assert {t.species for t in s.trees} == set(RING_SPECIES)
    assert len({(t.species, t.variant) for t in s.trees}) > len(RING_SPECIES)   # variants vary
    lib = library()
    assert all(abs(t.scale - t.height / lib[t.species][t.variant].height) < 1e-3 for t in s.trees)
    wider = plan(7, surroundings_near=200.0).surroundings
    assert len(near_trees(wider)) > len(near) and wider.trees == s.trees    # only the split moves


def test_ring_tree_spots_draw_from_their_own_streams():
    """12d: each grid row draws from its own stream and every spot draws the same numbers whether
    it's kept or not, so a sparser ring keeps the same trees where it keeps any."""
    dense = {t.zone: t.position for t in plan(7, ring_tree_cover=0.9).surroundings.trees}
    sparse = {t.zone: t.position for t in plan(7, ring_tree_cover=0.3).surroundings.trees}
    assert sparse and set(sparse) < set(dense)
    assert all(dense[k] == pos for k, pos in sparse.items())


def test_instanced_extent_matches_what_usd_computes():
    """instanced_extent gives the box USD composes for the same instancer (local prototypes,
    so composing here reads no file): lean and yaw, uniform scale, two prototypes."""
    from pxr import Gf, Usd, UsdGeom, Vt
    from neighborhood.usd_author import instanced_extent
    from neighborhood.variety import Pick, orientation
    boxes = [((-2.0, -1.0, 0.0), (2.0, 1.0, 5.0)), ((-0.5, -3.0, -0.2), (0.5, 3.0, 9.0))]
    rows = [(0, (10.0, -4.0, 0.3), 1.3, orientation(Pick("Oak", 0, 0, 37.0, 1.3, 6.0, 120.0))),
            (1, (-7.0, 2.0, -0.1), 0.8, orientation(Pick("Oak", 0, 0, 200.0, 0.8, 4.0, 15.0))),
            (0, (3.0, 9.0, 1.0), 1.0, orientation(Pick("Oak", 0, 0, 0.0, 1.0, 0.0, 0.0)))]
    st = Usd.Stage.CreateInMemory()
    inst = UsdGeom.PointInstancer.Define(st, "/I")
    for i, (lo, hi) in enumerate(boxes):
        c = UsdGeom.Cube.Define(st, f"/I/P{i}")
        c.AddTranslateOp().Set(Gf.Vec3d(*[(a + b) / 2 for a, b in zip(lo, hi)]))
        c.AddScaleOp().Set(Gf.Vec3f(*[(b - a) / 2 for a, b in zip(lo, hi)]))
    inst.CreatePrototypesRel().SetTargets(["/I/P0", "/I/P1"])
    inst.CreateProtoIndicesAttr([r[0] for r in rows])
    inst.CreatePositionsAttr(Vt.Vec3fArray([Gf.Vec3f(*r[1]) for r in rows]))
    inst.CreateScalesAttr(Vt.Vec3fArray([Gf.Vec3f(r[2], r[2], r[2]) for r in rows]))
    inst.CreateOrientationsAttr(Vt.QuathArray([Gf.Quath(r[3][0], Gf.Vec3h(*r[3][1:])) for r in rows]))
    t = Usd.TimeCode.Default()
    want = inst.ComputeExtentAtTime(t, t)
    got = instanced_extent([boxes[r[0]] for r in rows], [r[1] for r in rows], [r[2] for r in rows], [r[3] for r in rows])
    assert all(abs(g - w) < 1e-4 for gv, wv in zip(got, want) for g, w in zip(gv, wv)), (got, want)


def test_ring_extents_do_not_come_from_the_tree_files():
    """The ring instancers' extents are the same whether or not the referenced tree files exist:
    they come from the boxes recorded at build time (library.json), not from composing every model,
    which once spun for 34 min inside pxr under parallel tests (docs/HURDLES.md)."""
    from pxr import Usd, UsdGeom
    from neighborhood.scene_assets import repo_ref
    from neighborhood.usd_author import author_surroundings

    def extents(trees):
        st = Usd.Stage.CreateInMemory()
        author_surroundings(st, "/World/Surroundings", plan(7, surroundings_near=120.0).surroundings, trees)
        return {n: UsdGeom.PointInstancer(st.GetPrimAtPath(f"/World/Surroundings/{n}")).GetExtentAttr().Get()
                for n in ("Trees", "DeepTrees")}

    real = extents(repo_ref("trees"))
    assert all(e and e[1][2] > e[0][2] + 10 for e in real.values()), real    # trees tens of metres tall
    assert extents("./no_such_trees") == real

def test_settings_change_the_rings():
    flat = plan(7, hill_height=0.0).surroundings
    assert max(z for *_, z in flat.ground.points) == -GROUND_DROP
    sparse, dense = plan(7, ring_tree_cover=0.2).surroundings, plan(7, ring_tree_cover=0.9).surroundings
    assert len(sparse.trees) < len(dense.trees)


# --- planted faults: the check must catch each ----------------------------------------

def _broken(**change) -> tuple:
    p = plan(7)
    return p, dataclasses.replace(p.surroundings, **change)


def test_check_catches_a_low_tree_line():
    p, s = _broken()
    s = dataclasses.replace(s, band_tops=[1.0] * len(s.band_tops))
    problems = check_surroundings(p.net, s, p.cameras, p.params)
    assert any("isn't taller than the highest camera" in x for x in problems)
    assert any("cameras see past the surroundings" in x for x in problems)


def test_check_catches_a_missing_road_extension():
    p = plan(7)
    s = dataclasses.replace(p.surroundings, roads=p.surroundings.roads[1:])
    assert any("doesn't run on" in x for x in check_surroundings(p.net, s, p.cameras, p.params))


def test_check_catches_ground_that_stops_short():
    p = plan(7)
    g = p.surroundings.ground
    s = dataclasses.replace(p.surroundings, ground=dataclasses.replace(g, points=[(x * 0.5, y * 0.5, z) for x, y, z in g.points]))
    problems = check_surroundings(p.net, s, p.cameras, p.params)
    assert any("stops short" in x or "not on the map edge" in x for x in problems)


def test_check_catches_a_tree_on_a_road():
    p = plan(7)
    s = p.surroundings
    road = s.roads[0]
    mid = tuple((a + b) / 2 for a, b in zip(road.points[0][:2], road.points[2][:2]))   # centre of the strip
    t = dataclasses.replace(s.trees[0], position=(mid[0] + (road.points[1][0] - road.points[0][0]) * 0.3,
                                                 mid[1] + (road.points[1][1] - road.points[0][1]) * 0.3))
    s = dataclasses.replace(s, trees=[t] + s.trees[1:])
    assert any("ring tree" in x for x in check_surroundings(p.net, s, p.cameras, p.params))


def test_check_catches_a_house_on_the_map():
    p = plan(7)
    s = p.surroundings
    h = dataclasses.replace(s.houses[0], position=(0.0, 0.0))
    s = dataclasses.replace(s, houses=[h] + s.houses[1:])
    assert any("on the map or a road" in x for x in check_surroundings(p.net, s, p.cameras, p.params))


def test_time_of_day_leaves_the_surroundings_layer_byte_identical(tmp_path):
    """Haze is a material input environment.usda sets: a different hour or cloud cover writes the same
    surroundings.usdc; a surroundings setting (haze_distance) does change it."""
    from pxr import Usd
    from neighborhood.usd_author import author_surroundings

    def layer(name, **kw):
        path = tmp_path / f"{name}.usdc"
        st = Usd.Stage.CreateNew(str(path))
        author_surroundings(st, "/World/Surroundings", plan(7, **kw).surroundings, "./trees")
        st.GetRootLayer().Save()
        return path.read_bytes()
    assert layer("h9", hour=9.0) == layer("h18", hour=18.0) == layer("h13o", hour=13.0, cloud_cover=1.0)
    assert layer("h18b", hour=18.0, haze_distance=3000.0) != layer("h18c", hour=18.0)


def test_each_road_extension_has_a_paved_turning_circle_clear_of_trees_and_houses():
    """Through traffic turns round in a cul-de-sac-sized disc on each road extension
    (surroundings.turning_circle): paved, net.exit_turnaround past the map edge, inside the full
    ring trees, and with no ring tree or ring house on it or within the verge."""
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union
    from neighborhood.surroundings import VERGE, house_footprint, road_ends, turning_circle
    p = plan(7)
    s = p.surroundings
    paved = unary_union([Polygon([r.points[i][:2] for i in f]) for r in s.roads for f in r.faces])
    ends = road_ends(p.net, s.half_size)
    assert ends
    for _, _, end, u, _ in ends:
        c = turning_circle(end, u, p.net)
        assert math.dist(end, c) == pytest.approx(p.net.exit_turnaround, abs=1e-6)     # along the road's axis
        disc = Point(c).buffer(p.net.bulb_radius - 0.05, 32)
        assert paved.contains(disc)
        assert 0 < min(edge_distance(x, y, s.half_size) for x, y in disc.exterior.coords)
        assert max(edge_distance(x, y, s.half_size) for x, y in disc.exterior.coords) < s.near
        keep_out = disc.buffer(VERGE - 0.1)
        assert not any(keep_out.contains(Point(t.position)) for t in s.trees)
        assert not any(keep_out.intersects(house_footprint(h)) for h in s.houses)



@pytest.mark.parametrize("surroundings_first", [True, False])
def test_the_environment_layer_sets_the_haze_colour_whatever_the_layer_order(tmp_path, surroundings_first):
    """environment.usda owns haze_color (an over on the Hazed material): it wins whether the
    surroundings layer is stronger (the export's order) or weaker; without it the fallback holds."""
    from pxr import Gf, Usd, UsdShade
    from neighborhood.scene import HAZED
    from neighborhood.usd_author import HAZE_DEFAULT, HAZE_INPUT, author_surroundings
    surr = Usd.Stage.CreateNew(str(tmp_path / "surroundings.usdc"))
    author_surroundings(surr, "/World/Surroundings", plan(7).surroundings, "./trees")
    surr.GetRootLayer().Save()
    env = Usd.Stage.CreateNew(str(tmp_path / "environment.usda"))
    sky = Gf.Vec3f(0.9, 0.6, 0.4)
    UsdShade.Material(env.OverridePrim(f"/World/{HAZED}")).CreateInput(HAZE_INPUT, Sdf.ValueTypeNames.Color3f).Set(sky)
    env.GetRootLayer().Save()
    order = ["./surroundings.usdc", "./environment.usda"]
    scene = Usd.Stage.CreateNew(str(tmp_path / "scene.usda"))
    scene.GetRootLayer().subLayerPaths = order if surroundings_first else order[::-1]
    haze = UsdShade.Material(scene.GetPrimAtPath(f"/World/{HAZED}")).GetInput(HAZE_INPUT)
    assert haze.Get() == sky
    alone = Usd.Stage.Open(str(tmp_path / "surroundings.usdc"))
    assert UsdShade.Material(alone.GetPrimAtPath(f"/World/{HAZED}")).GetInput(HAZE_INPUT).Get() == Gf.Vec3f(*HAZE_DEFAULT)


def test_exit_turnaround_moves_the_disc_and_is_checked():
    """One setting (NBHD Streets' Exit Turnaround, carried on the street network) places every
    turning circle; out of the road's reach is a failed check, past the full ring trees a warning."""
    from neighborhood.surroundings import (ROAD_RUN, road_ends, turnaround_problems, turnaround_warnings,
                                           turning_circle)
    near = plan(7, exit_turnaround=40.0)
    end, u = road_ends(near.net, near.surroundings.half_size)[0][2:4]
    assert math.dist(end, turning_circle(end, u, near.net)) == pytest.approx(40.0, abs=1e-6)
    assert check_surroundings(near.net, near.surroundings, near.cameras, near.params) == []
    assert turnaround_warnings(plan(7).net, LayoutParams().surroundings_near) == []      # the defaults agree
    assert turnaround_warnings(near.net, 50.0)                    # its disc reaches 52 m, past a 50 m band
    far = dataclasses.replace(near.net, exit_turnaround=ROAD_RUN)
    assert turnaround_problems(far) and turnaround_problems(near.net) == []


def test_extension_markings_carry_the_roads_lines_up_to_the_turning_circle():
    """Marked roads (streets.MARKED) keep their painted lines past the edge, the same kinds, and
    stop before the turning circle; unmarked (local) roads get none."""
    from shapely.geometry import Point
    from neighborhood.streets import MARKED
    from neighborhood.surroundings import extension_markings, road_ends, turning_circle
    p = plan(7)
    net = p.net
    marks = {name: (surface, pieces) for name, surface, pieces in extension_markings(net)}
    cls = {rd.id: rd.cls for rd in net.roads}
    for rid, tag, end, u, width in road_ends(net, p.surroundings.half_size):
        kinds = {n.rsplit("_", 1)[1].lower() for n in marks if n.startswith(f"Extensions/Markings/Road_{rid:03d}_{tag}_")}
        assert kinds == set(MARKED[cls[rid]])
        disc = Point(turning_circle(end, u, net)).buffer(net.bulb_radius)
        for n, (_, pieces) in marks.items():
            if n.startswith(f"Extensions/Markings/Road_{rid:03d}_{tag}_"):
                assert all(not pc.intersects(disc) and pc.area > 0 for pc in pieces)


def test_the_tree_line_is_the_ring_trees_leaves_at_their_calibrated_colour():
    """The tree line stands in for the ring's trees from afar: the luminance of their calibrated
    leaves (oak 0.139, spruce 0.095), mixed as the ring plants them, within 5%. v0's flat colour was 2.3x."""
    from neighborhood.surroundings import CONIFER_SHARE
    from neighborhood.texture_sets import luminance
    from neighborhood.tree_library import SPECIES
    want = (1 - CONIFER_SHARE) * SPECIES["Oak"].leaf_albedo + CONIFER_SHARE * SPECIES["Spruce"].leaf_albedo
    assert luminance(FOREST_COLOR) == pytest.approx(want, rel=0.05)
    r, g, b = FOREST_COLOR
    assert g > r > b


def test_the_ground_splits_at_the_tree_line_into_lawn_and_far_ground():
    """split_ground: the mid ring inside the tree line (Ground, no colour or haze: the lawn
    material's) and the hills behind it (FarGround, hazed), sharing the tree-line ring's points,
    together exactly the planned ground's faces."""
    from neighborhood.surroundings import split_ground
    s = plan(7).surroundings
    n = len(s.angles)
    near, far = split_ground(s.ground, n)
    assert (near.name, far.name) == ("Ground", "FarGround")
    assert len(near.faces) + len(far.faces) == len(s.ground.faces)
    assert near.colors is None and near.haze is None and far.colors and far.haze
    d = lambda pts: [edge_distance(x, y, s.half_size) for x, y, _ in pts]
    assert max(d(near.points)) == pytest.approx(TREE_LINE, abs=1e-2)
    assert min(d(far.points)) == pytest.approx(TREE_LINE, abs=1e-2)
    assert near.points[-n:] == far.points[:n]                     # the shared ring: no gap at the join
    faces = lambda surf: {tuple(surf.points[i] for i in f) for f in surf.faces}
    assert faces(near) | faces(far) == faces(s.ground)
    assert {z for *_, z in near.points} == {-GROUND_DROP}             # flat: the hills start past it


def test_the_mid_ring_ground_wears_the_maps_lawn():
    """The ground inside the tree line is bound by path to the map's open-space grass material
    (the one dress_ground authors for the map; not a copy), with st at the lawn's texel density
    (one repeat per tile, world metres), a tint, the terrain label and no collider. Composed with
    a layer holding the map's lawn, the binding resolves to that one material."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    from neighborhood.usd_author import author_surroundings
    from neighborhood.usd_looks import LOOKS, dress_ground, get_label
    from neighborhood.yard_textures import SURFACE_MATERIALS, TEXTURE_SETS
    surr = Usd.Stage.CreateInMemory()
    author_surroundings(surr, "/World/Surroundings", plan(7).surroundings, "./trees")
    g = surr.GetPrimAtPath("/World/Surroundings/Ground")
    lawn = f"{LOOKS}/Mtlx_{SURFACE_MATERIALS['grass'][0].name}"
    assert [str(t) for t in UsdShade.MaterialBindingAPI(g).GetDirectBindingRel().GetTargets()] == [lawn]
    assert not surr.GetPrimAtPath(lawn)                               # defined only in the map's layers
    assert get_label(g) == ["terrain"] and not g.HasAPI(UsdPhysics.CollisionAPI)
    assert UsdGeom.PrimvarsAPI(g).GetPrimvar("tint")
    pts = np.asarray(UsdGeom.Mesh(g).GetPointsAttr().Get(), dtype=np.float64)[:, :2]
    st = np.asarray(UsdGeom.PrimvarsAPI(g).GetPrimvar("st").Get(), dtype=np.float64)
    tile = np.asarray(TEXTURE_SETS[SURFACE_MATERIALS["grass"][0].sets[0]].tile)
    per_m = (st - st[0]) * tile - (pts - pts[0])
    assert np.abs(per_m).max() < 0.05                                 # 1 repeat per tile metres: the lawn's density
    far = surr.GetPrimAtPath("/World/Surroundings/FarGround")
    assert UsdShade.MaterialBindingAPI(far).ComputeBoundMaterial()[0].GetPath() == Sdf.Path("/World/Surroundings/Looks/Hazed")

    # Composed with a map layer whose open space dress_ground dressed: one material, resolved.
    root = Usd.Stage.CreateInMemory()
    m = UsdGeom.Mesh.Define(root, "/World/Terrain/OpenSpace/Block_001")
    m.GetPointsAttr().Set([(0, 0, 0), (1, 0, 0), (1, 1, 0)])
    m.GetFaceVertexCountsAttr().Set([3]); m.GetFaceVertexIndicesAttr().Set([0, 1, 2])
    from pxr import Vt
    for name, v in (("zone", "OpenSpace"), ("surface", "grass")):
        UsdGeom.PrimvarsAPI(m).CreatePrimvar(name, Sdf.ValueTypeNames.StringArray, UsdGeom.Tokens.uniform).Set(Vt.StringArray([v]))
    dress_ground(root, seed=7)
    scene = Usd.Stage.CreateInMemory()
    scene.GetRootLayer().subLayerPaths = [surr.GetRootLayer().identifier, root.GetRootLayer().identifier]
    mats = {str(UsdShade.MaterialBindingAPI(scene.GetPrimAtPath(p)).ComputeBoundMaterial()[0].GetPath())
            for p in ("/World/Surroundings/Ground", "/World/Terrain/OpenSpace/Block_001")}
    assert mats == {lawn}
