"""Ground looks: every surface Yard Layout can write has a material, every zone a label, and
dressing a stage gives each ground mesh its material, label and collider."""
import math

import pytest
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from neighborhood.ground import KINDS, LABELS as GROUND_LABELS
from neighborhood.params import LayoutParams
from neighborhood.usd_looks import (LABEL_ATTR, LABEL_SCHEMA, LOOKS, SURFACE_LOOKS, dress_ground, get_label,
                                    label_for, look_problems)
from neighborhood.yards import BOUNDARIES, FINISHES, PROPS, SURFACES, ZONES, solids
from conftest import stages


def test_every_surface_has_a_look_and_every_zone_a_label():
    surfaces = set(SURFACES) | {k[0] for k in KINDS.values()} | set(BOUNDARIES) | set(PROPS) | set(FINISHES)
    assert surfaces <= set(SURFACE_LOOKS)
    for zone, surface in ZONES.items():
        assert label_for(zone, surface)
    for zone in GROUND_LABELS:
        assert label_for(zone, KINDS[zone][0])
    for kind, b in BOUNDARIES.items():
        assert label_for("Frontage", kind) == b.label


def test_every_planned_zone_and_solid_gets_a_label():
    plan = stages(LayoutParams(seed=7), "yards", "ground")
    for y in plan.yards:
        for z in y.zones:
            assert label_for(z.name, z.kind)
        for s in solids(y):
            assert label_for(s.name, s.kind) == s.label
    for p in plan.ground:
        assert label_for(p.zone, p.kind)


def _mesh(stage, path, zone, surface):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0)])
    m.CreateFaceVertexCountsAttr([3])
    m.CreateFaceVertexIndicesAttr([0, 1, 2])
    pv = UsdGeom.PrimvarsAPI(m)
    pv.CreatePrimvar("zone", Sdf.ValueTypeNames.StringArray, UsdGeom.Tokens.uniform).Set(Vt.StringArray([zone]))
    pv.CreatePrimvar("surface", Sdf.ValueTypeNames.StringArray, UsdGeom.Tokens.uniform).Set(Vt.StringArray([surface]))
    return m.GetPrim()


def test_dress_ground_binds_labels_and_collides():
    stage = Usd.Stage.CreateInMemory()
    a = _mesh(stage, "/World/Lots/Lot_0001/Ground/Pool", "Pool", "water")
    b = _mesh(stage, "/World/Lots/Lot_0001/Dressing/Frontage", "Frontage", "picket_fence")
    c = _mesh(stage, "/World/Terrain/Verge/Road_000/Curb", "Curb", "granite")
    assert len(look_problems(stage)) == 9          # each mesh: no material, no label, no collider
    used = dress_ground(stage)
    assert used == {"water": 1, "picket_fence": 1, "granite": 1}
    assert look_problems(stage) == []
    assert get_label(a) == ["pool"] and get_label(b) == ["fence"] and get_label(c) == ["curb"]
    mat, _ = UsdShade.MaterialBindingAPI(a).ComputeBoundMaterial()
    assert mat.GetPath() == Sdf.Path(f"{LOOKS}/Water")
    assert a.HasAPI(UsdPhysics.CollisionAPI)
    # Only the surfaces used get a material; the label is the documented schema + attribute.
    assert sorted(c.GetName() for c in stage.GetPrimAtPath(LOOKS).GetChildren()) == ["Granite", "PicketFence", "Water"]
    text = stage.GetRootLayer().ExportToString()
    assert f'"{LABEL_SCHEMA}"' in text and f"token[] {LABEL_ATTR} = [\"curb\"]" in text


def test_look_problems_catch_a_wrong_material():
    stage = Usd.Stage.CreateInMemory()
    a = _mesh(stage, "/World/Lots/Lot_0001/Ground/Pool", "Pool", "water")
    _mesh(stage, "/World/Terrain/Verge/Road_000/Curb", "Curb", "granite")
    dress_ground(stage)
    UsdShade.MaterialBindingAPI(a).Bind(UsdShade.Material(stage.GetPrimAtPath(f"{LOOKS}/Granite")))
    assert any("bound to" in m for m in look_problems(stage))


def test_textured_material_wires_colour_normal_roughness_and_records_files():
    from pxr import Usd, UsdShade
    from neighborhood.scene_assets import recorded_assets
    from neighborhood.usd_looks import TextureSet, author_textured
    stage = Usd.Stage.CreateInMemory()
    tex = TextureSet("g_c.jpg", "g_n.jpg", "g_r.jpg", (2.0, 2.0), (0.2, 0.3, 0.1), (0.8, 1.0), (0.1, 0.5), True, 0.28)
    mat = author_textured(stage, "/World/Looks/Ground/Lawn_Grass001", tex, "Grass001", "yards/textures", "yards",
                          tint=(1.1, 0.9, 1.0))
    surf = UsdShade.Shader(stage.GetPrimAtPath("/World/Looks/Ground/Lawn_Grass001/Surface"))
    color = UsdShade.Shader(stage.GetPrimAtPath("/World/Looks/Ground/Lawn_Grass001/Color"))
    normal = UsdShade.Shader(stage.GetPrimAtPath("/World/Looks/Ground/Lawn_Grass001/Normal"))
    assert surf.GetInput("diffuseColor").GetConnectedSources()[0][0].source.GetPath() == color.GetPath()
    assert tuple(color.GetInput("scale").Get()) == pytest.approx((1.1, 0.9, 1.0, 1.0))
    assert color.GetInput("sourceColorSpace").Get() == "sRGB"
    assert normal.GetInput("sourceColorSpace").Get() == "raw"
    assert tuple(normal.GetInput("bias").Get()) == (-1, -1, -1, 0)
    from neighborhood.scene_assets import REPO_ASSETS
    assert color.GetInput("file").Get().path == str(REPO_ASSETS / "yards/textures/Grass001/g_c.jpg")
    assert recorded_assets(stage) == {f"assets/textures/yards/Grass001/{f}": f"yards/textures/Grass001/{f}"
                                      for f in ("g_c.jpg", "g_n.jpg", "g_r.jpg")}
    assert mat.GetSurfaceOutput().HasConnectedSource()


def _lot_mesh(stage, path, zone, surface, lot, dx):
    prim = _mesh(stage, path, zone, surface)
    UsdGeom.Mesh(prim).GetPointsAttr().Set([(dx, 0, 0), (dx + 1, 0, 0), (dx + 1, 1, 0)])
    UsdGeom.PrimvarsAPI(prim).CreatePrimvar("lot_id", Sdf.ValueTypeNames.IntArray, UsdGeom.Tokens.uniform).Set([lot])
    return prim


def test_textured_ground_matches_within_a_lot_and_differs_next_door():
    from neighborhood.mtlx_looks import mtlx_problems
    from neighborhood.scene_assets import recorded_assets
    from neighborhood.yard_textures import TEXTURE_SETS
    stage = Usd.Stage.CreateInMemory()
    front = _lot_mesh(stage, "/World/Lots/Lot_0001/Ground/FrontLawn", "FrontLawn", "lawn", 1, 0.0)
    back = _lot_mesh(stage, "/World/Lots/Lot_0001/Ground/BackLawn", "BackLawn", "lawn", 1, 10.0)
    other = _lot_mesh(stage, "/World/Lots/Lot_0002/Ground/FrontLawn", "FrontLawn", "lawn", 2, 25.0)
    dress_ground(stage, seed=3)
    assert look_problems(stage) == [] and mtlx_problems(stage) == []
    mat = {UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0].GetPath() for p in (front, back, other)}
    assert mat == {Sdf.Path(f"{LOOKS}/Mtlx_Grass001_Grass004")}          # one material for every lawn
    tint = lambda p: tuple(UsdGeom.PrimvarsAPI(p).GetPrimvar("tint").Get())
    assert tint(front) == tint(back) != tint(other)                        # lots differ by tint
    st0 = UsdGeom.PrimvarsAPI(back).GetPrimvar("st").Get()
    st0_front = UsdGeom.PrimvarsAPI(front).GetPrimvar("st").Get()
    tile = TEXTURE_SETS["Grass001"].tile[0]
    assert st0[1][0] - st0_front[1][0] == pytest.approx(10.0 / tile)        # same owner, same offset: continuous
    # exactly one UV set, named st (Isaac 6.0 reads no other name)
    uv = [pv.GetName() for pv in UsdGeom.PrimvarsAPI(back).GetPrimvars() if pv.GetTypeName() == Sdf.ValueTypeNames.TexCoord2fArray]
    assert uv == ["primvars:st"]
    files = recorded_assets(stage)
    assert {k.split("/")[3] for k in files} == {"Grass001", "Grass004"}


def test_mtlx_check_catches_an_untested_node_and_the_budget():
    from neighborhood.mtlx_looks import mtlx_problems
    stage = Usd.Stage.CreateInMemory()
    _lot_mesh(stage, "/World/Lots/Lot_0001/Ground/FrontLawn", "FrontLawn", "lawn", 1, 0.0)
    _lot_mesh(stage, "/World/Lots/Lot_0001/Ground/Walk", "Walk", "concrete", 1, 3.0)
    dress_ground(stage)
    assert mtlx_problems(stage, budget=2) == []
    assert any("budget" in m for m in mtlx_problems(stage, budget=1))
    bad = UsdShade.Shader.Define(stage, f"{LOOKS}/Mtlx_Grass001_Grass004/hex")
    bad.CreateIdAttr("ND_hextiledimage_color3")
    assert any("hextiledimage" in m for m in mtlx_problems(stage))


def _ids(stage, mat):
    return {UsdShade.Shader(p).GetIdAttr().Get() for p in Usd.PrimRange(stage.GetPrimAtPath(mat)) if p.IsA(UsdShade.Shader)}


def test_minimal_graph_samples_st_once_per_layer_and_full_adds_tiling_and_turned_samples():
    from neighborhood.mtlx_looks import mtlx_problems
    uv_math = {"ND_multiply_vector2", "ND_add_vector2", "ND_rotate2d_vector2"}
    for shading in ("minimal", "full"):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage, "/World")
        _lot_mesh(stage, "/World/Lots/Lot_0001/Ground/FrontLawn", "FrontLawn", "lawn", 1, 0.0)
        _lot_mesh(stage, "/World/Lots/Lot_0001/Ground/Walk", "Walk", "concrete", 1, 3.0)
        dress_ground(stage, seed=3, shading=shading)
        assert look_problems(stage) == [] and mtlx_problems(stage) == [], shading
        lawn, walk = _ids(stage, f"{LOOKS}/Mtlx_Grass001_Grass004"), _ids(stage, f"{LOOKS}/Mtlx_Concrete034_Concrete046")
        reads = {UsdShade.Shader(p).GetInput("geomprop").Get() for p in stage.Traverse()
                 if p.IsA(UsdShade.Shader) and UsdShade.Shader(p).GetIdAttr().Get() == "ND_geompropvalue_vector2"}
        assert reads == {"st"}
        files = {k.split("/")[3] for k in __import__("neighborhood.scene_assets", fromlist=["x"]).recorded_assets(stage)}
        if shading == "minimal":
            assert not (lawn | walk) & uv_math
            assert "Concrete046" not in files            # tiled unlike Concrete034: needs per-layer tiling
        else:
            assert "ND_rotate2d_vector2" in lawn and "ND_multiply_vector2" in walk and "Concrete046" in files


def test_normal_maps_only_with_the_switch_and_the_check_follows_it():
    """ground_normals on (default): layer 0's NormalGL map, raw, at st, through a tangent-space
    normalmap into the surface's normal. Off: no normal nodes. Recorded on /World either way."""
    from neighborhood import mtlx_looks
    from neighborhood.yard_textures import TEXTURE_SETS
    for shading in ("minimal", "full"):
        for normals in (False, True):
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.Xform.Define(stage, "/World")
            _lot_mesh(stage, "/World/Lots/Lot_0001/Ground/FrontLawn", "FrontLawn", "lawn", 1, 0.0)
            dress_ground(stage, seed=3, shading=shading, normals=normals)
            assert stage.GetPrimAtPath("/World").GetCustomDataByKey("ground_normals") is normals
            assert look_problems(stage) == [] and mtlx_looks.mtlx_problems(stage) == [], (shading, normals)
            mat = f"{LOOKS}/Mtlx_Grass001_Grass004"
            assert bool(_ids(stage, mat) & mtlx_looks.NORMAL_NODES) is normals
            surf = UsdShade.Shader(stage.GetPrimAtPath(f"{mat}/Surface"))
            if not normals:
                assert not surf.GetInput("normal")
                continue
            def upstream(inp):
                (info,), _ = inp.GetConnectedSources()
                return UsdShade.Shader(info.source.GetPrim())
            nmap = upstream(surf.GetInput("normal"))
            assert nmap.GetIdAttr().Get() == "ND_normalmap" and not nmap.GetInput("space")    # tangent (its default)
            assert nmap.GetInput("scale").Get() == TEXTURE_SETS["Grass001"].normal_scale
            img = upstream(nmap.GetInput("in"))
            f = img.GetInput("file")
            assert f.Get().path.endswith("Grass001/" + TEXTURE_SETS["Grass001"].normal) and "NormalGL" in f.Get().path
            assert f.GetAttr().GetColorSpace() == "raw"
            assert upstream(img.GetInput("texcoord")).GetInput("geomprop").Get() == "st"
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    _lot_mesh(stage, "/World/Lots/Lot_0001/Ground/FrontLawn", "FrontLawn", "lawn", 1, 0.0)
    dress_ground(stage, seed=3)                                    # the default: normals on
    assert _ids(stage, f"{LOOKS}/Mtlx_Grass001_Grass004") >= mtlx_looks.NORMAL_NODES


def test_pending_nodes_pass_the_check_only_when_asked(monkeypatch):
    from neighborhood import mtlx_looks
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    _lot_mesh(stage, "/World/Lots/Lot_0001/Ground/FrontLawn", "FrontLawn", "lawn", 1, 0.0)
    dress_ground(stage, seed=3)
    monkeypatch.setattr(mtlx_looks, "MTLX_NODES", mtlx_looks.MTLX_NODES - {"ND_normalmap"})
    monkeypatch.setattr(mtlx_looks, "PENDING_NODES", frozenset({"ND_normalmap"}))
    assert mtlx_looks.mtlx_problems(stage, pending=True) == []
    assert any("ND_normalmap" in m for m in mtlx_looks.mtlx_problems(stage))


def test_mtlx_check_rejects_a_uv_set_not_named_st():
    from neighborhood.mtlx_looks import mtlx_problems
    stage = Usd.Stage.CreateInMemory()
    _lot_mesh(stage, "/World/Lots/Lot_0001/Ground/FrontLawn", "FrontLawn", "lawn", 1, 0.0)
    dress_ground(stage)
    reader = next(p for p in Usd.PrimRange(stage.GetPrimAtPath(f"{LOOKS}/Mtlx_Grass001_Grass004"))
                  if p.IsA(UsdShade.Shader) and UsdShade.Shader(p).GetIdAttr().Get() == "ND_geompropvalue_vector2")
    UsdShade.Shader(reader).GetInput("geomprop").Set("st_0")
    assert any("Isaac reads only 'st'" in m for m in mtlx_problems(stage))


def test_irregular_flag():
    from neighborhood.yard_textures import TEXTURE_SETS
    assert TEXTURE_SETS["Grass001"].irregular and not TEXTURE_SETS["patio_tiles"].irregular


def test_every_texture_set_has_a_roughness_range_and_measured_map_range():
    from neighborhood.yard_textures import TEXTURE_SETS
    tables = [TEXTURE_SETS]
    try:
        from neighborhood.house_materials import TEXTURE_SETS as HOUSE_SETS
        tables.append(HOUSE_SETS)
    except ImportError:
        pass
    for table in tables:
        for name, t in table.items():
            lo, hi = t.roughness
            p0, p1 = t.rough_map
            assert 0 <= lo <= hi <= 1 and 0 <= p0 <= p1 <= 1, (name, t.roughness, t.rough_map)


@pytest.mark.parametrize("rough_map", [(0.1, 0.45), (0.9, 0.91), (1.0, 1.0)])
def test_roughness_remap_lands_the_map_on_the_range(rough_map):
    from neighborhood.texture_sets import TextureSet
    from neighborhood.usd_looks import roughness_remap
    tex = TextureSet("c", "n", "r", (1, 1), (0.5, 0.5, 0.5), (0.8, 1.0), rough_map, True, 0.5)
    k, c = roughness_remap(tex)
    p0, p1 = rough_map
    if p1 - p0 < 0.02:
        assert (k, c) == (0.0, pytest.approx(0.9))
    else:
        assert p0 * k + c == pytest.approx(0.8) and p1 * k + c == pytest.approx(1.0)


def test_roads_share_one_look_with_one_asphalt_layer_and_drives_keep_two():
    from neighborhood.mtlx_looks import mtlx_problems
    stage = Usd.Stage.CreateInMemory()
    roads = [_mesh(stage, f"/World/Roads/{n}", "Road", "road") for n in ("Road_000", "Return_00", "CulDeSac_00")]
    drive = _lot_mesh(stage, "/World/Lots/Lot_0001/Ground/Drive", "Drive", "asphalt", 1, 30.0)
    dress_ground(stage, seed=5)
    assert look_problems(stage) == [] and mtlx_problems(stage) == []
    assert all(get_label(r) == ["road"] for r in roads)
    mats = {UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0].GetPath() for p in roads}
    assert mats == {Sdf.Path(f"{LOOKS}/Mtlx_Asphalt031")}
    assert UsdShade.MaterialBindingAPI(drive).ComputeBoundMaterial()[0].GetPath() == Sdf.Path(f"{LOOKS}/Mtlx_Asphalt031_Asphalt033")
    # one pour: one colour image, no layer mask; the slow macro drift stays
    road_ids = [UsdShade.Shader(p).GetIdAttr().Get() for p in Usd.PrimRange(stage.GetPrimAtPath(f"{LOOKS}/Mtlx_Asphalt031"))
                if p.IsA(UsdShade.Shader)]
    files = {UsdShade.Shader(p).GetInput("file").Get().path for p in Usd.PrimRange(stage.GetPrimAtPath(f"{LOOKS}/Mtlx_Asphalt031"))
             if p.IsA(UsdShade.Shader) and UsdShade.Shader(p).GetIdAttr().Get() == "ND_image_color3"}
    assert len(files) == 1 and "Asphalt031" in files.pop()
    assert road_ids.count("ND_mix_color3") == 0
    tints = {tuple(UsdGeom.PrimvarsAPI(r).GetPrimvar("tint").Get()) for r in roads}
    offs = {tuple(UsdGeom.PrimvarsAPI(r).GetPrimvar("st").Get()[0]) for r in roads}
    assert len(tints) == 1 and len(offs) == 1          # one owner: same tint, same texture offset


def test_road_markings_are_flat_paint_labelled_and_have_no_collider():
    stage = Usd.Stage.CreateInMemory()
    road = _mesh(stage, "/World/Roads/Road_000", "Road", "road")
    lines = [_mesh(stage, "/World/Roads/Markings/Road_000_Centre", "Marking", "paint_yellow"),
             _mesh(stage, "/World/Roads/Markings/Road_000_Edge", "Marking", "paint_white")]
    dress_ground(stage, seed=5)
    assert look_problems(stage) == []
    assert all(get_label(m) == ["road_marking"] for m in lines)
    assert not any(m.HasAPI(UsdPhysics.CollisionAPI) for m in lines) and road.HasAPI(UsdPhysics.CollisionAPI)
    mats = [UsdShade.MaterialBindingAPI(m).ComputeBoundMaterial()[0].GetPath() for m in lines]
    assert mats == [Sdf.Path(f"{LOOKS}/PaintYellow"), Sdf.Path(f"{LOOKS}/PaintWhite")]
    UsdPhysics.CollisionAPI.Apply(lines[0])
    assert look_problems(stage) == ["/World/Roads/Markings/Road_000_Centre: a collider"]


def test_mtlx_check_wants_one_uv_set_named_st_on_each_mesh():
    from neighborhood.mtlx_looks import mtlx_problems
    stage = Usd.Stage.CreateInMemory()
    lawn = _lot_mesh(stage, "/World/Lots/Lot_0001/Ground/FrontLawn", "FrontLawn", "lawn", 1, 0.0)
    dress_ground(stage)
    assert mtlx_problems(stage) == []
    UsdGeom.PrimvarsAPI(lawn).CreatePrimvar("st1", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set([(0, 0)] * 3)
    assert any("needs one, named 'st'" in m for m in mtlx_problems(stage))


def test_mtlx_check_lets_a_graph_without_uvs_go_without():
    """The surroundings' Hazed graph reads no UVs, so its meshes need no st; a graph that reads st
    still needs it on every mesh."""
    from neighborhood.mtlx_looks import mtlx_problems
    from neighborhood.usd_author import author_hazed_material, author_surface
    stage = Usd.Stage.CreateInMemory()
    mat = author_hazed_material(stage, "/World/Surroundings/Looks/Hazed")
    mesh = author_surface(stage, "/World/Surroundings/Ground", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)],
                          [(0.2, 0.3, 0.1)] * 3, "vertex", [0.0, 0.5, 1.0])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    assert mtlx_problems(stage) == []
    lawn = _lot_mesh(stage, "/World/Lots/Lot_0001/Ground/FrontLawn", "FrontLawn", "lawn", 1, 0.0)
    dress_ground(stage)
    UsdGeom.PrimvarsAPI(lawn).RemovePrimvar("st")
    assert any("Lot_0001" in m and "needs one, named 'st'" in m for m in mtlx_problems(stage))


def test_world_xy_matches_gf_transform_per_point():
    """The vectorised world XY is the same maths as Gf.Matrix4d.Transform, point by point, and
    the st written from it is identical once stored as float32."""
    import numpy as np
    from pxr import Gf, Usd, UsdGeom
    from neighborhood.mtlx_looks import write_st
    from neighborhood.texture_sets import TextureSet
    from neighborhood.usd_looks import world_xy
    rng = np.random.default_rng(5)
    stage = Usd.Stage.CreateInMemory()
    xf = UsdGeom.Xform.Define(stage, "/World/Lots/Lot_0001")
    xf.AddTranslateOp().Set(Gf.Vec3d(*rng.uniform(-400, 400, 3)))
    xf.AddRotateXYZOp().Set(Gf.Vec3f(*rng.uniform(-180, 180, 3)))
    xf.AddScaleOp().Set(Gf.Vec3f(1.5, 0.75, 2.0))
    mesh = UsdGeom.Mesh.Define(stage, "/World/Lots/Lot_0001/Ground")
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in rng.uniform(-300, 300, (5000, 3))])
    xfc = UsdGeom.XformCache()
    m = xfc.GetLocalToWorldTransform(mesh.GetPrim())
    ref = np.array([(q[0], q[1]) for q in (m.Transform(Gf.Vec3d(*p)) for p in mesh.GetPointsAttr().Get())])
    xy = world_xy(mesh.GetPrim(), xfc)
    assert np.abs(xy - ref).max() < 1e-9
    tile = (2.5, 3.0)
    write_st(mesh.GetPrim(), TextureSet("c", "n", "r", tile, (0.5, 0.5, 0.5), (0.5, 0.9), (0.1, 0.5), True, 0.5), xy, (0.0, 0.0))
    st = np.array(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").Get())
    assert (st == (ref / tile).astype(np.float32)).all()
    empty = UsdGeom.Mesh.Define(stage, "/World/Lots/Lot_0001/Empty")
    assert world_xy(empty.GetPrim(), xfc).shape == (0, 2)


def _skirted_slab(stage, path, top=0.0, bottom=-0.2):
    """An L-shaped lawn with a skirt (corners in and out), top and skirt sharing the top's points."""
    from pxr import Gf, UsdGeom
    ring = [(0, 0), (4, 0), (4, 0.3), (1, 0.3), (1, 3), (0, 3)]
    n = len(ring)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(x, y, z) for z in (top, bottom) for x, y in ring])
    mesh.CreateFaceVertexCountsAttr([4, 4] + [4] * n)
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 0, 3, 4, 5] + [i for k in range(n) for i in (k, k + n, (k + 1) % n + n, (k + 1) % n)])
    return mesh.GetPrim()


def test_textures_run_over_an_edge_unstretched():
    """The ground's texture is laid on from above, where an edge's side has no width: every skirt and
    curb face showed one line of texels smeared down it (Dec 29). Folded out, each side keeps its
    size, the flat top keeps its world XY, and the two meet along the edge."""
    import numpy as np
    from pxr import Usd, UsdGeom
    from neighborhood.usd_looks import stretched_sides, unfolded_xy, world_points
    stage = Usd.Stage.CreateInMemory()
    prim = _skirted_slab(stage, "/Lawn")
    pts = world_points(prim, UsdGeom.XformCache())
    idx = np.array(UsdGeom.Mesh(prim).GetFaceVertexIndicesAttr().Get())
    assert stretched_sides(prim, pts, pts[idx, :2]) == 6            # from above: all six sides
    uv, interpolation = unfolded_xy(prim, pts)
    assert interpolation == "faceVarying" and len(uv) == len(idx)
    assert stretched_sides(prim, pts, uv) == 0
    top = pts[idx, 2] == 0
    assert (uv[top] == pts[idx][top, :2]).all()                     # the top, and the sides' upper edge
    for f in range(2, 8):                                           # each side: its true width and height
        a, b, c, d = uv[4 * f:4 * f + 4]
        assert np.isclose(np.linalg.norm(b - a), 0.2) and np.isclose(np.linalg.norm(c - d), 0.2)
        assert np.isclose(np.linalg.norm(c - b), np.linalg.norm(d - a))
    flat = UsdGeom.Mesh.Define(stage, "/Flat")
    flat.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0)])
    flat.CreateFaceVertexCountsAttr([3])
    flat.CreateFaceVertexIndicesAttr([0, 1, 2])
    uv, interpolation = unfolded_xy(flat.GetPrim(), world_points(flat.GetPrim(), UsdGeom.XformCache()))
    assert interpolation == "vertex" and (uv == [(0, 0), (1, 0), (1, 1)]).all()


@pytest.mark.parametrize("lean", [-0.05, 0.0, 0.05])                  # undercut, upright, leaning out
def test_a_leaning_side_keeps_its_true_size(lean):
    """A side folds out by its length down the slope, not its height: undercut curb faces folded by
    height came out stretched 2.5 to 3 times (Dec 29). In two strips, to follow the fold down."""
    import numpy as np
    from pxr import Usd, UsdGeom
    from neighborhood.usd_looks import stretched_sides, unfolded_xy, world_points
    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/Curb")
    mesh.CreatePointsAttr([(x, -lean * k, -0.1 * k) for k in range(3) for x in (0, 1)])       # faces -Y
    mesh.CreateFaceVertexCountsAttr([4, 4])
    mesh.CreateFaceVertexIndicesAttr([0, 2, 3, 1, 2, 4, 5, 3])
    pts = world_points(mesh.GetPrim(), UsdGeom.XformCache())
    idx = np.array(mesh.GetFaceVertexIndicesAttr().Get())
    uv, _ = unfolded_xy(mesh.GetPrim(), pts)
    assert stretched_sides(mesh.GetPrim(), pts, uv) == 0
    size = lambda p: np.linalg.norm(p[:, None] - p[None], axis=-1)
    assert np.allclose(size(uv), size(pts[idx]), atol=1e-6)            # flat, at its true size, strips joined


def test_a_long_low_sliver_folds_out_too():
    """A stepped drive leaves upright slivers 4 cm high and 2 m long, none of whose edges is steep
    (a drive in the Houdini suite's exports, Dec 29)."""
    import numpy as np
    from neighborhood.usd_looks import stretched_sides, unfolded_xy, world_points
    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/Drive")
    mesh.CreatePointsAttr([(0, 0, 0), (0.7, 0, -0.042), (2.1, 0, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    pts = world_points(mesh.GetPrim(), UsdGeom.XformCache())
    assert stretched_sides(mesh.GetPrim(), pts, pts[:, :2]) == 1
    uv, _ = unfolded_xy(mesh.GetPrim(), pts)
    size = lambda p: np.linalg.norm(p[:, None] - p[None], axis=-1)
    assert np.allclose(size(uv), size(pts), atol=1e-6)


def test_textures_are_laid_again_on_split_faces():
    """The export splits bent faces after the ground is dressed, and the triangles stand where the
    bent face didn't (a drive over a grade step, Dec 29). Laid again: nothing stretched, written
    in the layer that holds them, and the flat ground where it was."""
    import numpy as np
    from neighborhood.mesh_faces import split_layer
    from neighborhood.usd_looks import look_problems, refold_ground
    layer = Sdf.Layer.CreateAnonymous(".usda")
    dressing = Usd.Stage.Open(layer)
    path = "/World/Terrain/Verge/Road_000/GrassStrip"
    mesh = UsdGeom.Mesh.Define(dressing, path)
    # one face, level as a whole, whose last corners drop straight down: split, a triangle stands up
    mesh.CreatePointsAttr([(0, 0, 0), (3, 0, 0), (3, 1, 0), (3, 1, -0.2), (3, 2, 0), (0, 2, 0)])
    mesh.CreateFaceVertexCountsAttr([6])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 4, 5])
    api = UsdGeom.PrimvarsAPI(mesh)
    api.CreatePrimvar("surface", Sdf.ValueTypeNames.String).Set("verge_grass")
    api.CreatePrimvar("zone", Sdf.ValueTypeNames.String).Set("GrassStrip")
    api.CreatePrimvar("lot_id", Sdf.ValueTypeNames.Int).Set(-1)
    dress_ground(dressing)
    before = np.array(api.GetPrimvar("st").Get())[0]                 # vertex: the first corner, on the flat
    assert split_layer(layer) == {path: 1}
    scene = Usd.Stage.CreateInMemory()
    scene.GetRootLayer().subLayerPaths.append(layer.identifier)
    assert any("texture stretched" in m for m in look_problems(scene))
    assert refold_ground(scene, [path]) == 1 and refold_ground(scene, ["/World/Other"]) == 0
    assert look_problems(scene) == []
    assert not scene.GetRootLayer().GetPrimAtPath(path)              # nothing overridden in the root
    st = UsdGeom.PrimvarsAPI(scene.GetPrimAtPath(path)).GetPrimvar("st")
    idx = list(UsdGeom.Mesh(scene.GetPrimAtPath(path)).GetFaceVertexIndicesAttr().Get())
    assert st.GetInterpolation() == "faceVarying" and np.allclose(st.Get()[idx.index(0)], before, atol=1e-5)


def test_the_export_check_reports_a_stretched_edge():
    from pxr import Sdf, Usd, UsdGeom
    from neighborhood.usd_looks import dress_ground, look_problems
    stage = Usd.Stage.CreateInMemory()
    prim = _skirted_slab(stage, "/World/Terrain/Verge/Road_000/GrassStrip")
    api = UsdGeom.PrimvarsAPI(prim)
    api.CreatePrimvar("surface", Sdf.ValueTypeNames.String).Set("verge_grass")
    api.CreatePrimvar("zone", Sdf.ValueTypeNames.String).Set("GrassStrip")
    api.CreatePrimvar("lot_id", Sdf.ValueTypeNames.Int).Set(-1)
    dress_ground(stage)
    assert look_problems(stage) == []
    st = api.GetPrimvar("st")
    pts, idx = (UsdGeom.Mesh(prim).GetPointsAttr().Get(), UsdGeom.Mesh(prim).GetFaceVertexIndicesAttr().Get())
    st.Set([(pts[i][0], pts[i][1]) for i in idx])                   # laid on from above again
    assert any("GrassStrip: texture stretched down 6 sides" in m for m in look_problems(stage))


def test_every_layer_lands_on_its_albedo_in_layer_0_s_hue():
    """Per-layer colour calibration: brightness from each set's cited albedo, hue from layer 0,
    so two-layer materials don't drift in colour where the blend noise favours layer 1."""
    from neighborhood import house_materials
    from neighborhood.mtlx_looks import Layer, layer_colour
    from neighborhood.texture_sets import luminance
    from neighborhood.yard_textures import SURFACE_MATERIALS, TEXTURE_SETS
    for name, t in {**TEXTURE_SETS, **house_materials.TEXTURE_SETS}.items():
        assert 0.02 <= t.albedo <= 0.9, name
        assert abs(t.gain * luminance(t.mean) - t.albedo) < 1e-9, name
    for variants in SURFACE_MATERIALS.values():
        for v in variants:
            layers = [Layer(n, TEXTURE_SETS[n]) for n in v.sets]
            ref = layers[0].tex.mean
            for k, L in enumerate(layers):
                got = [m * c for m, c in zip(L.tex.mean, layer_colour(layers, k))]
                assert abs(luminance(got) - L.tex.albedo) < 1e-3, (v.name, k)
                assert all(abs(g / luminance(got) - r / luminance(ref)) < 1e-3 for g, r in zip(got, ref)), (v.name, k)
            assert all(abs(c - layers[0].tex.gain) < 1e-4 for c in layer_colour(layers, 0))
    stage = Usd.Stage.CreateInMemory()
    _lot_mesh(stage, "/World/Lots/Lot_0001/Ground/Drive", "Drive", "asphalt", 1, 30.0)
    dress_ground(stage, seed=5)
    mat = stage.GetPrimAtPath(f"{LOOKS}/Mtlx_Asphalt031_Asphalt033")
    cals = [tuple(UsdShade.Shader(p).GetInput("in2").Get()) for p in Usd.PrimRange(mat) if p.GetName().startswith("albedo")]
    layers = [Layer(n, TEXTURE_SETS[n]) for n in ("Asphalt031", "Asphalt033")]
    want = [layer_colour(layers, k) for k in range(2)]
    assert len(cals) == 2 and all(any(all(abs(a - b) < 1e-4 for a, b in zip(c, w)) for c in cals) for w in want)
    scale = UsdShade.Shader(stage.GetPrimAtPath(f"{mat.GetPath()}/Preview_color")).GetInput("scale").Get()
    assert abs(scale[0] - TEXTURE_SETS["Asphalt031"].gain) < 1e-4


def test_road_extensions_are_dressed_as_the_map_roads():
    """Extensions past the map edge are authored with the map's roads (usd_author.author_road_extensions)
    and dress_ground gives them the map roads' material, tint and texture offset (one owner), labels
    and colliders; their painted lines get paint and no collider."""
    from neighborhood.params import LayoutParams
    from neighborhood.plan import plan_stages
    from neighborhood.usd_author import author_road_extensions
    net = plan_stages(LayoutParams(seed=7), ("net",))["net"]
    stage = Usd.Stage.CreateInMemory()
    road = _mesh(stage, "/World/Roads/Road_000", "Road", "road")
    exts = [stage.GetPrimAtPath(p) for p in author_road_extensions(stage, "/World/Roads", net)]
    assert len(exts) == 5
    dress_ground(stage, seed=5)
    assert look_problems(stage) == []
    mat = lambda p: UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0].GetPath()
    assert {mat(p) for p in exts} == {mat(road)} == {Sdf.Path(f"{LOOKS}/Mtlx_Asphalt031")}
    tint = lambda p: tuple(UsdGeom.PrimvarsAPI(p).GetPrimvar("tint").Get())
    assert {tint(p) for p in exts} == {tint(road)}
    assert all(get_label(p) == ["road"] and p.HasAPI(UsdPhysics.CollisionAPI) for p in exts)
    lines = list(stage.GetPrimAtPath("/World/Roads/Extensions/Markings").GetChildren())
    assert lines and all(get_label(m) == ["road_marking"] and not m.HasAPI(UsdPhysics.CollisionAPI) for m in lines)


def test_a_mesh_s_tile_rows_follow_its_heading():
    """dress_ground turns `st` to the mesh's heading primvar: u runs along it, so a patio's tile
    rows run along its house wall; a mesh without one keeps the world axes."""
    import numpy as np
    stage = Usd.Stage.CreateInMemory()
    turned = _mesh(stage, "/World/Lots/Lot_0001/Ground/Patio", "Patio", "pavers")
    UsdGeom.PrimvarsAPI(turned).CreatePrimvar("lot_id", Sdf.ValueTypeNames.IntArray, UsdGeom.Tokens.uniform).Set([1])
    UsdGeom.PrimvarsAPI(turned).CreatePrimvar("heading", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.uniform).Set([30.0])
    plain = _mesh(stage, "/World/Lots/Lot_0002/Ground/Patio", "Patio", "pavers")
    UsdGeom.PrimvarsAPI(plain).CreatePrimvar("lot_id", Sdf.ValueTypeNames.IntArray, UsdGeom.Tokens.uniform).Set([2])
    dress_ground(stage, seed=3)
    for prim, want in ((turned, 30.0), (plain, 0.0)):
        st = np.asarray(UsdGeom.PrimvarsAPI(prim).GetPrimvar("st").Get(), dtype=np.float64)
        pts = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)[:, :2]
        # st = A @ xy + c over the triangle: u's gradient in world XY is the tile rows' direction
        m = np.linalg.solve(np.c_[pts, np.ones(3)], st)
        gu = m[:2, 0]
        got = math.degrees(math.atan2(gu[1], gu[0]))
        assert abs(((got - want) + 90) % 180 - 90) < 1.0, (prim.GetPath(), got, want)


def test_night_pools_add_emission_behind_their_own_switch():
    """night_pools: every ground graph reads the pool maps at world position (convert_vector3_vector2,
    Isaac-verified Dec 8), /World records the switch, and off authors no node and no emission."""
    from neighborhood import mtlx_looks
    from neighborhood.mtlx_looks import POOLS_KEY, Pools, mtlx_problems
    pools = Pools("generated/night/pools_fixtures_x.png", "generated/night/pools_windows_x.png", (-10.0, -10.0), (40.0, 30.0))
    stage = Usd.Stage.CreateInMemory()
    _lot_mesh(stage, "/World/Lots/Lot_0001/Ground/FrontLawn", "FrontLawn", "lawn", 1, 0.0)
    dress_ground(stage, seed=3, pools=pools)
    mat = stage.GetPrimAtPath(f"{LOOKS}/Mtlx_Grass001_Grass004")
    ids = [UsdShade.Shader(c).GetIdAttr().Get() for c in Usd.PrimRange(mat) if c.IsA(UsdShade.Shader)]
    assert "ND_convert_vector3_vector2" in ids and ids.count("ND_image_color3") >= 3
    surf = UsdShade.Shader(stage.GetPrimAtPath(f"{LOOKS}/Mtlx_Grass001_Grass004/Surface"))
    assert surf.GetInput("emission_color").HasConnectedSource()
    assert stage.GetPrimAtPath("/World").GetCustomDataByKey(POOLS_KEY) is True
    assert mtlx_problems(stage) == []
    assert "ND_convert_vector3_vector2" in mtlx_looks.MTLX_NODES and not mtlx_looks.PENDING_NODES
    plain = Usd.Stage.CreateInMemory()                                  # off (default): no new node, no emission
    _lot_mesh(plain, "/World/Lots/Lot_0001/Ground/FrontLawn", "FrontLawn", "lawn", 1, 0.0)
    dress_ground(plain, seed=3)
    s2 = UsdShade.Shader(plain.GetPrimAtPath(f"{LOOKS}/Mtlx_Grass001_Grass004/Surface"))
    assert not s2.GetInput("emission_color") and mtlx_looks.mtlx_problems(plain) == []


def test_anything_drawn_without_a_class_isaac_reads_fails_the_coverage_check():
    """label_coverage_problems: a label counts on the gprim or an ancestor (an instance root
    too), never on or inside a PointInstancer (Isaac 6.0, probe p7/p7b); proxies, guides and
    invisible prims aren't drawn; UNLABELLED_BY_DESIGN paths are skipped."""
    from neighborhood.usd_checks import UNLABELLED_BY_DESIGN, label_coverage_problems
    from neighborhood.usd_looks import set_label
    stage = Usd.Stage.CreateInMemory()
    cube = lambda path: UsdGeom.Cube.Define(stage, path)
    set_label(UsdGeom.Xform.Define(stage, "/World/Lots/Lot_0001/House").GetPrim(), "wall")
    cube("/World/Lots/Lot_0001/House/Walls")                       # labelled by its ancestor
    kit = stage.CreateClassPrim("/World/_Kit")
    proto = UsdGeom.Xform.Define(stage, "/World/_Kit/Box").GetPrim()
    cube("/World/_Kit/Box/Mesh")
    ref = UsdGeom.Xform.Define(stage, "/World/Lots/Lot_0001/Dressing/Box").GetPrim()
    ref.GetReferences().AddInternalReference(proto.GetPath())
    ref.SetInstanceable(True)
    set_label(ref, "furniture")                                    # labelled on the instance root
    assert kit and ref.IsInstance()
    cube("/World/Lots/Lot_0001/Guide").CreatePurposeAttr(UsdGeom.Tokens.guide)
    cube("/World/Lots/Lot_0001/Proxy").CreatePurposeAttr(UsdGeom.Tokens.proxy)
    cube("/World/Lots/Lot_0001/Hidden").CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    for lot in (1, 2):                                             # exempt by name: garden plants
        pi = UsdGeom.PointInstancer.Define(stage, f"/World/Lots/Lot_{lot:04d}/Garden/Plants")
        cube(f"{pi.GetPath()}/Prototypes/a/Mesh")
    assert any(k.endswith("/Garden/Plants") for k in UNLABELLED_BY_DESIGN)
    cube("/World/Surroundings/TreeLine")                           # exempt by name: surroundings
    assert label_coverage_problems(stage) == []

    for lot in (1, 2):                                             # the same miss on every lot: one problem
        cube(f"/World/Lots/Lot_{lot:04d}/Garden/WindowBoxes")
    pi = UsdGeom.PointInstancer.Define(stage, "/World/Lots/Lot_0001/Dressing/Pots")
    set_label(pi.GetPrim(), "plant")                               # Isaac ignores both labels: unlabelled
    set_label(cube(f"{pi.GetPath()}/Prototypes/a/Mesh").GetPrim(), "plant")
    found = label_coverage_problems(stage)
    assert len(found) == 2, found
    assert found[0].startswith("1 drawn prims") and "/Dressing/Pots" in found[0]
    assert found[1].startswith("2 drawn prims") and "Lot_*/Garden/WindowBoxes" in found[1]
