"""Real yard props (prop_models, prop_kit, prop_usd, gltf_mesh): the built library resolves and
fits its kinds, picks are deterministic per lot, and the scene authoring follows WORKSTREAMS 12e."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
from pxr import Sdf, Usd, UsdGeom, UsdShade

from neighborhood import gltf_mesh, prop_kit
from neighborhood import prop_models as pm
from neighborhood.prop_usd import author_props
from neighborhood.usd_looks import LABEL_ATTR
from neighborhood.yards import PROPS, Prop, Yard, solids

LIB = pm.library()
LIB_DIR = pm.REPO / pm.LIBRARY_DIR


def _volume(part) -> float:
    a, b, c = (part.points[part.tris[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


# --- kit ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(prop_kit.BUILDERS))
def test_kit_pieces_are_closed_outward_solids_on_the_ground(name):
    parts = prop_kit.BUILDERS[name]()
    assert set(parts) <= set(prop_kit.KIT_MATERIALS)
    for mat, part in parts.items():
        assert _volume(part) > 0, (name, mat)                     # wound outwards
        assert len(part.uv) == len(part.points)
    pts = np.concatenate([p.points for p in parts.values()])
    assert pts[:, 2].min() == pytest.approx(0.0, abs=1e-9)


def test_kit_box_volume_and_winding():
    assert _volume(prop_kit.box(0, 1, 0, 2, 0, 3)) == pytest.approx(6.0)
    assert _volume(prop_kit.pyramid(0, 0, 1, 0, 3)) == pytest.approx(4.0)


# --- glTF reading --------------------------------------------------------------------------------

def test_gltf_reader_applies_node_transforms_and_filters(tmp_path):
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    idx = np.array([0, 1, 2], np.uint16)
    blob = pts.tobytes() + idx.tobytes() + b"\0\0"
    (tmp_path / "m.bin").write_bytes(blob)
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 1]}],
           "nodes": [{"name": "keep", "mesh": 0, "translation": [0, 0, 5]}, {"name": "spiderweb", "mesh": 0}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
           "materials": [{"name": "paint", "pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 1]}}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                         {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}],
           "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}, {"buffer": 0, "byteOffset": 36, "byteLength": 6}],
           "buffers": [{"uri": "m.bin", "byteLength": len(blob)}]}
    (tmp_path / "m.gltf").write_text(json.dumps(doc))
    meshes = gltf_mesh.read(tmp_path / "m.gltf", include=lambda n: "spider" not in n)
    assert len(meshes) == 1 and meshes[0].nodes == ["keep"]
    assert meshes[0].material.base_color[:3] == (1, 0, 0)
    np.testing.assert_allclose(meshes[0].points[:, 2], 5.0)
    np.testing.assert_allclose(gltf_mesh.to_zup(meshes[0].points)[0], [0, -5, 0])



def _glb(path, png: bytes, mime: str):
    """A one-triangle .glb whose material's colour texture is embedded in the binary chunk."""
    import struct
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32).tobytes()
    idx = np.array([0, 1, 2], np.uint16).tobytes() + b"\0\0"
    img = png + b"\0" * (-len(png) % 4)
    blob = pts + idx + img
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"name": "leaf", "mesh": 0}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
           "materials": [{"name": "leaf", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
           "textures": [{"source": 0}], "images": [{"bufferView": 2, "mimeType": mime, "name": "../../evil"}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                         {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}],
           "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}, {"buffer": 0, "byteOffset": 36, "byteLength": 6},
                           {"buffer": 0, "byteOffset": 44, "byteLength": len(png)}],
           "buffers": [{"byteLength": len(blob)}]}
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    body = struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(blob), 0x004E4942) + blob
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body)


def test_gltf_reader_writes_embedded_images_named_only_by_stem_and_index(tmp_path):
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (2, 2), (10, 200, 30)).save(buf, "PNG")
    _glb(tmp_path / "rose.glb", buf.getvalue(), "image/png")
    with pytest.raises(ValueError, match="image_dir"):
        gltf_mesh.read(tmp_path / "rose.glb")
    out = tmp_path / "img"
    tex = gltf_mesh.read(tmp_path / "rose.glb", image_dir=out)[0].material.color_texture
    assert tex == str((out / "rose_img0.png").resolve())           # the image's own name is ignored
    assert Image.open(tex).getpixel((0, 0)) == (10, 200, 30)
    # bytes that aren't the image they claim, or a type off the allow-list, are refused
    _glb(tmp_path / "bad.glb", buf.getvalue(), "image/jpeg")
    with pytest.raises(ValueError, match="PNG data"):
        gltf_mesh.read(tmp_path / "bad.glb", image_dir=out)
    _glb(tmp_path / "svg.glb", buf.getvalue(), "image/svg+xml")
    with pytest.raises(ValueError, match="mimeType"):
        gltf_mesh.read(tmp_path / "svg.glb", image_dir=out)
    assert sorted(p.name for p in out.iterdir()) == ["rose_img0.png"]

def _uv_gltf(path, transforms: dict, uv1=None, normal_set: int = 0):
    """A one-triangle .gltf with UVs, its material's textures carrying `transforms`
    (texture slot -> KHR_texture_transform dict); `uv1` adds a TEXCOORD_1 the normal map reads
    when `normal_set` is 1."""
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32).tobytes()
    uv0 = np.array([[0, 0], [1, 0], [0, 1]], np.float32)
    second = np.asarray(uv0 if uv1 is None else uv1, np.float32).tobytes()
    (path.parent / "t.bin").write_bytes(pts + uv0.tobytes() + second)
    tex = lambda slot: {"index": 0, **({"texCoord": normal_set} if slot == "normal" and normal_set else {}),
                        **({"extensions": {"KHR_texture_transform": transforms[slot]}} if slot in transforms else {})}
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"name": "n", "mesh": 0}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1, "TEXCOORD_1": 2}, "material": 0}]}],
           "materials": [{"name": "wall", "normalTexture": tex("normal"),
                          "pbrMetallicRoughness": {"baseColorTexture": tex("color")}}],
           "textures": [{"source": 0}], "images": [{"uri": "wall.png"}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                         {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"},
                         {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"}],
           "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}, {"buffer": 0, "byteOffset": 36, "byteLength": 24},
                           {"buffer": 0, "byteOffset": 60, "byteLength": 24}],
           "buffers": [{"uri": "t.bin", "byteLength": 84}]}
    path.write_text(json.dumps(doc))


def test_gltf_reader_applies_a_materials_texture_transform_to_its_uvs(tmp_path):
    """KHR_texture_transform (a shed's walls tile their planks 2.1x): UVs scaled, then offset.
    Textures that disagree, or a rotation (sign convention untested), are refused."""
    t = {"offset": [0.3, -1.1], "scale": [2.1, 3.0]}
    _uv_gltf(tmp_path / "t.gltf", {"color": t, "normal": t})
    m = gltf_mesh.read(tmp_path / "t.gltf")[0]
    np.testing.assert_allclose(m.uv, [[0.3, -1.1], [2.4, -1.1], [0.3, 1.9]], atol=1e-6)
    _uv_gltf(tmp_path / "t.gltf", {})
    np.testing.assert_allclose(gltf_mesh.read(tmp_path / "t.gltf")[0].uv, [[0, 0], [1, 0], [0, 1]])
    _uv_gltf(tmp_path / "t.gltf", {"color": t})
    with pytest.raises(ValueError, match="different texture transforms"):
        gltf_mesh.read(tmp_path / "t.gltf")
    _uv_gltf(tmp_path / "t.gltf", {"color": {**t, "rotation": 0.5}, "normal": {**t, "rotation": 0.5}})
    with pytest.raises(ValueError, match="rotated"):
        gltf_mesh.read(tmp_path / "t.gltf")
    # A normal map on TEXCOORD_1 reads TEXCOORD_0 when the two are the same (a shed's walls),
    # and is refused when they differ (one UV set).
    _uv_gltf(tmp_path / "t.gltf", {"color": t, "normal": t}, normal_set=1)
    np.testing.assert_allclose(gltf_mesh.read(tmp_path / "t.gltf")[0].uv[1], [2.4, -1.1], atol=1e-6)
    _uv_gltf(tmp_path / "t.gltf", {}, uv1=[[0.5, 0.5], [1, 0], [0, 1]], normal_set=1)
    with pytest.raises(ValueError, match="TEXCOORD_1"):
        gltf_mesh.read(tmp_path / "t.gltf")


def test_gltf_reader_takes_spec_gloss_diffuse_as_base_colour(tmp_path):
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    idx = np.array([0, 1, 2], np.uint16)
    blob = pts.tobytes() + idx.tobytes() + b"\0\0"
    (tmp_path / "m.bin").write_bytes(blob)
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"name": "petal", "mesh": 0}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
           "materials": [{"name": "orange", "extensions": {"KHR_materials_pbrSpecularGlossiness": {
               "diffuseFactor": [0.8, 0.2, 0.0, 1.0], "glossinessFactor": 0.25}}}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                         {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}],
           "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}, {"buffer": 0, "byteOffset": 36, "byteLength": 6}],
           "buffers": [{"uri": "m.bin", "byteLength": len(blob)}]}
    (tmp_path / "m.gltf").write_text(json.dumps(doc))
    mat = gltf_mesh.read(tmp_path / "m.gltf")[0].material
    assert mat.base_color == (0.8, 0.2, 0.0, 1.0) and mat.roughness == 0.75 and mat.metallic == 0.0


def test_frame_transform_is_y_up_to_z_up_then_yaw():
    m = pm.frame_transform(90.0, 0.01)
    np.testing.assert_allclose(m @ [0, 100, 0], [0, 0, 1], atol=1e-12)     # glTF up → +Z, cm → m
    np.testing.assert_allclose(m @ [0, 0, -100], [-1, 0, 0], atol=1e-12)   # glTF back (-Z) → +Y → yawed to -X


def test_neutralise_hits_the_finish_grey():
    rng = np.random.default_rng(0)
    rgb = rng.uniform(0.2, 0.6, (64, 64, 3)) * np.array([1.0, 0.6, 0.3])
    grey = pm.neutralise(rgb)
    assert np.allclose(grey[..., 0], grey[..., 2])
    assert pm.srgb_to_linear(grey[..., 0]).mean() == pytest.approx(pm.FINISH_GREY, abs=0.01)


def test_part_mask_splits_an_umbrella_into_pole_and_canopy_and_drops_the_stand():
    pole = prop_kit.cylinder(0.0, 0.0, 0.02, 0.0, 2.5)
    stand = prop_kit.box(-0.3, 0.3, -0.3, 0.3, 0.0, 0.08)
    canopy = prop_kit.pyramid(0.0, 0.0, 1.3, 2.1, 2.7)
    whole = pole + stand + canopy
    split = {k: pm.part_mask(whole.points, whole.tris, k) for k in ("pole", "canopy", None)}
    c = whole.points[whole.tris].mean(axis=1)
    assert split[None].all()
    assert not (split["pole"] & split["canopy"]).any()
    assert np.hypot(c[split["pole"], 0], c[split["pole"], 1]).max() < pm.POLE_RADIUS
    assert c[split["canopy"], 2].min() > 2.0
    low_off_axis = (c[:, 2] < 0.1) & (np.hypot(c[:, 0], c[:, 1]) > pm.POLE_RADIUS)
    assert low_off_axis.any() and not (split["pole"] | split["canopy"])[low_off_axis].any()


def test_footprint_fit_is_uniform_and_inside_the_kinds_footprint():
    m = pm.Model("t", ("lounger",), "t/t.usda", (), 1, (-1.0, -0.4, 0.0), (1.0, 0.4, 1.0),
                 (-1.0, -0.4), (1.0, 0.4), "footprint")
    sx, sy, sz = pm.fit_scale(m, "lounger")
    d, w, _ = pm.kind_box("lounger")
    assert sx == sy == sz
    fd, fw = pm.fitted_footprint(m, "lounger")
    assert fd <= d + 1e-9 and fw <= w + 1e-9 and max(fd / d, fw / w) == pytest.approx(1.0)


# --- the built library ---------------------------------------------------------------------------

needs_lib = pytest.mark.skipif(not LIB, reason="assets/props not built (scripts/build/build_props.py)")


@needs_lib
def test_every_source_is_built_and_fits_its_kinds():
    built = {m.name for m in LIB}
    missing = [s.name for s in pm.SOURCES if s.name not in built]
    assert not missing, f"not built: {missing}"
    assert pm.fit_problems(LIB) == []
    assert all(k in PROPS for m in LIB for k in m.kinds)


@needs_lib
@pytest.mark.parametrize("model", LIB, ids=lambda m: m.name)
def test_model_asset_follows_the_isaac_rules(model):
    stage = Usd.Stage.Open(str(LIB_DIR / model.file))
    root = stage.GetDefaultPrim()
    assert root.GetName() == pm.ROOT_PRIM
    assert UsdGeom.GetStageUpAxis(stage) == "Z" and UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    meshes = [p for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Mesh)]
    assert meshes
    for p in meshes:
        uv_sets = [pv.GetPrimvarName() for pv in UsdGeom.PrimvarsAPI(p).GetPrimvars()
                   if pv.GetTypeName().role == "TextureCoordinate"]
        assert uv_sets in ([], ["st"]), (p.GetPath(), uv_sets)        # 12e(8): one UV set, named st
        mat, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
        assert mat, p.GetPath()
    for p in Usd.PrimRange(root):
        assert not p.GetAttribute(LABEL_ATTR), p.GetPath()              # labels go on the instance root only
        for a in p.GetAttributes():
            if a.GetTypeName() == Sdf.ValueTypeNames.Asset and a.Get():
                assert not Path(a.Get().path).is_absolute()
                assert Path(a.Get().resolvedPath).is_file(), a.GetPath()
    col = UsdGeom.Cube(stage.GetPrimAtPath(f"/{pm.ROOT_PRIM}/Collider"))
    assert col.GetPurposeAttr().Get() == "guide" and col.GetVisibilityAttr().Get() == "invisible"
    lo, hi = np.array(model.bounds_min), np.array(model.bounds_max)
    assert lo[2] == pytest.approx(0.0, abs=1e-3)
    if model.fit == "exact":    # a kit piece stands where the layout put its kind's box (a hoop's board overhangs above)
        lo, hi = np.array(model.ground_min), np.array(model.ground_max)
    assert (lo[:2] + hi[:2]) / 2 == pytest.approx([0, 0], abs=1e-3)   # footprint centred
    assert all((LIB_DIR / f).is_file() for f in model.files)


# --- picks and placement -------------------------------------------------------------------------

def _yard(lot=3, props=()):
    return Yard(lot=lot, zones=[], props=list(props))


@needs_lib
def test_pick_is_deterministic_and_one_model_per_lot_and_kind():
    a = [pm.pick(7, lot, "chair", LIB).name for lot in range(60)]
    assert a == [pm.pick(7, lot, "chair", LIB).name for lot in range(60)]
    assert len(set(a)) > 1                                          # both chairs appear
    chairs = [Prop(f"Chair_{i}", "chair", (i, 0), (1, 0), "furniture_white") for i in range(4)]
    got = pm.placed(7, _yard(props=chairs), LIB)
    assert len({p.model.name for p in got}) == 1


def test_part_sets_join_the_kinds_cut_from_one_download():
    assert pm.PART_SETS["umbrella_pole"] == pm.PART_SETS["umbrella_canopy"] == ("umbrella_canopy", "umbrella_pole")
    assert "chair" not in pm.PART_SETS and "mailbox" not in pm.PART_SETS     # whole models pick on their own
    s = pm.SOURCE["sf_patio_umbrella_pole"]
    with pytest.raises(ValueError):                  # one kind can't be a part of two different props
        pm._part_sets((s, pm.Source("x", ("umbrella_pole", "grill"), "sketchfab", "other", "", "", "", "", part="pole")))


@needs_lib
def test_umbrella_pole_and_canopy_come_from_one_download():
    """WRITEUP §6: the pole and canopy were drawn separately (seed 7: lot 82 a patio pole under a
    market canopy, lot 78 the reverse)."""
    pairs = [(pm.pick(seed, lot, "umbrella_pole", LIB), pm.pick(seed, lot, "umbrella_canopy", LIB))
             for seed in (7, 8) for lot in range(100)]
    assert all(pm.SOURCE[p.name].ref == pm.SOURCE[c.name].ref for p, c in pairs)
    assert pm.pick(7, 82, "umbrella_pole", LIB).name.replace("pole", "") == \
        pm.pick(7, 82, "umbrella_canopy", LIB).name.replace("canopy", "")
    assert len({pm.SOURCE[p.name].ref for p, _ in pairs}) == 2                # both umbrellas appear


@needs_lib
def test_a_part_without_the_rest_of_its_set_is_not_in_the_library():
    """A download whose canopy isn't built gives no pole either: pick never has half a set."""
    lib = tuple(m for m in LIB if m.name != "sf_market_umbrella_canopy")
    assert not pm._whole_set(next(m for m in LIB if m.name == "sf_market_umbrella_pole"), lib)
    assert all(pm._whole_set(m, LIB) for m in LIB)


@needs_lib
@pytest.mark.parametrize("model", LIB, ids=lambda m: m.name)
def test_library_bounds_contain_the_mesh(model):
    """library.json's bounds (and its footprint below HEAD_HEIGHT) hold every point of the built
    mesh, to float32 resolution: fits, clearances and framing read them, never the mesh."""
    stage = Usd.Stage.Open(str(LIB_DIR / model.name / "geom.usdc"))
    pts = np.concatenate([np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), np.float64)
                          for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)])
    tol = 1e-6                                       # metres: float32 resolution at prop sizes
    lo, hi = np.array(model.bounds_min), np.array(model.bounds_max)
    assert (pts >= lo - tol).all() and (pts <= hi + tol).all(), (pts.min(0) - lo, hi - pts.max(0))
    assert np.allclose(pts.min(0), lo, atol=1e-4) and np.allclose(pts.max(0), hi, atol=1e-4)   # and no looser
    low = pts[pts[:, 2] <= pm.HEAD_HEIGHT][:, :2]
    assert (low >= np.array(model.ground_min) - tol).all() and (low <= np.array(model.ground_max) + tol).all()


@needs_lib
def test_placed_carries_heading_fit_and_finish():
    p = Prop("Table", "table", (2.0, 3.0), (0.0, 1.0), "furniture_teak")
    (q,) = pm.placed(7, _yard(props=[p]), LIB)
    assert q.yaw == pytest.approx(90.0) and q.position == (2.0, 3.0, 0.0)
    assert q.color == pm.FINISHES["furniture_teak"][1] and q.label == "furniture"
    assert q.model.size[2] * q.scale[2] == pytest.approx(PROPS["table"].size[2], abs=1e-3)


def test_unmodelled_kinds_keep_their_box():
    yard = _yard(props=[Prop("Mailbox", "mailbox", (0, 0), (1, 0)), Prop("Chair_0", "chair", (2, 0), (1, 0))])
    assert [s.name for s in solids(yard, frozenset({"chair"}))] == ["Mailbox"]
    assert [s.name for s in solids(yard)] == ["Mailbox", "Chair_0"]
    assert pm.placed(7, yard, ()) == []                             # no library: nothing replaces the boxes


@needs_lib
def test_authored_props_are_labelled_instanceable_refs_with_finish_primvars(tmp_path):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    yard = _yard(props=[Prop("Chair_0", "chair", (1, 2), (0, 1), "furniture_teak"),
                        Prop("LampPost", "lamp_post", (5, 5), (1, 0))])
    paths = author_props(stage, "/World/Lots/Lot_0003", pm.placed(7, yard, LIB), str(LIB_DIR))
    assert paths == ["/World/Lots/Lot_0003/Dressing/Chair_0", "/World/Lots/Lot_0003/Dressing/LampPost"]
    for path, label in zip(paths, ("furniture", "lamp_post")):
        prim = stage.GetPrimAtPath(path)
        assert prim.IsInstance() and list(prim.GetAttribute(LABEL_ATTR).Get()) == [label]
        assert any(p.IsA(UsdGeom.Mesh) for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))
        pv = UsdGeom.PrimvarsAPI(prim)
        assert pv.GetPrimvar(pm.FINISH).GetTypeName() == Sdf.ValueTypeNames.Float4     # 12e(2)
        assert pv.GetPrimvar(pm.FINISH_RGB).GetTypeName() == Sdf.ValueTypeNames.Color3f  # 12e(5)
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]) \
        .ComputeWorldBound(stage.GetPrimAtPath(paths[1])).ComputeAlignedRange()
    assert box.GetMax()[2] == pytest.approx(2.1, abs=0.01)          # the collider (guide) isn't counted


@needs_lib
def test_scene_files_are_relative_and_exist():
    files = pm.scene_files(LIB)
    for dest, src in files.items():
        assert dest.startswith("assets/props/") and src.startswith("props/")
        assert (pm.REPO / "assets" / src).is_file()


@needs_lib
def test_scene_json_reports_a_modelled_props_own_height_not_its_box():
    """v1-yards (Dec 6): PropKind's height is only the fallback box; scene.json must give what
    stands there. A lounger's kind box is 0.45 m (back flat); the models stand 0.86-0.96 m."""
    from neighborhood.scene import _yard as scene_yard
    from neighborhood.yards import Program
    prog = Program("colonial", "none", "asphalt", "straight", "concrete", False, "none", True, False)
    props = [Prop("Lounger_0", "lounger", (0, 0), (1, 0)), Prop("Pole", "umbrella_pole", (2, 0), (1, 0)),
             Prop("Canopy", "umbrella_canopy", (2, 0), (1, 0))]
    yard = Yard(lot=5, zones=[], program=prog, props=props)
    got = scene_yard(yard, 7, LIB)["dressing"]
    for p in props:
        m = pm.pick(7, 5, p.kind, LIB)
        e = got[p.name]
        assert e["model"] == m.name
        assert e["height_m"] == pytest.approx(PROPS[p.kind].base + m.size[2] * pm.fit_scale(m, p.kind)[2], abs=1e-3)
    assert got["Lounger_0"]["height_m"] > 0.8 > PROPS["lounger"].size[2]
    assert got["Canopy"]["base_m"] == PROPS["umbrella_canopy"].base
    # an unmodelled kind keeps its box, from its base (the canopy's is 2.05 m)
    bare = scene_yard(Yard(lot=5, zones=[], program=prog, props=props), 7, ())["dressing"]
    for p in props:
        k = PROPS[p.kind]
        assert bare[p.name]["height_m"] == pytest.approx(k.base + k.size[2]) and "model" not in bare[p.name]
    assert PROPS["umbrella_canopy"].base > 0


def test_bounds_round_outward_but_keep_exact_sizes():
    from neighborhood.prop_usd import _round_out
    assert _round_out(np.array([-0.32091, 0.0]), np.floor) == (-0.321, 0.0)
    assert _round_out(np.array([0.32091, 2.67831]), np.ceil) == (0.321, 2.6784)
    assert _round_out(np.float32([0.14, 0.475]).astype(np.float64), np.ceil) == (0.14, 0.475)   # float32 noise
    assert _round_out(np.float32([-0.14]).astype(np.float64), np.floor) == (-0.14,)
