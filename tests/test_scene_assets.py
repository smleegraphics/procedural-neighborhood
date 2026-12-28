"""Scene assets: recorded on /World per layer, merged on the composed stage, copied into the scene.
Self-contained: a temporary folder stands in for the repo's assets/."""
from pathlib import Path

import pytest
from pxr import Sdf, Usd, UsdShade

from neighborhood import scene_assets as sa

STONE = "houses/textures/stone/stone_diff.jpg"
STONE_DEST = "assets/textures/houses/stone/stone_diff.jpg"
SIDING = "houses/textures/siding/siding_diff.jpg"
SIDING_DEST = "assets/textures/houses/siding/siding_diff.jpg"
STONE_BYTES, SIDING_BYTES = b"stone" * 10, b"siding" * 7


@pytest.fixture
def repo(tmp_path) -> Path:
    """A stand-in for the repo's assets/ folder with two small files."""
    root = tmp_path / "repo_assets"
    for rel, data in ((STONE, STONE_BYTES), (SIDING, SIDING_BYTES)):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    return root


def _two_layer_scene(out: Path) -> Path:
    """scene.usda sublayering a.usda and b.usda, each recording one asset; a uses it in a material."""
    out.mkdir(parents=True, exist_ok=True)
    for name, dest, src in (("a", STONE_DEST, STONE), ("b", SIDING_DEST, SIDING)):
        st = Usd.Stage.CreateNew(str(out / f"{name}.usda"))
        st.OverridePrim("/World")
        sa.record_assets(st, {dest: src})
        if name == "a":
            sh = UsdShade.Shader.Define(st, "/World/Looks/M/Tex")
            sh.CreateIdAttr("UsdUVTexture")
            sh.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(sa.asset_ref(dest))
        st.Save()
    root = Sdf.Layer.CreateNew(str(out / "scene.usda"))
    root.subLayerPaths.append("./a.usda")
    root.subLayerPaths.append("./b.usda")
    root.Save()
    return out / "scene.usda"


def test_records_merge_across_layers_and_copy(tmp_path, repo):
    out = tmp_path / "out"
    stage = Usd.Stage.Open(str(_two_layer_scene(out)))
    files = sa.recorded_assets(stage)
    assert files == {STONE_DEST: STONE, SIDING_DEST: SIDING}
    assert sa.copy_assets(out, files, repo) == len(STONE_BYTES) + len(SIDING_BYTES)
    assert (out / STONE_DEST).read_bytes() == STONE_BYTES
    assert sa.asset_problems(stage, out) == []


def test_missing_copy_and_uncopied_record_are_problems(tmp_path):
    out = tmp_path / "out"
    stage = Usd.Stage.Open(str(_two_layer_scene(out)))
    problems = sa.asset_problems(stage, out)
    assert any("Tex.inputs:file" in p and "is missing" in p for p in problems)
    assert any("was not copied" in p for p in problems)


def test_absolute_and_escaping_texture_paths_are_problems(tmp_path, repo):
    out = tmp_path / "out"
    stage = Usd.Stage.Open(str(_two_layer_scene(out)))
    sa.copy_assets(out, sa.recorded_assets(stage), repo)
    attr = stage.GetPrimAtPath("/World/Looks/M/Tex").GetAttribute("inputs:file")
    with Usd.EditContext(stage, stage.GetLayerStack()[1]):
        attr.Set(Sdf.AssetPath(str(repo / STONE)))
    assert any("absolute path" in p for p in sa.asset_problems(stage, out))
    with Usd.EditContext(stage, stage.GetLayerStack()[1]):
        attr.Set(Sdf.AssetPath("../elsewhere.jpg"))
    assert any("outside the scene folder" in p for p in sa.asset_problems(stage, out))


def test_copy_replaces_stale_files(tmp_path, repo):
    out = tmp_path / "out"
    stale = out / "assets" / "textures" / "old.jpg"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"x")
    sa.copy_assets(out, {STONE_DEST: STONE}, repo)
    assert not stale.exists() and (out / STONE_DEST).is_file()


@pytest.mark.parametrize("dest, src, err", [
    ("textures/x.jpg", STONE, ValueError),               # not under assets/
    ("assets/../x.jpg", STONE, ValueError),
    ("/abs/assets/x.jpg", STONE, ValueError),
    ("assets/x.jpg", "../README.md", ValueError),
    ("assets/x.jpg", "houses/textures/nope.jpg", FileNotFoundError),
])
def test_copy_refuses_bad_paths(tmp_path, repo, dest, src, err):
    with pytest.raises(err):
        sa.copy_assets(tmp_path / "out", {dest: src}, repo)


def test_copy_refuses_lfs_pointer(tmp_path, repo):
    (repo / "t").mkdir(parents=True)
    (repo / "t" / "p.jpg").write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:00\n")
    with pytest.raises(RuntimeError, match="LFS"):
        sa.copy_assets(tmp_path / "out", {"assets/p.jpg": "t/p.jpg"}, repo)


def test_record_refuses_paths_outside_assets():
    with pytest.raises(ValueError):
        sa.record_assets(Usd.Stage.CreateInMemory(), {"textures/x.jpg": STONE})


def _recorded(scene):
    """The scene's recorded assets, read from a stage that is released on return: as in
    export.write, no stage may compose the layers while localize_layers edits them."""
    return sa.recorded_assets(Usd.Stage.Open(str(scene)))


def test_localize_points_recorded_repo_paths_at_scene_copies_and_leaves_the_rest(tmp_path, repo):
    """The export ROP rewrites repo paths relative to the output file (../../assets/...).
    localize_layers maps any spelling that resolves exactly to a recorded repo file, in any
    prim (a class prim too), to ./assets/...; an unrecorded path is left for asset_problems."""
    import os
    out = tmp_path / "scene"
    out.mkdir()
    st = Usd.Stage.CreateNew(str(out / "a.usda"))
    st.OverridePrim("/World")
    sa.record_assets(st, {STONE_DEST: STONE})
    sh = UsdShade.Shader.Define(st, "/World/Looks/M/Tex")
    sh.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(sa.repo_ref(STONE, repo))          # recorded, absolute
    sh.CreateInput("rel", Sdf.ValueTypeNames.Asset).Set(os.path.relpath(repo / STONE, out))  # recorded, ../ form
    sh.CreateInput("other", Sdf.ValueTypeNames.Asset).Set(str(repo / SIDING))                 # unrecorded
    cls = st.CreateClassPrim("/_class_M")
    cls.CreateAttribute("inputs:file", Sdf.ValueTypeNames.Asset).Set(sa.repo_ref(STONE, repo))
    st.Save()
    del st                          # no open stage while localize_layers edits the layers
    root = Sdf.Layer.CreateNew(str(out / "scene.usda"))
    root.subLayerPaths.append("./a.usda")
    root.Save()
    files = _recorded(out / "scene.usda")
    sa.copy_assets(out, files, repo_assets=repo)

    assert sa.localize_layers(out, files, repo_assets=repo) == 3
    layer = Sdf.Layer.FindOrOpen(str(out / "a.usda"))
    layer.Reload(force=True)
    get = lambda p: layer.GetAttributeAtPath(p).default.path
    assert get("/World/Looks/M/Tex.inputs:file") == f"./{STONE_DEST}"
    assert get("/World/Looks/M/Tex.inputs:rel") == f"./{STONE_DEST}"
    assert get("/_class_M.inputs:file") == f"./{STONE_DEST}"
    assert get("/World/Looks/M/Tex.inputs:other") == str(repo / SIDING)
    problems = sa.asset_problems(Usd.Stage.Open(str(out / "scene.usda")), out)
    assert len(problems) == 1 and "inputs:other" in problems[0]


def test_references_and_payloads_are_localized_and_checked(tmp_path):
    """Composition arcs are asset paths too: a reference or payload to a recorded repo file
    is pointed at the scene's copy (any list: prepended, appended, explicit); an arc that
    still points at the repo is a problem."""
    repo = tmp_path / "repo_assets"
    model = "trees/Oak_v0.usda"
    (repo / "trees").mkdir(parents=True)
    m = Usd.Stage.CreateNew(str(repo / model))
    m.SetDefaultPrim(m.DefinePrim("/Tree", "Xform"))
    m.Save()
    out = tmp_path / "scene"
    out.mkdir()
    dest = "assets/trees/Oak_v0.usda"
    st = Usd.Stage.CreateNew(str(out / "scene.usda"))
    st.OverridePrim("/World")
    sa.record_assets(st, {dest: model})
    st.DefinePrim("/World/A").GetReferences().AddReference(sa.repo_ref(model, repo))
    st.DefinePrim("/World/B").GetPayloads().AddPayload(sa.repo_ref(model, repo))
    st.DefinePrim("/World/C").GetReferences().AddReference(sa.repo_ref(model, repo), position=Usd.ListPositionBackOfAppendList)
    st.Save()
    del st                          # no open stage while localize_layers edits the layers
    files = _recorded(out / "scene.usda")
    sa.copy_assets(out, files, repo_assets=repo)
    assert any("arc to" in p for p in sa.asset_problems(Usd.Stage.Open(str(out / "scene.usda")), out))  # still the repo

    assert sa.localize_layers(out, files, repo_assets=repo) == 3
    layer = Sdf.Layer.FindOrOpen(str(out / "scene.usda"))
    layer.Reload(force=True)
    assert [r.assetPath for r in layer.GetPrimAtPath("/World/A").referenceList.prependedItems] == [f"./{dest}"]
    assert [p.assetPath for p in layer.GetPrimAtPath("/World/B").payloadList.prependedItems] == [f"./{dest}"]
    assert [r.assetPath for r in layer.GetPrimAtPath("/World/C").referenceList.appendedItems] == [f"./{dest}"]
    stage = Usd.Stage.Open(str(out / "scene.usda"))
    assert sa.asset_problems(stage, out) == [] and stage.GetPrimAtPath("/World/A").GetTypeName() == "Xform"
