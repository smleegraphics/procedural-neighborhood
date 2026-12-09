"""Tree library manifest and checks (the geometry itself is grown in Houdini)."""
import re
from pathlib import Path

import numpy as np
import pytest

from neighborhood.tree_library import BARK_TRIS, SPECIES, Prototype, check_library, file_name, load_manifest, write_manifest

REPO = Path(__file__).resolve().parents[1]


def _full(tmp_path, **override):
    protos = []
    for s in SPECIES.values():
        for v in range(s.variants):
            (tmp_path / file_name(s.name, v)).write_bytes(b"")
            dbh = 10.0 / (sum(s.height_dbh) / 2) if s.height_dbh else 0.0     # mid-band
            protos.append(Prototype(s.name, v, file_name(s.name, v), 10.0, 6.0, 1000, 2000, 7, 3.5, coverage_side=0.9,
                                    dbh=round(dbh, 4)))
    protos[0] = Prototype(**{**protos[0].__dict__, **override})
    write_manifest(tmp_path, protos)
    return protos


def test_species_names_are_usd_safe():
    assert all(re.match(r"^[A-Z][A-Za-z0-9]*$", n) for n in SPECIES)
    assert {s.family for s in SPECIES.values()} == {"broadleaf", "conifer", "shrub"}


def test_manifest_round_trip_and_ok(tmp_path):
    protos = _full(tmp_path)
    assert sorted(load_manifest(tmp_path), key=lambda p: (p.species, p.variant)) == \
        sorted(protos, key=lambda p: (p.species, p.variant))
    assert check_library(tmp_path) == []


def test_check_library_finds_problems(tmp_path):
    _full(tmp_path, bark_tris=BARK_TRIS * 2, height=0.0, crown_reach=2.0)
    problems = check_library(tmp_path)
    assert any("over budget" in p for p in problems) and any("bad size" in p for p in problems)
    assert any("crown reach" in p for p in problems)
    first = load_manifest(tmp_path)[0]
    (tmp_path / first.file).unlink()
    assert any("not found" in p for p in check_library(tmp_path))


def test_variant_parms_deterministic_in_range_and_distinct():
    from neighborhood.tree_library import Range, variant_parms
    oak = SPECIES["Oak"]
    a = [variant_parms(oak, v) for v in range(oak.variants)]
    assert a == [variant_parms(oak, v) for v in range(oak.variants)]          # same every run
    assert len({repr(p) for p in a}) == oak.variants                         # every variant differs
    for p in a:
        for role, parms in oak.labs.items():
            for name, spec in parms.items():
                got = p[role][name]
                if isinstance(spec, Range):
                    assert spec.lo <= got <= spec.hi
                    if isinstance(spec.lo, int) and isinstance(spec.hi, int):
                        assert isinstance(got, int)
                else:
                    assert got == spec


def test_range_rejects_reversed_bounds():
    import pytest
    from neighborhood.tree_library import Range
    with pytest.raises(ValueError):
        Range(2.0, 1.0)


def test_alpha_mask_reads_16_bit_maps_at_their_own_scale():
    import numpy as np
    from neighborhood.tree_library import alpha_mask
    v16 = np.array([[0, 300, 32000, 40000, 65535]])
    assert alpha_mask(v16, 65535).tolist() == [[False, False, False, True, True]]   # clipping to 8 bits made 300 a leaf
    rgb = np.array([[[0, 0, 0], [200, 200, 200]]], np.uint8)
    assert alpha_mask(rgb, 255).tolist() == [[False, True]]


def _area(tris):
    import numpy as np
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    return float(np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])).sum() / 2)


def _covers(tris, x, y):
    import numpy as np
    p = np.array([x, y], float)
    for t in tris:
        d = [np.cross(t[(i + 1) % 3] - t[i], p - t[i]) for i in range(3)]
        if all(v >= 0 for v in d) or all(v <= 0 for v in d):
            return True
    return False


def test_trace_pieces_keeps_holes_cuts_strips_and_stands_pieces_on_their_narrow_end():
    import numpy as np
    from neighborhood.tree_library import LeafAtlas, trace_pieces
    yy, xx = np.mgrid[:200, :200]
    mask = np.zeros((200, 200), bool)
    # A spray: a 40 x 100 px ellipse, wider at the top (teardrop), with a 10 px gap inside.
    r = ((xx - 60) / 20.0) ** 2 + ((yy - 70) / 50.0) ** 2
    mask |= (r <= 1) & ((yy < 70) | (np.abs(xx - 60) <= 20 * (1 - (yy - 70) / 50.0)))
    gap = (np.abs(xx - 60) <= 5) & (np.abs(yy - 60) <= 5)
    mask &= ~gap
    mask[120:180, 59:61] = True                          # a 2 px petiole strip hanging below it
    mask[150:160, 150:190] = True                        # a separate blade
    mask[5, 5] = True                                    # a speck: skipped
    mask[0:30, 190:200] = True                           # touches the atlas's edge (a bark strip): skipped
    atlas = LeafAtlas("c", "a", open_px=2, tol_px=1.0, min_frac=0.001, max_frac=0.5)
    pieces = trace_pieces(mask, atlas)
    assert len(pieces) == 2
    spray, blade = pieces
    assert not _covers(spray.triangles, 60.5, 60.5)                       # the gap stays open
    assert _covers(spray.triangles, 60.5, 40.5)
    drawn = (mask & (yy < 120) & (xx < 190)).sum()
    assert abs(_area(spray.triangles) - drawn) / drawn < 0.05
    assert spray.triangles[:, :, 1].max() < 125                           # the petiole strip was cut off
    assert spray.base[1] > spray.tip[1]                                   # stem at the narrow (bottom) end
    assert abs(spray.base[0] - 60) < 3 and abs(spray.tip[0] - 60) < 3
    xz = spray.leaf_xz(np.array([spray.base, spray.tip]))
    assert np.allclose(xz, [[0, 0], [0, 1]])
    uv = blade.uv(blade.triangles.reshape(-1, 2))
    assert uv.min() >= 0 and uv.max() <= 1 and 0.85 < _area(blade.triangles) / 400 <= 1   # the opening rounds corners
    exact = trace_pieces(mask[140:198, 140:198], LeafAtlas("c", "a", tol_px=1.0, max_frac=0.5))
    assert abs(abs(blade.tip[0] - blade.base[0]) - 40) < 1                # long axis found (horizontal)
    assert len(exact) == 1 and _area(exact[0].triangles) == 400                         # no opening: a box is exact


def test_upright_pieces_stand_on_their_bottom_row_whatever_their_shape():
    """A Y-shaped spray's long axis is a diagonal; upright atlases stand pieces on the
    middle of their bottom row with the tip straight above."""
    import numpy as np
    from neighborhood.tree_library import LeafAtlas, trace_pieces
    mask = np.zeros((100, 100), bool)
    mask[50:90, 48:52] = True                                          # stem, bottom at row 89
    for i in range(40):
        mask[50 - i, 48 - i:52 - i] = True                             # one long arm: a lopsided spray
    for i in range(15):
        mask[50 - i, 48 + i:52 + i] = True                             # and a short one
    upright, = trace_pieces(mask, LeafAtlas("c", "a", tol_px=0.5, upright=True))
    assert upright.base == (50.0, 90.0) and upright.tip[0] == 50.0 and upright.tip[1] <= 11
    leaning, = trace_pieces(mask, LeafAtlas("c", "a", tol_px=0.5))
    assert leaning.base[0] != leaning.tip[0]                           # the principal axis isn't vertical here


def test_crown_reach_is_the_furthest_point_from_the_trunk():
    import numpy as np
    from neighborhood.tree_library import crown_reach
    assert crown_reach(np.array([[3.0, 4.0, 9.0], [-1.0, 0.0, 2.0]])) == 5.0


def test_coverage_counts_filled_share_of_the_silhouette():
    import numpy as np
    from neighborhood.tree_library import coverage
    # A 2 x 2 m square standing in the XZ plane plus a sliver at x = 4: seen along Y the
    # silhouette (hull) is 4 x 2 m and half of it is filled; seen along X and from below
    # everything is edge-on (no area), which counts as 0. Side is the mean of both views.
    square = np.array([[[0, 0, 0], [2, 0, 0], [2, 0, 2]], [[0, 0, 0], [2, 0, 2], [0, 0, 2]]], float)
    sliver = np.array([[[4, 0, 0], [4.01, 0, 0], [4, 0, 2]]], float)
    side, below = coverage(np.concatenate([square, sliver]))
    assert side == pytest.approx(0.25, abs=0.02) and below == 0.0
    flat = np.array([[[0, 0, 0], [2, 0, 0], [2, 2, 0]], [[0, 0, 0], [2, 2, 0], [0, 2, 0]]], float)
    assert coverage(flat)[1] > 0.97                                      # a full square seen from below


def test_check_guards_each_density_presets_coverage(tmp_path):
    from neighborhood.tree_library import DENSITY_DEFAULT
    s = next(iter(SPECIES.values()))                     # _full overrides its first variant
    _full(tmp_path, coverage_side=s.density[DENSITY_DEFAULT].min_coverage - 0.05)
    assert any("covered, density" in p for p in check_library(tmp_path))
    warnings = []                                        # just under the floor: a warning, not a problem
    _full(tmp_path, coverage_side=s.density[DENSITY_DEFAULT].min_coverage - 0.01)
    assert not any("covered, density" in p for p in check_library(tmp_path, warnings))
    assert any("covered, density" in w for w in warnings)
    _full(tmp_path, density="Z")
    assert any("unknown density preset" in p for p in check_library(tmp_path))


def test_ramp_needs_ordered_positions_and_passes_through_variant_parms():
    from neighborhood.tree_library import Ramp, variant_parms
    with pytest.raises(ValueError):
        Ramp(((0.5, 1.0), (0.2, 0.0)))
    with pytest.raises(ValueError):
        Ramp(((0.0, 1.0),))
    ramp = SPECIES["Spruce"].labs["branch1"]["lat_length_ramp"]
    assert isinstance(ramp, Ramp) and variant_parms(SPECIES["Spruce"], 1)["branch1"]["lat_length_ramp"] is ramp


HYTHON_CODE = """
import hou
from neighborhood.tree_library import Ramp
from neighborhood_houdini.tree_library import _set
n = hou.node('/obj').createNode('geo').createNode('null')
g = n.parmTemplateGroup()
g.append(hou.RampParmTemplate('profile', 'Profile', hou.rampParmType.Float, default_value=4))
n.setParmTemplateGroup(g)
_set(n, {'profile': Ramp(((0.0, 0.0), (0.08, 1.0), (1.0, 0.05)))})
r = n.parm('profile').evalAsRamp()
print('RAMP', [(round(k, 6), round(v, 6)) for k, v in zip(r.keys(), r.values())], [str(b) for b in r.basis()])
"""


@pytest.mark.houdini
def test_a_ramp_replaces_the_parameter_ramp_whole():
    """_set writes a Ramp as one hou.Ramp: exactly its keys, linear, none of the default's
    left over (a 4-key default here; Labs' Length Ramp has 5). Native null + spare ramp, so
    the test doesn't need the Labs package (tests' hython loads only this checkout's)."""
    from houdini_run import HAVE_HYTHON, run_hython
    if not HAVE_HYTHON:
        pytest.skip("Houdini (hython) not installed")
    run = run_hython(["-c", HYTHON_CODE], timeout=300)
    line = next((l for l in run.stdout.splitlines() if l.startswith("RAMP")), None)
    assert line is not None, run.stdout + run.stderr
    assert line.startswith("RAMP [(0.0, 0.0), (0.08, 1.0), (1.0, 0.05)] ")
    assert line.count("rampBasis.Linear") == 3


def test_excluded_pieces_are_left_out_and_a_stale_exclude_fails():
    import numpy as np
    from neighborhood.tree_library import Exclude, LeafAtlas, trace_pieces
    mask = np.zeros((100, 100), bool)
    mask[10:40, 10:30] = True                                           # piece A
    mask[60:90, 50:70] = True                                           # piece B
    both = trace_pieces(mask, LeafAtlas("c", "a", tol_px=0.5, max_frac=0.5))
    only_b = trace_pieces(mask, LeafAtlas("c", "a", tol_px=0.5, max_frac=0.5, exclude=(Exclude((20, 20), "dried"),)))
    assert len(both) == 2 and len(only_b) == 1 and only_b[0].triangles[:, :, 1].min() >= 60
    with pytest.raises(ValueError, match="not on a piece"):           # background, not a piece
        trace_pieces(mask, LeafAtlas("c", "a", tol_px=0.5, max_frac=0.5, exclude=(Exclude((5, 95), "x"),)))
    mask[0:5, 95:100] = True                                            # an edge piece: never traced
    with pytest.raises(ValueError, match="doesn't trace"):
        trace_pieces(mask, LeafAtlas("c", "a", tol_px=0.5, max_frac=0.5, exclude=(Exclude((97, 2), "x"),)))


def test_leaf_scale_lands_each_atlas_brightness_on_its_species_leaf_and_keeps_the_photo_hue():
    from neighborhood.texture_sets import luminance
    from neighborhood.tree_library import leaf_scale
    for s in SPECIES.values():
        assert s.leaf_atlas is not None and s.leaf_albedo is not None, s.name        # every species calibrated
        k = leaf_scale(s)
        assert k[0] == k[1] == k[2]                                                   # hue kept
        assert abs(luminance(s.leaf_atlas.mean) * k[0] - s.leaf_albedo) < 1e-3
        assert 0.04 < s.leaf_albedo < 0.2


def test_atlas_mean_counts_only_kept_pieces_in_linear_light():
    import numpy as np
    from neighborhood.tree_library import Exclude, LeafAtlas, atlas_mean
    mask = np.zeros((100, 100), bool)
    mask[10:40, 10:30] = True
    mask[60:90, 50:70] = True
    colour = np.zeros((100, 100, 3), np.uint8)
    colour[10:40, 10:30] = (255, 255, 255)                              # the excluded piece: white
    colour[60:90, 50:70] = (188, 188, 188)                              # sRGB 188 = linear ~0.5
    atlas = LeafAtlas("c", "a", tol_px=0.5, max_frac=0.5, exclude=(Exclude((20, 20), "x"),))
    assert atlas_mean(colour, mask, atlas) == pytest.approx((0.5, 0.5, 0.5), abs=0.01)


def test_check_library_flags_a_tint_fallback_that_isnt_leaf_scale(tmp_path):
    from pxr import Gf, Sdf, Usd, UsdShade
    from neighborhood.tree_library import leaf_scale
    protos = _full(tmp_path)
    p = protos[0]
    stage = Usd.Stage.CreateNew(str(tmp_path / p.file))
    rd = UsdShade.Shader.Define(stage, "/Tree/Looks/Leaf/Tint")
    fb = rd.CreateInput("fallback", Sdf.ValueTypeNames.Float4)
    fb.Set(Gf.Vec4f(*leaf_scale(SPECIES[p.species]), 1))
    stage.Save()
    assert not any("tint fallback" in x for x in check_library(tmp_path))
    fb.Set(Gf.Vec4f(1, 1, 1, 1))
    stage.Save()
    assert any("tint fallback" in x for x in check_library(tmp_path))


def test_trunk_dbh_reads_the_skeleton_radius_at_breast_height():
    """Twice the skeleton's radius interpolated at 1.3 m, whatever order the points come in; 0
    when the trunk doesn't reach that high."""
    from neighborhood.tree_library import trunk_dbh
    assert trunk_dbh([2.0, 0.0, 1.0], [0.20, 0.40, 0.30]) == pytest.approx(2 * 0.27)
    assert trunk_dbh([0.0, 1.0], [0.4, 0.3]) == 0.0


def test_check_library_flags_a_trunk_out_of_proportion(tmp_path):
    from neighborhood.tree_library import HEIGHT_DBH_OAK
    _full(tmp_path, species="Oak", variant=0, file=file_name("Oak", 0), dbh=10.0 / (HEIGHT_DBH_OAK[0] - 5))
    assert any(x.startswith("Oak v0: height/DBH") for x in check_library(tmp_path))
    _full(tmp_path, species="Oak", variant=0, file=file_name("Oak", 0), dbh=0.0)
    assert any(x.startswith("Oak v0: no trunk diameter") for x in check_library(tmp_path))


# --- render / proxy purposes -----------------------------------------------------------------

def test_the_checked_in_library_passes_its_checks():
    """Every model's files, budgets, calibration and render/proxy layout (check_purposes)."""
    from neighborhood.tree_library import LIBRARY_DIR
    assert check_library(REPO / LIBRARY_DIR) == []


def _oak(tmp_path):
    import shutil
    from neighborhood.tree_library import LIBRARY_DIR
    f = tmp_path / "Oak_v0.usdc"
    shutil.copyfile(REPO / LIBRARY_DIR / "Oak_v0.usdc", f)
    return f


def test_purposes_split_the_full_tree_and_its_stand_in(tmp_path):
    """Viewport purposes (default + proxy) see only the stand-in; renderers (default + render)
    only the full tree; LOWPOLY alone (the deep ring's reference) renders."""
    from pxr import Usd, UsdGeom
    from neighborhood.tree_library import LOWPOLY, PROXY, RENDER, check_purposes
    f = _oak(tmp_path)
    assert check_purposes(f) == []
    stage = Usd.Stage.Open(str(f))
    tree = stage.GetPrimAtPath("/Tree")

    def drawn(purposes):
        return sorted({str(p.GetPath()).rsplit("/", 1)[0] for p in Usd.PrimRange(tree)
                       if p.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(p).ComputePurpose() in purposes})
    assert drawn(("default", "proxy")) == [PROXY]
    assert drawn(("default", "render")) == [RENDER]
    low = [p for p in Usd.PrimRange(stage.GetPrimAtPath(LOWPOLY)) if p.IsA(UsdGeom.Mesh)]
    assert low and all(UsdGeom.Imageable(p).ComputePurpose() == "default" for p in low)


@pytest.mark.parametrize("fault, expect", [
    ("regrown", "built from another tree"),
    ("purpose", "purpose default, expected proxy"),
    ("moved", "stand-in box off by"),
    ("missing", "needs /Tree/Render"),
])
def test_check_purposes_catches(tmp_path, fault, expect):
    """A regrown tree whose stand-in wasn't rebuilt, a lost purpose, a stand-in that doesn't
    fit its tree, an old-layout file."""
    from pxr import Gf, Usd, UsdGeom, Vt
    from neighborhood.tree_library import LOWPOLY, PROXY, RENDER, check_purposes
    f = _oak(tmp_path)
    stage = Usd.Stage.Open(str(f))
    if fault == "regrown":
        pts = UsdGeom.Mesh(stage.GetPrimAtPath(f"{RENDER}/Leaves")).GetPointsAttr()
        pts.Set(Vt.Vec3fArray([p * 1.01 for p in pts.Get()]))
    if fault == "purpose":
        UsdGeom.Imageable(stage.GetPrimAtPath(PROXY)).GetPurposeAttr().Clear()
    if fault == "moved":
        crown = UsdGeom.Mesh(stage.GetPrimAtPath(f"{LOWPOLY}/Crown"))
        moved = Vt.Vec3fArray([p + Gf.Vec3f(2, 0, 0) for p in crown.GetPointsAttr().Get()])
        crown.GetPointsAttr().Set(moved)
        crown.GetExtentAttr().Set(UsdGeom.Mesh.ComputeExtent(moved))
    if fault == "missing":
        stage.RemovePrim(PROXY)
    stage.Save()
    assert any(expect in p for p in check_purposes(f)), check_purposes(f)


def test_recorded_bounds_round_outward_and_a_stale_box_is_caught(tmp_path):
    """library.json records each model's render and stand-in boxes (instancers read them instead
    of composing the models); they contain the points and check_library flags one that's stale."""
    import dataclasses
    import shutil
    from pxr import Usd, UsdGeom
    from neighborhood.tree_library import BOUNDS_GRID, LIBRARY_DIR, RENDER, file_bounds
    lib = tmp_path / "trees"
    shutil.copytree(REPO / LIBRARY_DIR, lib)
    p = next(q for q in load_manifest(lib) if q.file == "Oak_v0.usdc")
    assert (p.render_bounds, p.proxy_bounds) == file_bounds(lib / p.file)
    import numpy as np
    stage = Usd.Stage.Open(str(lib / p.file))
    pts = np.concatenate([np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath(f"{RENDER}/{m}")).GetPointsAttr().Get())
                          for m in ("Bark", "Leaves")])
    lo, hi = np.array(p.render_bounds[0]), np.array(p.render_bounds[1])
    assert np.all(pts.min(0) - lo >= -1e-6) and np.all(pts.min(0) - lo < BOUNDS_GRID + 1e-6)    # out, by < a step
    assert np.all(hi - pts.max(0) >= -1e-6) and np.all(hi - pts.max(0) < BOUNDS_GRID + 1e-6)
    (x, y, z), top = p.render_bounds
    stale = dataclasses.replace(p, render_bounds=((x + 1.0, y, z), top))
    write_manifest(lib, [stale if q.file == p.file else q for q in load_manifest(lib)])
    assert any("bounds don't match Oak_v0.usdc" in x for x in check_library(lib))
