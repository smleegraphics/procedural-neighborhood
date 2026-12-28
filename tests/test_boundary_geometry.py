"""Real boundary geometry (boundary_geometry, boundary_usd): every kind builds closed, outward
pieces to its height along its lines, and authors as a labelled, collided, materialled mesh."""
from __future__ import annotations

import math

import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
from shapely.geometry import LineString

from neighborhood import boundary_geometry as bg
from neighborhood.boundary_usd import LOOKS_BY_KEY, author_boundary, texture_files
from neighborhood.texture_sets import luminance
from neighborhood.usd_checks import _solid_problems
from neighborhood.usd_looks import LABEL_ATTR
from neighborhood.yards import BOUNDARIES, Boundary

L_LINE = [(0.0, 0.0), (10.0, 0.0), (10.0, 7.3)]


def _faces(p):
    return [[tuple(p.points[i]) for i in t] for t in p.tris]


@pytest.mark.parametrize("kind", sorted(bg.BUILT_KINDS))
def test_every_kind_builds_closed_outward_pieces_to_its_height(kind):
    parts = bg.build(Boundary("Frontage", kind, [L_LINE]), seed=3)
    assert set(parts) <= set(LOOKS_BY_KEY)
    for key, p in parts.items():
        assert _solid_problems(_faces(p)) == [], (kind, key)
    pts = np.concatenate([p.points for p in parts.values()])
    k = BOUNDARIES[kind]
    assert pts[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    assert abs(pts[:, 2].max() - k.height) <= 0.05, (kind, pts[:, 2].max())
    # it stays on its line: nothing further out than half its width (plus a post, a cap or a
    # hedge's lump), times sqrt 2 at the L's mitred 90° corner (as the blockout's mitred buffer)
    reach = LineString(L_LINE).distance
    from shapely.geometry import Point
    far = max(reach(Point(x, y)) for x, y in pts[::7, :2])
    assert far <= (k.width / 2 + max(0.08, bg.HEDGE_LUMP)) * 2 ** 0.5, (kind, far)


def test_sweep_volume_is_exact_round_a_corner():
    prof = [(-0.5, 0.0), (0.5, 0.0), (0.5, 1.0), (-0.5, 1.0)]
    assert bg._signed_volume(bg.sweep(L_LINE, prof)) == pytest.approx(17.3)
    assert bg._signed_volume(bg.sweep(L_LINE, prof[::-1])) == pytest.approx(17.3)


def test_iron_fence_is_mostly_open():
    """The blockout was a solid black slab (Isaac b1, Lot_0064); bars must leave the view open."""
    p = bg.build(Boundary("Frontage", "iron_fence", [[(0.0, 0.0), (10.0, 0.0)]]))["iron"]
    # at mid-height (between the rails) sample along the run: covered where a bar or post stands
    z = 0.5 * BOUNDARIES["iron_fence"].height
    tri = p.points[p.tris]
    spans = [(t[:, 0].min(), t[:, 0].max()) for t in tri if t[:, 2].min() <= z <= t[:, 2].max()]
    xs = np.linspace(0.0, 10.0, 4001)
    covered = np.zeros(len(xs), bool)
    for a, b in spans:
        covered |= (xs >= a) & (xs <= b)
    assert covered.mean() < 0.2, covered.mean()


def test_hedges_are_deterministic_and_lumpy():
    a = bg.build(Boundary("BackBoundary", "tall_hedge", [L_LINE]), seed=5)["hedge"]
    b = bg.build(Boundary("BackBoundary", "tall_hedge", [L_LINE]), seed=5)["hedge"]
    c = bg.build(Boundary("BackBoundary", "tall_hedge", [L_LINE]), seed=6)["hedge"]
    assert np.array_equal(a.points, b.points) and not np.array_equal(a.points, c.points)


def _check_mesh(prim):
    """A mesh with its materials bound and one `st`."""
    assert prim.IsA(UsdGeom.Mesh)
    subsets = UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets()
    for t in subsets if subsets else [prim]:
        mat, _ = UsdShade.MaterialBindingAPI(t).ComputeBoundMaterial()
        assert mat, t.GetPath()
    uv = [pv.GetPrimvarName() for pv in UsdGeom.PrimvarsAPI(prim).GetPrimvars()
          if pv.GetTypeName().role == "TextureCoordinate"]
    assert uv == ["st"]


@pytest.mark.parametrize("kind", ["stone_wall"])
def test_authored_wall_is_one_labelled_collided_mesh(kind):
    stage = Usd.Stage.CreateInMemory()
    path = author_boundary(stage, 4, Boundary("Frontage", kind, [L_LINE]), 7, {}, lambda p: f"/repo/assets/{p}")
    prim = stage.GetPrimAtPath(path)
    assert path == "/World/Lots/Lot_0004/Dressing/Frontage"
    _check_mesh(prim)
    assert list(prim.GetAttribute(LABEL_ATTR).Get()) == [BOUNDARIES[kind].label]
    assert prim.HasAPI(UsdPhysics.CollisionAPI)


@pytest.mark.parametrize("kind", sorted(bg.FENCES))
def test_fence_authors_on_every_line_shape(kind):
    """Curves and stubs make panels far shorter than POST_SPACING (rungs far below 0): their
    prototype paths must still be valid."""
    stage = Usd.Stage.CreateInMemory()
    lines = [ARC, [(20.0, 0.0), (20.3, 0.0)], [(30.0, 0.0), (32.5, 0.0), (32.6, 0.1)], [(40.0, 0.0), (40.01, 0.0)]]
    path = author_boundary(stage, 4, Boundary("Frontage", kind, lines), 7, {}, lambda p: p)
    kids = stage.GetPrimAtPath(path).GetChildren()
    assert kids and all(k.IsInstance() and k.GetPrototype() for k in kids)


@pytest.mark.parametrize("kind", sorted(bg.FENCES))
def test_authored_fence_is_labelled_instances_of_shared_prototypes(kind):
    """Rule 12e(1): each instance root is labelled; each prototype holds its mesh and a guide box
    collider, so every post and panel collides on its own."""
    from neighborhood.boundary_usd import PROTOTYPES
    stage = Usd.Stage.CreateInMemory()
    path = author_boundary(stage, 4, Boundary("Frontage", kind, [L_LINE]), 7, {}, lambda p: f"/repo/assets/{p}")
    run = stage.GetPrimAtPath(path)
    kids = run.GetChildren()
    posts, panels = bg.fence_layout(L_LINE, kind, 0)
    assert len([k for k in kids if k.GetName().startswith("Post_")]) == len(posts)
    assert len([k for k in kids if k.GetName().startswith("Panel_")]) == len(panels)
    protos = {}
    for k in kids:
        assert k.IsInstance() and list(k.GetAttribute(LABEL_ATTR).Get()) == [BOUNDARIES[kind].label]
        protos.setdefault(str(k.GetPrimStack()[0].referenceList.prependedItems[0].primPath), k)
    assert all(p.startswith(PROTOTYPES) for p in protos) and len(protos) < len(kids)
    for k in protos.values():          # through an instance, as a renderer sees it (the class is abstract)
        _check_mesh(stage.GetPrimAtPath(f"{k.GetPath()}/Geom"))
        col = stage.GetPrimAtPath(f"{k.GetPath()}/Collider")
        assert col.HasAPI(UsdPhysics.CollisionAPI) and UsdGeom.Imageable(col).ComputePurpose() == UsdGeom.Tokens.guide
    # the instances' world bounds: from the ground to the fence's height, along the whole line
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(run).ComputeAlignedRange()
    assert box.GetMin()[2] == pytest.approx(0.0, abs=1e-6)
    assert box.GetMax()[2] == pytest.approx(BOUNDARIES[kind].height + 0.02, abs=1e-6)


def test_texture_files_point_at_the_house_textures():
    from neighborhood.scene_assets import REPO_ASSETS
    files = texture_files(LOOKS_BY_KEY)
    assert files and all((REPO_ASSETS / src).is_file() for src in files.values())


def test_privacy_panel_boards_are_separate_planks_with_their_own_weathering():
    rung = bg.rung_of(2.4)
    a = bg.panel_part("privacy_fence", rung, 1)["privacy_boards"]
    b = bg.panel_part("privacy_fence", rung, 1)["privacy_boards"]
    assert np.array_equal(a.points, b.points) and np.array_equal(a.tint, b.tint)
    L = bg.rung_length(rung)
    is_board = np.any(a.tint != 1.0, axis=1)                         # the frame keeps tint 1
    per_board = np.unique(a.tint[is_board].round(6), axis=0)
    n = math.ceil((L + bg.BOARD_GAP) / (bg.BOARD_W + bg.BOARD_GAP))
    assert len(per_board) == n and per_board.std(axis=0).max() > 0.02
    # each board's v stays inside one clean plank strip of the photo
    strips = [(1 - (r1 - bg.PLANK_INSET) / 1024, 1 - (r0 + bg.PLANK_INSET) / 1024) for r0, r1 in bg.PLANK_ROWS]
    for row in a.uv[is_board, 1].reshape(-1, 24):                    # 24 points a board
        assert any(lo - 1e-6 <= row.min() and row.max() <= hi + 1e-6 for lo, hi in strips)
    # neighbouring boards stand BOARD_GAP apart, the first and last flush with the post centres
    ext = sorted((q[:, 0].min(), q[:, 0].max()) for q in a.points[is_board].reshape(-1, 24, 3))
    assert np.allclose([b0 - a1 for (_, a1), (b0, _) in zip(ext, ext[1:])], bg.BOARD_GAP, atol=1e-6)
    assert ext[0][0] == pytest.approx(0.0, abs=1e-9) and ext[-1][1] == pytest.approx(L, abs=1e-9)
    # variants differ
    c = bg.panel_part("privacy_fence", rung, 2)["privacy_boards"]
    assert not np.array_equal(a.tint, c.tint)


ARC = [(5 * math.cos(a), 5 * math.sin(a)) for a in np.linspace(0, math.pi / 2, 12)]   # 0.71 m chords


@pytest.mark.parametrize("line", [L_LINE, ARC, [(0.0, 0.0), (0.3, 0.0)], [(0.0, 0.0), (2.5, 0.0), (2.6, 0.1)]],
                         ids=["corner", "curve", "short", "stub"])
@pytest.mark.parametrize("kind", sorted(bg.FENCES))
def test_fence_panels_meet_at_posts_with_no_gap_or_overlap(kind, line):
    posts, panels = bg.fence_layout(line, kind, seed=3)
    at = {q.xy for q in posts}
    assert len(at) == len(posts)                                     # a corner's post once
    for q in panels:
        assert abs(q.stretch - 1) <= 0.03                            # within 3% of its prototype
        end = (q.xy[0] + q.length * math.cos(math.radians(q.yaw)), q.xy[1] + q.length * math.sin(math.radians(q.yaw)))
        assert q.xy in at and min(math.dist(end, p) for p in at) < 1e-5   # starts and ends on a post
    # panels cover the line exactly: lengths add up to it, no overlap
    assert sum(q.length for q in panels) == pytest.approx(LineString(line).length, abs=1e-6)
    if bg.PANEL_VARIANTS.get(kind, 1) > 1:
        assert all(a.variant != b.variant for a, b in zip(panels, panels[1:]))


def test_fence_shares_prototypes():
    """A fence run instances few prototypes: one post and one panel per (rung, variant) used."""
    line = [(0.0, 0.0), (40.0, 0.0), (40.0, 33.0)]
    posts, panels = bg.fence_layout(line, "privacy_fence", seed=5)
    protos = {(q.rung, q.variant) for q in panels}
    assert len(panels) == 31 and len(protos) <= 2 * bg.PANEL_VARIANTS["privacy_fence"]


def test_privacy_fence_material_is_materialx_with_a_preview_surface():
    from neighborhood.mtlx_looks import TINT, mtlx_problems
    stage = Usd.Stage.CreateInMemory()
    path = author_boundary(stage, 2, Boundary("BackBoundary", "privacy_fence", [L_LINE]), 7, {}, lambda p: p)
    panel = stage.GetPrimAtPath(f"{path}/Panel_000")
    geom = [p for p in Usd.PrimRange(panel, Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh)][0]
    mat, _ = UsdShade.MaterialBindingAPI(geom).ComputeBoundMaterial()
    assert mat.GetSurfaceOutput("mtlx") and mat.GetSurfaceOutput()
    assert UsdGeom.PrimvarsAPI(geom).GetPrimvar(TINT).GetInterpolation() == UsdGeom.Tokens.vertex
    assert mtlx_problems(stage) == []


def test_hedge_is_the_leaf_tile_tinted_onto_its_kinds_colour():
    from neighborhood.boundary_usd import BOUNDARY_TEXTURES, HEDGE_TILE
    from neighborhood.mtlx_looks import TINT, mtlx_problems
    stage = Usd.Stage.CreateInMemory()
    path = author_boundary(stage, 3, Boundary("Frontage", "low_hedge", [L_LINE]), 7, {}, lambda p: p)
    prim = stage.GetPrimAtPath(f"{path}/Proxy")
    mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    assert mat.GetSurfaceOutput("mtlx") and mtlx_problems(stage) == []
    t = BOUNDARY_TEXTURES["hedge_leaves"]
    tint = np.asarray(UsdGeom.PrimvarsAPI(prim).GetPrimvar(TINT).Get())[:, :3]
    shown = tint.mean(axis=0) * np.asarray(t.mean) * t.gain      # what the material averages to
    want = np.asarray(BOUNDARIES["low_hedge"].color)
    assert np.allclose(shown / shown.sum(), want / want.sum(), atol=0.01)    # the kind's hue
    assert 0.7 < luminance(tuple(shown)) / luminance(tuple(want)) < 1.3       # about its brightness
    st = np.asarray(UsdGeom.PrimvarsAPI(prim).GetPrimvar("st").Get())
    assert np.ptp(st[:, 0]) == pytest.approx(LineString(L_LINE).length / HEDGE_TILE, rel=0.05)   # u: along the run


def test_dressing_check_passes_an_instanced_fence_and_catches_a_broken_one():
    from neighborhood.usd_checks import _dressing_problems
    stage = Usd.Stage.CreateInMemory()
    b = Boundary("BackBoundary", "picket_fence", [L_LINE])
    path = author_boundary(stage, 4, b, 7, {}, lambda p: p)
    item = {"prim": path, "kind": b.kind, "label": "fence", "height_m": BOUNDARIES[b.kind].height}
    lot = {"prim": "/World/Lots/Lot_0004", "yard": {"dressing": {"BackBoundary": item}}}
    checked = {}
    assert _dressing_problems(stage, UsdGeom.XformCache(), lot, checked) == []
    assert checked and all(v == ([], True) for v in checked.values())  # each prototype checked once
    stage.GetPrimAtPath(f"{path}/Panel_001").SetInstanceable(False)
    assert any("isn't an instance" in p for p in _dressing_problems(stage, UsdGeom.XformCache(), lot))


@pytest.mark.parametrize("kind", ["low_hedge", "tall_hedge"])
def test_hedge_run_is_a_body_a_proxy_and_sprig_instances(kind):
    from neighborhood import hedge_sprigs as hs
    from neighborhood.usd_checks import _dressing_problems
    stage = Usd.Stage.CreateInMemory()
    b = Boundary("Frontage", kind, [L_LINE, [(20.0, 0.0), (20.1, 0.0)]])
    path = author_boundary(stage, 3, b, 7, {}, lambda p: p)
    body, proxy = stage.GetPrimAtPath(f"{path}/Body"), stage.GetPrimAtPath(f"{path}/Proxy")
    assert UsdGeom.Imageable(body).ComputePurpose() == UsdGeom.Tokens.render and body.HasAPI(UsdPhysics.CollisionAPI)
    assert UsdGeom.Imageable(proxy).ComputePurpose() == UsdGeom.Tokens.proxy
    from neighborhood.usd_checks import _is_raised
    assert _is_raised(body) and _is_raised(proxy)      # not ground: the "faces up" check skips them
    segs = [k for k in stage.GetPrimAtPath(path).GetChildren() if k.GetName().startswith(("Seg_", "End_"))]
    n = sum(len(hs.layout(line)[0]) + 2 for line in b.lines)
    assert len(segs) == n and all(k.IsInstance() for k in segs)
    for k in segs[:1] + segs[-1:]:
        geom = stage.GetPrimAtPath(f"{k.GetPath()}/Geom")
        assert UsdGeom.Imageable(geom).ComputePurpose() == UsdGeom.Tokens.render and UsdGeom.Mesh(geom).GetDoubleSidedAttr().Get()
    item = {"prim": path, "kind": kind, "label": "hedge", "height_m": BOUNDARIES[kind].height}
    lot = {"prim": "/World/Lots/Lot_0003", "yard": {"dressing": {"Frontage": item}}}
    assert _dressing_problems(stage, UsdGeom.XformCache(), lot) == []


@pytest.mark.parametrize("line", [L_LINE, ARC, [(0.0, 0.0), (0.3, 0.0)], [(0.0, 0.0), (0.1, 0.0)]], ids=["corner", "curve", "short", "stub"])
def test_hedge_segments_cover_every_piece_unstretched(line):
    from neighborhood import hedge_sprigs as hs
    segs, caps = hs.layout(line)
    for o, t, _, L, _ in bg._segments(line):
        mine = sorted(((np.subtract(q.xy, o) @ t, q.length) for q in segs
                       if abs(math.degrees(math.atan2(t[1], t[0])) - q.yaw) < 1e-6
                       and abs(np.cross(t, np.subtract(q.xy, o))) < 1e-6), key=lambda a: a[0])
        assert mine and all(ln in hs.SEGMENT_LENGTHS for _, ln in mine)
        if L >= mine[0][1]:      # covers 0..L with no gap
            assert mine[0][0] == pytest.approx(0, abs=1e-9) and mine[-1][0] + mine[-1][1] == pytest.approx(L, abs=1e-9)
            assert all(b0 <= a0 + ln + 1e-9 for (a0, ln), (b0, _) in zip(mine, mine[1:]))
        else:                    # shorter than a segment: one, centred
            assert len(mine) == 1 and mine[0][0] == pytest.approx((L - mine[0][1]) / 2)
    assert len(caps) == 2


def test_hedge_shell_is_a_volume_of_leaves_darker_inside_within_the_clip_line():
    from neighborhood import hedge_sprigs as hs
    total = 0
    for kind in ("low_hedge", "tall_hedge"):
        seg = hs.segment(kind, 1.0, 1)
        assert np.array_equal(seg.points, hs.segment(kind, 1.0, 1).points)          # seeded
        assert not np.array_equal(seg.points, hs.segment(kind, 1.0, 2).points)      # variants differ
        h, w = BOUNDARIES[kind].height, BOUNDARIES[kind].width
        reach = hs.LUMP + hs.LEAF_LEN * 1.25
        assert seg.points[:, 2].max() < h + reach and np.abs(seg.points[:, 1]).max() < w / 2 + reach
        assert seg.points[:, 2].min() > -hs.LEAF_LEN
        # depth: leaves fill the shell, and the inner half is darker than the outer half
        leaf = seg.tints()[::7, 1][: len(seg.points) // 7]
        centre = seg.points[::7][: len(leaf)]
        r = np.hypot(centre[:, 1], np.maximum(centre[:, 2] - h / 2, 0))
        inner, outer = leaf[r < np.median(r)], leaf[r >= np.median(r)]
        assert inner.mean() < outer.mean()
        # even leaf density up to the joins (no thin, dark bands where segments meet)
        bins = np.histogram(centre[:, 0], bins=10, range=(0, 1))[0]
        assert bins.min() > 0.75 * bins.mean()
        total += sum(len(hs.segment(kind, 1.0, v).tris) for v in range(hs.SEG_VARIANTS))
        total += len(hs.segment(kind, 0.25).tris) + len(hs.end_cap(kind).tris)
    assert total < 600_000                                                          # the prototype budget
