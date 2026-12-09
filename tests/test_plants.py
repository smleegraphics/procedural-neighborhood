"""Garden plants: the built library is real-sized and in budget (plant_models), cards cut to their
leaves, beds planted inside the beds and under the sills (plant_beds), one instancer per lot
(plant_usd)."""
from __future__ import annotations

import math
import os

import numpy as np
import shapely
import pytest
from pxr import Usd, UsdGeom
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from neighborhood import plant_models as pm
from neighborhood.params import LayoutParams
from neighborhood.plant_beds import PAVING_OVERHANG, SILL, Planted, bed_pieces, palette, paved_pieces, plant_bed
from neighborhood.plant_usd import author_plants, scene_files
from conftest import stages


# --- library ---------------------------------------------------------------------------------------

def test_library_is_real_sized_in_budget_and_its_files_exist():
    lib = pm.library()
    assert lib.variants, "run scripts/build/build_plants.py"
    assert pm.library_problems(lib) == []
    root = pm.REPO / pm.LIBRARY_DIR
    for v in lib.variants:
        assert all((root / f).is_file() for f in v.files), v.name
        assert v.usd in v.files


def test_library_problems_catch_a_wrong_unit_and_an_over_budget_plant():
    k = pm.KIND_BY_NAME["hydrangea"]
    ok = pm.Variant("hydrangea", "h", "h/h.usda", ("h/h.usda",), 1500, 1.2, 1.5, 0.15, (0.6, 1.0), fill=(0.8, 0.7))
    cm = pm.Variant("hydrangea", "h", "h/h.usda", ("h/h.usda",), 1500, 120.0, 150.0, 15.0, (0.6, 1.0), fill=(0.8, 0.7))
    fat = pm.Variant("hydrangea", "h", "h/h.usda", ("h/h.usda",), k.budget + 1, 1.2, 1.5, 0.15, (0.6, 1.0), fill=(0.8, 0.7))
    probs = lambda v: [p for p in pm.library_problems(pm.Library((v,))) if p.startswith("h:")]
    assert probs(ok) == []
    assert any("tall" in p for p in probs(cm)) and any("leaves" in p for p in probs(cm))
    assert any("triangles" in p for p in probs(fat))
    unmeasured = pm.Variant("hydrangea", "h", "h/h.usda", ("h/h.usda",), 1500, 1.2, 1.5, 0.15, (0.6, 1.0))
    assert any("fill" in p for p in probs(unmeasured))


def test_one_unit_scale_per_download_keeps_a_pack_s_sizes_relative():
    band = (2.4, 4.6)
    assert pm.unit_scale([3.0, 4.0, 5.0], band) == 1.0             # metres: kept
    s = pm.unit_scale([300.0, 400.0, 500.0], band)                    # centimetres
    assert s * 400 == pytest.approx(3.5)
    assert pm.in_band([2.0, 3.0, 4.0, 5.0], 1.0, band) == [1, 2]       # the sapling and the giant left out


def test_plants_are_grouped_by_footprint_and_picked_across_heights():
    b = lambda x0, x1, h: (np.array([x0, 0, 0.0]), np.array([x1, 1, h]))
    boxes = {"a_leaf": b(0, 1, 1), "a_stem": b(0.4, 0.6, 1.2), "b": b(3, 4, 2), "c": b(6, 7, 0.5)}
    assert pm.plants(boxes) == [["a_leaf", "a_stem"], ["b"], ["c"]]
    assert pm.pick_plants([1.0, 2.0, 0.5, 1.5, 3.0]) == [2, 3, 4]        # shortest, median, tallest


def test_cards_are_cut_to_the_leaf_drawn_on_them():
    """A 1 m square card textured with a disc of radius 0.3 (UV): the cut keeps the disc only."""
    pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    uv = pts[:, :2].copy()
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    yy, xx = np.mgrid[0:128, 0:128]
    mask = (xx + 0.5 - 64) ** 2 + (yy + 0.5 - 64) ** 2 < (0.3 * 128) ** 2
    p, u, t, _ = pm.clip_cards(pts, uv, tris, pm.mask_outline(mask))
    v = p[t]
    area = 0.5 * np.abs(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])[:, 2]).sum()
    assert area == pytest.approx(np.pi * 0.09, rel=0.03)
    assert np.all(np.hypot(p[:, 0] - 0.5, p[:, 1] - 0.5) < 0.3 + 2 / 128)
    np.testing.assert_allclose(u, p[:, :2])                              # uv carried with the points
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])[:, 2]
    assert np.all(n > 0)                                                 # the card's winding kept


def test_drop_smallest_drops_whole_pieces_smallest_first():
    sq = lambda x, s: (np.array([[x, 0, 0], [x + s, 0, 0], [x + s, s, 0], [x, s, 0]], float), np.array([[0, 1, 2], [0, 2, 3]]))
    (p1, t1), (p2, t2), (p3, t3) = sq(0, 1.0), sq(5, 0.1), sq(9, 0.5)
    pts = np.concatenate([p1, p2, p3])
    tris = np.concatenate([t1, t2 + 4, t3 + 8])
    keep = pm.drop_smallest(pts, tris, 4)
    assert keep.tolist() == [True, True, False, False, True, True]


# --- beds ------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def seed7():
    p = LayoutParams(seed=7)
    st = stages(p, "yards", "houses")
    return p, st


def test_beds_are_planted_inside_the_bed_under_the_sills_and_off_the_walk(seed7):
    """Plants under a ground-floor window or in front of a porch railing stay under its sill or top
    rail; elsewhere (corners, between windows, the walk) shrubs grow past the sill (Dec 7: Sam, lot
    64 read thin with every shrub held under 0.8 m)."""
    from neighborhood.house_facades import kit_items
    from neighborhood.plant_beds import WINDOW_CLEAR, height_limits
    from shapely.geometry import LineString
    p, st = seed7
    lib = pm.library()
    houses = {h.lot: h for h in st.houses}
    planted_lots, total, tall, shrubs = 0, 0, 0, 0
    for y in st.yards:
        h = houses.get(y.lot)
        if h is None:
            continue
        beds = [Polygon(b) for b in bed_pieces(y)]
        lim = height_limits(h, kit_items(h, p.storey_height), p.storey_height)
        spans = [(LineString([(a, b), (c, d)]), z) for a, b, c, d, z in lim]
        args = (p.seed, y.lot, h.style, bed_pieces(y), h.footprint, lib, paved_pieces(y), h.front_door, lim)
        plants = plant_bed(*args)
        assert plants == plant_bed(*args)
        paved = [Polygon(q) for q in paved_pieces(y)]
        planted_lots += bool(plants)
        total += len(plants)
        house = Polygon(h.footprint)
        for q in plants:
            pt = Point(q.position)
            assert any(b.buffer(1e-6).contains(pt) for b in beds), (y.lot, q.variant.name)
            assert not house.contains(pt)
            reach = q.variant.spread * q.scale / 2                            # crown radius
            assert all(pt.distance(w) >= reach - PAVING_OVERHANG - 1e-6 for w in paved), (y.lot, q.variant.name)
            height = q.variant.height * q.scale
            tops = [z for line, z in spans if line.distance(pt) < reach + WINDOW_CLEAR - 1e-6]
            if tops:
                assert height <= min(tops) + 1e-6, (y.lot, q.variant.name)
            if pm.KIND_BY_NAME[q.variant.kind].role == pm.SHRUB:
                tall += height > SILL
                shrubs += 1
    assert planted_lots >= 0.6 * len(houses) and total > 1000
    assert tall >= 0.2 * shrubs, (tall, shrubs)                   # shrubs clear of the windows grow past the sill


@pytest.mark.parametrize("seed", (3, 7))
def test_no_bed_sliver_and_every_bed_piece_holds_a_plant(seed):
    """Dec 7 (Sam: tiny empty beds): every bed piece is at least BED_MIN_WIDTH wide (an opening by
    half of it leaves it whole) and BED_MIN_LENGTH long, and has a plant in it. Every house with a
    bed program has beds, ranches too (their beds were all empty before Dec 7)."""
    from neighborhood.yards import BED_MIN_LENGTH, BED_MIN_WIDTH, _long_side
    p = LayoutParams(seed=seed)
    st = stages(p, "yards", "houses")
    lib = pm.library()
    houses = {h.lot: h for h in st.houses}
    styles = set()
    for y in st.yards:
        h = houses.get(y.lot)
        if h is None or y.program is None or not y.program.beds:
            continue
        # pieces, not zone polygons: a zone with a hole is cut into hole-free polygons (without_holes)
        pieces = list(shapely.get_parts(unary_union([Polygon(b) for b in bed_pieces(y)])))
        styles |= {h.style} if pieces else set()
        plants = plant_bed(p.seed, y.lot, h.style, bed_pieces(y), h.footprint, lib, paved_pieces(y), h.front_door)
        for b in pieces:
            opened = b.buffer(-BED_MIN_WIDTH / 2 + 0.01).buffer(BED_MIN_WIDTH / 2 - 0.01)
            assert opened.area >= 0.9 * b.area, (y.lot, round(b.area, 2), round(opened.area, 2))
            assert _long_side(b) >= BED_MIN_LENGTH - 1e-6, y.lot
            assert any(b.buffer(1e-6).contains(Point(q.position)) for q in plants), (y.lot, round(b.area, 2))
    assert "stone_ranch" in styles


def test_bed_palettes_mix_3_to_5_kinds_and_garden_care_varies(seed7):
    """Dec 7 (Sam: beds too uniform): each lot plants 3-5 kinds (a foundation shrub, a mass kind,
    1-2 perennials, sometimes an accent), and lush, sparse and formal gardens all occur."""
    from neighborhood.plant_beds import bed_palette
    p, st = seed7
    lib = pm.library()
    cares = set()
    for h in st.houses:
        pal = bed_palette(p.seed, h.lot, h.style, lib)
        kinds = {pal["back"], pal["mass"], pal["anchor"], pal["texture"], *pal["front"], pal["accent"]} - {None}
        assert 3 <= len(kinds) <= 5, (h.lot, kinds)
        cares.add(pal["care"])
    assert cares == {"lush", "sparse", "formal"}


def test_plant_count_is_capped_by_each_plant_s_claim(seed7):
    """Every plant claims at least CLAIM_MIN of room when spaced within its layer, so a bed holds at
    most about one plant per (CLAIM_MIN x the tightest overlap)^2 x pi of its area per layer (two:
    the planting and the second mass layer) (Dec 7: 15k plants, 2/3 tiny)."""
    from neighborhood.plant_beds import CLAIM_MIN, OVERLAP
    p, st = seed7
    lib = pm.library()
    houses = {h.lot: h for h in st.houses}
    cap = 2 / (math.pi * (CLAIM_MIN * OVERLAP[0]) ** 2)       # two layers, each spaced on its own
    for y in st.yards:
        h = houses.get(y.lot)
        if h is None or not bed_pieces(y):
            continue
        area = sum(Polygon(b).area for b in bed_pieces(y))
        n = len(plant_bed(p.seed, y.lot, h.style, bed_pieces(y), h.footprint, lib, paved_pieces(y), h.front_door))
        assert n <= cap * area + 4, (y.lot, n, round(area, 1))      # + the stoop pair and fallbacks


def test_a_lot_plants_one_shrub_kind_and_neighbours_differ():
    lib = pm.library()
    pals = [palette(7, lot, "stone_colonial", lib) for lot in range(1, 40)]
    assert all(b is not None and 1 <= len(f) <= 2 for b, f in pals)
    assert len({(b, tuple(f)) for b, f in pals}) > 5


# --- USD -------------------------------------------------------------------------------------------

def test_a_lot_s_plants_are_one_instancer_with_proxies_and_none_without_plants(seed7):
    p, st = seed7
    lib = pm.library()
    houses = {h.lot: h for h in st.houses}
    y = next(y for y in st.yards if y.lot in houses and plant_bed(p.seed, y.lot, houses[y.lot].style,
                                                                     bed_pieces(y), houses[y.lot].footprint, lib))
    h = houses[y.lot]
    plants = plant_bed(p.seed, y.lot, h.style, bed_pieces(y), h.footprint, lib)
    stage = Usd.Stage.CreateInMemory()
    path = author_plants(stage, "/World/Lots/Lot_0001", plants, "/lib/plants")
    inst = UsdGeom.PointInstancer(stage.GetPrimAtPath(path))
    assert len(inst.GetProtoIndicesAttr().Get()) == len(plants)
    protos = inst.GetPrototypesRel().GetTargets()
    assert len(protos) == len({q.variant.name for q in plants})
    for t in protos:
        render, proxy = stage.GetPrimAtPath(t.AppendChild("Render")), stage.GetPrimAtPath(t.AppendChild("Proxy"))
        assert UsdGeom.Imageable(render).GetPurposeAttr().Get() == UsdGeom.Tokens.render
        assert UsdGeom.Imageable(proxy).GetPurposeAttr().Get() == UsdGeom.Tokens.proxy
        refs = render.GetMetadata("references").GetAddedOrExplicitItems()
        assert refs[0].assetPath.startswith("/lib/plants/")
    assert author_plants(stage, "/World/Lots/Lot_0002", [], "/lib/plants") is None
    assert not stage.GetPrimAtPath("/World/Lots/Lot_0002")
    files = scene_files({q.variant for q in plants})
    assert all(k.startswith("assets/plants/") and v.startswith("plants/") for k, v in files.items())


# --- window boxes ----------------------------------------------------------------------------------

def test_window_boxes_hang_under_front_sills_clear_of_the_wall_with_flowers_in_them(seed7):
    from neighborhood.house_facades import kit_items
    from neighborhood.plant_beds import BOX_DEPTH, BOX_HEIGHT, BOX_WALL_GAP, window_boxes
    from neighborhood.plant_usd import author_window_boxes
    p, st = seed7
    lib = pm.library()
    with_boxes = 0
    for h in st.houses:
        items = kit_items(h, p.storey_height)
        boxes, flowers = window_boxes(p.seed, h, items, lib)
        assert (boxes, flowers) == window_boxes(p.seed, h, items, lib)
        with_boxes += bool(boxes)
        fd = np.array(h.front_door.facing)
        wins = [it for it in items if it.piece in ("window", "window_wide")]
        for b in boxes:
            f = np.array(b.facing)
            assert f @ fd > 0.99                                            # front facade only
            above = [it for it in wins if it.position[2] > b.centre[2]]
            win = min(above, key=lambda it: (round(np.hypot(it.position[0] - b.centre[0], it.position[1] - b.centre[1]), 2),
                                             it.position[2]))
            gap = (np.array(b.centre[:2]) - np.array(win.position[:2])) @ f - BOX_DEPTH / 2
            assert gap == pytest.approx(BOX_WALL_GAP, abs=1e-6)               # its back clear of the wall
            assert b.centre[2] + BOX_HEIGHT < win.position[2]                 # under the sill
        for q in flowers:
            b = min(boxes, key=lambda b: np.hypot(q.position[0] - b.centre[0], q.position[1] - b.centre[1])
                    + abs(q.z - b.centre[2]))
            d = np.array(q.position) - np.array(b.centre[:2])
            assert abs(d @ np.array(b.facing)) < 1e-6 and abs(d @ np.array([-b.facing[1], b.facing[0]])) < b.length / 2
            assert b.centre[2] < q.z < b.centre[2] + BOX_HEIGHT
    assert 0.1 * len(st.houses) < with_boxes < 0.6 * len(st.houses)
    stage = Usd.Stage.CreateInMemory()
    h = next(h for h in st.houses if window_boxes(p.seed, h, kit_items(h, p.storey_height), lib)[0])
    boxes, _ = window_boxes(p.seed, h, kit_items(h, p.storey_height), lib)
    m = UsdGeom.Mesh(stage.GetPrimAtPath(author_window_boxes(stage, "/World/Lots/Lot_0001", boxes)))
    assert len(m.GetFaceVertexCountsAttr().Get()) == 10 * len(boxes)
    assert author_window_boxes(stage, "/World/Lots/Lot_0002", []) is None


def test_the_budget_is_shared_by_visible_area_and_spare_triangles_move_on():
    # petals: many triangles, little area; leaves: few triangles, most of the area
    keep = pm.share_budget([90000, 5000, 10], [0.03, 0.06, 0.01], 1000)
    assert keep[2] == 10                                   # a small part keeps all it has
    assert keep[1] > keep[0] and sum(keep) <= 1000
    assert keep[1] / keep[0] == pytest.approx(2.0, rel=0.05)


def test_albedo_fit_lifts_a_dead_channel_then_scales_into_the_band():
    rose = np.array([0.169, 0.001, 0.001])                         # the rose bloom as downloaded
    t, k = pm.albedo_fit(rose)
    fixed = pm.apply_albedo(rose, t, k)
    assert fixed.min() >= pm.MIN_CHANNEL - 1e-6 and fixed @ pm.LUMA >= pm.ALBEDO_BAND[0] - 1e-6
    assert fixed[0] > 3 * fixed[1]                                  # still red
    white = np.array([0.953, 0.944, 0.991])                         # margarita petals
    assert pm.apply_albedo(white, *pm.albedo_fit(white)) @ pm.LUMA == pytest.approx(pm.ALBEDO_BAND[1], abs=1e-3)
    leaf = np.array([0.073, 0.147, 0.035])
    assert pm.albedo_fit(leaf) == (0.0, 1.0)


def test_garden_check_matches_the_manifest_count(tmp_path):
    from pxr import Usd
    from neighborhood.usd_checks import _garden_problems
    lib = pm.library()
    v = lib.variants[0]
    stage = Usd.Stage.CreateInMemory()
    plants = [Planted(v, (float(i), 0.0), 0.0, 1.0) for i in range(3)]
    author_plants(stage, "/World/Lots/Lot_0001", plants, "../assets/plants")
    lot = {"prim": "/World/Lots/Lot_0001", "garden": {"plants": 3, "window_boxes": 0}}
    assert _garden_problems(stage, lot) == []
    assert _garden_problems(stage, {**lot, "garden": {"plants": 4, "window_boxes": 0}})
    assert _garden_problems(stage, {"prim": "/World/Lots/Lot_0001"})          # planted, manifest has none


def test_every_lot_shares_one_composed_copy_of_each_plant(tmp_path):
    from pxr import UsdShade
    lib = pm.library()
    v = lib.variants[0]
    stage = Usd.Stage.CreateInMemory()
    for lot in (1, 2, 3):
        author_plants(stage, f"/World/Lots/Lot_{lot:04d}", [Planted(v, (0.0, 0.0), 0.0, 1.0)],
                      os.path.abspath(pm.LIBRARY_DIR))
    assert len(stage.GetPrototypes()) == 1
    assert [p for p in Usd.PrimRange(stage.GetPrototypes()[0]) if p.IsA(UsdShade.Material)]   # it composed
    assert not [p for p in stage.Traverse() if p.IsA(UsdShade.Material)]   # materials only in the prototype


def test_corner_shrubs_stand_in_the_back_lawn_in_the_sun_clear_of_lot_lines_and_boundaries(seed7):
    from neighborhood.plant_beds import CORNER_GAP, CORNER_KINDS, CORNER_REACH, corner_shrubs, crowns_by_lot, _obstacles
    p, st = seed7
    more = stages(p, "trees", "lots")
    crowns, outline = crowns_by_lot(more.trees, more.lots), {lot.id: Polygon(lot.polygon) for lot in more.lots}
    every = [(t.position, t.crown_reach or t.crown_diameter / 2) for t in more.trees]   # all trees, not only the lot's
    lib = pm.library()
    houses = {h.lot: h for h in st.houses}
    n = 0
    for y in st.yards:
        h = houses.get(y.lot)
        if h is None or not y.program:
            continue
        over = crowns.get(y.lot, ())
        got = corner_shrubs(p.seed, y, h, lib, outline[y.lot].exterior.coords[:-1], over, _obstacles(y))
        assert got == corner_shrubs(p.seed, y, h, lib, outline[y.lot].exterior.coords[:-1], over, _obstacles(y))
        lawn = unary_union([Polygon(q) for z in y.zones if z.name == "BackLawn" for q in z.polygons])
        lawn = list(getattr(lawn, "geoms", [lawn]))        # stored as abutting pieces: one lawn
        for q in got:
            n += 1
            assert q.variant.kind in CORNER_KINDS
            r = q.variant.spread * q.scale / 2
            crown = Point(q.position).buffer(r - 1e-3)
            assert any(piece.buffer(-CORNER_GAP + 1e-3).contains(crown) for piece in lawn), y.lot
            shade = [math.dist(q.position, pos) - reach - r for pos, reach in every]
            assert min(shade) >= 0, (y.lot, min(shade))                              # under no tree's crown
            assert all(Point(q.position).distance(o) >= r + CORNER_GAP - 1e-3 for o in _obstacles(y)), y.lot
            near = min(Point(q.position).distance(Point(c)) for c in outline[y.lot].exterior.coords)
            assert near <= CORNER_REACH * r + CORNER_GAP + 0.5, (y.lot, near)   # by a corner of the lot
    assert n > 0


def test_every_kind_is_planted_somewhere_on_seeds_1_to_7_or_dropped_with_a_reason():
    import collections
    from neighborhood.plant_beds import crowns_by_lot, garden
    lib = pm.library()
    seen = collections.Counter()
    for seed in range(1, 8):
        p = LayoutParams(seed=seed)
        st = stages(p, "yards", "houses", "trees", "lots")
        houses, crowns = {h.lot: h for h in st.houses}, crowns_by_lot(st.trees, st.lots)
        for lot, y in zip(st.lots, st.yards):
            if y.program:
                g = garden(seed, y, houses.get(y.lot), p.storey_height, lib, lot.polygon, crowns.get(y.lot, ()))
                seen.update(q.variant.kind for q in g.plants)
    assert sorted(k.name for k in pm.KINDS if k.name not in seen) == []
    assert not set(pm.DROPPED) & {k.name for k in pm.KINDS}
    assert all(len(why) > 20 for why in pm.DROPPED.values())


def test_lot_corners_are_the_convex_corners_sharper_than_the_angle():
    from neighborhood.lots import lot_corners
    sq = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    assert sorted(lot_corners(sq)) == [(0, 0), (0, 10), (10, 0), (10, 10)]
    assert sorted(lot_corners(Polygon(list(sq.exterior.coords)[::-1]))) == sorted(lot_corners(sq))   # either winding
    ell = Polygon([(0, 0), (10, 0), (10, 5), (5, 5), (5, 10), (0, 10)])    # (5, 5) is reflex
    assert (5, 5) not in lot_corners(ell) and len(lot_corners(ell)) == 5
    blunt = Polygon([(0, 0), (10, 0), (14, 4), (10, 8), (0, 8)])           # 135-degree vertices
    assert (10, 0) not in lot_corners(blunt, 135.0)


def _garden_args(p, st, lib):
    from neighborhood.house_facades import kit_items
    from neighborhood.plant_beds import bed_palette, height_limits
    houses = {h.lot: h for h in st.houses}
    for y in st.yards:
        h = houses.get(y.lot)
        if h is None or not bed_pieces(y):
            continue
        lim = height_limits(h, kit_items(h, p.storey_height), p.storey_height)
        yield y, h, bed_palette(p.seed, h.lot, h.style, lib)["care"], plant_bed(
            p.seed, y.lot, h.style, bed_pieces(y), h.footprint, lib, paved_pieces(y), h.front_door, lim)


def test_upright_shrubs_stand_only_in_short_runs(seed7):
    """An upright dense kind (pm.UPRIGHT) anchors the corners and bed ends: along any bed piece, no
    more than UPRIGHT_RUN of its plants stand in a row (Dec 7: a variant with upright euonymus as the
    mass read as a wall of identical columns)."""
    from neighborhood.lots import _long_axis
    from neighborhood.plant_beds import UPRIGHT_RUN
    p, st = seed7
    lib = pm.library()
    longest = 0
    for y, h, care, plants in _garden_args(p, st, lib):
        if care == "formal":
            continue                                      # a clipped hedge row is one kind by design
        for piece in shapely.get_parts(unary_union([Polygon(b) for b in bed_pieces(y)])):
            u = _long_axis(piece)[0]
            row = sorted((q.position[0] * u[0] + q.position[1] * u[1], q.variant.kind) for q in plants
                         if pm.KIND_BY_NAME[q.variant.kind].role == pm.SHRUB
                         and piece.buffer(0.05).contains(Point(q.position)))
            run = 0
            for i, (_, k) in enumerate(row):
                run = run + 1 if i and row[i - 1][1] == k else 1
                if pm.KIND_BY_NAME[k].form == pm.UPRIGHT:
                    longest = max(longest, run)
                    assert run <= UPRIGHT_RUN, (y.lot, k, run)
    assert longest >= 1                                   # upright anchors are planted at all


def _fill_cover(plants, piece, res=0.05) -> float:
    """Top-down share of `piece` its plants' meshes cover (Variant.fill; overlaps 1 - prod(1 - f))."""
    x0, y0, x1, y1 = piece.bounds
    xs, ys = np.meshgrid(np.arange(x0, x1, res) + res / 2, np.arange(y0, y1, res) + res / 2)
    inside = shapely.contains_xy(piece, xs, ys)
    bare = np.ones_like(xs)
    for q in plants:
        r = q.variant.spread * q.scale / 2
        bare[(xs - q.position[0]) ** 2 + (ys - q.position[1]) ** 2 < r * r] *= 1 - q.variant.fill[0]
    return float((1 - bare)[inside].sum()), float(inside.sum())


def test_lush_beds_are_mostly_covered_by_foliage_not_bounds(seed7):
    """Dec 7 (Sam: beds read empty): weighted by how much of its bounds each mesh fills, plants cover
    at least 80% of lush beds from above (they measured 35% when spaced by bounding crowns)."""
    p, st = seed7
    lib = pm.library()
    got = area = 0.0
    for y, h, care, plants in _garden_args(p, st, lib):
        if care != "lush":
            continue
        for piece in shapely.get_parts(unary_union([Polygon(b) for b in bed_pieces(y)])):
            g, a = _fill_cover([q for q in plants if q.z == 0], piece)
            got, area = got + g, area + a
    assert area > 0 and got / area >= 0.8, round(got / area, 3)


def test_window_boxes_are_labelled_planter_and_the_garden_check_holds_them_to_it():
    from neighborhood.plant_beds import WindowBox
    from neighborhood.plant_usd import WINDOW_BOX_LABEL, author_window_boxes
    from neighborhood.usd_checks import _garden_problems
    from neighborhood.usd_looks import get_label, set_label
    stage = Usd.Stage.CreateInMemory()
    box = WindowBox((0.0, 0.0, 1.0), (1.0, 0.0), 1.2, (0.9, 0.9, 0.9))
    path = author_window_boxes(stage, "/World/Lots/Lot_0001", [box])
    assert get_label(stage.GetPrimAtPath(path)) == [WINDOW_BOX_LABEL] == ["planter"]
    lot = {"prim": "/World/Lots/Lot_0001", "garden": {"plants": 0, "window_boxes": 1}}
    assert _garden_problems(stage, lot) == []
    set_label(stage.GetPrimAtPath(path), "wall")
    assert _garden_problems(stage, lot)
