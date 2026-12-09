"""House finishes: picks per house, tints that land on the target colour, materials bound by
surface with world-scale st."""
import json
import math
from pathlib import Path

import numpy as np
import pytest
from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt

from neighborhood import house_materials as hm
from neighborhood.house_looks import (LOOKS, SUBSET_FAMILY, dress_house_materials, face_normals, house_material_problems,
                                      planar_st)
from neighborhood.params import LayoutParams
from houdini_run import HAVE_HYTHON, run_hython
from conftest import stages, fresh_stages

REPO = Path(__file__).resolve().parents[1]


def test_every_finish_texture_exists_and_tints_hit_their_targets():
    for name, t in hm.TEXTURE_SETS.items():
        for f in hm.texture_files(name):
            assert (REPO / "assets" / f).is_file(), f
    for style, (finishes, weights) in hm.WALL_FINISHES.items():
        assert len(finishes) == len(weights)
        for f in finishes:
            mean = hm.TEXTURE_SETS[f.texture].mean
            assert all(math.isclose(m * k, c, rel_tol=1e-3) for m, k, c in zip(mean, f.tint, f.color))
    names = [hm.material_name(f) for f in hm._all_textured()]
    assert len(names) == len(set(names))                  # one material per (texture, colour)


def test_looks_are_deterministic_by_style_and_neighbours_rarely_match():
    p = stages(LayoutParams(seed=7), "houses")
    again = fresh_stages(LayoutParams(seed=7), "houses")
    assert [h.look for h in p.houses] == [h.look for h in again.houses]
    for h in p.houses:
        assert h.look.walls in hm.WALL_FINISHES[h.style][0]
        assert h.look.roof in hm.ROOF_FINISHES[h.style]
        assert h.wall_color == h.look.walls.color
    from shapely.geometry import Polygon
    c = {h.lot: Polygon(h.footprint).centroid for h in p.houses}
    pairs = [(a, b) for i, a in enumerate(p.houses) for b in p.houses[i + 1:]
             if a.style == b.style and c[a.lot].distance(c[b.lot]) < hm.NEIGHBOUR_RADIUS]
    same = sum(a.look.walls == b.look.walls for a, b in pairs)
    assert pairs and same / len(pairs) < 0.1, (same, len(pairs))


def _one_face(poly, left=False, tile=(1.0, 1.0)):
    idx = list(range(len(poly)))
    n = face_normals(poly, [len(poly)], idx, left)
    return n[0], planar_st(poly, [len(poly)], idx, n, [tile])


def test_planar_st_runs_along_and_up_in_metres():
    wall = [(0, 0, 0), (0, 2, 0), (0, 2, 3), (0, 0, 3)]           # faces +X (counter-clockwise from outside)
    n, st = _one_face(wall, tile=(2.0, 1.5))
    assert n == pytest.approx((1, 0, 0))
    assert st[1][0] - st[0][0] == pytest.approx(1.0)            # 2 m along = one 2 m repeat
    assert st[3][1] - st[0][1] == pytest.approx(2.0)            # 3 m up = two 1.5 m repeats
    slope = [(0, 0, 0), (0, 4, 0), (-3, 4, 4), (-3, 0, 4)]      # a roof rising away from +X
    _, sst = _one_face(slope)
    assert sst[3][1] - sst[0][1] == pytest.approx(5.0)          # 5 m up the slope
    assert _one_face(wall, left=True)[0] == pytest.approx((-1, 0, 0))


def _reference_st(pts, counts, indices, left, tiles):
    """The per-face Python this module used before it was vectorised (kept to pin the results)."""
    def cross(a, b):
        return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

    def dot(a, b):
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    def unit(a):
        n = math.sqrt(dot(a, a))
        return (a[0] / n, a[1] / n, a[2] / n) if n > 0 else (0.0, 0.0, 0.0)

    out, k = [], 0
    for c, tile in zip(counts, tiles):
        p = [tuple(float(v) for v in pts[i]) for i in indices[k:k + c]]
        k += c
        n = [0.0, 0.0, 0.0]
        for a, b in zip(p, p[1:] + p[:1]):
            n[0] += (a[1] - b[1]) * (a[2] + b[2])
            n[1] += (a[2] - b[2]) * (a[0] + b[0])
            n[2] += (a[0] - b[0]) * (a[1] + b[1])
        n = unit(tuple(n))
        n = (-n[0], -n[1], -n[2]) if left else n
        t = unit(cross((0.0, 0.0, 1.0), n) if abs(n[2]) < 0.999 else (1.0, 0.0, 0.0))
        b = cross(n, t)
        out += [(dot(q, t) / tile[0], dot(q, b) / tile[1]) for q in p]
    return np.array(out)


@pytest.mark.parametrize("left", [False, True])
def test_vectorised_st_matches_the_per_face_reference(left):
    """Random planar polygons in every orientation, incl. flat ones up and down, shared corners
    and shuffled indices: same st as the old per-face code, identical once stored as float32."""
    rng = np.random.default_rng(3)
    polys = []
    for i in range(800):
        k = int(rng.integers(3, 9))
        ang = np.sort(rng.uniform(0, 2 * math.pi, k))
        r = rng.uniform(1, 9)
        local = np.stack([np.cos(ang) * r, np.sin(ang) * r, np.zeros(k)], 1)
        axis = np.array([0.0, 0.0, rng.choice([-1.0, 1.0])]) if i % 4 == 0 else rng.normal(size=3)
        q, _ = np.linalg.qr(np.column_stack([axis, rng.normal(size=(3, 2))]))
        polys.append(local[:, [1, 2, 0]] @ q.T + rng.uniform(-60, 60, 3))
    pts = np.concatenate(polys).astype(np.float32)
    counts = [len(p) for p in polys]
    perm = rng.permutation(len(pts))                       # indices into a shuffled point array
    pts = pts[np.argsort(perm)]
    indices = perm.tolist()
    tiles = rng.uniform(0.5, 3.0, (len(polys), 2))
    st = planar_st(pts, counts, indices, face_normals(pts, counts, indices, left), tiles)
    ref = _reference_st(pts, counts, indices, left, [tuple(t) for t in tiles])
    assert np.abs(st - ref).max() < 1e-9
    assert (st.astype(np.float32) == ref.astype(np.float32)).mean() > 0.9999


def _house(stage, lot, faces):
    """A Walls mesh from (surface, polygon) pairs."""
    pts, counts, idx, surf = [], [], [], []
    for s, poly in faces:
        counts.append(len(poly))
        idx += list(range(len(pts), len(pts) + len(poly)))
        pts += poly
        surf.append(s)
    m = UsdGeom.Mesh.Define(stage, f"/World/Lots/Lot_{lot:04d}/House/Walls")
    m.CreatePointsAttr(pts)
    m.CreateFaceVertexCountsAttr(counts)
    m.CreateFaceVertexIndicesAttr(idx)
    m.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    UsdGeom.PrimvarsAPI(m.GetPrim()).CreatePrimvar("house_surface", Sdf.ValueTypeNames.StringArray,
                                                    UsdGeom.Tokens.uniform).Set(surf)
    return m


def test_materials_bound_by_surface_shared_across_houses_and_checked():
    stage = Usd.Stage.CreateInMemory()
    wall = [(0, 0, 0), (0, 2.5, 0), (0, 2.5, 3), (0, 0, 3)]
    gable = [(0, 0, 3), (0, 2.5, 3), (0, 1.25, 4)]              # coplanar with the wall above it
    post = [(1, 0, 0), (1, 0.2, 0), (1, 0.2, 2), (1, 0, 2)]
    for lot in (1, 2):
        _house(stage, lot, [("wall", wall), ("wall", gable), ("trim", post)])
    stone = hm.WALL_FINISHES["stone_colonial"][0][0]
    look = hm.Look(stone, hm.ROOF_FINISHES["stone_colonial"][0], hm.TRIM["stone_colonial"])
    n = dress_house_materials(stage, {1: look, 2: look}, lambda h: int(h.GetParent().GetName()[4:]))
    assert n == 4 and house_material_problems(stage) == []
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Lots/Lot_0001/House/Walls"))
    subsets = {s.GetPrim().GetName(): list(s.GetIndicesAttr().Get())
               for s in UsdGeom.Subset.GetGeomSubsets(mesh, UsdGeom.Tokens.face, SUBSET_FAMILY)}
    assert subsets == {"wall": [0, 1], "trim": [2]}
    mats = [p for p in stage.Traverse() if p.IsA(UsdShade.Material) and str(p.GetPath()).startswith(LOOKS)]
    assert len(mats) == 2                                        # stone + trim paint, shared by both houses
    st = UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar("st").Get()
    tile = hm.TEXTURE_SETS[stone.texture].tile
    assert st[1][0] - st[0][0] == pytest.approx(2.5 / tile[0])  # metres / tile
    assert st[4][1] == pytest.approx(st[3][1])                  # the gable's base continues the wall's top edge
    color = stage.GetPrimAtPath(f"{LOOKS}/{hm.material_name(stone)}/Color")
    scale = color.GetAttribute("inputs:scale").Get()
    assert tuple(scale)[:3] == pytest.approx(stone.tint)
    # planted fault: a face left out of every subset
    s = UsdGeom.Subset.GetGeomSubsets(mesh, UsdGeom.Tokens.face, SUBSET_FAMILY)[0]
    s.GetIndicesAttr().Set(Vt.IntArray(list(s.GetIndicesAttr().Get())[:-1]))
    assert any("subsets cover" in p for p in house_material_problems(stage))


@pytest.mark.houdini
@pytest.mark.skipif(not HAVE_HYTHON, reason="Houdini (hython) not installed")
def test_recorded_texture_means_match_the_images():
    run = run_hython([str(REPO / "scripts" / "assets" / "measure_house_textures.py")])
    assert run.returncode == 0, run.stdout + run.stderr
    out = run.stdout
    measured = json.loads(out[out.index("{"):])
    for name, t in hm.TEXTURE_SETS.items():
        assert measured[name]["mean"] == pytest.approx(list(t.mean), abs=2e-3), name
        assert measured[name]["rough_map"] == pytest.approx(list(t.rough_map), abs=0.02), name


# --- house tone (LayoutParams.house_tone) ----------------------------------------------------

def _all_finish_sets():
    for style, (finishes, weights) in hm.WALL_FINISHES.items():
        yield f"walls_{style}", finishes, weights
    for style, roofs in hm.ROOF_FINISHES.items():
        yield f"roof_{style}", roofs, (1.0,) * len(roofs)


def test_tone_zero_leaves_every_weight_exactly_as_it_was():
    for name, finishes, weights in _all_finish_sets():
        assert hm.toned(finishes, weights, 0.0) == tuple(weights), name


@pytest.mark.parametrize("tone", [1.0, -1.0, 0.5])
def test_tone_makes_the_lightest_finish_tone_ratio_times_likelier_than_the_darkest(tone):
    for name, finishes, weights in _all_finish_sets():
        lum = [hm.luminance(f.color) for f in finishes]
        lo, hi = lum.index(min(lum)), lum.index(max(lum))
        if lum[lo] == lum[hi]:
            continue
        t = hm.toned(finishes, weights, tone)
        ratio = (t[hi] / weights[hi]) / (t[lo] / weights[lo])
        assert math.isclose(ratio, hm.TONE_RATIO ** tone, rel_tol=1e-9), name


def test_house_tone_shifts_the_mean_wall_and_roof_luminance():
    """400 houses on a 100 m grid (no neighbour rule between them), every style: the mean
    luminance of the picked walls and roofs rises with house_tone."""
    styles = list(hm.WALL_FINISHES)
    houses = [(i, styles[i % len(styles)], ((i % 20) * 100.0, (i // 20) * 100.0)) for i in range(400)]

    def means(tone):
        looks = hm.pick_looks(7, houses, tone).values()
        return (np.mean([hm.luminance(l.walls.color) for l in looks]), np.mean([hm.luminance(l.roof.color) for l in looks]))
    dark, mid, light = means(-1.0), means(0.0), means(1.0)
    assert dark[0] < mid[0] < light[0], (dark, mid, light)
    assert dark[1] < mid[1] < light[1], (dark, mid, light)


@pytest.mark.parametrize("tone", [-1.01, 1.01])
def test_house_tone_out_of_range_is_refused(tone):
    with pytest.raises(ValueError):
        LayoutParams(house_tone=tone)


def test_every_house_and_kit_colour_is_a_plausible_albedo():
    """Linear luminance between real black paint and fresh white paint (ALBEDO_BAND), so nothing
    renders as a black hole or blows out in sun."""
    from neighborhood.house_facades import KIT
    from neighborhood.house_materials import (ALBEDO_BAND, DOOR_PAINTS, GARAGE_PAINTS, ROOF_FINISHES, SHUTTER_PAINTS, STONE_PLAIN, TRIM,
                                              WALL_FINISHES, luminance)
    from neighborhood.kit_pieces import PART_COLORS
    colours = {f"door paint {i}": c for i, c in enumerate(DOOR_PAINTS)}
    colours |= {f"shutter paint {i}": c for i, c in enumerate(SHUTTER_PAINTS)}
    colours |= {f"garage paint {i}": c for i, c in enumerate(GARAGE_PAINTS)}
    colours |= {f"trim {s}": f.color for s, f in TRIM.items()}
    colours |= {f"walls {s} {i}": f.color for s, (fs, _) in WALL_FINISHES.items() for i, f in enumerate(fs)}
    colours |= {f"roof {s} {i}": f.color for s, fs in ROOF_FINISHES.items() for i, f in enumerate(fs)}
    colours |= {f"kit part {k}": c for k, c in PART_COLORS.items() if c is not None}
    colours |= {f"kit {k}": p.color for k, p in KIT.items()}
    colours["plain stone"] = STONE_PLAIN.color
    lo, hi = ALBEDO_BAND
    bad = {k: round(luminance(c), 3) for k, c in colours.items() if not lo <= luminance(c) <= hi}
    assert not bad, bad
