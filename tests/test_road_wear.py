"""The pavement's baked wear (road_wear) and how the road material reads it (mtlx_looks `wear`)."""
import numpy as np
import pytest
from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt
from shapely.geometry import LineString

from neighborhood.mtlx_looks import MTLX_NODES, PREVIEW_NODES, mtlx_problems
from neighborhood.road_cracks import SAMPLES
from neighborhood.params import LayoutParams
from neighborhood.road_wear import CRACK_JUNCTION, TRACK_FROM_LANE, WEAR_HI, WEAR_LO, WEAR_RES, WearMap, bake, write_wear
from neighborhood.streets import junction_box, junctions, plan_streets
from neighborhood.usd_looks import dress_ground, look_problems


@pytest.fixture(scope="module")
def net():
    return plan_streets(LayoutParams(seed=7))


@pytest.fixture(scope="module")
def baked(net):
    return bake(net, 7)


def _mult(g):
    return WEAR_LO + np.asarray(g, dtype=np.float64) / 255 * (WEAR_HI - WEAR_LO)


def _sample(img, origin, size, xy):
    h, w = img.shape
    col = int((xy[0] - origin[0]) / WEAR_RES)
    row = int(h - 1 - (xy[1] - origin[1]) / WEAR_RES)
    return img[row, col]


def test_bake_is_deterministic_and_neutral_off_the_roads(net, baked):
    value, rough, crack, origin, size = baked
    again = bake(net, 7)
    assert all(np.array_equal(a, b) for a, b in zip((value, rough, crack), again))
    other = bake(net, 8)
    assert not np.array_equal(value, other[0]) and not np.array_equal(crack, other[2])   # follow the seed
    for m in (value, rough):                                    # the border the material clamps to is unworn
        assert np.allclose(_mult(m[0]), 1.0, atol=0.01) and np.allclose(_mult(m[:, -1]), 1.0, atol=0.01)
    assert crack[0].max() == 0 and crack[:, -1].max() == 0      # and uncracked


def test_wheel_paths_darker_and_smoother_gutters_lighter(net, baked):
    """Along the longest road, averaged over its length: tyre tracks below the lane centre in
    value and roughness; the gutter band above it in value."""
    value, rough, crack, origin, size = baked
    rd = max(net.roads, key=lambda r: LineString(r.points).length)
    line = LineString(rd.points)
    lane = rd.width / 4

    def mean(img, n):
        c = line.offset_curve(n)
        return np.mean([_mult(_sample(img, origin, size, (p.x, p.y)))
                        for p in (c.interpolate(t) for t in np.linspace(5, c.length - 5, 200))])

    centre, track, gutter = lane, lane + TRACK_FROM_LANE, rd.width / 2 - 0.3
    assert mean(value, track) < mean(value, centre) - 0.03
    assert mean(rough, track) < mean(rough, centre) - 0.03
    assert mean(value, gutter) > mean(value, centre) + 0.03


def _along(img, origin, size, c, box=None, inside=True):
    """Samples of `img` every 0.15 m along curve `c`, inside (or outside) polygon `box`."""
    from shapely.geometry import Point
    pts = [c.interpolate(t) for t in np.arange(0.5, c.length - 0.5, WEAR_RES)]
    if box is not None:
        pts = [p for p in pts if box.contains(Point(p.x, p.y)) == inside]
    return np.array([_sample(img, origin, size, (p.x, p.y)) for p in pts], dtype=np.float64)


def test_crack_mask_high_in_wheel_paths_low_mid_lane(net, baked):
    """Over every road, outside the junctions (which crack evenly): the crack mask is several
    times higher on the tyre tracks than at the lane centres (between them), and the lane centres
    are nearly sound."""
    from shapely.ops import unary_union
    value, rough, crack, origin, size = baked
    boxes = unary_union([junction_box(m).buffer(1.0) for m in junctions(net) if m.kind != "bend"])
    track, mid = [], []
    for rd in net.roads:
        line = LineString(rd.points)
        for lane in (-rd.width / 4, rd.width / 4):
            track.append(_along(crack, origin, size, line.offset_curve(lane + TRACK_FROM_LANE), boxes, inside=False))
            mid.append(_along(crack, origin, size, line.offset_curve(lane), boxes, inside=False))
    t, m = np.concatenate(track) / 255, np.concatenate(mid) / 255
    assert t.mean() > 3 * m.mean() and m.mean() < 0.06, (t.mean(), m.mean())
    assert (t > 0.5).mean() > 0.15 and (t < 0.05).mean() > 0.15        # cracked stretches and sound ones


def test_tracks_stop_at_junction_mouths(net, baked):
    """Inside each junction box no straight tyre track (or crack band) carries on across: along a
    road's track lines the box is no darker, nor more cracked, than along its lane centres."""
    value, rough, crack, origin, size = baked
    checked = 0
    for m in junctions(net):
        if m.kind == "bend":
            continue
        box = junction_box(m)
        core = box.buffer(-0.8)
        for rd in (m.a, m.b):
            line = LineString(rd.points)
            for lane in (-rd.width / 4, rd.width / 4):
                tr = [_along(value, origin, size, line.offset_curve(lane + s * TRACK_FROM_LANE), core)
                      for s in (-1, 1)]
                ce = _along(value, origin, size, line.offset_curve(lane), core)
                tr = np.concatenate(tr)
                if len(tr) < 8 or len(ce) < 4:
                    continue
                checked += 1
                assert np.median(_mult(tr)) > np.median(_mult(ce)) - 0.03, (m.point, rd.id)
                ctr = np.concatenate([_along(crack, origin, size, line.offset_curve(lane + s * TRACK_FROM_LANE), core)
                                      for s in (-1, 1)])
                assert ctr.max() / 255 <= CRACK_JUNCTION + 0.01, (m.point, rd.id)     # only the box's even level
    assert checked >= 4


def test_st_reaches_the_map_where_the_point_is():
    """uv = st * scale + shift lands on the point's own place in the map, for any tile and offset."""
    wm = WearMap("v.png", "r.png", (-310.0, -204.0), (620.0, 424.0))
    tile, offset = (3.0, 3.0), (0.37, 0.61)
    for x, y in ((-310.0, -204.0), (0.0, 0.0), (120.5, -33.25), (310.0, 220.0)):
        st = (x / tile[0] + offset[0], y / tile[1] + offset[1])
        (a, b), (c, d) = wm.st_transform(tile, offset)
        assert (st[0] * a + c, st[1] * b + d) == pytest.approx(((x + 310) / 620, (y + 204) / 424), abs=1e-6)


def test_the_road_material_multiplies_in_its_wear(tmp_path, net):
    stage = Usd.Stage.CreateInMemory()
    m = UsdGeom.Mesh.Define(stage, "/World/Roads/Road_000")
    m.CreatePointsAttr([(0, 0, 0), (10, 0, 0), (10, 8, 0)])
    m.CreateFaceVertexCountsAttr([3])
    m.CreateFaceVertexIndicesAttr([0, 1, 2])
    pv = UsdGeom.PrimvarsAPI(m)
    for k, v in (("zone", "Road"), ("surface", "road")):
        pv.CreatePrimvar(k, Sdf.ValueTypeNames.StringArray, UsdGeom.Tokens.uniform).Set(Vt.StringArray([v]))
    wear = write_wear(net, 7, tmp_path, "generated/road_wear")
    assert (tmp_path / wear.value).exists() and (tmp_path / wear.rough).exists()
    assert write_wear(net, 7, tmp_path, "generated/road_wear") == wear          # same content, same files
    dress_ground(stage, 7, "minimal", wear)
    mat, _ = UsdShade.MaterialBindingAPI(m.GetPrim()).ComputeBoundMaterial()
    assert mat.GetPath().name.endswith("_Worn")
    files = [p.GetAttribute("inputs:file").Get().path for p in Usd.PrimRange(mat.GetPrim())
             if p.GetName().startswith("wear_img")]
    assert sorted(f.rsplit("/", 1)[-1] for f in files) == sorted(p.rsplit("/", 1)[-1] for p in (wear.value, wear.rough))
    names = [p.GetAttribute("inputs:file").Get().path.rsplit("/", 1)[-1] for p in Usd.PrimRange(mat.GetPrim())
             if p.GetName().startswith("crack_") and p.GetAttribute("inputs:file")]
    assert sorted(set(names)) == sorted(p.rsplit("/", 1)[-1] for p in (wear.crack, wear.crack_value, wear.crack_rough))
    reads = len(SAMPLES)                                       # each read samples the same two tiles: no new texture
    assert sorted(names.count(f) for f in set(names)) == [1, reads, reads]
    ids = [UsdShade.Shader(p).GetIdAttr().Get() for p in Usd.PrimRange(mat.GetPrim()) if p.IsA(UsdShade.Shader)]
    assert set(ids) <= MTLX_NODES | PREVIEW_NODES, set(ids) - (MTLX_NODES | PREVIEW_NODES)
    assert ids.count("ND_rotate2d_vector2") == sum(1 for s in SAMPLES if s.angle)
    assert look_problems(stage) == [] and mtlx_problems(stage) == []      # verified nodes only
