"""Streets v1 item 3: flag lots in deep block interiors, each reached by its own pole."""
import dataclasses
import itertools

import pytest
from shapely.geometry import LineString, Point, Polygon, box

from neighborhood.fit import house_fits
from neighborhood.lots import (FLAG_FORECOURT, FLAG_POLE, FLAG_TARGET_AREA, Lot, _long_axis, _split_long, buildable,
                               check_lots, lot_frame, overlap_area, plan_lots, road_reserve)
from neighborhood.params import ROAD_NETWORKS, LayoutParams
from neighborhood.placement import plan_placement
from neighborhood.streets import plan_streets

CASES = list(itertools.product(ROAD_NETWORKS, (1, 2, 3, 7)))


@pytest.fixture(scope="module")
def layouts():
    out = []
    for rn, seed in CASES:
        p = LayoutParams(seed=seed, road_network=rn)
        net = plan_streets(p)
        out.append((p, net, plan_lots(net, p)))
    return out


def test_flag_lots_appear(layouts):
    n = sum(l.kind == "flag" for _, _, lots in layouts for l in lots)
    assert n >= len(layouts) // 2, n


def test_layouts_with_flags_pass_check_lots(layouts):
    for p, net, lots in layouts:
        assert check_lots(net, lots, p) == []


def test_each_flag_lot_owns_a_pole_to_the_road(layouts):
    for p, net, lots in layouts:
        reserve = road_reserve(net, p.verge)
        for lot in (l for l in lots if l.kind == "flag"):
            poly = Polygon(lot.polygon)
            assert lot.private_drive and lot.frontage == FLAG_POLE
            assert poly.distance(reserve) < 0.3
            # The pole is at least as wide as FLAG_POLE where it meets the reserve.
            mouth = poly.intersection(reserve.buffer(1.0))
            assert mouth.area >= FLAG_POLE * 0.9 * 0.5
            assert LineString(net.roads[lot.road].points).distance(Point(lot.access[0])) < 1e-6


def test_every_flag_lot_gets_a_house_and_its_drive_misses_every_other_lot(layouts):
    # Lots and Placement route the drive with one function (lots.flag_house), so a flag lot Lots
    # makes can't lose its house to a neighbour (it did on 6 of 131 lots before, Dec 6).
    total = 0
    for p, net, lots in layouts:
        flags = {l.id: l for l in lots if l.kind == "flag"}
        others = {l.id: Polygon(l.polygon) for l in lots}
        for x in plan_placement(net, lots, p):
            if x.lot in flags:
                total += 1
                assert x.footprint is not None, (p.road_network, p.seed, x.lot, x.reason)
                assert x.garage_kind != "detached"
                drive = Polygon(x.drive)   # it may also cross land no lot owns, as street drives do
                assert all(overlap_area(drive, q) == 0 for i, q in others.items() if i != x.lot), (p.seed, x.lot)
    assert total


def test_lots_rejects_a_flag_part_whose_drive_would_leave_it():
    # The house fits behind the pole's end, but off to one side: the drive's turn to the garage
    # door would cross land the lot doesn't have. Lots used to accept this (house_fits only).
    pole = box(-FLAG_POLE / 2, -40, FLAG_POLE / 2, 0)
    neck = box(-FLAG_POLE / 2, -3, 20, 0)
    body = box(12, 0, 42, 40)
    poly = pole.union(neck).union(body)
    lot = Lot(1, "flag", 0, 0, list(poly.exterior.coords)[:-1], poly.area, FLAG_POLE, [(0.0, -40.0), (0.0, 0.0)])
    p = LayoutParams()
    f = lot_frame(None, lot, poly)[0]
    assert house_fits(poly, f, FLAG_FORECOURT, p.house_width_min, p.house_depth_min, p.side_yard, p.rear_yard)
    assert not buildable(None, lot, poly, p, reserve=Polygon())
    # With the forecourt in front of the house, the same lot is fine.
    whole = poly.union(box(-FLAG_POLE / 2, -3, 42, 0)).union(box(-FLAG_POLE / 2, 0, 12, 6))
    lot2 = Lot(1, "flag", 0, 0, list(whole.exterior.coords)[:-1], whole.area, FLAG_POLE, lot.access)
    assert buildable(None, lot2, whole, p, reserve=Polygon())


def test_check_catches_a_flag_lot_cut_off_from_the_road(layouts):
    for p, net, lots in layouts:
        flag = next((l for l in lots if l.kind == "flag"), None)
        if flag is None:
            continue
        reserve = road_reserve(net, p.verge)
        far = Polygon(flag.polygon).difference(reserve.buffer(20))   # drop the pole's road end
        far = max(getattr(far, "geoms", [far]), key=lambda g: g.area)
        cut = dataclasses.replace(flag, polygon=list(far.exterior.coords)[:-1])
        problems = check_lots(net, [cut if l is flag else l for l in lots], p)
        assert any("pole doesn't reach the road" in m for m in problems)
        return
    pytest.skip("no flag lot in these layouts")


def test_split_long_cuts_equal_parts_across_the_long_axis():
    rotated = Polygon([(0, 0), (80, 60), (68, 76), (-12, 16)])   # 100 x 20, rotated
    for piece in (box(0, 0, 100, 20), rotated):
        parts = _split_long(piece, 4)
        assert [round(q.area) for q in parts] == [500] * 4
    u = _long_axis(rotated)[0]
    assert abs(abs(u[0]) - 0.8) < 1e-9 and abs(abs(u[1]) - 0.6) < 1e-9


# --- flag-lot share (LayoutParams.flag_lot_share) --------------------------------------------

def _flags(share):
    n = 0
    for rn, seed in CASES:
        p = LayoutParams(seed=seed, road_network=rn, flag_lot_share=share)
        n += sum(l.kind == "flag" for l in plan_lots(plan_streets(p), p))
    return n


def test_flag_lot_share_scales_the_number_of_flag_lots(layouts):
    full = sum(l.kind == "flag" for _, _, lots in layouts for l in lots)
    assert full > 0
    assert _flags(0.0) == 0
    half = _flags(0.5)
    assert 0.25 * full < half < 0.75 * full, (half, full)


@pytest.mark.parametrize("share", [-0.01, 1.01])
def test_flag_lot_share_out_of_range_is_refused(share):
    with pytest.raises(ValueError):
        LayoutParams(flag_lot_share=share)
