"""Driveway shapes (driveways.py): body, garage pad, curb radius returns."""
from __future__ import annotations

import math

import pytest
from shapely.affinity import rotate, translate
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from neighborhood.driveways import RETURN_RADIUS
from neighborhood.lots import GRID
from neighborhood.params import LayoutParams
from neighborhood.lots import road_surface
from neighborhood.street_edge import curb_band
from conftest import seed_cases, stages

SEEDS = range(1, 8)
CURB_LIMIT = 9.75          # metres: Haverford's 32 ft paving + radii limit at the curb


def _drive_zones(yards):
    return {y.lot: unary_union([Polygon(q) for z in y.zones if z.name == "Drive" for q in z.polygons]) for y in yards}


@pytest.mark.parametrize("road_network, seed", seed_cases(SEEDS))
def test_drives_stay_on_their_lot_and_open_onto_the_street_with_radius_returns(road_network, seed):
    p = LayoutParams(seed=seed, road_network=road_network)
    st = stages(p, "lots", "placements", "yards", "edges")
    lots = {lot.id: Polygon(lot.polygon) for lot in st.lots}
    # A drive opens onto the curb line: it stops behind the curb, which runs on (lowered) across it
    # (yards: the road surface plus the curb band, where a street has a curb).
    pavement = unary_union([road_surface(st.net), curb_band(st.net, st.edges, p.verge)])
    drives = _drive_zones(st.yards)
    mouths = []
    for pl in st.placements:
        if pl.footprint is None or not pl.drive or pl.street_side is None:
            continue
        body = LineString(pl.drive_line[1:]).buffer(p.drive_width / 2 + GRID, cap_style="flat")
        assert Polygon(pl.drive).difference(body).difference(lots[pl.lot].buffer(GRID)).area < 1e-3, pl.lot  # the pad is on the lot
        assert math.dist(pl.drive_line[-2], pl.drive_line[-1]) > 0      # the last run is one straight segment
        d = drives[pl.lot]
        edge = d.boundary.intersection(pavement.buffer(0.01)).length      # the curb opening: drive edge on the curb line
        bare = LineString(pl.drive_line).buffer(p.drive_width / 2, cap_style="flat").difference(pavement)
        bare_edge = bare.boundary.intersection(pavement.buffer(0.01)).length   # the same drive without returns
        mouths.append(edge)
        # The returns add at most a radius each side, plus where each arc runs tangent into the road
        # edge and so lies within the 1 cm band (sqrt(2 R band) per side). The bare opening itself
        # can exceed Haverford's 32 ft where a drive meets a curved road edge at a slant (postwar-6
        # lot 27 opens 10.45 m on main), so the cap applies to what the returns add.
        tangent = 2 * math.sqrt(2 * RETURN_RADIUS * 0.01)
        assert edge <= max(CURB_LIMIT, bare_edge + 2 * RETURN_RADIUS + tangent), (pl.lot, edge, bare_edge)
    assert mouths
    mouths.sort()
    assert mouths[len(mouths) // 2] >= p.drive_width + RETURN_RADIUS, mouths   # the returns flare most mouths


@pytest.mark.parametrize("road_network, seed", seed_cases(SEEDS))
def test_parked_cars_stand_on_paving(road_network, seed):
    p = LayoutParams(seed=seed, road_network=road_network)
    st = stages(p, "yards", "traffic")
    agents = st.agents
    paved = unary_union([road_surface(st.net)] + list(_drive_zones(st.yards).values())).buffer(0.05)
    for a in agents:
        if a.kind != "car" or a.state != "parked":
            continue
        L, W = a.size
        car = translate(rotate(box(-L / 2, -W / 2, L / 2, W / 2), a.heading, origin=(0, 0)), *a.position)
        assert car.difference(paved).area <= 0.02 * car.area, (a.name, round(car.difference(paved).area, 2))


def test_pad_tapers_rounds_its_inside_corner_and_keeps_the_door_edge_full_width():
    from neighborhood.driveways import PAD_DEPTH, PAD_TAPER, PAD_WIDTH, with_pad
    from neighborhood.fit import Frame
    f = Frame((3.0, -2.0), (0.6, -0.8))                 # any frame: measured in its own (a, b) below
    w = 3.05
    d = f.local(with_pad(f, 0.0, w, 0.0, 15.0, 1.0, lambda s: True))
    across = lambda b: d.intersection(LineString([(-10, b), (10, b)])).length
    assert across(15.0 - 0.01) == pytest.approx(PAD_WIDTH, abs=0.01)           # the garage door edge: straight, full width
    assert across(15.0 - PAD_DEPTH - PAD_TAPER[1] - 1.0) == pytest.approx(w, abs=0.01)   # the body before the taper
    widths = [across(b) for b in (6.0, 7.0, 8.0, 9.0)]
    assert widths == sorted(widths) and w < widths[1] < PAD_WIDTH                # it widens gradually, no step
    assert d.buffer(0.5).buffer(-0.5).area - d.area < 0.01                      # no sharp inside corner left
    assert d.intersection(box(-10, -1, -w / 2 - 0.01, 20)).is_empty             # it widens away from the house only
