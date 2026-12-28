"""Yard Layout: zones tile every lot, walks join the door to the street or drive, yard programs
follow the style and street rules, boundaries and mailboxes stand where they should, and the
checks catch planted faults."""
import dataclasses
import math

import pytest
from shapely.affinity import translate
from shapely.geometry import Point, Polygon

from neighborhood.houses import check_houses
from neighborhood.lots import _ccw, without_holes
from neighborhood.params import ROAD_NETWORKS, LayoutParams
from shapely.geometry import LineString

from neighborhood.houses import built
from neighborhood.yards import (BOUNDARIES, PROPS, SQUARE_RUN, WALK_MEETS, SURFACES, WALK_WIDTH, WIDTH_JITTER, WOBBLE, YARD_STYLES,
                                ZONES, Boundary, _drift, _square_walk, _walk_body, check_yards)
from conftest import fresh_stages, seed_cases, stages
from neighborhood.plan import make_plan

SEEDS = range(1, 21)


def _check(plan, yards=None, houses=None):
    return check_yards(plan.net, plan.lots, plan.houses if houses is None else houses,
                       plan.yards if yards is None else yards, plan.params, plan.edges)


@pytest.mark.parametrize("road_network, seed", seed_cases(SEEDS))
def test_yards_valid_for_many_seeds(road_network, seed):
    plan = stages(LayoutParams(seed=seed, road_network=road_network), "yards")
    assert (_check(plan) + check_houses(plan.placements, plan.houses))[:3] == []


def test_every_house_lot_has_drive_walk_and_lawns_and_empty_lots_are_lawn():
    plan = stages(LayoutParams(seed=7), "yards")
    housed = {h.lot for h in plan.houses}
    for yard in plan.yards:
        names = {z.name for z in yard.zones}
        if yard.lot in housed:
            assert {"Drive", "Walk", "FrontLawn", "BackLawn"} <= names
        else:
            assert names == {"Lawn"}
        assert all(z.kind in SURFACES and z.color == SURFACES[z.kind] for z in yard.zones)


def test_front_door_is_on_the_front_away_from_the_garage():
    plan = stages(LayoutParams(seed=7), "yards")
    for h, pl in zip(plan.houses, (p for p in plan.placements if p.footprint)):
        door, garage = Point(h.front_door.landing), Point(pl.drive_line[-1])
        assert Polygon(h.footprint).exterior.distance(door) < 1e-6
        assert door.distance(garage) > 3.0


def test_same_seed_same_yards_and_yards_do_not_move_houses():
    a, b = stages(LayoutParams(seed=7), "yards"), fresh_stages(LayoutParams(seed=7), "yards")
    assert a.yards == b.yards
    taller = stages(LayoutParams(seed=7, storey_height=3.6), "yards")
    assert taller.yards == a.yards   # a house setting can't change the ground


# --- the checks catch planted faults ----------------------------------------------

def _plan():
    return stages(LayoutParams(seed=7), "yards")


def _with_zone(plan, lot_index, name, polygons):
    yards = list(plan.yards)
    y = yards[lot_index]
    zones = [dataclasses.replace(z, polygons=polygons) if z.name == name else z for z in y.zones]
    yards[lot_index] = dataclasses.replace(y, zones=zones)
    return yards


def _housed_index(plan):
    housed = {h.lot for h in plan.houses}
    return next(i for i, l in enumerate(plan.lots) if l.id in housed and l.kind == "street_front")


def test_check_catches_a_missing_lawn():
    plan = _plan()
    i = _housed_index(plan)
    yards = list(plan.yards)
    yards[i] = dataclasses.replace(yards[i], zones=[z for z in yards[i].zones if z.name != "BackLawn"])
    assert any("cover" in m for m in _check(plan, yards))


def test_check_catches_overlapping_zones():
    plan = _plan()
    i = _housed_index(plan)
    drive = next(z for z in plan.yards[i].zones if z.name == "Drive")
    shifted = [_ccw(translate(Polygon(p), 1.0, 0.0)) for p in drive.polygons]
    assert any("overlap" in m or "under the house" in m for m in _check(plan, _with_zone(plan, i, "Drive", shifted)))


def test_check_catches_a_walk_that_stops_short():
    plan = _plan()
    i = _housed_index(plan)
    walk = next(z for z in plan.yards[i].zones if z.name == "Walk")
    door = Point(next(h for h in plan.houses if h.lot == plan.lots[i].id).front_door.landing)
    stub = [_ccw(Polygon(walk.polygons[0]).intersection(door.buffer(1.0)))]
    assert any("doesn't reach" in m for m in _check(plan, _with_zone(plan, i, "Walk", stub)))


def test_check_catches_a_walk_away_from_the_door():
    plan = _plan()
    i = _housed_index(plan)
    moved = lambda d: dataclasses.replace(d, landing=(d.landing[0] + 5.0, d.landing[1] + 5.0))
    houses = [dataclasses.replace(h, front_door=moved(h.front_door))
              if h.lot == plan.lots[i].id else h for h in plan.houses]
    assert any("front door" in m for m in _check(plan, houses=houses))


# --- v1: programs, boundaries, mailboxes --------------------------------------------

def test_programs_follow_the_yard_style_and_the_street():
    plan = stages(LayoutParams(seed=7), "yards")
    lots = {l.id: l for l in plan.lots}
    styles = {pl.lot: pl.style for pl in plan.placements}
    for y in plan.yards:
        if y.program is None:
            continue
        lot, ys = lots[y.lot], YARD_STYLES[styles[y.lot]]
        assert y.program.yard_style == styles[y.lot]
        assert y.program.drive in ys.drive and y.program.back_boundary in ys.back_boundary
        if lot.private_drive:
            assert y.program.frontage == "none"
        else:
            assert y.program.frontage in ys.frontage
        drive = next(z for z in y.zones if z.name == "Drive")
        assert drive.kind == y.program.drive


def test_a_walled_street_has_one_wall_along_every_lot_on_it():
    """Sam, Dec 6: a walled street reads as one stone wall along its verge, crossing lot lines and
    broken only at gates, not a wall round each house. Every street walled: every lot on one
    (housed or empty) has its StreetWall, and the checks (gaps, off-street walls) pass."""
    import shapely
    from neighborhood.yards import walled_reserve
    plan = stages(LayoutParams(seed=7, stone_wall_share=1.0), "yards")
    walled = walled_reserve(plan.net, plan.edges, plan.params.verge)
    on_street = [y for l, y in zip(plan.lots, plan.yards) if not l.private_drive   # a flag's pole is all gate
                 and Polygon(l.polygon).exterior.intersection(walled.buffer(0.25)).length >= 1.0]
    assert on_street and all(any(b.name == "StreetWall" for b in y.boundaries) for y in on_street)
    assert not [b for y in plan.yards for b in y.boundaries if b.kind == "stone_wall" and b.name != "StreetWall"]
    assert not [p for p in _check(plan) if "wall" in p or "back boundary" in p], _check(plan)[:5]
    # No walled street: no stone wall anywhere.
    bare = stages(LayoutParams(seed=7, stone_wall_share=0.0), "yards")
    assert not [b for y in bare.yards for b in y.boundaries if b.kind == "stone_wall"]


def _planted(plan, i, keep, add):
    y = plan.yards[i]
    yards = list(plan.yards)
    yards[i] = dataclasses.replace(y, boundaries=[b for b in y.boundaries if b not in keep] + add)
    return [p for p in _check(plan, yards=yards) if f"lot {y.lot}:" in p]


def test_check_yards_catches_walls_off_the_street_gaps_and_back_fences_on_it():
    import shapely
    plan = stages(LayoutParams(seed=7, stone_wall_share=1.0), "yards")
    housed = {h.lot: h for h in plan.houses}
    i, y = next((i, y) for i, y in enumerate(plan.yards) if y.lot in housed
                and any(b.name == "StreetWall" for b in y.boundaries) and any(b.name == "BackBoundary" for b in y.boundaries))
    wall = next(b for b in y.boundaries if b.name == "StreetWall")
    back = next(b for b in y.boundaries if b.name == "BackBoundary")
    toward = Point(housed[y.lot].front_door.landing)
    moved = []
    for l in wall.lines:                       # 5 m in from the street, toward the house
        c = LineString(l).centroid
        d = c.distance(toward)
        moved.append(list(translate(LineString(l), 5 * (toward.x - c.x) / d, 5 * (toward.y - c.y) / d).coords))
    assert any("off a walled street" in p for p in _planted(plan, i, [wall], [dataclasses.replace(wall, lines=moved)]))
    assert any("not as a street wall" in p for p in _planted(plan, i, [back], [dataclasses.replace(back, kind="stone_wall")]))
    # a 3 m gap cut from the middle of the longest run, away from any gate
    run = max((LineString(l) for l in wall.lines), key=lambda g: g.length)
    if run.length > 8:
        a, b = (run.length - 3) / 2, (run.length + 3) / 2
        cut = [list(shapely.ops.substring(run, 0, a).coords), list(shapely.ops.substring(run, b, run.length).coords)]
        rest = [l for l in wall.lines if LineString(l) != run]
        problems = _planted(plan, i, [wall], [dataclasses.replace(wall, lines=rest + cut)])
        assert any("street wall has" in p and "gap" in p for p in problems), problems
    # a back fence laid along the street: the wall's own line, as the back boundary
    assert any("back boundary runs along the street" in p
               for p in _planted(plan, i, [back], [dataclasses.replace(back, lines=back.lines + wall.lines)]))


def test_frontage_stone_walls_are_3_ft():
    """Sam, Dec 6: 0.6 m read too short. 3 ft, under Lower Merion's 4 ft front-yard cap (RESEARCH §13)."""
    assert BOUNDARIES["stone_wall"].height == pytest.approx(0.9144, abs=0.02)


def test_every_street_house_has_one_mailbox_and_estates_none():
    for seed in (2, 7):
        plan = stages(LayoutParams(seed=seed), "yards")
        housed = {h.lot for h in plan.houses}
        for l, y in zip(plan.lots, plan.yards):
            want = 1 if l.id in housed and not l.private_drive else 0
            assert [p.name for p in y.props if PROPS[p.kind].label == "mailbox"] == ["Mailbox"] * want, (seed, l.id)


def test_shared_lot_lines_are_fenced_once():
    plan = stages(LayoutParams(seed=7), "yards")
    bodies = [(y.lot, LineString(l).buffer(BOUNDARIES[b.kind].width / 2 + 0.05, cap_style="flat"))
              for y in plan.yards for b in y.boundaries if b.name == "BackBoundary" for l in b.lines]
    for i, (a, ga) in enumerate(bodies):
        for b, gb in bodies[i + 1:]:
            if a != b:
                assert ga.intersection(gb).area < 0.5, (a, b)   # crossing at a corner is fine, running alongside isn't


def test_beds_hug_the_house_and_side_yards_exist():
    import shapely
    plan = stages(LayoutParams(seed=7), "yards")
    houses = {h.lot: h for h in plan.houses}
    with_side = 0
    for y in plan.yards:
        names = {z.name for z in y.zones}
        with_side += "SideYard" in names
        walk = shapely.union_all([Polygon(q) for z in y.zones if z.name == "Walk" for q in z.polygons])
        for z in y.zones:
            if z.name == "Beds":                     # foundation beds, or strips along the front walk
                house = built(houses[y.lot])
                assert all(min(Polygon(p).distance(house), Polygon(p).distance(walk)) < 1e-3 for p in z.polygons)
    assert with_side > len(plan.houses) // 2


def test_check_catches_a_fence_across_the_drive():
    plan = _plan()
    i = _housed_index(plan)
    drive = next(z for z in plan.yards[i].zones if z.name == "Drive")
    c = Polygon(drive.polygons[0]).centroid
    fence = Boundary("Frontage", "picket_fence", [[(c.x - 5, c.y), (c.x + 5, c.y)]])
    yards = list(plan.yards)
    yards[i] = dataclasses.replace(yards[i], boundaries=[fence])
    assert any("blocks the drive" in m for m in _check(plan, yards))


def test_check_catches_a_mailbox_on_the_road():
    plan = _plan()
    i = _housed_index(plan)
    yards = list(plan.yards)
    pl = plan.placements[i]
    yards[i] = dataclasses.replace(yards[i], props=[dataclasses.replace(next(p for p in yards[i].props if p.name == "Mailbox"), position=pl.drive_line[0])])
    assert any("mailbox" in m for m in _check(plan, yards))


# --- v1 pass B: walk, patio, pool, paved-area check --------------------------------

def _zone(y, name):
    from neighborhood.lots import _union
    return _union([Polygon(p) for z in y.zones if z.name == name for p in z.polygons])


def test_patios_sit_at_the_back_door_with_furniture_on_them():
    plan = stages(LayoutParams(seed=7, patio_share=1.0), "yards")
    from neighborhood.yards import PATIO_PROPS
    houses = {h.lot: h for h in plan.houses}
    with_patio = furnished = 0
    for y in plan.yards:
        if y.program is None:
            continue
        patio = _zone(y, "Patio")
        if patio.is_empty:
            assert any(d.startswith("patio") for d in y.dropped), y.lot
            continue
        with_patio += 1
        assert patio.distance(Point(houses[y.lot].back_door.landing)) < 1e-3
        furnished += any(p.kind in PATIO_PROPS for p in y.props)
    assert with_patio > 0.8 * len(plan.houses)
    assert furnished > 0.7 * with_patio          # bare patios are a share (PATIO_SETS), not most


def test_pools_are_fenced_behind_the_house_and_counted():
    plan = stages(LayoutParams(seed=7, pool_share=1.0, max_paved_share=1.0), "yards")
    pools = [y for y in plan.yards if not _zone(y, "Pool").is_empty]
    assert len(pools) > 0.3 * len(plan.houses)
    for y in pools:
        assert {b.name for b in y.boundaries} >= {"PoolFence"}
        assert y.program.pool


@pytest.mark.parametrize("on", [False, True])
def test_everything_forced_off_or_on_still_builds(on):
    share = 1.0 if on else 0.0
    plan = make_plan(LayoutParams(seed=3, patio_share=share, pool_share=share, sidewalk_share=share,
                                  stone_wall_share=share, max_paved_share=1.0 if on else 0.35))
    assert _check(plan) == []
    names = {z.name for y in plan.yards for z in y.zones}
    assert ("Pool" in names) is on and ("Patio" in names) is on


def test_paved_share_drops_the_pool_then_the_patio():
    plan = stages(LayoutParams(seed=7, patio_share=1.0, pool_share=1.0, max_paved_share=0.2), "yards")
    reasons = [d for y in plan.yards for d in y.dropped if "paved share" in d]
    assert any(r.startswith("pool") for r in reasons) and any(r.startswith("patio") for r in reasons)
    assert _check(plan) == []


@pytest.mark.parametrize("road_network, seed", seed_cases(range(1, 8)))
def test_front_walks_leave_the_door_square(road_network, seed):
    """Every front walk runs straight out from the door for its first SQUARE_RUN[0] metres (Dec 7)."""
    plan = stages(LayoutParams(seed=seed, road_network=road_network), "yards")
    doors = {h.lot: h.front_door for h in plan.houses}
    n = 0
    for y in plan.yards:
        if y.lot not in doors or len(y.walk_line) < 2:
            continue
        line, f = LineString(y.walk_line), doors[y.lot].facing
        for s in (0.5, 1.0, SQUARE_RUN[0]):
            p = line.interpolate(min(s, line.length))
            off = abs((p.x - y.walk_line[0][0]) * f[1] - (p.y - y.walk_line[0][1]) * f[0])
            assert off < 0.02, (y.lot, s, off)        # on the door's axis
        # Pedestrians follow the centreline: past the door it stays out of every house.
        assert not any(LineString(y.walk_line).difference(Point(y.walk_line[0]).buffer(0.3)).intersects(built(h).buffer(-0.05))
                       for h in plan.houses), y.lot
        n += 1
    assert n


def _heading_steps(line):
    c = list(line.coords)
    h = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(c, c[1:])]
    return [abs((b - a + math.pi) % (2 * math.pi) - math.pi) for a, b in zip(h, h[1:])]


def test_a_square_walk_turns_round_or_curves_after_its_run(monkeypatch):
    monkeypatch.setattr("neighborhood.yards.WOBBLE", 0.0)      # the shape alone
    door, facing, end = Point(0, 0), (0.0, 1.0), Point(6.0, 8.0)
    still = (8.0, 0.0)
    turned = _square_walk(door, facing, end, 2.0, False, still)
    curved = _square_walk(door, facing, end, 2.0, True, still)
    for line in (turned, curved):
        assert line.coords[0] == (0.0, 0.0)
        assert line.distance(end) < 1e-6
        assert max(_heading_steps(line)) < math.radians(20)     # never a kink
    # The turn is done within a couple of TURN_RADIUS of the corner; the curve bends all the way.
    bending = lambda line: sum(1 for t in _heading_steps(line) if t > math.radians(0.5))
    assert bending(curved) > bending(turned)
    assert _square_walk(door, facing, Point(3.0, -1.0), 2.0, False, still) is None   # behind the wall
    assert _square_walk(door, facing, Point(4.0, 1.5), 2.0, False, still) is None    # beside the door: would double back


def test_walk_drift_is_gentle_and_spares_the_run_and_the_end():
    pts = [(0.0, 0.0), (0.0, 20.0)]
    for phase in (0.0, 1.0, 2.5):
        out = _drift(pts, 2.0, (6.0, phase))
        assert max(abs(x) for x, _ in out) <= WOBBLE + 1e-9
        assert all(abs(x) < 1e-9 for x, y in out if y <= 2.0)          # square run untouched
        assert any(y == pytest.approx(2.0) for _, y in out)            # and kept exact to its end
        assert out[-1] == pytest.approx((0.0, 20.0))                   # the end stays put
    assert max(abs(x) for x, _ in _drift(pts, 2.0, (6.0, 0.0))) > 0.5 * WOBBLE


def test_walk_width_varies_a_little():
    from neighborhood.rng import stream
    line = LineString([(0, 0), (0, 12)])
    body = _walk_body(line, stream(1, "t"))
    widths = [body.intersection(LineString([(-2, y), (2, y)])).length for y in (1, 3, 5, 7, 9, 11)]
    assert all(abs(w - WALK_WIDTH) <= 2 * WIDTH_JITTER + 1e-6 for w in widths), widths
    assert max(widths) - min(widths) > 0.01, widths


def test_check_catches_an_unfenced_pool():
    plan = stages(LayoutParams(seed=7, pool_share=1.0, max_paved_share=1.0), "yards")
    i = next(i for i, y in enumerate(plan.yards) if not _zone(y, "Pool").is_empty)
    yards = list(plan.yards)
    yards[i] = dataclasses.replace(yards[i], boundaries=[b for b in yards[i].boundaries if b.name != "PoolFence"])
    assert any("fenced" in m for m in _check(plan, yards))


def test_boundary_solids_are_as_thin_as_their_kind():
    """A boundary is raised as its lines widened to the kind's width, nothing more: a closed
    line (the pool fence) must not come out as a filled block."""
    from neighborhood.yards import solids
    plan = stages(LayoutParams(seed=7, pool_share=1.0, max_paved_share=1.0), "yards")
    seen = set()
    for y in plan.yards:
        bounds = {b.name: b for b in y.boundaries}
        for s in solids(y):
            if s.name not in bounds:
                continue
            b = bounds[s.name]
            want = sum(LineString(l).length for l in b.lines) * BOUNDARIES[b.kind].width
            got = sum(Polygon(o).area for o in s.outlines)
            assert got < 1.2 * want + 0.05, (y.lot, s.name, got, want)
            seen.add(s.kind)
    assert "pool_fence" in seen


def test_boundaries_never_cross_patios_or_pools():
    """Sam's review: hedges ran through patios and pool fences. Every wall, fence and hedge stays
    clear of the patio, the pool, its surround and its fenced area, on every network."""
    for rn in ROAD_NETWORKS:
        plan = stages(LayoutParams(seed=7, road_network=rn, patio_share=1.0, pool_share=1.0,
                                      max_paved_share=1.0), "yards")
        assert not [m for m in _check(plan) if "patio or pool" in m], rn


def test_check_catches_a_hedge_through_the_patio():
    plan = stages(LayoutParams(seed=7, patio_share=1.0), "yards")
    i = next(i for i, y in enumerate(plan.yards) if not _zone(y, "Patio").is_empty)
    c = _zone(plan.yards[i], "Patio").centroid
    hedge = Boundary("BackBoundary", "tall_hedge", [[(c.x - 3, c.y), (c.x + 3, c.y)]])
    yards = list(plan.yards)
    yards[i] = dataclasses.replace(yards[i], boundaries=[*yards[i].boundaries, hedge])
    assert any("patio or pool" in m for m in _check(plan, yards))


def test_every_pool_fence_has_a_visible_gate():
    from neighborhood.yards import PROPS
    plan = stages(LayoutParams(seed=7, pool_share=1.0, max_paved_share=1.0), "yards")
    for y in plan.yards:
        if not _zone(y, "Pool").is_empty:
            assert [p.kind for p in y.props].count("pool_gate") == 1, y.lot
    fence, gate = BOUNDARIES["pool_fence"].color, PROPS["pool_gate"].color
    assert sum(abs(a - b) for a, b in zip(fence, gate)) > 1.0   # reads apart from the fence


# --- Street View pass (Dec 5): iron fences, free-form pools, drive props, mailbox finishes --

def test_drive_props_stand_on_the_lawn_beside_the_drive():
    plan = stages(LayoutParams(seed=7, drive_lamp_share=1.0, hoop_share=1.0), "yards")
    kinds = [p.kind for y in plan.yards for p in y.props]
    assert kinds.count("lamp_post") > 0.5 * len(plan.houses) and kinds.count("hoop") > 0.3 * len(plan.houses)
    assert _check(plan) == []


def test_check_catches_a_hoop_on_the_drive():
    plan = stages(LayoutParams(seed=7, hoop_share=1.0), "yards")
    i = next(i for i, y in enumerate(plan.yards) if any(p.kind == "hoop" for p in y.props))
    c = _zone(plan.yards[i], "Drive").representative_point()
    yards = list(plan.yards)
    yards[i] = dataclasses.replace(yards[i], props=[dataclasses.replace(p, position=(c.x, c.y)) if p.kind == "hoop"
                                                    else p for p in yards[i].props])
    assert any("Hoop" in m for m in _check(plan, yards))


def test_free_form_pools_keep_their_surround_and_fence():
    from neighborhood.yards import POOL_SHAPES
    plan = stages(LayoutParams(seed=7, pool_share=1.0, max_paved_share=1.0), "yards")
    free = [y for y in plan.yards if any(z.name == "Pool" and sum(len(p) for p in z.polygons) > 8 for z in y.zones)]
    assert free and POOL_SHAPES["freeform"] > 0
    assert _check(plan) == []


def test_mailboxes_come_in_both_finishes_and_iron_fences_appear():
    plan = stages(LayoutParams(seed=7), "yards")
    kinds = {p.kind for y in plan.yards for p in y.props}
    assert {"mailbox", "mailbox_white"} <= kinds
    plans = [stages(LayoutParams(seed=s), "yards") for s in (1, 2, 3)]
    assert any(b.kind == "iron_fence" for p in plans for y in p.yards for b in y.boundaries)


# --- Patio variety (Dec 5) -----------------------------------------------------------

def test_patios_vary_and_neighbours_dont_match():
    import math
    from neighborhood.yards import PATIO_REPEAT, pick_patios
    plan = stages(LayoutParams(seed=7), "yards")
    by = {h.lot: h for h in plan.houses}
    want = [(y.lot, y.program.yard_style, by[y.lot].back_door.landing) for y in plan.yards
            if y.program and y.program.patio]
    picks = pick_patios(7, want)
    assert len({(p.shape, p.furniture) for p in picks.values()}) >= 8
    assert len({p.paving for p in picks.values()}) >= 3
    # The picker's promise: no repeat between back doors closer than PATIO_REPEAT. (Touching lots
    # was a stand-in: back-to-back lots, or a flag lot's pole, can touch with patios 60 m apart.)
    door = {lot: at for lot, _, at in want}
    ids = sorted(picks)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if math.dist(door[a], door[b]) < PATIO_REPEAT:
                pa, pb = picks[a], picks[b]
                assert (pa.shape, pa.furniture, pa.paving) != (pb.shape, pb.furniture, pb.paving), (a, b)


def test_patio_paving_follows_the_house_style():
    from neighborhood.yards import PAVINGS, PAVING_WEIGHTS
    plan = stages(LayoutParams(seed=7), "yards")
    for y in plan.yards:
        z = next((z for z in y.zones if z.name == "Patio"), None)
        if z:
            assert PAVING_WEIGHTS[y.program.yard_style][PAVINGS.index(z.kind)] > 0, (y.lot, z.kind)


def test_patio_picks_are_per_lot():
    """Dropping one patio leaves the others' picks alone, except near it (the neighbour rule)."""
    from neighborhood.yards import pick_patios
    want = [(i, "stone_colonial", (i * 100.0, 0.0)) for i in range(10)]
    a, b = pick_patios(3, want), pick_patios(3, want[:4] + want[5:])
    assert all(a[i] == b[i] for i in b)


def test_umbrella_canopy_stands_over_the_table_and_off_the_house():
    plan = stages(LayoutParams(seed=7), "yards")
    canopies = [(y, p) for y in plan.yards for p in y.props if p.kind == "umbrella_canopy"]
    assert canopies
    for y, c in canopies:
        assert any(p.kind == "umbrella_pole" and p.position == c.position for p in y.props)
    assert _check(plan) == []


def test_grass_creep_moves_the_lawn_paving_line_and_keeps_the_partition():
    import random
    from shapely.geometry import box
    from neighborhood.yards import _creep
    lawn, walk = box(0, 0, 10, 5), box(0, 5, 10, 6.2)
    shapes = {"FrontLawn": lawn, "SideYard": Polygon(), "BackLawn": Polygon(), "Walk": walk,
              "Drive": Polygon(), "Patio": Polygon(), "PoolSurround": Polygon()}
    _creep(shapes, random.Random(3), 0.08)
    new_lawn, new_walk = shapes["FrontLawn"], shapes["Walk"]
    assert new_lawn.intersection(new_walk).area < 1e-9                       # no overlap: no z-fighting
    assert abs(new_lawn.union(new_walk).area - 10 * 6.2) < 1e-6              # nothing lost or gained
    moved = new_lawn.area - lawn.area
    assert 0.2 < moved < 0.08 * 10                                           # a real strip, within reach
    # the line wobbles: the walk's lower edge height varies along x
    ys = [min(y for _, y in new_walk.intersection(box(x, 0, x + 0.05, 10)).exterior.coords)
          for x in (0.5 + 0.25 * k for k in range(36))]
    assert max(ys) - min(ys) > 0.04 and max(ys) <= 5.08 + 1e-6
    assert new_walk.buffer(-0.5).area > 0                                     # still >= 1 m clear


def test_grass_creep_zero_keeps_straight_edges():
    import random
    from shapely.geometry import box
    from neighborhood.yards import _creep
    shapes = {"FrontLawn": box(0, 0, 10, 5), "SideYard": Polygon(), "BackLawn": Polygon(), "Walk": box(0, 5, 10, 6.2),
              "Drive": Polygon(), "Patio": Polygon(), "PoolSurround": Polygon()}
    _creep(shapes, random.Random(3), 0.0)
    assert shapes["Walk"].equals(box(0, 5, 10, 6.2))


def test_grass_creep_never_moves_a_third_zone_s_edge():
    """Real geometry (seed 8 mainline, lot 61, data/creep_bed_corner.json): a bed's corner meets
    the front lawn and the drive, with two lawn vertices 4 mm apart. A strip reaching that
    corner re-nodes the lawn, merges them, and the bed/lawn edge drifts 2 mm along 6 m (an
    overlap). Strip seeds 2, 6 and 8 did this before the junction clearance; with it, creep
    leaves every other zone's edges exactly where they were."""
    import json
    import random
    from pathlib import Path
    import shapely
    from neighborhood.lots import overlap_area
    from neighborhood.yards import _creep
    cap = json.loads((Path(__file__).parent / "data" / "creep_bed_corner.json").read_text())
    names = ("Drive", "Walk", "Patio", "PoolSurround", "Pool", "Beds", "FrontLawn", "SideYard", "BackLawn")
    for seed in (2, 6, 8):
        shapes = {k: shapely.from_wkt(cap["shapes"][k]) if k in cap["shapes"] else Polygon() for k in names}
        beds = shapes["Beds"]
        _creep(shapes, random.Random(seed), 0.08, inside=shapely.from_wkt(cap["inside"]),
               keep_out=shapely.from_wkt(cap["keep_out"]))
        assert shapes["Beds"].equals(beds)
        overlaps = [(a, b) for i, a in enumerate(names) for b in names[i + 1:] if overlap_area(shapes[a], shapes[b]) > 0]
        assert overlaps == [], (seed, overlaps)


def _creep_fixture(name):
    import gzip, json
    from pathlib import Path
    return json.loads(gzip.open(Path(__file__).parent / "data" / name).read())


def test_creep_strips_that_fold_at_a_tight_bend_still_union():
    """postwar seed 1 on Streets' curb returns: 4 of 5 strips along one edge folded over
    themselves; buffer(0) kept them as invalid-in-union shells and the overlay threw."""
    import shapely
    from shapely import wkt
    from neighborhood.lots import _inter, _union
    d = _creep_fixture("creep_strips_postwar1.json.gz")
    rings, pave = [wkt.loads(g) for g in d["strips"]], wkt.loads(d["pave"])
    assert sum(not g.is_valid for g in rings) == 4
    with pytest.raises(shapely.errors.GEOSException):
        _inter(_union([g.buffer(0) for g in rings]), pave)          # the old repair
    strip = _inter(_union([_union(shapely.get_parts(shapely.make_valid(g))) for g in rings]), pave)
    assert strip.is_valid and strip.area > 0.5


def test_creep_junction_clearance_is_built_on_the_grid():
    """older seed 9 on Streets' curb returns: the clearance round the other zones, unioned off the
    grid, made the gridded difference throw; built with the grid union it doesn't."""
    import shapely
    from shapely import wkt
    from neighborhood.lots import _diff, _union
    d = _creep_fixture("creep_junction_older9.json.gz")
    strip, clear = wkt.loads(d["strip"]), [wkt.loads(g) for g in d["clear"]]
    with pytest.raises(shapely.errors.GEOSException):
        _diff(strip, shapely.union_all(clear))                      # the old construction
    out = _diff(strip, _union(clear))
    assert out.is_valid and abs(out.area - 1.0126) < 1e-3
    # as _creep builds it now: each buffered boundary cut to the strip's surroundings first
    from neighborhood.yards import JUNCTION_CLEAR
    near = shapely.box(*strip.bounds).buffer(JUNCTION_CLEAR, join_style="mitre").bounds
    cut = [g for g in (shapely.clip_by_rect(c, *near) for c in clear) if not g.is_empty]
    out = _diff(strip, _union(cut))
    assert out.is_valid and abs(out.area - 1.0126) < 1e-3


def test_a_boundary_s_body_not_just_its_centreline_keeps_clear():
    """Pool fence vs tall hedge (lot 54, postwar seed 6 on calibrated lots): a run passing alongside
    a built area within its half-width was kept, so its body reached in. Crossings are unchanged:
    a run crossing square-on still stops exactly at the edge (no wider gap)."""
    from shapely.geometry import LineString, box
    from neighborhood.yards import _clear_body
    clear = box(0, 0, 10, 1)
    alongside = _clear_body(LineString([(-5, 1.45), (15, 1.45)]), clear, 0.5)
    assert alongside.buffer(0.5, cap_style="flat").intersection(clear).area < 1e-9
    assert alongside.length > 9                                   # only the stretch alongside goes
    crossing = _clear_body(LineString([(5, -5), (5, 6)]), clear, 0.5)
    assert abs(crossing.length - 10.0) < 1e-9                     # 5 below + 5 above: cut at the edges only


# --- the walk stays off the house -------------------------------------------------------------
# Measured Dec 6 (36 plans, creep 0): 21 walks were drawn across their own house and cut in two
# by it (19 curved, 2 straight); 163 overlapped it beyond the door. Two of the split ones:
@pytest.mark.parametrize("road_network, seed, lot", [
    pytest.param("postwar", 7, 32, id="postwar-7-curved", marks=pytest.mark.xdist_group("plan-postwar-7")),
    pytest.param("mainline", 10, 7, id="mainline-10-straight", marks=pytest.mark.xdist_group("plan-mainline-10")),
    # private drive, door 10 m from it but every straight line crosses the house: round a corner
    pytest.param("mainline", 8, 13, id="mainline-8-round-the-corner", marks=pytest.mark.xdist_group("plan-mainline-8")),
    # the drive's nearest point is against the house by the garage: meet the drive further along
    pytest.param("mainline", 13, 39, id="mainline-13-along-the-drive", marks=pytest.mark.xdist_group("plan-mainline-13"))])
def test_a_walk_drawn_across_the_house_goes_round_it(road_network, seed, lot):
    import shapely
    from neighborhood.yards import WALK_WIDTH
    plan = stages(LayoutParams(seed=seed, road_network=road_network), "yards")
    y = next(y for y in plan.yards if y.lot == lot)
    house = next(h for h in plan.houses if h.lot == lot)
    walk = shapely.union_all([Polygon(q) for z in y.zones if z.name == "Walk" for q in z.polygons])
    assert len(shapely.get_parts(walk.buffer(0.01))) == 1                       # one walk, not two
    assert walk.distance(Point(house.front_door.landing)) < 0.01
    assert not [p for p in _check(plan) if f"lot {lot}:" in p]


def test_check_yards_catches_a_walk_in_separate_parts():
    plan = _plan()
    i = _housed_index(plan)
    walk = next(z for z in plan.yards[i].zones if z.name == "Walk")
    stray = _ccw(translate(Polygon(walk.polygons[0]), 30, 30))              # far from the rest
    problems = _check(plan, yards=_with_zone(plan, i, "Walk", list(walk.polygons) + [stray]))
    assert any("walk is in" in p and "pieces" in p for p in problems), problems


def test_creep_skips_strips_that_fall_outside_the_paving(monkeypatch):
    # Regression (Dec 6, mainline 5 after junction spacing): every creep strip fell outside the paving,
    # the clipped strip was empty, and its NaN bounds crashed the clearance cut.
    import random

    from shapely.geometry import box

    import neighborhood.yards as Y
    monkeypatch.setattr(Y, "_creep_strip", lambda line, pave, r, reach: box(100, 100, 101, 101))
    shapes = {name: Polygon() for name in ZONES}
    shapes["FrontLawn"], shapes["Drive"] = box(0, 0, 10, 10), box(10, 0, 14, 10)
    Y._creep(shapes, random.Random(1), 0.3)
    assert shapes["FrontLawn"].equals(box(0, 0, 10, 10)) and shapes["Drive"].equals(box(10, 0, 14, 10))


def test_yards_plan_for_mainline_5():
    plan = stages(LayoutParams(seed=5, road_network="mainline"), "yards")
    assert _check(plan) == []


def test_every_walk_carries_its_centreline_and_where_it_ends():
    """For walkers (v1-agents): the centreline runs from the front door landing along the walk to
    a sidewalk or the drive, never verge grass. Private-drive lots always end at the drive."""
    import shapely
    plan = stages(LayoutParams(seed=7), "yards", "ground")
    sidewalk = shapely.union_all([Polygon(q) for g in plan.ground if g.zone == "Sidewalk" for q in g.polygons])
    houses = {h.lot: h for h in plan.houses}
    ends = {"sidewalk": 0, "drive": 0}
    for lot, y in zip(plan.lots, plan.yards):
        if lot.id not in houses:
            assert y.walk_line == [] and y.walk_end == ""
            continue
        line = LineString(y.walk_line)
        walk = shapely.union_all([Polygon(q) for z in y.zones if z.name == "Walk" for q in z.polygons])
        drive = shapely.union_all([Polygon(q) for z in y.zones if z.name == "Drive" for q in z.polygons])
        assert Point(line.coords[0]).distance(Point(houses[lot.id].front_door.landing)) < 1e-3, lot.id
        assert line.difference(walk.buffer(0.1)).length < 0.05 * line.length, lot.id   # creep moves the edge, not the line
        end = Point(line.coords[-1])
        ends[y.walk_end] += 1
        if y.walk_end == "drive":
            assert end.distance(drive) < 0.7, lot.id
        else:
            assert not lot.private_drive and end.distance(sidewalk) < WALK_MEETS, lot.id
    assert ends["sidewalk"] and ends["drive"], ends
# --- grass creep never changes a zone's piece count -------------------------------------------
# Measured on main 3884be6 over 3 networks x seeds 1-12: with creep on, 17% of walks and 19% of
# drives came out in several pieces (slivers down to 1.7 cm, pinches, hole cuts); with creep off,
# no drive and 21 walks did (separate pieces 5-9 m apart: not creep's). The lots perf found
# flipping under millimetre input changes (PR #41) are the regression cases.
CREEP_FLIPS = [("mainline", 12, 18), ("mainline", 12, 39), ("mainline", 4, 15), ("mainline", 8, 51),
               ("older", 1, 9), ("older", 1, 23), ("older", 11, 12), ("older", 6, 18), ("postwar", 5, 27)]
PIECE_ZONES = ("Walk", "Drive", "FrontLawn", "SideYard", "BackLawn")


def _pieces(plan):
    """(pieces, holes) of each zone as drawn: the union of its polygons, since _zones cuts a zone
    with holes into polygons along a line, and how many depends on the edge's shape, not on a split."""
    import shapely
    out = {}
    for y in plan.yards:
        for z in y.zones:
            if z.name in PIECE_ZONES:
                # on the overlay grid: the cut pieces are stored rounded, so they need not meet exactly
                g = shapely.union_all([Polygon(q) for q in z.polygons], grid_size=1e-3)
                parts = shapely.get_parts(g)
                out[(y.lot, z.name)] = (len(parts), sum(len(q.interiors) for q in parts))
    return out


# Creep's promise, per zone kind: a walk or drive is never cut apart or joined (walkers and cars
# follow them). Lawns still change on a few lots with creep on (a hole gained, or two pieces
# joined), parked Dec 6 (docs/IDEAS.md, "Lawn topology under creep"; creep's own strips keep every
# count, traced, so it arises after them). Which lots show it moves with any upstream change (the
# v2 walks moved all four known cases), so it is an xfail naming the bug, not a table of lot ids.
# Three of the first five (front-lawn holes) were the neck check's off-grid slivers (lots._open).
PAVED_PIECE_ZONES = ("Walk", "Drive")


def _creep_changes(road_network, seed):
    on = _pieces(stages(LayoutParams(seed=seed, road_network=road_network), "yards"))
    off = _pieces(stages(LayoutParams(seed=seed, road_network=road_network, grass_creep=0.0), "yards"))
    return {k: (off.get(k), on.get(k)) for k in set(on) | set(off) if on.get(k) != off.get(k)}


CREEP_PLANS = [pytest.param(n, s, id=f"{n}-{s}", marks=pytest.mark.xdist_group(f"plan-{n}-{s}"))
               for n, s in sorted({(n, s) for n, s, _ in CREEP_FLIPS})]


@pytest.mark.parametrize("road_network, seed", CREEP_PLANS)
def test_grass_creep_keeps_every_walk_and_drive_in_one_piece(road_network, seed):
    """Creep moves a lawn's blades over a paving edge; it never cuts a walk or drive apart or joins
    two. Every lot of the plan, not only the one that flipped."""
    changed = {k: v for k, v in _creep_changes(road_network, seed).items() if k[1] in PAVED_PIECE_ZONES}
    assert changed == {}, changed


@pytest.mark.xfail(reason="parked: lawn topology under creep (docs/IDEAS.md)", strict=False)
@pytest.mark.parametrize("road_network, seed", CREEP_PLANS)
def test_grass_creep_keeps_every_lawn_s_piece_count(road_network, seed):
    changed = {k: v for k, v in _creep_changes(road_network, seed).items() if k[1] not in PAVED_PIECE_ZONES}
    assert changed == {}, changed


def _necked_walk():
    """Two walk slabs joined by a 0.1 m neck, lawn all round: blades from both sides would cut it."""
    from shapely.geometry import box
    walk = box(0, 0, 4, 1.2).union(box(4, 0.55, 4.6, 0.65)).union(box(4.6, 0, 8.6, 1.2))
    lawn = box(-2, -2, 10.6, 3.2).difference(walk)
    return {"FrontLawn": lawn, "SideYard": Polygon(), "BackLawn": Polygon(), "Walk": walk,
            "Drive": Polygon(), "Patio": Polygon(), "PoolSurround": Polygon()}


@pytest.mark.parametrize("strip_seed", range(8))
def test_grass_creep_leaves_a_narrow_neck_joined(strip_seed):
    import random
    import shapely
    from shapely.geometry import box
    from neighborhood.yards import _creep
    shapes = _necked_walk()
    neck = shapes["Walk"].intersection(box(4, 0, 4.6, 1.2))
    _creep(shapes, random.Random(strip_seed), 0.08)
    assert len(shapely.get_parts(shapes["Walk"])) == 1
    assert shapes["Walk"].intersection(box(4, 0, 4.6, 1.2)).symmetric_difference(neck).area < 1e-9   # untouched
    assert shapes["FrontLawn"].intersection(shapes["Walk"]).area < 1e-9


def test_grass_creep_piece_counts_ignore_a_millimetre_nudge():
    """Snap order must not decide a split: the same shapes moved by under a millimetre give the
    same piece counts."""
    import random
    import shapely
    from neighborhood.yards import _creep
    counts = []
    for dx, dy in ((0, 0), (0.0004, 0.0007), (-0.0006, 0.0003)):
        shapes = {k: translate(g, dx, dy) for k, g in _necked_walk().items()}
        _creep(shapes, random.Random(5), 0.08)
        counts.append({k: len(shapely.get_parts(g)) for k, g in shapes.items() if not g.is_empty})
    assert counts[0] == counts[1] == counts[2]


def test_check_yards_catches_a_split_walk():
    """A walk cut in two is flagged; one cut into polygons that meet along the cut is one walk
    (_zones cuts a zone with holes that way)."""
    from shapely.geometry import box
    plan = _plan()
    i = _housed_index(plan)
    walk = next(z for z in plan.yards[i].zones if z.name == "Walk")
    whole = Polygon(walk.polygons[0])
    x0, y0, x1, y1 = whole.bounds
    if x1 - x0 >= y1 - y0:     # across the walk's length, so both halves are full-width
        halves = box(x0, y0, (x0 + x1) / 2, y1), box((x0 + x1) / 2, y0, x1, y1)
    else:
        halves = box(x0, y0, x1, (y0 + y1) / 2), box(x0, (y0 + y1) / 2, x1, y1)
    cut = [_ccw(g) for g in (whole.intersection(h) for h in halves) if isinstance(g, Polygon) and not g.is_empty]
    assert len(cut) == 2
    rest = [list(q) for q in walk.polygons[1:]]
    assert not [p for p in _check(plan, yards=_with_zone(plan, i, "Walk", cut + rest)) if "pieces" in p]
    gap = halves[0].buffer(-0.01, join_style="mitre")        # 1 cm off the cut: two walks
    apart = [_ccw(whole.intersection(gap)), cut[1]]
    problems = _check(plan, yards=_with_zone(plan, i, "Walk", apart + rest))
    assert any("walk is in 2 pieces" in p for p in problems), problems


@pytest.mark.parametrize("net", ["mainline", "older", "postwar"])
def test_patio_and_pool_deck_tiles_run_square_to_what_they_are_built_against(net):
    """Sam, Dec 6: patio tiles ran along the world axes, up to 42 degrees off the house wall.
    Every Patio's tile rows run along its back door's wall, every PoolSurround's along the house
    frame (within 1 degree, parallel or square); other zones keep the world axes (heading 0)."""
    import math
    plan = stages(LayoutParams(seed=7, road_network=net), "yards")
    houses = {h.lot: h for h in plan.houses}
    pls = {pl.lot: pl for pl in plan.placements}

    def off(heading, direction):     # degrees between the tile rows and a line, folded to a quarter turn
        d = (heading - math.degrees(math.atan2(direction[1], direction[0]))) % 90.0
        return min(d, 90.0 - d)

    seen = {"Patio": 0, "PoolSurround": 0}
    for y in plan.yards:
        for z in y.zones:
            if z.name == "Patio":
                seen["Patio"] += 1
                assert off(z.heading, houses[y.lot].back_door.facing) < 1.0, (y.lot, z.heading)
            elif z.name == "PoolSurround":
                seen["PoolSurround"] += 1
                assert off(z.heading, pls[y.lot].facing) < 1.0, (y.lot, z.heading)
            else:
                assert z.heading == 0.0, (y.lot, z.name)
    assert seen["Patio"] >= 20


@pytest.mark.parametrize("net", ["mainline", "older", "postwar"])
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6])
def test_yards_plan_without_shapely_warnings(net, seed):
    """Grass creep's neck check buffered zero-area slivers of an ungridded difference: shapely's
    'divide by zero / invalid value encountered in buffer' (17 over these 18 plans). A warning
    from a geometry op means a degenerate input; none may reach the yards plan."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fresh_stages(LayoutParams(seed=seed, road_network=net), "yards")


# --- Back-yard props (Dec 7): sheds and play sets --------------------------------------

def test_sheds_sit_in_back_corners_and_play_sets_in_open_back_lawn():
    """With every house wanting both: sheds only on back lawns of SHED_MIN_LAWN or more, near a
    lot corner, facing the house's way; play sets apart from sheds; all pass the yard check
    (on the back lawn, clearances kept)."""
    from neighborhood.yards import PLAY_EDGE, SHED_MIN_LAWN, prop_box
    plan = stages(LayoutParams(seed=7, shed_share=1.0, play_set_share=1.0), "yards")
    assert _check(plan) == []
    sheds = plays = cornered = 0
    for y in plan.yards:
        by = {p.kind: p for p in y.props}
        back = _zone(y, "BackLawn")
        if "shed" in by:
            sheds += 1
            assert back.area >= SHED_MIN_LAWN
            land = Polygon(next(l for l in plan.lots if l.id == y.lot).polygon)
            box = Polygon(prop_box(by["shed"]))
            assert box.distance(land.exterior) < 2.5, y.lot             # against a lot line, not mid-lawn
            cornered += min(Point(c).distance(box) for c in land.exterior.coords) < 3.0
        if "play_set" in by:
            plays += 1
            if "shed" in by:
                assert Polygon(prop_box(by["shed"])).distance(Polygon(prop_box(by["play_set"]))) >= PLAY_EDGE - 0.02
    houses = len(plan.houses)
    assert 0.1 * houses < sheds < houses and 0.1 * houses < plays < houses   # only larger back yards
    assert cornered >= 0.85 * sheds          # in a back corner; a corner too sharp for one sends it along the lot line


def test_back_props_off_by_default_share_and_their_draws_leave_the_rest_of_the_yard_alone():
    base = stages(LayoutParams(seed=7, shed_share=0.0, play_set_share=0.0), "yards")
    assert not any(p.kind in ("shed", "play_set") for y in base.yards for p in y.props)
    full = stages(LayoutParams(seed=7, shed_share=1.0, play_set_share=1.0), "yards")
    for a, b in zip(base.yards, full.yards):
        assert a.zones == b.zones and a.boundaries == b.boundaries
        assert [p for p in b.props if p.kind not in ("shed", "play_set")] == a.props


def test_check_catches_a_shed_against_the_house():
    plan = stages(LayoutParams(seed=7, shed_share=1.0), "yards")
    i = next(i for i, y in enumerate(plan.yards) if any(p.kind == "shed" for p in y.props))
    h = next(h for h in plan.houses if h.lot == plan.yards[i].lot)
    c = built(h).centroid
    yards = list(plan.yards)
    yards[i] = dataclasses.replace(yards[i], props=[dataclasses.replace(p, position=(c.x, c.y)) if p.kind == "shed"
                                                    else p for p in yards[i].props])
    assert any("Shed" in m for m in _check(plan, yards))


def test_a_run_drops_a_point_that_rounds_onto_the_one_before():
    """An offset curve's mitre can leave a segment of a few micrometres; rounding to 0.1 mm made it
    zero length, and the swept wall got NaN normals (wooded_lanes_morning, lot 22, Dec 8)."""
    from shapely.geometry import LineString as L
    from neighborhood.yards import _runs
    (run,) = _runs(L([(13.72106, 131.53181), (13.72106 + 8.9e-6, 131.53181), (30.064, 130.4173)]))
    assert run == [(13.7211, 131.5318), (30.064, 130.4173)]


def test_no_boundary_run_has_a_zero_length_segment_on_the_wooded_preset():
    """wooded_lanes_morning (seed 6): lot 22's street wall had a repeated point; every boundary run
    of the preset's yards now has distinct consecutive points."""
    from neighborhood.presets import load
    s = stages(load("wooded_lanes_morning").params(), "yards")
    zero = [(y.lot, b.name) for y in s.yards for b in y.boundaries for line in b.lines
            for a, c in zip(line, line[1:]) if a == c]
    assert not zero


@pytest.mark.parametrize("network,seed", [("mainline", 3), ("postwar", 4), ("older", 5)])
def test_boundary_lines_have_no_zero_length_segments(network, seed):
    """A repeated vertex (two near points rounded onto one) gave a swept hedge a NaN direction."""
    import math
    yards = stages(LayoutParams(seed=seed, road_network=network), "yards").yards
    bad = [(y.lot, b.name) for y in yards for b in y.boundaries for line in b.lines
           if any(math.dist(p, q) < 1e-9 for p, q in zip(line, line[1:]))]
    assert not bad, bad


@pytest.mark.parametrize("road_network, seed", [("mainline", 70), ("older", 45)])
def test_creep_on_a_waved_drive_edge_plans_on_a_580_by_406_map(road_network, seed):
    """Dec 8: on these plans a drive's edge, waved by an earlier creep pass, eroded to a thin tooth
    whose mitred re-dilation came back as nested shells, and _same_pieces's difference raised
    "side location conflict". The opening is now lots._open, whose gridded union of the parts is
    the dilation (no zone changes elsewhere)."""
    p = LayoutParams(seed=seed, road_network=road_network, map_width=580.0, map_depth=406.0)
    st = fresh_stages(p, "yards")
    assert st.yards
    for y in st.yards:
        for z in y.zones:
            assert all(Polygon(q).is_valid for q in z.polygons), (y.lot, z.name)



def test_a_crumb_goes_to_the_zone_it_shares_the_longest_edge_with():
    """A lawn crumb under MIN_PIECE (a bed corner rounded off against the walk) joins the zone it
    shares the longest edge with, so the zones still tile the lot instead of leaving a hole."""
    from shapely import union_all
    from shapely.geometry import box
    from neighborhood.yards import MIN_PIECE, _give_crumbs
    crumb = box(1, 0, 1.1, 0.3)                                   # 0.03 m²: 0.3 m on the walk, 0.4 m on the bed
    beds = union_all([box(1, 0.3, 3, 4), box(1.1, 0, 3, 0.3)])
    shapes = {"Walk": box(0, 0, 1, 4), "Beds": beds, "FrontLawn": union_all([box(3, 0, 5, 4), crumb])}
    out = _give_crumbs(shapes)
    assert crumb.area < MIN_PIECE
    assert out["Beds"].equals(union_all([beds, crumb]))
    assert out["Walk"].equals(shapes["Walk"]) and out["FrontLawn"].equals(box(3, 0, 5, 4))


def test_a_crumb_on_a_tie_goes_to_the_first_zone_and_one_with_no_neighbour_is_dropped():
    from shapely import union_all
    from shapely.geometry import box
    from neighborhood.yards import _give_crumbs
    crumb = box(1, 0, 1.1, 0.2)                                   # 0.2 m on the walk, 0.2 m on the drive
    shapes = {"Walk": box(0, 0, 1, 4), "Drive": box(1.1, 0, 3, 4),
              "FrontLawn": union_all([box(5, 0, 6, 4), crumb]),     # the lawn elsewhere: the crumb is cut off
              "Beds": box(1, 0.2, 1.1, 4)}                          # 0.1 m on the bed
    assert _give_crumbs(shapes)["Walk"].equals(union_all([shapes["Walk"], crumb]))   # first of the tied two
    alone = box(10, 10, 10.1, 10.1)                               # touches no other zone (the house's side)
    out = _give_crumbs({"Walk": box(0, 0, 1, 4), "FrontLawn": union_all([box(5, 0, 6, 4), alone])})
    assert out["FrontLawn"].equals(box(5, 0, 6, 4))                # dropped: check_yards reports the gap


def test_zones_keep_the_small_pieces_a_hole_cut_makes():
    """A zone round another is cut through the hole; a piece of that cut under MIN_PIECE is still
    ground (infill seed 6: dropping them left 0.13 m² of holes), only an unhomed crumb is dropped."""
    from shapely.geometry import box
    from neighborhood.yards import _zones
    from neighborhood.yards import MIN_PIECE
    lawn = box(0, 0, 4, 0.3).difference(box(0.05, 0.1, 0.25, 0.2))  # cut at the hole's x: a 0.035 m² piece left of it
    assert min(g.area for g in without_holes(lawn)) < MIN_PIECE
    (z,) = _zones({"FrontLawn": lawn}, {})
    assert abs(sum(Polygon(q).area for q in z.polygons) - lawn.area) < 1e-9


def test_check_catches_a_hole_between_zones():
    """A crumb's worth of land no zone covers is a gap in the ground, though the lot total is
    within TILE_TOL."""
    plan = _plan()
    i = _housed_index(plan)
    lawn = next(z for z in plan.yards[i].zones if z.name == "BackLawn")
    big = max((Polygon(q) for q in lawn.polygons), key=lambda g: g.area)
    c = big.representative_point()
    holed = [_ccw(g) for g in without_holes(big.difference(Point(c).buffer(0.1)))] + \
            [q for q in lawn.polygons if Polygon(q) is not big and not Polygon(q).equals(big)]
    found = [m for m in _check(plan, _with_zone(plan, i, "BackLawn", holed)) if "has no zone" in m]
    assert found and all("cover" not in m for m in found)


def test_infill_small_lots_zones_tile_every_lot():
    """Dec 8 gate: infill_small_lots exported 8.3 m² of map with no ground. Opened bed corners
    left lawn crumbs beside walks and drives that were dropped, not given to a neighbour."""
    from neighborhood.presets import load
    plan = stages(load("infill_small_lots").params(), "yards")
    assert [m for m in _check(plan) if "has no zone" in m] == []
