"""House Placement: where each lot's house, garage and driveway go, before the house exists.

Per lot (docs/PLAN.md §4.3, step 1):
- a frame: `facing` points from the house towards its access (the street, or the end of
  an estate drive); "left" and "right" are as seen from the street looking at the house;
- the front setback. Every street-front house on one side of one road shares a setback
  drawn for that street side, plus a small jitter (Lower Merion's "predominant setback");
- the buildable area: the lot, kept `side_yard` from its lot lines, behind the setback;
- the footprint: a rectangle square to the frame, front on the setback line, with
  `rear_yard` clear behind it. For each depth (shrinking from the drawn size to the
  minimum), the free stretches along the setback line are computed exactly, and the
  house takes the widest that fits, centred on the lot as far as it can be. A lot where
  nothing fits gets no house and records why;
- a garage, attached or detached (odds by style, DETACHED_SHARE; its own seed stream so the
  draw doesn't move anything else). Attached: front-loaded at one end of the house, a straight
  driveway from the lot line to it (estates: always attached, the estate drive continued to the
  garage). Detached: a two-car garage GARAGE_BEHIND behind the house on the garage side, the
  drive running straight past the house down the side yard to its door. A lot with no room for
  a detached garage gets an attached one;
- a style (used from Houses v1).

The lot's own access path says the lot is reachable; the placement's `drive_line` is the
driveway actually built: road centreline → lot line → garage door.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from shapely.geometry import LineString, Point, Polygon
from shapely.strtree import STRtree

from .fit import FAR, FIT_STEPS, GARAGE_INSET, Frame, free_spans, house_spots, ray_entry
from .geom import Pt
from .lots import (ESTATE_FORECOURT, FLAG_FORECOURT, GRID, Lot, _ccw, _diff, _inter, _largest, flag_house, lot_frame,
                   overlap_area, road_reserve)
from .driveways import with_pad
from .params import LayoutParams
from .rng import stream
from .streets import StreetNetwork

STYLES = ("stone_colonial", "tudor_revival", "clapboard_colonial", "stone_ranch")


def style_weights(params: LayoutParams) -> tuple[float, ...]:
    """The style mix, in STYLES order (LayoutParams.style_weight_<style>)."""
    return tuple(getattr(params, f"style_weight_{s}") for s in STYLES)


def pick_style(r, weights: tuple[float, ...]) -> str:
    """One style. Equal weights take the uniform draw the generator has always made, so the
    default mix reproduces every earlier layout; any other mix is one weighted draw."""
    if len(set(weights)) == 1:
        return STYLES[r.randrange(len(STYLES))]
    return r.choices(STYLES, weights)[0]
ESTATE_HOUSE_SCALE = 1.3     # estate houses are this much larger than the house size range
GARAGE_WIDTH = 2 * GARAGE_INSET   # a two-car garage, along the front
GARAGE_DEPTH = 6.5
DRIVE_GAP = 0.8              # detached: house wall to the edge of the drive running past it, metres
GARAGE_BEHIND = 3.0          # detached: house back wall to the garage's front, metres
# Older styles more often have a garage out the back (PLAN §4.3); post-war ranches an attached one.
DETACHED_SHARE = {"stone_colonial": 0.45, "tudor_revival": 0.4, "clapboard_colonial": 0.35, "stone_ranch": 0.1}


@dataclass
class Placement:
    lot: int
    style: str
    origin: Pt                   # frame origin: the road point in front of the lot, or the estate drive end
    facing: Pt                   # unit vector from the house towards its access
    street_side: tuple[int, int] | None   # (road id, side ±1) whose setback this house shares; None for estates
    setback: float               # lot line (estate: drive end) to the house front, metres
    garage_side: str             # left | right, seen from the street looking at the house
    width: float                 # along the front, metres
    depth: float
    footprint: list[Pt] | None   # counter-clockwise; None = no house on this lot
    drive: list[Pt] | None       # driveway surface, counter-clockwise
    drive_line: list[Pt]         # driveway centreline: road → lot line → garage door
    buildable: list[Pt] | None   # where the house may go
    reason: str = ""             # why there is no house
    garage_kind: str = "attached"          # attached (inside the footprint, at its garage end) | detached
    garage: list[Pt] | None = None         # detached: the garage's rectangle, counter-clockwise


def drive_swept(pl: "Placement", drive_width: float):
    """The drive's centreline (road → lot line → garage) swept to its width, round at bends: with
    the apron across the verge (Placement.drive stops at the lot line on street lots)."""
    return LineString(pl.drive_line).buffer(drive_width / 2, cap_style="flat", join_style="round")


def plan_placement(net: StreetNetwork, lots: list[Lot], params: LayoutParams) -> list[Placement]:
    polys = [Polygon(l.polygon) for l in lots]
    tree = STRtree(polys)
    setbacks: dict[tuple[int, int], float] = {}
    out = []
    mix = style_weights(params)
    for i, lot in enumerate(lots):
        r = stream(params.seed, f"placement:{lot.id}")
        style = pick_style(r, mix)
        garage = r.choice(("left", "right"))
        detached = not lot.private_drive and stream(params.seed, f"garage:{lot.id}").random() < DETACHED_SHARE[style]
        poly = polys[i]
        others = [polys[j] for j in tree.query(poly.buffer(FAR / 100)) if j != i]
        frame, side, b_front = lot_frame(net, lot, poly)
        if lot.private_drive:
            forecourt, scale = (ESTATE_FORECOURT, ESTATE_HOUSE_SCALE) if lot.kind == "estate" else (FLAG_FORECOURT, 1.0)
            if frame is None:
                out.append(Placement(lot.id, style, lot.access[-1], (0.0, 0.0), None, 0.0, garage, 0.0, 0.0,
                                     None, None, list(lot.access), None, "drive end has no direction"))
                continue
            out.append(_place(lot, poly, others, frame, None, forecourt, 0.0, scale, style, garage, r, params, net,
                              False))
            continue
        if frame is None:
            out.append(Placement(lot.id, style, lot.access[0], (0.0, 0.0), None, 0.0, garage, 0.0, 0.0,
                                 None, None, list(lot.access), None, "lot isn't in front of its road"))
            continue
        key = (lot.road, side)
        if key not in setbacks:   # one setback per street side, independent of lot order
            setbacks[key] = stream(params.seed, f"setback:{lot.road}:{side}").uniform(params.setback_min,
                                                                                      params.setback_max)
        setback = setbacks[key] + r.uniform(-params.setback_jitter, params.setback_jitter)
        out.append(_place(lot, poly, others, frame, key, setback, b_front, 1.0, style, garage, r, params, net,
                          detached))
    return out


def _place(lot, poly, others, f: Frame, key, setback, b_front, scale, style, garage, r, params, net,
           detached: bool) -> Placement:
    inner = poly.buffer(-params.side_yard)
    b0 = b_front + setback
    buildable = _largest(_inter(inner, f.rect(-FAR, FAR, b0, FAR))) if not inner.is_empty else None
    w_max = r.uniform(params.house_width_min, params.house_width_max) * scale
    d_max = r.uniform(params.house_depth_min, params.house_depth_max) * scale
    w_min, d_min = params.house_width_min * scale, params.house_depth_min * scale
    a_mid = f.coords((poly.centroid.x, poly.centroid.y))[0] if key else 0.0
    estate = key is None
    inner_local = f.local(inner)
    rear_extra = max(params.rear_yard - params.side_yard, 0.0)   # inner is already side_yard in
    if detached:
        found = _place_detached(lot, poly, others, f, key, setback, b0, inner, inner_local, rear_extra, a_mid,
                                (w_min, w_max, d_min, d_max), style, garage, params, net)
        if found is not None:
            return found
    def clear(drive):
        return not any(overlap_area(drive, o) > 0 for o in others)

    found = None
    if estate:
        # The drawn size first, then the smallest house: the spot Lots checked (lots.buildable), so
        # a flag lot always gets one.
        for sizes in ((w_min, w_max, d_min, d_max), (w_min, w_min, d_min, d_min)):
            found = flag_house(lot, poly, f, sizes, garage, params, clear)
            if found is not None:
                break
    else:
        for g, w, d, a0, a1, a_d in house_spots(inner_local, b0, a_mid, (w_min, w_max, d_min, d_max), rear_extra,
                                                 garage):
            b_entry = ray_entry(poly, f, a_d)
            if b_entry is None or b_entry >= b0:
                continue
            drive = f.rect(a_d - params.drive_width / 2, a_d + params.drive_width / 2, b_entry, b0)
            if not clear(drive):
                continue
            road = LineString(net.roads[lot.road].points)
            road_pt = road.interpolate(road.project(Point(f.pt(a_d, b_entry))))
            found = g, w, d, a0, a1, [(road_pt.x, road_pt.y), f.pt(a_d, b_entry), f.pt(a_d, b0)], drive
            break
    if found is not None:
        g, w, d, a0, a1, line, drive = found
        house = f.rect(a0, a1, b0, b0 + d)
        if not estate:                       # a pad in front of the garage (driveways.with_pad)
            a_d = f.coords(line[-1])[0]
            b_entry = f.coords(line[1])[1]
            drive = with_pad(f, a_d, params.drive_width, b_entry, b0, a_d - (a0 + a1) / 2,
                             lambda s: poly.buffer(GRID).contains(s) and clear(s) and overlap_area(s, house) <= 0,
                             stream(params.seed, f"drive:{lot.id}"))
        return Placement(lot.id, style, f.o, (-f.v[0], -f.v[1]), key, setback, g, w, d,
                         _ccw(house), _ccw(_largest(drive)), line, _ccw(buildable) if buildable else None)
    return Placement(lot.id, style, f.o, (-f.v[0], -f.v[1]), key, setback, garage, 0.0, 0.0, None, None,
                     [tuple(p) for p in lot.access], _ccw(buildable) if buildable else None,
                     "no house fits the buildable area")


def _place_detached(lot, poly, others, f: Frame, key, setback, b0, inner, inner_local, rear_extra, a_mid,
                    sizes, style, garage, params, net) -> Placement | None:
    """House, a drive straight past it down the side yard, and a garage behind; None if it doesn't fit.

    The house takes its stretch of the setback line less room for the drive and the garage's
    overhang beside it; the garage must fit inside the side-yard clearance, the drive inside the lot."""
    w_min, w_max, d_min, d_max = sizes
    dw = params.drive_width
    extra = DRIVE_GAP + dw / 2 + GARAGE_WIDTH / 2         # house side wall → garage's outer side
    for step in range(FIT_STEPS + 1):
        d = d_max + (d_min - d_max) * step / FIT_STEPS
        spans = [sp for sp in free_spans(inner_local, b0, b0 + d + rear_extra) if sp[1] - sp[0] >= w_min + extra]
        spans.sort(key=lambda sp: (-(sp[1] - sp[0]), abs((sp[0] + sp[1]) / 2 - a_mid)))
        for lo, hi in spans:
            w = min(w_max, hi - lo - extra)
            for g in (garage, "left" if garage == "right" else "right"):
                if g == "right":
                    a0 = min(max(a_mid - w / 2, lo), hi - w - extra)
                    a_d = a0 + w + DRIVE_GAP + dw / 2
                else:
                    a0 = min(max(a_mid - w / 2, lo + extra), hi - w)
                    a_d = a0 - DRIVE_GAP - dw / 2
                a1 = a0 + w
                b_g = b0 + d + GARAGE_BEHIND
                shed = f.rect(a_d - GARAGE_WIDTH / 2, a_d + GARAGE_WIDTH / 2, b_g, b_g + GARAGE_DEPTH)
                if not inner.buffer(GRID).contains(shed):
                    continue
                b_entry = ray_entry(poly, f, a_d)
                if b_entry is None or b_entry >= b0:
                    continue
                drive = f.rect(a_d - dw / 2, a_d + dw / 2, b_entry, b_g)
                if not poly.buffer(GRID).contains(drive) or any(overlap_area(drive, o) > 0 or overlap_area(shed, o) > 0
                                                                for o in others):
                    continue
                home = f.rect(a0, a0 + w, b0, b0 + d)
                drive = with_pad(f, a_d, dw, b_entry, b_g, a_d - (a0 + a1) / 2,   # pad before the detached garage
                                 lambda s: poly.buffer(GRID).contains(s) and overlap_area(s, home) <= 0
                                 and not any(overlap_area(s, o) > 0 for o in others),
                                 stream(params.seed, f"drive:{lot.id}"))
                road = LineString(net.roads[lot.road].points)
                road_pt = road.interpolate(road.project(Point(f.pt(a_d, b_entry))))
                line = [(road_pt.x, road_pt.y), f.pt(a_d, b_entry), f.pt(a_d, b_g)]
                house = f.rect(a0, a1, b0, b0 + d)
                buildable = _largest(_inter(inner, f.rect(-FAR, FAR, b0, FAR)))
                return Placement(lot.id, style, f.o, (-f.v[0], -f.v[1]), key, setback, g, w, d,
                                 _ccw(house), _ccw(drive), line, _ccw(buildable) if buildable else None,
                                 garage_kind="detached", garage=_ccw(shed))
    return None


def check_placement(net: StreetNetwork, lots: list[Lot], placements: list[Placement],
                    params: LayoutParams) -> list[str]:
    """Problems that must fail the build."""
    problems = []
    if [p.lot for p in placements] != [l.id for l in lots]:
        return ["placements don't match the lots one to one"]
    reserve = road_reserve(net, params.verge)
    lot_polys = [Polygon(l.polygon) for l in lots]
    houses = [Polygon(p.footprint) if p.footprint else None for p in placements]
    lot_tree = STRtree(lot_polys)
    built = [h for h in houses if h is not None]
    house_tree = STRtree(built)
    by_side: dict[tuple[int, int], list[float]] = {}
    for i, (lot, p, house) in enumerate(zip(lots, placements, houses)):
        if house is None:
            continue
        lot_poly = lot_polys[i]
        if not house.is_valid:
            problems.append(f"lot {lot.id}: invalid house footprint")
        if _diff(house, lot_poly).buffer(-GRID).area > 0:
            problems.append(f"lot {lot.id}: house outside its lot")
        if overlap_area(house, reserve) > 0:
            problems.append(f"lot {lot.id}: house on the road reserve")
        drive = Polygon(p.drive)
        for j in house_tree.query(drive):
            if overlap_area(drive, built[j]) > 0:
                problems.append(f"lot {lot.id}: driveway runs into a house")
        for j in lot_tree.query(drive):
            if j != i and overlap_area(drive, lot_polys[j]) > 0:
                problems.append(f"lot {lot.id}: driveway crosses lot {lots[j].id}")
        if p.garage_kind == "detached":
            shed = Polygon(p.garage) if p.garage else Polygon()
            if not shed.is_valid or shed.is_empty or _diff(shed, lot_poly).buffer(-GRID).area > 0:
                problems.append(f"lot {lot.id}: detached garage missing or outside its lot")
            elif any(overlap_area(shed, built[j]) > 0 for j in house_tree.query(shed)):
                problems.append(f"lot {lot.id}: detached garage runs into a house")
            elif Point(p.drive_line[-1]).distance(shed.exterior) > 1e-6 or overlap_area(drive, shed) > 0:
                problems.append(f"lot {lot.id}: the drive doesn't end at the garage door")
        elif p.garage_kind != "attached" or p.garage is not None:
            problems.append(f"lot {lot.id}: garage {p.garage_kind!r} {'with' if p.garage else 'without'} a rectangle")
        towards = (lot.access[-2] if lot.private_drive else p.origin)
        c = house.centroid
        if (towards[0] - c.x) * p.facing[0] + (towards[1] - c.y) * p.facing[1] <= 0:
            problems.append(f"lot {lot.id}: house doesn't face its access")
        if p.street_side is not None:   # measured from the geometry, not the stored value
            f, _, b_front = lot_frame(net, lot, lot_poly)
            front = min(f.coords(c)[1] for c in p.footprint)
            by_side.setdefault(p.street_side, []).append(front - b_front)
    for (road, side), values in sorted(by_side.items()):
        if max(values) - min(values) > 2 * params.setback_jitter + 1e-6:
            problems.append(f"road {road} side {side}: setbacks {min(values):.1f}–{max(values):.1f} m don't match")
    return problems
