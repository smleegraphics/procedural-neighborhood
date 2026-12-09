"""Street edge v1: what each street does between its curb and the lot lines (docs/PLAN.md §4.3, steps 4-5).

Some things are decided once per street, not per house, because whole streets were built
alike (RESEARCH §10: ~24 km of sidewalk against ~73 km of residential street):

- sidewalk: whether the street has one. Odds rise with the road class and with the
  pattern's age (grid fragments near the arterial are oldest, cul-de-sacs newest);
- stone_wall: whether the lots along it share a low stone frontage wall;
- sidewalk_side: both sides, or one (Street View, Dec 5: New Gulph Rd has one, on one side);
- curb: whether it has a granite curb. Narrow wooded lanes have none: the asphalt meets the
  lawn (Street View, Dec 5: Beechwood Dr, Bethel Rd, S Roberts Rd; Wakefield Rd and Hoffman Dr
  have low granite curbs). A street with a sidewalk always has a curb.

Every road draws from its own seed stream, so one street's decision never reshuffles another's.
The verge itself (curb, grass strip, sidewalk) is cut in ground.py from these decisions.
"""
from __future__ import annotations

from dataclasses import dataclass

import math

import shapely

from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring

from .lots import _diff, _inter, _union, road_reserve, road_surface
from .params import LayoutParams
from .rng import stream
from .road_graph import JUNCTION_CLEAR
from .streets import Corner, StreetNetwork, junctions, surface_points

CURB_WIDTH = 0.15          # metres, top of the curb (its footprint across the verge)
CURB_HEIGHT = 0.15         # metres, the curb's reveal above the road
SIDEWALK_WIDTH = 1.5       # metres, along the lot line (a grass strip lies between it and the curb)
RAMP_WIDTH = 1.5           # metres along the curb (ADA/PennDOT: at least 4 ft = 1.22 m clear; 5 ft usual)
RAMP_LANDING = 1.22        # metres: the level landing at a ramp's top (PennDOT RC-67M: 4 ft x 4 ft)
# metres: a sidewalk piece shorter than one ramp beside its landing leads nowhere (a scrap a drive left
# at a corner): it is grass instead. Measured as area / SIDEWALK_WIDTH.
SIDEWALK_MIN_RUN = RAMP_WIDTH + RAMP_LANDING
WEDGE_PAD = 1.0            # metres: a corner's wedge reaches this far past its verge (cut to the verge anyway)
MIN_RUN = 0.01             # metres: a sidewalk's carry-on to the crossing shorter than this is none
SHOULDER_WIDTH = 0.6       # metres: a curbless lane's grass shoulder, sloping from the road up to the verge

# How strongly each kind of street leans towards having a sidewalk. With share s, a street of
# weight w has one with probability 1 - (1 - s)^w: s = 0 gives none, s = 1 gives all, and the
# order between kinds holds for every s.
# The arterial is the town's main street (Lancaster Ave): sidewalks along its whole length (OSM
# maps 38% of it, a lower bound; Street View shows them throughout), so its weight keeps it ~1.
SIDEWALK_WEIGHT = {"arterial": 20.0, "collector": 2.5,
                   "grid": 1.8, "crescent": 1.0, "loop": 0.8, "culdesac": 0.5}
# Same rule for curbless lanes: big streets always have curbs; quiet loops and cul-de-sacs least.
CURBLESS_WEIGHT = {"arterial": 0.0, "collector": 0.0,
                   "grid": 0.3, "crescent": 1.0, "loop": 1.5, "culdesac": 1.5}
# Curb material. Street View (Dec 5) shows low granite curbs on the older lanes; newer loops and
# cul-de-sacs get poured concrete curb-and-gutter. CONCRETE_CURB_SHARE is a rough share, not a
# measured one; the same weighting rule as sidewalks orders the kinds (newest first).
CONCRETE_CURB_SHARE = 0.4
CONCRETE_WEIGHT = {"arterial": 0.5, "collector": 0.8,
                   "grid": 0.5, "crescent": 1.0, "loop": 1.5, "culdesac": 1.5}


@dataclass(frozen=True)
class StreetEdge:
    road: int
    kind: str                  # arterial | collector | the local street's block pattern
    sidewalk: bool
    stone_wall: bool
    sidewalk_side: str = "both"    # both | left | right | none (left of the road's point order)
    curb: bool = True
    curb_style: str = "granite"    # granite | concrete (with a gutter pan) | none (curbless)


def street_kind(net: StreetNetwork, road_id: int) -> str:
    rd = net.roads[road_id]
    if rd.cls != "local" or rd.block is None:
        return rd.cls
    return net.blocks[rd.block].pattern


def plan_street_edges(net: StreetNetwork, params: LayoutParams) -> list[StreetEdge]:
    """One StreetEdge per road, in road id order."""
    out = []
    for rd in sorted(net.roads, key=lambda r: r.id):
        r = stream(params.seed, f"street_edge:{rd.id}")
        kind = street_kind(net, rd.id)
        p_walk = 1.0 - (1.0 - params.sidewalk_share) ** SIDEWALK_WEIGHT.get(kind, 1.0)
        sidewalk = r.random() < p_walk
        stone_wall = r.random() < params.stone_wall_share
        # Later draws are appended, so the decisions above keep their values.
        one_side = r.random() < params.one_sided_sidewalk_share and rd.cls == "local"
        left = r.random() < 0.5
        p_bare = 1.0 - (1.0 - params.curbless_share) ** CURBLESS_WEIGHT.get(kind, 1.0)
        curbless = r.random() < p_bare
        p_concrete = 1.0 - (1.0 - CONCRETE_CURB_SHARE) ** CONCRETE_WEIGHT.get(kind, 1.0)
        concrete = r.random() < p_concrete
        side = ("left" if left else "right") if one_side else "both"
        curb = sidewalk or not curbless
        out.append(StreetEdge(rd.id, kind, sidewalk, stone_wall, side if sidewalk else "none", curb=curb,
                              curb_style=("concrete" if concrete else "granite") if curb else "none"))
    return out


def has_sidewalk(edge: StreetEdge, side: int) -> bool:
    """Whether the street has a sidewalk on one side (+1 left of its point order, -1 right)."""
    return edge.sidewalk_side == "both" or edge.sidewalk_side == ("left" if side > 0 else "right")


def side_of(net: StreetNetwork, road_id: int, q) -> int:
    """+1 if q lies left of the road's point order, else -1."""
    line = LineString(net.roads[road_id].points)
    s = line.project(Point(q))
    a, b = line.interpolate(max(s - 0.5, 0.0)), line.interpolate(min(s + 0.5, line.length))
    foot = line.interpolate(s)
    return 1 if (b.x - a.x) * (q[1] - foot.y) - (b.y - a.y) * (q[0] - foot.x) > 0 else -1


def side_strip(points, side: int, reach: float):
    """The land within `reach` of a polyline on one side (+1 left of its point order, -1 right):
    each segment's offset quad plus a fan at each vertex. Built by hand because shapely's
    single-sided buffer of a closed line (a loop road) returns the loop's whole inside, so a loop's
    one-sided sidewalk landed on the wrong side of has_sidewalk's convention."""
    pts = [tuple(q) for q in points]
    parts, normals = [], []
    for a, b in zip(pts, pts[1:]):
        L = math.dist(a, b)
        if L < 1e-9:
            continue
        n = (-(b[1] - a[1]) / L * side * reach, (b[0] - a[0]) / L * side * reach)
        normals.append((a, b, n))
        parts.append(Polygon([a, b, (b[0] + n[0], b[1] + n[1]), (a[0] + n[0], a[1] + n[1])]))
    if len(pts) > 2 and math.dist(pts[0], pts[-1]) < 1e-9 and normals:
        normals.append(normals[0])            # a closed loop: the join at its start too
    for (a0, b0, n0), (a1, b1, n1) in zip(normals, normals[1:]):
        v = b0
        fan = Polygon([v, (v[0] + n0[0], v[1] + n0[1]), (v[0] + n1[0], v[1] + n1[1])])
        if fan.is_valid and fan.area > 0:
            parts.append(fan)
    return _union(parts)


def _ray_wedge(c: Corner, reach: float) -> Polygon:
    """The land between the corner's two normals (centre -> each end), out to `reach` from the
    centre: an inside corner's verge lies within its circle, a bend's outer corner's beyond it."""
    o = c.centre
    a0 = math.atan2(c.ends[0][1] - o[1], c.ends[0][0] - o[0]); a1 = math.atan2(c.ends[1][1] - o[1], c.ends[1][0] - o[0])
    d = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
    m = max(2, math.ceil(abs(d) / (math.pi / 32)))
    return Polygon([o] + [(o[0] + reach * math.cos(a0 + d * i / m), o[1] + reach * math.sin(a0 + d * i / m)) for i in range(m + 1)])


def corner_claims(net: StreetNetwork, edges: list[StreetEdge], verge: float) -> list[tuple[int, object, bool]]:
    """Each corner's verge, as (owner road, land, walked): the land between the corner's two
    normals goes to the road whose side there has a sidewalk (else the first road), so a sidewalk
    wraps round the curb return and ends square on a normal, never in a wedge. Where the next
    road's side has no sidewalk, the wrap carries on along that road to its crossing (where
    mobility and grade.ramp_sites put it: the junction's half width + verge + JUNCTION_CLEAR),
    ending square there at a curb ramp."""
    out = []
    for m, c in [(m, c) for m in junctions(net) for c in m.corners]:
        reach = (c.radius + verge if c.outer else c.radius) + WEDGE_PAD
        wedge = _ray_wedge(c, reach)
        sides = [side_of(net, rid, e) for rid, e in zip(c.roads, c.ends)]
        walked = [has_sidewalk(edges[rid], sd) for rid, sd in zip(c.roads, sides)]
        k = 0 if walked[0] or not walked[1] else 1
        if not walked[0] and not walked[1]:
            k = 0 if c.roads[0] <= c.roads[1] else 1
        out.append((c.roads[k], wedge, walked[k]))
        other = 1 - k
        if walked[k] and not walked[other] and c.roads[0] != c.roads[1]:
            rd = net.roads[c.roads[other]]
            line = LineString(rd.points)
            s_end, s_meet = line.project(Point(c.ends[other])), line.project(Point(m.point))
            away = 1.0 if s_end >= s_meet else -1.0
            s_cross = s_meet + away * (max(m.a.width, m.b.width) / 2 + verge + JUNCTION_CLEAR)
            if (s_cross - s_end) * away > MIN_RUN and 0.0 <= s_cross <= line.length:
                # from WEDGE_PAD back towards the junction: the strip's square start (across the
                # centreline) and the wedge's normal differ on a curved road, and the corner wedge
                # it overlaps there is the same road's (seed 8: a 0.17 m grass gap split the wrap)
                s_from = min(max(s_end - away * WEDGE_PAD, 0.0), line.length)
                run = substring(line, min(s_from, s_cross), max(s_from, s_cross))
                strip = side_strip(run.coords, sides[other], rd.width / 2 + verge + WEDGE_PAD)
                out.append((c.roads[k], strip, True))
    return out


def grass_band(edge: StreetEdge, side: int, verge: float) -> tuple[float, float]:
    """The grass strip across the verge on one side of a road (+1 left, -1 right): its inner
    and outer distances from the road edge. Street trees go down its middle."""
    inner = CURB_WIDTH if edge.curb else SHOULDER_WIDTH
    walked = edge.sidewalk_side == "both" or edge.sidewalk_side == ("left" if side > 0 else "right")
    outer = max(verge - SIDEWALK_WIDTH, CURB_WIDTH) if walked else verge
    return inner, outer


@dataclass(frozen=True)
class VergeBands:
    """One road's share of the verge, split across its width (cut by verge_bands)."""
    road: int
    curb: object        # shapely geometry, possibly empty
    grass: object
    sidewalk: object
    shoulder: object = None   # a curbless lane's sloping grass edge (grade.SHOULDER_WIDTH); empty if curbed


def verge_bands(net: StreetNetwork, edges: list[StreetEdge], verge: float, pavement, used,
                area=None, ramps=None) -> list[VergeBands]:
    """Each road's verge inside `area` (None: unclipped), less `used` (road surface, lots, drives): each
    corner's verge first (corner_claims: cut square on the corner's normals, to the road with a
    sidewalk there), then roads in id order each take what is left within their own reach. Across the verge, measured from the
    road surface, so the bands follow bulbs and rounded junctions: a CURB_WIDTH curb on curbed
    streets, a SIDEWALK_WIDTH sidewalk along the lot line where the street has one on that side,
    grass between; a curbless street has a SHOULDER_WIDTH shoulder where the curb would be.
    `ramps` (grade.Ramp polygons, shapely) are cut out of the curb, shoulder and grass, never the
    sidewalk. ground.py builds the verge pieces from these; yards asks where a front walk
    meets a sidewalk. One function, so both always agree."""
    reserve = road_reserve(net, verge)
    left = _diff(reserve if area is None else _inter(reserve, area), used)
    corner, corner_walk = {}, {}
    for rid, land, walked in corner_claims(net, edges, verge):
        got = _inter(left, land)
        left = _diff(left, got)
        corner.setdefault(rid, []).append(got)
        if walked:
            corner_walk.setdefault(rid, []).append(got)
    # Each road's own verge, square at its ends first: a round end would reach past a bend or T
    # into the next road's verge (a wedge bitten out of its sidewalk). Then round ends and the
    # cul-de-sac bulbs take whatever no road reached (map exits, bulbs), so no land is left over.
    # A road leaving the map runs on past its edge (surface_points; `left` is clipped there).
    roads = sorted(net.roads, key=lambda r: r.id)
    runs = {rd.id: surface_points(net, rd, rd.width / 2 + verge + 1.0) for rd in roads}
    along = {}
    for cap in ("flat", "round"):
        for rd in roads:
            own = [LineString(runs[rd.id]).buffer(rd.width / 2 + verge, cap_style=cap)]
            if cap == "round":
                own += [Point(b).buffer(net.bulb_radius + verge) for b in net.bulbs
                        if min(Point(b).distance(Point(rd.points[0])), Point(b).distance(Point(rd.points[-1]))) < 1.0]
            got = _inter(left, _union(own))
            left = _diff(left, got)
            along[rd.id] = _union([along.get(rd.id, Polygon()), got])
    out = []
    for rd in roads:
        mine = _union([along[rd.id], *corner.get(rd.id, [])])
        e = edges[rd.id]
        curb = _inter(mine, pavement.buffer(CURB_WIDTH)) if e.curb else Polygon()
        shoulder = Polygon() if e.curb else _inter(mine, pavement.buffer(SHOULDER_WIDTH))
        # A verge narrower than curb + sidewalk keeps its curb; the sidewalk takes the rest.
        inner = pavement.buffer(max(verge - SIDEWALK_WIDTH, CURB_WIDTH))
        walk = _diff(_diff(along[rd.id], curb), inner) if e.sidewalk else Polygon()
        if e.sidewalk_side in ("left", "right"):
            # One side only: the half of the verge left (or right) of the road's centreline.
            reach = rd.width / 2 + verge + 1.0
            walk = _inter(walk, side_strip(runs[rd.id], 1 if e.sidewalk_side == "left" else -1, reach))
        if corner_walk.get(rd.id):     # its corners' verge, where that side is walked (corner_claims)
            walk = _union([walk, _diff(_diff(_union(corner_walk[rd.id]), curb), inner)])
        walk = _union([g for g in shapely.get_parts(walk) if g.area >= SIDEWALK_MIN_RUN * SIDEWALK_WIDTH])
        shoulder = _diff(shoulder, walk)
        grass = _diff(_diff(_diff(mine, curb), shoulder), walk)
        if ramps is not None:
            curb, shoulder, grass = _diff(curb, ramps), _diff(shoulder, ramps), _diff(grass, ramps)
        out.append(VergeBands(rd.id, curb, grass, walk, shoulder))
    return out


def curb_band(net: StreetNetwork, edges: list[StreetEdge], verge: float):
    """The land the curbs stand on (verge_bands' curbs, before any lot or drive is cut out):
    drives stop at its back edge (yards), so a curb runs on unbroken past each drive, lowered
    there (curbs.py)."""
    pavement = road_surface(net)
    return _union([b.curb for b in verge_bands(net, edges, verge, pavement, pavement)])
