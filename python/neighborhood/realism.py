"""Realism numbers: how a generated layout compares with real Bryn Mawr (Streets v1 item 2).

One definition, used by the manifest (per scene) and scripts/analysis/compare_bryn_mawr.py (many seeds,
next to the real figures it measures from downloaded data). BRYN_MAWR records those real figures
as measured (docs/RESEARCH.md §10 streets, §11 lots and houses, Dec 4) so tests and the manifest
can compare without the download. Percentiles are p10, p25, p50, p75, p90 unless named.
"""
from __future__ import annotations

import math
import statistics as st
from collections import defaultdict

from shapely.geometry import LineString, Point, Polygon

from .lots import Lot
from .placement import Placement
from .streets import JOINT_SNAP, StreetNetwork, _ends_at, junctions

PCTS = (10, 25, 50, 75, 90)
EDGE_REACH = 1.0          # m: a road end this close to the map edge runs on past the map (not a dead end)
SIDE_MIN = 4              # houses on one street side needed to measure its setback spread (as the real data)

BRYN_MAWR = {   # RESEARCH §10-11; see compare_bryn_mawr.py for the sources and method
    "t_share": 0.84,                       # T / (T + four-way), junctions away from the map edge
    "four_way": 46, "t": 249, "dead_end": 59,
    "driveway_m": {"p50": 60, "p90": 110},  # OSM driveways (likely under-mapped when short)
    "lot_area_m2": [173, 391, 1780, 3285, 4679],
    "frontage_m": [6, 9, 28, 49, 68],
    "house_footprint_m2": [122, 186, 257, 327, 420],
    "house_to_centreline_m": [14, 19, 23, 30, 52],
    "setback_std_per_side_m": [3.8, 8.4, 16.7],     # p25, p50, p75
    "lots_per_culdesac": [1, 2, 4, 5, 6],
}


def pct(values, ps=PCTS) -> list[float]:
    """Nearest-rank percentiles, rounded to 0.1 (the same rule as the real figures)."""
    v = sorted(values)
    return [round(v[min(len(v) - 1, int(p / 100 * len(v)))], 1) for p in ps] if v else []


def junction_counts(net: StreetNetwork) -> dict[str, int]:
    """Road-graph nodes by arms, from streets.junctions plus the free road ends: each road ending
    at a node is one arm, each road passing through it two. 1 arm = dead end (cul-de-sacs
    included), 3 = T, 4+ = four-way; 2 is a bend. Nodes on the map edge run on past the map and
    aren't counted, as in the real check."""
    edge = Polygon([(-net.width / 2, -net.depth / 2), (net.width / 2, -net.depth / 2),
                    (net.width / 2, net.depth / 2), (-net.width / 2, net.depth / 2)]).exterior
    points = [m.point for m in junctions(net)]
    points += [p for rd in net.roads if not rd.closed for p in (rd.points[0], rd.points[-1])]
    nodes: list[tuple[float, float]] = []
    for p in sorted(points):
        if not any(math.dist(p, q) < JOINT_SNAP for q in nodes):
            nodes.append(p)
    lines = {rd.id: LineString(rd.points) for rd in net.roads}
    counts = {"dead_end": 0, "t": 0, "four_way": 0}
    for p in nodes:
        if edge.distance(Point(p)) < EDGE_REACH:
            continue
        arms = sum(1 if _ends_at(p, rd) else 2 for rd in net.roads if lines[rd.id].distance(Point(p)) < JOINT_SNAP)
        if arms == 1:
            counts["dead_end"] += 1
        elif arms == 3:
            counts["t"] += 1
        elif arms >= 4:
            counts["four_way"] += 1
    return counts


def winding(net: StreetNetwork) -> list[float]:
    """Per open street: path length ÷ straight distance between its ends (1 = straight)."""
    out = []
    for rd in sorted(net.roads, key=lambda r: r.id):
        if not rd.closed:
            chord = math.dist(rd.points[0], rd.points[-1])
            if chord > 1.0:
                out.append(LineString(rd.points).length / chord)
    return out


def lot_measures(net: StreetNetwork, lots: list[Lot], placements: list[Placement], verge: float) -> dict:
    """The lot and house measures RESEARCH §11 compares, as raw lists (pooled across seeds by the
    script, summarised per scene by measure)."""
    a = defaultdict(list)
    sides = defaultdict(list)
    for lot, x in zip(lots, placements):
        a["lot_area_m2"].append(lot.area)
        a["frontage_m"].append(lot.frontage)
        a["no_house"].append(x.footprint is None)
        if x.footprint:
            h = Polygon(x.footprint)
            a["house_footprint_m2"].append(h.area)
            a["driveway_m"].append(LineString(x.drive_line).length)
            if lot.kind == "street_front":
                d = LineString(net.roads[lot.road].points).distance(h)
                a["house_to_centreline_m"].append(d)
                sides[x.street_side].append(d)
    a["setback_std_per_side_m"] = [st.pstdev(v) for v in sides.values() if len(v) >= SIDE_MIN]
    polys = [Polygon(x.polygon) for x in lots]
    a["lots_per_culdesac"] = [sum(g.distance(Point(b)) < net.bulb_radius + verge + 2 for g in polys)
                              for b in net.bulbs]
    return a


def summarise(junctions: dict[str, int], windings: list[float], lots: dict) -> dict:
    t, four = junctions["t"], junctions["four_way"]
    d = lots["driveway_m"]
    return {
        "junctions": dict(junctions, t_share=round(t / (t + four), 2) if t + four else None),
        "winding": pct(windings, (50, 90)),
        "driveway_m": dict(zip(("p50", "p90"), pct(d, (50, 90)))) if d else {},
        "lots_with_no_house_pct": round(100 * sum(lots["no_house"]) / len(lots["no_house"]), 1) if lots["no_house"] else None,
        **{k: pct(lots[k], (25, 50, 75) if k == "setback_std_per_side_m" else PCTS)
           for k in ("lot_area_m2", "frontage_m", "house_footprint_m2", "house_to_centreline_m",
                     "setback_std_per_side_m", "lots_per_culdesac")},
    }


def measure(net: StreetNetwork, lots: list[Lot], placements: list[Placement], verge: float) -> dict:
    """The realism block for one layout (manifest.json)."""
    return summarise(junction_counts(net), winding(net), lot_measures(net, lots, placements, verge))
