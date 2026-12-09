"""Compare generated layouts with real Bryn Mawr: lots, houses, setbacks, cul-de-sacs.

Real data (downloaded once into .cache/bryn_mawr/, not committed):
- Montgomery County parcels via PASDA: land use, lot area, frontage, living area. No owner fields.
- OpenStreetMap via Overpass: building footprints, streets, turning circles.

Usage: .venv/bin/python scripts/analysis/compare_bryn_mawr.py [--seeds 20]
Numbers feed calibration (docs/RESEARCH.md §11). Percentiles are p10, p25, p50, p75, p90.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

from shapely.geometry import LineString, Point, Polygon, shape
from shapely.ops import transform
from shapely.strtree import STRtree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
from neighborhood import realism  # noqa: E402
from neighborhood.lots import plan_lots  # noqa: E402
from neighborhood.params import ROAD_NETWORKS, LayoutParams  # noqa: E402
from neighborhood.placement import plan_placement  # noqa: E402
from neighborhood.streets import plan_streets  # noqa: E402

CACHE = REPO / ".cache" / "bryn_mawr"
S, W, N, E = 40.015, -75.335, 40.040, -75.300          # Bryn Mawr, Lower Merion side
PARCELS_URL = "https://services.pasda.psu.edu/server/rest/services/pasda/MontgomeryCounty/MapServer/14/query"
PARCEL_FIELDS = "CLASS,LAND_USE,LAND_SF,FRONTFT,STORIES,SFLA,POOL"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
SINGLE_FAMILY = "1101"                                   # Montgomery County land-use code
ROAD_TYPES = ("residential", "tertiary", "secondary", "unclassified", "primary", "trunk")
HOUSE_AREA = (60, 600)                                   # m²: OSM buildings counted as houses
TURNAROUND_REACH = 22                                    # m from a turning circle's centre
FT = 0.3048
LAT0, LON0 = (S + N) / 2, (W + E) / 2
KX, KY = 111320 * math.cos(math.radians(LAT0)), 110540


def to_m(x, y, z=None):
    return (x - LON0) * KX, (y - LAT0) * KY


pct = realism.pct   # the same nearest-rank rule on both sides


def _get(path: Path, fetch) -> dict:
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(fetch()))
    return json.loads(path.read_text())


def _parcels() -> dict:
    feats, off = [], 0
    while True:
        q = dict(geometry=f"{W},{S},{E},{N}", geometryType="esriGeometryEnvelope", inSR=4326,
                 spatialRel="esriSpatialRelIntersects", outFields=PARCEL_FIELDS, returnGeometry="true",
                 outSR=4326, f="geojson", resultOffset=off, resultRecordCount=2000)
        with urllib.request.urlopen(PARCELS_URL + "?" + urllib.parse.urlencode(q), timeout=120) as r:
            page = json.load(r).get("features", [])
        feats += page
        if len(page) < 2000:
            return {"type": "FeatureCollection", "features": feats}
        off += 2000


def _osm() -> dict:
    bb = f"({S},{W},{N},{E})"
    q = (f'[out:json][timeout:180];(way["building"]{bb};way["highway"]{bb};'
         f'node["highway"~"turning_circle|turning_loop"]{bb};);out geom;')
    req = urllib.request.Request(OVERPASS_URL, data=urllib.parse.urlencode({"data": q}).encode(),
                                 headers={"User-Agent": "neighborhood-research-script"})
    with urllib.request.urlopen(req, timeout=240) as r:
        return json.load(r)


def real() -> dict:
    par = _get(CACHE / "parcels.geojson", _parcels)["features"]
    osm = _get(CACHE / "osm.json", _osm)["elements"]
    res = [(transform(to_m, shape(f["geometry"])), f["properties"]) for f in par
           if f["properties"]["CLASS"] == "R" and f["geometry"]]
    sfr = [(g, p) for g, p in res if p["LAND_USE"] == SINGLE_FAMILY]
    roads = [LineString([to_m(n["lon"], n["lat"]) for n in e["geometry"]]) for e in osm
             if e["type"] == "way" and e.get("tags", {}).get("highway") in ROAD_TYPES]
    blds = [Polygon([to_m(n["lon"], n["lat"]) for n in e["geometry"]]) for e in osm
            if e["type"] == "way" and "building" in e.get("tags", {}) and len(e["geometry"]) > 3]
    circles = [Point(to_m(e["lon"], e["lat"])) for e in osm if e["type"] == "node"]

    lot_tree, road_tree, res_tree = STRtree([g for g, _ in sfr]), STRtree(roads), STRtree([g for g, _ in res])
    houses = []
    for b in blds:
        if b.is_valid and HOUSE_AREA[0] < b.area < HOUSE_AREA[1] and \
                any(sfr[i][0].contains(b.centroid) for i in lot_tree.query(b.centroid)):
            j = int(road_tree.nearest(b))
            houses.append((b, roads[j].distance(b), j))
    sides = defaultdict(list)
    for b, d, j in houses:
        r, c = roads[j], b.centroid
        s = r.project(c)
        a, z = r.interpolate(max(0, s - 1)), r.interpolate(min(r.length, s + 1))
        sides[(j, (z.x - a.x) * (c.y - a.y) - (z.y - a.y) * (c.x - a.x) > 0)].append(d)
    return {
        "lot area m²": pct([g.area for g, _ in sfr]),
        "frontage m": pct([p["FRONTFT"] * FT for _, p in sfr if p["FRONTFT"]]),
        "lots with no house %": round(100 * sum(not p["SFLA"] for _, p in res) / len(res), 1),
        "house footprint m²": pct([b.area for b, _, _ in houses]),
        "house to road centreline m": pct([d for _, d, _ in houses]),
        "setback std per street side m": pct([st.pstdev(v) for v in sides.values() if len(v) >= 4], (25, 50, 75)),
        "lots per cul-de-sac": pct([n for n in (_ring_count(res, res_tree, c) for c in circles) if n]),
        "pools %": round(100 * sum(p["POOL"] not in (None, "", " ", "N") for _, p in sfr) / len(sfr), 1),
    }


def _ring_count(res, tree, c: Point) -> int:
    """Residential lots touching a turning circle. 0 means not a residential cul-de-sac (car parks, campuses)."""
    reach = c.buffer(TURNAROUND_REACH)
    return sum(res[i][0].intersects(reach) for i in tree.query(reach))


def ours(seeds: int) -> dict:
    """Our layouts, pooled: the same measures the manifest reports per scene (neighborhood.realism)."""
    a = defaultdict(list)
    for rn in ROAD_NETWORKS:
        for seed in range(1, seeds + 1):
            p = LayoutParams(seed=seed, road_network=rn)
            net = plan_streets(p)
            lots = plan_lots(net, p)
            for k, v in realism.lot_measures(net, lots, plan_placement(net, lots, p), p.verge).items():
                a[k] += v
    return {
        "lot area m²": pct(a["lot_area_m2"]), "frontage m": pct(a["frontage_m"]),
        "lots with no house %": round(100 * sum(a["no_house"]) / len(a["no_house"]), 1),
        "house footprint m²": pct(a["house_footprint_m2"]), "house to road centreline m": pct(a["house_to_centreline_m"]),
        "setback std per street side m": pct(a["setback_std_per_side_m"], (25, 50, 75)),
        "lots per cul-de-sac": pct(a["lots_per_culdesac"]),
        "pools %": None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20, help="layouts per road network")
    args = ap.parse_args()
    r, o = real(), ours(args.seeds)
    w = max(map(len, r))
    print(f"{'':{w}}  {'Bryn Mawr':38}  ours ({args.seeds * len(ROAD_NETWORKS)} layouts)")
    for k in r:
        print(f"{k:{w}}  {str(r[k]):38}  {o[k]}")


if __name__ == "__main__":
    main()
