"""Precompute the map's other plans: one setting changed at a time from the base (seed 7, mainline).

    python3 scripts/site/build_map_variants.py --code <checkout> [--missing] [--shard 0/2]   # plans, one file each
    python3 scripts/site/build_map_variants.py --index                         # the controls' index

Each plan is pure Python (neighborhood.plan.make_plan + scene.manifest, no Houdini) and lands in
site/data/maps/<key>.js as `NBHDMaps["<key>"] = {...}`, loaded by a <script> tag when picked
(the site opens from file://, where fetch() is not allowed). Only what the 2D map draws is kept.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "site" / "data" / "maps"
BASE = {"seed": 7, "road_network": "mainline"}

# The controls. Each entry: key, label, the settings changed from the base (all others at their defaults).
NETWORKS = [("mainline", "Mainline (mixed)"), ("postwar", "Postwar (cul-de-sacs, loops)"), ("older", "Older (grids, estates)")]
DENSITY = [0.5, 0.8, 1.0, 1.3, 1.6]                                # home_density, default 1.0
TREES = [(0.2, 0), (0.4, 1), (0.6, 2), (0.8, 3), (1.0, 4)]         # (street_tree_share, yard_trees_max), default (0.6, 2)


def variants() -> list[tuple[str, dict]]:
    """Every plan the controls can show, as (key, settings changed from the defaults); the base once."""
    out = [(f"net-{n}-{s}", {"seed": s, "road_network": n}) for n, _ in NETWORKS for s in range(10)]
    out += [(f"density-{d}", {**BASE, "home_density": d}) for d in DENSITY if d != 1.0]
    out += [(f"trees-{s}-{m}", {**BASE, "street_tree_share": s, "yard_trees_max": m}) for s, m in TREES if (s, m) != (0.6, 2)]
    return out


def base_key() -> str:
    return f"net-{BASE['road_network']}-{BASE['seed']}"


def slim(m: dict) -> dict:
    """Drop what the map view doesn't draw or show (traffic agents, zone names)."""
    m = dict(m)
    m.pop("agents", None)
    m["lots"] = [{**l, "zones": [{"k": z["k"], "p": z["p"]} for z in l["zones"]]} for l in m["lots"]]
    return m


def _pack_ring(p: list, tol: float) -> list[int]:
    """A ring as flat whole-decimetre steps [x0, y0, dx1, dy1, ...] after simplifying by `tol` m
    (zoomed all the way in the map shows ~0.1 m per pixel). map.js unpacks it."""
    from shapely.geometry import Polygon

    if tol:
        q = Polygon(p).simplify(tol, preserve_topology=True)
        if q.geom_type == "Polygon" and not q.is_empty:
            p = list(q.exterior.coords)[:-1]
    out, px, py = [], 0, 0
    for x, y in p:
        X, Y = round(x * 10), round(y * 10)
        out += [X - px, Y - py]
        px, py = X, Y
    return out


def pack(m: dict) -> dict:
    """Outlines packed (_pack_ring): yard zones and open ground simplified by 0.25 m, lots and houses exact to 0.1 m."""
    if m.get("packed"):
        return m
    m = {**m, "packed": True, "ground": [{**g, "p": _pack_ring(g["p"], 0.25)} for g in m["ground"]]}
    lots = []
    for l in m["lots"]:
        l = {**l, "p": _pack_ring(l["p"], 0), "zones": [{**z, "p": _pack_ring(z["p"], 0.25)} for z in l["zones"]]}
        if l.get("house") and l["house"].get("fp"):
            l["house"] = {**l["house"], "fp": _pack_ring(l["house"]["fp"], 0)}
        if l.get("place"):
            l["place"] = {**l["place"], "fp": _pack_ring(l["place"]["fp"], 0)}
        lots.append(l)
    m["lots"] = lots
    return m


def _write(key: str, data: dict) -> int:
    js = f"(window.NBHDMaps = window.NBHDMaps || {{}})[{json.dumps(key)}] = " + json.dumps(data, separators=(",", ":")) + ";\n"
    (OUT / f"{key}.js").write_text(js)
    return len(js)


def _read(key: str) -> dict:
    t = (OUT / f"{key}.js").read_text()
    return json.loads(t[t.index("] = ") + 4:].rstrip().rstrip(";"))


def build(key: str, settings: dict) -> dict:
    from build_site_data import map_data
    from neighborhood.params import LayoutParams
    from neighborhood.plan import make_plan
    from neighborhood.scene import manifest

    plan = make_plan(LayoutParams.from_dict(settings))
    return pack(slim(map_data(plan, manifest(plan), source={"key": key, "settings": settings})))


def index() -> dict:
    """What the controls need: labels, setting names and values, and which file each state loads."""
    return {
        "base": base_key(), "base_settings": BASE,
        "networks": [{"value": n, "label": lab} for n, lab in NETWORKS], "seeds": list(range(10)),
        # keys[i] is the plan file for values[i] (by position: JS prints 1.0 as "1", so no number-string keys)
        "density": {"setting": "home_density", "default": 1.0, "values": DENSITY,
                    "keys": [base_key() if d == 1.0 else f"density-{d}" for d in DENSITY]},
        "trees": {"settings": ["street_tree_share", "yard_trees_max"], "default": [0.6, 2], "values": [list(v) for v in TREES],
                  "keys": [base_key() if (s, m) == (0.6, 2) else f"trees-{s}-{m}" for s, m in TREES]},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", type=Path, help="checkout whose python/ makes the plans")
    ap.add_argument("--shard", default="0/1", help="i/n: of the plans picked, build every n-th starting at i")
    ap.add_argument("--only", nargs="*", help="build just these keys")
    ap.add_argument("--missing", action="store_true", help="build only plans that have no file yet")
    ap.add_argument("--index", action="store_true", help="pack any unpacked plan files, write data/map_index.js and stop")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.index:
        sys.path[:0] = [str(REPO / "scripts" / "site")]
        total = 0
        for key, _ in variants():
            if (OUT / f"{key}.js").exists():
                total += _write(key, pack(_read(key)))
        print(f"plans: {total / 1e6:.1f} MB")
        (REPO / "site" / "data" / "map_index.js").write_text("window.SITE_MAP_INDEX = " + json.dumps(index(), separators=(",", ":")) + ";\n")
        missing = [k for k, _ in variants() if not (OUT / f"{k}.js").exists()]
        print(f"index written; plans missing: {missing or 'none'}")
        return
    sys.path[:0] = [str(a.code.resolve() / "python"), str(REPO / "scripts" / "site")]
    i, n = map(int, a.shard.split("/"))
    todo = [v for v in variants() if (not a.only or v[0] in a.only) and not (a.missing and (OUT / f"{v[0]}.js").exists())]
    todo = todo[i::n]
    print(f"{len(todo)} plans to build", flush=True)
    for key, settings in todo:
        t = time.time()
        data = build(key, settings)
        size = _write(key, data)
        print(f"{key}: {len(data['lots'])} lots, {len(data['trees'])} trees, {size / 1e3:.0f} kB, {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
