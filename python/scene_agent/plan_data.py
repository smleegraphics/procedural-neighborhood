"""Streets and lots of an exported scene, from the plan it was built from (no Houdini needed).

The manifest records every layout setting (`params`), and the plan is deterministic, so the
streets and lots stages rebuild the exact centrelines and lot outlines in about a second. A
scene exported by different code would rebuild differently: lot ids, kinds and roads are checked
against the manifest first.
"""
from __future__ import annotations

import functools
import math
from pathlib import Path

from . import scenes

CORNER_SLACK_M = 2.0        # a lot is on a road when its outline is within the road's half width + verge + this...
MIN_FRONT_M = 6.0           # ...along at least this much of its boundary (a corner merely touching doesn't count)
WAYPOINT_STEP_M = 25.0      # fly waypoints along a street: about one per this many metres
EDGE_TOL_M = 1.0            # a road end this close to the map edge runs off the map


class PlanMismatch(LookupError):
    pass


@functools.lru_cache(maxsize=8)
def _plan(scene: Path):
    from neighborhood.params import LayoutParams
    from neighborhood.plan import stage_result
    m = scenes.manifest(scene)
    if not m.get("params"):
        raise PlanMismatch(f"{scene.name}: manifest has no params")
    p = LayoutParams.from_dict(m["params"])
    net, lots = stage_result(p, "net"), stage_result(p, "lots")
    want = [(l["id"], l["kind"], l["road"]) for l in m.get("lots", [])]
    got = [(l.id, l.kind, l.road) for l in lots]
    if want != got:
        raise PlanMismatch(f"{scene.name} was exported by different code: its lots don't match a rebuild")
    return p, net, lots


def _end_kind(pt, net, road_id) -> dict:
    hw, hd = net.width / 2, net.depth / 2
    if any(math.dist(pt, b) < 1.0 for b in net.bulbs):
        return {"kind": "cul-de-sac"}
    if abs(abs(pt[0]) - hw) < EDGE_TOL_M or abs(abs(pt[1]) - hd) < EDGE_TOL_M:
        return {"kind": "map edge"}
    others = sorted({r.id for r in net.roads if r.id != road_id
                     and min(math.dist(pt, q) for q in r.points) < r.width})
    return {"kind": "junction", "roads": others} if others else {"kind": "dead end"}


def _resample(points, step: float) -> list:
    out = [points[0]]
    acc = 0.0
    for a, b in zip(points, points[1:]):
        acc += math.dist(a, b)
        if acc >= step:
            out.append(b)
            acc = 0.0
    if out[-1] != points[-1]:
        out.append(points[-1])
    return out


def streets(scene: Path, height: float = 3.0) -> list[dict]:
    """Each road: id, class, width, length, what its two ends are, and fly waypoints start -> end."""
    p, net, _ = _plan(scene)
    m = {s["road"]: s for s in scenes.manifest(scene).get("streets", [])}
    out = []
    for r in net.roads:
        length = sum(math.dist(a, b) for a, b in zip(r.points, r.points[1:]))
        ends = ({"kind": "loop"}, {"kind": "loop"}) if r.closed else \
            (_end_kind(r.points[0], net, r.id), _end_kind(r.points[-1], net, r.id))
        wp = [[round(x, 1), round(y, 1), height] for x, y in _resample(r.points, WAYPOINT_STEP_M)]
        out.append({"road": r.id, "class": r.cls, "kind": m.get(r.id, {}).get("kind", r.cls),
                    "width_m": r.width, "length_m": round(length, 1), "loop": r.closed,
                    "start": ends[0], "end": ends[1],
                    "waypoints_start_to_end": wp})
    return out


def lots(scene: Path, corner: bool | None = None, kind: str | None = None, road: int | None = None) -> list[dict]:
    """Lots with the roads each one fronts; corner = fronts two or more roads."""
    from shapely.geometry import LineString, Polygon
    p, net, plan_lots = _plan(scene)
    zones = {r.id: LineString(r.points).buffer(r.width / 2 + p.verge + CORNER_SLACK_M) for r in net.roads}
    mlots = {l["id"]: l for l in scenes.manifest(scene).get("lots", [])}
    out = []
    for l in plan_lots:
        poly = Polygon(l.polygon)
        edge = poly.exterior
        on = sorted(rid for rid, zone in zones.items() if edge.intersection(zone).length >= MIN_FRONT_M)
        is_corner = len(on) >= 2
        if corner is not None and is_corner != corner:
            continue
        if kind is not None and l.kind != kind:
            continue
        if road is not None and road not in on:
            continue
        ml = mlots.get(l.id, {})
        c = poly.centroid
        out.append({"lot": l.id, "kind": l.kind, "corner": is_corner, "roads": on, "centre": [round(c.x, 1), round(c.y, 1)],
                    "house_style": (ml.get("house") or {}).get("style"),
                    "cameras": {n: cam.get("prim") for n, cam in (ml.get("cameras") or {}).items()}})
    return out
