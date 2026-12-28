"""The road network as a graph: nodes where roads end, meet or cross, the road pieces between them,
and each node's arms. Shared by mobility (lanes, turns, crossings) and grade (ramp sites), so a
crossing and its ramps are placed from the same junction geometry.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from shapely.geometry import LineString, Point
from shapely.ops import substring

from .geom import Pt
from .streets import StreetNetwork

SNAP = 1.0                 # metres: points closer than this are one node
ON_LINE = 0.05             # metres: tolerance for "lies on this line"
JUNCTION_CLEAR = 1.0       # metres past the crossing road's edge where lanes stop, turns begin and crossings sit


@dataclass(frozen=True)
class Node:
    id: int
    position: Pt
    kind: str                      # junction | bend | bulb | edge


@dataclass(frozen=True)
class RoadGraph:
    roads: list                    # the network's roads, in id order
    lines: dict                    # road id → its centreline (a loop closed)
    nodes: list[Node]
    segments: list                 # (segment id, road, piece of its centreline, a node, b node)
    width_at: list[float]          # widest road at each node
    arms: dict                     # node → [(segment, unit direction away from the node, road half-width)]


def pose_on(line: LineString, s: float) -> tuple[float, float, float]:
    """(x, y, heading in degrees, counter-clockwise from +x) at distance s along a line."""
    s = min(max(s, 0.0), line.length)
    p = line.interpolate(s)
    a, b = line.interpolate(max(s - 0.5, 0.0)), line.interpolate(min(s + 0.5, line.length))
    return p.x, p.y, math.degrees(math.atan2(b.y - a.y, b.x - a.x))


def _road_line(rd) -> LineString:
    pts = list(rd.points)
    if rd.closed and pts[0] != pts[-1]:
        pts.append(pts[0])
    return LineString(pts)


def _split(line: LineString, closed: bool, cuts: list[float]) -> list[LineString]:
    L = line.length
    cuts = sorted(set(round(c, 6) for c in cuts))
    if closed:
        if not cuts:
            cuts = [0.0]
        pieces = []
        for i, a in enumerate(cuts):
            b = cuts[(i + 1) % len(cuts)]
            if b > a:
                pieces.append(substring(line, a, b))
            else:                                    # wraps through the start
                head, tail = substring(line, a, L), substring(line, 0, b)
                coords = list(head.coords) + list(tail.coords)[1:] if b > 0 else list(head.coords)
                pieces.append(LineString(coords))
        return pieces
    cuts = [0.0] + [c for c in cuts if 0 < c < L] + [L]
    return [substring(line, a, b) for a, b in zip(cuts, cuts[1:]) if b - a > ON_LINE]


def road_graph(net: StreetNetwork) -> RoadGraph:
    roads = sorted(net.roads, key=lambda r: r.id)
    lines = {rd.id: _road_line(rd) for rd in roads}
    half_w, half_d = net.width / 2, net.depth / 2

    # Nodes: road ends, and points where a road end lies on another road.
    cuts: dict[int, list[float]] = {rd.id: [] for rd in roads}
    raw: list[Pt] = []
    for rd in roads:
        if rd.closed:
            continue
        for end in (rd.points[0], rd.points[-1]):
            raw.append(end)
            for other in roads:
                if other.id != rd.id and lines[other.id].distance(Point(end)) < ON_LINE:
                    cuts[other.id].append(lines[other.id].project(Point(end)))
    for i, ra in enumerate(roads):                    # roads crossing mid-way: a four-way junction
        for rb in roads[i + 1:]:
            hit = lines[ra.id].intersection(lines[rb.id])
            for q in ([hit] if hit.geom_type == "Point" else [g for g in getattr(hit, "geoms", []) if g.geom_type == "Point"]):
                raw.append((q.x, q.y))
                cuts[ra.id].append(lines[ra.id].project(q))
                cuts[rb.id].append(lines[rb.id].project(q))
    for rd in roads:                                  # a loop with nothing on it still needs a node
        if rd.closed and not cuts[rd.id]:
            cuts[rd.id].append(0.0)
            raw.append(rd.points[0])
    nodes_pos: list[Pt] = []
    for p in sorted(raw):
        if not any(math.dist(p, q) < SNAP for q in nodes_pos):
            nodes_pos.append(p)

    def node_at(p) -> int:
        return min(range(len(nodes_pos)), key=lambda i: math.dist(p, nodes_pos[i]))

    # Segments between nodes.
    segments = []                                     # (segment id, road, line, a node, b node)
    for rd in roads:
        for piece in _split(lines[rd.id], rd.closed, cuts[rd.id]):
            c = list(piece.coords)
            segments.append((len(segments), rd, piece, node_at(c[0]), node_at(c[-1])))
    degree = [0] * len(nodes_pos)
    for _, _, _, a, b in segments:
        degree[a] += 1
        degree[b] += 1
    nodes = []
    for i, p in enumerate(nodes_pos):
        if any(math.dist(p, b) < SNAP for b in net.bulbs):
            kind = "bulb"
        elif abs(abs(p[0]) - half_w) < SNAP or abs(abs(p[1]) - half_d) < SNAP:
            kind = "edge"
        else:
            kind = "junction" if degree[i] >= 3 else "bend"
        nodes.append(Node(i, (round(p[0], 3), round(p[1], 3)), kind))
    width_at = [0.0] * len(nodes)
    for _, rd, _, a, b in segments:
        width_at[a] = max(width_at[a], rd.width)
        width_at[b] = max(width_at[b], rd.width)

    # Arms at each node: (segment, unit direction away from the node, road half-width).
    arms: dict[int, list[tuple[int, Pt, float]]] = {}
    for sid, rd, piece, a, b in segments:
        for node_id, at_end in ((a, False), (b, True)):
            line = piece if not at_end else LineString(list(piece.coords)[::-1])
            p0, p1 = line.coords[0], line.interpolate(min(3.0, line.length)).coords[0]
            k = math.dist(p0, p1) or 1.0
            arms.setdefault(node_id, []).append((sid, ((p1[0] - p0[0]) / k, (p1[1] - p0[1]) / k), rd.width / 2))
    return RoadGraph(roads, lines, nodes, segments, width_at, arms)
