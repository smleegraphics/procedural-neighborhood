"""Roads that leave the map: the road, its lanes and its paint meet the map edge flush, no curb lies along the edge, and
the road never reaches into a lot (the reserve's round end must cover the flush end)."""
import math

import pytest
from shapely.geometry import Polygon

from neighborhood.lots import _union, overlap_area, road_surface
from neighborhood.params import LayoutParams
from neighborhood.streets import edge_ends
from conftest import seed_cases, stages

SEEDS = range(1, 11)
ALONG = 0.05      # metres: a run point this close to the map edge lies on it


@pytest.mark.parametrize("road_network, seed", seed_cases(SEEDS))
def test_roads_meet_the_map_edge_flush_and_never_reach_a_lot(road_network, seed):
    plan = stages(LayoutParams(seed=seed, road_network=road_network), "curbs")
    net = plan.net
    hx, hy = net.width / 2, net.depth / 2
    road = road_surface(net)
    # Flush: across each exit, the road covers the edge line between its two sides.
    for e in edge_ends(net):
        rd = net.roads[e.road]
        along_edge = (0.0, 1.0) if abs(abs(e.point[0]) - hx) < 1e-6 else (1.0, 0.0)
        cos = abs(e.out[0] * along_edge[1] - e.out[1] * along_edge[0]) or 1.0   # out vs the edge's normal
        half = rd.width / 2 / cos * 0.99
        for s in (-half, half):
            p = (e.point[0] + along_edge[0] * s, e.point[1] + along_edge[1] * s)
            q = (max(-hx, min(hx, p[0])), max(-hy, min(hy, p[1])))
            assert road.distance(Polygon([(q[0] - 1e-3, q[1] - 1e-3), (q[0] + 1e-3, q[1] - 1e-3),
                                          (q[0] + 1e-3, q[1] + 1e-3), (q[0] - 1e-3, q[1] + 1e-3)])) == 0, (e.road, s)
    assert road.bounds[0] >= -hx - 1e-9 and road.bounds[2] <= hx + 1e-9
    # Never in a lot: the reserve isn't run on past the edge (lots are placed in sequence; moving it
    # re-lays whole plans), so this holds only while its round end covers the flush end.
    assert overlap_area(road, _union([Polygon(l.polygon) for l in plan.lots])) == 0
    # No curb along the edge.
    for r in plan.curbs:
        along = sum(math.dist(a[:2], b[:2]) for a, b in zip(r.points, r.points[1:])
                    if any(abs(a[i] - v) < ALONG and abs(b[i] - v) < ALONG for i, v in ((0, hx), (0, -hx), (1, hy), (1, -hy))))
        assert along <= 0.10, (r.name, along)


ON_EDGE = 1e-3    # metres: a lane end this close to the map edge line lies on it


@pytest.mark.parametrize("road_network, seed", seed_cases(SEEDS))
def test_lanes_leaving_the_map_end_on_its_edge_where_the_offmap_turnaround_starts(road_network, seed):
    """A lane at a map-edge exit ends (or starts) on the edge line, where the ring's road extension
    begins, however slanted the exit; the off-map turnaround leaves from that point and the lane
    back in starts where it returns. Offset from the road's own end, one lane of a slanted exit ran
    past the edge (off the pavement) and the other stopped short of it."""
    plan = stages(LayoutParams(seed=seed, road_network=road_network), "mobility")
    net, m = plan.net, plan.mobility
    hx, hy = net.width / 2, net.depth / 2
    off_edge = lambda p: min(abs(abs(p[0]) - hx), abs(abs(p[1]) - hy))
    edge_nodes = {n.id for n in m.nodes if n.kind == "edge"}
    lanes = [e for e in m.edges if e.kind == "lane" and edge_nodes & {e.start_node, e.end_node}]
    assert len(lanes) == 2 * len(edge_ends(net))          # one lane out and one back in at every exit
    by_id = {e.id: e for e in m.edges}
    for lane in lanes:
        out = lane.end_node in edge_nodes
        end = lane.points[-1] if out else lane.points[0]
        assert off_edge(end) <= ON_EDGE, (lane.id, end, f"{off_edge(end) * 1000:.1f} mm off the map edge")
        assert abs(end[0]) <= hx + 1e-9 and abs(end[1]) <= hy + 1e-9, (lane.id, end, "past the map edge")
        turns = [by_id[n] for n in lane.next] if out else [e for e in m.edges if lane.id in e.next]
        turns = [t for t in turns if t.kind == "offmap"]
        assert turns, (lane.id, "no off-map turnaround")
        for t in turns:
            joint = t.points[0] if out else t.points[-1]
            assert math.dist(joint, end) <= ON_EDGE, (lane.id, t.id, joint, end)
