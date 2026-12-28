"""Networks cars and people move on (docs/PLAN.md §4.5, layer 1), built from the plan.

- Lane graph: roads split at junctions; two directed lanes per segment, LANE_OFFSET of the
  road width right of centre (right-hand traffic); turn connectors through junctions (no
  U-turns there); a counter-clockwise turnaround round each cul-de-sac bulb; at each map-edge
  exit an off-map turnaround (`offmap`): out along the road extension, counter-clockwise round
  its turning circle (surroundings.turning_circle: a bulb-sized disc net.exit_turnaround past the edge) and back in on the other
  lane, ending at a stop line before it rejoins the road. Through traffic is always real
  motion on pavement: nothing is hidden or jumps.
- Parking slots: nose-in on each driveway near the garage, more behind if the drive is
  long, all inside the lot; each linked to the lane the drive meets.
- Walk graph: a line down the middle of each verge's sidewalk, WALK_INSET from the lot line (the ring round each
  block), crossings over each junction arm, and a front walk from each door to the ring along the
  yard's own walk (Yard.walk_line), and down the drive where that walk ends at it.

Everything here is static. Agents (traffic.py) live on these networks as (route, distance).
"""
from __future__ import annotations

import heapq
import math

import numpy as np
import shapely
from dataclasses import dataclass, field

from shapely.geometry import LineString, MultiLineString, Point, Polygon, box
from shapely.ops import substring, unary_union

from .vehicles import CAR_CLASSES, min_turn_radius
from .geom import Pt
from .houses import House, built, walled
from .yards import solids
from .lots import Lot, road_surface
from .motion import KEEP_RIGHT, PERSON_RADIUS
from .street_edge import SIDEWALK_WIDTH
from .params import LayoutParams
from .placement import Placement
from .streets import StreetNetwork, run_past_edge, within_map
from .road_graph import JUNCTION_CLEAR, ON_LINE, SNAP, Node, _road_line, _split, pose_on, road_graph  # noqa: F401 (re-exported)
from .surroundings import road_ends, turning_circle

LANE_OFFSET = 0.25         # lane centre, as a share of road width, right of the road centre
CROSS_SLIDE = 0.25         # metres a crossing moves along its arm per try, clearing what stands in the verge
TURNAROUND = 0.55          # cul-de-sac turnaround radius, as a share of the bulb radius
TURN_MARGIN = 1.05         # turns are drawn this much wider than the least manoeuvrable car can turn
TURN_RADIUS = TURN_MARGIN * max(min_turn_radius(c) for c in CAR_CLASSES.values())   # m, at the rear axle
MAX_TURN = 120.0           # degrees: sharper turns at a junction (acute Y arms) aren't drivable in one sweep: no connector
STRAIGHT_TURN = 2.0        # degrees: below this a "turn" is a straight run on, joined by a gentle S-curve
ARC_STEP = 0.5             # metres between points on a drawn arc
MIN_LANE = 1.0             # metres a lane keeps between the trims at its ends
FIT_TOL = 0.02             # metres: an arc's lead-in this short of fitting still counts (coordinate rounding)
TURN_RADIUS_STEP = 1.1     # next wider arc tried when a turn's swept body leaves the road
LAND_STEP = 0.25           # metres a turn's landing moves towards the road centre per try, within its lane
JOIN_STEP = 0.25           # metres between the points a turn may join a lane trimmed on a curve (_turn)
SETTLE_RADIUS = 2 * TURN_RADIUS   # m: the gentle S from a turn's landing back to the lane centre
PAVEMENT_TOL = 0.3         # metres a car body may overhang the modelled pavement edge (traffic.check_traffic uses the same)
SPEED_LIMIT = {"local": 11.2, "collector": 13.4, "arterial": 15.6}   # m/s: 25, 30, 35 mph
CAR_LENGTH, CAR_WIDTH = 4.7, 1.9
SLOT_GAP = 0.75            # metres between a parked car and the garage door or the next car
SLOTS_MAX = 3
DRIVE_BAY = 5.49           # metres: one driveway space, a standard 18 ft stall (fits all but a full-size pickup)
EXTEND_STEP = 0.1          # metres: the space nearest the street grows by this into any room left on the drive
# Kerbside parking (one side of a street; PA Vehicle Code 75 Pa.C.S. §3353 clearances, MUTCD stall).
KERB_GAP = 0.2             # metres between a parked car and the kerb, and spare beside it
KERB_STRIP = CAR_WIDTH + 2 * KERB_GAP   # width the parking side takes from the road
LANE_ROOM = CAR_WIDTH + 0.6             # narrowest travel lane we accept beside a parking strip
KERB_SPACE = 6.7           # metres per parallel-parking space (22 ft)
KERB_JUNCTION = 9.1        # metres: no parking within 30 ft of a stop sign (and 20 ft of a crosswalk)
KERB_DRIVE = 1.5           # metres kept clear either side of a driveway mouth
KERB_END = 10.0            # metres kept clear from a cul-de-sac bulb or the map edge
KERB_FIT = 0.3             # metres a space may bulge past a curved kerb line (as for driving cars)
# The walk line in the verge runs down the middle of the sidewalk (where a street has none, the
# same line on the grass). Walkers keep KEEP_RIGHT right of it, so two meeting each other both
# stay on the sidewalk, and the one nearer the lot keeps PERSON_RADIUS from a wall, fence or
# hedge standing just inside the lot line (tests/test_mobility: sidewalk_keeps_walkers_off_boundaries).
WALK_INSET = SIDEWALK_WIDTH / 2
# A walk line keeps this from anything standing: a walker keeping right of it, either way,
# clears it by PERSON_RADIUS. A dead end (the door) stops this short of the wall: turning round
# there is a KEEP_RIGHT semicircle beyond the end.
WALK_CLEAR = KEEP_RIGHT + PERSON_RADIUS
# Display colours per edge kind (Houdini viewport and scripts/analysis/preview_layout.py).
NETWORK_COLORS = {"lane": (0.29, 0.64, 1.0), "turn": (0.66, 0.83, 1.0), "turnaround": (0.66, 0.83, 1.0),
                  "offmap": (0.66, 0.83, 1.0),
                  "verge": (1.0, 0.60, 0.24), "crossing": (1.0, 0.25, 0.25), "frontwalk": (1.0, 0.88, 0.29),
                  "slot": (1.0, 1.0, 1.0)}
WALK_NODE_TOL = 0.01       # metres: walk edges whose ends are this close share a node (ends are exact)


# --- polylines -------------------------------------------------------------------------

def offset_right(line: LineString, d: float) -> LineString:
    """The line moved d to the right of its direction, vertex by vertex (mitred, capped at
    2d). Same direction and point count as the input; shapely's offset_curve can return
    pieces or flip direction on short bent lines."""
    c = list(line.coords)
    normals = []
    for (x0, y0), (x1, y1) in zip(c, c[1:]):
        n = math.hypot(x1 - x0, y1 - y0) or 1.0
        normals.append(((y1 - y0) / n, -(x1 - x0) / n))        # right of travel
    out = []
    for i, (x, y) in enumerate(c):
        ns = [normals[j] for j in (i - 1, i) if 0 <= j < len(normals)]
        nx, ny = sum(v[0] for v in ns), sum(v[1] for v in ns)
        k = math.hypot(nx, ny) or 1.0
        nx, ny = nx / k, ny / k
        cos_half = max(nx * ns[0][0] + ny * ns[0][1], 0.5)    # mitre length 1/cos, capped at 2
        out.append((x + nx * d / cos_half, y + ny * d / cos_half))
    return LineString(out)


def _dir(line: LineString, at_end: bool) -> Pt:
    """Travel direction at the start or end: the chord over the last (first) DIR_SPAN metres,
    or the whole chord of a shorter line (see DIR_SPAN for the error either way)."""
    L = line.length
    if L < 1e-9:
        return (1.0, 0.0)
    span = min(DIR_SPAN, L)
    a = line.interpolate(L - span if at_end else 0.0).coords[0]
    b = line.interpolate(L if at_end else span).coords[0]
    d = (b[0] - a[0], b[1] - a[1])
    n = math.hypot(*d)
    return (d[0] / n, d[1] / n)


# --- lane graph ------------------------------------------------------------------------

@dataclass
class Edge:
    """A directed piece of the lane graph a car can be on."""
    id: int
    kind: str                      # lane | turn | turnaround | offmap
    points: list[Pt]
    speed_limit: float             # m/s
    road: int | None               # lanes: the road they belong to
    segment: int | None            # lanes: the road segment; its two lanes share it
    start_node: int
    end_node: int
    next: list[int] = field(default_factory=list)
    base: list[Pt] | None = None   # lanes: the line before the trims turns ask for (pull-back); turns join it (_turn)

    def __getstate__(self) -> dict:
        """The edge's state is its fields: the `line` cache is derived, so reading `line` or
        `length` (as traffic does) leaves a shared plan's edges pickling the same."""
        return {k: v for k, v in self.__dict__.items() if k != "_line"}

    @property
    def line(self) -> LineString:
        """The points as a LineString, built once per points list (rebuilt if it's replaced)."""
        cached = self.__dict__.get("_line")
        if cached is None or cached[0] is not self.points:
            cached = (self.points, LineString(self.points))
            self.__dict__["_line"] = cached
        return cached[1]

    @property
    def length(self) -> float:
        return self.line.length


@dataclass(frozen=True)
class ParkingSlot:
    id: int
    lot: int | None                # drive: the lot; kerb: None
    index: int                     # drive: 0 nearest the garage; kerb: k-th space along its road
    position: Pt                   # car centre
    heading: float                 # degrees; drive: nose towards the garage; kerb: with the traffic
    lane: int                      # the lane the drive meets / the lane beside the space
    lane_s: float                  # where on that lane
    kind: str = "drive"            # drive | kerb
    road: int | None = None        # kerb: the road
    length: float = CAR_LENGTH     # longest car that fits


@dataclass
class WalkEdge:
    id: int
    kind: str                      # verge | crossing | frontwalk
    points: list[Pt]
    lot: int | None = None         # frontwalk: whose door
    ends: tuple[int, int] = (-1, -1)   # walk-graph node ids

    @property
    def line(self) -> LineString:
        return LineString(self.points)


@dataclass(frozen=True)
class DroppedTurn:
    """A turn left out of the lane graph: no arc both fits the lanes and keeps every car class
    on the pavement. Cars route another way; the manifest lists these for sim users."""
    node: int
    from_lane: int
    to_lane: int
    reason: str


@dataclass
class Mobility:
    nodes: list[Node]
    edges: list[Edge]
    slots: list[ParkingSlot]
    walks: list[WalkEdge]
    walk_nodes: list[Pt]
    dropped_turns: list["DroppedTurn"] = field(default_factory=list)   # turns no car class can drive on the pavement

    def lanes(self) -> list[Edge]:
        return [e for e in self.edges if e.kind == "lane"]

    def walk_neighbours(self) -> dict[int, list[tuple[int, int]]]:
        """walk node → [(walk edge, other node)]"""
        out: dict[int, list[tuple[int, int]]] = {i: [] for i in range(len(self.walk_nodes))}
        for w in self.walks:
            a, b = w.ends
            out[a].append((w.id, b))
            out[b].append((w.id, a))
        return out


def build_mobility(net: StreetNetwork, lots: list[Lot], placements: list[Placement], houses: list[House],
                   yards: list, trees: list, params: LayoutParams) -> Mobility:
    g = road_graph(net)
    roads, lines, nodes, segments, width_at, arms = g.roads, g.lines, g.nodes, g.segments, g.width_at, g.arms

    # Kerbside parking: a seeded share of the streets wide enough for it park along one kerb
    # (side +1 = right of the road's drawn direction); their lanes move over to leave the strip.
    from .rng import stream
    parking_side: dict[int, int] = {}
    for rd in roads:
        if rd.width - KERB_STRIP < 2 * LANE_ROOM:
            continue
        r = stream(params.seed, f"mobility/kerb/{rd.id}")
        if r.random() < params.kerb_parking_share:
            parking_side[rd.id] = 1 if r.random() < 0.5 else -1


    def trim(node_id: int, sid: int, offset: float) -> float:
        """How far back from a junction a lane stops: past the crossing road's edge, and at a
        shallow junction (arms less than 90 degrees apart) far enough that the lane centre
        is JUNCTION_CLEAR outside the other arm's pavement: d >= (b + C + |o| cos t) / sin t."""
        n = nodes[node_id]
        if n.kind not in ("junction", "bend"):
            return 0.0
        d = width_at[node_id] / 2 + JUNCTION_CLEAR
        mine = next(u for s_, u, _ in arms[node_id] if s_ == sid)
        for s_, u, half in arms[node_id]:
            if s_ == sid:
                continue
            cos_t = mine[0] * u[0] + mine[1] * u[1]
            if cos_t <= 0.0:
                continue
            sin_t = max(math.sqrt(max(1.0 - cos_t * cos_t, 0.0)), 0.05)
            d = max(d, (half + JUNCTION_CLEAR + abs(offset) * cos_t) / sin_t)
        return d

    # Lanes: two per segment, trimmed back from junctions and bulbs. Built twice: the turns
    # through each junction then say how much further back a lane must stop so every turn
    # fits an arc of at least TURN_RADIUS (`extra`, metres at a lane's start or end).
    r_t = TURNAROUND * net.bulb_radius

    # Each lane's line and its trims at junctions and bulbs, once; build_lanes adds the trims
    # the turns ask for.
    bases = []
    for sid, rd, piece, a, b in segments:
        for fwd in (True, False):
            side = parking_side.get(rd.id)
            off = lane_offset(rd.width, side == (1 if fwd else -1), side is not None)
            at_edge = "edge" in (nodes[a].kind, nodes[b].kind)
            # A lane leaving the map ends on the map edge, where the off-map turnaround and the
            # ring's road extension start: offset from the centreline run past the edge, then cut
            # there (offset from the end itself, it ran past the edge on one side of a slanted exit).
            run = LineString(run_past_edge(net, list(piece.coords), abs(off))) if at_edge else piece
            base = run if fwd else LineString(list(run.coords)[::-1])
            lane = within_map(net, offset_right(base, off)) if at_edge else offset_right(base, off)
            start, end = (a, b) if fwd else (b, a)
            s0, s1 = trim(start, sid, off), trim(end, sid, off)
            if nodes[start].kind == "bulb":
                s0 = _bulb_tangent(lane, _bulb_centre(net, nodes[start].position), r_t, at_end=False)
            if nodes[end].kind == "bulb":
                s1 = _bulb_tangent(lane, _bulb_centre(net, nodes[end].position), r_t, at_end=True)
            bases.append((sid, rd, lane, start, end, s0, s1))

    # Compound junctions: a segment whose lanes can't clear the junctions at both its ends
    # (keeping MIN_LANE) is inside one junction, e.g. offset T junctions a few metres apart.
    # It gets no lanes; its end nodes are grouped, and turns join the lanes entering the
    # group to those leaving it, straight across (turn_pairs).
    group = list(range(len(nodes)))

    def root(i: int) -> int:
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i
    inside: set[int] = set()
    for sid, rd, lane, start, end, s0, s1 in bases:
        if lane.length - s0 - s1 < MIN_LANE:
            for k in (start, end):
                if nodes[k].kind not in ("junction", "bend"):
                    raise ValueError(f"road {rd.id}: its segment from node {start} {nodes[start].position} to "
                                     f"node {end} {nodes[end].position} is {lane.length:.1f} m, too short for a lane "
                                     f"after its {nodes[k].kind} end ({s0 + s1:.1f} m of trims)")
            inside.add(sid)
            group[root(start)] = root(end)
    bases = [b for b in bases if b[0] not in inside]
    # How far a lane's cars may sit towards the road centre and keep the whole fleet in their
    # half of the travel width (a turn may land there and settle back: _turn).
    half_body = _fleet_envelope()[2]
    slack = [max(0.0, (rd.width - (KERB_STRIP if parking_side.get(rd.id) is not None else 0.0)) / 4 - half_body)
             for _, rd, *_ in bases]

    def build_lanes(extra: dict[tuple[int, bool], float]) -> list[Edge]:
        out: list[Edge] = []
        for sid, rd, lane, start, end, s0, s1 in bases:
            m0, m1 = extra.get((len(out), False), 0.0), extra.get((len(out), True), 0.0)
            whole = substring(lane, s0, lane.length - s1)     # before the turns' trims
            if lane.length - s0 - s1 - m0 - m1 >= MIN_LANE:   # room for the turns' arcs (else they're dropped)
                s0, s1 = s0 + m0, s1 + m1
            lane = substring(lane, s0, lane.length - s1)
            out.append(Edge(len(out), "lane", [(round(x, 3), round(y, 3)) for x, y in lane.coords],
                            SPEED_LIMIT[rd.cls], rd.id, sid, start, end,
                            base=[(round(x, 3), round(y, 3)) for x, y in whole.coords]))
        return out

    def turn_pairs(lanes_: list[Edge]):
        ins_: dict[int, list[Edge]] = {}
        outs_: dict[int, list[Edge]] = {}
        for e in lanes_:
            ins_.setdefault(root(e.end_node), []).append(e)
            outs_.setdefault(root(e.start_node), []).append(e)
        for n in nodes:
            if n.kind not in ("junction", "bend") or root(n.id) != n.id:
                continue                              # one pass per (compound) junction
            for i in ins_.get(n.id, []):
                for o in outs_.get(n.id, []):
                    if o.segment == i.segment and len(outs_[n.id]) > 1:
                        continue                      # no U-turns at junctions
                    if abs(_turn_angle(_dir(i.line, True), _dir(o.line, False))) > math.radians(MAX_TURN):
                        continue                      # too sharp to drive in one sweep
                    yield n, i, o

    extra: dict[tuple[int, bool], float] = {}
    edges: list[Edge] = build_lanes(extra)
    # Turn radii: every turn starts at TURN_RADIUS and the lanes are pulled back until those
    # arcs fit; then, on those settled lanes, a turn whose arc would swing a body over the kerb
    # gets the tightest wider radius that doesn't (_pick_radius) and the lanes are pulled back
    # again for it. Choosing on settled lanes keeps one turn's trim from upsetting another's
    # choice. The turns themselves are built below, in the room this leaves (_pick_turn).
    on_road = Pavement(road_surface(net).buffer(PAVEMENT_TOL))
    body = _fleet_envelope()
    choice: dict[tuple[int, int], tuple[float, float]] = {}   # (radius, landing) per turn grown past its start

    dead: set[tuple[int, int]] = set()            # turns a lane can't make room for: no connector
    why: dict[tuple[int, int], str] = {}          # why each dropped turn was dropped (DroppedTurn.reason)

    def pull_back(edges):
        while True:   # until the arcs fit, or the lanes stop changing
            want = {}
            for _, i, o in turn_pairs(edges):
                if (i.id, o.id) not in dead:
                    r, land = choice.get((i.id, o.id), (TURN_RADIUS, 0.0))
                    _, more_in, more_out, _ = _turn(i, o, r, land)
                    want[(i.id, o.id)] = (more_in, more_out)
            length = {e.id: e.length for e in edges}
            while True:   # a lane that can't take its turns' trims at both ends (keeping a metre)
                          # drops the turns asking it for more: lanes only shrink, so they stay dropped
                more: dict[tuple[int, bool], float] = {}
                for (a, b), (more_in, more_out) in want.items():
                    more[(a, True)] = max(more.get((a, True), 0.0), more_in)
                    more[(b, False)] = max(more.get((b, False), 0.0), more_out)
                short = {e for e in length if more.get((e, True), 0.0) + more.get((e, False), 0.0) > length[e] - MIN_LANE}
                drop = {(a, b) for (a, b), (mi, mo_) in want.items()
                        if (a in short and mi > FIT_TOL) or (b in short and mo_ > FIT_TOL)}
                if not drop:
                    break
                dead.update(drop)
                for k in drop:
                    why.setdefault(k, f"the lanes either side can't be pulled back far enough for its arc "
                                      f"while each keeps {MIN_LANE} m")
                for k in drop:
                    del want[k]
            more = {k: v + FIT_TOL / 2 for k, v in more.items() if v > FIT_TOL}
            if not more:
                return edges
            for k, v in more.items():
                extra[k] = extra.get(k, 0.0) + v
            before = [e.points for e in edges]
            edges = build_lanes(extra)
            if [e.points for e in edges] == before:
                return edges

    edges = pull_back(edges)
    while True:   # pulling lanes back moves where arcs sit (and, on a curving road, which way a
                  # trimmed lane starts: a turn can get sharper and sweep further), so choose again
                  # until nothing changes. This ends: each turn's choice only moves on in _tries
                  # order, wider radii need ever more lane, and lanes only shrink, so every turn
                  # reaches a fit or runs out of room (then it is dropped).
        changed = False
        for n, i, o in turn_pairs(edges):
            if (i.id, o.id) in dead:
                continue
            r0, land0 = choice.get((i.id, o.id), (TURN_RADIUS, 0.0))
            pts, more_in, more_out, _ = _turn(i, o, r0, land0)
            if more_in > FIT_TOL or more_out > FIT_TOL or len(pts) <= 2:
                continue                              # not settled for r0 yet, or an S-bend (keeps r0)
            excess = _added_overhang(pts, i, o, on_road, body)
            if excess <= FIT_TOL:
                continue
            got = _pick_radius(i, o, on_road, body, slack[o.id], r0, land0)
            if got is None:   # no arc both fits the lanes and keeps every car class on the pavement
                dead.add((i.id, o.id))
                why[(i.id, o.id)] = (f"sweeps {excess:.2f} m over the kerb at radius {r0:.1f} m (landing {land0:.2f} m); "
                                     f"no wider arc or landing within the lane's {max(slack[o.id], 0.0):.2f} m fits "
                                     f"while each lane keeps {MIN_LANE} m")
                changed = True
                continue
            if got != (r0, land0):
                choice[(i.id, o.id)] = got
                changed = True
        if not changed:
            break
        edges = pull_back(edges)

    lanes = list(edges)
    ins: dict[int, list[Edge]] = {}
    outs: dict[int, list[Edge]] = {}
    for e in lanes:
        ins.setdefault(e.end_node, []).append(e)
        outs.setdefault(e.start_node, []).append(e)

    def add(kind, pts, limit, start, end, frm: Edge, to: Edge | None):
        e = Edge(len(edges), kind, [(round(x, 3), round(y, 3)) for x, y in pts], limit, None, None, start, end)
        edges.append(e)
        frm.next.append(e.id)
        if to is not None:
            e.next.append(to.id)
        return e

    # A turn is in the graph only if every car class can drive it on the pavement (_pick_turn).
    # Turns between junctions too close for their arcs get no connector; check_mobility still
    # requires the graph to connect.
    ends = road_ends(net, (net.width / 2, net.depth / 2))
    dropped: list[DroppedTurn] = []
    for n, i, o in turn_pairs(lanes):
        pts = None if (i.id, o.id) in dead else \
            _pick_turn(i, o, on_road, body, slack[o.id], *choice.get((i.id, o.id), (TURN_RADIUS, 0.0)))
        if pts is not None:
            add("turn", pts, min(i.speed_limit, o.speed_limit), n.id, n.id, i, o)
        else:
            dropped.append(DroppedTurn(n.id, i.id, o.id, why.get((i.id, o.id), "no arc fits the room the lanes leave")))
    for n in nodes:
        if n.kind == "bulb":
            c = _bulb_centre(net, n.position)
            for i in ins.get(n.id, []):
                for o in outs.get(n.id, []):
                    add("turnaround", _lollipop(c, r_t, i.points[-1], _dir(i.line, True), o.points[0], _dir(o.line, False)),
                        i.speed_limit, n.id, n.id, i, o)
        elif n.kind == "edge":
            end, u = min(((e_, u_) for _, _, e_, u_, _ in ends), key=lambda eu: math.dist(eu[0], n.position))
            if math.dist(end, n.position) > ON_LINE:
                raise ValueError(f"map-edge node {n.id} has no road extension")
            c = turning_circle(end, u, net)
            for i in ins.get(n.id, []):
                for o in outs.get(n.id, []):
                    if o.segment == i.segment:
                        d_i, d_o = _dir(i.line, True), _dir(o.line, False)
                        t_in = _straight_tangent(i.points[-1], d_i, d_i, c, r_t)
                        t_out = _straight_tangent(o.points[0], (-d_o[0], -d_o[1]), d_o, c, r_t)   # back along the entry lane's line
                        pts = [i.points[-1]] + _lollipop(c, r_t, t_in, d_i, t_out, d_o) + [o.points[0]]
                        add("offmap", pts, i.speed_limit, n.id, n.id, i, o)

    # No silent dead ends: a lane every turn out of (or into) was dropped is an error naming
    # the junction, not a lane trimmed to nothing that check_mobility reports later.
    fed = {n for e in edges for n in e.next}
    for e in lanes:
        for missing, node in (("out of", e.end_node), ("into", e.start_node)):
            if (not e.next if missing == "out of" else e.id not in fed):
                k = nodes[node]
                gone = sorted((a, b) for a, b in dead if e.id in (a, b))
                raise ValueError(f"{k.kind} node {k.id} at {k.position}: no turn {missing} lane {e.id} "
                                 f"(road {e.road}) stays on the pavement for every car class; "
                                 f"turns dropped there: {gone or 'none (no turn possible)'}")

    slots = _parking_slots(lots, placements, houses, lanes)
    slots += _kerb_slots(net, segments, nodes, width_at, parking_side, placements, lanes, params, len(slots))
    walks, walk_nodes = _walk_graph(net, placements, houses, yards, standing(houses, yards, trees), nodes, segments,
                                    width_at, params)
    return Mobility(nodes, edges, slots, walks, walk_nodes, dropped)


def lane_offset(width: float, strip_right: bool = False, parking: bool = False) -> float:
    """Lane centre, metres right of the road centre (in the lane's direction). Without parking it's
    LANE_OFFSET of the width: the middle of the right half. A road with a parking strip along one
    kerb has width - KERB_STRIP left for traffic; each lane takes the middle of its half of that."""
    if not parking:
        return LANE_OFFSET * width
    travel = width - KERB_STRIP
    return width / 2 - (KERB_STRIP if strip_right else 0.0) - travel / 4


def _kerb_slots(net, segments, nodes, width_at, parking_side, placements, lanes, params, first_id) -> list[ParkingSlot]:
    """Parallel-parking spaces along the parking kerb of each segment, facing with the traffic on
    that side, clear of junction approaches, bulbs, the map edge and driveway mouths."""
    drives = [LineString(pl.drive_line).buffer(params.drive_width / 2 + KERB_DRIVE)
              for pl in placements if pl.drive_line and len(pl.drive_line) >= 2]
    lane_of = {(e.segment, e.start_node): e for e in lanes}
    fits = road_surface(net).buffer(KERB_FIT)           # a straight space beside a curved kerb bulges by L^2 / 8R
    out: list[ParkingSlot] = []
    count: dict[int, int] = {}
    for sid, rd, piece, a, b in segments:
        side = parking_side.get(rd.id)
        if side is None:
            continue
        base = piece if side == 1 else LineString(list(piece.coords)[::-1])
        start, end = (a, b) if side == 1 else (b, a)
        lane = lane_of.get((sid, start))
        if lane is None:
            continue
        kerb = offset_right(base, rd.width / 2 - KERB_GAP - CAR_WIDTH / 2)
        def clear(node_id):
            n = nodes[node_id]
            if n.kind == "junction":
                return width_at[node_id] / 2 + params.verge + JUNCTION_CLEAR + 2 * CROSSWALK_HALF + KERB_JUNCTION
            if n.kind in ("bulb", "edge"):
                return (net.bulb_radius if n.kind == "bulb" else 0.0) + KERB_END
            return 0.0
        s0, s1 = clear(start), kerb.length - clear(end)
        k = 0
        s = s0 + KERB_SPACE / 2
        while s + KERB_SPACE / 2 <= s1:
            x, y, h = pose_on(kerb, s)
            car = car_footprint((x, y), h, KERB_SPACE - 2 * KERB_GAP, CAR_WIDTH)
            if fits.contains(car) and not any(car.intersects(d) for d in drives):
                i = count.get(rd.id, 0)
                count[rd.id] = i + 1
                out.append(ParkingSlot(first_id + len(out), None, i, (round(x, 3), round(y, 3)), round(h, 3),
                                       lane.id, round(lane.line.project(Point(x, y)), 3), "kerb", rd.id,
                                       KERB_SPACE - 2 * KERB_GAP))
            s += KERB_SPACE
            k += 1
    return out


CROSSWALK_HALF = 1.5       # metres: half a marked crosswalk's width


def _bulb_centre(net: StreetNetwork, near: Pt) -> Pt:
    return min(net.bulbs, key=lambda b: math.dist(b, near))


def _turn_angle(t0: Pt, t1: Pt) -> float:
    """Signed heading change from direction t0 to t1, radians (left positive)."""
    return math.atan2(t0[0] * t1[1] - t0[1] * t1[0], t0[0] * t1[0] + t0[1] * t1[1])


def _arc_points(c: Pt, r: float, a0: float, sweep: float) -> list[Pt]:
    n = max(4, math.ceil(r * abs(sweep) / ARC_STEP))
    return [(c[0] + r * math.cos(a0 + sweep * k / n), c[1] + r * math.sin(a0 + sweep * k / n)) for k in range(n + 1)]


def _lane_overhang(i: "Edge", o: "Edge", on_road: "Pavement", body) -> float:
    """How far the body overhangs the road driving the last and first body-lengths of the
    lanes either side of a turn (a curving lane swings the nose too)."""
    return max(on_road.lane_end_overhang(i, True, body), on_road.lane_end_overhang(o, False, body))


def _added_overhang(pts: list[Pt], i: "Edge", o: "Edge", on_road: "Pavement", body) -> float:
    """How much further a turn's swept body overhangs the road than driving the lanes either
    side does (0 if no further)."""
    return max(0.0, on_road.overhang(body_outline(pts, body)) - _lane_overhang(i, o, on_road, body))


def _adds_no_overhang(pts: list[Pt], i: "Edge", o: "Edge", on_road: "Pavement", body) -> bool:
    """A turn is judged on what it adds: its swept body overhangs the road no further than
    driving the lanes either side does."""
    return _added_overhang(pts, i, o, on_road, body) <= FIT_TOL


def _arc_fits(p0: Pt, t0: Pt, p3: Pt, t3: Pt, r: float) -> tuple[bool, float, float]:
    """Is the join a true arc (not an S-bend), and how much further back would each line have to
    stop for an arc of radius r: _fillet's test without drawing it."""
    theta = _turn_angle(t0, t3)
    det = t0[0] * t3[1] - t0[1] * t3[0]
    if abs(theta) < math.radians(STRAIGHT_TURN) or abs(det) < 1e-9:
        return False, 0.0, 0.0
    d = (p3[0] - p0[0], p3[1] - p0[1])
    a = (d[0] * t3[1] - d[1] * t3[0]) / det
    b = (t0[0] * d[1] - t0[1] * d[0]) / det
    if a <= 0 or b <= 0:
        return False, 0.0, 0.0
    need = r * math.tan(abs(theta) / 2)
    return True, max(0.0, need - a), max(0.0, need - b)


def _curved_trim(e: "Edge", at_end: bool) -> tuple[LineString, float] | None:
    """The lane's base line and how much the turns' trims took off this end, if that piece curves
    away from the lane's end direction (a straight extension of the trimmed lane would leave the
    road); None if nothing was trimmed or the trimmed piece is straight."""
    if not e.base:
        return None
    b = LineString(e.base)
    p = e.points[-1] if at_end else e.points[0]
    t = _dir(e.line, at_end)
    m = b.length - b.project(Point(p)) if at_end else b.project(Point(p))
    if m <= FIT_TOL:
        return None
    piece = substring(b, b.length - m, b.length) if at_end else substring(b, 0.0, m)
    if max(abs((x - p[0]) * t[1] - (y - p[1]) * t[0]) for x, y in piece.coords) <= FIT_TOL:
        return None
    return b, m


def _turn(i: "Edge", o: "Edge", r: float, land: float = 0.0) -> tuple[list[Pt], float, float, bool]:
    """The turn from lane i to lane o on an arc of radius r (_turn_between), from i's end to o's
    start. Where the turns' trims cut a lane back along a curve, its straight extension would
    leave the road, so the arc joins the lane's base line instead, at the point nearest the
    junction where it fits (JOIN_STEP apart), and the turn follows the base from there to the
    trimmed lane end: the road's own curve, not a chord across its inside kerb."""
    p0, t0, p3, t3 = i.points[-1], _dir(i.line, True), o.points[0], _dir(o.line, False)
    head: list[Pt] = []
    tail: list[Pt] = []

    def fits(a0, ta, a3, tb, in_cap, out_cap):
        """The turn as it will be built (landing and all) needs no more room than the caps."""
        if not _arc_fits(a0, ta, a3, tb, r)[0]:
            return False
        _, more_in, more_out, landed = _turn_between(a0, ta, a3, tb, r, land)
        return (landed or land <= 0.0) and more_in <= in_cap + FIT_TOL and more_out <= out_cap + FIT_TOL

    def pose(b, at):
        x, y, hd = pose_on(b, at)
        return (x, y), (math.cos(math.radians(hd)), math.sin(math.radians(hd)))

    curved = _curved_trim(o, at_end=False)
    if curved:
        b, m = curved
        in_now = _turn_between(p0, t0, p3, t3, r, land)[1]
        for k in range(math.ceil(m / JOIN_STEP)):              # from the junction out to the trimmed start
            q, tq = pose(b, k * JOIN_STEP)
            if fits(p0, t0, q, tq, in_now, 0.0):
                tail, p3, t3 = list(substring(b, k * JOIN_STEP, m).coords), q, tq
                break
    curved = _curved_trim(i, at_end=True)
    if curved:
        b, m = curved
        out_now = _turn_between(p0, t0, p3, t3, r, land)[2]
        for k in range(math.ceil(m / JOIN_STEP)):              # from the junction back to the trimmed end
            q, tq = pose(b, b.length - k * JOIN_STEP)
            if fits(q, tq, p3, t3, 0.0, out_now):
                head, p0, t0 = list(substring(b, b.length - m, b.length - k * JOIN_STEP).coords), q, tq
                break
    pts, more_in, more_out, landed = _turn_between(p0, t0, p3, t3, r, land)
    if head:
        pts = head[:-1] + pts
    if tail:
        pts = pts + tail[1:]
    return pts, more_in, more_out, landed


def _turn_between(p0: Pt, t0: Pt, p3: Pt, t3: Pt, r: float, land: float = 0.0) -> tuple[list[Pt], float, float, bool]:
    """The turn from p0 heading t0 to p3 heading t3 on an arc of radius r (_fillet). With land > 0
    the arc ends that far towards the road centre from the out line, inside its own lane, and
    an S of SETTLE_RADIUS takes the car back onto it: drivers turning into a narrow street land
    where the far kerb leaves room and drift over. The last value says whether it landed so
    (an S-bend join, or lines meeting behind the ends, can't: those are drawn plainly)."""
    plain = _fillet(p0, t0, p3, t3, r)
    if land <= 0.0:
        return (*plain, False)
    settle = math.sqrt(land * (4 * SETTLE_RADIUS - land)) + FIT_TOL   # an S of two arcs, plus a sliver of straight
    q = (p3[0] - settle * t3[0] - land * t3[1], p3[1] - settle * t3[1] + land * t3[0])   # left of travel: the centre side
    theta = _turn_angle(t0, t3)
    det = t0[0] * t3[1] - t0[1] * t3[0]
    if abs(theta) < math.radians(STRAIGHT_TURN) or abs(det) < 1e-9:
        return (*plain, False)
    d = (q[0] - p0[0], q[1] - p0[1])
    if (d[0] * t3[1] - d[1] * t3[0]) / det <= 0 or (t0[0] * d[1] - t0[1] * d[0]) / det <= 0:
        return (*plain, False)
    pts, more_in, more_out = _fillet(p0, t0, q, t3, r)
    s_pts, _, _ = _dubins(q, t3, p3, t3, SETTLE_RADIUS)
    if len(s_pts) <= 2:
        return (*plain, False)
    if math.dist(pts[-1], q) > FIT_TOL:
        pts = pts + [q]
    return pts + s_pts[1:], more_in, more_out, True


def _pick_turn(i: "Edge", o: "Edge", on_road: "Pavement", body, slack: float,
               r: float = TURN_RADIUS, land: float = 0.0) -> list[Pt] | None:
    """The turn from lane i to lane o: the tightest arc, from r up in TURN_RADIUS_STEP
    steps within the room the lanes leave, that adds no overhang (on the outside of a bend the
    tightest arc hugs the outer kerb corner and the nose swings over it; drivers go wider, or
    land nearer the road centre). Each radius tries landing on o's line, then up to `slack`
    towards the centre in LAND_STEPs. None if nothing fits."""
    for r_, land_ in _tries(r, land, slack):
        pts, more_in, more_out, landed = _turn(i, o, r_, land_)
        if land_ > 0.0 and not landed:
            continue
        if more_in > FIT_TOL or more_out > FIT_TOL:
            if land_ == 0.0 or land_ == land:
                return None                          # no room for this arc or any wider one
            continue
        if _adds_no_overhang(pts, i, o, on_road, body):
            return pts
    return None


def _tries(r: float, land: float, slack: float):
    """(radius, landing) in the order turns try them: from (r, land), each radius from the lane
    line out to slack, then the next wider radius. Endless: callers stop when the lanes have no
    room left."""
    first = True
    while True:
        lands = [land] if first else [0.0]
        while lands[-1] + LAND_STEP <= slack + 1e-9:
            lands.append(lands[-1] + LAND_STEP)
        for d in lands:
            yield r, d
        first = False
        r *= TURN_RADIUS_STEP


def _pick_radius(i: "Edge", o: "Edge", on_road: "Pavement", body, slack: float,
                 r: float = TURN_RADIUS, land: float = 0.0) -> tuple[float, float] | None:
    """The first (radius, landing) in _tries order at which the turn from lane i to lane o adds
    no overhang, if the lanes can be pulled back far enough for it (each keeps at least a
    metre); None if none can. S-bends keep r."""
    for r_, land_ in _tries(r, land, slack):
        pts, more_in, more_out, landed = _turn(i, o, r_, land_)
        if land_ > 0.0 and not landed:
            continue
        if more_in > i.length - MIN_LANE or more_out > o.length - MIN_LANE:
            if land_ == 0.0:
                return None                          # a wider arc needs more room still
            continue
        if len(pts) <= 2 or _adds_no_overhang(pts, i, o, on_road, body):
            return r_, land_
    return None


def _fillet(p0: Pt, t0: Pt, p3: Pt, t3: Pt, r_min: float) -> tuple[list[Pt], float, float]:
    """A turn from p0 heading t0 to p3 heading t3: straight on, a circular arc of radius r_min
    tangent to both lane lines, straight on. The arc starts as late as it can: a wider one
    would cut in towards the inside kerb corner. The second and third values say how much
    further back each lane must stop for the arc to fit (0 when it does). Near-straight runs
    on (or lane lines meeting behind the lane ends) are an S-curve."""
    theta = _turn_angle(t0, t3)
    d = (p3[0] - p0[0], p3[1] - p0[1])
    det = t0[0] * t3[1] - t0[1] * t3[0]
    if abs(theta) < math.radians(STRAIGHT_TURN) or abs(det) < 1e-9:
        return _dubins(p0, t0, p3, t3, r_min)
    a = (d[0] * t3[1] - d[1] * t3[0]) / det          # p0 + a t0 = p3 - b t3: where the lane lines meet
    b = (t0[0] * d[1] - t0[1] * d[0]) / det
    half = math.tan(abs(theta) / 2)
    need = r_min * half                               # tangent length of the tightest allowed arc
    more_in, more_out = max(0.0, need - a), max(0.0, need - b)
    if a <= 0 or b <= 0:                              # lane lines meet behind the ends: an S-bend
        return _dubins(p0, t0, p3, t3, r_min)
    t, r = need, r_min                               # the arc is fixed by the lane lines and r alone
    p1 = (p0[0] + (a - t) * t0[0], p0[1] + (a - t) * t0[1])
    side = 1.0 if theta > 0 else -1.0                 # centre left of travel for a left turn
    c = (p1[0] - side * t0[1] * r, p1[1] + side * t0[0] * r)
    arc = _arc_points(c, r, math.atan2(p1[1] - c[1], p1[0] - c[0]), theta)
    pts = ([p0] if a - t > FIT_TOL else []) + arc + ([p3] if b - t > FIT_TOL else [])
    return pts, more_in, more_out                    # more > 0: the arc starts behind a lane end


def _dubins(p0: Pt, t0: Pt, p3: Pt, t3: Pt, r: float) -> tuple[list[Pt], float, float]:
    """The shortest car path from p0 heading t0 to p3 heading t3 made of an arc of radius r, a
    straight and an arc of radius r (Dubins' CSC paths): the bicycle model at that turning
    radius. Used where a fillet can't be (near-straight joins, S-bends). If the shortest one
    turns more than half a circle beyond the heading change, the lanes are too close to join
    without looping: the second and third values say how far each should stop further back
    (an S of two r-arcs needs sqrt(h (4r - h)) along its axis for a sideways step h)."""
    left = lambda d: (-d[1], d[0])
    h0, h3 = math.atan2(t0[1], t0[0]), math.atan2(t3[1], t3[0])
    best = None
    for s1 in (1.0, -1.0):                            # +1 turns left, -1 right
        for s2 in (1.0, -1.0):
            c1 = (p0[0] + s1 * r * left(t0)[0], p0[1] + s1 * r * left(t0)[1])
            c2 = (p3[0] + s2 * r * left(t3)[0], p3[1] + s2 * r * left(t3)[1])
            D = (c2[0] - c1[0], c2[1] - c1[1])
            dl = math.hypot(*D)
            if s1 == s2:
                if dl < 1e-9:
                    continue
                m, h = dl, math.atan2(D[1], D[0])
            else:
                if dl < 2 * r:
                    continue
                m = math.sqrt(dl * dl - 4 * r * r)
                h = math.atan2(D[1], D[0]) - math.atan2(-2 * s1 * r, m)
            sw1 = s1 * ((s1 * (h - h0)) % (2 * math.pi))
            sw2 = s2 * ((s2 * (h3 - h)) % (2 * math.pi))
            total = r * (abs(sw1) + abs(sw2)) + m
            if best is None or total < best[0]:
                best = (total, s1, s2, c1, c2, sw1, sw2, h)
    theta = abs(_turn_angle(t0, t3))
    if best is None or abs(best[5]) + abs(best[6]) > theta + math.pi:
        u = (t0[0] + t3[0], t0[1] + t3[1])
        k = math.hypot(*u) or 1.0
        u = (u[0] / k, u[1] / k)
        d = (p3[0] - p0[0], p3[1] - p0[1])
        side = min(abs(u[0] * d[1] - u[1] * d[0]), 2 * r)
        short = math.sqrt(side * (4 * r - side)) - (u[0] * d[0] + u[1] * d[1])
        more = max(short, 2 * FIT_TOL) / 2
        return [p0, p3], more, more
    _, s1, s2, c1, c2, sw1, sw2, h = best
    a1 = math.atan2(p0[1] - c1[1], p0[0] - c1[0])
    arc1 = _arc_points(c1, r, a1, sw1) if abs(sw1) > 1e-9 else [p0]
    a2 = h - s2 * math.pi / 2                          # where the straight meets the second circle
    arc2 = _arc_points(c2, r, a2, sw2) if abs(sw2) > 1e-9 else [p3]
    return arc1 + arc2, 0.0, 0.0


def _right(d: Pt) -> Pt:
    return (d[1], -d[0])


def _fillet_gap(p: Pt, d: Pt, c: Pt, r_t: float) -> float:
    """How far a TURNAROUND fillet started at p (heading d, turning right) is from touching the
    circle of radius r_t round c from outside: 0 where the lane should hand over to it."""
    n = _right(d)
    return math.dist((p[0] + TURN_RADIUS * n[0], p[1] + TURN_RADIUS * n[1]), c) - (r_t + TURN_RADIUS)


def _bulb_tangent(lane: LineString, c: Pt, r_t: float, at_end: bool) -> float:
    """How much to cut off the lane's bulb end so it hands over to the turnaround's fillet
    exactly (tangent to the lane there, touching the turnaround circle): found along the lane
    itself, so a lane that curves into the bulb still meets its fillet without a step."""
    def gap(s):
        # The direction the trimmed lane will report at its cut (_dir: its end segment), which
        # is what _lollipop starts the fillet along.
        kept = substring(lane, 0.0, s) if at_end else substring(lane, s, lane.length)
        if kept.length < 1e-6:
            return math.inf                             # nothing kept: the far end, outside
        return _fillet_gap(lane.interpolate(s).coords[0], _dir(kept, at_end), c, r_t)   # right of travel either way
    L = lane.length
    s_far, s_near = (0.0, L) if at_end else (L, 0.0)    # far from the bulb (outside), at it (inside)
    if gap(s_far) < 0 or gap(s_near) > 0:
        return 0.0                                      # no hand-over on this lane: check_mobility reports the step
    for _ in range(50):
        mid = (s_far + s_near) / 2
        if gap(mid) > 0:
            s_far = mid
        else:
            s_near = mid
    s = (s_far + s_near) / 2
    return L - s if at_end else s


def _straight_tangent(p: Pt, m: Pt, d: Pt, c: Pt, r_t: float) -> Pt:
    """On the straight line from p along m towards the circle, for a lane travelled in
    direction d (its fillet turns right of d), where the TURNAROUND fillet hands over: the
    first t >= 0 with |p + t m + R right(d) - c| = r_t + R."""
    n = _right(d)
    f0 = (p[0] + TURN_RADIUS * n[0] - c[0], p[1] + TURN_RADIUS * n[1] - c[1])
    bq = 2 * (f0[0] * m[0] + f0[1] * m[1])
    cq = f0[0] ** 2 + f0[1] ** 2 - (r_t + TURN_RADIUS) ** 2
    t = (-bq - math.sqrt(max(bq * bq - 4 * cq, 0.0))) / 2
    return (p[0] + max(t, 0.0) * m[0], p[1] + max(t, 0.0) * m[1])


def _lollipop(c: Pt, r_t: float, p_in: Pt, d_in: Pt, p_out: Pt, d_out: Pt) -> list[Pt]:
    """A cul-de-sac turnaround from the in-lane's hand-over point p_in (heading d_in) to the
    out-lane's p_out (heading d_out): a right-hand fillet of TURN_RADIUS onto the circle of
    radius r_t round c, counter-clockwise round it, and a right-hand fillet back onto the
    other lane. Every piece is an arc of at least TURN_RADIUS (r_t must be too), tangent to
    the next: no corners to steer round. Each fillet's centre is TURN_RADIUS right of its lane."""
    ang = lambda p, q: math.atan2(q[1] - p[1], q[0] - p[0])

    def fillet_centre(p, d):
        n = _right(d)
        f = (p[0] + TURN_RADIUS * n[0], p[1] + TURN_RADIUS * n[1])
        k = math.dist(f, c)
        return f, (c[0] + r_t * (f[0] - c[0]) / k, c[1] + r_t * (f[1] - c[1]) / k)
    f1, k1 = fillet_centre(p_in, d_in)
    f2, k2 = fillet_centre(p_out, d_out)
    a1, a2 = ang(f1, p_in), ang(f1, k1)
    arc1 = _arc_points(f1, TURN_RADIUS, a1, -((a1 - a2) % (2 * math.pi)))
    b1, b2 = ang(c, k1), ang(c, k2)
    arc2 = _arc_points(c, r_t, b1, (b2 - b1) % (2 * math.pi))
    e1, e2 = ang(f2, k2), ang(f2, p_out)
    arc3 = _arc_points(f2, TURN_RADIUS, e1, -((e1 - e2) % (2 * math.pi)))
    return arc1 + arc2[1:] + arc3[1:]


def _fleet_envelope() -> tuple[float, float, float]:
    """(front, rear, half width) from the rear axle that contains every car class's body: the
    route is the rear axle's path and the axles sit wheelbase / 2 either side of the centre."""
    cs = CAR_CLASSES.values()
    return (max(c.wheelbase / 2 + c.length / 2 for c in cs), max(c.length / 2 - c.wheelbase / 2 for c in cs),
            max(c.width for c in cs) / 2)


BODY_STEP = 0.25           # metres between body poses along a path when checking its sweep
BODY_EDGE_STEP = 0.5       # metres between points along the body's outline at each pose
# A lane end's direction is its chord over DIR_SPAN metres. On the tightest lane radius
# measured (12.6 m, 9 plans) the chord is off the end tangent by 0.5 / (2 x 12.6) rad = 1.1
# degrees; millimetre rounding moves a 0.5 m chord by at most ~1.4 mm sideways = 0.16 degrees.
# The end segment alone, as before, can be 1 cm or less: the same rounding swings it by up to
# 8 degrees, and a real one swung by ~60 (mainline 5). Turns, turnarounds and their trims all
# use this one direction, so they meet each other exactly; the 1.1 degrees is a heading step
# at a lane end, inside what motion.PATH_SMOOTH (2.5 m) smooths. A line shorter than the span
# (the shortest lane measured is 1.04 m) uses its whole chord.
DIR_SPAN = 0.5


def body_outline(points: list[Pt], body: tuple[float, float, float]) -> np.ndarray:
    """Points on the outline of a car body (corners, and its sides every BODY_EDGE_STEP) at
    poses every BODY_STEP while its rear axle follows `points`, heading along the path:
    (n, 2). body = (front, rear, half width) from the rear axle."""
    line = LineString(points)
    front, rear, half = body
    xy = np.array(line.coords)
    seg = np.hypot(*np.diff(xy, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    s = np.linspace(0.0, cum[-1], max(2, math.ceil(cum[-1] / BODY_STEP) + 1))
    x, y = np.interp(s, cum, xy[:, 0]), np.interp(s, cum, xy[:, 1])
    k = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    keep = seg > 1e-9                                 # headings along non-degenerate segments
    ok = np.flatnonzero(keep)
    k = ok[np.clip(np.searchsorted(ok, k), 0, len(ok) - 1)]
    d = np.diff(xy, axis=0)[k] / seg[k][:, None]
    ux, uy = d[:, 0], d[:, 1]
    nl = max(2, math.ceil((front + rear) / BODY_EDGE_STEP) + 1)
    nw = max(2, math.ceil(2 * half / BODY_EDGE_STEP) + 1)
    along = np.linspace(-rear, front, nl)
    across = np.linspace(-half, half, nw)
    fx = np.concatenate([along, along, np.full(nw, front), np.full(nw, -rear)])
    fy = np.concatenate([np.full(nl, half), np.full(nl, -half), across, across])
    px = x[:, None] + fx[None, :] * ux[:, None] - fy[None, :] * uy[:, None]
    py = y[:, None] + fx[None, :] * uy[:, None] + fy[None, :] * ux[:, None]
    return np.stack([px.ravel(), py.ravel()], -1)


class Pavement:
    """A road area set up for many point queries: prepared for containment, and its outline
    split into segments in an STRtree for distances (distance to the whole polygon is slow)."""

    def __init__(self, area):
        self.area = area
        shapely.prepare(area)
        rings = shapely.get_rings(shapely.get_parts(area))
        segs = []
        for ring in rings:
            c = shapely.get_coordinates(ring)
            segs.append(shapely.linestrings(np.stack([c[:-1], c[1:]], 1)))
        self.edges = np.concatenate(segs)
        self.tree = shapely.STRtree(self.edges)
        self._lane_ends: dict = {}

    def lane_end_overhang(self, e: "Edge", at_end: bool, body) -> float:
        """overhang() of a body driving the last (at_end) or first body-length of lane e;
        remembered per lane end, as the turns at a junction share it."""
        key = (tuple(e.points), at_end)
        if key not in self._lane_ends:
            reach = body[0] + body[1]
            part = substring(e.line, max(e.length - reach, 0.0), e.length) if at_end else substring(e.line, 0.0, min(reach, e.length))
            self._lane_ends[key] = self.overhang(body_outline(list(part.coords), body))
        return self._lane_ends[key]

    def overhang(self, points: np.ndarray) -> float:
        """How far the furthest of `points` lies outside the area: 0 if none."""
        out = ~shapely.contains_xy(self.area, points[:, 0], points[:, 1])
        if not out.any():
            return 0.0
        _, d = self.tree.query_nearest(shapely.points(points[out]), return_distance=True, all_matches=False)
        return float(d.max())


def min_radius(points: list[Pt], chord: float = 2.0) -> float:
    """Tightest radius along a polyline: the circle through points about `chord` metres apart
    (long enough that coordinate rounding doesn't matter)."""
    pts = [points[0]]
    for p in points[1:]:
        if math.dist(p, pts[-1]) > 1e-6:
            pts.append(p)
    cum = [0.0]
    for p, q in zip(pts, pts[1:]):
        cum.append(cum[-1] + math.dist(p, q))
    line = LineString(pts)
    if cum[-1] < 2 * chord:
        return math.inf
    best = math.inf
    s = 0.0
    while s + 2 * chord <= cum[-1] + 1e-9:
        a, b, c = (line.interpolate(s + k * chord).coords[0] for k in range(3))
        ab, bc, ca = math.dist(a, b), math.dist(b, c), math.dist(c, a)
        area2 = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        if area2 > 1e-9:
            best = min(best, ab * bc * ca / (2 * area2))
        s += ARC_STEP
    return best


def _parking_slots(lots, placements, houses, lanes) -> list[ParkingSlot]:
    lot_poly = {l.id: Polygon(l.polygon) for l in lots}
    house_poly = {h.lot: built(h) for h in houses}
    lane_lines = [(e, e.line) for e in lanes]
    slots = []
    for pl in sorted(placements, key=lambda p: p.lot):
        if pl.lot not in house_poly or not pl.drive or len(pl.drive_line) < 2:
            continue
        line = LineString(pl.drive_line)
        g = line.length                                   # garage door at the end
        heading = round(pose_on(line, g)[2], 3)
        mouth = Point(pl.drive_line[0])
        lane, lane_line = min(lane_lines, key=lambda t: t[1].distance(mouth))
        allowed = Polygon(pl.drive).intersection(lot_poly[pl.lot]).buffer(0.3)
        def centre(front: float, length: float) -> Pt:
            """Where a space whose garage-side end is `front` along the drive is centred, as the
            slot stores it (to the millimetre): fits() tests exactly the car the slot will hold."""
            x, y, _ = pose_on(line, front - length / 2)
            return round(x, 3), round(y, 3)

        def fits(front: float, length: float) -> bool:
            if front - length < 0:
                return False
            car = car_footprint(centre(front, length), heading, length)
            return allowed.contains(car) and not car.intersects(house_poly[pl.lot])

        spaces = []                                   # (garage-side end, length)
        for k in range(SLOTS_MAX):
            front = g - SLOT_GAP - k * (DRIVE_BAY + SLOT_GAP)
            if not fits(front, DRIVE_BAY):
                break
            spaces.append((front, DRIVE_BAY))
        if spaces:                                    # the last space takes any room left, up to the longest car
            front, length = spaces[-1]
            longest = max(c.length for c in CAR_CLASSES.values())
            while length + EXTEND_STEP <= longest + 1e-9 and fits(front, length + EXTEND_STEP):
                length += EXTEND_STEP
            spaces[-1] = (front, round(length, 3))
        for k, (front, length) in enumerate(spaces):
            slots.append(ParkingSlot(len(slots), pl.lot, k, centre(front, length), heading,
                                     lane.id, round(lane_line.project(mouth), 3), length=length))
    return slots


def car_footprint(c: Pt, heading: float, length=CAR_LENGTH, width=CAR_WIDTH) -> Polygon:
    a = math.radians(heading)
    ux, uy, vx, vy = math.cos(a), math.sin(a), -math.sin(a), math.cos(a)
    hl, hw = length / 2, width / 2
    return Polygon([(c[0] + sx * hl * ux + sy * hw * vx, c[1] + sx * hl * uy + sy * hw * vy)
                    for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))])


# --- walk graph --------------------------------------------------------------------------

def drive_walk_offset(params) -> float:
    """How far from a drive's centreline a walker goes down it: PERSON_RADIUS inside its edge,
    which passes a car parked on the drive (centred on it) with room to spare when the drive is
    wide enough (tests/test_mobility: drive_walk_passes_a_parked_car)."""
    return params.drive_width / 2 - PERSON_RADIUS


def _front_walk(yard, pl, ring_all, params) -> LineString | None:
    """The way from the door to the verge walk line: the yard's walk, then (if it ends at the drive)
    down the drive to the road beside any car parked on it (drive_walk_offset from the centreline,
    on the side the walk arrives from), run on straight past its end; cut where it first meets
    the walk line. None if it never does."""
    pts = [tuple(q) for q in yard.walk_line]
    if yard.walk_end == "drive":
        drive = LineString(pl.drive_line)                 # road -> lot line -> garage door
        end = Point(pts[-1])
        s = drive.project(end)
        if s > 0:
            a, b = drive.interpolate(max(s - 0.5, 0.0)), drive.interpolate(min(s + 0.5, drive.length))
            c = drive.interpolate(s)
            left = (b.x - a.x) * (end.y - c.y) - (b.y - a.y) * (end.x - c.x) >= 0
            edge = offset_right(drive, drive_walk_offset(params) * (-1 if left else 1))   # same direction as drive
            pts += list(substring(edge, edge.project(end), 0).coords)    # back towards the road
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    n = math.hypot(x1 - x0, y1 - y0) or 1.0
    reach = 2 * params.verge                              # past the lot line, over the whole verge
    path = LineString(pts + [(x1 + (x1 - x0) / n * reach, y1 + (y1 - y0) / n * reach)])
    hit = path.intersection(ring_all)
    at = [path.project(g) for g in shapely.get_parts(hit) if g.geom_type == "Point"]
    return substring(path, 0, min(at)) if at else None


def standing(houses, yards, trees) -> list[tuple[str, object]]:
    """Everything on the map a walker keeps PERSON_RADIUS from, as (name, shapely geometry):
    each house's walls (an open porch is walked on, up to the door) and detached garage; every
    yard's walls, fences, hedges and props; and every tree's trunk, as a point (the plan has no
    trunk girth). Parked and moving cars are agents, checked as bodies."""
    out = [(f"house of lot {h.lot}", walled(h)) for h in houses]
    for y in yards:
        for sd in solids(y):
            if sd.outlines:
                out.append((f"{sd.label} {sd.name} of lot {y.lot}", shapely.union_all([Polygon(o) for o in sd.outlines])))
    out += [(f"{t.kind} tree at ({t.position[0]:.1f}, {t.position[1]:.1f})", Point(t.position)) for t in trees]
    return out


def _first_clear(line: LineString, solid, clear: float, step: float = 0.02) -> float | None:
    """Distance along `line` to its first point at least `clear` from `solid` (to `step`), or None."""
    d = np.arange(0.0, line.length, step)
    far = shapely.distance(shapely.line_interpolate_point(line, d), solid) >= clear
    return float(d[np.argmax(far)]) if far.any() else None


def _walk_graph(net, placements, houses, yards, obstacles, nodes, segments, width_at, params):
    pavement = road_surface(net)
    world = box(-net.width / 2, -net.depth / 2, net.width / 2, net.depth / 2)
    reach = pavement.buffer(params.verge - WALK_INSET, join_style="round")
    ring = reach.boundary.intersection(world.buffer(-WALK_INSET))
    ring = unary_union(ring)
    ring_lines = [ring] if ring.geom_type == "LineString" else list(getattr(ring, "geoms", []))
    ring_all = MultiLineString(ring_lines)
    links: list[tuple[str, list[Pt], int | None]] = []

    # Crossings: over each road arm next to a junction, just past the corner as real crosswalks
    # are; slid out along the arm (CROSS_SLIDE steps, at most to the middle of the piece) to the
    # first place its walkers clear everything standing in the verges (street trees, mailboxes).
    standing_tree = shapely.STRtree([g for _, g in obstacles]) if obstacles else None

    def crossing(piece, rd, s):
        x, y, h = pose_on(piece, s)
        nx, ny = -math.sin(math.radians(h)), math.cos(math.radians(h))
        span = rd.width / 2 + params.verge
        cross = LineString([(x - nx * span, y - ny * span), (x + nx * span, y + ny * span)])
        hits = cross.intersection(ring_all)
        pts = [hits] if hits.geom_type == "Point" else [g for g in getattr(hits, "geoms", []) if g.geom_type == "Point"]
        left = [p for p in pts if (p.x - x) * nx + (p.y - y) * ny > 0]
        right = [p for p in pts if (p.x - x) * nx + (p.y - y) * ny < 0]
        if not (left and right):
            return None
        pl_ = min(left, key=lambda p: p.distance(Point(x, y)))
        pr_ = min(right, key=lambda p: p.distance(Point(x, y)))
        return [(pr_.x, pr_.y), (pl_.x, pl_.y)]

    def clear(line) -> bool:
        if standing_tree is None:
            return True
        return len(standing_tree.query(LineString(line).buffer(WALK_CLEAR), predicate="intersects")) == 0

    for sid, rd, piece, a, b in segments:
        for node_id, at_end in ((a, False), (b, True)):
            n = nodes[node_id]
            if n.kind != "junction":
                continue
            d = width_at[node_id] / 2 + params.verge + JUNCTION_CLEAR
            if piece.length <= 2 * d:
                continue
            first, chosen = None, None
            for k in range(int((piece.length / 2 - d) / CROSS_SLIDE) + 1):
                off = d + k * CROSS_SLIDE
                line = crossing(piece, rd, piece.length - off if at_end else off)
                if line is None:
                    continue
                first = first or line
                if clear(line):
                    chosen = line
                    break
            if chosen or first:                      # nowhere clear: the corner's, and check_traffic says so
                links.append(("crossing", chosen or first, None))

    # Front walks: the yard's own walk (Yard.walk_line: door landing to the frontage or the drive;
    # walls, fences and hedges leave it an opening), on down the drive to the road where the walk
    # ends at the drive, then out to the verge walk line. A walk starts where it is first WALK_CLEAR
    # from the house's walls, so a walker turning round there (within WALK_CLEAR of that point)
    # keeps PERSON_RADIUS off them, however the walk leaves the door.
    yard_by_lot = {y.lot: y for y in yards}
    house_by_lot = {h.lot: h for h in houses}
    for pl in sorted(placements, key=lambda p: p.lot):
        y, h = yard_by_lot.get(pl.lot), house_by_lot.get(pl.lot)
        if y is None or h is None or len(y.walk_line) < 2:
            continue
        walk = _front_walk(y, pl, ring_all, params)
        if walk is None or walk.crosses(pavement):
            continue
        start = _first_clear(walk, walled(h), WALK_CLEAR)
        if start is None:
            continue
        links.append(("frontwalk", list(substring(walk, start, walk.length).coords), pl.lot))

    # Split the verge lines where links attach. Each link end is moved exactly onto its
    # split point, so a link and the verge pieces either side share that point.
    cut_points: dict[int, list[float]] = {i: [] for i in range(len(ring_lines))}
    exact_links = []
    for kind, pts, lot in links:
        pts = list(pts)
        for end in (0, -1):
            p = Point(pts[end])
            i = min(range(len(ring_lines)), key=lambda k: ring_lines[k].distance(p))
            if ring_lines[i].distance(p) < ON_LINE * 4:
                s_ = ring_lines[i].project(p)
                cut_points[i].append(s_)
                q = ring_lines[i].interpolate(s_)
                pts[end] = (q.x, q.y)
        exact_links.append((kind, pts, lot))
    walks: list[WalkEdge] = []
    for i, ln in enumerate(ring_lines):
        for piece in _split(ln, ln.is_ring, cut_points[i]):
            walks.append(WalkEdge(len(walks), "verge", [(round(x, 3), round(y, 3)) for x, y in piece.coords]))
    for kind, pts, lot in exact_links:
        walks.append(WalkEdge(len(walks), kind, [(round(x, 3), round(y, 3)) for x, y in pts], lot))
    walk_nodes: list[Pt] = []

    def wnode(p) -> int:
        for k, q in enumerate(walk_nodes):
            if math.dist(p, q) < WALK_NODE_TOL:
                return k
        walk_nodes.append(p)
        return len(walk_nodes) - 1
    for w in walks:
        w.ends = (wnode(w.points[0]), wnode(w.points[-1]))
    return walks, walk_nodes


# --- checks ------------------------------------------------------------------------------

def shortest(m: Mobility, frm: int, to: int) -> list[int] | None:
    """Shortest chain of edges from the end of edge `frm` to the start of edge `to` (exclusive)."""
    dist, prev = {frm: 0.0}, {}
    heap = [(0.0, frm)]
    while heap:
        d, e = heapq.heappop(heap)
        if e == to and e != frm:
            break
        if d > dist.get(e, math.inf):
            continue
        for n in m.edges[e].next:
            nd = d + m.edges[n].length
            if nd < dist.get(n, math.inf):
                dist[n], prev[n] = nd, e
                heapq.heappush(heap, (nd, n))
    if to not in prev:
        return None
    path, e = [], to
    while e != frm:
        path.append(e)
        e = prev[e]
    return path[::-1]


def check_mobility(net: StreetNetwork, lots: list[Lot], placements: list[Placement], houses: list[House],
                   m: Mobility, params: LayoutParams) -> list[str]:
    problems = []
    pavement = road_surface(net)
    on_road = pavement.buffer(0.05)
    lot_poly = {l.id: Polygon(l.polygon) for l in lots}
    house_poly = [built(h) for h in houses]
    houses_u = unary_union(house_poly)
    lines = {rd.id: _road_line(rd) for rd in net.roads}
    for e in m.edges:
        if len(e.points) < 2 or e.line.length < 0.5:
            problems.append(f"{e.kind} {e.id}: shorter than 0.5 m")
            continue
        if e.kind != "offmap" and not on_road.contains(e.line):     # offmap: checked on the surroundings' roads (traffic)
            problems.append(f"{e.kind} {e.id}: leaves the pavement")
        if e.kind == "lane":
            centre = lines[e.road]
            mid = e.line.interpolate(0.5, normalized=True)
            x, y, h = pose_on(e.line, e.line.length / 2)
            s = centre.project(mid)
            cx, cy, ch = pose_on(centre, s)
            side = (x - cx) * -math.sin(math.radians(ch)) + (y - cy) * math.cos(math.radians(ch))
            along = math.cos(math.radians(h - ch))
            if side * along > 0:                       # left of travel: wrong side of the road
                problems.append(f"lane {e.id} (road {e.road}): drives on the left")
        for n in e.next:
            gap = math.dist(e.points[-1], m.edges[n].points[0])
            if gap > ON_LINE:
                problems.append(f"{e.kind} {e.id} → {m.edges[n].kind} {n}: {gap:.2f} m gap")
        if not e.next:
            problems.append(f"{e.kind} {e.id}: dead end (no turn or turnaround)")
    # Lanes of different segments may only meet inside a junction (through a turn).
    from shapely.strtree import STRtree
    lane_list = [e for e in m.edges if e.kind == "lane"]
    tree = STRtree([e.line for e in lane_list])
    for i, a in enumerate(lane_list):
        for j in tree.query(a.line):
            b = lane_list[j]
            if j > i and b.segment != a.segment and a.line.crosses(b.line):
                problems.append(f"lanes {a.id} and {b.id} cross with no junction between them")
    # Strongly connected: every lane can reach every other.
    lanes = m.lanes()
    if lanes:
        reach = _reachable(m, lanes[0].id)
        back = _reachable(m, lanes[0].id, reverse=True)
        stuck = [e.id for e in lanes if e.id not in reach or e.id not in back]
        if stuck:
            problems.append(f"{len(stuck)} lanes can't reach or be reached from the rest, e.g. {stuck[:5]}")
    for s in m.slots:
        car = car_footprint(s.position, s.heading, s.length)
        if s.kind == "kerb":
            if not pavement.buffer(KERB_FIT).contains(car):
                problems.append(f"kerb space {s.id} (road {s.road}): off the pavement")
            if car.intersects(houses_u):
                problems.append(f"kerb space {s.id}: in a house")
            continue
        if not lot_poly[s.lot].buffer(0.3).contains(car):
            problems.append(f"parking slot {s.id} (lot {s.lot}): car sticks out of the lot")
        if car.intersects(houses_u):
            problems.append(f"parking slot {s.id} (lot {s.lot}): car runs into a house")
    for w in m.walks:
        ln = w.line
        if w.kind == "verge" and ln.intersects(pavement):
            problems.append(f"walk {w.id}: verge line on the road")
        if w.kind != "crossing" and ln.intersects(houses_u.buffer(-0.05)):   # a front walk touches the door
            problems.append(f"walk {w.id} ({w.kind}): through a house")
    for w in m.walks:
        for end, k in ((w.points[0], w.ends[0]), (w.points[-1], w.ends[1])):
            if math.dist(end, m.walk_nodes[k]) > WALK_NODE_TOL:
                problems.append(f"walk {w.id} ({w.kind}): end {math.dist(end, m.walk_nodes[k]):.2f} m from its node")
    nb = m.walk_neighbours()
    lonely = [k for k, v in nb.items() if not v]
    if lonely:
        problems.append(f"{len(lonely)} walk nodes with no edge")
    return problems


def _reachable(m: Mobility, start: int, reverse=False) -> set[int]:
    if reverse:
        prev: dict[int, list[int]] = {}
        for e in m.edges:
            for n in e.next:
                prev.setdefault(n, []).append(e.id)
        nxt = lambda e: prev.get(e, [])
    else:
        nxt = lambda e: m.edges[e].next
    seen, todo = {start}, [start]
    while todo:
        e = todo.pop()
        for n in nxt(e):
            if n not in seen:
                seen.add(n)
                todo.append(n)
    return seen
