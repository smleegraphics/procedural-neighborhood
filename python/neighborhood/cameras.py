"""Cameras v1: three security cameras per house, each aimed at what it guards (docs/PLAN.md §4.6).

Mounts (from the house's doors, as v0):
- FrontDoor: on the front wall beside the door. Guards the walk and the porch deck,
  else the front lawn's near half.
- Drive: at the garage corner of the front wall (on a detached garage, its front corner nearest
  the house). Guards the drive. A house with no garage or drive gets a SideYard camera instead,
  on its longest side wall, guarding the side yard.
- Back: on the rear wall beside the back door. Guards the patio, else the pool and its
  surround, else the back lawn's near half.

Aim: at the centre of the guarded area, pitched up only as far as it takes to keep the area's
far edge in frame. Mounted MOUNT_OUT off the wall at camera_height (under the eaves on low
houses). If the lens isn't clear there, or too much of the frame is blocked near it, the mount
is lowered (roof overhangs and lower garage or porch roofs come down past the eave line), then
turned towards the wall's normal (a camera yawed far along its wall sees that wall at the edge
of a wide frame): the first of these candidates with a clear lens and a clear near field is
used, beside the door on one side, then the other, then above it. If none has a clear near
field, the clear-lens candidate least blocked is kept, and `near_misses` reports it. Orientation follows USD: a camera looks down its -Z axis with +Y up. Lens: the
`camera_sensor` preset (sensors.py: a real imager and lens); the default is v1's 1/2.8"
sensor (5.6 × 3.15 mm) with the focal length that gives the `camera_fov` horizontal field.

Measured per camera, with rays against the solids around it (`Obstacles`: each house as built,
details included (posts, railings, gutters, downspouts, chimneys, trim), its facade kit items
(windows, doors, shutters, coach lights) as one box per kind of part, yard walls, fences and hedges
at their heights, and yard props (patio umbrella canopy, grill, furniture) as their yards boxes;
and trees as partly see-through occluders, crowns.py, v2):
- `clear`: how far the view is free in front of the lens (rays across the whole field of
  view), up to CLEAR_REACH. Below CLEAR_MIN fails: the lens is blocked by an eave, a post, a wall.
- `coverage`: the share of the guarded area seen. The area is sampled on a GRID; a sample
  counts if it is inside the frustum and its sight line hits no solid, weighted by the share
  of light the trees on that line let through (a trunk blocks it; a crown passes
  exp(-σ·L)). Below COVERAGE_MIN is reported (`coverage_misses`, the manifest's `covered`),
  not enforced. `tree_loss`: how much of that coverage the trees take away.
  The clear-lens test leaves trees out: leaves in front of a lens are see-through and move.
- `near_blocked`: the share of the frame with a solid nearer than NEAR_REACH (one ray per cell
  of the NEAR_RAYS grid; camera_nearfield.py measures with the same rays). The clear distance says how near the nearest solid is; this says how
  much of the view it takes: a coach lantern 0.51 m off passed CLEAR_MIN and filled a third of
  the frame (Dec 8). Over NEAR_BLOCK_MAX a mount is passed over (near_field.py has both limits,
  shared with the GPU session's depth check). Trees left out, as for the clear lens.

World here is Z-up (x east, y north, z up), as in the USD scene.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import Point, Polygon

from . import house_geometry as hg
from . import kit_pieces
from .crowns import Trees
from .house_details import built_shells
from .house_facades import kit_items
from .houses import PORCH_DECK, House, front_edge, house_walls, wall_boxes, walled
from .near_field import NEAR_BLOCK_MAX, NEAR_REACH
from .params import LayoutParams
from .placement import Placement
from .sensors import DEFAULT as DEFAULT_SENSOR, PINHOLE, in_image, sensor as sensor_preset, unproject
from .yards import Yard, solids

Vec = tuple[float, float, float]
MOUNT_OUT = 0.15               # metres off the wall
EAVE_CLEARANCE = 0.2           # mount at least this far under the eaves
DOOR_OFFSET = 1.0              # FrontDoor and Back cameras this far beside the door, along the wall
NAMES = ("FrontDoor", "Drive", "Back")
SIDE_YARD = "SideYard"         # replaces Drive on a house with no garage or drive

COVERAGE_MIN = 0.5             # share of the guarded area a camera must see (starting point, calibrated on 60 plans)
CLEAR_MIN = 0.5                # metres in front of the lens that must be free
CLEAR_REACH = 3.0              # metres: how far the clear-lens rays look (the reported distance is capped here)
CLEAR_RAYS = (9, 7)            # clear-lens rays across the frame, horizontally × vertically
NEAR_RAYS = (64, 36)           # near-field rays, one per cell of a 64 × 36 grid over the frame (Dec 28: 16 × 9 missed 17 of
                               # seed 7's 23 cameras over the limit; 64 × 36 is what the analysis measures)
NEAR_SUBSET = 4                # near_blocked casts every 4th ray each way first (1/16): a lower bound that can end the count
VIEW_TOL = 1e-6                # metres per metre: in_view keeps a triangle this close to a frame plane (the matrix is rounded to 1e-6)
GRID = 0.5                     # metres between coverage samples
SURFACE_TOL = 0.05             # metres: a hit this close to a sample is the surface the sample lies on
FRAME_MARGIN_DEG = 2.0         # the guarded area's far edge stays this far inside the top of the frame
FALLBACK_AIM = 6.0             # metres out from the wall, if a house has nothing to guard (never expected)
MOUNT_MIN = 2.1                # metres: lowest mount (door-head height, out of reach)
MOUNT_STEP = 0.1               # metres between the mount heights tried
TURNS = (0.0, 0.25, 0.5, 0.75, 1.0)   # heading tried: share of the way from the guarded area's centre to the wall's normal

# What each camera guards, in order of preference: zone names, or "near:<zone>" for the half of
# that zone nearer the camera's wall. The first that the yard has (with any area) is used.
GUARDS = {
    "FrontDoor": (("Walk", "Porch"), ("near:FrontLawn",)),
    "Drive": (("Drive",),),
    SIDE_YARD: (("SideYard",),),
    "Back": (("Patio",), ("PoolSurround", "Pool"), ("near:BackLawn",)),
}

GUARDED_ZONES = frozenset(z.removeprefix("near:") for options in GUARDS.values() for c in options for z in c)


@dataclass(frozen=True)
class Camera:
    lot: int
    name: str                  # FrontDoor, Drive (or SideYard), Back
    position: Vec
    target: Vec                # aim point, on the ground
    matrix: tuple[float, ...]  # row-major 4×4, USD convention (rows = X, Y, Z axes, translate)
    focal_length_mm: float
    aperture_mm: tuple[float, float]
    guards: tuple[str, ...]    # what it watches: zone names ("Porch" = the porch deck; "near:X" = X's near half)
    guarded_area: float        # m²
    coverage: float            # share of the guarded area it sees, 0..1
    clear: float               # metres free in front of the lens, capped at CLEAR_REACH
    sensor: str = DEFAULT_SENSOR   # sensors.SENSORS key: the imager and lens
    tree_loss: float = 0.0         # share of the guarded area hidden by trees alone (coverage without trees - coverage)
    near_blocked: float = 0.0      # share of the frame with a solid nearer than NEAR_REACH


def fov_deg(focal_length_mm: float, aperture_mm: float) -> float:
    return math.degrees(2 * math.atan(aperture_mm / 2 / focal_length_mm))


def look_at(position: Vec, target: Vec) -> tuple[float, ...]:
    """USD camera transform: -Z towards the target, +Y as close to world up as it can be."""
    f = _norm(tuple(t - p for t, p in zip(target, position)))
    right = _norm(_cross(f, (0.0, 0.0, 1.0)))
    up = _cross(right, f)
    z = tuple(-c for c in f)
    return (*right, 0.0, *up, 0.0, *z, 0.0, *position, 1.0)


# --- planning -----------------------------------------------------------------------------

def plan_cameras(placements: list[Placement], houses: list[House], yards: list[Yard], trees: list,
                 params: LayoutParams) -> list[Camera]:
    by_lot = {p.lot: p for p in placements}
    yard_of = {y.lot: y for y in yards}
    sensor = sensor_preset(params.camera_sensor)
    lens = sensor.focal_length(params.camera_fov)
    half_v = _half_vertical(sensor, lens, params.camera_fov)
    obstacles = Obstacles(houses, yards, params)
    occluders = Trees(trees)
    out = []
    for h in houses:
        pl, yard = by_lot[h.lot], yard_of.get(h.lot)
        zones = _zone_shapes(h, yard)
        top = round(min(params.camera_height, h.eave_height - EAVE_CLEARANCE), 4)
        for name, options in mount_options(h, pl, zones).items():
            guards, area = _guard(name, zones, *options[0])
            cam = None
            for (base, out_dir), turn, height in _candidates(options, top):
                pos = tuple(round(c, 4) for c in (base[0] + out_dir[0] * MOUNT_OUT, base[1] + out_dir[1] * MOUNT_OUT, height))
                tgt = _aim(pos, area, out_dir, half_v, turn)
                matrix = tuple(round(v, 6) for v in look_at(pos, tgt))
                c = Camera(h.lot, name, pos, tgt, matrix, lens, sensor.sensor_mm, guards,
                           round(sum(a.area for a, _ in area), 2), 0.0, 0.0, sensor.key)
                c = dataclasses.replace(c, clear=round(clear_distance(c, obstacles), 3))
                if c.clear < CLEAR_MIN:
                    cam = cam or c                   # nothing clear: keep the ideal mount, and the check says so
                    continue
                best = cam.near_blocked if cam is not None and cam.clear >= CLEAR_MIN else math.inf
                c = dataclasses.replace(c, near_blocked=round(near_blocked(c, obstacles, give_up_above=max(best, NEAR_BLOCK_MAX)), 4))
                if cam is None or cam.clear < CLEAR_MIN or c.near_blocked < cam.near_blocked:
                    cam = c                          # the clear mount least blocked near the lens so far
                if c.near_blocked <= NEAR_BLOCK_MAX:
                    break
            bare, through = visibility(cam, area, obstacles, occluders)
            out.append(dataclasses.replace(cam, coverage=round(through, 3), tree_loss=round(bare - through, 3)))
    return out


def _candidates(options: list, top: float) -> list[tuple[tuple, float, float]]:
    """Mounts to try, best first, as ((wall point, out direction), turn, height): at each wall
    point, straight at the guarded area from the top height down to MOUNT_MIN, then the same
    turned further towards the wall's normal."""
    n = max(0, math.floor((top - MOUNT_MIN) / MOUNT_STEP + 1e-9))
    heights = [round(top - i * MOUNT_STEP, 4) for i in range(n + 1)]
    return [(o, t, z) for o in options for t in TURNS for z in heights]


def mounts(h: House, pl: Placement, yard: Yard | None) -> dict[str, tuple[tuple[float, float], tuple[float, float]]]:
    """Each camera's preferred wall point and outward direction, in order: FrontDoor, Drive (or SideYard), Back."""
    return {name: options[0] for name, options in mount_options(h, pl, _zone_shapes(h, yard)).items()}


def mount_options(h: House, pl: Placement, zones: dict) -> dict[str, list[tuple[tuple[float, float], tuple[float, float]]]]:
    """Each camera's wall points and outward directions, best first: beside a door, either side
    of it (a Tudor's front gable or a wing can stand right next to the door)."""
    facing = (pl.facing[0], pl.facing[1])
    back = (-facing[0], -facing[1])
    p0, p1 = front_edge(pl)
    g = h.garage.door.center if h.garage else pl.drive_line[-1]
    if math.dist(p1, g) < math.dist(p0, g):
        p0, p1 = p1, p0                                  # p0 = garage end of the front wall
    along = _norm2((p1[0] - p0[0], p1[1] - p0[1]))     # from the garage end towards the door
    walls = walled(h)
    out = {"FrontDoor": [(b, facing) for b in _beside(h.front_door.center, along, facing, walls)]}
    if h.garage is not None and "Drive" in zones:
        out["Drive"] = [_drive_mount(h, p0, facing)]
    else:
        out[SIDE_YARD] = [_side_mount(h, pl, zones)]
    out["Back"] = [(b, back) for b in _beside(h.back_door.center, along, back, walls)]
    return out


def guarded_area(name: str, h: House, pl: Placement, yard: Yard | None) -> tuple[tuple[str, ...], list[tuple[Polygon, float]]]:
    """What camera `name` guards: the first of its GUARDS choices the lot has, as (the zones
    found, [(shape, ground height)]). A near half is measured out from the camera's preferred wall point."""
    zones = _zone_shapes(h, yard)
    return _guard(name, zones, *mount_options(h, pl, zones)[name][0])


def _guard(name: str, zones: dict, base, out_dir) -> tuple[tuple[str, ...], list[tuple[Polygon, float]]]:
    for choice in GUARDS[name]:
        found, area = [], []
        for z in choice:
            near = z.startswith("near:")
            key = z[5:] if near else z
            if key not in zones:
                continue
            shape, height = zones[key]
            if near:
                shape = _near_half(shape, base, out_dir)
            if shape.area > 0:
                found.append(z)
                area.append((shape, height))
        if area:
            return tuple(found), area
    return (), []


def _zone_shapes(h: House, yard: Yard | None) -> dict[str, tuple[Polygon, float]]:
    """The lot's zones as (shape, ground height): the yard's zones at z 0, plus the porch deck."""
    out = {}
    if yard is not None:
        for z in yard.zones:
            if z.name not in GUARDED_ZONES:
                continue
            shape = shapely.union_all([Polygon(p) for p in z.polygons])
            if not shape.is_empty:
                out[z.name] = (shape, 0.0)
    porch = [Polygon(p.footprint) for p in h.parts if p.kind == "porch"]
    if porch:
        out["Porch"] = (shapely.union_all(porch), PORCH_DECK)
    return out


def _near_half(shape, origin, direction):
    """The part of `shape` up to halfway from `origin`'s line out to its far edge, along `direction`."""
    d = direction
    s = [(x - origin[0]) * d[0] + (y - origin[1]) * d[1] for x, y in shapely.get_coordinates(shape)]
    half = max(s) / 2
    if half <= 0:
        return shape
    far = 1e4
    n = (-d[1], d[0])
    o = origin
    strip = Polygon([(o[0] - d[0] * far + n[0] * far, o[1] - d[1] * far + n[1] * far),
                     (o[0] - d[0] * far - n[0] * far, o[1] - d[1] * far - n[1] * far),
                     (o[0] + d[0] * half - n[0] * far, o[1] + d[1] * half - n[1] * far),
                     (o[0] + d[0] * half + n[0] * far, o[1] + d[1] * half + n[1] * far)])
    return shape.intersection(strip)


def _half_vertical(sensor, lens: float, fov_setting: float) -> float:
    """Radians from the view direction to the top edge of the frame, up the image's centre column."""
    if sensor.projection == PINHOLE:
        hfov = fov_setting if sensor.focal_length_mm is None else fov_deg(lens, sensor.sensor_mm[0])
        return math.atan(sensor.sensor_mm[1] / sensor.sensor_mm[0] * math.tan(math.radians(hfov) / 2))
    d = unproject(sensor, lens, np.array([[sensor.principal[0], 0.0]]))[0]
    return math.atan2(math.hypot(d[0], d[1]), -d[2])


def _aim(pos: Vec, area: list[tuple[Polygon, float]], out_dir, half_v: float, turn: float = 0.0) -> Vec:
    """The ground point the camera looks at: the guarded area's centre, unless the area's far
    edge would then leave the top of the frame; then the camera pitches up just enough.
    `turn` swings the heading that share of the way from the centre to the wall's normal.

    A point h below the camera and f ahead of it (horizontally, along the view's heading) sits
    atan2(h, f) below the horizon whatever its sideways offset, and the top of the frame is
    half the vertical field of view above the view direction: the camera's pitch may be at
    most min(atan2(h, f)) + half that field."""
    if not area:
        return (round(pos[0] + out_dir[0] * FALLBACK_AIM, 4), round(pos[1] + out_dir[1] * FALLBACK_AIM, 4), 0.0)
    c = shapely.union_all([s for s, _ in area]).centroid
    dx, dy = c.x - pos[0], c.y - pos[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-6:                                  # straight below: look out along the wall's normal
        dx, dy, dist = out_dir[0], out_dir[1], 1.0
    heading = _norm2(((1 - turn) * dx / dist + turn * out_dir[0], (1 - turn) * dy / dist + turn * out_dir[1]))
    pitch = min(math.atan2(pos[2], dist), math.pi / 2 - half_v)   # steeper, the frame's bottom looks back into the wall
    for shape, z in area:
        for x, y in shapely.get_coordinates(shape):
            f = (x - pos[0]) * heading[0] + (y - pos[1]) * heading[1]
            pitch = min(pitch, math.atan2(pos[2] - z, f) + half_v - math.radians(FRAME_MARGIN_DEG))
    reach = pos[2] / math.tan(pitch)
    return (round(pos[0] + heading[0] * reach, 4), round(pos[1] + heading[1] * reach, 4), 0.0)


def _drive_mount(h: House, house_corner, facing):
    """Where the Drive camera goes and which way it faces: the house's garage-end front corner,
    or, for a detached garage, the garage's front corner farther from the house, looking down the
    drive. From the nearer corner the house hid ~60% of a side drive (the sight line grazes its
    back corner); exposed when drives narrowed to 3.05 m (Dec 7: Drive misses 4 -> 14 on seed 7;
    on 12 plans the outer corner takes them 73 -> 7)."""
    g = h.garage
    if g.kind != "detached":
        return house_corner, facing
    front = sorted(g.footprint, key=lambda q: math.dist(q, g.door.center))[:2]   # the door wall's corners
    body = Polygon(h.footprint)
    return max(front, key=lambda q: body.distance(Point(q))), g.door.facing


def _side_mount(h: House, pl: Placement, zones: dict):
    """The SideYard camera: the middle of the longest wall on the side of the larger side yard
    (any side wall if the lot has no side yard), looking out from it."""
    walls = [w for w in house_walls(h, pl) if w.side in ("left", "right")]
    if "SideYard" in zones:
        towards = max(shapely.get_parts(zones["SideYard"][0]), key=lambda g: g.area).centroid
        side = min(walls, key=lambda w: Point(_mid(w.a, w.b)).distance(towards)).side
        walls = [w for w in walls if w.side == side]
    w = max(walls, key=lambda w: math.dist(w.a, w.b))
    d = _norm2((w.b[0] - w.a[0], w.b[1] - w.a[1]))
    return _mid(w.a, w.b), (d[1], -d[0])          # outward normal of a counter-clockwise ring


def _beside(door, along, out_dir, walls) -> list[tuple[float, float]]:
    """Mount points DOOR_OFFSET either side of the door, along the wall (the side towards the
    garage end first) where the wall carries on, then above the door (a door in a narrow
    alcove, between a garage and a front gable, has its side walls right beside the lens)."""
    out = [base for base in (_add(door, along, sign * DOOR_OFFSET) for sign in (1.0, -1.0))
           if not walls.contains(Point(_add(base, out_dir, MOUNT_OUT)))]
    return out + [door]


# --- measuring ----------------------------------------------------------------------------

class Obstacles:
    """Every solid a camera can't see through, as triangles grouped by lot: each house as built
    (walls extruded to their eaves, and every shell house_details.built_shells adds over them:
    roofs, gable ends, porch decks, posts and railings, detached garages, chimneys, gutters,
    downspouts, trim), each of its facade kit items (house_facades.kit_items: windows, shutters,
    doors, coach lights) as one box per kind of part (kit_triangles), the yard's boundaries (walls,
    fences, hedges) at their heights, and its props (umbrella canopy, grill, furniture: the yards
    boxes, which the fitted models stay within). Trees are separate (crowns.Trees): see-through."""

    def __init__(self, houses: list[House], yards: list[Yard], params: LayoutParams):
        tris: dict[int, list] = {}
        for h in houses:
            t = tris.setdefault(h.lot, [])
            for footprint, height, _, _ in wall_boxes(h):
                t += _triangles(hg.box(footprint, 0.0, height))
            for _, _, _, shell in built_shells(h, params.storey_height, params.seed):
                t += _triangles(shell)
            for item in kit_items(h, params.storey_height):
                t += kit_triangles(item)
        for y in yards:
            t = tris.setdefault(y.lot, [])
            for s in solids(y):
                for outline in s.outlines:
                    t += _prism(outline, s.base, s.base + s.height)
        self.lots = sorted(tris)
        self.tris = [np.array(tris[k], dtype=float).reshape(-1, 3, 3) for k in self.lots]
        self.lo = [a.min(axis=1) for a in self.tris]                 # each triangle's bounds (x, y, z)
        self.hi = [a.max(axis=1) for a in self.tris]
        self.boxes = np.array([[*lo.min(axis=0), *hi.max(axis=0)] if len(lo) else [np.inf] * 3 + [-np.inf] * 3
                               for lo, hi in zip(self.lo, self.hi)])

    def near(self, lo, hi) -> np.ndarray:
        """The triangles whose bounds overlap the box lo..hi (x, y, z): by lot, then one by one."""
        lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
        b = self.boxes
        keep = ((b[:, :3] <= hi) & (b[:, 3:] >= lo)).all(axis=1)
        picked = [self.tris[i][((self.lo[i] <= hi) & (self.hi[i] >= lo)).all(axis=1)] for i in np.flatnonzero(keep)]
        return np.concatenate(picked) if picked else np.zeros((0, 3, 3))


def samples(area: list[tuple[Polygon, float]]) -> np.ndarray:
    """Points on a world-aligned GRID (cell centres) inside the guarded area, at each piece's height."""
    out = []
    for shape, z in area:
        x0, y0, x1, y1 = shape.bounds
        xs = (np.arange(math.floor(x0 / GRID), math.ceil(x1 / GRID)) + 0.5) * GRID
        ys = (np.arange(math.floor(y0 / GRID), math.ceil(y1 / GRID)) + 0.5) * GRID
        gx, gy = (a.ravel() for a in np.meshgrid(xs, ys))
        inside = shapely.contains_xy(shape, gx, gy)
        out.append(np.column_stack([gx[inside], gy[inside], np.full(inside.sum(), z)]))
    return np.concatenate(out) if out else np.zeros((0, 3))


def in_frame(cam: Camera, pts: np.ndarray) -> np.ndarray:
    """Which points the camera's frustum holds (any distance in front of the lens)."""
    m = np.array(cam.matrix).reshape(4, 4)
    v = pts - m[3, :3]
    x, y, depth = v @ m[0, :3], v @ m[1, :3], -(v @ m[2, :3])
    s = sensor_preset(cam.sensor)
    if s.projection != PINHOLE:                                # through the lens model Isaac draws
        return in_image(s, cam.focal_length_mm, np.stack([x, y, -depth], axis=1))
    tan_h = cam.aperture_mm[0] / 2 / cam.focal_length_mm
    tan_v = cam.aperture_mm[1] / 2 / cam.focal_length_mm
    return (depth > 0) & (np.abs(x) <= depth * tan_h) & (np.abs(y) <= depth * tan_v)


def seen(cam: Camera, pts: np.ndarray, obstacles: Obstacles) -> np.ndarray:
    """Which points the camera sees: in frame, and nothing solid on the sight line."""
    ok = in_frame(cam, pts)
    if not ok.any():
        return ok
    o = np.array(cam.position)
    lo, hi = np.minimum(pts[ok].min(axis=0), o), np.maximum(pts[ok].max(axis=0), o)   # every sight line lies in this box
    d = pts[ok] - o
    t = first_hit(o, d, obstacles.near(lo, hi))
    stop = 1.0 - SURFACE_TOL / np.linalg.norm(d, axis=1)
    ok[np.flatnonzero(ok)] = t >= stop
    return ok


def visibility(cam: Camera, area: list[tuple[Polygon, float]], obstacles: Obstacles,
               trees: Trees | None = None) -> tuple[float, float]:
    """Share of the guarded area seen (samples in frame with no solid on the sight line), without
    trees and with each sample weighted by the light the trees on its sight line let through."""
    pts = samples(area)
    if not len(pts):
        return 0.0, 0.0
    vis = seen(cam, pts, obstacles)
    weight = vis.astype(float)
    if trees is not None and vis.any():
        weight[vis] = trees.transmittance(cam.position, pts[vis])
    return float(vis.mean()), float(weight.mean())


def coverage(cam: Camera, area: list[tuple[Polygon, float]], obstacles: Obstacles, trees: Trees | None = None) -> float:
    return visibility(cam, area, obstacles, trees)[1]


def kit_triangles(item) -> list:
    """A placed facade kit item (house_facades.KitItem) as triangles: one box per kind of part
    (kit_pieces.part_bounds), turned and placed as Copy to Points places the piece."""
    z = item.position[2]
    return [t for b in kit_pieces.part_bounds(item.piece)
            for t in _triangles(hg.box(kit_pieces.placed_corners(b, item.position, item.facing), z + b.z[0], z + b.z[1]))]


def frame_rays(cam: Camera, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Unit world directions through frame points (u, v), each -1..1 from the frame's left/bottom
    edge to its right/top edge (through the lens model's pixel grid for a fisheye)."""
    m = np.array(cam.matrix).reshape(4, 4)
    right, up, back = m[0, :3], m[1, :3], m[2, :3]
    s = sensor_preset(cam.sensor)
    if s.projection != PINHOLE:
        w, h = s.resolution_px
        local = unproject(s, cam.focal_length_mm, np.stack([(u + 1) / 2 * w, (1 - v) / 2 * h], axis=1))
        d = local[:, :1] * right + local[:, 1:2] * up + local[:, 2:3] * back
    else:
        tan_h = cam.aperture_mm[0] / 2 / cam.focal_length_mm
        tan_v = cam.aperture_mm[1] / 2 / cam.focal_length_mm
        d = -back + (u * tan_h)[:, None] * right + (v * tan_v)[:, None] * up
    return d / np.linalg.norm(d, axis=1)[:, None]


def clear_distance(cam: Camera, obstacles: Obstacles) -> float:
    """How far the view is free of solids, along rays spread across the frame (its edges
    included), up to CLEAR_REACH."""
    u, v = np.meshgrid(np.linspace(-1, 1, CLEAR_RAYS[0]), np.linspace(-1, 1, CLEAR_RAYS[1]))
    d = frame_rays(cam, u.ravel(), v.ravel()) * CLEAR_REACH
    o = np.array(cam.position)
    t = first_hit(o, d, in_view(cam, obstacles.near(o - CLEAR_REACH, o + CLEAR_REACH), CLEAR_REACH))
    return float(min(t.min(), 1.0) * CLEAR_REACH)


def near_grid(rays: tuple[int, int] = NEAR_RAYS) -> tuple[np.ndarray, np.ndarray]:
    """Frame points (u, v) at the centres of a rays[0] × rays[1] grid of equal cells: the
    near-field measure's rays (each one stands for 1 / (rays[0]·rays[1]) of the frame)."""
    nu, nv = rays
    u, v = np.meshgrid((np.arange(nu) + 0.5) / nu * 2 - 1, (np.arange(nv) + 0.5) / nv * 2 - 1)
    return u.ravel(), v.ravel()


def near_blocked(cam: Camera, obstacles: Obstacles, rays: tuple[int, int] = NEAR_RAYS,
                 give_up_above: float = math.inf) -> float:
    """Share of the frame where a solid is nearer than NEAR_REACH: one ray through the centre of
    each cell of a rays[0] × rays[1] grid over the frame. The clear-lens distance is the nearest
    solid anywhere in view; this is how much of the view it takes (a coach lantern 0.5 m off can
    pass CLEAR_MIN and still fill a third of the frame).

    give_up_above: the mount search only needs the share when it can still matter. Every
    NEAR_SUBSET-th ray in each direction is cast first; the blocked ones among them, as a share
    of all the rays, are a lower bound. If that already exceeds give_up_above, the lower bound is
    returned (the rest can only add to it), else the exact share. Compared rounded to 4 places, as
    plan_cameras stores and compares shares, so the search decides as it would on the exact share."""
    d = frame_rays(cam, *near_grid(rays)) * NEAR_REACH
    o = np.array(cam.position)
    tris = in_view(cam, obstacles.near(o - NEAR_REACH, o + NEAR_REACH), NEAR_REACH)
    first = np.zeros((rays[1], rays[0]), dtype=bool)               # near_grid's order: rows of v, then u
    first[::NEAR_SUBSET, ::NEAR_SUBSET] = True
    first = first.ravel()
    blocked = np.zeros(len(d), dtype=bool)
    blocked[first] = first_hit(o, d[first], tris) <= 1.0
    if round(blocked.sum() / len(d), 4) > give_up_above:         # rounded as the search compares
        return float(blocked.sum() / len(d))
    blocked[~first] = first_hit(o, d[~first], tris) <= 1.0
    return float(blocked.mean())


def in_view(cam: Camera, tris: np.ndarray, reach: float) -> np.ndarray:
    """The triangles a ray from the lens within `reach` can hit: drops each one wholly behind the
    lens, wholly beyond `reach` ahead, or wholly outside one side of the frame (a pinhole's
    frustum; a fisheye's rays can reach past the side planes, so a fisheye's are all kept).
    Exact: every ray's points lie inside all of these half-spaces, so no hit is lost."""
    if not len(tris) or sensor_preset(cam.sensor).projection != PINHOLE:
        return tris
    m = np.array(cam.matrix).reshape(4, 4)
    right, up, fwd = m[0, :3], m[1, :3], -m[2, :3]
    rel = tris - np.array(cam.position)                             # (T, 3 corners, 3)
    x, y, z = rel @ right, rel @ up, rel @ fwd
    tan_h = cam.aperture_mm[0] / 2 / cam.focal_length_mm
    tan_v = cam.aperture_mm[1] / 2 / cam.focal_length_mm
    tol = VIEW_TOL * (1 + np.abs(z))
    out = (z < -tol).all(axis=1) | (z > reach + tol).all(axis=1)    # behind the lens; ahead past reach (depth <= distance)
    out |= (x > z * tan_h + tol).all(axis=1) | (x < -z * tan_h - tol).all(axis=1)
    out |= (y > z * tan_v + tol).all(axis=1) | (y < -z * tan_v - tol).all(axis=1)
    return tris[~out]


def first_hit(origin: np.ndarray, dirs: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """For each ray origin + t·dir, the smallest t > 0 where it crosses a triangle (inf if none).
    Möller–Trumbore, all rays against all triangles at once."""
    if len(tris) == 0 or len(dirs) == 0:
        return np.full(len(dirs), np.inf)
    v0, e1, e2 = tris[:, 0], tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    s = origin - v0                                              # (T, 3)
    q = np.cross(s, e1)                                          # (T, 3)
    out = np.full(len(dirs), np.inf)
    step = max(1, 500_000 // len(tris))                          # rays per chunk: bounded memory
    for i in range(0, len(dirs), step):
        d = dirs[i:i + step]
        p = np.cross(d[:, None, :], e2[None, :, :])              # (R, T, 3)
        det = np.einsum("tk,rtk->rt", e1, p)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / det
            u = np.einsum("tk,rtk->rt", s, p) * inv
            v = (d @ q.T) * inv
            t = (e2 * q).sum(axis=1)[None, :] * inv
            hit = (np.abs(det) > 1e-12) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)   # NaN (det 0) compares False
        out[i:i + step] = np.where(hit, t, np.inf).min(axis=1)
    return out


def _triangles(shell) -> list:
    """A shell's (convex, planar) faces as a fan of triangles."""
    return [(f[0], f[i], f[i + 1]) for f in shell for i in range(1, len(f) - 1)]


def _prism(outline, z0: float, z1: float) -> list:
    """An outline (any simple polygon) raised from z0 to z1, as triangles: side quads and both caps."""
    out = []
    for (x0, y0), (x1, y1) in zip(outline, outline[1:] + outline[:1]):
        a, b, c, d = (x0, y0, z0), (x1, y1, z0), (x1, y1, z1), (x0, y0, z1)
        out += [(a, b, c), (a, c, d)]
    for tri in shapely.get_parts(shapely.constrained_delaunay_triangles(Polygon(outline))):
        p = shapely.get_coordinates(tri)[:3]
        out += [tuple((x, y, z) for x, y in p) for z in (z0, z1)]
    return out


# --- checks -------------------------------------------------------------------------------

def check_cameras(houses: list[House], cameras: list[Camera], params: LayoutParams) -> list[str]:
    problems = []
    sensor = sensor_preset(params.camera_sensor)
    by_lot: dict[int, list[Camera]] = {}
    for c in cameras:
        by_lot.setdefault(c.lot, []).append(c)
    for h in houses:
        cams = by_lot.get(h.lot, [])
        names = sorted(c.name for c in cams)
        if names not in (sorted(NAMES), sorted(("FrontDoor", SIDE_YARD, "Back"))):
            problems.append(f"house on lot {h.lot}: cameras {names}")
            continue
        fp = walled(h)          # under a porch roof is outside
        for c in cams:
            where = f"lot {h.lot} {c.name}"
            if fp.contains(Point(c.position[:2])):
                problems.append(f"{where}: camera inside the house")
            if not 0 < c.position[2] <= h.eave_height - EAVE_CLEARANCE + 1e-6:
                problems.append(f"{where}: mounted at {c.position[2]:.2f} m, eaves at {h.eave_height:.2f} m")
            m = c.matrix
            down_z = (-m[8], -m[9], -m[10])                        # the camera's view direction
            want = _norm(tuple(t - p for t, p in zip(c.target, c.position)))
            if sum(a * b for a, b in zip(down_z, want)) < 0.9999:
                problems.append(f"{where}: doesn't look at its target")
            if down_z[2] >= 0:
                problems.append(f"{where}: not tilted down")
            want_lens = (sensor.focal_length(params.camera_fov), sensor.sensor_mm)
            if c.sensor != sensor.key or (c.focal_length_mm, tuple(c.aperture_mm)) != want_lens:
                problems.append(f"{where}: lens {c.sensor} {c.focal_length_mm} mm on {c.aperture_mm}, "
                                f"setting {sensor.key} {want_lens[0]} mm on {want_lens[1]}")
            elif sensor.focal_length_mm is None and abs(fov_deg(c.focal_length_mm, c.aperture_mm[0]) - params.camera_fov) > 0.05:
                problems.append(f"{where}: field of view {fov_deg(c.focal_length_mm, c.aperture_mm[0]):.1f}°, setting {params.camera_fov}°")
            if not c.guards:
                problems.append(f"{where}: nothing to guard")
            if c.clear < CLEAR_MIN:
                problems.append(f"{where}: view blocked {c.clear:.2f} m from the lens (at least {CLEAR_MIN} m clear)")
    return problems


def coverage_misses(cameras: list[Camera]) -> list[str]:
    """Cameras that see less than COVERAGE_MIN of what they guard. Reported (the manifest's
    `covered`, the calibration script), not enforced: a fenced pool or a lawn wider than the
    frame is a real blind spot, not a broken scene."""
    return [f"lot {c.lot} {c.name}: sees {c.coverage:.0%} of its {'+'.join(c.guards)} (at least {COVERAGE_MIN:.0%})"
            for c in cameras if c.guards and c.coverage < COVERAGE_MIN]


def near_misses(cameras: list[Camera]) -> list[str]:
    """Cameras with more than NEAR_BLOCK_MAX of the frame blocked near the lens: every mount the
    search tried was. Seen (Dec 14, seeds 7 and 3): Back cameras with a patio umbrella's canopy
    within NEAR_REACH of the back door, and FrontDoor cameras whose house's own stone walls
    (the veneer stands proud of the wall) fill the frame's edge at every mount. Reported, not enforced, as coverage is: the least blocked clear mount is
    still a working camera."""
    return [f"lot {c.lot} {c.name}: {c.near_blocked:.0%} of the frame blocked within {NEAR_REACH} m "
            f"(at most {NEAR_BLOCK_MAX:.0%})" for c in cameras if c.near_blocked > NEAR_BLOCK_MAX]


def _mid(a, b):
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def _add(p, d, s):
    return (p[0] + d[0] * s, p[1] + d[1] * s)


def _norm2(v):
    n = math.hypot(*v)
    return (v[0] / n, v[1] / n)


def _norm(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
