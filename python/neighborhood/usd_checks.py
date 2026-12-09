"""Checks on a written scene, with plain USD (pxr): no Houdini needed.

    .venv/bin/python -m neighborhood.usd_checks out/demo

Returns a list of problems; empty means the scene passes. These are the "automated,
every run" checks from docs/PLAN.md §9 that apply so far.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import math

import numpy as np
import shapely
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, UsdSkel

from .plant_usd import GARDEN, WINDOW_BOX_LABEL
from shapely.geometry import Polygon, box

from .curbs import RUN_ZONES, SOLID_ZONES
from .ground import GAP_TOL
from .scene_assets import asset_problems, asset_ref
from .house_looks import house_look_problems
from .mtlx_looks import MTLX_BUDGET, mtlx_problems
from .lots import GRID
from .mesh_faces import face_problems
from .usd_looks import get_label, look_problems

from .scene import LAYERS, MANIFEST_FILE, MATTE, ROOT, SCENE_FILE, SURROUNDINGS, TREES
from .surroundings import FAR
from .usd_author import (HAZE_INPUT, CAR_PROTOTYPE, ISAAC_LIGHT_RULES, ISAAC_LIGHT_RULES_ATTR, ISAAC_RENDER_SETTINGS_KEY, PERSON_PROTOTYPE,
                         isaac_render_settings)

UP_DOT_MIN = 0.99   # a ground face counts as facing up if its unit normal has z >= this
WALL_DOT_MAX = 1e-3  # ... or stands as a wall (a verge piece's skirt) if |z| <= this; anything else faces down or tilts
# A face narrower than the plan's overlay grid (lots.GRID: every outline is snapped to it) has a
# direction set by that rounding, not by the shape: a smooth edge snapped to the grid steps 1 mm
# sideways, and splitting the face leaves a sliver as wide as the step's leftover (wooded_lanes
# drives: 0.04 mm wide, tilted 28 degrees). The face-up check skips those.
SLIVER_WIDTH = GRID
WELD = 1e-4         # metres: points closer than this are one point when checking a house is closed
HEIGHT_TOL = 0.05   # metres: house height in USD vs the manifest
HOUSE_PARTS = ("Walls", "Roof")
SUN_TOL_DEG = 0.1   # sun light direction in USD vs the manifest's azimuth and elevation
AREA_TOL = 0.05     # m²: zone area in USD vs the manifest (the manifest rounds to 0.01)
RUN_AREA_TOL = 0.001  # m² per metre of run: a mesh swept along a run chords its curves differently from the plan's band
CAM_POS_TOL = 1e-3  # metres: camera position in USD vs the manifest
CAM_AIM_TOL_DEG = 0.1
LENS_TOL = 1e-3     # millimetres
LIGHT_TOL = 0.01    # relative: light intensity in USD vs the manifest


def _world_points(points, xf) -> np.ndarray:
    """Every point through the 4×4 `xf` in one numpy op: (N, 3), as Gf.Matrix4d.Transform gives
    them one at a time (row vectors, homogeneous divide), and in the points' own precision:
    float32 for a mesh's point3f[] (Gf transforms a Vec3f in double, returns a Vec3f: bit-identical
    to it), float64 for doubles (within the last bit: the sums run in another order). One wrapper call per mesh instead of one per point: in Houdini's pxr each call
    costs ~10× the venv's, and these checks transform every point of the scene."""
    pts = np.asarray(points)
    if pts.size == 0:
        return np.zeros((0, 3), pts.dtype if pts.dtype.kind == "f" else np.float64)
    m = np.array(xf, dtype=np.float64)
    h = pts.astype(np.float64) @ m[:3] + m[3]
    return (h[:, :3] / h[:, 3:4]).astype(pts.dtype if pts.dtype == np.float32 else np.float64)


def _topology(mesh: UsdGeom.Mesh) -> tuple[list[int], list[int]]:
    """Face vertex counts and indices as Python lists, read in one go: indexing or slicing the USD
    arrays element by element in the loops below made each element a Python object (most of the
    checks' time on a full scene)."""
    return (np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], dtype=np.int64).tolist(),
            np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int64).tolist())


def _face_normals_z(mesh: UsdGeom.Mesh, xf) -> list[float]:
    """World-space unit-normal z of every face (Newell's method, honouring orientation)."""
    pts = _world_points(mesh.GetPointsAttr().Get(), xf).tolist()
    counts, idx = _topology(mesh)
    flip = -1.0 if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded else 1.0
    out, k = [], 0
    for n in counts:
        face = [pts[i] for i in idx[k:k + n]]
        k += n
        nx = ny = nz = 0.0
        for a, b in zip(face, face[1:] + face[:1]):
            nx += (a[1] - b[1]) * (a[2] + b[2])
            ny += (a[2] - b[2]) * (a[0] + b[0])
            nz += (a[0] - b[0]) * (a[1] + b[1])
        length = (nx * nx + ny * ny + nz * nz) ** 0.5
        out.append(flip * nz / length if length else 0.0)
    return out


def _face_widths(mesh: UsdGeom.Mesh, xf) -> list[float]:
    """World-space width of every face: across its narrowest way, the least over its edges of how
    far its farthest corner stands from that edge's line (a triangle's smallest height, a
    rectangle's short side; exact for convex faces, which the export writes)."""
    pts = np.asarray(_world_points(mesh.GetPointsAttr().Get(), xf), dtype=float)
    counts, idx = _topology(mesh)
    out, k = [], 0
    for n in counts:
        v = pts[list(idx[k:k + n])]
        k += n
        e = np.roll(v, -1, axis=0) - v
        lens = np.linalg.norm(e, axis=1)
        keep = lens > 0
        if n < 3 or not keep.any():
            out.append(0.0)
            continue
        unit = e[keep] / lens[keep][:, None]
        rel = v[None, :, :] - v[keep][:, None, :]                       # every corner from each edge's start
        out.append(float(np.linalg.norm(np.cross(rel, unit[:, None, :]), axis=2).max(axis=1).min()))
    return out


def _faces(mesh: UsdGeom.Mesh, xf) -> list[list[tuple[float, float, float]]]:
    """World-space faces, wound counter-clockwise seen from outside (right-handed)."""
    pts = [tuple(p) for p in _world_points(mesh.GetPointsAttr().Get(), xf).tolist()]
    counts, idx = _topology(mesh)
    left = mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded
    out, k = [], 0
    for n in counts:
        face = [pts[i] for i in idx[k:k + n]]
        k += n
        out.append(face[::-1] if left else face)
    return out


def _solid_problems(faces) -> list[str]:
    """Closed, outward-facing shells: every edge is matched by as many running the other way
    (one closed surface, or several, as a house's walls, gable ends and roof slabs are), and a
    positive enclosed volume."""
    key = lambda p: tuple(round(c / WELD) for c in p)
    edges: dict = {}
    volume = 0.0
    for face in faces:
        ks = [key(p) for p in face]
        for a, b in zip(ks, ks[1:] + ks[:1]):
            if a != b:
                edges[(a, b)] = edges.get((a, b), 0) + 1
        p0 = face[0]
        for p1, p2 in zip(face[1:], face[2:]):
            volume += (p0[0] * (p1[1] * p2[2] - p1[2] * p2[1]) - p0[1] * (p1[0] * p2[2] - p1[2] * p2[0])
                       + p0[2] * (p1[0] * p2[1] - p1[1] * p2[0])) / 6
    problems = []
    if any(edges.get((b, a), 0) != n for (a, b), n in edges.items()):
        problems.append("not closed")
    if volume <= 0:
        problems.append("inside out")
    return problems


def _house_problems(stage, xfc, house: dict) -> list[str]:
    path = house["prim"]
    prim = stage.GetPrimAtPath(path)
    if not prim:
        return [f"{path} missing"]
    faces = []
    for part in HOUSE_PARTS:
        child = stage.GetPrimAtPath(f"{path}/{part}")
        if not child or not child.IsA(UsdGeom.Mesh):
            return [f"{path}/{part} missing"]
        faces += _faces(UsdGeom.Mesh(child), xfc.GetLocalToWorldTransform(child))
    problems = [f"{path}: {p}" for p in _solid_problems(faces)]
    zs = [p[2] for f in faces for p in f]
    if abs(min(zs)) > HEIGHT_TOL or abs(max(zs) - house["height_m"]) > HEIGHT_TOL:
        problems.append(f"{path}: spans z {min(zs):.2f}..{max(zs):.2f}, manifest height {house['height_m']}")
    return problems


def _area(faces) -> float:
    """Plan area of flat, upward faces (shoelace on x, y)."""
    return sum(abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(f, f[1:] + f[:1]))) / 2 for f in faces)


def _ground_problems(stage, xfc, lot: dict) -> list[str]:
    """The lot's Ground holds exactly its manifest zones, each tagged with the lot and the
    manifest's area."""
    ground = stage.GetPrimAtPath(f"{lot['prim']}/Ground")
    if not ground:
        return [f"{lot['prim']}/Ground missing"]
    zones = lot["ground"]
    have = sorted(c.GetName() for c in ground.GetChildren())
    if have != sorted(zones):
        return [f"{lot['prim']}/Ground has {have}, manifest lists {sorted(zones)}"]
    problems = []
    for name, zone in zones.items():
        mesh = stage.GetPrimAtPath(zone["prim"])
        if not mesh.IsA(UsdGeom.Mesh):
            problems.append(f"{zone['prim']} isn't a mesh")
            continue
        lot_id = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("lot_id").Get()
        if lot_id is None or set(lot_id) != {lot["id"]}:
            problems.append(f"{zone['prim']}: primvar lot_id {lot_id}, manifest id {lot['id']}")
        area = _area(_faces(UsdGeom.Mesh(mesh), xfc.GetLocalToWorldTransform(mesh)))
        if abs(area - zone["area_m2"]) > AREA_TOL:
            problems.append(f"{zone['prim']}: area {area:.2f} m², manifest {zone['area_m2']}")
    return problems


def _mesh_polygons(mesh: UsdGeom.Mesh, xf, up_only: bool = False) -> list[Polygon]:
    """Each face as a 2D polygon (x, y) in world space; with up_only, only the faces facing up
    (a raised solid's top: its plan area)."""
    pts = _world_points(mesh.GetPointsAttr().Get(), xf).tolist()
    counts, idx = _topology(mesh)
    ups = _face_normals_z(mesh, xf) if up_only else None
    out, k = [], 0
    for i, n in enumerate(counts):
        if ups is None or ups[i] >= UP_DOT_MIN:
            out.append(Polygon([(pts[j][0], pts[j][1]) for j in idx[k:k + n]]).buffer(0))
        k += n
    return out


def _is_raised(prim) -> bool:
    """Solids standing on the ground rather than ground surfaces: swept curb and shoulder runs
    (curbs.SOLID_ZONES) and yard dressing (walls, fences, hedges, mailboxes). Checked as closed
    solids, measured by their footprint."""
    return prim.GetName() in SOLID_ZONES or "/Dressing/" in str(prim.GetPath())   # a run's pieces too (boundary_usd)


def _footprint(mesh: UsdGeom.Mesh, xf) -> float:
    """A solid's plan area: the union of its faces' projections. Any section shape (a battered
    face, a sloped shoulder top) projects to the ground it stands on; its tops alone miss the
    sloped and battered faces."""
    return shapely.union_all([p for p in _mesh_polygons(mesh, xf) if p.area > 0]).area


def _run_problems(stage, run, item: dict, checked: dict) -> list[str]:
    """A boundary run authored as an Xform (boundary_usd: a fence's posts and panels, a hedge's
    body, proxy, sprig segments and end caps). Every child carries the manifest label. Instances:
    a prototype with a Collider must be a closed solid with a mesh (checked once per prototype,
    via `checked`); one without (hedge sprigs, render purpose) must have a mesh. Child meshes with
    a collider are closed solids. At least one collider. The run spans the ground to its manifest
    height, measured on the default and proxy purposes (the clipped line, not stray sprigs)."""
    problems, path = [], item["prim"]
    kids = run.GetChildren()
    if not kids:
        return [f"{path}: an empty run"]
    collides = False
    for k in kids:
        if get_label(k) != [item["label"]]:
            problems.append(f"{k.GetPath()}: label {get_label(k)}, manifest {item['label']}")
        if k.IsA(UsdGeom.Mesh):
            if k.HasAPI(UsdPhysics.CollisionAPI):
                collides = True
                problems += [f"{k.GetPath()}: {p}" for p in _solid_problems(_faces(UsdGeom.Mesh(k), Gf.Matrix4d(1.0)))]
            continue
        if not k.IsInstance():
            problems.append(f"{k.GetPath()} isn't an instance")
            continue
        proto = k.GetPrototype().GetPath()
        if proto not in checked:
            geom, col = stage.GetPrimAtPath(f"{k.GetPath()}/Geom"), stage.GetPrimAtPath(f"{k.GetPath()}/Collider")
            bad = [] if geom and geom.IsA(UsdGeom.Mesh) else ["no Geom mesh"]
            has_col = bool(col and col.HasAPI(UsdPhysics.CollisionAPI))
            if not bad and has_col:
                bad = _solid_problems(_faces(UsdGeom.Mesh(geom), Gf.Matrix4d(1.0)))
            checked[proto] = (bad, has_col)
        bad, has_col = checked[proto]
        collides |= has_col
        problems += [f"{k.GetPath()} (its prototype): {p}" for p in bad]
    if not collides:
        problems.append(f"{path}: nothing in the run collides")
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy]) \
        .ComputeWorldBound(run).ComputeAlignedRange()
    lo, hi = box.GetMin()[2], box.GetMax()[2]
    if abs(lo - item.get("base_m", 0.0)) > HEIGHT_TOL or abs(hi - item["height_m"]) > HEIGHT_TOL:
        problems.append(f"{path}: spans z {lo:.2f}..{hi:.2f}, manifest {item.get('base_m', 0.0)}..{item['height_m']}")
    return problems


def _garden_problems(stage, lot: dict) -> list[str]:
    """The lot's Garden holds its manifest planting: one Plants instancer of exactly that many
    plants, one WindowBoxes mesh of that many planters (10 faces each, labelled WINDOW_BOX_LABEL), nothing
    when it has none."""
    g = lot.get("garden", {})
    prim = stage.GetPrimAtPath(f"{lot['prim']}/{GARDEN}")
    if not g:
        return [f"{prim.GetPath()} exists, manifest has no garden"] if prim else []
    want = sorted(n for n, k in (("Plants", g["plants"]), ("WindowBoxes", g["window_boxes"])) if k)
    have = sorted(c.GetName() for c in prim.GetChildren()) if prim else []
    if have != want:
        return [f"{lot['prim']}/{GARDEN} has {have}, manifest lists {want}"]
    out = []
    if g["plants"]:
        inst = UsdGeom.PointInstancer(prim.GetChild("Plants"))
        n = len(inst.GetProtoIndicesAttr().Get() or [])
        if n != g["plants"]:
            out.append(f"{inst.GetPath()}: {n} plants, manifest {g['plants']}")
    if g["window_boxes"]:
        m = UsdGeom.Mesh(prim.GetChild("WindowBoxes"))
        n = len(m.GetFaceVertexCountsAttr().Get() or [])
        if n != 10 * g["window_boxes"]:
            out.append(f"{m.GetPath()}: {n} faces, manifest {g['window_boxes']} boxes")
        if get_label(m.GetPrim()) != [WINDOW_BOX_LABEL]:
            out.append(f"{m.GetPath()}: label {get_label(m.GetPrim())}, want [{WINDOW_BOX_LABEL!r}]")
    return out


def _dressing_problems(stage, xfc, lot: dict, checked: dict | None = None) -> list[str]:
    """The lot's Dressing holds exactly its manifest items, each a closed solid standing on the
    ground (or from its manifest base, an umbrella canopy) to its manifest height."""
    want = lot.get("yard", {}).get("dressing", {})
    checked = {} if checked is None else checked    # run prototype -> (problems, collides), shared across lots
    prim = stage.GetPrimAtPath(f"{lot['prim']}/Dressing")
    have = sorted(c.GetName() for c in prim.GetChildren()) if prim else []
    if have != sorted(want):
        return [f"{lot['prim']}/Dressing has {have}, manifest lists {sorted(want)}"]
    problems = []
    for name, item in want.items():
        mesh = stage.GetPrimAtPath(item["prim"])
        if "model" in item:                      # a real prop model (prop_models)
            problems += _prop_model_problems(mesh, item)
            continue
        if mesh and mesh.IsA(UsdGeom.Xform):     # a fence or hedge run of instances (boundary_usd)
            problems += _run_problems(stage, mesh, item, checked)
            continue
        if not mesh.IsA(UsdGeom.Mesh):
            problems.append(f"{item['prim']} isn't a mesh")
            continue
        faces = _faces(UsdGeom.Mesh(mesh), xfc.GetLocalToWorldTransform(mesh))
        problems += [f"{item['prim']}: {p}" for p in _solid_problems(faces)]
        zs = [p[2] for f in faces for p in f]
        base = item.get("base_m", 0.0)   # an umbrella's canopy starts above the ground
        if abs(min(zs) - base) > HEIGHT_TOL or abs(max(zs) - item["height_m"]) > HEIGHT_TOL:
            problems.append(f"{item['prim']}: spans z {min(zs):.2f}..{max(zs):.2f}, "
                            f"manifest {base}..{item['height_m']}")
    return problems


def _prop_model_problems(prim, item: dict) -> list[str]:
    """A prop a real model replaces: an instanceable reference whose model loads, labelled on its
    root (12e(1)), its drawn geometry (not the guide collider) spanning the manifest's base..height."""
    path = item["prim"]
    if not prim.IsInstance():
        return [f"{path} isn't an instanceable reference"]
    if not any(p.IsA(UsdGeom.Mesh) for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())):
        return [f"{path}: model {item['model']} has no meshes (does its file load?)"]
    problems = []
    attr = prim.GetAttribute("semantics:labels:class")
    if not attr or list(attr.Get() or []) != [item["label"]]:
        problems.append(f"{path}: label {list(attr.Get() or []) if attr else []}, manifest {item['label']}")
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
                            useExtentsHint=False).ComputeWorldBound(prim).ComputeAlignedRange()
    lo, hi = box.GetMin()[2], box.GetMax()[2]
    if abs(lo - item.get("base_m", 0.0)) > HEIGHT_TOL or abs(hi - item["height_m"]) > HEIGHT_TOL:
        problems.append(f"{path}: spans z {lo:.2f}..{hi:.2f}, manifest {item.get('base_m', 0.0)}..{item['height_m']}")
    return problems


def _terrain_problems(stage, xfc, manifest: dict) -> list[str]:
    """Terrain pieces match the manifest, and ground (roads, lot zones, terrain) and houses cover the map."""
    problems = []
    terrain = manifest.get("terrain", {})
    root = stage.GetPrimAtPath(f"{ROOT}/Terrain")
    found = sorted(str(p.GetPath()) for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Mesh)) if root else []
    want = sorted(t["prim"] for t in terrain.values())
    if found != want:
        problems.append(f"Terrain meshes {len(found)}, manifest says {len(want)}: "
                        f"missing {sorted(set(want) - set(found))[:3]}, extra {sorted(set(found) - set(want))[:3]}")
    for name, t in terrain.items():
        prim = stage.GetPrimAtPath(t["prim"])
        if prim and prim.IsA(UsdGeom.Mesh):
            xf = xfc.GetLocalToWorldTransform(prim)
            area = _footprint(UsdGeom.Mesh(prim), xf) if _is_raised(prim) else \
                sum(p.area for p in _mesh_polygons(UsdGeom.Mesh(prim), xf, up_only=True))   # a ground piece's tops (not its skirts)
            if _is_raised(prim):
                problems += [f"{t['prim']}: {p}" for p in
                             _solid_problems(_faces(UsdGeom.Mesh(prim), xfc.GetLocalToWorldTransform(prim)))]
            tol = AREA_TOL
            if prim.GetName() in RUN_ZONES:                 # length ~ half the thin swept band's perimeter
                tol = max(tol, RUN_AREA_TOL * shapely.union_all(_mesh_polygons(UsdGeom.Mesh(prim), xf)).length / 2)
            if abs(area - t["area_m2"]) > tol:
                problems.append(f"{t['prim']}: {area:.2f} m², manifest says {t['area_m2']} (tolerance {tol:.2f})")
    if "map" in manifest:
        gap = ground_gap(stage, xfc, manifest)
        if gap > GAP_TOL:
            problems.append(f"{gap:.1f} m² of the map has no ground surface")
    return problems


def ground_cover_prims(stage, manifest: dict) -> list[str]:
    """The meshes that make the map's ground, named, not inferred: terrain pieces and each lot's
    ground zones (the manifest), lot roads (/World/Roads, less the markings painted on them),
    the surroundings' ground and road ends, and each house's roof (the house stands on the land
    its lot's zones leave out; walls are vertical and cover nothing from above). Whatever stands
    on the ground (fences, hedges, props, cars, people, trees) is not in it."""
    paths = [t["prim"] for t in manifest.get("terrain", {}).values()]
    for lot in manifest.get("lots", []):
        paths += [z["prim"] for z in lot.get("ground", {}).values()]
        if "prim" in lot.get("house", {}):     # a houseless lot has {no_house_reason} instead
            paths.append(f"{lot['house']['prim']}/Roof")
    roads = stage.GetPrimAtPath(f"{ROOT}/Roads")
    if roads:
        paths += [str(c.GetPath()) for c in roads.GetChildren() if c.IsA(UsdGeom.Mesh)]   # Markings is an Xform
    sur = manifest.get("surroundings", {})
    if sur:
        paths += [f"{sur['prim']}/Ground", *sur.get("roads", [])]
    return sorted(set(paths))


def ground_gap(stage, xfc, manifest: dict) -> float:
    """m² of the map no ground_cover_prims mesh covers, seen from above."""
    w, d = manifest["map"]["width_m"], manifest["map"]["depth_m"]
    ground = []
    for path in ground_cover_prims(stage, manifest):
        prim = stage.GetPrimAtPath(path)
        if prim and prim.IsA(UsdGeom.Mesh):
            ground += _mesh_polygons(UsdGeom.Mesh(prim), xfc.GetLocalToWorldTransform(prim))
    return box(-w / 2, -d / 2, w / 2, d / 2).difference(shapely.union_all(ground)).area


def _camera_problems(stage, xfc, lot: dict) -> list[str]:
    """The lot's Cameras are exactly the manifest's, each where the manifest says, looking
    (down its -Z, as USD cameras do) at its target, with the manifest's lens."""
    problems = []
    cams = lot.get("cameras", {})
    holder = stage.GetPrimAtPath(f"{lot['prim']}/Cameras")
    found = sorted(c.GetName() for c in holder.GetChildren()) if holder else []
    if found != sorted(cams):
        return [f"{lot['prim']}/Cameras has {found}, manifest says {sorted(cams)}"]
    if holder and not holder.IsA(UsdGeom.Xform):
        problems.append(f"{lot['prim']}/Cameras isn't an Xform")
    for name, c in cams.items():
        prim = stage.GetPrimAtPath(c["prim"])
        if not prim.IsA(UsdGeom.Camera):
            problems.append(f"{c['prim']} isn't a camera")
            continue
        m = xfc.GetLocalToWorldTransform(prim)
        pos = m.ExtractTranslation()
        if (pos - Gf.Vec3d(*c["position"])).GetLength() > CAM_POS_TOL:
            problems.append(f"{c['prim']} at {tuple(round(v, 3) for v in pos)}, manifest says {c['position']}")
        view = m.TransformDir(Gf.Vec3d(0, 0, -1)).GetNormalized()
        want = (Gf.Vec3d(*c["target"]) - pos).GetNormalized()
        err = math.degrees(math.acos(max(-1.0, min(1.0, Gf.Dot(view, want)))))
        if err > CAM_AIM_TOL_DEG:
            problems.append(f"{c['prim']} looks {err:.2f}° away from its target")
        cam = UsdGeom.Camera(prim)
        lens = (cam.GetFocalLengthAttr().Get(), cam.GetHorizontalApertureAttr().Get(), cam.GetVerticalApertureAttr().Get())
        want_lens = (c["focal_length_mm"], *c["aperture_mm"])
        if any(abs(a - b) > LENS_TOL for a, b in zip(lens, want_lens)):
            problems.append(f"{c['prim']} lens {lens}, manifest says {want_lens}")
    return problems


def _sky_texture_problems(sky: UsdLux.DomeLight, env: dict) -> list[str]:
    """The dome shows the manifest's sky image, as a lat-long, white (the image carries the
    colour), turned so its pole is the world's +Z (sky.py). That the file exists and sits in
    the scene folder is asset_problems' check."""
    path = sky.GetPath()
    want = env.get("sky_texture")
    tex = sky.GetTextureFileAttr().Get()
    if not want:
        return [f"{path} authors a texture file the manifest doesn't list"] if tex and tex.path else []
    problems = []
    if not tex or tex.path != asset_ref(want):
        problems.append(f"{path} texture {tex.path if tex else None!r}, manifest says {asset_ref(want)!r}")
    if sky.GetTextureFormatAttr().Get() != UsdLux.Tokens.latlong:
        problems.append(f"{path} texture format {sky.GetTextureFormatAttr().Get()!r}, want latlong")
    color = sky.GetColorAttr().Get()
    if color is not None and max(abs(c - 1.0) for c in color) > 1e-6:
        problems.append(f"{path} colour {tuple(color)} tints its image (want white)")
    up = UsdGeom.Xformable(sky.GetPrim()).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).TransformDir(Gf.Vec3d(0, 1, 0))
    if (up.GetNormalized() - Gf.Vec3d(0, 0, 1)).GetLength() > 1e-4:
        problems.append(f"{path} pole points {tuple(round(c, 3) for c in up)}, want +Z")
    return problems


def _environment_problems(stage, xfc, env: dict) -> list[str]:
    """A sky dome always; a sun light only above the horizon, shining away from the sun."""
    problems = []
    sky = stage.GetPrimAtPath(env["sky"])
    if not sky or not sky.IsA(UsdLux.DomeLight):
        problems.append(f"{env['sky']} isn't a dome light")
    else:
        problems += _intensity_problems(sky, env.get("sky_intensity_nits"), "nits")
        problems += _sky_texture_problems(UsdLux.DomeLight(sky), env)
    if "haze_color" in env:                      # environment.usda's over on surroundings' Hazed material
        prim = stage.GetPrimAtPath(env["haze_material"])
        got = UsdShade.Material(prim).GetInput(HAZE_INPUT).Get() if prim else None
        if got is None or max(abs(a - b) for a, b in zip(got, env["haze_color"])) > 1e-4:
            problems.append(f"{env['haze_material']} haze_color {None if got is None else tuple(got)}, "
                            f"manifest says {tuple(env['haze_color'])}")
    moon_path = env["sky"].rsplit("/", 1)[0] + "/Moon"       # the moon: only while it is up
    moon = stage.GetPrimAtPath(moon_path)
    if "moon" not in env:
        if moon:
            problems.append(f"{moon_path} exists but the moon is down")
    elif not moon or not moon.IsA(UsdLux.DistantLight):
        problems.append(f"{env['moon']} isn't a distant light")
    else:
        if not UsdLux.DistantLight(moon).GetNormalizeAttr().Get():
            problems.append(f"{env['moon']} has normalize off")
        problems += _intensity_problems(moon, env.get("moon_intensity_lux"), "lux")
    sun_path = env["sky"].rsplit("/", 1)[0] + "/Sun"
    sun = stage.GetPrimAtPath(sun_path)
    if "sun" not in env:
        if sun:
            problems.append(f"{sun_path} exists but the sun is below the horizon")
        return problems
    if not sun or not sun.IsA(UsdLux.DistantLight):
        return problems + [f"{env['sun']} isn't a distant light"]
    if not UsdLux.DistantLight(sun).GetNormalizeAttr().Get():
        problems.append(f"{env['sun']} has normalize off: renderers disagree on what its intensity means (environment.py)")
    problems += _intensity_problems(sun, env.get("sun_intensity_lux"), "lux")
    towards = xfc.GetLocalToWorldTransform(sun).TransformDir(Gf.Vec3d(0, 0, 1)).GetNormalized()
    az, el = math.radians(env["sun_azimuth_deg"]), math.radians(env["sun_elevation_deg"])
    want = Gf.Vec3d(math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), math.sin(el))
    err = math.degrees(math.acos(max(-1.0, min(1.0, Gf.Dot(towards, want)))))
    if err > SUN_TOL_DEG:
        problems.append(f"{env['sun']} shines {err:.2f}° off the manifest's sun position")
    angle = UsdLux.DistantLight(sun).GetAngleAttr().Get()
    if "sun_angle_deg" in env and (angle is None or abs(angle - env["sun_angle_deg"]) > 1e-3):
        problems.append(f"{env['sun']} angle {angle}, manifest says {env['sun_angle_deg']}")
    return problems


def _intensity_problems(prim, want, unit: str) -> list[str]:
    """The light's intensity (times 2^exposure) matches the manifest's real-world level."""
    if want is None:
        return []
    light = UsdLux.LightAPI(prim)
    got = (light.GetIntensityAttr().Get() or 0.0) * 2 ** (light.GetExposureAttr().Get() or 0.0)
    if abs(got - want) > LIGHT_TOL * max(abs(want), 1e-9):
        return [f"{prim.GetPath()} gives {got:.4g} {unit}, manifest says {want:.4g}"]
    return []


def _isaac_exposure_problems(stage, env: dict) -> list[str]:
    """The root layer carries Isaac's camera exposure for the manifest's metered EV."""
    if "exposure_ev100" not in env:
        return []
    got = stage.GetRootLayer().customLayerData.get(ISAAC_RENDER_SETTINGS_KEY)
    want = isaac_render_settings(env["exposure_ev100"])
    if got is None:
        return ["scene.usda has no Isaac render settings (camera exposure)"]
    bad = [k for k, v in want.items() if k not in got or abs(got[k] - v) > LIGHT_TOL * abs(v)]
    return [f"scene.usda Isaac render settings {bad} don't match the metered exposure"] if bad else []


def _isaac_light_problems(stage) -> list[str]:
    """Every light carries RTX's spec light units (usd_author.author_isaac_light_rules): without
    it Isaac Sim lights the sun π times too bright."""
    off = [p.GetPath() for p in stage.Traverse() if p.HasAPI(UsdLux.LightAPI)
           and p.GetAttribute(ISAAC_LIGHT_RULES_ATTR).Get() != ISAAC_LIGHT_RULES]
    if off:
        return [f"{len(off)} lights lack {ISAAC_LIGHT_RULES_ATTR} = {ISAAC_LIGHT_RULES} (Isaac would light them by "
                f"its legacy rules), e.g. {off[0]}"]
    return []


def _material_problems(stage) -> list[str]:
    """Every surface resolves to a material (unbound prims render glossy in Isaac Sim), and no
    light does (Isaac Sim switches off a dome light with a material: black sky, no skylight)."""
    def bound(p):
        return UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]
    if not stage.GetPrimAtPath(f"{ROOT}/{MATTE}"):
        return [f"{ROOT}/{MATTE} missing"]
    problems = []
    unbound = [p.GetPath() for p in stage.Traverse() if p.IsA(UsdGeom.Gprim) and not bound(p)]
    if unbound:
        problems.append(f"{len(unbound)} surfaces have no material, e.g. {unbound[0]}")
    lit = [p.GetPath() for p in stage.Traverse() if p.HasAPI(UsdLux.LightAPI) and bound(p)]
    if lit:
        problems.append(f"{len(lit)} lights have a material bound, e.g. {lit[0]}")
    return problems


def _tree_problems(stage, manifest: dict) -> list[str]:
    """The trees: one labelled, instanceable reference per tree whose model resolves; counts
    per model match the manifest; every tree on the ground, in the map, with a size."""
    from .usd_author import LABEL_ATTR, TREE_LABEL
    veg = manifest.get("vegetation")
    path = f"{ROOT}/{TREES}"
    prim = stage.GetPrimAtPath(path)
    if veg is None:
        return [f"{path} exists, manifest has no trees"] if prim else []
    if not prim:
        return [f"{path} missing"]
    problems, by_model, pos = [], {}, []
    unlabelled = unresolved = not_instanced = sizeless = 0
    for tree in prim.GetChildren():
        # the model file, through the tint class the tree references (an internal reference)
        refs = [r.assetPath for spec in tree.GetPrimStack() for r in spec.referenceList.GetAddedOrExplicitItems()
                if r.assetPath]
        model = Path(refs[0]).stem if refs else "no reference"
        by_model[model] = by_model.get(model, 0) + 1
        if not tree.IsInstance():
            not_instanced += 1
        elif not tree.GetPrototype().GetChildren():
            unresolved += 1
        label = tree.GetAttribute(LABEL_ATTR)
        if not label or TREE_LABEL not in (label.Get() or []):
            unlabelled += 1
        m = UsdGeom.Xformable(tree).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        pos.append(m.ExtractTranslation())
        if abs(m.GetDeterminant()) < 1e-9:
            sizeless += 1
    if dict(sorted(by_model.items())) != veg["by_model"]:
        problems.append(f"{path}: trees per model {dict(sorted(by_model.items()))}, manifest says {veg['by_model']}")
    for n, what in ((not_instanced, "not instanceable"), (unresolved, "with a model that doesn't load"),
                    (unlabelled, f"without the semantic class {TREE_LABEL!r}"), (sizeless, "with zero size")):
        if n:
            problems.append(f"{path}: {n} trees {what}")
    off = sum(abs(p[2]) > CAM_POS_TOL for p in pos)
    if off:
        problems.append(f"{path}: {off} trees not standing on the ground (z != 0)")
    if "map" in manifest:
        w, d = manifest["map"]["width_m"] / 2, manifest["map"]["depth_m"] / 2
        out = sum(abs(p[0]) > w or abs(p[1]) > d for p in pos)
        if out:
            problems.append(f"{path}: {out} trees outside the map")
    near = _trunks_near_houses(stage, manifest, pos)
    if near:
        problems.append(f"{path}: {len(near)} tree trunks inside or within {TRUNK_HOUSE_CLEAR} m of a house, "
                        f"e.g. at ({near[0][0]:.1f}, {near[0][1]:.1f})")
    return problems


TRUNK_HOUSE_CLEAR = 1.0   # metres: no trunk this close to a house's walls (placement keeps the whole crown clear)
WALL_TOUCH = 1e-3         # metres: walls this close belong to one building (they meet at its corners)


def _building_hulls(pts: np.ndarray, counts, indices) -> list:
    """The plan outline (convex hull) of each building in one Walls mesh: a house and its detached
    garage are two, so the yard between them isn't counted as house. Faces are grouped by where
    they stand (each face's plan outline, grown by WALL_TOUCH, unioned), not by shared vertices,
    so unwelded walls still make one building."""
    from shapely.geometry import MultiPoint
    faces, k = [], 0
    for n in counts:
        faces.append(MultiPoint(pts[indices[k:k + n], :2]).convex_hull.buffer(WALL_TOUCH))
        k += n
    if not faces:
        return []
    merged = shapely.unary_union(faces)
    return [g.convex_hull for g in getattr(merged, "geoms", [merged])]


def _trunks_near_houses(stage, manifest: dict, trunks) -> list:
    """Trunks inside or within TRUNK_HOUSE_CLEAR of a house, measured on the USD itself: the
    plan outline (convex hull) of each building in each house's Walls mesh, in world space."""
    from shapely import STRtree
    from shapely.geometry import Point
    xfc = UsdGeom.XformCache()
    hulls = []
    for lot in manifest.get("lots", []):
        prim = stage.GetPrimAtPath(f"{lot.get('house', {}).get('prim', '')}/Walls") if lot.get("house", {}).get("prim") else None
        if prim and prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            m = xfc.GetLocalToWorldTransform(prim)
            pts = _world_points(np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64), m)
            hulls += _building_hulls(pts, list(mesh.GetFaceVertexCountsAttr().Get()),
                                     np.asarray(mesh.GetFaceVertexIndicesAttr().Get()))
    if not hulls:
        return []
    tree = STRtree(hulls)
    out = []
    for p in trunks:
        pt = Point(p[0], p[1])
        if any(pt.distance(hulls[i]) < TRUNK_HOUSE_CLEAR for i in tree.query(pt.buffer(TRUNK_HOUSE_CLEAR))):
            out.append((p[0], p[1]))
    return out


AGENT_HEADING_TOL = 0.1   # degrees


def _instancer(prim):
    """The nearest PointInstancer above `prim`, or None."""
    p = prim.GetParent()
    while p and not p.IsPseudoRoot():
        if p.IsA(UsdGeom.PointInstancer):
            return p
        p = p.GetParent()
    return None


def _in_instancer(prim) -> bool:
    return _instancer(prim) is not None


# Drawn but deliberately without a class Isaac reads: path pattern (* = one path segment) -> why.
# Everything else drawn must carry one (label_coverage_problems).
UNLABELLED_BY_DESIGN = {
    f"{ROOT}/Lots/Lot_*/{GARDEN}/Plants":
        "garden plants are one PointInstancer per lot, and Isaac Sim 6.0 reads no class on a PointInstancer "
        "or inside its prototypes (isaac-feature-probe p7, p7b, Dec 5)",
    f"{ROOT}/{SURROUNDINGS}":
        "the surroundings are unlabelled filler past the map edge (decision 12e)",
}


def _isaac_label(prim) -> list[str]:
    """The class Isaac Sim 6.0 gives what `prim` draws: the nearest label on the prim or an
    ancestor (an instance root counts: probe p12 house kit, the trees), [] if none. Nothing
    inside a PointInstancer counts: a label on the instancer or in its prototypes reads as
    unlabelled (probe p7, p7b), so its copies are always []."""
    if _in_instancer(prim):
        return []
    while prim and not prim.IsPseudoRoot():
        label = get_label(prim)
        if label:
            return label
        prim = prim.GetParent()
    return []


def label_coverage_problems(stage) -> list[str]:
    """Everything Isaac draws carries a semantic class: every visible gprim of default or render
    purpose (proxies and guides aren't drawn), inside instances too, has an _isaac_label, unless
    it is under an UNLABELLED_BY_DESIGN path. One line per group (an instancer's copies, or one
    path with its numbers starred) with a count and an example, so a label missing on every lot
    reads as one problem."""
    import re
    exempt = [re.compile(re.escape(p).replace(r"\*", "[^/]*") + "$") for p in UNLABELLED_BY_DESIGN]
    drawn = (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)
    groups: dict[str, list[str]] = {}
    it = iter(Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)))
    for prim in it:
        if any(e.match(str(prim.GetPath())) for e in exempt):
            it.PruneChildren()
            continue
        if not prim.IsA(UsdGeom.Gprim):
            continue
        img = UsdGeom.Imageable(prim)
        if img.ComputePurpose() not in drawn or img.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        if not _isaac_label(prim):
            owner = _instancer(prim) or prim       # an instancer's copies are one group
            groups.setdefault(re.sub(r"\d+", "*", str(owner.GetPath())), []).append(str(prim.GetPath()))
    return [f"{len(v)} drawn prims with no semantic class Isaac reads, e.g. {v[0]} (under {k})"
            for k, v in sorted(groups.items())]


def _surroundings_problems(stage, manifest: dict) -> list[str]:
    """Ground, far ground, tree line and road extensions present; instancer counts (near trees,
    deep trees, houses) match the manifest; the haze material is there; the mid ring's ground is
    bound to the map's lawn material, which exists on the composed stage, and has st; the far
    ground reaches the far distance; cameras see that far."""
    info = manifest.get("surroundings")
    root = f"{ROOT}/{SURROUNDINGS}"
    if info is None:
        return [f"{root} exists, manifest has no surroundings"] if stage.GetPrimAtPath(root) else []
    problems = []
    for name in ("Ground", "FarGround", "TreeLine"):
        if not stage.GetPrimAtPath(f"{root}/{name}").IsA(UsdGeom.Mesh):
            problems.append(f"{root}/{name} missing or not a mesh")
    ext = stage.GetPrimAtPath(f"{ROOT}/Roads/Extensions")        # authored with the map's roads (layout)
    roads = sorted(str(p.GetPath()) for p in (ext.GetChildren() if ext else []) if p.IsA(UsdGeom.Mesh))
    if roads != info["roads"]:
        problems.append(f"road extensions in USD {len(roads)}, manifest lists {len(info['roads'])}")
    counts = manifest["counts"]

    def instances(name):
        prim = stage.GetPrimAtPath(f"{root}/{name}")
        return len(UsdGeom.PointInstancer(prim).GetProtoIndicesAttr().Get() or []) if prim else 0
    near = counts.get("ring_trees_near", counts["ring_trees"])
    for what, n, want in (("near ring trees", instances("Trees"), near),
                          ("deep ring trees", instances("DeepTrees"), counts["ring_trees"] - near),
                          ("ring houses", instances("Houses"), counts["ring_houses"])):
        if n != want:
            problems.append(f"{n} {what} in USD, manifest says {want}")
    hazed = info.get("haze_material")
    if hazed and not stage.GetPrimAtPath(hazed).IsA(UsdShade.Material):
        problems.append(f"{hazed}: the haze material is missing")
    ground = stage.GetPrimAtPath(f"{root}/Ground")
    lawn = info.get("ground_material")
    if ground and lawn:
        bound = UsdShade.MaterialBindingAPI(ground).GetDirectBindingRel().GetTargets()
        if [str(t) for t in bound] != [lawn]:
            problems.append(f"{root}/Ground: bound to {[str(t) for t in bound]}, expected {lawn}")
        elif not (m := stage.GetPrimAtPath(lawn)) or not m.IsA(UsdShade.Material):
            problems.append(f"{root}/Ground: its material {lawn} is not on the stage (the map's layers define it)")
        if not UsdGeom.PrimvarsAPI(ground).GetPrimvar("st"):
            problems.append(f"{root}/Ground: no st for the lawn textures")
    far = stage.GetPrimAtPath(f"{root}/FarGround")
    if far:
        lo, hi = UsdGeom.Mesh(far).GetExtentAttr().Get()
        hx, hy = info["map_half_size_m"]
        reach = min(-lo[0] - hx, hi[0] - hx, -lo[1] - hy, hi[1] - hy)
        if reach < FAR - 1:
            problems.append(f"{root}/FarGround reaches {reach:.0f} m past the map, expected {FAR:.0f}")
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Camera):
            far = UsdGeom.Camera(prim).GetClippingRangeAttr().Get()[1]
            if far < FAR:
                problems.append(f"{prim.GetPath()}: far clip {far:.0f} m doesn't reach the surroundings ({FAR:.0f} m)")
                break
    return problems


def _traffic_problems(stage, xfc, manifest: dict) -> list[str]:
    """Every agent in the manifest is in the USD where the manifest says, facing the right
    way, built from its prototype; no unlisted agents; prototypes are abstract."""
    problems = []
    agents = manifest.get("traffic", {}).get("agents", {})
    for proto in (CAR_PROTOTYPE, PERSON_PROTOTYPE):
        p = stage.GetPrimAtPath(proto)
        if any(a["kind"] == ("car" if proto == CAR_PROTOTYPE else "person") for a in agents.values()):
            if not p or not p.IsAbstract():
                problems.append(f"{proto} missing or not an abstract (class) prim")
    for path, a in agents.items():
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsA(UsdGeom.Xform):
            problems.append(f"{path} missing")
            continue
        if a["kind"] == "car":
            body = prim.GetChild("Body")
            composed = bool(body) and body.IsInstance()
        elif prim.IsInstance():                  # the person itself is the instance (blockout, posed avatar)
            composed = bool(prim.GetPrototype().GetChildren())
        else:                                    # a skinned avatar: its own SkelRoot and skinned meshes
            composed = any(q.IsA(UsdGeom.Mesh) and q.HasAPI(UsdSkel.BindingAPI) for q in Usd.PrimRange(prim))
        if not composed:
            problems.append(f"{path} has no body (prototype reference lost)")
        if get_label(prim) != [a["kind"]]:
            problems.append(f"{path}: label {get_label(prim)}, want [{a['kind']!r}]")
        keys = a.get("keys")
        if keys:
            tr = UsdGeom.Xformable(prim).GetOrderedXformOps()
            n = tr[0].GetAttr().GetNumTimeSamples() if tr else 0
            if n != keys:
                problems.append(f"{path}: {n} motion keys, manifest says {keys}")
        m = xfc.GetLocalToWorldTransform(prim)
        pos = m.ExtractTranslation()
        if (Gf.Vec3d(*a["position"]) - pos).GetLength() > CAM_POS_TOL:
            problems.append(f"{path} at ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}), manifest says {a['position']}")
        fwd = m.TransformDir(Gf.Vec3d(1, 0, 0))
        h = math.degrees(math.atan2(fwd[1], fwd[0]))
        if abs((h - a["heading_deg"] + 180) % 360 - 180) > AGENT_HEADING_TOL:
            problems.append(f"{path} faces {h:.1f}°, manifest says {a['heading_deg']:.1f}°")
    listed = set(agents)
    for prim in stage.Traverse():
        name = prim.GetName()
        under = str(prim.GetPath())
        if (name.startswith("Car_") and ("/ParkedCars/" in under or under.startswith(f"{ROOT}/Traffic/"))) or \
           (name.startswith("Person_") and under.startswith(f"{ROOT}/Pedestrians/")):
            if under not in listed and "/_Prototypes/" not in under:
                problems.append(f"{under} isn't in the manifest")
    return problems


def _tilted_faces(prim, xfc) -> tuple[int, int]:
    """(faces that neither face up nor stand as walls, all faces) of a ground mesh; slivers
    narrower than the plan grid don't count (SLIVER_WIDTH)."""
    mesh, xf = UsdGeom.Mesh(prim), xfc.GetLocalToWorldTransform(prim)
    zs = _face_normals_z(mesh, xf)
    return sum(z < UP_DOT_MIN and abs(z) > WALL_DOT_MAX and w >= SLIVER_WIDTH
               for z, w in zip(zs, _face_widths(mesh, xf))), len(zs)


def _is_drive(prim) -> bool:
    """A lot's driveway mesh: /World/Lots/<lot>/Ground/Drive."""
    path = prim.GetPath()
    return (prim.GetName() == "Drive" and prim.GetParent().GetName() == "Ground"
            and str(path.GetParentPath().GetParentPath().GetParentPath()) == f"{ROOT}/Lots")


def stepped_drives(stage) -> list[str]:
    """Drive meshes with faces that neither face up nor stand as walls, sorted: a drive draped
    over a grade step tilts a few faces (a known limit). Counted as a warning, not a failure:
    check_scene's `warnings` and the manifest's "stepped_drives"."""
    xfc = UsdGeom.XformCache()
    lots = stage.GetPrimAtPath(f"{ROOT}/Lots")
    if not lots:
        return []
    found = []
    for lot in lots.GetChildren():
        prim = lot.GetPrimAtPath("Ground/Drive")
        if prim and prim.IsA(UsdGeom.Mesh) and _tilted_faces(prim, xfc)[0]:
            found.append(str(prim.GetPath()))
    return sorted(found)


def check_scene(out_dir: str | os.PathLike, warnings: list[str] | None = None) -> list[str]:
    """Problems that refuse the export. `warnings`, when given, collects findings that don't:
    a lot drive's tilted faces (stepped_drives)."""
    out = Path(out_dir)
    problems: list[str] = []
    scene = out / SCENE_FILE
    if not scene.exists():
        return [f"missing {scene}"]
    stage = Usd.Stage.Open(str(scene))

    # Stage metadata (CLAUDE.md "Hard rules for the output").
    if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
        problems.append(f"upAxis is {UsdGeom.GetStageUpAxis(stage)}, expected Z")
    if UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
        problems.append(f"metersPerUnit is {UsdGeom.GetStageMetersPerUnit(stage)}, expected 1")
    if stage.GetTimeCodesPerSecond() != 60:
        problems.append(f"timeCodesPerSecond is {stage.GetTimeCodesPerSecond()}, expected 60")
    if not stage.GetDefaultPrim() or stage.GetDefaultPrim().GetPath() != Sdf.Path(ROOT):
        problems.append(f"defaultPrim is not {ROOT}")

    # Files: exactly the expected layers, every reference relative.
    sublayers = list(stage.GetRootLayer().subLayerPaths)
    expected = [f"./{name}" for name in sorted(LAYERS.values())]
    if sorted(sublayers) != expected:
        problems.append(f"scene sublayers {sublayers}, expected {expected}")
    for layer in stage.GetLayerStack(includeSessionLayers=False):
        for ref in list(layer.subLayerPaths) + list(layer.externalReferences):
            if ref and os.path.isabs(ref):
                problems.append(f"absolute path {ref!r} in {Path(layer.identifier).name}")
    problems += asset_problems(stage, out)       # textures and library files: relative, copied, inside the scene

    # Geometry: every ground mesh (roads, yard zones, surroundings ground) faces up in world space;
    # a verge piece's skirt walls stand vertical. Nothing faces down or tilts (a flipped piece).
    # Not ground: houses and raised pieces (solids, checked below), the tree-line band (a wall), instancer
    # prototypes, skinned meshes (people: their points are a rest pose the skeleton deforms), and a
    # lot's Garden (window boxes: checked against the manifest by _garden_problems).
    xfc = UsdGeom.XformCache()
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh) and prim.GetParent().GetName() != "House" and prim.GetName() != "TreeLine" \
                and not _is_raised(prim) and not _in_instancer(prim) and not prim.HasAPI(UsdSkel.BindingAPI) \
                and f"/{GARDEN}/" not in str(prim.GetPath()):
            down, n = _tilted_faces(prim, xfc)
            if down and _is_drive(prim):
                if warnings is not None:
                    warnings.append(f"{prim.GetPath()}: {down} of {n} faces neither face up nor stand as walls (a stepped drive)")
            elif down:
                problems.append(f"{prim.GetPath()}: {down} of {n} faces neither face up nor stand as walls")
    # Every face convex and planar, so every renderer triangulates it alike (Isaac/RTX fans
    # n-gons from their first corner: a concave curb drew 5,000 m² too much, Dec 8). The export
    # splits faulty faces (mesh_faces.split_folder); this catches any it missed.
    problems += face_problems(stage)

    # Contents agree with the manifest.
    manifest_path = out / MANIFEST_FILE
    if not manifest_path.exists():
        return problems + [f"missing {manifest_path}"]
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("stepped_drives", []) != stepped_drives(stage):
        problems.append(f"manifest stepped_drives {manifest.get('stepped_drives', [])[:3]} "
                        f"aren't the drives with tilted faces {stepped_drives(stage)[:3]}")

    def children(path: str, prefix: str) -> list[str]:
        prim = stage.GetPrimAtPath(path)
        return [c.GetName() for c in prim.GetChildren() if c.GetName().startswith(prefix)] if prim else []

    counts = manifest["counts"]
    for what, path, prefix in (("roads", f"{ROOT}/Roads", "Road_"), ("culdesacs", f"{ROOT}/Roads", "CulDeSac_"),
                               ("curb_returns", f"{ROOT}/Roads", "Return_"),
                               ("markings", f"{ROOT}/Roads/Markings", "Road_"),
                               ("lots", f"{ROOT}/Lots", "Lot_")):
        n = len(children(path, prefix))
        if n != counts[what]:
            problems.append(f"{n} {what} in USD, manifest says {counts[what]}")
    if "environment" in manifest:
        problems += _environment_problems(stage, xfc, manifest["environment"])
        problems += _isaac_exposure_problems(stage, manifest["environment"])
    problems += _material_problems(stage)
    problems += _isaac_light_problems(stage)
    problems += _terrain_problems(stage, xfc, manifest)
    problems += _tree_problems(stage, manifest)
    problems += _traffic_problems(stage, xfc, manifest)
    loop = manifest["traffic"]["loop_seconds"]  # the playback range is the loop the motion covers
    want = (0.0, loop * stage.GetTimeCodesPerSecond())
    if (stage.GetStartTimeCode(), stage.GetEndTimeCode()) != want:
        problems.append(f"time codes {stage.GetStartTimeCode()}..{stage.GetEndTimeCode()}, "
                        f"expected {want[0]}..{want[1]} (the {loop} s loop)")
    problems += _surroundings_problems(stage, manifest)
    problems += look_problems(stage)          # every ground and dressing mesh: material, label, collider
    problems += label_coverage_problems(stage)  # everything drawn has a class Isaac reads, bar UNLABELLED_BY_DESIGN
    problems += house_look_problems(stage)    # every house: labels, colliders, materials by surface, st
    problems += mtlx_problems(stage, MTLX_BUDGET)   # MaterialX: tested nodes only, within the compile budget
    fence_protos: dict = {}
    for lot in manifest["lots"]:
        problems += _ground_problems(stage, xfc, lot)
        problems += _camera_problems(stage, xfc, lot)
        problems += _dressing_problems(stage, xfc, lot, fence_protos)
        problems += _garden_problems(stage, lot)
        house = lot.get("house", {})
        if "prim" in house:
            problems += _house_problems(stage, xfc, house)
        elif stage.GetPrimAtPath(f"{lot['prim']}/House"):
            problems.append(f"{lot['prim']}/House exists, manifest has no house")
    n_houses = sum(1 for lot in manifest["lots"] if stage.GetPrimAtPath(f"{lot['prim']}/House"))
    if n_houses != counts.get("houses", 0):
        problems.append(f"{n_houses} houses in USD, manifest says {counts.get('houses', 0)}")
    return problems


if __name__ == "__main__":
    notes: list[str] = []
    found = check_scene(sys.argv[1], notes)
    print("\n".join([f"warning: {w}" for w in notes] + (found or ["ok"])))
    sys.exit(1 if found else 0)
