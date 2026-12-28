"""Houses in the USD, for simulation: a semantic label on every house surface and a collider on
the shells (docs/PLAN.md §4.8). Labels use the shared helpers in usd_looks (v1-yards owns them).

- Walls and Roof meshes (nbhd::houses, homes layer): labelled wall / roof, each a static mesh
  collider (approximation "none": the shell as is; nothing here has a rigid body).
- Kit items (windows, shutters, doors): labelled on the instanceable prim by piece. No colliders:
  they sit on the walls, which already collide.
- Materials (step 6): each Walls / Roof mesh is split by its faces' `house_surface` primvar (wall,
  trim, roof; nbhd::houses) into GeomSubsets, each bound to its house's finish
  (house_materials): one material per (texture set, colour) under LOOKS, shared by every
  house that uses it. Faces get world-scale `st` (planar_st), so stones and boards are the same
  size on every wall and line up across a wall and the gable above it.
"""
from __future__ import annotations

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from .house_materials import TEXTURE_ROOT, TEXTURE_SETS, Finish, Look, material_name
from .usd_looks import author_textured, get_label, set_label

SHELL_LABELS = {"Walls": "wall", "Roof": "roof"}
KIT_LABELS = {"window": "window", "window_dormer": "window", "window_wide": "window", "shutter": "shutter", "shutter_panel": "shutter",
              "front_door": "door", "back_door": "door", "garage_door": "garage_door",
              "garage_door_plain": "garage_door",
              "coach_lantern": "light", "coach_sconce": "light"}


def _houses(stage: Usd.Stage):
    lots = stage.GetPrimAtPath("/World/Lots")
    return [h for lot in (lots.GetChildren() if lots else []) if (h := lot.GetChild("House"))]


def dress_house_shells(stage: Usd.Stage) -> int:
    """Label and collide every house's Walls and Roof meshes; returns how many."""
    n = 0
    for house in _houses(stage):
        for name, label in SHELL_LABELS.items():
            prim = house.GetChild(name)
            if prim and prim.IsA(UsdGeom.Mesh):
                set_label(prim, label)
                UsdPhysics.CollisionAPI.Apply(prim)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(UsdPhysics.Tokens.none)
                n += 1
    return n


def label_kit_item(prim: Usd.Prim, piece: str) -> None:
    set_label(prim, KIT_LABELS[piece])


def kit_paint(house, piece: str):
    """The colour a kit item's painted parts take (kit_pieces.PAINTED): the house's front door,
    shutter and garage paints (the back door takes the garage's), else the piece's own colour."""
    from .house_facades import KIT
    if house.look and piece == "front_door":
        return house.look.door
    if house.look and (piece == "back_door" or KIT_LABELS[piece] == "garage_door"):
        return house.look.garage
    if house.look and KIT_LABELS[piece] == "shutter":
        return house.look.shutter
    return KIT[piece].color


def author_house_kits(stage: Usd.Stage, houses, storey_height: float, house_lights=None) -> int:
    """Every window, shutter and door of `houses` as a labelled instanceable reference to its
    piece's class prototype (usd_author), its paint a constant displayColor on the instance root
    that the prototype's painted parts inherit (WORKSTREAMS 12e(2)). Glass glows through the
    night Glow material (night_usd); `house_lights` (night.plan_house_lights) gives each lit
    window and coach light its colour and schedule on its instance root. Returns how many items."""
    from .house_facades import KIT, kit_items
    from .kit_pieces import PAINTED, parts
    from .scene import kit_item_name, prim_path
    from .usd_author import author_house_kit_item, author_house_kit_prototypes
    from .night_usd import glow_kit, set_glow
    protos = author_house_kit_prototypes(stage, KIT, PAINTED)
    glow_kit(stage, protos)
    glows = {hl.lot: {g.item: g for g in hl.glows} for hl in (house_lights or [])}
    painted = {piece for piece in KIT if any(b.part in PAINTED for b in parts(piece))}
    n = 0
    for h in houses:
        for i, item in enumerate(kit_items(h, storey_height)):
            xf = author_house_kit_item(stage, prim_path(kit_item_name(h.lot, item.piece, i)), protos[item.piece],
                                       item.position, item.facing)
            if item.piece in painted:
                UsdGeom.PrimvarsAPI(xf.GetPrim()).CreatePrimvar(
                    "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.constant).Set(
                    [Gf.Vec3f(*kit_paint(h, item.piece))])
            g = glows.get(h.lot, {}).get(i)
            if g is not None:
                set_glow(xf.GetPrim(), g.color, g.schedule)
            label_kit_item(xf.GetPrim(), item.piece)
            n += 1
    return n


def house_look_problems(stage: Usd.Stage) -> list[str]:
    """Every house has labelled, colliding Walls and Roof with materials on every face, and every
    kit item a label."""
    problems = []
    for house in _houses(stage):
        for name, label in SHELL_LABELS.items():
            prim = house.GetChild(name)
            if not prim:
                problems.append(f"{house.GetPath()}: no {name}")
                continue
            if get_label(prim) != [label]:
                problems.append(f"{prim.GetPath()}: label {get_label(prim)}, want [{label!r}]")
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                problems.append(f"{prim.GetPath()}: no collider")
        kit = house.GetChild("Kit")
        for item in (kit.GetChildren() if kit else []):
            if get_label(item) not in ([v] for v in set(KIT_LABELS.values())):
                problems.append(f"{item.GetPath()}: kit item without a kit label")
    return problems + house_material_problems(stage)


# --- materials (step 6) -------------------------------------------------------------------

LOOKS = "/World/Looks/Houses"
SURFACE_PRIMVAR = "house_surface"    # per face: wall | trim | roof | stone (nbhd::houses); `surface` is yard ground's
SUBSET_FAMILY = "materialBind"
PAINT_ROUGHNESS = 0.6                # satin exterior paint on trim (no texture)
UP = (0.0, 0.0, 1.0)


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
                     a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
                     a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], axis=1)


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1] + a[:, 2] * b[:, 2]


def _unit(a: np.ndarray) -> np.ndarray:
    """Rows scaled to length 1; zero rows stay zero."""
    n = np.sqrt(_dot(a, a))
    return np.where((n > 0)[:, None], a / np.where(n > 0, n, 1.0)[:, None], 0.0)


def face_normals(points, counts, indices, left_handed: bool) -> np.ndarray:
    """Outward unit normal of every planar face of a mesh (Newell's method), honouring the mesh
    orientation: shape (faces, 3)."""
    counts = np.asarray(counts, dtype=np.int64)
    ends = np.cumsum(counts)
    starts = ends - counts
    nxt = np.arange(ends[-1] if len(ends) else 0) + 1      # next corner of the same face, wrapping
    nxt[ends - 1] = starts
    a = np.asarray(points, dtype=np.float64)[np.asarray(indices)]
    b = a[nxt]
    terms = np.stack([(a[:, 1] - b[:, 1]) * (a[:, 2] + b[:, 2]),
                      (a[:, 2] - b[:, 2]) * (a[:, 0] + b[:, 0]),
                      (a[:, 0] - b[:, 0]) * (a[:, 1] + b[:, 1])], axis=1)
    n = _unit(np.add.reduceat(terms, starts, axis=0))
    return -n if left_handed else n


def planar_st(points, counts, indices, normals: np.ndarray, tiles) -> np.ndarray:
    """World-scale texture coordinates, one per face corner (face-varying): u runs along the
    face's horizontal (to the right, seen from outside), v up the face (up the slope on a roof),
    in repeats of the face's `tiles` row (metres). Coplanar faces share the projection, so a
    texture runs on across them. Flat faces (|n.z| ~ 1) use world x and y."""
    flat = np.abs(normals[:, 2]) >= 0.999
    t = _unit(np.where(flat[:, None], [1.0, 0.0, 0.0], _cross(np.broadcast_to(UP, normals.shape), normals)))
    b = _cross(normals, t)
    face = np.repeat(np.arange(len(normals)), np.asarray(counts, dtype=np.int64))
    p = np.asarray(points, dtype=np.float64)[np.asarray(indices)]
    tiles = np.asarray(tiles, dtype=np.float64).reshape(-1, 2)[face]
    return np.stack([_dot(p, t[face]) / tiles[:, 0], _dot(p, b[face]) / tiles[:, 1]], axis=1)


def _author_paint(stage: Usd.Stage, path: str, color) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, path)
    surf = UsdShade.Shader.Define(stage, f"{path}/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(PAINT_ROUGHNESS)
    surf.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    return mat


def _material(stage: Usd.Stage, f: Finish, made: dict) -> UsdShade.Material:
    if f not in made:
        path = f"{LOOKS}/{material_name(f)}"
        made[f] = (author_textured(stage, path, TEXTURE_SETS[f.texture], f.texture, TEXTURE_ROOT, "houses", f.tint)
                   if f.texture else _author_paint(stage, path, f.color))
    return made[f]


def dress_house_materials(stage: Usd.Stage, looks: dict[int, Look], lot_of) -> int:
    """Bind each house's finishes to its Walls and Roof faces by surface, with world-scale st.
    `lot_of(house_prim)` gives the lot id. Returns how many subsets were bound."""
    made: dict[Finish, UsdShade.Material] = {}
    n = 0
    for house in _houses(stage):
        look = looks[lot_of(house)]
        finish = {"wall": look.walls, "trim": look.trim, "roof": look.roof, "stone": look.stone}
        for name in SHELL_LABELS:
            prim = house.GetChild(name)
            if not prim or not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            counts = mesh.GetFaceVertexCountsAttr().Get() or []
            if not counts:
                continue
            surfaces = UsdGeom.PrimvarsAPI(prim).GetPrimvar(SURFACE_PRIMVAR).Get()
            points = mesh.GetPointsAttr().Get()
            indices = mesh.GetFaceVertexIndicesAttr().Get()
            left = mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded
            if surfaces is None or len(surfaces) != len(counts):
                raise ValueError(f"{prim.GetPath()}: needs a per-face '{SURFACE_PRIMVAR}' primvar")
            tile_of = {s: TEXTURE_SETS[f.texture].tile if f.texture else (1.0, 1.0) for s, f in finish.items()}
            faces_of: dict[str, list[int]] = {}
            for face, surface in enumerate(surfaces):
                faces_of.setdefault(surface, []).append(face)
            st = planar_st(points, counts, indices, face_normals(points, counts, indices, left),
                           [tile_of[s] for s in surfaces])
            UsdGeom.PrimvarsAPI(prim).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                    UsdGeom.Tokens.faceVarying).Set(
                Vt.Vec2fArray.FromNumpy(st.astype(np.float32)))
            binding = UsdShade.MaterialBindingAPI.Apply(prim)
            for surface, faces in sorted(faces_of.items()):
                subset = UsdGeom.Subset.CreateGeomSubset(mesh, surface, UsdGeom.Tokens.face,
                                                         Vt.IntArray(faces), SUBSET_FAMILY)
                UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(_material(stage, finish[surface], made))
                n += 1
            binding.SetMaterialBindSubsetsFamilyType(UsdGeom.Tokens.partition)
    return n


def house_material_problems(stage: Usd.Stage) -> list[str]:
    """Every Walls / Roof face is in exactly one bound subset, and the mesh has st for each corner."""
    problems = []
    for house in _houses(stage):
        for name in SHELL_LABELS:
            prim = house.GetChild(name)
            if not prim or not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            nfaces = len(mesh.GetFaceVertexCountsAttr().Get() or [])
            if not nfaces:
                continue                        # nothing to dress
            subsets = UsdGeom.Subset.GetGeomSubsets(mesh, UsdGeom.Tokens.face, SUBSET_FAMILY)
            seen = sorted(i for s in subsets for i in s.GetIndicesAttr().Get())
            if seen != list(range(nfaces)):
                problems.append(f"{prim.GetPath()}: subsets cover {len(seen)} face slots of {nfaces} faces")
            for s in subsets:
                if not UsdShade.MaterialBindingAPI(s.GetPrim()).GetDirectBinding().GetMaterial():
                    problems.append(f"{s.GetPrim().GetPath()}: no material")
            st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
            if not st or len(st.Get() or []) != len(mesh.GetFaceVertexIndicesAttr().Get() or []):
                problems.append(f"{prim.GetPath()}: no faceVarying st for every corner")
    return problems
