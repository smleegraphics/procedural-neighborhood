"""USD for garden plants (plant_beds): one PointInstancer per lot under its Dressing, over
prototypes that reference the plant library (assets/plants). Plants are unlabelled filler, so an
instancer, not labelled instanceable references (WORKSTREAMS 12e): one prim per lot, not one per
plant. Isaac Sim 6.0 reads no class on a PointInstancer or inside its prototypes (isaac-feature-probe
p7, p7b), so the plants stay unlabelled in segmentation; usd_checks.UNLABELLED_BY_DESIGN names them.
A proxy-purpose stand-in mound per prototype keeps GL viewports light. Window boxes are a plain
mesh labelled WINDOW_BOX_LABEL.
"""
from __future__ import annotations

from pathlib import PurePosixPath

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from .plant_beds import BOX_DEPTH, BOX_HEIGHT, Planted, WindowBox
from .plant_models import LIBRARY_DIR, Variant
from .usd_looks import set_label

PROXY_COLOR = (0.16, 0.26, 0.10)
PROXY_SEGMENTS = 8


def _proxy(stage: Usd.Stage, path: str, v: Variant) -> None:
    """A low mound (an octagonal frustum) the size of the plant, purpose proxy."""
    r, h = v.proxy
    a = np.linspace(0, 2 * np.pi, PROXY_SEGMENTS, endpoint=False)
    ring = lambda rr, z: [(rr * np.cos(t), rr * np.sin(t), z) for t in a]
    pts = ring(r, 0.0) + ring(0.6 * r, h) + [(0.0, 0.0, h)]
    n = PROXY_SEGMENTS
    counts, idx = [], []
    for i in range(n):
        j = (i + 1) % n
        counts.append(4)
        idx += [i, j, n + j, n + i]
        counts.append(3)
        idx += [n + i, n + j, 2 * n]
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in pts])
    m.CreateFaceVertexCountsAttr(counts)
    m.CreateFaceVertexIndicesAttr(idx)
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    m.CreatePurposeAttr(UsdGeom.Tokens.proxy)
    m.CreateDisplayColorAttr([Gf.Vec3f(*PROXY_COLOR)])


GARDEN = "Garden"              # <lot>/Garden: the lot's planting, apart from the collidable Dressing
WINDOW_BOX_LABEL = "planter"   # semantic class of the window boxes (the plants in them are the bed's filler)


def author_plants(stage: Usd.Stage, lot_prim: str, plants: list[Planted], library: str) -> str | None:
    """<lot_prim>/Garden/Plants: a PointInstancer of the lot's plants (None, nothing authored,
    if there are none). `library`: how to reference the library folder (repo_ref("plants"))."""
    if not plants:
        return None
    parent = f"{lot_prim}/{GARDEN}"
    if not stage.GetPrimAtPath(parent):
        UsdGeom.Xform.Define(stage, parent)
    inst = UsdGeom.PointInstancer.Define(stage, f"{parent}/Plants")
    protos = sorted({p.variant.name: p.variant for p in plants}.values(), key=lambda v: v.name)
    index = {v.name: i for i, v in enumerate(protos)}
    targets = []
    for v in protos:
        root = UsdGeom.Xform.Define(stage, f"{inst.GetPath()}/Prototypes/{v.name}")
        full = stage.DefinePrim(f"{root.GetPath()}/Render")
        full.GetReferences().AddReference(f"{library}/{v.usd}")
        full.SetInstanceable(True)     # one composed copy (and one set of materials) for every lot
        UsdGeom.Imageable(full).CreatePurposeAttr(UsdGeom.Tokens.render)
        _proxy(stage, f"{root.GetPath()}/Proxy", v)
        UsdGeom.Imageable(full).GetProxyPrimRel().SetTargets([f"{root.GetPath()}/Proxy"])
        targets.append(root.GetPath())
    inst.CreatePrototypesRel().SetTargets(targets)
    inst.CreateProtoIndicesAttr(Vt.IntArray([index[p.variant.name] for p in plants]))
    inst.CreatePositionsAttr(Vt.Vec3fArray([Gf.Vec3f(p.position[0], p.position[1], p.z) for p in plants]))
    inst.CreateOrientationsAttr(Vt.QuathArray([Gf.Quath(Gf.Rotation(Gf.Vec3d(0, 0, 1), p.yaw).GetQuat())
                                               for p in plants]))
    inst.CreateScalesAttr(Vt.Vec3fArray([Gf.Vec3f(p.scale, p.scale, p.scale) for p in plants]))
    return str(inst.GetPath())


BOX_WALL = 0.025               # planter board thickness
BOX_LOOKS = "/World/Looks/WindowBoxes"


def _box_material(stage: Usd.Stage, color) -> UsdShade.Material:
    """One painted-wood material per box colour, shared by every lot (UsdPreviewSurface)."""
    name = "Paint_" + "_".join(f"{round(c * 100):03d}" for c in color)
    path = f"{BOX_LOOKS}/{name}"
    mat = UsdShade.Material.Get(stage, path)
    if mat:
        return mat
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return mat


def box_mesh(boxes: list[WindowBox]) -> tuple[np.ndarray, list[int], list[int]]:
    """Every box as an open-topped planter: a 5-sided outer shell plus its inner walls and soil
    floor, so it reads as a box with flowers in it from the street. Points, counts, indices."""
    pts, counts, idx = [], [], []

    def quad(a, b, c, d):
        n = len(pts)
        pts.extend([a, b, c, d])
        counts.append(4)
        idx.extend([n, n + 1, n + 2, n + 3])
    for b in boxes:
        f = np.array([*b.facing, 0.0])
        a = np.array([-f[1], f[0], 0.0])
        c = np.array(b.centre)
        L, D, H, w = b.length / 2, BOX_DEPTH / 2, BOX_HEIGHT, BOX_WALL
        P = lambda u, v, z: c + a * u + f * v + np.array([0, 0, z])
        quad(P(-L, D, 0), P(L, D, 0), P(L, D, H), P(-L, D, H))            # front
        quad(P(L, -D, 0), P(-L, -D, 0), P(-L, -D, H), P(L, -D, H))        # back (to the wall)
        quad(P(L, D, 0), P(L, -D, 0), P(L, -D, H), P(L, D, H))            # ends
        quad(P(-L, -D, 0), P(-L, D, 0), P(-L, D, H), P(-L, -D, H))
        quad(P(-L, -D, 0), P(L, -D, 0), P(L, D, 0), P(-L, D, 0))          # bottom
        quad(P(-L, D, H), P(L, D, H), P(L - w, D - w, H), P(-L + w, D - w, H))   # rim
        quad(P(L, -D, H), P(-L, -D, H), P(-L + w, -D + w, H), P(L - w, -D + w, H))
        quad(P(L, D, H), P(L, -D, H), P(L - w, -D + w, H), P(L - w, D - w, H))
        quad(P(-L, -D, H), P(-L, D, H), P(-L + w, D - w, H), P(-L + w, -D + w, H))
        s = H - 0.03                                                       # soil
        quad(P(-L + w, -D + w, s), P(L - w, -D + w, s), P(L - w, D - w, s), P(-L + w, D - w, s))
    return np.array(pts), counts, idx


def author_window_boxes(stage: Usd.Stage, lot_prim: str, boxes: list[WindowBox]) -> str | None:
    """<lot_prim>/Garden/WindowBoxes: one mesh of the lot's planters (one colour per house),
    labelled WINDOW_BOX_LABEL."""
    if not boxes:
        return None
    parent = f"{lot_prim}/{GARDEN}"
    if not stage.GetPrimAtPath(parent):
        UsdGeom.Xform.Define(stage, parent)
    pts, counts, idx = box_mesh(boxes)
    m = UsdGeom.Mesh.Define(stage, f"{parent}/WindowBoxes")
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
    m.CreateFaceVertexCountsAttr(counts)
    m.CreateFaceVertexIndicesAttr(idx)
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    m.CreateExtentAttr([Gf.Vec3f(*pts.min(0).tolist()), Gf.Vec3f(*pts.max(0).tolist())])
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(_box_material(stage, boxes[0].color))
    set_label(m.GetPrim(), WINDOW_BOX_LABEL)
    return str(m.GetPath())


def scene_files(variants) -> dict[str, str]:
    """{scene path: path under the repo's assets/} for scene_assets.record_assets."""
    lib = PurePosixPath(LIBRARY_DIR)
    rel = PurePosixPath(*lib.parts[1:])
    return {(lib / f).as_posix(): (rel / f).as_posix()
            for v in sorted(set(variants), key=lambda v: v.name) for f in v.files}
