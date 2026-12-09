"""House kit in USD: class prototypes never drawn, one instanceable item per kit item, each placed
with its piece's bottom-centre on the item's position and its front (+X) turned to the facing."""
import math

import pytest

from pxr import Gf, Usd, UsdGeom

from neighborhood.house_facades import KIT, kit_items
from neighborhood.params import LayoutParams
from neighborhood.scene import kit_item_name, prim_path
from neighborhood.usd_author import HOUSE_KIT_PROTOTYPES, author_house_kit_item, author_house_kit_prototypes
from conftest import stages


def test_kit_items_are_instances_of_class_prototypes_placed_on_their_walls():
    p = stages(LayoutParams(seed=7), "houses")
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    protos = author_house_kit_prototypes(stage, KIT)
    want = []
    for h in p.houses[:5]:
        for i, it in enumerate(kit_items(h, p.params.storey_height)):
            path = prim_path(kit_item_name(h.lot, it.piece, i))
            author_house_kit_item(stage, path, protos[it.piece], it.position, it.facing)
            want.append((path, it))
    drawn = [x for x in stage.Traverse()]
    assert not any(str(x.GetPath()).startswith(HOUSE_KIT_PROTOTYPES) for x in drawn)
    assert len(stage.GetPrototypes()) == len({it.piece for _, it in want})
    cache = UsdGeom.XformCache()
    for path, it in want:
        prim = stage.GetPrimAtPath(path)
        assert prim.IsInstance()
        m = cache.GetLocalToWorldTransform(prim)
        assert (m.Transform(Gf.Vec3d(0, 0, 0)) - Gf.Vec3d(*it.position)).GetLength() < 1e-6
        front = m.TransformDir(Gf.Vec3d(1, 0, 0))
        assert math.isclose(front[0], it.facing[0], abs_tol=1e-6) and math.isclose(front[1], it.facing[1], abs_tol=1e-6)
        box = UsdGeom.BBoxCache(0, ["default"]).ComputeWorldBound(prim).ComputeAlignedRange()
        assert math.isclose(box.GetMax()[2] - box.GetMin()[2], KIT[it.piece].height, abs_tol=1e-5)


def test_house_shells_and_kit_are_labelled_and_shells_collide():
    from pxr import UsdPhysics
    from neighborhood.house_looks import KIT_LABELS, dress_house_shells, house_look_problems, label_kit_item
    from neighborhood.usd_looks import get_label
    stage = Usd.Stage.CreateInMemory()
    for lot in (1, 2):
        for name in ("Walls", "Roof"):
            UsdGeom.Mesh.Define(stage, f"/World/Lots/Lot_000{lot}/House/{name}")
    protos = author_house_kit_prototypes(stage, KIT)
    item = author_house_kit_item(stage, "/World/Lots/Lot_0001/House/Kit/garage_door_000", protos["garage_door"],
                                 (0, 0, 0), (1, 0))
    assert house_look_problems(stage)                       # nothing labelled yet: caught
    assert dress_house_shells(stage) == 4
    label_kit_item(item.GetPrim(), "garage_door")
    assert house_look_problems(stage) == []
    assert get_label(stage.GetPrimAtPath("/World/Lots/Lot_0002/House/Roof")) == ["roof"]
    assert stage.GetPrimAtPath("/World/Lots/Lot_0002/House/Walls").HasAPI(UsdPhysics.CollisionAPI)
    assert set(KIT_LABELS) == set(KIT)


def test_painted_parts_take_their_house_paint_and_the_rest_keep_their_own():
    """Each house's front door and shutters show its look's paints: the prototype's painted parts
    have no colour of their own and inherit the instance root's constant displayColor; trim,
    glass and knob keep theirs."""
    from neighborhood.house_looks import author_house_kits
    from neighborhood.kit_pieces import PAINTED
    p = stages(LayoutParams(seed=7), "houses")
    houses = p.houses[:6]
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    assert author_house_kits(stage, houses, p.params.storey_height) > 0
    seen = 0
    for h in houses:
        kit = stage.GetPrimAtPath(f"/World/Lots/Lot_{h.lot:04d}/House/Kit")
        for item in kit.GetChildren():
            piece = item.GetName().rsplit("_", 1)[0]
            want = {"front_door": h.look.door, "shutter": h.look.shutter, "shutter_panel": h.look.shutter}.get(piece)
            for mesh in Usd.PrimRange(item, Usd.TraverseInstanceProxies()):
                if not mesh.IsA(UsdGeom.Mesh):
                    continue
                pv = UsdGeom.PrimvarsAPI(mesh).FindPrimvarWithInheritance("displayColor")
                own = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("displayColor").HasAuthoredValue()
                assert own != (mesh.GetName() in PAINTED), (mesh.GetPath(), own)
                if want is not None and mesh.GetName() in PAINTED:
                    assert tuple(pv.Get()[0]) == pytest.approx(want, abs=1e-6), mesh.GetPath()
                    seen += 1
    assert seen > 0
def test_every_kit_mesh_has_authored_normals_and_its_faces_shade_flat():
    """Without authored normals a renderer smooths each point's normal over its faces and every flat
    panel shades like a pillow (Dec 7: glossy-looking garage doors). The pieces are axis-aligned
    bevelled boxes: every box side (an axis-aligned face) shades flat; only the narrow bevel faces
    between them blend into each other, which rounds the edges."""
    import numpy as np
    stage = Usd.Stage.CreateInMemory()
    protos = author_house_kit_prototypes(stage, KIT)
    meshes = [UsdGeom.Mesh(m) for proto in protos.values()
              for m in Usd.PrimRange(stage.GetPrimAtPath(str(proto)), Usd.PrimAllPrimsPredicate) if m.IsA(UsdGeom.Mesh)]
    assert meshes
    sides = 0
    for mesh in meshes:
        where = mesh.GetPath()
        assert mesh.GetNormalsInterpolation() == UsdGeom.Tokens.faceVarying, where
        n = np.array(mesh.GetNormalsAttr().Get())
        pts = np.array(mesh.GetPointsAttr().Get())
        idx = np.array(mesh.GetFaceVertexIndicesAttr().Get())
        assert len(n) == len(idx), where
        k = 0
        for count in mesh.GetFaceVertexCountsAttr().Get():
            p = pts[idx[k:k + count]]
            face = np.cross(p[1] - p[0], p[2] - p[0])
            area = np.linalg.norm(face)
            if area > 0 and np.max(np.abs(face / area)) > 0.999:                   # a box side
                assert np.all(np.abs(n[k:k + count] @ (face / area)) > 0.999), where   # sign follows orientation
                sides += 1
            k += count
    assert sides
