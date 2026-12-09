"""Model the house kit's pieces in Houdini and write each to assets/houses/kit/<piece>.usda.

    ../hython-v1-houses.sh scripts/assets/build_house_kit.py [--hip assets/houses/kit/build.hiplc]

Parts come from neighborhood.kit_pieces (tested Python): one point per part with its size, part
name and colour. Houdini models them: Copy to Points puts a unit box on each point, PolyBevel
rounds the edges so trim and panels catch the light, Normal writes cusped vertex normals (flat
faces shade flat), and SOP Import writes one mesh per part
(named by part, the future material slot) under /<piece>. Frame: Z-up, front +X, width along Y,
bottom-centre at the origin. Rebuild after changing kit_pieces or KIT; the export copies these
meshes into the scene (export.cook_house_kit_lop), so scenes don't depend on this folder.
"""
import sys
from pathlib import Path

import hou
from pxr import Sdf, Usd, UsdGeom

from neighborhood.house_facades import KIT
from neighborhood.kit_pieces import color, parts

OUT = Path("assets/houses/kit")
BEVEL = 0.004          # metres off every edge
CUSP_ANGLE = 40.0      # degrees: sharper edges (box sides, the bevel's 45° chamfers) keep separate normals

POINTS = '''
from neighborhood.kit_pieces import color, parts
node = hou.pwd(); geo = node.geometry(); piece = node.parent().name()
geo.addAttrib(hou.attribType.Point, "scale", (1.0, 1.0, 1.0))
geo.addAttrib(hou.attribType.Point, "Cd", (1.0, 1.0, 1.0))
geo.addAttrib(hou.attribType.Point, "name", "")
for b in parts(piece):
    pt = geo.createPoint()
    cx, cy, cz = (sum(b.x) / 2, sum(b.y) / 2, sum(b.z) / 2)
    pt.setPosition((cx, cz, -cy))                       # Z-up piece frame -> Houdini Y-up
    pt.setAttribValue("scale", (b.x[1] - b.x[0], b.z[1] - b.z[0], b.y[1] - b.y[0]))
    pt.setAttribValue("Cd", color(piece, b.part))
    pt.setAttribValue("name", b.part)
'''


def build(piece: str, obj: hou.Node, stage: hou.Node) -> Path:
    geo = obj.createNode("geo", piece)
    pts = geo.createNode("python", "parts")
    pts.parm("python").set(POINTS)
    unit = geo.createNode("box", "unit_box")
    copy = geo.createNode("copytopoints::2.0", "boxes")
    copy.setInput(0, unit); copy.setInput(1, pts)
    copy.parm("targetattribs").set(1)
    copy.parm("useapply1").set(1); copy.parm("applyto1").set(2); copy.parm("applyattribs1").set("Cd name")
    bevel = geo.createNode("polybevel::3.0", "round_edges")
    bevel.setInput(0, copy)
    bevel.parm("offset").set(BEVEL)
    # Cusped vertex normals: flat faces stay flat. Without authored normals a renderer smooths each
    # point's normal over its faces, so every panel shades like a pillow (read as glossy plastic).
    normals = geo.createNode("normal", "cusped_normals")
    normals.setInput(0, bevel)
    kind = normals.parm("type")
    kind.set(next(i for i, label in enumerate(kind.menuLabels()) if "Vert" in label))
    normals.parm("cuspangle").set(CUSP_ANGLE)
    zup = geo.createNode("xform", "zup"); zup.setInput(0, normals); zup.parm("rx").set(90)
    out = geo.createNode("null", "OUT"); out.setInput(0, zup)
    out.setDisplayFlag(True); out.setRenderFlag(True)
    geo.layoutChildren()

    imp = stage.createNode("sopimport", f"import_{piece}")
    imp.parm("soppath").set(out.path())
    imp.parm("pathprefix").set(f"/{piece}")
    imp.parm("enable_pathattr").set(1); imp.parm("pathattr").set("name")
    rop = stage.createNode("usd_rop", f"write_{piece}")
    rop.setInput(0, imp)
    path = (OUT / f"{piece}.usda").resolve()
    rop.parm("lopoutput").set(str(path))
    rop.parm("savestyle").set("flattenstage")     # one file per piece, no SOP layer beside it
    rop.render()
    if rop.errors():
        raise RuntimeError(f"{piece}: {rop.errors()}")
    # Stage metadata the writer doesn't set; and drop Houdini's own bookkeeping so rebuilds diff cleanly.
    layer = Sdf.Layer.FindOrOpen(str(path))
    layer.Reload(force=True)
    layer.defaultPrim = piece
    layer.customLayerData = {}
    layer.documentation = f"House kit piece {piece!r}, built by scripts/assets/build_house_kit.py from neighborhood.kit_pieces"
    layer.ClearStartTimeCode(); layer.ClearEndTimeCode(); layer.ClearFramesPerSecond()
    layer.timeCodesPerSecond = 60
    stage_ = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(stage_, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage_, 1.0)
    layer.Save()
    return path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    hou.hipFile.clear(suppress_save_prompt=True)
    obj = hou.node("/obj").createNode("subnet", "house_kit")
    stage = hou.node("/stage")
    for piece in sorted(KIT):
        print("wrote", build(piece, obj, stage))
    if "--hip" in sys.argv:
        hou.hipFile.save(sys.argv[sys.argv.index("--hip") + 1])


main()
