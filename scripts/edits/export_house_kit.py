"""Add the house kit to nbhd::usd_export (Houses v1 step 4). Idempotent: run it again after taking
another branch's export HDA in a merge (board rule 12b), then run check_layout.

    ../hython-v1-houses.sh scripts/edits/export_house_kit.py [--save]

Adds one Python LOP, `house_kit`, between import_houses and homes_layer (export.cook_house_kit_lop),
in free space to the right of homes_layer, and makes import_houses bring in the houses' `house_surface`
prim attribute (step 6: materials per surface). Moves nothing. Without --save it only cooks and reports.
"""
import sys

import hou

HIP = "houdini/neighborhood.hiplc"
CODE = ("# Windows, shutters and doors as instances of the house kit (neighborhood.house_facades).\n"
        "from neighborhood_houdini import export\nexport.cook_house_kit_lop(hou.pwd())\n")

hou.hipFile.load(HIP, suppress_save_prompt=True, ignore_load_warnings=True)
ex = next(n for n in hou.node("/").allSubChildren() if n.type().name().startswith("nbhd::usd_export"))
ex.allowEditingOfContents()
stage = ex.node("stage")
before = {c.path(): tuple(c.position()) for c in ex.allSubChildren()}
src, layer = stage.node("import_houses"), stage.node("homes_layer")
attribs = [a for a in src.parm("attribs").eval().split() if a != "surface"]   # an earlier draft used `surface`
if "house_surface" not in attribs:               # wall | trim | roof per face (house_looks)
    attribs.append("house_surface")
src.parm("attribs").set(" ".join(attribs))
kit = stage.node("house_kit") or stage.createNode("pythonscript", "house_kit")
kit.parm("python").set(CODE)
kit.setInput(0, src)
layer.setInput(0, kit)
if kit.path() not in before:
    kit.setPosition(layer.position() + hou.Vector2(2.5, 0.85))
kit.setComment("Windows, shutters, doors: instanceable references to the kit's class prims")
moved = [p for p, xy in before.items() if hou.node(p) and tuple(hou.node(p).position()) != xy]
assert not moved, f"moved: {moved}"
layer.cook(force=True)
errs = [(n.path(), n.errors()) for n in (kit, layer) if n.errors()]
print("house_kit", "added" if kit.path() not in before else "updated", "| import_houses attribs:",
      src.parm("attribs").eval(), "| errors:", errs or "none")
if "--save" in sys.argv:
    d = ex.type().definition()
    d.updateFromNode(ex)
    d.save(d.libraryFilePath(), ex)
    print("saved", d.libraryFilePath())
