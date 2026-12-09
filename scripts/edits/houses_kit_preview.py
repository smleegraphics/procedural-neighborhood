"""nbhd::houses: bevel the kit library before it's copied onto the items, so the viewport preview
matches the modelled USD pieces (scripts/assets/build_house_kit.py). Idempotent; moves nothing.

    ../hython-v1-houses.sh scripts/edits/houses_kit_preview.py [--save]
"""
import sys

import hou

hou.hipFile.load("houdini/neighborhood.hiplc", suppress_save_prompt=True, ignore_load_warnings=True)
h = next(n for n in hou.node("/").allSubChildren() if n.type().name().startswith("nbhd::houses"))
h.allowEditingOfContents()
before = {c.path(): tuple(c.position()) for c in h.allSubChildren()}
lib, copy = h.node("kit_library"), h.node("copy_kit")
bevel = h.node("kit_bevel") or h.createNode("polybevel::3.0", "kit_bevel")
bevel.setInput(0, lib)
bevel.parm("offset").set(0.004)          # as scripts/assets/build_house_kit.py
copy.setInput(0, bevel)
if bevel.path() not in before:
    bevel.setPosition(lib.position() + hou.Vector2(0.0, -0.8))
bevel.setComment("Round the parts' edges, as the modelled USD pieces")
lib.setComment("The kit's pieces from neighborhood.kit_pieces: one box per part, prim kit/part/Cd")
moved = [p for p, xy in before.items() if hou.node(p) and tuple(hou.node(p).position()) != xy]
assert not moved, f"moved: {moved}"

g = h.geometry(1)
lg = bevel.geometry()
print("library prims", len(lg.prims()), "kit instances", len(g.prims()),
      "errors", [(n.name(), n.errors()) for n in h.children() if n.errors()] or "none")
if "--save" in sys.argv:
    d = h.type().definition()
    d.updateFromNode(h)
    d.save(d.libraryFilePath(), h)
    print("saved")
