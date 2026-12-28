"""Streets v1 HDA edits (re-runnable): road meshes carry the ground-look primvars.

    ../hython-<worktree>.sh scripts/edits/streets_road_surface.py

1. nbhd::streets: one attribcreate `road_tags` between drop_point_class and OUT_surface, in free
   space (no existing node moves). It sets prim string attributes surface="road", zone="Road" on
   every road mesh (swept roads, cul-de-sac and joint discs, curb returns), so usd_looks.dress_ground
   gives the whole pavement its asphalt material, label and collider, like any ground piece.
2. nbhd::usd_export: import_roads brings in `surface` and `zone`.
3. nbhd::usd_export: one Python LOP `road_looks` between matte and layout_layer, in free space, reading only the ROADS input
   (export.cook_dressing_lop, the same code as ground_looks): roads are imported on the layout
   branch, which ground_looks never sees, so they need their own dressing step.
Idempotent: running it again changes nothing. Saves both HDAs in this checkout.
"""
import hou

TAGS = (("surface", "road"), ("zone", "Road"))


def streets() -> None:
    n = hou.node("/obj").createNode("geo").createNode("nbhd::streets")
    n.allowEditingOfContents()
    drop, out = n.node("drop_point_class"), n.node("OUT_surface")
    t = n.node("road_tags")
    if t is None:
        t = n.createNode("attribcreate::2.0", "road_tags")
        t.setPosition(hou.Vector2(drop.position()[0] - 2.5, (drop.position()[1] + out.position()[1]) / 2 - 0.6))
    t.parm("numattr").set(len(TAGS))
    for i, (name, value) in enumerate(TAGS, 1):
        t.parm(f"name{i}").set(name)
        t.parm(f"class{i}").set("primitive")
        t.parm(f"type{i}").set("index")          # string
        t.parm(f"string{i}").set(value)
    t.setComment("Ground-look primvars: the pavement is one ground surface (usd_looks.dress_ground)")
    t.setInput(0, drop)
    if out.inputs()[0] == drop:                  # first run; later edits insert after road_tags
        out.setInput(0, t)
    n.type().definition().updateFromNode(n)
    print("streets saved; OUT_surface <-", out.inputs()[0].name())


def export() -> None:
    hou.hipFile.load("houdini/neighborhood.hiplc", suppress_save_prompt=True, ignore_load_warnings=True)
    ex = next(n for n in hou.node("/").allSubChildren() if n.type().name().startswith("nbhd::usd_export"))
    ex.allowEditingOfContents()
    src = ex.node("stage/import_roads")
    attribs = src.parm("attribs").eval().split()
    attribs += [a for a, _ in TAGS if a not in attribs]
    src.parm("attribs").set(" ".join(attribs))
    matte, layer = ex.node("stage/matte"), ex.node("stage/layout_layer")
    looks = ex.node("stage/road_looks")
    if looks is None:
        looks = ex.node("stage").createNode("pythonscript", "road_looks")
        looks.setPosition(hou.Vector2(matte.position()[0] + 2.5, (matte.position()[1] + layer.position()[1]) / 2))
    looks.parm("python").set("# Materials, labels and colliders on the road meshes; the code lives in the tested package.\n"
                             "from neighborhood_houdini import export\n"
                             "export.cook_dressing_lop(hou.pwd(), \"ROADS\")\n")
    looks.setComment("Asphalt, label road and a collider on every road mesh (usd_looks.dress_ground)")
    looks.setInput(0, matte)
    layer.setInput(0, looks)
    ex.type().definition().updateFromNode(ex)
    print("usd_export saved; import_roads attribs:", src.parm("attribs").eval(),
          "| layout_layer <-", layer.inputs()[0].name(), "<-", looks.inputs()[0].name())


streets()
export()
