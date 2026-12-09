"""Streets HDA edit (re-runnable): the swept road ribbon is clipped at the map edge, and every
ribbon point takes the road's height at its own position.

    ../hython-<worktree>.sh scripts/edits/streets_map_clip.py

A road that leaves the map is written running on past the edge (streets.surface_points, in
sops.write_streets), so its ribbon crosses the edge whatever the exit's slant; four Clip SOPs cut
it flush along x = +-map_half_x and plan y = +-map_half_y (Houdini -Z), the detail attributes
write_streets puts on the plan. lots.road_surface does the same in the tested Python.

Inside nbhd::streets, new nodes only, in free space left of road_surface (no existing node moves;
one existing wire changes: the `surface` merge's first input reads `map_clip_south` instead of
`road_surface`):

    road_surface - map_clip_east - map_clip_west - map_clip_north - map_clip_south - road_heights - surface

road_heights (Python SOP, sops.cook_road_heights): the sweep keeps each cross-section level at its
centreline point's height; where a road crosses the edge rise at a slant, one side sat up to
~16 mm off grade.road_z, and off the ring extensions' height (grade.RING_ROAD_Z) at the map edge.

The two detail attributes ride on to OUT_surface like the plan's other detail attributes
(layout_params, ...): the export's import_roads imports only the attributes it lists.
Idempotent: running it again changes nothing. Saves the HDA in this checkout, then checks the
cooked ribbon lies inside the map at seed 7.
"""
import hou

HDA = "nbhd::streets"
# (name, outward direction in Houdini space, detail attribute holding the distance)
SIDES = (("map_clip_east", (1, 0, 0), "map_half_x"), ("map_clip_west", (-1, 0, 0), "map_half_x"),
         ("map_clip_north", (0, 0, -1), "map_half_y"), ("map_clip_south", (0, 0, 1), "map_half_y"))
DETAIL = "map_half_x map_half_y"


def main() -> None:
    n = hou.node("/obj").createNode("geo").createNode(HDA)
    n.allowEditingOfContents()
    sweep, merge, drop = n.node("road_surface"), n.node("surface"), n.node("drop_point_class")
    x0, y0 = sweep.position()[0] - 2.5, sweep.position()[1]          # a free column left of the sweep
    prev = sweep
    for i, (name, d, attrib) in enumerate(SIDES):
        c = n.node(name)
        if c is None:
            c = n.createNode("clip::2.0", name)
            c.setPosition(hou.Vector2(x0, y0 - 0.7 * (i + 1)))
        c.parm("clipop").set("below")              # keep what lies behind the plane (inside the map)
        c.parm("dirtype").set("direction")
        for k, v in zip(("dirx", "diry", "dirz"), d):
            c.parm(k).set(v)
        c.parm("dist").setExpression(f'detail("../plan", "{attrib}", 0)')
        c.setInput(0, prev)
        prev = c
    h = n.node("road_heights")
    if h is None:
        h = n.createNode("python", "road_heights")
        h.setPosition(hou.Vector2(x0, y0 - 0.7 * (len(SIDES) + 1)))
    h.parm("python").set("# Each ribbon point at the road's height there (grade.road_z); the code lives in the tested package.\n"
                         "from neighborhood_houdini import sops\n"
                         "sops.cook_road_heights(hou.pwd())\n")
    h.setComment("Ribbon points at the road's own height (a level sweep sat off it at slanted edge exits)")
    h.setInput(0, prev)
    prev = h
    n.node(SIDES[0][0]).setComment("A road leaving the map runs on past it (write_streets); "
                                   "these cut its ribbon flush along the map edge")
    if merge.inputs()[0] != prev:
        merge.setInput(0, prev)
    dtl = drop.parm("dtldel")             # an earlier draft deleted them here (only on the road path)
    dtl.set(" ".join(a for a in dtl.eval().split() if a not in DETAIL.split()))
    n.type().definition().updateFromNode(n)
    print("saved", n.type().definition().libraryFilePath())

    # Check: the clipped ribbon stays inside the map (the HDA's default plan), every point on the
    # road's surface, and the points on the map edge at the ring extensions' height.
    h.cook(force=True)
    b = h.geometry().boundingBox()
    plan = n.node("plan").geometry()
    hx, hy = plan.attribValue("map_half_x"), plan.attribValue("map_half_y")
    before = sweep.geometry().boundingBox()
    print(f"ribbon before clip x {before.minvec()[0]:.2f}..{before.maxvec()[0]:.2f} z {before.minvec()[2]:.2f}..{before.maxvec()[2]:.2f}")
    print(f"ribbon after clip  x {b.minvec()[0]:.2f}..{b.maxvec()[0]:.2f} z {b.minvec()[2]:.2f}..{b.maxvec()[2]:.2f} (map +-{hx}, +-{hy})")
    assert b.maxvec()[0] <= hx + 1e-4 and b.minvec()[0] >= -hx - 1e-4
    assert b.maxvec()[2] <= hy + 1e-4 and b.minvec()[2] >= -hy - 1e-4
    import numpy as np
    from neighborhood.grade import road_z
    from neighborhood.grade import RING_ROAD_Z
    p = np.asarray(h.geometry().pointFloatAttribValues("P"), dtype=float).reshape(-1, 3)
    off = np.abs(p[:, 1] - road_z((hx, hy), p[:, 0], -p[:, 2])).max()
    edge = (np.abs(np.abs(p[:, 0]) - hx) < 1e-3) | (np.abs(np.abs(p[:, 2]) - hy) < 1e-3)
    gap = np.abs(p[edge, 1] - RING_ROAD_Z).max()
    print(f"ribbon off road_z: max {off * 1000:.3f} mm; {edge.sum()} points on the map edge, max gap to the extensions {gap * 1000:.3f} mm")
    assert off < 1e-4 and gap <= 1e-3
    print("OK: clipped inside the map, every point on the road surface, flush with the extensions")


main()
