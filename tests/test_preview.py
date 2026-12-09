"""Preview mode (NBHD Streets' Detail): the tree stand-ins, and the hip's Preview / Full Build switch."""
import json
import textwrap
from collections import Counter
from pathlib import Path

import pytest
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from conftest import stages
from houdini_run import HAVE_HYTHON, run_hython
from neighborhood.params import LayoutParams
from neighborhood.preview import STAND_IN_SIZE, stand_in_shape, tree_stand_ins

HIP = Path(__file__).resolve().parents[1] / "houdini" / "neighborhood.hiplc"


def _stand_ins(**changes):
    p = LayoutParams(seed=7).replace(**changes)
    r = stages(p, "lots")
    return r, tree_stand_ins(r.net, r.lots, p)


def test_tree_stand_ins_are_repeatable_stay_off_lots_and_follow_the_tree_settings():
    r, trees = _stand_ins()
    assert trees == _stand_ins()[1]
    lots = unary_union([Polygon(lot.polygon) for lot in r.lots])
    assert not [t for t in trees if t.kind == "woods" and lots.contains(Point(t.position))]
    n = Counter(t.kind for t in trees)
    assert n["woods"] > 0 and n["street"] > 0
    sparse = Counter(t.kind for t in _stand_ins(woods_spacing=14.0, street_tree_share=0.2)[1])
    assert sparse["woods"] < n["woods"] / 2 and sparse["street"] < n["street"] / 2


@pytest.mark.parametrize("kind", sorted(STAND_IN_SIZE))
def test_tree_stand_in_shape_is_a_closed_solid_standing_on_the_ground(kind):
    """The preview tree reads as a tree: a closed mesh (every edge shared by exactly two faces,
    wound outward, so positive volume) from the ground to the tree's height, no wider than
    its crown, with a trunk and a crown."""
    pts, counts, idx, parts = stand_in_shape(kind)
    diameter, height, _, _ = STAND_IN_SIZE[kind]
    faces, at = [], 0
    for n in counts:
        faces.append(idx[at:at + n]); at += n
    edges = Counter((f[i], f[(i + 1) % len(f)]) for f in faces for i in range(len(f)))
    assert all(c == 1 and edges[(b, a)] == 1 for (a, b), c in edges.items())
    volume = 0.0
    for f in faces:
        for i in range(1, len(f) - 1):
            (ax, ay, az), (bx, by, bz), (cx, cy, cz) = pts[f[0]], pts[f[i]], pts[f[i + 1]]
            volume += (ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)) / 6
    assert volume > 0
    zs = [z for _, _, z in pts]
    assert min(zs) == 0 and abs(max(zs) - height) < 1e-9
    assert max((x * x + y * y) ** 0.5 for x, y, _ in pts) <= diameter / 2 + 1e-9
    assert set(parts) == {"trunk", "crown"}


@pytest.mark.houdini
@pytest.mark.skipif(not HAVE_HYTHON, reason="Houdini (hython) not installed")
def test_preview_draws_proxies_skips_the_full_build_and_cannot_be_written():
    """The demo hip opens in Preview: a seed change cooks only the preview SOPs and the cheap
    full ones (no yard, trees, cars or surroundings plan), the export refuses it, and Cook Full
    Build gives the same geometry as a scene opened in Full Build."""
    code = textwrap.dedent(f"""
        import json, hou
        hou.hipFile.load({str(HIP)!r}, suppress_save_prompt=True, ignore_load_warnings=True)
        net = hou.node("/obj/neighborhood"); st = net.node("streets"); merge = net.node("preview")
        out = {{"detail": st.parm("detail").evalAsString()}}
        st.parm("seed").set(8)
        geo = merge.geometry()
        out["errors"] = [e for n in net.children() if n.name() != "usd_export" for e in n.errors()]
        out["full_cooked"] = sorted(n.name() for n in net.children()
                                    if n.node("plan") is not None and n.node("plan").cookCount() > 0)
        out["names"] = sorted({{p.attribValue("name").split("/")[0] for p in geo.prims()}} - {{""}})[:3]
        out["stand_ins"] = sum(1 for p in geo.prims() if p.attribValue("name").startswith("Preview/TreeStandIns/")) \
            // {len(stand_in_shape("woods")[1])}     # faces per stand-in tree
        from neighborhood_houdini import export
        try:
            export.check_inputs(net.node("usd_export")); out["refused"] = ""
        except hou.Error as e:
            out["refused"] = str(e)
        st.parm("cook_full").pressButton()
        out["after_button"] = st.parm("detail").evalAsString()
        full = merge.geometry()
        out["full_prims"] = len(full.prims())
        out["full_stand_ins"] = sum(1 for p in full.prims() if p.attribValue("name").startswith("Preview/"))
        print("RESULT", json.dumps(out))
    """)
    run = run_hython(["-c", code])
    assert run.returncode == 0, run.stdout + run.stderr
    r = json.loads(next(l for l in run.stdout.splitlines() if l.startswith("RESULT"))[7:])
    assert r["detail"] == "preview" and r["errors"] == [], r
    assert set(r["full_cooked"]) <= {"lots", "house_placement", "cameras", "environment"}, r["full_cooked"]
    assert r["stand_ins"] > 0, r
    assert len(stand_in_shape("woods")[1]) == len(stand_in_shape("street")[1])   # so faces // per-tree counts trees
    assert "Preview" in r["refused"], r["refused"]
    assert r["after_button"] == "full" and r["full_stand_ins"] == 0 and r["full_prims"] > 10 * r["stand_ins"], r


@pytest.mark.houdini
@pytest.mark.skipif(not HAVE_HYTHON, reason="Houdini (hython) not installed")
def test_the_viewport_stage_shows_the_preview_without_errors_or_full_build_parts():
    """Sam's display node is the export's LOP stage. In Preview it must cook without errors and
    show the proxies (roads, house boxes, tree stand-ins), with none of the parts that need the
    full build's plans: no cars, people, surroundings or cameras (they need the yard layout and
    traffic, the seconds Preview exists to skip), no yard dressing, and no unnamed prims at /World."""
    code = textwrap.dedent(f"""
        import json, hou
        hou.hipFile.load({str(HIP)!r}, suppress_save_prompt=True, ignore_load_warnings=True)
        net = hou.node("/obj/neighborhood"); st = net.node("streets")
        disp = net.node("usd_export/stage").displayNode()
        out = {{"detail": st.parm("detail").evalAsString(), "display": disp.name()}}
        st.parm("seed").set(8)
        try:
            disp.cook(force=False)
        except hou.OperationFailed:
            pass
        out["errors"] = [n.path() + ": " + " ".join(n.errors())[:200]
                         for n in net.allSubChildren() if n.errors()]
        stage = disp.stage()
        out["top"] = sorted({{str(p.GetPath()).split("/")[2] for p in stage.Traverse()
                              if str(p.GetPath()).count("/") >= 2}})
        from pxr import UsdGeom
        inst = UsdGeom.PointInstancer(stage.GetPrimAtPath("/World/Vegetation/Trees/PreviewStandIns"))
        out["stand_ins"] = len(inst.GetPositionsAttr().Get() or []) if inst else 0
        out["uncoloured"] = [str(p.GetPath()) for p in stage.Traverse()
                             if p.IsA(UsdGeom.Mesh) and str(p.GetPath()).startswith(("/World/Roads", "/World/PreviewBlocks"))
                             and not UsdGeom.PrimvarsAPI(p).GetPrimvar("displayColor").HasAuthoredValue()][:3]
        out["dressing"] = [str(p.GetPath()) for p in stage.Traverse() if p.GetName() == "Dressing"][:3]
        import time
        gl = net.node("usd_export/stage/ground_looks")
        t = time.perf_counter(); gl.cook(force=True); out["ground_looks_s"] = time.perf_counter() - t
        out["cameras"] = len(net.node("cameras").geometry().prims())
        print("RESULT", json.dumps(out))
    """)
    run = run_hython(["-c", code])
    assert run.returncode == 0, run.stdout + run.stderr
    r = json.loads(next(l for l in run.stdout.splitlines() if l.startswith("RESULT"))[7:])
    assert r["detail"] == "preview" and r["errors"] == [], r
    assert r["stand_ins"] > 0 and r["cameras"] == 0, r
    assert r["uncoloured"] == [], r["uncoloured"]
    # No yard dressing in Preview: ground_looks skips the yards plan and the props/boundaries it
    # would author (7 s of a 13 s cook on seed 7 -> 8 before, Dec 6; 0.0 s after).
    assert r["dressing"] == [] and r["ground_looks_s"] < 1.0, r
    assert not set(r["top"]) & {"Traffic", "Pedestrians", "Surroundings"}, r["top"]
    assert not [t for t in r["top"] if t.startswith("mesh_")], r["top"]
