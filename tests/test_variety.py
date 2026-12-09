"""Shared variety: weighted (variant, finish) picks, seeded jitter, neighbours rarely match."""
import math
from collections import Counter

import pytest

from neighborhood.variety import Item, Pick, Spec, assign, instancer_arrays, orientation, prototype_name


def grid_items(kind="Maple", n=10, step=4.0, context=""):
    return [Item(f"{i}_{j}", kind, (i * step, j * step), context=context) for i in range(n) for j in range(n)]


def test_deterministic_and_stream_named():
    specs = {"Maple": Spec(3, 2, scale=(0.9, 1.1), lean_max_deg=4, repeat_radius=15)}
    items = grid_items()
    assert assign(7, "trees", items, specs) == assign(7, "trees", items, specs)
    assert assign(7, "trees", items, specs) != assign(7, "props", items, specs)
    assert assign(7, "trees", items, specs) != assign(8, "trees", items, specs)


def test_inserting_an_item_leaves_unlinked_items_unchanged():
    """Per-item streams: an extra item changes only items linked to it by a chain of
    same-kind neighbours within repeat_radius (here: none beyond its own cluster)."""
    specs = {"Maple": Spec(3, 2, scale=(0.9, 1.1), lean_max_deg=4, repeat_radius=8)}
    clusters = [Item(f"c{c}_{k}", "Maple", (c * 50.0 + k * 3.0, 0.0)) for c in range(5) for k in range(4)]
    base = dict(zip((it.key for it in clusters), assign(3, "t", clusters, specs)))
    extra = Item("new", "Maple", (101.0, 2.0))                 # joins cluster 2 only
    more = clusters[:9] + [extra] + clusters[9:]
    after = dict(zip((it.key for it in more), assign(3, "t", more, specs)))
    changed = sorted(k for k in base if base[k] != after[k])
    assert all(k.startswith("c2_") for k in changed), changed
    no_rule = {"Maple": Spec(3, 2, scale=(0.9, 1.1))}         # without the neighbour rule nothing else moves
    a = assign(3, "t", clusters, no_rule)
    b = assign(3, "t", more, no_rule)
    assert a == b[:9] + b[10:]


def test_keys_must_be_unique():
    with pytest.raises(ValueError, match="unique"):
        assign(1, "t", [Item("a", "Oak", (0, 0)), Item("a", "Oak", (5, 0))], {"Oak": Spec(1)})


def test_neighbours_differ_when_enough_pairs():
    # 6 pairs; at 10 m spacing a 15 m radius holds at most 4 earlier neighbours (raster order), so no repeats.
    specs = {"Maple": Spec(3, 2, repeat_radius=15)}
    items = grid_items(step=10.0)
    picks = assign(1, "t", items, specs)
    for i, (a, pa) in enumerate(zip(items, picks)):
        for b, pb in zip(items[:i], picks[:i]):
            if math.dist(a.position, b.position) < 15:
                assert (pa.variant, pa.finish) != (pb.variant, pb.finish), (a, b)


def test_fallback_uses_least_used_pairs():
    # 2 pairs, many items in one radius: usage stays balanced (least-used first).
    specs = {"Bin": Spec(2, 1, repeat_radius=100)}
    picks = assign(3, "t", [Item(str(i), "Bin", (i * 0.5, 0.0)) for i in range(40)], specs)
    counts = Counter(p.variant for p in picks)
    assert abs(counts[0] - counts[1]) <= 1


def test_zero_weight_never_picked_even_in_fallback():
    specs = {"Oak": Spec(3, 1, repeat_radius=100, variant_weights={"": [1, 0, 1]})}
    picks = assign(5, "t", [Item(str(i), "Oak", (i * 0.1, 0.0)) for i in range(60)], specs)
    assert {p.variant for p in picks} == {0, 2}


def test_all_zero_weights_raise():
    specs = {"Oak": Spec(2, 2, finish_weights={"old": [0, 0]})}
    assign(1, "t", [Item("a", "Oak", (0, 0))], specs)                # default context still fine
    with pytest.raises(ValueError, match="Oak.*old"):
        assign(1, "t", [Item("a", "Oak", (0, 0), context="old")], specs)


def test_weighted_frequencies_follow_context():
    specs = {"Fence": Spec(1, 3, finish_weights={"": [1, 1, 1], "old": [0.6, 0.3, 0.1]})}
    picks = assign(11, "t", [Item(str(i), "Fence", (i, 0.0), context="old") for i in range(6000)], specs)
    share = Counter(p.finish for p in picks)
    for f, w in enumerate([0.6, 0.3, 0.1]):
        assert abs(share[f] / 6000 - w) < 0.03, share
    default = Counter(p.finish for p in assign(11, "t", [Item(str(i), "Fence", (i, 0.0), context="new") for i in range(6000)], specs))
    assert all(abs(default[f] / 6000 - 1 / 3) < 0.03 for f in range(3)), default   # unknown context → ""


def test_jitter_ranges():
    specs = {"Box": Spec(1, yaw_jitter_deg=0, scale=(1.0, 1.0)),
             "Tree": Spec(1, yaw_jitter_deg=8, scale=(0.85, 1.15), lean_max_deg=4)}
    box = assign(2, "t", [Item("b", "Box", (0, 0), heading_deg=370.0)], specs)[0]
    assert (box.yaw_deg, box.scale, box.lean_deg) == (10.0, 1.0, 0.0)
    for p in assign(2, "t", [Item(str(i), "Tree", (i, 0), heading_deg=90.0) for i in range(500)], specs):
        assert 82 <= p.yaw_deg <= 98 and 0.85 <= p.scale <= 1.15 and 0 <= p.lean_deg <= 4


def test_bad_specs_and_kinds():
    with pytest.raises(ValueError):
        Spec(2, variant_weights={"": [1.0]})
    with pytest.raises(ValueError):
        Spec(0)
    with pytest.raises(ValueError, match="no variety spec"):
        assign(1, "t", [Item("p", "Pine", (0, 0))], {"Oak": Spec(1)})
    with pytest.raises(ValueError):
        prototype_name("Red Maple", 0, 0)
    assert prototype_name("Maple", 1, 0) == "Maple_v1_f0"


def _rotate(q, v):
    w, x, y, z = q
    u = (x, y, z)
    t = [2 * c for c in (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])]
    return tuple(v[i] + w * t[i] + (u[(i + 1) % 3] * t[(i + 2) % 3] - u[(i + 2) % 3] * t[(i + 1) % 3]) for i in range(3))


def test_orientation_yaw_then_lean():
    close = lambda a, b: all(abs(x - y) < 1e-9 for x, y in zip(a, b))
    p = Pick("A", 0, 0, yaw_deg=90, scale=1, lean_deg=0, lean_dir_deg=0)
    assert close(_rotate(orientation(p), (1, 0, 0)), (0, 1, 0))           # +X turns to +Y
    p = Pick("A", 0, 0, yaw_deg=0, scale=1, lean_deg=20, lean_dir_deg=90)
    s, c = math.sin(math.radians(20)), math.cos(math.radians(20))
    assert close(_rotate(orientation(p), (0, 0, 1)), (0, s, c))           # top leans towards +Y
    p = Pick("A", 0, 0, yaw_deg=90, scale=1, lean_deg=20, lean_dir_deg=0)
    assert close(_rotate(orientation(p), (0, 0, 1)), (s, 0, c))           # lean direction is world space


def test_instancer_arrays_match_usd():
    """The arrays give the intended transforms when authored on a real PointInstancer."""
    pxr = pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom, Vt
    picks = [Pick("Maple", 1, 0, 90, 1.2, 0, 0), Pick("Maple", 0, 1, 0, 0.8, 20, 0)]
    protos = [prototype_name("Maple", v, f) for v in range(2) for f in range(2)]
    idx, ori, sca = instancer_arrays(picks, protos)
    assert idx == [protos.index("Maple_v1_f0"), protos.index("Maple_v0_f1")]
    stage = Usd.Stage.CreateInMemory()
    pi = UsdGeom.PointInstancer.Define(stage, "/I")
    targets = [UsdGeom.Xform.Define(stage, f"/I/P/{n}").GetPath() for n in protos]
    pi.CreatePrototypesRel().SetTargets(targets)
    pi.CreateProtoIndicesAttr(Vt.IntArray(idx))
    pi.CreatePositionsAttr(Vt.Vec3fArray([Gf.Vec3f(0, 0, 0)] * 2))
    pi.CreateOrientationsAttr(Vt.QuathArray([Gf.Quath(q[0], *q[1:]) for q in ori]))
    pi.CreateScalesAttr(Vt.Vec3fArray([Gf.Vec3f(*s) for s in sca]))
    xs = pi.ComputeInstanceTransformsAtTime(Usd.TimeCode.Default(), Usd.TimeCode.Default())
    tip = xs[0].Transform(Gf.Vec3d(1, 0, 0))
    assert (tip - Gf.Vec3d(0, 1.2, 0)).GetLength() < 2e-3              # yaw 90, scale 1.2 (quath precision)
    top = xs[1].Transform(Gf.Vec3d(0, 0, 1))
    s, c = math.sin(math.radians(20)), math.cos(math.radians(20))
    assert (top - Gf.Vec3d(0.8 * s, 0, 0.8 * c)).GetLength() < 2e-3   # lean 20 deg towards +X
    with pytest.raises(ValueError):
        instancer_arrays([Pick("Oak", 0, 0, 0, 1, 0, 0)], protos)
