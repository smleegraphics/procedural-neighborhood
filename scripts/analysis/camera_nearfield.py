"""How much of each security camera's frame is blocked close to the lens, and by what (no export,
no Houdini). The same measure as the planner's (cameras.near_blocked: one ray per cell of the
NEAR_RAYS grid over the frame, its first hit within NEAR_REACH), each ray blamed on the kind of
solid it hit:

- house: walls, roofs, gable ends, porches (houses.house_shells)
- yard: yard walls, fences, hedges, props (yards.solids)
- kit: the facade's kit items as their pieces' boxes (house_facades.kit_items + cameras.kit_triangles),
  also per piece (kit:coach_lantern, kit:window, ...: the Dec 8 note's 28 of 270 is kit:coach_lantern)
- details: chimneys, gutters, downspouts, trim (house_details.detail_shells)

The GPU session's depth pass (isaac/gpu_session/session_runner.py, the near-field filter) counts
the same thing in pixels, with the same limits (neighborhood.near_field). Run through ../heavy.sh:

    .venv/bin/python scripts/analysis/camera_nearfield.py --seeds 7 out/nearfield_7.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from neighborhood import house_geometry as hg  # noqa: E402
from neighborhood.cameras import _prism, _triangles, NEAR_RAYS, first_hit, frame_rays, kit_triangles, near_grid  # noqa: E402
from neighborhood.house_details import detail_shells  # noqa: E402
from neighborhood.house_facades import kit_items  # noqa: E402
from neighborhood.houses import house_shells, wall_boxes  # noqa: E402
from neighborhood.near_field import NEAR_BLOCK_MAX, NEAR_REACH  # noqa: E402
from neighborhood.params import LayoutParams  # noqa: E402
from neighborhood.plan import plan_stages  # noqa: E402
from neighborhood.yards import solids  # noqa: E402

SHARE = (NEAR_BLOCK_MAX, 0.20)   # thresholds reported: the planner's limit, and "badly blocked" (the Dec 8 note's)
KINDS = ("house", "yard", "kit", "details")


def _arr(tris) -> np.ndarray:
    return np.array(tris, dtype=float).reshape(-1, 3, 3)


def kind_triangles(h, yard, params) -> dict[str, np.ndarray]:
    """One lot's solids by kind, as cameras.Obstacles builds them all together; the kit also by
    piece ("kit:<piece>", whatever pieces the facade places), so a share can be blamed on one."""
    house = [t for fp, height, _, _ in wall_boxes(h) for t in _triangles(hg.box(fp, 0.0, height))]
    house += [t for *_, shell in house_shells(h) for t in _triangles(shell)]
    kit: dict[str, list] = {}
    for it in kit_items(h, params.storey_height):
        kit.setdefault(it.piece, []).extend(kit_triangles(it))
    details = [t for *_, shell in detail_shells(h, params.storey_height, params.seed) for t in _triangles(shell)]
    yd = [t for s in (solids(yard) if yard else []) for o in s.outlines for t in _prism(o, s.base, s.base + s.height)]
    return {"house": _arr(house), "yard": _arr(yd), "details": _arr(details),
            **{f"kit:{p}": _arr(t) for p, t in kit.items()}}


def measure(params: LayoutParams, cameras=None, rays: tuple[int, int] = NEAR_RAYS) -> list[dict]:
    """One row per camera: the share of its frame blocked within NEAR_REACH ("near"), and how much
    of that each kind of solid takes ("kit" is every piece's together). `cameras`: measure these
    (e.g. another version's mounts) against this plan's solids; default, this plan's own."""
    r = plan_stages(params, ("houses", "yards") if cameras is not None else ("houses", "yards", "cameras"))
    cameras = r["cameras"] if cameras is None else cameras
    yards = {y.lot: y for y in r["yards"]}
    by_lot = {h.lot: h for h in r["houses"]}
    lots = [kind_triangles(h, yards.get(h.lot), params) for h in r["houses"]]
    kinds = sorted({k for t in lots for k in t})                         # sorted: a stable blame order
    tris = {k: np.concatenate([t[k] for t in lots if k in t]) for k in kinds}   # every lot's: a fence may be the neighbour's
    lo, hi = {k: t.min(axis=1) for k, t in tris.items()}, {k: t.max(axis=1) for k, t in tris.items()}
    u, v = near_grid(rays)
    kit = np.array([k.startswith("kit:") for k in kinds])
    rows = []
    for c in cameras:
        o = np.array(c.position)
        d = frame_rays(c, u, v) * NEAR_REACH
        near_box = {k: ((lo[k] <= o + NEAR_REACH) & (hi[k] >= o - NEAR_REACH)).all(axis=1) for k in kinds}
        stack = np.stack([first_hit(o, d, tris[k][near_box[k]]) for k in kinds])
        first, who = stack.min(axis=0), stack.argmin(axis=0)
        near = first <= 1.0
        share = {k: round(float((near & (who == i)).mean()), 4) for i, k in enumerate(kinds)}
        rows.append({"lot": c.lot, "camera": c.name, "style": by_lot[c.lot].style, "height": c.position[2],
                     "near": round(float(near.mean()), 4), "kit": round(float((near & kit[who]).mean()), 4),
                     **{k: share.get(k, 0.0) for k in KINDS if k != "kit"},
                     **{k: v for k, v in share.items() if k.startswith("kit:")}})
    return rows


def summary(rows: list[dict], key: str) -> str:
    v = np.array([r.get(key, 0.0) for r in rows])
    over = ", ".join(f"{(v > s).sum()} > {s:.0%}" for s in SHARE)
    return f"{key:20s} {len(v)} cameras: {over}; worst {v.max():.0%}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="7", help="comma-separated")
    ap.add_argument("--network", default="mainline")
    ap.add_argument("out")
    a = ap.parse_args()
    out = {}
    for seed in (int(s) for s in a.seeds.split(",")):
        rows = measure(LayoutParams(seed=seed, road_network=a.network))
        out[seed] = rows
        print(f"seed {seed}:")
        pieces = sorted({k for r in rows for k in r if k.startswith("kit:")})
        for k in ("near", *KINDS, *pieces):
            print("  " + summary(rows, k))
        worst = sorted(rows, key=lambda r: -(r["kit"] + r["details"]))[:5]
        print("  worst kit+details: " + "; ".join(f"Lot_{r['lot']:04d} {r['camera']} {r['kit'] + r['details']:.0%}" for r in worst))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
