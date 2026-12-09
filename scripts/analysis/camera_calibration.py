"""Cameras v1 calibration: coverage and clear-lens numbers over many plans (no export, no Houdini).
Run through ../heavy.sh; prints a summary and writes every camera's numbers as JSON.

    .venv/bin/python scripts/analysis/camera_calibration.py --seeds 1-20 out/camera_calibration.json
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from neighborhood.cameras import CLEAR_MIN, COVERAGE_MIN, EAVE_CLEARANCE, check_cameras, coverage_misses, plan_cameras  # noqa: E402
from neighborhood.params import ROAD_NETWORKS, LayoutParams  # noqa: E402
from neighborhood.plan import plan_stages  # noqa: E402

THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1-20", help="first-last")
    ap.add_argument("out")
    a = ap.parse_args()
    first, last = (int(v) for v in a.seeds.split("-"))
    rows, problems, misses, seconds = [], [], [], []
    for network in ROAD_NETWORKS:
        for seed in range(first, last + 1):
            p = LayoutParams(seed=seed, road_network=network)
            r = plan_stages(p, ("placements", "houses", "yards", "trees"))
            t = time.perf_counter()
            cams = plan_cameras(r["placements"], r["houses"], r["yards"], r["trees"], p)
            seconds.append(time.perf_counter() - t)
            tops = {h.lot: min(p.camera_height, h.eave_height - EAVE_CLEARANCE) for h in r["houses"]}
            problems += [f"{network}-{seed} {m}" for m in check_cameras(r["houses"], cams, p)]
            misses += [f"{network}-{seed} {m}" for m in coverage_misses(cams)]
            rows += [{"plan": f"{network}-{seed}", "lot": c.lot, "name": c.name, "guards": "+".join(c.guards),
                      "coverage": c.coverage, "clear": c.clear, "area": c.guarded_area,
                      "lowered_m": round(tops[c.lot] - c.position[2], 2)} for c in cams]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"rows": rows, "problems": problems, "misses": misses}, indent=1))

    cov = np.array([r["coverage"] for r in rows])
    n_plans = len(ROAD_NETWORKS) * (last - first + 1)
    print(f"{n_plans} plans, {len(rows)} cameras; plan_cameras {np.mean(seconds):.2f} s mean, {max(seconds):.2f} s max")
    print(f"hard problems (block export): {len(problems)}")
    for m in problems[:20]:
        print("  ", m)
    print(f"clear lens: min {min(r['clear'] for r in rows):.2f} m (needs {CLEAR_MIN}); "
          f"mount lowered on {sum(r['lowered_m'] > 0 for r in rows)} cameras")
    print("coverage percentiles p1/p5/p10/p50:", " / ".join(f"{np.percentile(cov, q):.0%}" for q in (1, 5, 10, 50)))
    print("cameras below a threshold:", ", ".join(f"{t:.0%}: {(cov < t).sum()} ({(cov < t).mean():.1%})" for t in THRESHOLDS))
    by = collections.defaultdict(list)
    for r in rows:
        by[f"{r['name']} {r['guards']}"].append(r["coverage"])
    print(f"by camera and guarded zone (n, median, share below {COVERAGE_MIN:.0%}):")
    for k, v in sorted(by.items(), key=lambda kv: -len(kv[1])):
        v = np.array(v)
        print(f"  {k:32s} {len(v):5d}  {np.median(v):.0%}  {(v < COVERAGE_MIN).mean():.1%}")
    per_plan = collections.Counter(m.split()[0] for m in misses)
    print(f"misses per plan: max {max(per_plan.values(), default=0)} "
          f"(share {max((per_plan[k] / sum(r['plan'] == k for r in rows) for k in per_plan), default=0):.1%})")


if __name__ == "__main__":
    main()
