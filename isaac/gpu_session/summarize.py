"""Read the GPU session's results (fetched to the Mac) and print the numbers the decisions need
(docs/internal/GPU_SESSION_RUNBOOK.md §4) plus the website's four Isaac tiles (metrics.json).

    python3 isaac/gpu_session/summarize.py out/gpu_session/results [--write]

Pure Python, no pxr. Validity rule for frame time: sync_ms counts only if the empty-stage control in the same
launch is < half of the scene's number AND hiding the map trees moved it by > 10 % (L1 ablate); otherwise the
summary says INVALID and falls back to naming rep_ms (Replicator, session-5 method) as an upper bound.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def load(d: Path) -> dict:
    out = {}
    for f in sorted(d.glob("*/results.json")):
        out[f.parent.name] = json.loads(f.read_text())
    return out


def p50_at(launch: dict, view: str, aa="dlss_perf", res=(1280, 720)):
    rows = launch.get("results", {}).get("fps", {}).get("rows", [])
    r = next((r for r in rows if r.get("view") == view and r.get("aa") == aa and tuple(r.get("res", ())) == tuple(res)), None)
    return r


def main() -> int:
    d = Path(sys.argv[1])
    R = load(d)
    if not R:
        print(f"no */results.json under {d}")
        return 1
    lines = ["| Launch | open s | GPU MiB after open | empty ms | drive view sync p50 ms (fps) | GPU util % | rep ms | red | verdict |",
             "|---|---|---|---|---|---|---|---|---|"]
    tiles = {}
    for name, L in R.items():
        res = L.get("results", {})
        o, c = res.get("open", {}), res.get("control", {})
        row = p50_at(L, "lot_drive") or p50_at(L, "street_t")
        empty = c.get("empty", {}).get("sync_ms_p50")
        valid = bool(row and empty and empty < 0.5 * row["sync_ms_p50"])
        look = res.get("look", {})
        lines.append(f"| {name} | {o.get('open_s', '-')} | {o.get('gpu_mem_after_open_mib', '-')} | {empty or '-'} | "
                     f"{row['sync_ms_p50'] if row else '-'} ({row['sync_fps'] if row else '-'}) | "
                     f"{row.get('gpu_util_mean') if row else '-'} | {row.get('rep_ms') if row else '-'} | "
                     f"{'none' if look.get('pass_no_red') else 'CHECK' if look else '-'} | "
                     f"{'ok' if valid else 'fps INVALID (control too close)' if row else 'no fps'} |")
        if name.startswith("L1"):
            ab = res.get("ablate", {})
            tiles = {"fps": row and row["sync_fps"], "fps_valid": valid and ab.get("sync_ms_responds_to_trees", False),
                     "gpu_memory_gib": o.get("gpu_mem_after_open_mib") and round(o["gpu_mem_after_open_mib"] / 1024, 1),
                     "load_time_s": o.get("open_s"), "gpu": c.get("gpu"), "res": "1280x720, DLSS performance"}
    if "L0_cold" in R and tiles.get("load_time_s"):
        cold = R["L0_cold"]["results"].get("open", {}).get("open_s")
        tiles["compile_time_s"] = cold and round(cold - tiles["load_time_s"], 1)
    print("\n".join(lines))
    for name, L in R.items():
        ab = L.get("results", {}).get("ablate")
        if ab:
            print(f"\n{name} ablation (sync p50 ms, lot_drive / overview); trees move it: {ab.get('sync_ms_responds_to_trees')}")
            by = {}
            for r in ab.get("rows", []):
                by.setdefault(r["hidden"], {})[r["view"]] = r["sync_ms_p50"]
            for k, v in by.items():
                print(f"  {k:12} {v}")
        pe = L.get("results", {}).get("people")
        if pe:
            print(f"\n{name} people: pass={pe.get('pass')} upright {pe.get('upright_boxes')}/{pe.get('boxes')}, "
                  f"shape changes {pe.get('shape_changes')}; posed fallback red {pe.get('posed_fallback_red_share')}")
        ni = L.get("results", {}).get("night")
        if ni:
            print(f"\n{name} night: pools={ni.get('night_pools')} moon={ni.get('moon')} tonemap={ni.get('tonemap')} no red={ni.get('pass_no_red')}")
        do = L.get("results", {}).get("dome")
        if do:
            print(f"\n{name} dome swap: {do}")
    print("\nwebsite tiles:", json.dumps(tiles, indent=1))
    if "--write" in sys.argv:
        (d / "metrics.json").write_text(json.dumps(tiles, indent=2))
        print(f"wrote {d / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
