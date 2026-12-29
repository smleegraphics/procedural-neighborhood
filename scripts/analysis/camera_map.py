"""Top-down SVG of a lot's security cameras, from the plan (no export, no Houdini):
buildings, yard zones, walls and fences, each camera's frustum on the ground, and its
coverage samples (green = seen, red = hidden or out of frame).

    .venv/bin/python scripts/analysis/camera_map.py --seed 7 --lot 6 out.svg
    .venv/bin/python scripts/analysis/camera_map.py --seed 7 --lot 6 --lot 7 out.svg    # neighbours too
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from neighborhood.cameras import Obstacles, guarded_area, samples, seen  # noqa: E402
from neighborhood.houses import walled  # noqa: E402
from neighborhood.params import LayoutParams  # noqa: E402
from neighborhood.plan import plan_stages  # noqa: E402
from neighborhood.yards import solids  # noqa: E402

COLORS = {"FrontDoor": "#2563eb", "Drive": "#d97706", "SideYard": "#d97706", "Back": "#7c3aed"}
ZONE_FILL = {"Drive": "#d6d3d1", "Walk": "#e7e5e4", "Patio": "#e7e5e4", "PoolSurround": "#e5e7eb",
             "Pool": "#7dd3fc"}
FRUSTUM_REACH = 12.0     # metres of each frustum drawn along the ground


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--network", default="mainline")
    ap.add_argument("--lot", type=int, action="append", required=True)
    ap.add_argument("--margin", type=float, default=4.0)
    ap.add_argument("out")
    a = ap.parse_args()
    params = LayoutParams(seed=a.seed, road_network=a.network)
    plan = SimpleNamespace(**plan_stages(params,
                                         ("lots", "placements", "houses", "yards", "cameras")))
    lots = set(a.lot)
    obstacles = Obstacles(plan.houses, plan.yards, params)
    houses = {h.lot: h for h in plan.houses}
    yards = {y.lot: y for y in plan.yards}
    pls = {p.lot: p for p in plan.placements}
    land = shapely.union_all([shapely.Polygon(l.polygon) for l in plan.lots if l.id in lots])
    x0, y0, x1, y1 = land.buffer(a.margin).bounds
    s = 900 / max(x1 - x0, y1 - y0)
    pt = lambda x, y: f"{(x - x0) * s:.1f},{(y1 - y) * s:.1f}"
    poly = lambda coords, style: f'<polygon points="{" ".join(pt(x, y) for x, y in coords)}" {style}/>'
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{(x1 - x0) * s:.0f}" height="{(y1 - y0) * s:.0f}">',
           '<rect width="100%" height="100%" fill="#ecfccb"/>']
    for lot in sorted(lots):
        out.append(poly(next(l.polygon for l in plan.lots if l.id == lot), 'fill="none" stroke="#65a30d" stroke-dasharray="4 3"'))
        for z in yards[lot].zones:
            for p in z.polygons:
                out.append(poly(p, f'fill="{ZONE_FILL.get(z.name, "#d9f99d")}" stroke="#a3a3a3" stroke-width="0.5"'))
        for sol in solids(yards[lot]):
            if sol.name in {b.name for b in yards[lot].boundaries}:
                for o in sol.outlines:
                    out.append(poly(o, 'fill="#57534e"'))
        for g in shapely.get_parts(walled(houses[lot])):
            out.append(poly(g.exterior.coords, 'fill="#78716c" stroke="#292524"'))
    for c in plan.cameras:
        if c.lot not in lots:
            continue
        col = COLORS[c.name]
        m = np.array(c.matrix).reshape(4, 4)
        tan_h = c.aperture_mm[0] / 2 / c.focal_length_mm
        fwd = -m[2, :2] / np.linalg.norm(m[2, :2])
        side = np.array([-fwd[1], fwd[0]])
        o = np.array(c.position[:2])
        wedge = [o + FRUSTUM_REACH * (fwd + k * tan_h * side) / np.hypot(1, tan_h) for k in (-1, 1)]
        out.append(poly([o, *wedge], f'fill="{col}" fill-opacity="0.12" stroke="{col}" stroke-width="1.5"'))
        area = guarded_area(c.name, houses[c.lot], pls[c.lot], yards[c.lot])[1]
        pts = samples(area)
        ok = seen(c, pts, obstacles)
        for (x, y, _), v in zip(pts, ok):
            out.append(f'<circle cx="{(x - x0) * s:.1f}" cy="{(y1 - y) * s:.1f}" r="2.2" fill="{"#16a34a" if v else "#dc2626"}"/>')
        out.append(f'<line x1="{(o[0] - x0) * s:.1f}" y1="{(y1 - o[1]) * s:.1f}" x2="{(c.target[0] - x0) * s:.1f}" '
                   f'y2="{(y1 - c.target[1]) * s:.1f}" stroke="{col}" stroke-width="1.5" stroke-dasharray="5 3"/>')
        out.append(f'<circle cx="{(o[0] - x0) * s:.1f}" cy="{(y1 - o[1]) * s:.1f}" r="5" fill="{col}" stroke="white"/>')
        out.append(f'<text x="{(o[0] - x0) * s + 7:.1f}" y="{(y1 - o[1]) * s - 7:.1f}" font-family="sans-serif" '
                   f'font-size="13" fill="{col}">{c.name} {c.coverage:.0%} · clear {c.clear:.1f} m</text>')
    out.append("</svg>")
    Path(a.out).write_text("\n".join(out))


if __name__ == "__main__":
    main()
