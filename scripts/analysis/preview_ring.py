"""Draw the map's streets and the ring round it (streets.plan_ring_streets) as SVG, without Houdini.

    .venv/bin/python scripts/analysis/preview_ring.py --seed 7 --reach 400 -o out/ring-7.svg [--lots]

Ring blocks are tinted by pattern, the map rectangle is outlined, frame roads (continuations,
loops, radials) are drawn darker than local streets, and turnarounds are discs. --lots adds the
ring's lots from plan_lots, clipped to outside the map as surroundings does.

It also prints, per continuation, the distance along it from the map edge to where it crosses
the first loop (through traffic turns along the loop there).
"""
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "python"))

from shapely.geometry import box  # noqa: E402
from shapely.geometry import Polygon  # noqa: E402

from neighborhood.params import ROAD_NETWORKS, LayoutParams  # noqa: E402
from shapely.geometry import LineString  # noqa: E402

from neighborhood.streets import edge_ends, plan_ring_streets, plan_streets  # noqa: E402

TINT = {"culdesac": "#d9b26f", "loop": "#8fb0c9", "crescent": "#c995ad", "grid": "#b4b49c",
        "estate": "#9fc38f", "green": "#4f7a45", "frontage": "#8a8a8a"}


def loop_distances(net, ring) -> list[tuple]:
    """(continuation road id, map road id, end, side, metres from the map edge to the first loop)."""
    ends = edge_ends(net)
    loop = LineString(ring.roads[len(ends)].points)       # the first loop follows the continuations
    out = []
    for e, rd in zip(ends, ring.roads):
        line = LineString(rd.points)
        out.append((rd.id, e.road, e.end, "SENW"[e.side], line.project(line.intersection(loop))))
    return out


def svg(params: LayoutParams, reach: float, lots: bool = False) -> str:
    net = plan_streets(params)
    ring = plan_ring_streets(net, params, reach)
    for rid, src, end, side, d in loop_distances(net, ring):
        print(f"seed {params.seed} continuation {rid} (map road {src} end {end}, {side}): {d:.2f} m to the first loop")
    W, D = ring.width, ring.depth

    def pts(p):
        return " ".join(f"{x + W / 2:.1f},{D / 2 - y:.1f}" for x, y in p)

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:.0f} {D:.0f}" width="{W:.0f}" '
         f'height="{D:.0f}" style="background:#26301f;font:14px sans-serif">',
         f'<rect width="{W:.0f}" height="{D:.0f}" fill="#26301f"/>']
    for b in ring.blocks:
        o.append(f'<polygon points="{pts(b.polygon)}" fill="{TINT[b.pattern]}" opacity=".35" '
                 f'stroke="#000" stroke-width="1"/>')
    for b in net.blocks:
        o.append(f'<polygon points="{pts(b.polygon)}" fill="{TINT[b.pattern]}" opacity=".6"/>')
    if lots:
        from neighborhood.lots import plan_lots
        inside = box(-net.width / 2, -net.depth / 2, net.width / 2, net.depth / 2)
        for lot in plan_lots(ring, params):
            g = Polygon(lot.polygon).difference(inside)
            for part in getattr(g, "geoms", [g]):
                if part.geom_type == "Polygon" and not part.is_empty:
                    o.append(f'<polygon points="{pts(part.exterior.coords)}" fill="none" stroke="#f4f0e0" '
                             f'stroke-width=".8" opacity=".7"/>')
    for n, frame_ids, dark in ((net, range(3), "#202020"), (ring, None, "#202020")):
        for rd in n.roads:
            frame = rd.cls != "local"
            colour = dark if frame else "#555"
            o.append(f'<polyline points="{pts(rd.points)}" fill="none" stroke="{colour}" '
                     f'stroke-width="{rd.width:.1f}" stroke-linejoin="round" stroke-linecap="butt"/>')
        for c in n.bulbs:
            o.append(f'<circle cx="{c[0] + W / 2:.1f}" cy="{D / 2 - c[1]:.1f}" r="{n.bulb_radius:.1f}" fill="#555"/>')
        for d in n.estate_drives:
            o.append(f'<polyline points="{pts(d["points"])}" fill="none" stroke="#776" stroke-width="3.5"/>')
    hw, hd = net.width / 2, net.depth / 2
    o.append(f'<polygon points="{pts([(-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd)])}" fill="none" '
             f'stroke="#ff5a36" stroke-width="3" stroke-dasharray="12 8"/>')
    for b in ring.blocks:
        c = Polygon(b.polygon).representative_point()
        o.append(f'<text x="{c.x + W / 2:.0f}" y="{D / 2 - c.y:.0f}" fill="#fff" text-anchor="middle">{b.id}</text>')
    o.append(f'<text x="12" y="24" fill="#fff" font-size="22">seed {params.seed} · {params.road_network} · '
             f'reach {reach:.0f} m · {len(ring.blocks)} ring blocks</text>')
    o.append("</svg>")
    return "\n".join(o)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--road-network", default="mainline", choices=ROAD_NETWORKS)
    ap.add_argument("--reach", type=float, default=400.0)
    ap.add_argument("--lots", action="store_true")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg(LayoutParams(seed=a.seed, road_network=a.road_network), a.reach, a.lots))
    print(out)
