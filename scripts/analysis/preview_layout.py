"""Draw a layout as SVG, without Houdini: a quick look at streets, blocks, lots, yard zones and houses.

    .venv/bin/python scripts/analysis/preview_layout.py --seed 7 --road-network mainline -o out/preview.svg
    .venv/bin/python scripts/analysis/preview_layout.py --seed 7 --networks -o out/networks.svg

--networks adds what cars and people move on (docs/PLAN.md §4.5): lanes (blue, a dot at the
end they drive towards), turns and turnarounds (light blue), walk lines in the verge
(orange), crossings (red), front walks (yellow), parking slots (white outlines), and the
agents: parked cars (white), driving cars (cyan), walkers (magenta) with their routes.
"""
from __future__ import annotations

import argparse
import dataclasses
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "python"))

from neighborhood.params import LayoutParams  # noqa: E402
from neighborhood.plan import make_plan  # noqa: E402

TINT = {"culdesac": "#d9b26f", "loop": "#8fb0c9", "crescent": "#c995ad", "grid": "#b4b49c",
        "estate": "#9fc38f", "green": "#4f7a45"}


def svg(params: LayoutParams, networks: bool = False) -> str:
    plan = make_plan(params)
    net, lots, placements = plan.net, plan.lots, plan.placements
    W, D = net.width, net.depth

    def pts(p):
        return " ".join(f"{x + W / 2:.1f},{D / 2 - y:.1f}" for x, y in p)

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:.0f} {D:.0f}" width="{W * 1.5:.0f}" '
         f'height="{D * 1.5:.0f}" style="background:#26301f;font:10px sans-serif">']
    for b in net.blocks:
        o.append(f'<polygon points="{pts(b.polygon)}" fill="{TINT[b.pattern]}" opacity=".25"/>')
    def rgb(c):
        return "#" + "".join(f"{round(v * 255):02x}" for v in c)

    for yard in plan.yards:   # the lot's ground, zone by zone
        for z in yard.zones:
            for piece in z.polygons:
                o.append(f'<polygon points="{pts(piece)}" fill="{rgb(z.color)}" stroke="#1a2414" stroke-width=".15"/>')
    for lot, pl in zip(lots, placements):
        o.append(f'<polygon points="{pts(lot.polygon)}" fill="none" stroke="#e8e2cf" stroke-width=".3"/>')
        if pl.footprint is None:   # no house: lot hatched red
            o.append(f'<polygon points="{pts(lot.polygon)}" fill="#d05050" fill-opacity=".35"/>')
    for h in plan.houses:
        o.append(f'<polygon points="{pts(h.footprint)}" fill="{rgb(h.wall_color)}" stroke="#2a1a14" stroke-width=".4"/>')
        o.append(f'<circle cx="{h.front_door[0] + W / 2:.1f}" cy="{D / 2 - h.front_door[1]:.1f}" r=".6" fill="#e03030"/>')
    for rd in net.roads:
        o.append(f'<polyline points="{pts(rd.points)}" fill="none" stroke="#555" stroke-width="{rd.width}" '
                 f'stroke-linejoin="round" stroke-linecap="round"/>')
    for b in net.bulbs:
        o.append(f'<circle cx="{b[0] + W / 2:.1f}" cy="{D / 2 - b[1]:.1f}" r="{net.bulb_radius}" fill="#555"/>')
    for b in net.blocks:
        cx = sum(p[0] for p in b.polygon) / len(b.polygon) + W / 2
        cy = D / 2 - sum(p[1] for p in b.polygon) / len(b.polygon)
        o.append(f'<text x="{cx:.0f}" y="{cy:.0f}" fill="#fff" text-anchor="middle">{b.pattern}</text>')
    if networks:
        o += _networks(plan, pts)
    o.append(f'<text x="6" y="14" fill="#fff">seed {params.seed} · {params.road_network} · {len(lots)} lots · {sum(p.footprint is not None for p in placements)} houses (red: no house fits)</text>')
    o.append("</svg>")
    return "\n".join(o)


def _networks(plan, pts) -> list[str]:
    from neighborhood.mobility import NETWORK_COLORS, car_footprint
    m, o = plan.mobility, []
    colour = {k: "#" + "".join(f"{round(v * 255):02x}" for v in c) for k, c in NETWORK_COLORS.items()}
    for e in m.edges:
        o.append(f'<polyline points="{pts(e.points)}" fill="none" stroke="{colour[e.kind]}" stroke-width=".5"/>')
        if e.kind == "lane":
            x, y = map(float, pts([e.points[-1]]).split(","))
            o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1" fill="{colour[e.kind]}"/>')
    for w in m.walks:
        o.append(f'<polyline points="{pts(w.points)}" fill="none" stroke="{colour[w.kind]}" stroke-width=".45"/>')
    for s in m.slots:
        o.append(f'<polygon points="{pts(car_footprint(s.position, s.heading).exterior.coords)}" fill="none" '
                 f'stroke="#fff" stroke-width=".25" stroke-dasharray="1 .6"/>')
    for a in plan.agents:
        if a.kind == "car":
            fill = "#ffffff" if a.state == "parked" else "#3ff0ff"
            o.append(f'<polygon points="{pts(car_footprint(a.position, a.heading).exterior.coords)}" fill="{fill}"/>')
        else:
            x, y = map(float, pts([a.position]).split(","))
            o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1.2" fill="#ff3cf0"/>')
    return o


def _value(name: str, raw: str):
    """A --set value converted to the setting's type."""
    kind = type(next(f.default for f in dataclasses.fields(LayoutParams) if f.name == name))
    return raw if kind is str else kind(float(raw))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--road-network", default="mainline")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="any layout setting")
    ap.add_argument("--networks", action="store_true", help="draw the lane and walk graphs, parking slots and agents")
    ap.add_argument("-o", "--out", default="out/preview.svg")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg(LayoutParams.from_dict({**LayoutParams().to_dict(), "seed": a.seed, "road_network": a.road_network,
                                            **{k: _value(k, v) for k, v in (x.split("=", 1) for x in a.set)}}), a.networks))
    print(out)
