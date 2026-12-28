"""Headless generation: the same HDA chain as houdini/neighborhood.hiplc, without the UI.

    hython -m neighborhood_houdini generate --seed 42 --road-network postwar -o out/postwar_42
    hython -m neighborhood_houdini generate --set home_density=1.4 --set map_width=700 -o out/dense
    hython -m neighborhood_houdini generate --preset postwar_culdesacs_dusk -o out/postwar_culdesacs_dusk_21
    hython -m neighborhood_houdini generate --list-presets

A preset (presets/<name>.json, neighborhood.presets) sets its settings on the whole chain with every
other setting at its HDA default; --seed, --road-network and --set override it.

Loads the demo scene, sets the HDA parameters, presses the export's Write USD
(neighborhood_houdini.export.write) and checks the result.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import hou

from neighborhood import presets as preset_files
from neighborhood.usd_checks import check_scene

from . import export
from .presets import apply, chain, set_setting

REPO = Path(__file__).resolve().parents[2]
DEMO_HIP = REPO / "houdini" / "neighborhood.hiplc"
FPS = 60


def generate(hip: Path, settings: dict, out: Path, from_preset: bool = False) -> list[str]:
    """`settings`: checked LayoutParams values (neighborhood.presets.resolve). `from_preset`: every
    other setting back to its HDA default first (the hip's own seed stays unless `settings` has one)."""
    hou.hipFile.load(str(hip), suppress_save_prompt=True, ignore_load_warnings=True)
    hou.setFps(FPS)
    try:
        nodes = chain(hou.node("/obj"))
    except ValueError as e:
        raise SystemExit(str(e))
    if nodes[0].parm("detail") is not None:      # the demo hip opens in Preview; an export needs the full build
        nodes[0].parm("detail").set("full")
    if from_preset:
        apply(nodes[:-1], settings, keep=("seed",))
    else:
        for key, value in settings.items():
            set_setting(nodes[:-1], key, value)
    exporter = nodes[-1]
    exporter.parm("outdir").set(str(out.resolve()))
    export.write(exporter)
    notes = warnings(exporter)
    problems = check_scene(out, notes)
    for w in notes:
        print(f"warning: {w}")
    return problems


def warnings(exporter) -> list[str]:
    """Settings that export fine but look wrong (printed, never a failed check)."""
    from neighborhood.plan import stage_result
    from neighborhood.surroundings import turnaround_warnings
    p = export._sop_params(exporter.node("stage/surroundings"), "SURROUNDINGS")   # the settings at the end of the chain
    return turnaround_warnings(stage_result(p, "net"), p.surroundings_near)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hython -m neighborhood_houdini")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="generate one neighbourhood")
    g.add_argument("--preset", help="saved settings in presets/<name>.json (--list-presets)")
    g.add_argument("--list-presets", action="store_true", help="print every preset and its description, then stop")
    g.add_argument("--seed", type=int)
    g.add_argument("--road-network")
    g.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="any layout setting")
    g.add_argument("-o", "--out", type=Path)
    g.add_argument("--hip", type=Path, default=DEMO_HIP)
    a = ap.parse_args(argv)

    if a.list_presets:
        for name in preset_files.names():
            p = preset_files.load(name)
            print(f"{name}  (seed {p.settings.get('seed', '-')}, {p.settings.get('road_network', 'mainline')})\n    {p.description}")
        return 0
    if a.out is None:
        ap.error("generate needs -o/--out")
    overrides = {}
    for s in a.set:
        if "=" not in s:
            ap.error(f"--set wants NAME=VALUE, got {s!r}")
        k, v = s.split("=", 1)
        overrides[k.strip()] = v.strip()
    if a.seed is not None:
        overrides["seed"] = a.seed
    if a.road_network is not None:
        overrides["road_network"] = a.road_network
    try:
        settings = preset_files.resolve(preset_files.load(a.preset) if a.preset else None, overrides)
    except ValueError as e:
        raise SystemExit(f"error: {e}")
    problems = generate(a.hip, settings, a.out, from_preset=a.preset is not None)
    print(f"wrote {a.out}")
    print("\n".join(problems) if problems else "checks ok")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
