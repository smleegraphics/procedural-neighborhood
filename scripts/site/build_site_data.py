"""Regenerate the demo site's data and images (site/data/*.js, site/img/*).

    PYTHONPATH=python .venv/bin/python scripts/site/build_site_data.py --export ../isaac-agent/out/seed7
    PYTHONPATH=python .venv/bin/python scripts/site/build_site_data.py --images-only --captures ../isaac-captures
    PYTHONPATH=python .venv/bin/python scripts/site/build_site_data.py --images-only --cameras out/site_cameras.usda

The map is drawn from the plan (plain Python, no Houdini): the export's manifest gives the
settings, the plan is rebuilt from them (~40 s for seed 7) and checked against the manifest
(same lots, same camera positions), then camera coverage is read from the manifest.

Data files are .js (`window.SITE_* = {...}`), not .json, because browsers block fetch() from
file:// and the site must open by double-click.

Last, scripts/site/prerender.py writes the JS-rendered sections (hurdles, assets, what's next) and
the hero still into index.html, so the page has real content with JS off.

Images: every render is a shot in site/shots.json (id, what it must show, scene, time, view,
resolution). The site shows Isaac Sim captures, except a shot with a `render` (Karma, credited): a shot's `isaac` image (under --captures,
or `pr-media:<path>`), else <captures>/<id>.png; a clip's `video` (a video file or a folder of PNG frames; optional `end` in seconds trims it), else the one <id>.mp4 anywhere under --captures. A
shot with no capture is "missing" and the page hides it (open the page with ?draft to see what
each missing shot will be). Images become img/shots/<id>.jpg (≤1600 px, macOS `sips`). --cameras writes each free-view shot's camera to a USD layer (/SiteShots/<id>) for the
capture session.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prerender  # noqa: E402  (scripts/site/prerender.py)

REPO = Path(__file__).resolve().parents[2]
SITE = REPO / "site"
WT = REPO.parent  # the worktrees folder, where other branches' out/ folders live

# Every render on the site is a shot in site/shots.json, as Isaac Sim captures or credited Karma renders.
SHOTS = SITE / "shots.json"
CAPTURES = WT / "isaac-captures"  # Isaac session output; shots name files under it
# Preset settings files: this checkout's presets/ once the presets PR is merged, else the presets worktree.
PRESET_JSON_DIRS = (REPO / "presets", WT / "presets2/presets")


def _resize(src: Path, dst: Path, width: int) -> None:
    """JPEG copy, at most `width` px on the long side; never upscaled (small captures stay small)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    info = subprocess.run(["sips", "-g", "pixelWidth", "-g", "pixelHeight", str(src)], check=True, capture_output=True, text=True).stdout
    long_side = max(int(v) for v in re.findall(r"pixel(?:Width|Height): (\d+)", info))
    subprocess.run(["sips", "-s", "format", "jpeg", "-s", "formatOptions", "82", "-Z", str(min(width, long_side)),
                    str(src), "--out", str(dst)], check=True, capture_output=True)


def _source_file(src: str, tmp: Path) -> Path | None:
    """An image source as a local file: a path, or `pr-media:<path>` on the pr-media branch."""
    src = src.replace("{WT}", str(WT))
    if not src.startswith("pr-media:"):
        return Path(src) if Path(src).exists() else None
    blob = subprocess.run(["git", "-C", str(REPO), "show", "origin/" + src], capture_output=True)
    if blob.returncode or blob.stdout.startswith(b"version https://git-lfs"):
        return None  # missing, or stored as an LFS pointer rather than image bytes
    path = tmp / Path(src).name
    path.write_bytes(blob.stdout)
    return path


def all_shots(presets: list[dict]) -> list[dict]:
    """The manifest's shots plus one per shown preset (preset_<name>), with defaults filled in."""
    m = json.loads(SHOTS.read_text())
    d, ps = m["defaults"], m["preset_shot"]
    shots = [dict(s) for s in m["shots"]]
    for p in (p for p in presets if not p.get("omit")):
        shots.append({"id": f"preset_{p['key']}", "slot": "presets", "shows": ps["shows"],
                      "scene": f"{p['key']} (seed {p['seed']})", "time": "the preset's own",
                      "view": ps["view"], **({"render": ps["render"].format(key=p["key"]), "credit": ps.get("credit")}
                                             if ps.get("render") else {})})
    by_id = {s["id"]: s for s in shots}
    for s in shots:
        s.setdefault("res", d["clip"]["res"] if s.get("kind") == "clip" else d["res"])
        if "same_as" in s.get("view", {}):   # recorded clips (e.g. the aerial) have no planned view
            s["view"] = by_id[s["view"]["same_as"]]["view"]
    return shots


WORKTREES = REPO.parent   # sibling checkouts; a shot's `render` path is relative to it


def _capture(s: dict, captures: Path, tmp: Path) -> Path | None:
    """A shot's Isaac image: its `isaac` path (under `captures`, or `pr-media:<path>`), else
    <captures>/<id>.png|.jpg. None when there is no capture yet."""
    if s.get("isaac"):
        if s["isaac"].startswith("pr-media:"):
            return _source_file(s["isaac"], tmp)
        p = captures / s["isaac"]
        return p if p.exists() else None
    return next((p for ext in (".png", ".jpg", ".jpeg") if (p := captures / f"{s['id']}{ext}").exists()), None)


def _web_video(src: Path, dst: Path, fps: float = 30, width: int = 1600, frames: str = "*.png", end: float | None = None) -> None:
    """Encode a clip for the web from a video file or a folder of numbered PNG frames matching `frames` (at `fps`):
    H.264 (yuv420p, CRF 26), at most `width` px wide, no audio, moov atom first so it starts
    playing before it has fully downloaded. `end` (seconds) cuts the clip there."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    inp = ["-framerate", str(fps), "-pattern_type", "glob", "-i", str(src / frames)] if src.is_dir() else ["-i", str(src)]
    cut = ["-t", f"{end:g}"] if end is not None else []
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inp, *cut, "-an", "-c:v", "libx264", "-preset", "slow",
                    "-crf", "26", "-pix_fmt", "yuv420p", "-vf", f"scale='min({width},iw)':-2", "-movflags", "+faststart",
                    str(dst)], check=True)


def _find_one(captures: Path, name: str) -> Path:
    """The one file called `name` anywhere under `captures` (capture sessions file clips by run
    folder); a path that doesn't exist when there is none, an error when two would compete."""
    hits = sorted(p for p in captures.rglob(name) if p.is_file())
    if len(hits) > 1:
        sys.exit(f"{name}: {len(hits)} candidates under {captures}: {', '.join(str(h) for h in hits)}; name one with `video` in shots.json")
    return hits[0] if hits else captures / name


def _what_ran(clip_src: Path, s: dict) -> dict:
    """An agent clip's caption: the prompt typed and the tool call made, read from the <clip>.json
    the capture session writes beside the clip ({prompt, tool, args}, or {prompt, calls: [{tool, args}]};
    an optional `note` is shown under the call unless shots.json gives the clip an approved `caption`). The page captions only what
    was run; a clip without its record gets no tool caption."""
    if "prompt" not in s:
        return {}
    rec = clip_src.with_suffix(".json") if clip_src.is_file() else clip_src.parent / f"{clip_src.name}.json"
    if not rec.exists():
        print(f"shot {s['id']}: no {rec.name} beside the clip, so no prompt/tool caption", file=sys.stderr)
        return {}
    r = json.loads(rec.read_text())
    calls = r.get("calls") or [{"tool": r["tool"], "args": r.get("args", {})}]
    out = {"prompt": r["prompt"], "tool": " · ".join(f"{c['tool']} {json.dumps(c.get('args', {}))}" for c in calls)}
    if r.get("note"):  # what the run did beyond the call, e.g. the agent reopened the scene
        if s.get("caption"):  # an approved caption wins; both are printed so a conflict is caught by eye
            print(f"shot {s['id']}: caption kept over the clip's note\n  caption: {s['caption']}\n  note:    {r['note']}", file=sys.stderr)
        else:
            out["caption"] = r["note"]
    return out


def _black_runs(video: Path) -> list[str]:
    """Runs of pure-black frames (≥ 0.25 s, ffmpeg blackdetect, pixels within 2 % of black): a
    capture that lost its image. Night footage with any light in frame is not black by this test."""
    r = subprocess.run(["ffmpeg", "-v", "info", "-i", str(video), "-vf", "blackdetect=d=0.25:pix_th=0.02", "-an", "-f", "null", "-"],
                       capture_output=True, text=True)
    return re.findall(r"black_start:(\S+) black_end:(\S+)", r.stderr)


def _poster(mp4: Path, dst: Path) -> bool:
    """First frame of a clip as a JPEG (ffmpeg), for a clip with no still of its own."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-frames:v", "1", "-vf", "scale='min(1600,iw)':-2",
                        "-q:v", "4", str(dst)], capture_output=True)
    return r.returncode == 0 and dst.exists()


def build_shots(shots: list[dict], captures: Path) -> dict:
    """Copy each shot's Isaac capture to img/shots/<id>.jpg (and a clip's video to
    video/clips/<id>.mp4). Shots without a capture are `missing`; no other renderer's images ship.
    Returns {id: {src, source, shows, ...}} for the page."""
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for s in shots:
            rel = f"img/shots/{s['id']}.jpg"
            entry = {"src": None, "source": "missing", "shows": s["shows"], "slot": s["slot"],
                     **{k: s[k] for k in ("caption", "title", "placeholder") if s.get(k)}}
            if s.get("kind") == "clip":
                entry.update(kind="clip", video=None, caption=s.get("caption", ""),
                             **{k: s[k] for k in ("labels_burned", "depth_m", "title") if k in s})
                clip_src = captures / s["video"] if "video" in s else _find_one(captures, f"{s['id']}.mp4")
                vid = SITE / "video" / "clips" / f"{s['id']}.mp4"
                pattern = s.get("frame_glob", "*.png")
                n = len(list(clip_src.glob(pattern))) if clip_src.is_dir() else None
                if s.get("hold"):  # a capture under review: kept off the page until the hold is lifted
                    print(f"shot {s['id']}: on hold ({s['hold']}), left out", file=sys.stderr)
                elif n is not None and n < s.get("frames", 1):
                    print(f"shot {s['id']}: {n}/{s['frames']} frames so far, left out", file=sys.stderr)
                elif clip_src.exists():
                    _web_video(clip_src, vid, s.get("fps", 30), s.get("web_width", 1600), pattern, s.get("end"))
                    if black := _black_runs(vid):
                        print(f"shot {s['id']}: black frames {', '.join(f'{a}-{b} s' for a, b in black)}, left out", file=sys.stderr)
                    else:
                        entry.update(video=f"video/clips/{s['id']}.mp4", source="isaac", mb=round(vid.stat().st_size / 1e6, 2))
                        entry.update(_what_ran(clip_src, s))
                if not entry.get("video"):
                    vid.unlink(missing_ok=True)
                    if "prompt" in s:
                        entry.update(prompt=s["prompt"], tool=s.get("tool", ""), planned=True)
            src = _capture(s, captures, Path(tmp))
            if src is None and s.get("render"):   # a Houdini render, credited: in this checkout, else a sibling one
                src = next((p for p in (REPO / s["render"], WORKTREES / s["render"]) if p.exists()), None)
                if src is not None:
                    entry["credit"] = s.get("credit", "")
            if src is not None and src.resolve().is_relative_to(SITE):   # already a web image in the site: used as is
                (SITE / rel).unlink(missing_ok=True)
                entry.update(src=src.resolve().relative_to(SITE).as_posix(), source="karma" if entry.get("credit") else "isaac")
                src = None
            if src is None and entry.get("video"):  # the capture session's first frame, beside the clip
                first = clip_src.with_name(f"{clip_src.stem}_first.png") if clip_src.is_file() else None
                src = first if first and first.exists() else None
            if src is not None:
                try:
                    _resize(src, SITE / rel, 1600 if s["slot"] != "presets" else 1200)
                    entry.update(src=rel, source="karma" if entry.get("credit") else "isaac")
                except subprocess.CalledProcessError as e:
                    print(f"shot {s['id']}: failed {e.stderr.decode(errors='replace').strip()[:200]}", file=sys.stderr)
            elif entry.get("video") and _poster(SITE / entry["video"], SITE / rel):
                entry["src"] = rel
            else:
                (SITE / rel).unlink(missing_ok=True)
            out[s["id"]] = entry
            print(f"shot {s['id']}: {entry['source']}" + (" (video)" if entry.get("video") else ""))
    return out


def write_cameras(shots: list[dict], path: Path) -> None:
    """A USD layer with one camera per free-view shot, /SiteShots/<id>, for the capture session:
    sublayer it onto a scene and look through the camera. Shots with `camera` use the scene's own."""
    from pxr import Gf, Sdf, Usd, UsdGeom

    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.Xform.Define(st, "/SiteShots")
    seen = set()
    for s in shots:
        v = s.get("view", {})
        if "eye" not in v:
            continue
        name = s["id"] if not s["id"].startswith("preset_") else "preset_view"
        if name in seen:
            continue
        seen.add(name)
        cam = UsdGeom.Camera.Define(st, f"/SiteShots/{name}")
        look = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*v["eye"]), Gf.Vec3d(*v["target"]), Gf.Vec3d(0, 0, 1))
        cam.AddTransformOp().Set(look.GetInverse())
        cam.CreateFocalLengthAttr(float(v.get("focal_mm", 24)))
        w, h = s["res"]
        cam.CreateHorizontalApertureAttr(36.0)
        cam.CreateVerticalApertureAttr(36.0 * h / w)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 20000))
    st.GetRootLayer().Save()
    print(f"cameras {path} ({len(seen)})")


# --- map -------------------------------------------------------------------------------------

def _r(v: float) -> float:
    return round(v, 2)


def _ring(pts, tol: float = 0.15) -> list[list[float]]:
    """Simplified ring as [[x, y], ...], 2 cm precision."""
    from shapely.geometry import Polygon

    poly = Polygon(pts)
    if tol and poly.is_valid:
        poly = poly.simplify(tol, preserve_topology=True)
        pts = list(poly.exterior.coords)[:-1] if not poly.is_empty else pts
    return [[_r(x), _r(y)] for x, y in pts]


def build_map(export: Path) -> dict:
    import dataclasses

    from neighborhood.params import LayoutParams
    from neighborhood.plan import make_plan

    manifest = json.loads((export / "manifest.json").read_text())
    known = {f.name for f in dataclasses.fields(LayoutParams)}
    params = {k: v for k, v in manifest["params"].items() if k in known}
    dropped = sorted(set(manifest["params"]) - known)
    if dropped:
        print(f"note: manifest settings this checkout doesn't know (ignored): {dropped}", file=sys.stderr)
    plan = make_plan(LayoutParams.from_dict(params))

    by_id = {lot["id"]: lot for lot in manifest["lots"]}
    if sorted(by_id) != sorted(lot.id for lot in plan.lots):
        raise SystemExit("plan and manifest disagree on lots: is the export from this checkout's code?")
    worst = 0.0
    for cam in plan.cameras:
        m = by_id[cam.lot]["cameras"].get(cam.name)
        if m is None:
            raise SystemExit(f"camera {cam.lot}/{cam.name} missing from the manifest")
        worst = max(worst, math.dist(cam.position[:2], m["position"][:2]))
    if worst > 0.05:
        raise SystemExit(f"plan and manifest cameras differ by up to {worst:.2f} m: export is stale")

    return map_data(plan, manifest, source={"export": export.name, "seed": params.get("seed"),
                                            "road_network": params.get("road_network")})


def map_data(plan, manifest: dict, source: dict) -> dict:
    """What the map draws, from a plan and its manifest (an export's, or scene.manifest(plan))."""
    import dataclasses

    by_id = {lot["id"]: lot for lot in manifest["lots"]}
    houses = {h.lot: h for h in plan.houses}
    places = {pl.lot: pl for pl in plan.placements}
    yards = {y.lot: y for y in plan.yards}
    lots = []
    for lot in plan.lots:
        m = by_id[lot.id]
        h = m.get("house") or {}
        y = yards.get(lot.id)
        zones = []
        if y:
            for z in y.zones:
                for poly in z.polygons:
                    if len(poly) >= 3:
                        zones.append({"n": z.name, "k": z.kind, "p": _ring(poly)})
        house = houses.get(lot.id)
        cams = []
        for name, c in (m.get("cameras") or {}).items():
            cams.append({
                "name": name, "pos": [_r(c["position"][0]), _r(c["position"][1]), _r(c["position"][2])],
                "target": [_r(c["target"][0]), _r(c["target"][1])], "hfov": c["hfov_deg"],
                "guards": c["guards"], "coverage": c["coverage_pct"], "covered": c["covered"],
                "area": c["guarded_area_m2"], "sensor": c["sensor"]["label"],
            })
        prog = dataclasses.asdict(y.program) if y and y.program else {}   # a lot with no house has no yard program
        lots.append({
            "id": lot.id, "kind": lot.kind, "block": lot.block, "road": lot.road,
            "area": m["area_m2"], "frontage": m.get("frontage_m"),
            "p": _ring(lot.polygon, 0.05),
            "house": {
                "style": h.get("style"), "storeys": h.get("storeys"), "parts": h.get("parts"),
                "garage": (h.get("garage") or {}).get("kind"), "setback": h.get("setback_m"),
                "w": h.get("width_m"), "d": h.get("depth_m"), "h": h.get("height_m"),
                "fp": _ring(house.footprint, 0.05) if house else None,
            } if h else None,
            "place": {"fp": _ring(places[lot.id].footprint, 0.05),
                      "drive": [[_r(x), _r(y)] for x, y in (places[lot.id].drive_line or [])]}
                     if lot.id in places and places[lot.id].footprint else None,
            "program": prog, "household": m.get("household"),
            "zones": zones, "cameras": cams,
        })

    roads = [{"id": r.id, "cls": r.cls, "w": r.width, "closed": r.closed,
              "pts": [[_r(x), _r(y)] for x, y in r.points]} for r in plan.net.roads]
    ground = [{"k": g.kind, "p": _ring(poly)} for g in plan.ground for poly in g.polygons if len(poly) >= 3]
    trees = [[_r(t.position[0]), _r(t.position[1]), _r(t.crown_diameter / 2), t.kind[0]] for t in plan.trees]
    agents = [[_r(a["position"][0]), _r(a["position"][1]), round(a["heading_deg"]), a["kind"][0] + a["state"][0]]
              for _, a in sorted(manifest["traffic"]["agents"].items())]
    blocks = [{"id": b.id, "pattern": mb["pattern"]} for b, mb in zip(plan.net.blocks, manifest["blocks"])]
    return {
        "source": source,
        "map": {"w": plan.net.width, "d": plan.net.depth},
        "bulbs": [[_r(x), _r(y)] for x, y in plan.net.bulbs], "bulb_r": plan.net.bulb_radius,
        "roads": roads, "ground": ground, "trees": trees, "agents": agents, "blocks": blocks, "lots": lots,
        "counts": manifest["counts"],
    }


def build_presets() -> list[dict]:
    """Every preset's settings and description, with its image if one was copied. Presets named in
    shots.json's preset_shot.omit are kept but marked `omit`: counted on the page, not shown in its grid."""
    folder = next((d for d in PRESET_JSON_DIRS if d.is_dir()), None)
    if folder is None:
        print("missing presets folder", file=sys.stderr)
        return []
    out = []
    omit = set(json.loads(SHOTS.read_text())["preset_shot"].get("omit", []))
    for f in sorted(folder.glob("*.json")):
        p = json.loads(f.read_text())
        out.append({"key": f.stem, "title": f.stem.replace("_", " ").capitalize(), "description": p.get("description", ""),
                    "seed": p.get("seed"), "road_network": p.get("road_network"), "settings": p.get("settings", {}),
                    "shot": f"preset_{f.stem}", **({"omit": True} if f.stem in omit else {})})
    return out



def build_hurdles() -> list[dict]:
    """The hurdle cards (site/hurdles.json): HURDLES.md's main stories split into labelled parts."""
    return json.loads((SITE / "hurdles.json").read_text())["hurdles"]


def _write_js(name: str, var: str, data) -> None:
    out = SITE / "data" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"window.{var} = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print(f"data {out.relative_to(REPO)} ({out.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", type=Path, help="a seed-7 export folder (scene.usda + manifest.json)")
    ap.add_argument("--captures", type=Path, default=CAPTURES, help="folder of Isaac captures named <shot id>.png")
    ap.add_argument("--images-only", action="store_true", help="only refresh the shots (images)")
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--cameras", type=Path, help="also write the shots' free cameras as a USD layer here")
    a = ap.parse_args()
    presets = build_presets()
    shots = all_shots(presets)
    if a.cameras:
        write_cameras(shots, a.cameras)
    if not a.no_images:
        _write_js("shots.js", "SITE_SHOTS", build_shots(shots, a.captures))
        files = [f for f in SITE.rglob("*") if f.is_file() and f.name != "shots.json"]
        vids = sum(f.stat().st_size for f in files if f.suffix == ".mp4")
        print(f"page weight {sum(f.stat().st_size for f in files) / 1e6:.1f} MB (video {vids / 1e6:.1f} MB)")
    if not a.images_only:
        _write_js("presets.js", "SITE_PRESETS", presets)
        _write_js("hurdles.js", "SITE_HURDLES", build_hurdles())
        if a.export:
            _write_js("map.js", "SITE_MAP", build_map(a.export))
    prerender.main()   # the JS-rendered sections and the hero still, written into index.html for a page without JS


if __name__ == "__main__":
    main()
