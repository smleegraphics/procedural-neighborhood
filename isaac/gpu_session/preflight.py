"""Pre-flight for the GPU session, on the Mac (docs/internal/GPU_SESSION_RUNBOOK.md §1). One command, three steps:

    # 1. export every variant from THIS checkout (final main), one at a time through ../heavy.sh:
    .venv/bin/python isaac/gpu_session/preflight.py export [--only bryn_mawr_default,st7_near80] [--priority 1]
    # 2. check that every needed file exists and carries the right settings (no GPU, no Houdini; seconds):
    .venv/bin/python isaac/gpu_session/preflight.py check
    # 3. once Sam has started the machine: upload scenes + this isaac/ folder (rsync over ssh):
    .venv/bin/python isaac/gpu_session/preflight.py upload --host $H --priority 4 [--dry-run]   # H = `brev ls` (Sam); timed 1 GiB first

    # 4. clips: working copies of the clips' scenes for the scene agent (after export, before upload):
    .venv/bin/python isaac/gpu_session/preflight.py agent-copy

Groups: `--only presets` = the 11 preset stills' exports (priority 4, skipped by default; ~15-30 min each).
`all` = export + check. `plan` prints the variant table and the commands without running anything.
Exports land in out/gpu_session/<variant>/ (override with --out). Variants share their assets/ folder byte for byte,
so the upload sends bryn_mawr_default whole and every other variant with --link-dest=../bryn_mawr_default (only the layers move).
Nothing here starts a machine, reads a token, or downloads anything.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "python"), str(REPO / "tests")]

# id, priority (1 = the session can't run its core without it), --set overrides, what /World customData or the
# layers must show, which session step needs it. Settings a branch adds are only exported once it is on main.
VARIANTS = [
    {"id": "bryn_mawr_default", "prio": 1, "set": {}, "preset_if_known": True, "expect": {"ground_normals": True},
     "for": "a baseline, c people, d normals/materials, g metrics, f day shots"},
    {"id": "st7_near80", "prio": 1, "set": {"surroundings_near": 80}, "expect": {},
     "for": "b perf lever (ring trees as proxies past 80 m)"},
    {"id": "st7_night", "prio": 1, "set": {"hour": 21, "night_pools": 1}, "expect": {"night_pools": 1},
     "needs_param": "night_pools", "for": "d night glow + pools, f night shots"},
    {"id": "st7_before_convex", "prio": 3, "external": "git worktree at 24a347d (main before #106): see the runbook §2d",
     "for": "PR #106 before/after (v2-road): seed 7 defaults WITHOUT the convex-faces split; AFTER = bryn_mawr_default"},
    {"id": "st7_night_nopools", "prio": 2, "set": {"hour": 21, "night_pools": 0}, "expect": {"night_pools": 0},
     "needs_param": "night_pools", "for": "d night pools cost: fps vs st7_night (night-tune)"},
    {"id": "night_glow_probe", "prio": 3, "script": "scripts/isaac/night_glow_probe.py out/isaac_probe", "src": "out/isaac_probe",
     "as_scene": "night_glow_probe.usda", "from_ref": "origin/isaac-night-probe", "needs_file": "scripts/isaac/night_glow_probe.py",
     "for": "optional: night-tune's glow panels (branch isaac-night-probe until merged)"},
    {"id": "st7_dusk", "prio": 2, "set": {"hour": 18.5}, "expect": {},
     "for": "d dusk look, f dusk shot (Oct 15 sunset ~6:25 PM EDT; 18.5 = 6:30 PM)"},
    {"id": "st7_clouds", "prio": 2, "set": {"cloud_cover": 0.3}, "expect": {},
     "for": "d clouds dome + live refresh (visible clouds need #101 on main)"},
    {"id": "st7_nonormals", "prio": 3, "set": {"ground_normals": 0}, "expect": {"ground_normals": False},
     "for": "d normals cost (frame time / memory vs bryn_mawr_default)"},
    {"id": "orient", "prio": 2, "script": "scripts/dev/normal_orientation.py", "src": "out/orient",
     "for": "d normal-map orientation quads"},
]
# Website shots (§2h): one still per preset, each its own export (the preset's seed, road network, settings and time).
# Group "presets", priority 4: skipped unless asked for (--priority 4 or --only presets). bryn_mawr_default is above.
PRESETS_DIR = REPO / "presets"
PRESET_NAMES = sorted(p.stem for p in PRESETS_DIR.glob("*.json")) if PRESETS_DIR.exists() else []
VARIANTS += [{"id": n, "prio": 4, "group": "presets", "preset": n, "set": {}, "expect": {},
              "for": f"website still preset_{n}" + (" + clip_preset (load_scene)" if n == "grand_estates_dusk" else "")}
             for n in PRESET_NAMES if n != "bryn_mawr_default"]
AGENT_SCENES = ("bryn_mawr_default", "grand_estates_dusk", "st7_night")  # st7_night: clip_cam_night   # the clips' scenes: copied, since live changes rewrite layers
LAYERS = ("scene.usda", "environment.usda", "layout.usdc", "dressing.usdc", "homes.usdc", "vegetation.usdc",
          "surroundings.usdc", "traffic.usdc", "pedestrians.usdc", "security.usdc", "manifest.json")
SKY = "assets/environment/sky.exr"


def param_exists(name: str) -> bool:
    import dataclasses

    from neighborhood.params import LayoutParams
    return name in {f.name for f in dataclasses.fields(LayoutParams)}


def chosen(a) -> list[dict]:
    only = {s for s in a.only.split(",") if s}
    skip = {s for s in a.skip.split(",") if s}
    return [v for v in VARIANTS if v["id"] not in skip and
            ((v["id"] in only or v.get("group") in only) or (not only and v["prio"] <= a.priority))]


def export_cmd(v: dict, out: Path) -> list[str]:
    if "script" in v:
        return ["../heavy.sh", ".venv/bin/python", *v["script"].split()]
    preset = v.get("preset") or ("bryn_mawr_default" if v.get("preset_if_known") and PRESET_NAMES else None)
    args = ["-m", "neighborhood_houdini", "generate"] + (["--preset", preset] if preset else ["--seed", "7"])
    for k, val in v["set"].items():
        args += ["--set", f"{k}={val}"]
    args += ["-o", str(out / v["id"])]
    started = out / f"{v['id']}.started"            # written when heavy.sh lets the job run: queue wait vs export time
    code = (f"import sys, time; open({str(started)!r}, 'w').write(str(time.time())); "
            "sys.path.insert(0, 'tests'); from houdini_run import run_hython; "
            f"r = run_hython({args!r}, timeout=2400); print(r.stdout[-3000:]); print(r.stderr[-3000:]); "
            "sys.exit(r.returncode)")
    return ["../heavy.sh", ".venv/bin/python", "-c", code]


def do_plan(a) -> int:
    print(f"{'variant':15} prio  settings                          for")
    for v in chosen(a):
        print(f"{v['id']:15} {v['prio']:>4}  {json.dumps(v.get('set', v.get('script'))):32}  {v['for']}")
    print("\nexport commands (run from the repo root, one at a time):")
    for v in chosen(a):
        print("  " + shlex.join(export_cmd(v, a.out)))
    return 0


def do_export(a) -> int:
    a.out.mkdir(parents=True, exist_ok=True)
    fails = 0
    log_path = a.out / "exports.json"
    rows = json.loads(log_path.read_text()) if log_path.exists() else {}
    for v in chosen(a):
        if v.get("needs_param") and not param_exists(v["needs_param"]):
            print(f"SKIP {v['id']}: setting {v['needs_param']!r} is not on this checkout (branch not merged)")
            continue
        if v.get("needs_file") and not (REPO / v["needs_file"]).exists() and v.get("from_ref"):
            # a single-file branch off main (isaac-night-probe): borrow the file, untracked, so it runs on this checkout
            r0 = subprocess.run(["git", "show", f"{v['from_ref']}:{v['needs_file']}"], cwd=REPO, capture_output=True, text=True)
            if r0.returncode == 0:
                (REPO / v["needs_file"]).write_text(r0.stdout)
                print(f"  borrowed {v['needs_file']} from {v['from_ref']} (untracked)")
        if v.get("needs_file") and not (REPO / v["needs_file"]).exists():
            print(f"SKIP {v['id']}: {v['needs_file']} is not on this checkout (branch not merged)")
            continue
        if v.get("external"):
            print(f"SKIP {v['id']}: exported elsewhere ({v['external']}); upload sends it if {a.out / v['id']} exists")
            continue
        if a.skip_existing and (a.out / v["id"] / "scene.usda").exists():
            print(f"SKIP {v['id']}: already exported")
            continue
        t = time.monotonic()
        submitted = time.time()
        (a.out / f"{v['id']}.started").unlink(missing_ok=True)
        print(f"export {v['id']} ... (queued {time.strftime('%H:%M:%S')})", flush=True)
        r = subprocess.run(export_cmd(v, a.out), cwd=REPO, text=True, capture_output=True)
        ended = time.time()
        (a.out / f"{v['id']}.export.log").write_text(r.stdout + "\n--- stderr\n" + r.stderr)
        if "script" in v and r.returncode == 0:
            subprocess.run(["rsync", "-a", "--delete", f"{REPO / v['src']}/", f"{a.out / v['id']}/"], check=True)
            if v.get("as_scene"):                         # the runner opens <variant>/scene.usda: same file, same folder
                subprocess.run(["cp", str(a.out / v["id"] / v["as_scene"]), str(a.out / v["id"] / "scene.usda")], check=True)
        ok = r.returncode == 0
        fails += not ok
        sf = a.out / f"{v['id']}.started"
        st = float(sf.read_text()) if sf.exists() else None
        d = a.out / v["id"]
        problems = check_one(v, d) if ok else [f"export exit {r.returncode}: {(r.stdout + r.stderr).strip().splitlines()[-1:] }"]
        rows[v["id"]] = {"queue_s": round(st - submitted) if st else None, "export_s": round(ended - st) if st else None,
                         "total_s": round(ended - submitted), "exit": r.returncode, "check": "OK" if not problems else problems,
                         "size_mb": round(size_mb(d)) if d.exists() else None, "finished": time.strftime("%H:%M:%S")}
        log_path.write_text(json.dumps(rows, indent=2))
        print(f"  {'ok' if ok else 'FAILED'}: queue {rows[v['id']]['queue_s']} s, export {rows[v['id']]['export_s']} s, "
              f"check {'OK' if not problems else problems[:2]}, {rows[v['id']]['size_mb']} MB", flush=True)
    return 1 if fails else 0


def check_one(v: dict, d: Path) -> list[str]:
    if not (d / "scene.usda").exists():
        return [f"{d}/scene.usda missing"]
    if "script" in v:
        return []
    problems = [f"{d.name}/{f} missing" for f in LAYERS if not (d / f).exists()]
    if not (d / SKY).exists():
        problems.append(f"{d.name}/{SKY} missing (the dome step swaps it)")
    from pxr import Usd
    st = Usd.Stage.Open(str(d / "scene.usda"), Usd.Stage.LoadNone)
    if UsdGeom_up(st) != "Z" or st.GetTimeCodesPerSecond() != 60 or st.GetDefaultPrim().GetPath().pathString != "/World":
        problems.append(f"{d.name}: stage metadata (upAxis Z, 60 tcps, /World) wrong")
    cd = st.GetPrimAtPath("/World").GetCustomData()
    for k, want in v.get("expect", {}).items():
        got = cd.get(k)
        # A switch that is off is not authored (CLAUDE.md: absent optional parts are not authored), so absent = off.
        if (bool(got) != bool(want)) if isinstance(want, (bool, int)) else (got != want):
            problems.append(f"{d.name}: /World customData {k} = {got!r}, want {want!r}")
    if not st.GetRootLayer().customLayerData.get("renderSettings"):
        problems.append(f"{d.name}: no Isaac exposure (renderSettings) in the root layer")
    man = json.loads((d / "manifest.json").read_text()) if (d / "manifest.json").exists() else {}
    for k, want in v.get("set", {}).items():                      # the manifest records the settings it was made with
        got = (man.get("settings") or man.get("params") or {}).get(k)
        if got is not None and float(got) != float(want):
            problems.append(f"{d.name}: manifest {k} = {got}, want {want}")
    return problems


def UsdGeom_up(st):
    from pxr import UsdGeom
    return UsdGeom.GetStageUpAxis(st)


def size_mb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6


def do_check(a) -> int:
    problems, rows = [], []
    base = a.out / "bryn_mawr_default" / "assets"
    for v in chosen(a):
        d = a.out / v["id"]
        if v.get("needs_param") and not param_exists(v["needs_param"]):
            rows.append((v["id"], "-", "-", "SKIPPED: branch not on main"))
            continue
        p = check_one(v, d)
        problems += p
        layers = size_mb(d) - (size_mb(d / "assets") if (d / "assets").exists() else 0) if d.exists() else 0
        if (d / "assets").exists() and base.exists() and v["id"] != "bryn_mawr_default":
            n_same, n_all, new_mb = _shared_with(d / "assets", base)
            same = f"{n_same}/{n_all} as base, {new_mb:.0f} MB new"
        else:
            same = "base" if v["id"] == "bryn_mawr_default" else "no assets"
        rows.append((v["id"], f"{size_mb(d):.0f} MB" if d.exists() else "-", f"{layers:.0f} MB layers; assets {same}",
                     "OK" if not p else "PROBLEM"))
    print(f"{'variant':22} {'size':>8}  {'upload (assets compared by content, as rsync -c does)':52} verdict")
    for r in rows:
        print(f"{r[0]:22} {r[1]:>8}  {r[2]:52} {r[3]}")
    for p in problems:
        print("  - " + p)
    print("PREFLIGHT " + ("OK" if not problems else f"FAILED ({len(problems)} problems)"))
    return 1 if problems else 0


def _shared_with(x: Path, base: Path) -> tuple[int, int, float]:
    """Files under x whose CONTENT equals the same path under base: what rsync -c --link-dest hard-links instead of
    sending. Content, not size or mtime: every export stamps its own mtimes (scene_assets copies with copyfile)."""
    import filecmp
    files = [f for f in x.rglob("*") if f.is_file()]
    same = [f for f in files if (base / f.relative_to(x)).is_file() and filecmp.cmp(f, base / f.relative_to(x), shallow=False)]
    new_mb = sum(f.stat().st_size for f in files if f not in set(same)) / 1e6
    return len(same), len(files), new_mb


def _speed_test(a) -> int:
    """1 GiB of random bytes (compression can't flatter it) to the box's /tmp: the measured upload cost."""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "rs1g"
        with open(f, "wb") as fh:
            for _ in range(64):
                fh.write(__import__("os").urandom(16 << 20))
        t = time.monotonic()
        r = subprocess.run(["rsync", "-a", str(f), f"{a.host}:/tmp/rs1g"])
        dt = time.monotonic() - t
    subprocess.run(["ssh", a.host, "rm -f /tmp/rs1g"])
    print(f"SPEED TEST: 1 GiB in {dt:.0f} s = {8 * 1.074 / dt * 1000:.0f} Mbit/s (exit {r.returncode})", flush=True)
    return r.returncode


def _link_check(a, vid: str, rsync_out: str) -> int:
    """After the first --link-dest variant: did rsync send only what differs from the base? Measured by bytes, not
    hard links: GNU rsync (3.2.8 on the box) links a file only if every preserved attribute matches, mtime included,
    and exports stamp their own mtimes, so it COPIES identical files on the box from the --link-dest basis instead
    (Dec 8: 0/394 linked, 1.36 MB sent, files verified identical). The network cost is what this check guards."""
    import re
    m = re.search(r"Total transferred file size: ([\d,.]+)", rsync_out)
    sent = int(m.group(1).replace(",", "").replace(".", "")) if m else None
    d, base = a.out / vid, a.out / "bryn_mawr_default"
    n_same, n_all, new_mb = _shared_with(d / "assets", base / "assets")
    layers_mb = (size_mb(d) - size_mb(d / "assets"))
    want = (new_mb + layers_mb) * 1e6
    print(f"SEND CHECK {vid}: {sent} B sent; expected <= ~{want:.0f} B (layers {layers_mb:.0f} MB + {new_mb:.1f} MB new assets; "
          f"{n_same}/{n_all} assets equal the base)", flush=True)
    if sent is None or sent > 1.2 * want + 1e6:
        print("  STOP: rsync re-sent files that equal the base's: check the -c/--link-dest flags before uploading the rest")
        return 1
    return 0


def do_upload(a) -> int:
    dry = []
    cmds = [["ssh", a.host, "mkdir -p ~/isaac/scenes ~/isaac/repo/isaac ~/isaac/results && chmod a+rwx ~/isaac ~/isaac/results"],
            ["rsync", "-a", "--delete", *dry, f"{REPO / 'isaac' / 'gpu_session'}/", f"{a.host}:isaac/repo/isaac/gpu_session/"]]
    for v in chosen(a):
        d = a.out / v["id"]
        if not d.exists():
            continue
        link = [] if v["id"] in ("bryn_mawr_default", "orient") else ["--link-dest=../bryn_mawr_default"]
        # -c: "same file" = same content. Every export stamps new mtimes, so with plain -a --link-dest links nothing
        # and each variant re-sends ~300 MB (measured: 0/394 linked, 309 MB; with -c 394/394 linked, 1.4 MB).
        cmds.append(["rsync", "-a", "-c", "--delete", "--partial", *link, *dry, "--stats", f"{d}/", f"{a.host}:isaac/scenes/{v['id']}/"])
        if link and not any(c and c[0] == "LINKCHECK" for c in cmds):
            cmds.append(["LINKCHECK", v["id"]])
    for f in (a.site_cameras, a.site_cameras.parents[1] / "site" / "shots.json"):   # website/out/..., website/site/shots.json
        if f.exists():
            cmds.append(["rsync", "-a", *dry, str(f), f"{a.host}:isaac/site/"])
        else:
            print(f"WARNING: {f} missing: the website stills/clips need it")
    presets = [v["id"] for v in chosen(a) if v.get("group") == "presets" and (a.out / v["id"]).exists()]
    if presets:                                       # run_all.sh presets finds them by this flag
        cmds.append(["ssh", a.host, " && ".join(f"touch ~/isaac/scenes/{n}/preset.flag" for n in presets)])
    if (a.out / "agent").exists():                      # the clips' working copies (agent_copy); the agent syncs them too
        cmds.append(["rsync", "-a", "-c", "--delete", "--link-dest=../../bryn_mawr_default", *dry,
                     f"{a.out / 'agent'}/", f"{a.host}:isaac/scenes/agent/"])
    cmds.insert(1, ["ssh", a.host, "mkdir -p ~/isaac/site"])
    if not a.no_speed_test:
        cmds.insert(1, ["SPEEDTEST"])
    last_out = ""
    for c in cmds:
        if a.dry_run:                                 # print the plan; contact nothing
            print("would run: " + ("1 GiB random-data rsync to /tmp (timed), then delete it" if c[0] == "SPEEDTEST" else
                                   f"send check for {c[1]}: stop if rsync re-sent files equal to the base's" if c[0] == "LINKCHECK"
                                   else shlex.join(c)))
            continue
        if c[0] in ("SPEEDTEST", "LINKCHECK"):
            rc = _speed_test(a) if c[0] == "SPEEDTEST" else _link_check(a, c[1], last_out)
            if rc:
                return rc
            continue
        print("$ " + shlex.join(c), flush=True)
        t = time.monotonic()
        r = subprocess.run(c, capture_output=True, text=True)
        print(r.stdout[-1200:], r.stderr[-1200:], flush=True)
        last_out = r.stdout
        print(f"  exit {r.returncode} in {time.monotonic() - t:.0f} s")
        if r.returncode:
            return r.returncode
    return 0


def do_agent_copy(a) -> int:
    """Working copies of the clips' scenes for the scene agent (scenes.dir = <out>/agent): its live changes rewrite
    layer files, so the clean exports stay untouched for stills and reruns. APFS clones: no extra disk."""
    dst = a.out / "agent"
    dst.mkdir(parents=True, exist_ok=True)
    for n in AGENT_SCENES:
        if not (a.out / n / "scene.usda").exists():
            print(f"MISSING {n}: export it first (preflight.py export --only {n})")
            continue
        subprocess.run(["rm", "-rf", str(dst / n)], check=True)
        subprocess.run(["cp", "-cR", str(a.out / n), str(dst / n)], check=True)
        print(f"copied {n} -> {dst / n}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "export", "check", "all", "upload", "agent-copy"])
    ap.add_argument("--out", type=Path, default=REPO / "out" / "gpu_session")
    ap.add_argument("--only", default="", help="variant ids and/or groups (presets), comma separated")
    ap.add_argument("--skip", default="", help="variant ids to leave out, comma separated")
    ap.add_argument("--priority", type=int, default=3, help="variants with prio <= this (1 = core; 4 adds the 11 preset stills)")
    ap.add_argument("--host", help="required for upload: the Brev instance name from `brev ls` (no default)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-speed-test", action="store_true", help="upload: skip the timed 1 GiB rsync that comes first")
    ap.add_argument("--skip-existing", action="store_true", help="export: leave variants that already have a scene.usda")
    ap.add_argument("--site-cameras", type=Path, default=next((c for c in (REPO.parent / "website/out/site_cameras.usda",
                                         REPO.parent / "neighborhood-generator-worktrees.nosync/website/out/site_cameras.usda")
                                        if c.exists()), REPO.parent / "website/out/site_cameras.usda"),
                    help="upload: the website's free cameras (/SiteShots/<id>)")
    a = ap.parse_args()
    if a.cmd == "upload" and not a.host:
        ap.error("upload needs --host: the Brev instance name from `brev ls` (Sam runs it); there is no default")
    a.out = a.out.resolve()
    if a.cmd == "plan":
        return do_plan(a)
    if a.cmd == "export":
        return do_export(a)
    if a.cmd == "check":
        return do_check(a)
    if a.cmd == "all":
        return do_export(a) or do_check(a)
    if a.cmd == "agent-copy":
        return do_agent_copy(a)
    return do_upload(a)


if __name__ == "__main__":
    sys.exit(main())
