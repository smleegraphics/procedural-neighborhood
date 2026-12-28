# Neighborhood Generator

Procedural suburban neighborhoods (Bryn Mawr, PA style) written as layered USD for NVIDIA Isaac Sim 6.0.
Sam's portfolio project, under ongoing improvement. Owner: Sam (they/them).

## Docs: where things live

| File | Read it for | Update it when |
|---|---|---|
| `docs/PLAN.md` | **The plan.** What we build, how, schedule, USD layout, cut list. Wins over everything else | A decision changes: edit the section and add a row to §13 Decision log |
| `docs/RESEARCH.md` | Why each approach was chosen, with sources | New research informs a decision |
| `docs/HURDLES.md` | Problems hit and fixed (feeds the write-up) | Anything costs real time to solve: add Problem → Root cause → Fix → At scale |
| `docs/IDEAS.md` | Parked detail ideas | A tempting detail comes up that isn't the current job |
| `docs/WRITEUP.md` | The public write-up. §6 Known limits and §7 What's next are the backlog | A known limit is fixed or found |
| `docs/design/`, `docs/checks/`, `docs/reports/` | Per-system design notes, Isaac checks, GPU session reports | A system's design or an Isaac result changes |

## Architecture in one paragraph
One chain of HDAs: **Streets → Lots → House Placement → Houses → Yard Layout → Trees → Cars & People → Cameras → Environment → USD Export**. Each HDA calls **tested, Houdini-independent Python** for its decisions and uses native Houdini nodes for geometry. It runs interactively (`houdini/neighborhood.hiplc`) or headless (`hython -m neighborhood_houdini generate --seed N -o out/x`, or `--preset`; `--list-presets`), and both must write identical USD (both call `neighborhood_houdini.export.write`). Details: `docs/PLAN.md` §3.

## How Sam works
- **Propose a plan and wait for approval before writing code.** Trivial fixes can go ahead.
- **Breadth first.** Every system goes v0 → v1 → v2; no v2 until all are v1. The architecture is never a placeholder. If a detail runs ~45 min over, stop, say so in one line, and offer to park it in `docs/IDEAS.md`.
- **Fix root causes**; diagnose by measuring; always say what was verified and what wasn't.
- Short, plain, scannable answers that explain the *why*. Don't invent Houdini, pxr or Isaac APIs: check the docs and mark anything unverified.
- Commit early with clear messages. Work on branches and open PRs; never merge without Sam.

## Hard rules for the output
- Root stage: `upAxis = Z`, `metersPerUnit = 1.0`, `timeCodesPerSecond = 60`, `defaultPrim = /World`. In hython call `hou.setFps(60)` first, or the USD writer uses 24.
- **Deterministic:** master seed → named sub-seed per system; seeded generators only; no unordered iteration; stable sorts.
- Relative asset paths only. Absent optional parts are not authored (no empty prims).
- Plain `.usd` / `.usda` / `.usdc` only (Houdini Indie). Never `.usdnc`.
- The demo hip keeps every nbhd HDA parameter at its HDA default; intended differences go in
  `houdini/hip_overrides.json` with a reason (`tests/test_hip_defaults.py`; `scripts/edits/reset_hip_defaults.py --apply` reverts the rest).

## Environment (Sam's Mac: M1 Pro, 16 GB, no NVIDIA GPU)
- **Houdini 20.5.684 Indie, pinned.** Don't install 21 or 22.
  hython: `/Applications/Houdini/Houdini20.5.684/Frameworks/Houdini.framework/Versions/Current/Resources/bin/hython`
- **Tests** run on 4 workers by default (`pytest.ini`; grouping rules in `tests/conftest.py`):
  - Fast tier, while iterating (~2 min): your module's tests + one smoke export:
    `.venv/bin/python -m pytest -m "smoke or not houdini" tests/test_<module>.py tests/test_houdini_export.py`
  - Fast suite, before a push: `.venv/bin/python -m pytest -m "not houdini"`.
  - Houdini tests, when an HDA or the export changed: `.venv/bin/python -m pytest -m houdini`
    (they share one xdist group, so hython runs one at a time).
    Houdini tests always run the code of the checkout they live in (own prefs + package,
    checked on first run; `tests/houdini_run.py`): no HYTHON wrapper needed. New tests start
    hython with `run_hython([...])`, never a bare `subprocess.run([hython, ...])`.
  - Many-seed sweep (seeds 0–99 on every road network, ~60 CPU-min), skipped unless `--sweep`: required before merging
    any change to street, lot or mobility geometry: `.venv/bin/python -m pytest -m sweep --sweep tests/test_mobility.py`.
  - `-n auto` (every core) only when the machine is otherwise idle; `-n 0` to debug with pdb.
    New tests write only under `tmp_path`; a many-seed check takes `seed_cases(SEEDS)` from
    conftest (one case per plan, grouped by plan).

  After editing Python used by the open Houdini session, call `neighborhood_houdini.sops.reload_code()` and force-cook the Python SOPs (code edits don't trigger recooks).
- **fxhoudini MCP** (drives the live Houdini session): read `get_workflow_guide("discipline")` once per session; build with nodes, not code; `verify_network` after changes; **never** call `layout_children` or move existing nodes (Sam places nodes by hand).
- **Never import the Houdini AI Assistant plugin from hython**; test it only in the Houdini UI.
- Isaac Sim can't run locally. It's checked in rented cloud GPU sessions (`isaac/gpu_session`, `docs/reports/`; Sam's own runbook lives outside the repo), so the core must not depend on Isaac-specific features.

## Privacy and packaging
- Never commit secrets (the AI Assistant config holds API keys), credentials, or anything from Sam's private notes outside the repo.
- The release zip is built only by `scripts/package.py` (README, Packaging): from a
  committed ref, never a working tree; it leaves out every CLAUDE.md, `.claude/`,
  secrets, PDFs and build junk, and fails on LFS pointers or a hit from the local deny list
  (`~/.config/nbhd-package-deny.txt`, never committed).
- This repo is public. Work on branches and open PRs here; the site is served from `gh-pages`. Never push to `main` or `gh-pages`
  without Sam's yes, and ask before creating anything else on GitHub.
