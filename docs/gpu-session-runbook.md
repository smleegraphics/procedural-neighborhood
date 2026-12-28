# GPU session runbook (one Brev L4 session, ~2.5 h with the website shots)

One Isaac Sim session on a rented GPU. Everything that needs a GPU is batched into a few Kit
launches, highest value and highest risk first. Each measured launch is a fresh container from the warm image, so
GPU memory is measured clean and one scene's hang can't poison the next (Dec 6: "Out of resource descriptors"
after a whole neighbourhood, then a hang). **Every render on the website comes from this session** (§2h).

**The machine name is `$H` throughout; there is no default.** Notes mention both `isaac-view3` and
`isaac-s2-gcp` (GCP L4). Before the session, I run `brev ls` and pick the GCP L4 instance in STOPPED
state; then everyone sets `H=<that name>` in their shell (after `brev start`, `brev refresh` so `ssh $H` works).

Scripts: `isaac/gpu_session/`: `preflight.py` (Mac), `run_all.sh` + `session_runner.py` + `clip_host.py` (GPU
machine), `clips.py` (Mac, drives the website clips through the scene agent), `shots.json` (video recording),
`summarize.py` (Mac, after). The website's own shot list (`website/site/shots.json`, PR #102) is the source of
truth for the website stills and clips; captures land in `../isaac-captures/<id>.png|.mp4`.

## One-page summary

| T+ (min) | Step | Command (from the repo root unless noted) | GPU min | PASS | If it fails |
|---|---|---|---|---|---|
| −90 | **1 Pre-flight** (Mac, before Brev) | `preflight.py all` (+ `--only presets`, + `agent-copy`) | 0 (Mac 1.5–5 h) | `PREFLIGHT OK` | skip prio-2/3/4 variants |
| 0 | I start the machine | `brev start $H` (me only) | 3–5 | `brev ls` RUNNING | retry once after 20 min (Dec 5: placement failure, $0) |
| 5 | Upload + image | `preflight.py upload --host $H`; `ssh … run_all.sh setup` | 5–10 | image present | cache tarball path below |
| 10 | **a+c+d(day)+g + 3 website stills** L1 | `run_all.sh core` (L1→L3 in a row) | 27 | sync fps valid; walkers upright; no red; 3 stills | see each step |
| 37 | **b** L2 perf lever | (in `core`) | 12 | fps(80) vs fps(400) measured | decide from table §4 |
| 49 | **d** L3 night | (in `core`) | 10 | glow + pools, no red | `night_pools` stays 0 |
| 59 | Decide defaults | `summarize.py` on the fetched results | 5 | — | §4 |
| 64 | **e** agent + stream + `isaac_ui` screenshot | `agent_up.sh`, `agent_probe.py` | 15 | P1–P3; window screenshot | topology (d) |
| 79 | **h** website clips (8) | `run_all.sh clip-host`; Mac: `clips.py --host $H` | 25 | 8 mp4 ≤ 4 MB + posters | §2h fallbacks |
| 104 | **h** preset stills (11) | `run_all.sh presets` | 36 | 11 `preset_*.png`, no red | fewer presets; Karma placeholder stays tagged |
| 140 | **f** video shots (trimmed) | `run_all.sh shots bryn_mawr_default 01_aerial_push,02_street_t` | 10 | frames present | the website clips are the video |
| 150 | Fetch + stop | `rsync` results + captures; **me: `brev stop $H`** | 3 | `brev ls` STOPPED | — |
| — | (optional) d extras L5–L7 | `run_all.sh looks` | 15 | clouds, orient, normals cost | skip |
| — | (optional) cold compile | `run_all.sh cold` | 15 | website "compile time" tile | quote session-5's ~80 s per graph |

**GPU time: ~153 min on the main path** (was 117), ~185 min with both optional rows; ~$1/h. The website adds ~65 min:
clips ~25, preset stills ~36, stills in L1 ~2, the `isaac_ui` screenshot inside step e. To get back to 2 h, cut in this
order: optional rows, step f (the website clips double as video), half the preset stills (`--only` six of them; the
rest keep their tagged Karma placeholder), `--fast` ablation (−5).

Hard stop: set `HARD_STOP` to session start + 2 h 45 min; `run_all.sh` starts nothing after it and kills a running launch.

## 0. What changed since the last sessions (read before trusting old numbers)

- **The "7–9 fps" baseline is not a render time.** fps2 (Dec 6) read 41 fps from Kit's update loop on an
  *empty* stage, the same as on the full scene, and its Replicator capture took 125–158 ms on *any* stage,
  empty included. Session 5's 110–119 ms "RT ms" used the same Replicator step. So the real frame time is
  unknown: it may be far better than 7–9 fps. `session_runner.py` measures it properly (below) and always
  against an empty-stage control in the same process.
- **Seed 7's `Lot_0094` no longer exists** (lots renumbered since session 5). The checklists' "Lot_0094 Drive"
  camera becomes "the Drive camera nearest the street T at (160.5, −31.7)" (`nearest:Drive`; on the Dec 7
  export that's `Lot_0041/Cameras/Drive`). Session-5 numbers are therefore not same-camera comparisons.
- `agent_channel_probe.py` in the session plan is `scripts/isaac/agent_probe.py` on feat/isaac-agent.
- agent-demo-script.md's dusk is `--hour 20.25`: on Oct 15 in Bryn Mawr that's 8:15 PM, ~1 h 50 min after sunset
  (6:25 PM EDT), i.e. night. The pre-flight dusk export uses `hour=18.5`. Align the demo's variant.

### How frame time is measured (step a, used everywhere)

Per camera, `frame_time()` records three numbers:

| Field | What it is | Use |
|---|---|---|
| `sync_ms_p50` | wall time per `app.update()` with a render product on the camera and `/app/asyncRendering` off, so each update waits for its frame; 120 frames after 20 warm-up | **Primary**, when valid |
| `gpu_util_mean` | nvidia-smi utilisation sampled every 0.25 s during those frames | ~100 % = GPU-bound (a true render cost) |
| `viewport_fps` | Viewport 2.0 `ViewportAPI.fps`, if exposed headless | cross-check |
| `rep_ms` | Replicator `step(rt_subframes=1)`: session 5's method | continuity only (includes ~100+ ms overhead) |

`sync_ms` counts only if (1) the empty-stage control is < half of it and (2) hiding the map trees moves it by
> 10 % (L1 ablation). `summarize.py` prints INVALID otherwise. Then the number to quote is the **viewport
HUD fps I read in the streaming client** at the same view (step e), and the write-up says how it was read.
Unverified on 6.0 (guarded, recorded, never fatal): `/app/asyncRendering`, `ViewportAPI.fps`, the AA values
(`/rtx/post/aa/op` 3 = DLSS, 1 = TAA; read back and stored per row).

## 1. Pre-flight on the Mac (before I start Brev)

Run from a checkout at **final main**, after the evening's merges (night #98 and clouds #101 decide whether
the night and cloud variants mean anything). One command exports, one checks:

```bash
.venv/bin/python isaac/gpu_session/preflight.py plan            # the table + export commands, runs nothing
.venv/bin/python isaac/gpu_session/preflight.py all             # export (one at a time, through ../heavy.sh) + check
.venv/bin/python isaac/gpu_session/preflight.py all --priority 1   # only the core three, if short of time
.venv/bin/python isaac/gpu_session/preflight.py all --only presets --skip-existing   # website: the 11 preset scenes (skippable)
.venv/bin/python isaac/gpu_session/preflight.py agent-copy          # website clips: working copies for the scene agent
```

**Preset scenes: the real run is one command** (from the worktrees root, once #99 is merged with main and the
convex-faces fix has passed its gate). It makes a fresh local worktree at origin/main, merges the given refs (any
conflict stops it: merging belongs to the branch owners), exports bryn_mawr_default + every preset one at a time
through `../heavy.sh` (normal lane), runs the face check on every scene and preflight's check, and prints queue
wait / export time / size / verdict per preset (`out/gpu_session/exports.json`). Nothing is pushed or uploaded.

```bash
bash gpu-runbook/isaac/gpu_session/presets_real_run.sh --merge origin/feat/presets-12 --merge origin/fix/convex-faces \
  --face-check 'PYTHONPATH=python .venv/bin/python -m neighborhood.mesh_faces {scene}'
```
The face check (v2-road, `neighborhood.mesh_faces`, on fix/convex-faces until it merges) lists every mesh whose faces
aren't convex and planar (Isaac/RTX fans them wrongly: the "fat curb"), exits 1 if any. Once both branches are on main,
drop the `--merge` flags.

| Variant | Prio | Settings (seed 7) | Size | For |
|---|---|---|---|---|
| `bryn_mawr_default` | 1 | the preset of that name (= defaults, seed 7, 3 pm; plain `--seed 7` if presets aren't on main) | ~300 MB (35 MB layers + 256 MB assets) | a, c, d, g, day shots |
| `st7_near80` | 1 | `surroundings_near=80` | ~35 MB new | b |
| `st7_night` | 1 | `hour=21 night_pools=1` (skipped if #98 isn't on main) | ~35 MB + pool maps | d night, night shot |
| `st7_dusk` | 2 | `hour=18.5` | ~35 MB | dusk shot |
| `st7_clouds` | 2 | `cloud_cover=0.3` (visible clouds need #101) | ~35 MB | dome swap, clouds shot |
| `orient` | 2 | `scripts/dev/normal_orientation.py` | < 5 MB | normals orientation |
| `st7_nonormals` | 3 | `ground_normals=0` | ~35 MB | normals cost |
| 11 presets (group `presets`) | 4 | `generate --preset <name>` (presets/*.json, #99): their own seed, roads, settings and time | ~35–60 MB each | website `preset_<name>` stills; `grand_estates_dusk` also clip_preset |

- Export time: one seed-7 export per heavy slot, each up to 40 min cap (timeout 2400 s; the night checklist's
  number). Seven exports run in series, so start ~90 min before the session or use `--priority 1`. The 11 preset
  exports are another ~3–5 h in series: start them first thing, or in 2 heavy slots with the coordinator's OK, and
  skip any that aren't done when the session starts (the website keeps its tagged Karma placeholder for those).
  **Ask the coordinator before running more than two** (session rule).
- `check` (seconds, pxr only): scene.usda + all 10 layers + manifest + `assets/environment/sky.exr` exist;
  upAxis Z / 60 tcps / `/World`; `/World` customData (`ground_normals`, `night_pools`) and the manifest's params
  match the variant; Isaac exposure in the root layer; how many of a variant's `assets/` files have the same
  CONTENT as bryn_mawr_default's (what the upload hard-links instead of sending; mtimes differ per export). Prints `PREFLIGHT OK` or the problems.
- **Upload** (after I start the machine), from `presets-real` (where last night's exports are):
  `.venv/bin/python isaac/gpu_session/preflight.py upload --host $H --priority 4 [--dry-run]`
  (`--priority 4` includes the 11 presets). In order:
  1. **Speed test:** a timed 1 GiB of random bytes to the box's `/tmp`, then deleted. It prints Mbit/s, the measured
     upload cost (`--no-speed-test` skips it).
  2. Makes `~/isaac/{scenes,repo,results,site}` and rsyncs `isaac/gpu_session/` (only: the agent's `isaac/exts` there
     survive).
  3. Sends bryn_mawr_default whole (~309 MB), then every other variant with `-c --link-dest=../bryn_mawr_default`.
     `-c` is needed: every export stamps new mtimes (`scene_assets.py` copies with `copyfile`), so plain
     `-a --link-dest` links nothing. Measured on the Mac: 0/394 linked and 309 MB sent without it, 394/394 and
     1.4 MB with it.
  4. **Link check** after the first linked variant (st7_near80): counts hard-linked asset files on the box against
     the local content match (394). It STOPS if the box's GNU rsync didn't link them. That's unverified until then:
     the Mac's sender is openrsync.
  5. The rest: ~20–50 MB of layers each. ~1.2–1.3 GB in all (vs ~5.5 GB unlinked), the website's `site_cameras.usda` + `shots.json` to `~/isaac/site/`,
  `out/gpu_session/agent/` (the clips' working copies) to `~/isaac/scenes/agent/`, and marks preset scenes
  (`preset.flag`) for `run_all.sh presets`.
- **Image on the machine.** `run_all.sh setup` keeps `isaac-warm:local` if present. Otherwise it pulls
  `nvcr.io/nvidia/isaac-sim:6.0.0` (~4 min) and restores our cache tarball, which must be uploaded first:
  `rsync -a ../isaac-feature-probe/warm-cache/isaac-6.0.0-caches-seed7.tgz $H:isaac/` (315 MB; our
  compiled caches only, never NVIDIA's software). On the Dec 6 GCP machine, `ISAAC_IMAGE=isaac-warm:g3` reuses the
  Dec 6 image if it is still on disk (`docker images`).
- Checklist before I start Brev: `PREFLIGHT OK` · `git log -1` = final main · `brev ls` (me) shows the instance
  STOPPED (not deleted) and `H` is set to its name · this runbook open · `HARD_STOP` chosen.

## 2. Session order

Launch the core batch detached (an ssh drop must not kill it), then watch:

```bash
S=~/isaac/repo/isaac/gpu_session
ssh -f $H "HARD_STOP=$(date -v+2H +%H:%M) setsid nohup bash $S/run_all.sh core </dev/null >/dev/null 2>&1 &"
ssh $H 'tail -f ~/isaac/results/session.log ~/isaac/results/L1_day.log'      # [gpu] lines, one per step
rsync -a $H:isaac/results/ out/gpu_session/results/ && python3 isaac/gpu_session/summarize.py out/gpu_session/results
```
(`HARD_STOP` is read on the machine in its own time zone: give it in the machine's local time, `ssh $H date`.)

### a. Load + fps/GPU-memory baseline: L1 `bryn_mawr_default` (~25 min with c, d-day, g)

- Runs: `control` (empty stage, 60 warm-up updates first: the Dec 5 open-right-after-start segfault), `open`,
  `fps` (overview, street T, nearest Drive; DLSS performance vs TAA; Drive also at 1080p), `ablate`, `people`,
  `look`, `dome`.
- Expect: open ~230 s warm (fps2: 234 s), GPU memory ~19.5 GB of 23 (fps2). Frame time: unknown (§0).
- PASS: `open` finishes under the 40-min cap; `sync_ms` valid (§0); first-frame red share 0.
- Capture: `results/L1_day/` (results.json, `first_frame.png`, `look_*.png`, `people_*.png`, `dome_*.png`).
- FALLBACK: open hangs (log silent 8 min → killed) → rerun L1 alone with `--fast`
  (`run_all.sh one L1b bryn_mawr_default control,open,fps,people 25 --fast`); `sync_ms` invalid → take the HUD fps in
  step e at the same three views; still Kit-crashes → `docker logs`, then the scene without people
  (hide in step e) to isolate.

### b. Perf lever: L2 `st7_near80` vs L1 (~12 min)

- `surroundings_near` 400 → 80 replaces the full-model ring trees from 80 m out with proxies (the suspected
  memory and fps lever). L1's ablation also hides each system once (map trees, ring, ring trees, people, cars,
  lots): render-only, hidden prims stay in memory, so memory comes only from L2.
- PASS (a decision, not a test): both numbers measured at the same views. See §4 for what ships.
- Capture: L2 `look_*.png` against L1's to judge whether the horizon looks worse at 80.
- FALLBACK: if 80 isn't enough, L1's ablation names the next lever (largest drop when hidden).

### c. People skinning (inside L1, ~3 min)

- `people` puts a camera 5 m from the 3 walkers nearest the street T at t = 20 s and 20.5 s and reads
  Replicator's `bounding_box_2d_tight` per walker. Skinned: boxes taller than wide (h > 1.5 w), and the
  width changes between the two times (legs swing). Session 4's failure (raw bind pose, lying flat, arms out)
  gives wide, rigid boxes. Then it switches every `rig` variant (`/World/Pedestrians/_Prototypes/Person/*`)
  to `posed` in the session layer and captures the fallback.
- PASS: every box upright and ≥ 1 walker changes shape; look at `people_*_0/1.png` to confirm.
- FALLBACK for the recording: posed walkers (the `rig=posed` variant = `people_skinned=0`, a still mid-stride
  mesh gliding along the walk): fine in wide shots; drop shot 03 (close walkers). Write-up: "People walk and
  idle with UsdSkel in Houdini/Karma; Isaac 6.0 draws our skinned layout in bind pose, so the Isaac scene uses
  the posed variant (`people_skinned=0`)". Fix after the session (suspect: `skel:animationSource` on
  the outer Xform + instanceable SkelRoot, untested).

### d. Look checks (L1 day, L3 night, L5–L7)

| Check | Where | PASS | FALLBACK |
|---|---|---|---|
| Materials | every `look` (red share < 0.1 %) | no solid red anywhere | red = a MaterialX node failed: name the material from the image, set its look to minimal / off |
| Normals look | L1 `look_street_t.png` | lawn and asphalt show relief, no red | `ground_normals` default 0 (`scripts/edits/streets_ground_normals.py`, PLAN §13) |
| Normals orientation | L6 `orient.png` vs Karma `orient.png` | "+u"/"+v" quads bright | +v/−v swapped → green flipped in Isaac: default off, note it |
| Normals cost | L7 vs L1 frame time + memory | ≤ +1 GB, frame time within noise | default off |
| Night glow | L3 `look_street_t.png`, `night` block | windows warm, lenses bright | `emission`=1, weight into `emission_color` (ISAAC_NIGHT_CHECK.md) |
| Night pools | L3 | soft warm pools under streetlights, porch lights and lit ground-floor windows; lawns and road near the lamps visible; no red/magenta | red/magenta = `ND_convert_vector3_vector2` failed: `night_pools` stays 0; pools missing but windows glow = same verdict |
| Night views (night-tune) | L3 `cam_*` + `look_*` | Lot_0001–0003 FrontDoor (`--cams`), street loop + cul-de-sac (`isaac/gpu_session/night_views.json`: isaac-driver's fly-camera poses of last night's `seed7_night_street_loop/culdesac.png`, derived from the seed7_main_9pm plan's roads 4 and 5, 18 mm, 1.7 m; if the final export's roads moved, re-derive them from `plan_data.streets`) | — |
| Pools cost | L3 vs L3b (`st7_night_nopools`, same night without pools) | fps within a few % (3 RGBA8 maps ~47 MB with mips, one lookup per ground graph) | halve the pool maps |
| Curbs before/after, PR #106 (~6 min) | `run_all.sh curb`: C_before (`st7_before_convex`) vs C_after (`bryn_mawr_default`), `cam_curb_*.png`, 3 views from v2-road (`curb_views.json`: 4-way at (44.2, 43.0) from ~15 m south, the oval loop from 90 m, its west end), 35 mm, 3 pm | before: curbs and grass strips as wide bands across corners and the oval; after: thin curbs and strips following the road | after still banded = the split didn't reach Isaac: compare `mesh_faces` on the uploaded scene |
| Glow probe (optional, ~3 min) | L8 `cam__World_ProbeCam.png` (night-tune's `night_glow_probe.py`, branch isaac-night-probe f173b4d; camera 13 m back, all 7 panels) | top row (200 nits): which panels glow at all, incl. CONTROL and (f); bottom row (4 nits): whether a window level clips | read per the script's docstring table |
| Night exposure | L3 `night.tonemap` | dark but legible; shutter ≈ 0.175 | note it; recording uses dusk |
| Night cost | L3 fps vs L1 | a few % | halve pool maps (`night.pool_frame`) |
| Clouds dome swap | L1 `dome` (DomeLight file → st7_clouds' sky.exr) | `changed_after_s` < 5 s | live cloud change = reload in the agent |
| Clouds look | L5 `look_*` | clouds visible, not mirrored/upside down | dome orientation bug: write it down, ship clear sky |

Fill the Results sections of `docs/checks/ISAAC_NIGHT_CHECK.md` (#98) and `docs/ISAAC_NORMALS_CHECK.md` from these.

### e. Scene agent + streaming (~15 min, me watching)

On feat/isaac-agent (or main once merged), per agent-demo-script.md "GPU probe":

```bash
rsync -a isaac/ $H:isaac/repo/isaac/              # adds the extension; no --delete (keeps gpu_session/)
ssh $H 'bash ~/isaac/repo/isaac/gpu/agent_up.sh /work/scenes/bryn_mawr_default/scene.usda'
ssh -N -L 8899:127.0.0.1:8899 $H &
PYTHONPATH=python .venv/bin/python scripts/isaac/agent_probe.py --out out/agent_probe \
  --scene /work/scenes/bryn_mawr_default/scene.usda --second /work/scenes/st7_night/scene.usda \
  --restart "ssh $H 'bash ~/isaac/repo/isaac/gpu/agent_restart.sh {scene}'"
```
- PASS: P1 channel, P2 open, P3 cameras + captures (P7 second scene in one process and P8 restart are bonuses).
- Streaming: Brev's gateway renumbers ports; set `STREAM_IP SIGNAL_PORT MEDIA_PORT` from `brev ls`/the
  console (agent_up.sh header). Dec 5: Crusoe blocks it; the GCP L4 worked Dec 6.
- **Also read the viewport fps HUD** at the three standard views: the human cross-check for §0.
- FALLBACK: P1/P2 fail → topology (d) for the demo (Karma stills), `docker logs isim`; P7 fails but P8 passes
  → keep the live demo, cut the restart in the edit.

### f. Recording captures (~10 min, trimmed: the website clips double as video)

1. **Live agent demo** (the beats in agent-demo-script.md), screen-recorded on the Mac from the streaming client:
   1a–1c cameras/hide, 2a–2b dusk/night, 3 fly, 4a–4b generate + reload. One take per beat; retake only 3.
2. **Scripted shots** (`shots.json`: 8 shots, 1920×1080, 30 fps, 5–8 s each), one launch per scene, *after*
   the §4 decisions (use `st7_near80` instead of `bryn_mawr_default` if 80 ships: edit the `scene` fields):
   ```bash
   ssh -f $H "setsid nohup bash $S/run_all.sh shots bryn_mawr_default </dev/null >/dev/null 2>&1 &"     # 01-05
   # then st7_night (07), st7_dusk (06), st7_clouds (08)
   ```
   Eye/target positions are seed-7 first guesses: check them against L1's `look_overview.png` and edit
   `shots.json` (then `rsync isaac/`) before launching. Assemble on the Mac:
   `ffmpeg -framerate 30 -i out/gpu_session/results/S_bryn_mawr_default/shots/02_street_t/%05d.png -c:v libx264 -pix_fmt yuv420p -crf 16 02_street_t.mp4`
- PASS: every shot has `seconds × 30` frames, no red, people/cars move between frames.
- FALLBACK: behind schedule → shots 01, 02, 04, 07 only (`run_all.sh shots bryn_mawr_default 01_aerial_push,02_street_t,04_security_drive`); a hang → the live stream recording is the video.

### h. Website shots (~65 min of GPU): every render on the site comes from Isaac

Source of truth: `website/site/shots.json` (PR #102, 6d99dfa). Free cameras: `website/out/site_cameras.usda`
(`/SiteShots/<id>`, Z up, m), added to each stage as a session-layer sublayer (never saved into the scene). Output:
`~/isaac/results/isaac-captures/<id>.png` on the box → `rsync -a $H:isaac/results/isaac-captures/ ../isaac-captures/`;
clips are written straight to `../isaac-captures/` by `clips.py`. All stills are RTX Real-Time 2.0 with 32 accumulated
subframes (what Isaac shows, settled), 1920×1080 unless the shot says otherwise.

| Kind | Shots | Where | Command | PASS |
|---|---|---|---|---|
| 3 stills | `hero` (2560×1440), `surroundings_edge`, `isaac_back_cam` (Lot_0077 Back) | L1, task `site` | in `run_all.sh core` | files exist, red share 0, view matches "shows" |
| 1 window | `isaac_ui` (2560×1440): the Isaac Sim window, Stage panel on /World/Lots, a camera selected | step e, streaming client | me: macOS screenshot of the client window, sized to 2560×1440 px (⇧⌘4, Space) | it is the full app UI, not a viewport capture |
| 11 stills | `preset_<name>` (all presets but bryn_mawr_default's own scene) from `/SiteShots/preset_view` | 3 containers × ≤ 4 scenes | `ssh -f $H "setsid nohup bash $S/run_all.sh presets …"` | 11 files; a rerun skips captured ones |
| 8 clips | `clip_clouds, clip_hide, clip_dusk, clip_night, clip_fov, clip_fisheye, clip_height, clip_preset` | `clip_host.py` (agent extension + recorder) | below | 8 × .mp4 (H.264, 30 fps, 6 s, ≤ 4 MB) + poster .png |
| 3 history | `isaac_sky_before/after`, `isaac_lens_probe` | already captured | — | provenance checked: Isaac (below) |

**Clips.** The change is made by the scene agent's own tools, live, in the running Isaac (the same path the model
takes; `python -m scene_agent tool …`, no model, the website captions the prompt and the call). `clip_host.py`
runs `neighborhood.agent` (feat/isaac-agent, 19 commits ahead of origin: the `set_camera` / `set_time_of_day {at,
cloud_cover}` / `refresh_layers` tools the clips need are only on that local branch: push it first) and records:
~2 s (60 frames) before the change, a pause while the agent's call lands (layers rewritten on the Mac by
`live.py`, rsynced, `refresh_layers` in Kit; or `set_visible`; or `load_scene`), ~4 s (120 frames) after. Video time
is render time: the agent's wall-clock latency (a second for lighting, ≤ 40 s for the first `set_camera`, minutes for
the preset load) is cut at the change, as the website asked for clip_preset.

```bash
# box: stop agent_up's container if step e left it running; then the clip host on the agent's working copy
ssh $H "bash $S/run_all.sh clip-host /work/scenes/agent/bryn_mawr_default/scene.usda"
ssh -N -L 8899:127.0.0.1:8899 $H &                                   # the agent's channel
# Mac (from this checkout): checks every call against the agent's tools.json first; --dry-run prints everything
python3 isaac/gpu_session/clips.py --host $H --agent-repo ../isaac-agent \
  --agent-set scenes.dir=$PWD/out/gpu_session/agent --agent-set sync.remote=$H \
  --agent-set sync.remote_dir=/home/ubuntu/isaac/scenes/agent --agent-set sync.isaac_dir=/work/scenes/agent \
  --agent-set "isaac.restart_cmd=ssh $H 'bash $S/run_all.sh clip-host {scene}'"
```
(`remote_dir` is the box's home: check `ssh $H echo ~`. The `--agent-set` keys are the topology TOML's
`[section] key`; confirm with the isaac-agent worker.) Order and starting states (`clips.py` SETUP): clouds (3 pm
clear) → hide (all visible) → dusk (3 pm) → night (from dusk) → fov (120°) → fisheye (2mp_varifocal) → height
(2.6 m) → preset (3 pm, then `load_scene grand_estates_dusk`). Each clip: ~1.5 min render + agent call; ~25 min all.

- FALLBACK: one clip fails → rerun it alone (`--only clip_x`); `set_camera` re-aim breaks the render product → the
  clip records Lot_0077's camera from a free camera on the same spot (edit shots.json view); `load_scene` hangs →
  skip clip_preset (the page shows its Karma placeholder, tagged); the clip host dies → `run_all.sh clip-host` again
  (the agent's restart_cmd does this itself).
- Not verified (no GPU): the recorder's pause/resume across `refresh_layers` and `load_scene`; Replicator following a
  camera that `set_camera` moves and re-lenses (fisheye through the OpenCV fisheye schema rendered in the Dec 7 lens
  probe); ≤ 4 MB at CRF 20–32 for 6 s of 1080p (`clips.py` steps CRF up until it fits).

**History images: provenance checked (all three are Isaac):**

| Shot | File | Made by | Verdict |
|---|---|---|---|
| `isaac_sky_before` | pr-media `fix-isaac-sky/1_before_street.png` | commit 8a44ca1 (Dec 5, 5:16 PM): "fix/isaac-sky before/after (Isaac Sim 6.0, mainline seed 7)"; HURDLES "black sky … (Dec 6)" bisect on the L4 | **Isaac.** 640×360. Scene = Dec 5 mainline seed 7 (v0 geometry: cone/blob trees), so "v0 scene" is fair; the date is Dec 5 evening, not Dec 6 |
| `isaac_sky_after` | pr-media `fix-isaac-sky/3_plus_usdlux2505_street.png` | same commit; the third bisect step (matte off lights + `usdluxVersion 2505`) | **Isaac.** 640×360, same caveats |
| `isaac_lens_probe` | pr-media `v2-sensors-p2p3/Cam_Fisheye.png` | commit bf29fb7 (Dec 7, 2:38 AM); `scripts/isaac/lens_distortion_probe.py` (SimulationApp headless, RealTimePathTracing, emissive markers, `Cam_Fisheye` = OpenCvFisheyeAPI 160°) writes `<name>.png`; HURDLES "fisheye … 1.7 px median" | **Isaac.** 1280×720 |

Low resolution: the two sky images are 640×360; show them small or side by side.

### g. Website metrics (4 tiles)

From `summarize.py out/gpu_session/results --write` → `metrics.json`:
**fps** (L1 sync fps at the Drive view, 720p DLSS perf, only if valid; else the HUD reading, labelled),
**GPU memory** (L1 after open), **load time** (L1 open_s, warm cache), **compile time** (`run_all.sh cold`
open_s − warm open_s; if not run, quote "~80 s per distinct MaterialX graph, compiled once per machine",
session 5). Screenshots for the section: L1 `look_street_t.png`, `look_overview.png`, L3 `look_street_t.png`.

**`st7_before_convex`** is the one scene not exported by `preflight.py export` (its code must predate #106). On the Mac,
once, normal lane:

    git -C ~/Documents/repos/neighborhood-generator worktree add ../neighborhood-generator-worktrees.nosync/curb-before 24a347d
    cd ../neighborhood-generator-worktrees.nosync/curb-before && ln -s ../presets2/.venv .venv && cp -R ../presets2/.deps .deps
    O=<gpu-session out>/st7_before_convex   # e.g. ../presets-real/out/gpu_session/st7_before_convex
    ../heavy.sh .venv/bin/python -c "import sys; sys.path.insert(0, 'tests'); from houdini_run import run_hython; \
      r = run_hython(['-m', 'neighborhood_houdini', 'generate', '--seed', '7', '-o', '$O'], timeout=2400); sys.exit(r.returncode)"

`preflight.py upload` then sends it with the rest.

## 3a. No grid, gizmos or HUD in any capture

Last night's `isaac-screens/seed7_night_*.png` show Kit's viewport grid on the ground. Every capture path here is
covered:

| Path | Used for | How overlays are kept out | Checked by |
|---|---|---|---|
| `session_runner.py` (SimulationApp + Replicator render products) | all measured launches, site + preset stills, video shots | `/persistent/app/viewport/displayOptions = 3094`, re-asserted at start (`overlay.py`) | empty-stage check, below; exit 3 before any capture if it fails |
| `clip_host.py` (SimulationApp + Replicator, agent extension) | the 8 website clips | same setting, before the extension opens the scene | same check; the agent isn't started if it fails |
| streaming app (`agent_up.sh` → `runheadless.sh`, the full Isaac UI) | step e probe, live demo, `isaac_ui` screenshot | add `--/persistent/app/viewport/displayOptions=3094` to agent_up.sh's runheadless args (feat/isaac-agent's file); if the grid still shows, turn it off by hand in the viewport's display menu (eye icon → Grid) | by eye, before recording; `isaac_ui` must not show it |

**The setting is cited, not guessed.** 3094 is the value Isaac Sim 6.0's own SimulationApp passes at launch
(`--/persistent/app/viewport/displayOptions=3094`, in every probe log, e.g. `isaac-feature-probe/results/session3/A/run_s3_A.log`
line 384). Every SimulationApp + Replicator capture so far shows no grid (e.g. `results/s5/A/ys_st7_safe/*.png`), so
the gridded night shots came from the streaming viewport. What each bit of 3094 means is not verified here, so the value
is re-asserted as a whole, not decoded. Whether the full streaming app's Viewport 2.0 grid obeys this setting is
also unverified: hence the manual fallback and the by-eye check.

**The check** (`overlay.check`, first thing in every runner/clip-host process): an empty stage, a camera looking down at
z = 0 (where Kit draws its grid), one 640×360 capture through the same Replicator path, then the share of pixels that
differ from their 3×3 neighbourhood mean by > 10 levels. Smooth sky or gradients score 0 and lines score high. The
threshold is 0.1 %. Measured on the Mac on real images: last night's dim night grid (floor region) 1.06 %; a clean
session-5 sky 0.0; a synthetic gradient 0.0. The result and `overlay_check.png` are in each launch's `results.json`.

## 3. Watchdog and cost control

- Each launch: `timeout --signal=KILL <cap>` on the docker run (caps 8–45 min, per launch in `run_all.sh`).
- **Log silence**, not CPU: the runner prints `[gpu] HH:MM:SS …` per step and every 20 s while a stage loads,
  from Kit's main loop only (a hung Kit goes quiet even at 100 % GPU: the Dec 6 hang the CPU check missed for
  25 min). `run_all.sh` kills a launch whose log is silent `SILENCE_S` = 480 s.
- Known hang: "[Fatal] Out of resource descriptors!" after a whole neighbourhood, then no exit → one scene per
  container (done), and the silence kill.
- `HARD_STOP=HH:MM`: no launch starts after it; a running launch is killed.
- GPU memory/utilisation/temperature once a minute in `results/gpu.log` (its own file, so it can't mask silence).
- ssh: launch detached (`ssh -f … setsid nohup …`); never `pkill -f <pattern>` over ssh (it kills its own shell).
- Results survive a kill: `results.json` is rewritten after every task and after every fps/ablation row.
- **End**: `rsync -a $H:isaac/results/ out/gpu_session/results/`, then **I run
  `brev stop $H`** and checks `brev ls` says STOPPED. A throwaway instance (`isaac-tmp-*`) needs
  `brev delete` and a second `brev ls` (Dec 6: one sat in DELETING after 4 tries).
- Cost: the GCP L4 ~$1/h; the plan is ≤ 2 h.

## 4. Decision table: what the results change tomorrow

| Result | Ship | Write-up | Recording |
|---|---|---|---|
| fps(400) ≥ 30 | `surroundings_near` 400 (no change) | "N fps at 720p DLSS on an L4, whole scene" | bryn_mawr_default |
| 24 ≤ fps(400) < 30 | 400 | meets the 24 minimum; name the next lever from the ablation | bryn_mawr_default |
| fps(400) < 24 ≤ fps(80) | **default 80** (LayoutParams + Surroundings HDA + `hip_overrides`), PLAN §13 row | both numbers; why 80 | st7_near80 for day shots |
| both < 24 | 80 + the largest ablation lever as a parked fix | measured fps honestly + what costs most | 80; shorter shots |
| sync fps INVALID | no change from fps | quote the HUD fps with "read from the viewport" | — |
| GPU memory > 22 GB at 400, < at 80 | 80 | memory headroom on a 24 GB card | 80 |
| people pass | `people_skinned` 1 | animated people in Isaac | shot 03 in |
| people fail | **my call**: default 0 for Isaac (most people open it there) vs keep 1 | the §2c sentence | posed; shot 03 out |
| night glow + pools pass | `night_pools` default 1; node into `MTLX_NODES` | night lighting claims | shot 07 |
| pools red | `night_pools` 0 | glow only | shot 07 without pools |
| normals pass | `ground_normals` 1 | relief maps in Isaac | — |
| normals fail (red / wrong lean / cost) | `ground_normals` 0 | why | — |
| dome swap live | — | agent changes clouds live | demo beat |
| clouds mirrored | dome rotation fix (after the session) | clear sky only | shot 08 out |
| agent P1–P3 pass | — | live agent demo | live beats |
| agent P1/P2 fail | — | topology (d) | Karma stills |
| clips: a tool call misbehaves live | — | the clip shows what Isaac did; else drop that clip | page shows the tagged placeholder |
| preset stills not all done | — | — | the page tags the remaining Karma placeholders |

## What this plan has and hasn't checked

Verified on the Mac (no GPU), website stage: `clips.py --dry-run` checks all 8 clips' calls (setup + change: 22 calls, plus the opening load_scene)
against the local feat/isaac-agent `agent/tools.json`: names, argument names and enums all match; `preflight.py upload
--dry-run` lists the site files and scene copies; the 3 history images read from pr-media and looked at.
Earlier: all scripts compile (`py_compile`, `bash -n`, shots.json parses);
`preflight.py plan` and `check` run against the Dec 7 seed-7 export (feat/isaac-agent) and pass; the runner's
USD logic (views, nearest lot camera, walkers at t = 20 s, the 30 `rig` prims, every hidden group path,
session-layer cameras) ran against that export with Kit stubbed out; `summarize.py` on synthetic results.

Not verified (needs the GPU): every Kit/Replicator call in `session_runner.py`, specifically `/app/asyncRendering`,
`ViewportAPI.fps`, the AA values, `bounding_box_2d_tight` on skinned meshes and its `primPaths` info, the live
DomeLight file swap, `delta_time=0.0` in shots; `run_all.sh` on Linux (`date -d`, `stat -c`); the timings above
(estimates from fps2/session 5); the shot positions.
