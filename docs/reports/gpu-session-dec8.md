# GPU session, Dec 8 (isaac-s2-gcp, Brev GCP L4)

Times are machine-local on the Mac (12-hour). Each step: command, start/end, result, PNG paths.
Scenes: last night's exports in `presets-real/out/gpu_session/` (local merge main 24a347d + #99 + #106 126179d;
st7_clouds also #101; st7_before_convex = 24a347d alone). Captures from these are **pre-merge**: they lack #96/#97/#109.

## Go / stop

| What | Time | By |
|---|---|---|
| Sam's go for GPU use in this session | 7:15 AM (Phase A; Phase B later) | Sam |
| Box READY (`brev refresh`, `ssh $H nvidia-smi`) | 7:16 AM | isaac-s2-gcp |
| Done with GPU (box idle, coordinator stops it) | | |

## Phase A: from last night's exports

| # | Step | Command | Start | End | Result | Files |
|---|---|---|---|---|---|---|
| A0 | Upload: 1 GiB speed test, link check, scenes | `preflight.py upload --host $H --priority 4` (from presets-real) | | | Mbit/s:  · link check:  · total sent: | |
| A0b | Warm image | `ssh $H 'bash ~/isaac/repo/isaac/gpu_session/run_all.sh setup'` | | | | |
| A1-A5 | All of Phase A, detached | `ssh -f $H 'setsid nohup bash ~/isaac/repo/isaac/gpu_session/run_all.sh phaseA </dev/null >/dev/null 2>&1 &'` | | | | `~/isaac/results/session.log` |
| A1 | Curbs before/after (3 views) | C_before, C_after | | | fat curbs gone? | `results/C_*/cam_curb_*.png` |
| A1b | Motion: cars drive, people walk (3 lot cameras, `motion_views.json`) | M_motion | | | cars moved / people moved / shape changes; play test | `results/M_motion/motion_*.png` |
| A2 | Night pools on vs off (5 views each) + tonemap | N_pools, N_nopools | | | pools visible, no red/magenta? | `results/N_*/cam_*.png`, `look_*.png` |
| A3 | Tonemap readback + 18 % grey card (night + day) | task `tonemap` in N_*, D_fps | | | card sRGB / stops vs ideal; applied vs authored | `results/*/tonemap_greycard.png`, `tonemap_settings.json` |
| A4 | fps, bryn_mawr_default (target 30, min 24) | D_fps | | | sync_ms p50 → fps | `results/D_fps/results.json` |
| A5 | Preset stills, labelled pre-merge | `presets` → `results/isaac-captures-premerge/` | | | 11 stills | |

## Phase B: after the merge train pushes main

| # | Step | Command | Start | End | Result | Files |
|---|---|---|---|---|---|---|
| B0 | Final seed-7 export from main + upload | `preflight.py export --only bryn_mawr_default` then `upload` | | | | |
| B1 | Website captures | `run_all.sh one L1_day bryn_mawr_default open,site 20` | | | | `isaac-captures/` |
| B2 | Agent clips (agent from #104 on main) | `run_all.sh clip-host`; Mac: `clips.py --host $H` | | | | `isaac-captures/clip_*.mp4` |
| B3 | Streaming view: viewport grid off BY HAND (eye icon → Grid), checked by eye | | | | | |

## Log

- 7:15 AM: Sam's go in this session, Phase A now, Phase B later (after the merge train).
- 7:16 AM: `brev refresh`; box isaac-s2-gcp (brev-xcfq8763m) READY: L4 0 MiB used, no containers, images isaac-warm:local, isaac-warm:seed7, isaac-sim:6.0.0; 72 GB free; GNU rsync 3.2.8.
- 7:17 AM: upload started from presets-real (`preflight.py upload --host isaac-s2-gcp --priority 4`).
- 7:20 AM: upload, 1st try. Speed test 1 GiB in 214 s = **40 Mbit/s**. bryn_mawr_default 309 MB in 62 s; st7_near80 sent 1.36 MB.
  The link check STOPPED it: GNU rsync 3.2.8 copies identical files locally from --link-dest when mtimes differ
  (0/394 hard-linked), but sends nothing for them (sha1 verified). Check changed to bytes sent.
- 7:23 AM: upload resumed and done: all 22 scenes + gpu_session + site files, exit 0. Box disk ~6 GB more (copies, not links).
- 7:23 AM: Phase A started, detached (`ISAAC_IMAGE=isaac-warm:seed7 run_all.sh phaseA`); box clock is UTC (15:23).
- 7:34 AM: C_before (1st) done in 630 s: **open_s 546 s** (MaterialX recompiled in a fresh container), GPU memory 19.7 GB after open,
  overlay check pass (edge share 0.0). Curb views unusable: 35 mm on Kit's 20.955 mm aperture = ~60 mm full-frame (4-way = only
  asphalt; oval west = only tree crowns). Kept as `results/C_before.prev/`.
- 7:35 AM: stopped C_after ~1 min into its open (log saved: `results/C_after.killed.log`). Fixes: persistent Kit cache
  `~/isaac/kitcache/ov` (1.3 GB, seeded from isaac-warm:seed7) mounted in every container; one open per scene (A_day does curbs
  after + motion + tonemap + fps); curb views 20.4 mm (35 mm full-frame equivalent).
- 7:37 AM: Phase A relaunched: C_before -> A_day -> N_pools -> N_nopools -> presets.
- 7:47 AM: C_before (2nd, 20.4 mm) done in 600 s; open_s 546 s again: the ~/.cache/ov mount was the wrong path. Measured
  inside the running container: Kit writes compiled shaders to `/isaac-sim/kit/cache` (shadercache/, nv_shadercache/).
  **Curbs before (pre-#106):** clean curbs at the 4-way, no grass band across the oval, in Isaac. Images:
  `isaac-captures/dec8/C_before/cam_curb_{4way,oval,oval_west}.png` (tight-lens set in `C_before_tightlens/`).
- 7:47 AM: A_day started (driver stopped seconds later so the rest can use the right cache path); chain on the box:
  copy A_day's kit cache once its scene is open -> after A_day: phaseA2 (night pair, presets) -> labels1 (frame-1 check).
- 7:50 AM: coordinator: Sam SAW fat curbs in Isaac (streaming viewport, scene seed7, Road_001 4-way; screenshot 12:01 AM),
  so "doesn't reproduce" is withdrawn. Queued `road001` before the night pair: 12 candidate views (Road_001's crossings at
  y 43 / -57 / -108 x 4 azimuths, 28 m up, 18.15 mm) via Replicator and the Kit viewport, in seed7 (Sam's exact scene,
  exported 9:48 PM Dec 7), st7_before_convex and bryn_mawr_default. Chain on the box: A_day -> road001 -> phaseA2 -> labels1.
- 7:55 AM: night-sensor asked for its night-mode check (does a security camera's ISO-based night mode show in Isaac).
  Export m_a_p1 uploaded as scenes/night_mode (74 MB sent with -c). Script read (writes only under --out), copied to
  isaac/gpu_session/ext/, run via the new `run_all.sh script` (same watchdog/cache/one-container rule).
  Chain3 on the box: A_day -> road001 -> NM_night_mode -> phaseA2 -> labels1.

## Phase A results (8:00–9:17 AM; box idle 9:17–9:52 AM: my watch lapsed)
- **Cache:** Kit's compiled shaders live in `/isaac-sim/kit/cache`; mounted from `~/isaac/kitcache/kit`, scene opens
  dropped from 548 s to 100–130 s.
- **Memory:** seed 7 steady 19.95 GB (bryn_mawr_default), 19.51 GB without surroundings (only ~0.45 GB). A_day hit
  ERROR_OUT_OF_DEVICE_MEMORY on open (4 acceleration structures, ~17 MB); no other single-scene run did.
  Presets (4 per container) crashed out of GPU memory: run one preset per container.
- **Motion (A_day):** cars 3/3, walkers 4/4 move in the render; walkers' leg animation not verifiable at ~15 px.
- **fps (bryn_mawr_default, DLSS perf):** 720p overview 36, street 47.5, lot cam 55.8; 1080p lot cam 28.6.
- **Exposure (E_expo):** Kit does not apply customLayerData renderSettings on open (shutter 50 vs authored 1013.6),
  but applying them with the agent's own `_apply_render_settings` changes Replicator captures by 0.00 stops.
- **Night mode (NM_night_mode, night-sensor's script):** WORKS. Per-camera ISO (OmniRtxCameraExposureAPI) honoured:
  A 67.2 vs B 0.9; core USD `exposure` not honoured.
- **Labels frame 1:** 20.06 GB with 6 annotators; car + person classes present; box count 9 cars / 2 people vs 3 / 1
  in view: not yet diagnosed.
- **Near field:** 119 of 270 lot cameras have >5% of pixels nearer than 1.5 m (worst FrontDoor 35–41%);
  e.g. Lot_0046 FrontDoor looks through its coach lantern at 0.51 m.
- **Road_001 fat curbs:** confirmed fixed by #106. Pre-#106 Verge Curb has n-gons of up to 83 vertices; Isaac draws wide
  pale bands at every Road_001 intersection; #106 (max 4) shows thin curb + grass strip + sidewalk; 3–8% of pixels
  change per view. Sam's own scene on the box had byte-identical Verge meshes to the pre-#106 export.
  `isaac-captures/dec8/road001_before_after_sheet.png`, `pr106_before_after_r1_x43_az0.png`.
- 9:52 AM: done with GPU; coordinator stopped the box. Phase B waits for merged main.
