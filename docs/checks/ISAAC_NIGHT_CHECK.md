# Isaac check: night (≤ 10 minutes)

For the combined GPU session. Decides two things: whether the faked night lights show in RTX
real-time, and whether `night_pools` (LayoutParams; "Night Light Pools" on NBHD Streets, off by
default) can be turned on.

## What it is

No light prims at night except the moon (`/World/Environment/Moon`, a normalized distant light,
`omni:rtx:usdluxVersion = 2505` like the sun). Everything else is emission (`night.py`,
`night_usd.py`):

- **Glow** (`/World/Looks/Night/Glow`, bound to every kit `glass` / `lamp_glass` part and the
  streetlights' `Lens`): `standard_surface.emission_color` = the instance's `night_color`
  primvar; `emission` = remap / clamp / multiply of float primvars (the light's schedule on its
  instance root, the time on `/World`). Every node is in `MTLX_NODES`; only the **emission input**
  is new to Isaac. If it doesn't draw, glass stays dark (no red).
- **Pools** (`night_pools = 1`): each ground graph adds `ND_position_vector3` (world) →
  **`ND_convert_vector3_vector2`** (the one pending node) → multiply / add vector2 → two
  `ND_image_color3` maps (sRGB, clamp) → × levels → × base colour → `emission_color`. If the node
  fails, the ground renders red: that is why it is behind the switch.
- **Time**: constant primvars on `/World` from `environment.usda` (`night_dark`, `night_clock`,
  `night_scale`, `night_pool_*`). Inherited by every mesh, including the kit instances' glass.
  New to Isaac: a material reading a constant primvar inherited from `/World` through an
  instanceable reference (Karma reads it).
- **Exposure**: Kit's tonemapper shutter from the metered EV plus the low-light compensation
  (`environment.low_light_stops`; seed 7, 21:00 Oct 15: EV 2.13 → `cameraShutter` = 0.175, i.e.
  ~5.7 s at f/5 ISO 100; the same exposure as Karma's).

## Export (on the Mac, before the session)

    ../heavy.sh .venv/bin/python -c "import sys; sys.path.insert(0, 'tests'); from houdini_run import run_hython; \
      r = run_hython(['-m', 'neighborhood_houdini', 'generate', '--seed', '7', '--set', 'hour=21', \
      '--set', 'night_pools=1', '-o', 'out/st7_night'], timeout=2400); print(r.stdout[-2000:]); print(r.stderr[-2000:])"

and the same with `hour=12` to `out/st7_noon` (pools off, the default). `/World` customData of the
night export must read `night_pools = 1`; `environment.usda` holds the Moon and the `night_*`
primvars. Karma references: the PR's `night_street.png`, `night_wide.png`.

## In Isaac (≤ 10 min)

1. **Glow (2 min):** open `out/st7_night/scene.usda` (warm image: Glow is one new graph, ~80 s
   compile). Street view at the arterial T near (160.5, −31.7), looking north. Pass: lit windows
   warm (a few blue), coach lights and streetlight lenses bright, matching Karma's pattern.
2. **Pools (2 min):** same view. Pass: soft warm pools under the streetlights and porch lights, no
   red anywhere on the ground. Red → `ND_convert_vector3_vector2` fails: leave `night_pools` off
   and note it here.
3. **Exposure (1 min):** the image is dark but legible (lawns faintly blue under the moon, sky dark
   blue with a warm horizon), not a dim day and not black. Note the cameraShutter Kit shows.
4. **fps (3 min):** real-time ms per frame and GPU memory at the Lot_0094 Drive camera: night
   export vs `out/st7_noon`. Budget: no more than a few % (one more graph, ≤ 3 map textures of
   ~2070 × 1415, ~12 MB each in RGBA8; no lights added).
5. **Time change (1 min, optional):** edit `environment.usda`'s `night_clock` to 13 (1 am) and
   reload: most windows go dark, streetlights stay.

## Pass

- Glow and pools visible, no red: set `night_pools` default to 1 (LayoutParams and the toggle;
  re-run `scripts/edits/night_parms.py`), move `ND_convert_vector3_vector2` from `PENDING_NODES`
  to `MTLX_NODES`.
- Glow invisible: Isaac's MDL `standard_surface` drops `emission` → try `emission` = 1 constant
  with the weight folded into `emission_color` (multiply_color3FA, verified).
- fps or memory over budget: halve the pool maps' resolution (`night.pool_frame`).

## Night mode (≤ 5 minutes; Dec 8, PLAN §4.6 item 6)

Each security camera's `over` in `environment.usda` carries `OmniRtxCameraExposureAPI_1` with
`exposure:fStop` = 5 and `exposure:time` = Kit's global shutter (both as `scene.usda`'s
renderSettings) and `exposure:iso` = 100 · 2^Δ. Seed 7 at 9 pm: Δ = `camera_night_stops` = 6.39
(manifest environment block), ISO 8392, scene EV 2.13 (cameraShutter 0.175 → 5.714 s). Unverified:
whether Isaac 6.0 reads these per camera, and how they combine with the global tonemapper.

Run on the night export above (`out/st7_night`; night mode is on by default):

    /isaac-sim/python.sh scripts/isaac/night_mode_check.py /work/st7_night \
        --camera /World/Lots/Lot_0001/Cameras/Drive --out /work/out/night_mode

Five 1280 × 720 frames from one viewpoint and their mean 8-bit values (`results.json`):

| Frame | What | Expected |
|---|---|---|
| A `night_mode` | the camera as exported | clearly brighter than B (mean ratio > 2): lawns and walls legible, lit windows and pools clipped |
| B `scene_iso` | same camera, `exposure:iso` = 100 in the session layer | the scene's night picture (dark but legible, as step 3 above) |
| C `plain_twin` | a new camera at the same transform, no API | within 10 % of B: night mode changes no other camera |
| E `core_exposure` | ISO 100, the camera's core `exposure` = Δ stops | if A is ignored: whether Isaac reads USD's own attribute instead (`core_exposure_works`) |
| D `auto_ae` | A plus `OmniRtxCameraAutoExposureAPI_1` (Kit's live per-camera AE) | for my choice: baked Δ (A) vs live AE (D) |

Verdicts: **WORKS** (A/B > 2 and C ≈ B) → keep; **IGNORED** (A ≈ B) → frame E says whether Isaac reads the camera's
core `exposure` (stops) instead; if so, author that; **NOT ISOLATED** → read C. Also record from `results.json`: the registry's attribute
names for both APIs (`registry`), the auto-exposure attributes D got (`auto_api_attrs`) and the
`/rtx/post` dump (`rtx_post`: the real names of Kit's histogram / auto-exposure keys, which no
doc gave). Add A–D's PNGs to the PR.

## Results

**Pools (Dec 8, GPU session, via the coordinator): pass.** Seed 7 at 9 PM rendered with no red on
the ground and no measurable frame cost: `night_pools` is now on by default and
`ND_convert_vector3_vector2` is in `MTLX_NODES` (my call, Dec 8).

**Night mode (Dec 8, isaac-s2-gcp, RealTimePathTracing; `isaac-captures/dec8/NM_night_mode/`): WORKS.**
Lot_0001 Drive, 1280 × 720, mean 8-bit: A night mode 67.2, B ISO 100 0.9, C plain twin 0.9,
E core `exposure` = 6.39 0.9 (not read), D + `OmniRtxCameraAutoExposureAPI_1` 67.18 (its
`omni:rtx:autoExposure:enabled` defaults to false, so D is A: live AE not yet tried). Isaac's
registry recognises `OmniRtxCameraExposureAPI_1` (exposure:fStop / iso / responsivity / time).
The auto-exposure API's attributes: `omni:rtx:autoExposure:{enabled, adaptationSpeed, histogramFilter,
whitePointScale, histogramClamping:enabled, histogramClamping:minLuminance, histogramClamping:maxLuminance}`.
Kit's global auto-exposure keys: `/rtx/post/histogram/{enabled (false), whiteScale 10, tau 3.5, filterType,
useExposureClamping, minEV, maxEV}`; the tonemapper read `/rtx/post/tonemap/exposureTime` 5.714 s from
our renderSettings. A looks like a moonlit dusk (lawns green, moon shadows, sky lilac).
