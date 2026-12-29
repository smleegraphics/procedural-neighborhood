# Neighborhood Generator: write-up

Repository: https://github.com/smleegraphics/procedural-neighborhood

> Every number below was measured on the code it describes; where a later change wasn't re-measured,
> the text says so.

## In short
A procedural pipeline that turns a seed and 85 settings into a realistic Bryn Mawr, Pennsylvania-style suburb
(streets, lots, houses, yards, gardens, trees, parked and moving cars, walking people, three security cameras per home,
any time of day from morning to night, and a distant view so the map never visibly ends) and writes it as layered USD
that loads in NVIDIA Isaac Sim 6.0. It runs as a chain of Houdini 20.5 HDAs with a live viewport, or headless from one
command an agent can call; both write identical files. Twelve presets give twelve recognisably different places.

| | |
|---|---|
| Sim constraints | USD; Z-up; metersPerUnit 1; 60 timeCodesPerSecond; defaultPrim; same seed → same files: **all checked on every export** |
| Scale (default map, seed 7) | 600 × 420 m · 90 lots and houses · 270 cameras · 815 map trees + ~10,300 ring trees · 144 parked + 10 driving cars · 16 walkers |
| Range over the 12 presets | 13–242 houses (39–726 cameras), 390–3,270 map trees, 2–23 driving cars, 4–50 walkers |
| Tests | 587 tests (pure Python plan checks, USD checks, Houdini end-to-end); a 300-plan sweep (seeds 0–99 × 3 road networks) gates street and lot changes |
| Isaac Sim 6.0 | Loads and renders on a rented L4. Seed 7 at 1280 × 720: 36–51 fps by view (target 30, minimum 24); at 1920 × 1080, 27 fps on a security camera. 3.9 GB of GPU memory in all (20.0 GB before the trees shared their model) |

## 1. What was built
One HDA per stage, each calling tested Python for its decisions and native Houdini nodes for geometry:

```
Streets → Lots → House Placement → Houses → Yard Layout → Trees → Cars & People → Cameras → Environment → Surroundings → USD Export
```

- **Streets and lots.** An arterial along one edge, collectors cutting the map into superblocks, and one street
  pattern per block (cul-de-sac cluster, loop, crescent, grid fragment, estate, green block), chosen from the block's
  size and position. Every bend is a circular curve no tighter than its road class's design radius; junctions are at
  least 150 ft apart (the township's subdivision rule) and snap exactly onto their parent road. Lots are strips along
  each street, pie slices round cul-de-sac bulbs, and flag lots reached by long private drives in deep block interiors.
  Three road networks (`mainline`, `older`, `postwar`) set the mix.
- **Houses.** Four styles (stone colonial, Tudor revival, clapboard colonial, stone ranch), each a few boxes with
  their own gable or hip roof, walls split by per-style bay rules into windows, doors and blanks. Windows, doors,
  shutters, garage doors and coach lights are instanced kit pieces; only the shell is unique per house. CC0 photo
  textures for stone, stucco, clapboard, slate and shingle, tinted per house. Attached and detached garages, porches,
  chimneys, Tudor half-timber, dormers, gutters, trim. No two neighbours alike (checked).
- **Yards.** House Placement reserves the house, garage and drive before the house exists; Yard Layout finishes the lot
  around the real doors: front walk, drive, patio, pool, beds, and zones that tile the lot exactly. Per-street
  decisions (sidewalk or not, stone walls, setback) and per-style yard styles (fences, hedges, walls). Props: patio
  sets, grills, umbrellas, loungers, mailboxes, sheds, play sets. Planted beds: layered shrubs and perennials spaced by
  each model's measured leaf cover.
- **Trees.** Oak, spruce and azalea grown with SideFX Labs in Houdini, saved once as USD and instanced: street trees in
  the verge, yard trees, woods in deep open land and at the back of deep lots, parkland on narrow strips.
- **Cars and people.** A lane graph and a walk graph built from the plan. Households own 1–3 cars (a share at home,
  parked nose-in on the drive); moving cars follow closed routes with physics-based speed profiles, stop signs and a
  junction timetable, and loop seamlessly every 120 s. People are 14 rigged Microsoft Rocketbox characters sharing a
  walk cycle through USD value clips, skinned in Houdini and Karma. Walkers move along their paths in Isaac
  (measured); whether the walk cycle plays there wasn't confirmed. Animation is keyed at 10 Hz on the 60 fps stage.
- **Security cameras.** Three per home (front door, drive, back), mounted 2.1–3.0 m up from the house's own
  geometry, each aimed at the zone it guards and checked for a clear lens against the house as built (walls, roofs,
  porches, gutters, and every facade kit piece: windows, doors, coach lights), fences and yard props: nothing within
  0.5 m across the field of view, and no more than 5% of the frame blocked within 1.5 m. Real sensor presets from datasheets and Isaac's own camera library, including an OpenCV fisheye. Coverage of
  the guarded zone, with trees as partly see-through volumes, is written to the manifest per camera.
- **Time of day.** Sun from NOAA's solar formulas at Bryn Mawr's latitude and the local clock; a Preetham clear sky
  blended to CIE overcast by cloud cover, with visible clouds painted in, baked to an HDR image; real light units (sun in lux, sky in nits) and an
  exposure from an incident meter. Night: moon, twilight, lit windows, coach lights and streetlights faked with one
  emissive material switched per light by primvars, so changing the hour rewrites one small layer. Light pools under
  streetlights, porch lights and windows are baked into the ground, on by default. Each security camera can switch to
  a night mode that raises its own gain, as real ones do.
- **Surroundings.** Past the map edge: roads running on, ring houses and trees, a closed tree line, hills to 5 km, and
  haze baked into colours. Checked per camera: no ray below the horizon reaches empty space (seed 7: 282 of 282
  cameras saw past the edge before; none after).
- **Ready for simulation.** A semantic class label on every surface and object on the map (`SemanticsLabelsAPI`) except the garden-bed
  plants (1.8% of the pixels in one security-camera frame tested; see Known limits; the surroundings past the map edge are unlabelled by design), static colliders
  on ground, roads, houses and boundaries, kinematic bodies on cars and people.
- **Control.** `hython -m neighborhood_houdini generate --preset NAME --seed N --set name=value -o out/x`; the full
  parameter list is a JSON schema (`neighborhood.params.schema()`) so an agent can discover it. Twelve presets. A scene
  agent (Claude) can generate scenes and drive a live Isaac Sim viewport: change the time, swap camera lenses, fly a
  camera.

## 2. How it works
**Decide as data, then build.** Each stage's decisions are plain Python (`python/neighborhood/`, ~21,600 lines):
shapes, lines and numbers, unit-tested and deterministic, with no Houdini dependency. Houdini turns the data into
geometry inside each HDA and gives the live viewport and parameter interfaces. The USD Export HDA (Solaris) writes the
stage. The same `export.write` runs behind the Write USD button and the headless command; hashing a scene written each way
gave byte-identical files (checked by hand, `docs/HURDLES.md`), and a test checks that two headless runs do.

**Layered USD, one file per concern.** `scene.usda` (Z-up, metres, 60 tcps, `defaultPrim = /World`) sublayers
`layout`, `homes`, `dressing`, `vegetation`, `traffic`, `pedestrians`, `security`, `surroundings` (binary `.usdc`)
and `environment.usda` (text). A new time of day rewrites only `environment.usda` (plus the sky image and the root's exposure). Each lot is one branch
(`/World/Lots/Lot_0042`) whose parts come from different files. Optional parts are simply not authored. What each lot
holds is recorded on the lot and in `manifest.json`, so a tool can ask "which lots have pools?" without reading geometry.

**Instancing where it pays.** Kit pieces, trees, props, cars and people are instanceable references to one
prototype each, with a semantic label on each instance root. Isaac's renderer shares a prototype's geometry across
its copies only while nothing below the label differs per copy; the label itself doesn't break sharing (probed). A
per-tree leaf tint on each tree root broke it: every tree became its own copy, 16.5 GB of a 20.0 GB scene. Each
tree's tint now snaps to one of four looks per model, and each (model, look) is a shared class the trees reference,
so seed 7's 816 trees draw from 36 prototypes and the whole GPU total is 3.9 GB. Cars and people still carry a colour
on each copy, so by the same rule they likely don't share; at 154 cars and 16 people that sits inside the ~1.4 GB not
yet broken down. PointInstancers are used only for unlabelled filler, such as the garden-bed plants and the
surroundings (0.26 GB), because Isaac gives PointInstancer copies no per-copy label or bounding box (probed).

**Determinism.** One master seed, and a named random stream per entity (`stream(seed, "yards/Lot_0042")`), never one
long shared stream. A change upstream then can't reshuffle everything after it (it did once: the flaky-walker hurdle).

**Isaac first.** Isaac Sim can't run on the Mac this was built on (M1, no NVIDIA GPU), so every feature not yet proven in
Isaac (per-instance primvars, MaterialX nodes, alpha cut-outs, labels inside instances, kinematic bodies, lens
distortion) was probed on a rented GPU (short sessions on an NVIDIA L4) before being built for real. The rules they
produced (e.g. exactly one UV set named `st`; float4 primvars into texture scale, never float3) are enforced at export.

**Grounded in prior work.** Road → block → lot → building (Vanegas et al.), split-grammar facades (CGA), placement
along roads (NVIDIA's Structured Domain Randomization), design radii from the Florida Greenbook, junction spacing from
Lower Merion's subdivision ordinance, IDM car following, Preetham sky, Ward's low-light display ratio. Sources:
`docs/RESEARCH.md`.

## 3. Key decisions
The full log with rejected alternatives is `docs/PLAN.md` §13. The ones that shaped the project:

| Decision | Why |
|---|---|
| Logic in tested Python, wrapped in one HDA per stage | Testable and agent-editable decisions, plus a live Houdini viewport. All-native networks would have been hard to test; Python-only would have hidden Houdini |
| Houdini Indie, not Apprentice/Education | The free tiers write `.usdnc`, which only Houdini reads |
| Plain USD core; Isaac-specific features optional | Isaac stays off the critical path; the scenes load in any USD tool |
| Instanceable references with labels, not PointInstancers, for anything a perception model should see; nothing per copy below the label | Isaac gives PointInstancer copies no label and one shared box; a per-copy value on an instance root stops RTX sharing its geometry |
| Traffic periodic by construction (closed routes, lap times dividing a 120 s loop, phase timetable at junctions) | Simulated car-following drifts and never repeats, so a looping clip would jump |
| Cars stay on real pavement past the map edge (a turning circle off-map), never hidden | Isaac's 3D box annotator still boxes invisible prims |
| Night faked with emission switched by primvars; one light prim (the moon) | Thousands of real lights would sink the real-time frame; changing the hour rewrites one small layer, not the town |
| Breadth first: every system v0 → v1 before any v2 polish | A complete, clean pipeline beats deep half-features in a few days |
| Performance gate on every merge (cook, generate, preview, suite timings) | Speed beats features once anything is slow |

## 4. Hurdles
The five that shaped the project most are told in short in `docs/HURDLES.md`, "The main hurdles". Every problem, in order, with what was measured and how it was fixed, is in its "Engineering log" (78 entries, Problem → Root cause → Fix → At scale). A few worth reading:

**Isaac fan-triangulated our concave ground.** In Isaac, curbs looked metres wide and sidewalks swept across corners.
Karma and Houdini looked right. *Cause, measured:* every ground piece was one polygon per shape, up to 1,583
corners, and USD leaves triangulation to the renderer. Houdini and Karma triangulate properly; Isaac's RTX Hydra fans
from the first corner, so a 90 m² curb drew 5,095 m². One road's curb was 833 faces of up to 83 corners. *Fix:* the
export splits every non-convex or non-planar face into a constrained Delaunay triangulation in its own plane, points
unchanged (8.9 s on seed 7); that curb became 2,339 faces of at most 4 corners. The scene check fails on any such face.
Checked in Isaac: 12 views of one road's three junctions, before and after, same cameras. 3–8% of pixels per view
changed by more than 30 levels, and the wide pale bands became a thin curb, grass strip and sidewalk. *Lesson:* when
the preview renderer and the target differ, export what both read the same way, and add a numeric check for what the
preview can't show.

![Isaac Sim, the same junction before and after convex-face export](media/isaac_curbs_before_after.jpg)

**A live time change crashed Isaac Sim.** Switching an open scene to night from the scene agent killed Kit in 4 of 8
tries. Each try was counted with GPU memory logged every second, so memory was ruled out. *Cause:* the live update
re-synced every rewritten layer from disk, the root layer included. In Kit the open root layer also holds the
viewport's runtime render product, which the file doesn't have, so the sync deleted it and RTX rendered into nothing.
*Fix:* never sync the root layer; apply its render settings as Kit does on open (0 crashes in 8). A second crash
followed: a live environment change briefly needs ~2.7–3.3 GB more (measured twice: dusk → night, night → 3 PM), on a
card the scene then nearly filled (20 GB of 23). Since the trees share their model the scene takes 3.9 GB, leaving
~19 GB free: filmed live on the fixed export, dusk → night peaked at 6.2 GB with no crash (22.5 GB and out of
memory before). Changes that add or remove
prims now reopen the scene and restore the view. *Lesson:* a file is not the open layer it came from; and count
intermittent crashes, because one survivor proves nothing.

**Night with no lights.** At 9 PM in live Isaac there were no lit windows or streetlights, only a dark sky. The time
inputs on `/World` were right, but nothing read them: 0 meshes were bound to the night glow material, and all 1,528
window-glass meshes were on the plain matte. *Cause:* the scene on the GPU machine had been exported before the night
system merged. The live time change had rewritten only `environment.usda`, `scene.usda` and the manifest, over
geometry layers from the night before. Ruled out first: a 7-panel probe stage showed RTX resolves the glow material's
primvars through every authoring path we use. *Fix:* re-export. A fresh export from main lit 498 of 1,528 windows at
9 PM, none clipped. The live tool already detected a scene without night lights; it now puts that warning first in its
reply, and the agent tells the user. *Lesson:* a live tool must check that the scene supports the change it is asked
for and say so, rather than silently author inputs nothing reads.

**Free licences can't produce the deliverable.** Apprentice and Education write `.usdnc`; Indie writes plain USD.
Confirmed with a tiny export opened by plain `pxr` before building anything.

**USD at 24 fps instead of 60.** hython's USD writer takes Houdini's global frame rate. `hou.setFps(60)` comes first,
and the check on every export catches a regression.

**Isaac's first look: white-hot sun, black sky, plastic surfaces.** Measured with an 18% grey card in Isaac and
Karma: the sun ~15,000× too bright, the sky black. *Causes:* the sun was authored with `normalize` off, which Karma
reads as the disc's radiance and RTX as illuminance (the 0.53° disc's solid angle is the 15,000×); levels were scaled
for Karma's "white = 1", while Isaac's camera is physical; no materials, so RTX used a glossy fallback. Then, after
the fix: the matte material bound on `/World` was inherited by the dome light, and RTX switches off a dome light that
has a material (not in NVIDIA's docs); and without `omni:rtx:usdluxVersion = 2505` RTX reads lights by legacy rules,
π too bright. *Fix:* real units throughout (sun in lux, sky in nits), exposure from one incident meter applied where
each renderer reads it, materials bound so lights never inherit them, and export checks with planted faults for each.

**One shared random stream made the walker count flaky.** Any change upstream reshuffled every draw after it. *Fix:*
a named stream per entity. It is now a project rule.

**Hidden cars still got ground-truth boxes.** Cars "parked" underground between map exits were invisible but still
boxed by Isaac's 3D bounding-box annotator, and swept invisible colliders across the map. *Fix:* off-map turning
circles on real pavement; nothing is ever hidden.

**Roads a car couldn't follow.** Polyline corners had zero radius. *Fix:* every corner is a circular curve of at least
the class's design radius (Florida Greenbook), with lanes, curbs and markings following from it.

**A full cook took minutes.** Profiled: 131.9 s, of which the plan rebuilt 8 times (once per stage) was 79.5 s and
per-point Python loops over USD arrays most of the rest. *Fix:* one memoised, read-only plan per settings and numpy
passes per mesh, pinned to the old code by tests: 18.4 s, byte-identical output. Later, binary layers cut seed 7 from 10.3 to 2.0 MB and stage open from 0.16 to 0.05 s.

**Isaac doesn't use its own lens schema on its own cameras; its OpenCV pinhole drifts at wide angles.** Fisheye
presets use the OpenCV fisheye model (rendered to 1.7 px of the equations); pinhole presets carry no distortion.

## 5. Results
**Default map, seed 7 (`bryn_mawr_default`).** 600 × 420 m, 4 superblocks, 15 roads, 2 cul-de-sacs, 90 lots and
houses, 67 patios, 22 pools, 128 boundary runs (fences, walls, hedges), 89 mailboxes, 270 cameras, 815 trees on the
map plus 10,332 in the surrounding ring and 101 ring houses, 144 parked and 10 driving cars, 16 walkers.
The scene's own layers total ~37 MB (dressing 28 MB, homes 4.8 MB); with its copied assets (textures, kit, trees,
cars, people) the folder is ~300 MB.

**The twelve presets** (Dec 8 exports, before the final merges):

| Preset | Network | Houses | Cameras | Map trees | Parked / driving cars | Walkers | Time |
|---|---|---|---|---|---|---|---|
| bryn_mawr_default | mainline | 90 | 270 | 815 | 144 / 10 | 16 | Oct 15, 3:00 PM |
| old_main_line_estates | older | 13 | 39 | 3,274 | 23 / 4 | 4 | Nov 4, 2:00 PM |
| grand_estates_dusk | older | 17 | 51 | 2,209 | 55 / 3 | 7 | Jun 21, 7:45 PM |
| village_grid_morning | older | 125 | 375 | 1,306 | 217 / 14 | 30 | Apr 22, 8:30 AM |
| infill_small_lots | mainline | 242 | 726 | 490 | 131 / 20 | 30 | Mar 15, 12:30 PM |
| postwar_culdesacs_dusk | postwar | 89 | 267 | 389 | 110 / 10 | 28 | Sep 22, 6:24 PM |
| summer_family_postwar | postwar | 54 | 162 | 949 | 54 / 10 | 19 | Jul 12, 4:00 PM |
| wooded_lanes_morning | postwar | 82 | 246 | 2,442 | 107 / 4 | 10 | May 20, 8:00 AM |
| crescents_overcast | mainline | 68 | 204 | 1,284 | 103 / 10 | 16 | Apr 20, 11:00 AM |
| parkland_superblocks | mainline | 32 | 96 | 2,185 | 62 / 12 | 13 | Sep 26, 3:30 PM |
| weekday_rush_mainline | mainline | 98 | 294 | 736 | 122 / 23 | 50 | Sep 16, 7:45 AM |
| quiet_sunday_evening | mainline | 95 | 285 | 855 | 121 / 2 | 6 | May 17, 7:00 PM |

Every one passed the export's scene check (stage metadata, labels, no absolute paths, convex planar faces, plan checks).

**Timings.** Headless export of one preset: 103–320 s wall in one batch, which ran three exports at once
with Houdini capped at 3 threads each. Seed 7 alone now takes 212 s, up from 101.5 s on Dec 7's main; the cause
hasn't been profiled. The interactive cook, preview and test-suite times in §4 and the README were measured
earlier on Dec 7–8 and not re-measured after the final merges.

**Realism against real Bryn Mawr** (`scripts/analysis/compare_bryn_mawr.py`): 84% of real junctions are T's and half of
mapped driveways run over 60 m; the manifest's `realism` block measures the same quantities per scene (junction
mix, winding, lot area, frontage, setback spread, driveway lengths). Final main, 20 layouts on each of the three
road networks against Bryn Mawr's parcels and OpenStreetMap (p10 / median / p90):

| | Bryn Mawr | Generated (60 layouts) |
|---|---|---|
| Lot area, m² | 173 / 1,780 / 4,679 | 1,009 / 1,496 / 2,784 |
| Frontage, m | 6.4 / 27.7 / 67.7 | 18.1 / 27.6 / 35.0 |
| House footprint, m² | 122 / 257 / 420 | 120 / 151 / 188 |
| House to road centreline, m | 13.7 / 23.0 / 51.7 | 16.3 / 18.8 / 21.6 |
| Setback spread along a street side (std), m | 3.8 / 8.4 / 16.7 | 0.3 / 0.4 / 0.4 |
| Lots per cul-de-sac | 1 / 4 / 6 | 3 / 4 / 6 |
| Lots with no house | 6.2% | 0.2% |

The medians match on frontage and lot area. The generated town is more uniform than the real one: lot sizes span a
narrower range, houses are smaller (a median of 151 m² of footprint against 257) and sit closer to the road, and
setbacks along a street vary by centimetres where real ones vary by metres.

**In Isaac Sim 6.0 (RTX Real-Time 2.0, NVIDIA L4):**
- Loads, with no failed (red) materials; MaterialX ground graphs match Karma (r ≈ 0.89–0.99).
- First open compiles each distinct material graph once (~80 s each); a warm cache brings it to seconds.
- **Frame rate**, seed 7 (`bryn_mawr_default`), RTX Real-Time 2.0, DLSS performance mode (read back from the
  renderer), measured as Replicator's synchronous render rate. Target 30 fps, minimum 24.

  | View | 1280 × 720 | 1920 × 1080 |
  |---|---|---|
  | Overview of the whole map | 35.8 fps | |
  | Street | 43.8 fps | |
  | A house's Drive security camera | 50.8 fps | 26.9 fps (27.4 with TAA, no DLSS) |

  Measured Dec 28, one run, with the GPU at 91–100%. The tree fix saved memory, not frame time: before it, the same
  views ran at 36.1, 47.5, 55.8 and 28.6 fps. The scene changed between the two runs as well, so the 1–9% drop isn't
  explained.
- **GPU memory** (`nvidia-smi`, median, fresh container, 1280 × 720): 3.9 GB in all, of which Isaac itself with an
  empty stage takes 2.0 GB. Before the tree fix the same total was 20.0 GB (19.7–21.5 GB across runs): Isaac 2.0, the
  map's trees 16.5, surroundings 0.26, homes 0.17, the rest ~1.4. The first open after the fix took 302 s against
  126 s before, likely a one-time shader compile for the new tree looks (unconfirmed). A live dusk → night change now
  peaks at 6.2 GB (22.5 GB and a crash before). A second session on Dec 28 read 3,460 MiB for the same preset with
  newer code, 1,737 MiB of it Isaac itself.
- **Night**, seed 7 at 9 PM: lit windows, porch lights and streetlight pools all render, with no failed (red)
  materials in any view. Light pools on the ground show clearly and cost nothing measurable (fps and memory within
  noise of `night_pools` off), so they are on by default.
- **Camera night mode**: real security cameras raise their
  gain at night instead of keeping a photo exposure, so each camera can carry its own exposure
  (`OmniRtxCameraExposureAPI`). Below, a Drive camera at 9 PM with ISO raised 6.4 stops: mean pixel 67 vs 0.9 for
  the same view at ISO 100, and 0.9 for a plain twin camera in the same frame, so the gain stays on that camera.

  ![Isaac Sim, a security camera in night mode (ISO +6.4 stops), 9 PM](media/isaac_night_mode_drive_camera.jpg)
- Curbs after the convex-face fix: right in all 12 junction views checked (§4, image above).
- Stills of all twelve presets (Karma renders from one fixed view): the project website's Presets section
  (`site/index.html`; images in `site/img/shots/preset_*.jpg`).

## 6. Known limits
- **Small maps.** Maps smaller than about 580 × 410 m can fail to plan: street patterns scale down with their blocks,
  while the street design rules (junction spacing, curve radius, cul-de-sac turnarounds) are fixed in metres. The
  defaults (600 × 420 m) are clean on every seed tested (0–99 on each road network).
- **Curb ramps.** Sidewalks end in ramps only where the corner pieces happen to make them; there are no warning pads;
  painted crosswalks can meet a full-height curb (66 across 30 plans); about 6 sidewalk dead ends per plan (mostly a
  sidewalk meeting a road with none opposite). A fix is written (ramps with pads at every painted crossing; dead ends
  6 → 3.8) but not merged.
- **Walkers.** On rare seeds a walker is dropped when its crossing waits don't settle (a car's timing flips it
  between a long and a short wait). A fix is written but not merged.
- **Driveways** cross the sidewalk as driveway paving, not sidewalk (seed 7: 82 of 90 drives), by decision.
- **Lush beds are mostly hydrangea**: it is the only dense rounded shrub in the library, so it makes most foundation
  groups.
- **A few cameras have no mount with a clear near field.** Placement rejects a mount with more than 5% of the
  frame blocked within 1.5 m and tries the next. Where none passes, it keeps the least blocked one, and the
  manifest reports it per camera (`near_blocked_pct`). That leaves 6 of 270 cameras over 5% on seed 7 (worst 28%),
  6 of 144 on seed 3 and 7 of 294 on seed 10; 294 of 13,200 across 60 test plans. Most (214) are back cameras
  beside a patio umbrella's canopy. The rest (80) are front doors, nearly all on Tudor houses where the door sits in
  a narrow alcove: the walls either side, with their stone and trim, fill up to 58% of the frame within 1.5 m at
  every mount. Most of those cameras still see the path they guard (median 87%; 2 of the 80 under half). Measured against the same solids (house, facade kit, yard), the old placement had 119 of 270
  over 5% on seed 7 (worst 42%, coach lanterns 0.3 m off the wall in front of the lens). Isaac's own depth
  check, a separate measure (rendered depth, 480 × 270, trees included), counts 117 → 7 on the same two scenes,
  and agrees camera by camera: every camera it flags, this measure flags too, but for one at 5.1% in Isaac and
  5.0% here.
- **Driveway aprons can step where a sidewalk crosses a drive at an angle**: 45 mm typical, 66 mm at most, in 8 of
  2,125 drives across 30 test plans. The export counts these as a warning (`stepped_drives` in the manifest) rather
  than refusing the scene. Planned fix: grade each drive as one surface (a harmonic or least-squares fill between the
  lowered curb and the walk's edge).
- **Walkers sometimes cut across the lawn** instead of using the front walk.
- **Garden-bed plants carry no semantic label** (1.8% of the pixels in one security-camera frame tested). Isaac Sim
  6.0 doesn't read semantic labels inside a PointInstancer (probed), and the beds' plants are point-instanced. Fix:
  each plant as an instanceable reference, measured at +14% export time and +0.23 MB of files (GPU memory not
  measured; it stays small only if the plants share their prototypes, with no per-plant values below the label).
- **More uniform than the real town.** Against Bryn Mawr (§5), houses are smaller (median footprint 151 m² against
  257), sit closer to the road (18.8 m to the centreline against 23.0) and setbacks barely vary along a street (0.4 m
  against 8.4).
- **Curb ramps meet 1:12 only at verges of 3.25 m or more** (default 3.5; at 2.5 m they reach 1:6.7): the ramp
  spans the verge rather than being lengthened.
- **Home Density gives fewer homes at the top of its range.** Seed 7, mainline, everything else default: 0.5 → 54
  lots, 0.8 → 84, 1.0 → 90, 1.3 → 112, 1.6 → 95. Cause not yet investigated. Some values between fail the
  export's checks on seed 7: 1.2 is refused before anything is written (a house's footprint outside its placed
  rectangle, lot 66); 1.4 is written, then fails the scene check (one shoulder's area 0.10 m² off the manifest, against
  a 0.08 m² tolerance), so the files are on disk but the command reports the failure. 1.0 and 1.3 pass. Other seeds not
  measured.
- **A colonial's front can be bare while its sides have shutters** (seed 7, lot 40). By design: a front too narrow for
  shuttered windows beside its door gets bare windows (`house_facades.py`), but next to shuttered sides it can read as
  a mistake.
- **Tree canopies read dark from below.** Leaves use UsdPreviewSurface, which can't transmit light, so a camera under
  a canopy sees leaf undersides lit only by sky through the gaps. Planned fix: a translucent leaf material (MDL
  thin-walled transmission) for leaves. Measurements in `docs/HURDLES.md`.
- **Isaac's streaming viewport** shows its grid until it is turned off by hand (eye icon → Grid).
- **Seasons and weather.** Trees keep summer leaves all year; no rain, wetness or fog yet. Presets only promise what
  renders.
- **Isaac at 1080p** runs at 26.9 fps on a security camera: over the 24 fps minimum, under the 30 fps goal.
- **Night stills need camera exposure.** A plain Replicator capture at night comes out ~5 stops dark: Kit doesn't
  apply the scene's tonemap settings on open, and applying them doesn't change Replicator's output. Exposure on the
  camera itself (ISO through `OmniRtxCameraExposureAPI`) works: it brightened a night frame about 75×.
- **People** share one walk cycle and one idle; the Rocketbox set has few children and no dark-skinned women.
- **Houdini Indie files.** The HDAs and demo scene are Indie (`.hdalc`, `.hiplc`). Using the scenes needs only USD;
  regenerating them in a commercial Houdini is unverified (ask SideFX).

## 7. What's next
- **IR night mode for the security cameras.** Most security cameras switch to infrared after dark: the IR-cut filter
  lifts, the camera's own IR LEDs light the scene, and the image goes black and white. Today's night mode models only
  the exposure (colour, lit by street and window lights). An IR mode would add an IR illuminator per camera (bright
  near field, falling off by ~10–30 m) and a near-infrared reflectance per material, measured as the visible albedos
  already are: foliage bright, asphalt dark. That's the night imagery most real cameras produce.
- **More variety:** more house styles (Dutch colonial, foursquare, twins), more dense shrubs, seasons (fall colour,
  bare winter trees), wetness and fog.
- **Real places:** Bryn Mawr's own street map from OpenStreetMap through the same steps; real elevation (USGS 3DEP).
- **Scale out:** batch generation of thousands of seeds with PDG or a cloud queue; a Houdini-free assembly path
  (assets pre-built, scenes assembled in plain Python) for teams without Houdini.
- **More sensors:** non-visual material properties (LiDAR reflectance, radar, thermal) on kit pieces; a Replicator
  dataset export that uses the semantic labels already in the scene; a robot or vehicle with sensors.
- **Simulation fidelity:** dogs, idle poses and turn signals; daily rhythm (more traffic at commute times); Isaac's own
  people system on the marked walkable surfaces.
- **Neighbourhood blocks past the map edge:** today the surroundings are roads running on with simple houses along
  them, then forest. Low-detail blocks (streets and box houses from the same generator, unlabelled, shared geometry)
  in the mid ring would make the town continue in aerial views.
- **Backdrops:** photographic or Gaussian-splat far views in place of the baked ring.
- **The fixes already written:** curb ramps, walker settling, small maps, cameras clear of coach lights.
