# Neighborhood Generator: Build Plan

> **Canonical plan.** If anything else disagrees with it, this file wins; update it when a decision changes (and log the decision in §13).
> Related: `RESEARCH.md` (why), `HURDLES.md`, `IDEAS.md`, `WRITEUP.md` (results).

---

## 1. The project in one minute

- **What:** a tool that generates realistic suburban neighborhoods (streets, houses, yards, trees, cars, people, security cameras) from a handful of settings and a random seed, and saves each one as a 3D scene in **USD** format.
- **Why:** robotics and camera-AI teams need many varied, realistic scenes to train and test on. I wanted to see how far I could get on a sim-ready world generator, with Claude Code agents, a Houdini MCP and a rented GPU for the Isaac checks. These scenes are seen through home security cameras.
- **Who uses it:** anyone loading the scenes in **NVIDIA Isaac Sim 6.0**, a robotics simulator.
- **How:** a chain of **Houdini 20.5 HDAs** (one per stage, with parameters and a live viewport), each calling tested Python logic. The same chain runs from the command line for automation. Output is USD.
- **Look:** based on **Bryn Mawr, Pennsylvania**: stone colonials, Tudors, curving roads, big old trees. I grew up there.
- **Build order and how it went against this plan:** §8.

## 2. What the spec asks for, and where this plan covers it

| Requirement | Where it's met |
|---|---|
| USD scenes that load in Isaac Sim 6.0 | §5 USD output, §9 two cloud GPU checks |
| Z-up, 1 unit = 1 metre, 60 frames per second, default prim set | §5, checked automatically on every run (§9) |
| Same seed → same scene | §6 seeds; tested (§9) |
| Controllable by an API an AI agent can use | §6 `generate(params, seed)` + discoverable parameter schema |
| Houses from modular parts, with material and colour variation | §4.2 |
| Varied lot sizes, orientations and setbacks | §4.1, §4.3 |
| Paths, fences, driveways, bushes, mailboxes | §4.3 |
| Road network with cul-de-sacs, crescents and grids | §4.1 (five street patterns) |
| Procedural trees, plants and props; distant hills | §4.4 |
| 10+ distinct configurations, scalable to hundreds with instancing | §6 presets, §5 instancing, §8 scale test |
| Morning, midday, dusk, night | §4.7 (any time, not just four) |
| 3 security cameras per home: wide lens, 2–3 m high, real lens values | §4.6 |
| Minimum parameters: home density, size, road type, vegetation density | §6 |
| Zip, README, screen recording, write-up with hurdles | §8 phase 5 |
| Optional stretch | Traffic and pedestrians (§4.5), weather (§4.7) |

---

## 3. How it works

### 3.1 One chain of HDAs, driven two ways
Each stage is a Houdini Digital Asset (HDA): a node with its own parameters. Inside, a Python node calls the stage's logic from our Python package and outputs geometry, so results show live in the viewport. Where Houdini nodes are clearly better (curbs, extrusions, scattering), the HDA uses native nodes.

```
Streets → Lots → House Placement → Houses → Yard Layout → Trees → Cars & People → Cameras → Environment → USD Export
```

- **Interactively:** open `houdini/neighborhood.hiplc`, change "road network type", "pool share" or the seed, watch the neighborhood update. The last node writes the USD.
- **Automated:** `hython -m <package> generate --preset postwar_dusk --seed 42` runs the same chain without Houdini's window. This is what an AI agent calls, and what a sweep of hundreds of seeds uses (Houdini's task system, PDG).
- **Both give identical USD** for the same seed and settings: both call the same writer, and hashing a scene written each way matched (checked by hand; a test checks that two headless runs match).

### 3.2 Inside each stage: decide as data, then build
```
PLAN    plain Python in our package: decisions as data (lines, shapes, numbers)   ← unit-tested, deterministic
BUILD   Houdini nodes inside the HDA turn the data into geometry
WRITE   the USD Export HDA (Solaris) writes scene.usda + one file per concern + manifest.json
CHECK   plain Python (pxr) opens the result and runs the tests
```
- **Why:** the decisions stay testable and agent-editable, and don't depend on Houdini; Houdini gives the live viewport, the parameter interfaces and the geometry.
- **Why lot planning is split around the house:** the yard and the house depend on each other. The driveway must reach the garage, but the front walk must start at a front door that only exists once the house is designed. **House Placement** reserves space for the house, garage and driveway; **Yard Layout** finishes the yard around the real house (§4.3).

### 3.3 What we hand over
```
<repo>/
  python/neighborhood/      the logic: streets, lots, house placement, houses, yards, trees, traffic, cameras, sky, night
  python/neighborhood_houdini/  the Houdini side: SOP/LOP code, the export, the headless `generate` command
  houdini/otls/*.hdalc      one HDA per stage (Houdini Indie)
  houdini/neighborhood.hiplc  demo scene with the HDA chain wired up
  assets/                   house kit, props, plants, trees, cars, people, textures (ASSETS.md)
  presets/*.json            twelve saved setting files
  scripts/, tests/          setup, asset builds, HDA edit scripts, Isaac probes; the test suite
  README.md, docs/WRITEUP.md, ASSETS.md, recording
```
Generated scenes go to `out/<name>/` (scene.usda + layers + manifest.json + the assets they use); they are not
committed, and the zip can carry one pre-generated scene (`scripts/package.py --with-scene`).
- **Loading scenes** needs only Isaac Sim (or any USD viewer).
- **Making new scenes** needs Houdini (the HDAs and hython). Because the logic lives in a Houdini-independent Python package, a Houdini-free assembly path stays possible later (open question §11).

---

## 4. What gets generated

Each system lists what it makes, how, and its three quality levels (see §7: v0 placeholder → v1 real → v2 polish).

> The three interactive explainers were made during design and predate some names (e.g. "site plan A/B" is now House Placement / Yard Layout). Where they differ, this file wins.

### 4.1 Streets and lots

1. **Main roads first.** A busy **arterial** road runs along one edge of the map (like Lancaster Avenue). One to three gently curving **collector** roads cross the map and cut it into large, irregular **superblocks** (~200–400 m).
2. **Each superblock gets one street pattern**, the way real suburbs were built one development at a time:
   - **Cul-de-sac cluster:** a spine with branches ending in turnaround bulbs
   - **Loop:** a street circling inside the block
   - **Crescent:** a U-shaped street that leaves and rejoins the main road
   - **Grid fragment:** a few short straight streets (older areas)
   - **Estate:** no street inside, large lots with long driveways
   - **Green block:** a park, woods or campus with no houses (Bryn Mawr has colleges, parks and woods covering large areas)
3. **The pattern is picked from the block's properties:** grids near the arterial (the oldest part of town), estates on big blocks, cul-de-sacs and loops further out, the occasional green block. Neighbour rules: no two estates side by side.
4. **Streets bend like real streets.** Every bend in a centreline is a circular curve no tighter than its class's design minimum (Florida Greenbook Table 16-3: local 15.2 m at 15 mph, collector 50.6 m at 25 mph, arterial 83.8 m at 30 mph), so the largest car can follow every road. Corners too close for separate curves merge into one; a reverse curve with no room loses its smaller corner. The build fails if a road bends tighter, measured as a vehicle sees it (the circle through points 2 m apart).
5. **Streets connect exactly.** Every side street is snapped onto its parent road. The build fails if a junction misses its road, two streets cross outside a junction, an angle is too sharp, junctions are too close, or a cul-de-sac is longer than ~150 m.
6. **Road surfaces are made in 2D:** each street is widened by its class (arterial ~12–14 m, collector ~9–10 m, local ~7–8 m), all are merged, then corners are rounded into curbs. Cul-de-sac bulbs are circles. **Blocks = everything that isn't road**. Houdini adds height: curb, sidewalk, asphalt.
7. **Lots:** strips along each street, cut at lot widths. **Flag lots** fill deep block interiors: a lot behind the street-front lots, reached by a long private driveway (half of Bryn Mawr's mapped driveways are over 60 m). Two neighbouring flag lots can **share a driveway** that forks near the back; the shared part is stored on its own (`/World/SharedDrives`), each lot owns its branch. Every lot records its **access path** to the street, so a lot doesn't have to touch the street. Leftover pieces become woods or big yards.
8. **Second mode:** Bryn Mawr's real street map from OpenStreetMap, run through the same steps.
9. **Realism we can measure:** the share of T-junctions vs crossings, dead ends, how winding the streets are and driveway lengths, compared with real Bryn Mawr. A first look at the real map (Dec 4): 84% of junctions are T's; half of mapped driveways are over 60 m (`RESEARCH.md` §10).

| v0 | v1 | v2 |
|---|---|---|
| Main roads, superblocks, all five patterns, snapped streets with checks, flat road strips, street-front lots with access paths | Merged roads with rounded curbs, sidewalks, flag lots and shared driveways, green blocks (woods or park), real-street mode, sizes calibrated to Bryn Mawr, realism numbers | Driveway cuts in curbs, smooth driveway forks, rolling terrain, better lot splitting for odd blocks |

**Rejected:** pure Wave Function Collapse tiles (can't guarantee a connected network; looks like a grid). A warped grid (too many four-way crossings; real suburbs are mostly T-junctions). SideFX's ready-made road tool (forum reports of broken intersections).

### 4.2 Houses

1. **A house is a few boxes:** main block, plus optional side wing, rear wing, garage, porch, or a Tudor front gable.
2. **Each box gets its own simple roof** (gable or hip). Where boxes meet, the roofs overlap and form valleys naturally.
3. **Each visible wall is split by rules:** floors → window bays → window, door or blank. Style rules add symmetry, a centre door, grouped Tudor windows.
4. **Houdini builds walls and roofs and places a small kit** of windows, doors, garage doors, shutters, dormers and chimneys. Kit pieces are stored once and reused everywhere (instancing). **The goal is high fidelity:** kit pieces and textures come from free public sources wherever good ones exist (licence checked per piece); only what's missing is modelled.
5. **Four styles**, each one rule set:
   - **Stone colonial:** local grey-brown schist, symmetric, shutters, end chimney
   - **Tudor revival:** steep front gable, stucco and dark timber over stone
   - **Clapboard colonial:** painted siding, front porch
   - **Stone ranch:** smaller one-storey family home, stepped roofline, picture window (from my Bala Cynwyd reference)
6. **Every house is generated for its lot, from a shared kit.** Only the shell (walls and roofs, a few boxes: cheap) is unique; windows, doors and trim are instanced kit pieces and all houses share a handful of materials, so it scales to hundreds of lots. Variety comes from the boxes, roof types, garage kind and side, facade choices and colour palette. **No two neighbouring houses are identical** (style + layout + palette), and a check enforces it. Repeated shells may later be shared automatically if measurements call for it.
7. **Windows:** recessed glass with a dark backing, no interiors; some light up at night.
8. **Materials:** free (CC0) tiling PBR textures (ambientCG, Poly Haven): stone, stucco, siding, slate, shingle, trim.
9. **Feeds other systems:** collision shapes, labels per part, and three camera mounting points (front door, garage corner, back corner).

| v0 | v1 | v2 |
|---|---|---|
| One box with a pitched roof per lot, facing the street | Boxes + roofs + wall rules, four styles, kit, textures, per-lot variety, attached and detached garages | **Done (PR 1):** symmetric colonial fronts about the centre door, door and shutter paints, panelled shutters, coach lights, chimneys, Tudor stone ground floor and half-timber. **Done (PR 2):** fascia, rake and soffit trim, gutters and downspouts, door surrounds, clapboard corner boards, round porch columns with railings, muted garage and back door paints (half without lights). **Done (PR 3):** gable dormers on colonials (1–3, symmetric about the door, 35–45° roofs that stay under the main ridge). Later: shed dormers, more styles |

**Rejected:** SideFX's ready-made building tool (made for tall buildings; reported breakage). Roofs computed over the whole footprint (only produces hip roofs; breaks on odd shapes). Downloaded whole-house models (little variety, their doors unknown to Yard Layout, licences). A fixed house library (identical houses side by side).

### 4.3 Around the house: driveways, walks, yards, patios, pools

1. **House Placement** (before the house): choose the style, the setback from the street, the area the house must fit in, the garage kind and side, and the driveway route (a straight strip on street-front lots; a long, possibly curving drive on flag lots). **Garages are attached** (drive straight to the garage end of the front) **or detached** (drive down the side yard to a garage behind the house; Placement reserves its rectangle too). **Houses on one side of a street share a setback** with small jitter (Lower Merion's actual "predominant setback" rule).
2. **House** (§4.2) is built inside that area, which fixes the real door positions. **The hand-off** (`python/neighborhood/houses.py`, module docstring; checked by `check_houses`): each house gives its `footprint` (everything the house body covers, attached garage included), its `parts`, a `front_door` and `back_door`, and a `garage` (attached or detached, with its own outline and door). A `Door` has a centre on the wall, a facing, a width and a **landing**, the ground point where paving meets the building. `built(house)` is everything on the ground; `house_walls(house, placement)` gives walls tagged front / back / left / right with door openings cut out; `eave_overhang` says how far the roof reaches past the walls. Promises: the footprint is the union of the parts, inside Placement's rectangle; the garage door ends the driveway and faces along it; the front door faces the access with a free landing and is clear of the garage door; the back door faces away, free landing, not on the garage.
3. **Yard Layout** (after the house): front walk from the real door, patio off the back door, pool, then **zones = the lot minus everything built**: front yard, side yards, back yard, planting beds, edges.
4. **Street edge:** curb, grass strip with street trees, sidewalk (only where the street has one; many older lanes don't), mailbox, driveway apron.
5. **Some things are decided per street, not per house:** sidewalks, stone walls (uncommon, but whole streets have them), street-tree species, setback.
6. **Each house style has a yard style:** colonial → gravel drive and boxwood; Tudor → hedge and curved flagstone walk; clapboard → picket fence; ranch → open lawn.
7. **Back yards at v1: patio and pool.** Patio with simple furniture and a grill. Pool with a paved surround and safety fence; how common pools are is counted from Bryn Mawr aerial photos.
8. **Paved-area check:** house, drive, walks, patio and pool together stay under a share of the lot, like the township's coverage limits.
9. **Ground:** one surface per zone, each with its own material (lawn, mulch, gravel, asphalt, paving, water) and its own label.

**How v1 decides a yard** (`python/neighborhood/yards.py`, `street_edge.py`; checked by `check_yards`, `check_ground`):
- **Per street** (each road its own seed stream): sidewalk (odds rise with road class and pattern age; `sidewalk_share`), stone wall (`stone_wall_share`). The verge splits across its width into **Curb** (0.15 m, raised), **GrassStrip** (street trees down its middle) and **Sidewalk** (1.5 m along the lot line); driveways cut all three, so the curb stops at each drive.
- **Per lot, a program in layers:** the house style's yard style (`YARD_STYLES`, odds) → the street (a stone-wall street walls every lot) → the lot's shape (boundary runs under 1 m are dropped; a shared lot line is fenced once, by the lower lot id). The program is in `manifest.json` per lot.
- **Zones:** Drive, Walk, Beds (along the walls the style plants; a bed shares ≥ 0.5 m of wall), FrontLawn / SideYard / BackLawn split by the house's own parts (in front of / behind any part, or beside), and they still tile the lot exactly. A zone that encloses another is cut through the hole (meshes carry no holes).
- **On the zones:** frontage and back-yard boundaries (stone wall, low/tall hedge, picket/privacy/chain-link fence) as lines gated at the drive and walk; a mailbox on the grass strip beside the drive, measured from the real road edge. Houdini raises them (and curbs) to closed solids.
- **USD:** under `/World/Lots/Lot_N/{Ground, Dressing}` and `/World/Terrain/Verge/Road_NNN/{Curb, GrassStrip, Sidewalk}`, all in `dressing.usda`. Every ground and dressing mesh gets a `UsdPreviewSurface` per surface (`/World/Looks/Ground/*`), a semantic label (`SemanticsLabelsAPI:class`, `token[] semantics:labels:class`) and a static collider (`neighborhood/usd_looks.py`).

| v0 | v1 | v2 |
|---|---|---|
| Lot split into drive and lawn, straight drive and walk | Street edge, all zones, yard styles, walls, fences, hedges, beds, patio, pool, props, textures | Sheds, vegetable beds, play sets, richer gardens, bins out on trash day |

### 4.4 Trees, plants and the distant view
1. Trees and plants are placed **into zones**, not scattered: street trees in the grass strip, a feature tree or two in front lawns, shrubs in beds, hedges along edges, woods at the back of deep lots.
2. Free (CC0) tree and shrub models, reused through instancing. Tree cover and heights calibrated from a public 1 m tree-height map of the area.
3. **Distant view (Surroundings):** the map must never visibly end. Security cameras are 2.5-3 m up, and in a wooded suburb trees block most sightlines within 100-200 m, so the far view shows only down streets, between houses and over low ground. Three rings around the map, by distance from its edge:
   - **Mid ring (0-400 m):** flat ground in the map's own lawn material (one material, bound by path, same st density); the map's roads run on 430 m and end inside the tree line; simple houses along them; trees thickening into a solid **tree line** at 400 m.
   - **Tree line band** just behind those trees: closed and taller than any camera (13-20 m). With the ground continuous up to it, every line of sight below the horizon ends on ground, a tree or the band.
   - **Far ring (to 5 km):** ground rising into low wooded hills.
   - **Haze baked into colours** (far ground, tree line, ring houses; not the mid ring's lawn, where it was 2-8 %): far colours blend towards the sky colour with distance, so it works in any renderer (Isaac Sim's fog is unverified).
   - **Check:** for every security camera, no ray below the horizon reaches empty space, including the ray just under the horizon in every image column (a grid misses that sliver). Measured before: every camera saw past the map edge (seed 7: 282 of 282); after: none.
   - Own HDA after Environment (needs the cameras and the sky colour); own layer `surroundings.usda` (switch off for robot tests); no colliders. Cameras' far clip reaches the far ring.
   - **Cost must stay bounded as trees get real (non-negotiable, Dec 5).** The surroundings may not scale with the number or detail of tree models. v0 uses ~10,000 real instanced trees in the ring (measured: +9 s per Karma CPU frame on views looking outward, ~0 inward); with real tree models that grows. **v1, top priority:** keep real instanced trees only in the near ring (0 to ~120 m past the edge: parallax, real depth for depth cameras and LiDAR, shadows onto the map); replace the deep ring and the tree-line band with **cards**: one band textured by a projection bake of our own 3D ring of trees, its top edge alpha-cut to the canopy silhouette (also removes the "wall" look from above), baked under soft even light so it doesn't fight the sun. The band is already its own mesh, so it becomes the card. To verify: alpha cut-outs (UsdPreviewSurface opacity/opacityThreshold) in Isaac Sim; the Karma bake inside the pipeline.

| v0 | v1 | v2 |
|---|---|---|
| Cones and spheres in the right zones | Real tree and shrub models, calibrated density | Species by context, seasonal colour, wind |
| **Surroundings:** rings past the edge, real instanced trees, tree-line band, hills, baked haze | **Top priority:** cards for the deep ring and tree line (projection-baked, alpha-cut canopy), real trees only near the edge; suburb continuing in every direction; real elevation (USGS 3DEP) | Photographic or Gaussian-splat backdrop |

**v0 as built (Dec 4):** street trees (broadleaf) down the middle of each verge, ~1 per 12 m of road, skipping driveways; 0-2 yard trees per front and back lawn; **woods** in open land at least 20 m wide, behind a 5 m mown edge along roads, and in back lawns more than 25 m behind the house; **parkland** (scattered trees ~18 m apart) on open land too narrow for woods. Every trunk keeps off paving and 2 m from other trunks; crowns clear houses. Basis: `RESEARCH.md` §12.

### 4.5 Cars and people
1. **Parked cars** in driveways, and along one kerb of streets that allow it (Pennsylvania clearances: 30 ft from a stop sign, 20 ft from a crosswalk; clear of driveways, bulbs and the map edge; there are no hydrants in the scene).
2. **Moving cars** drive the road network in their lane, slow for turns and stop signs, and keep a safe gap (IDM). Real class dimensions; wheels roll (turn = distance / radius) and the front wheels steer (Ackermann). Animation is pre-computed in Python and stored in the USD as keys every 0.1 s (the stage stays at 60 time codes per second).
3. **People** walk the sidewalks and front walks: rigged characters sharing a few walk cycles. Only freely licensed characters; simple stand-ins if none fit.
4. **Optional extra for Isaac Sim users:** mark walkable surfaces and write a config for Isaac Sim's own people system. Nothing depends on it.
5. **Stretch goal (daily rhythm):** more cars and people at commute times.

| v0 | v1 | v2 |
|---|---|---|
| Static: networks built and checked; household cars parked; a few cars stopped in lane and people on the walk graph, each on a closed route | Motion: speed profiles, time samples, seamless loop, junction timetable, pulling into driveways; real car models with spinning wheels; rigged walkers | Dogs, idle poses, turn signals, daily rhythm |

**Architecture (agreed Dec 4; v0 builds the shape, later versions fill it in).** Three layers, so behaviour can change without touching networks or output (the split CARLA and SUMO use):
1. **Networks** (static, from the plan, `mobility.py`). *Lane graph:* road centrelines split at junctions; two directed lanes per segment, a quarter road width right of centre (right-hand traffic); turn connectors through junctions (no U-turns there); a turnaround loop round each cul-de-sac bulb (counter-clockwise); at each map-edge exit an *off-map turnaround*: out along the road extension, round its paved turning circle (a bulb-sized disc `exit_turnaround`, 40 m, past the edge, among the ring's full trees) and back in on the other lane, giving way where it rejoins the road (through traffic is real motion on pavement the whole time: nothing is hidden or jumps). *Parking slots:* nose-in on each driveway near the garage (more behind it if the drive is long), linked to the nearest lane. *Walk graph:* a line down the middle of each verge's sidewalk (on the grass where a street has none; the ring round each block); crossings just past each junction corner, slid along the arm clear of street trees and mailboxes; and from each house the yard's own front walk (`Yard.walk_line`, on down the drive where it ends there), starting clear of the door. Walkers keep their body radius off everything standing (§13 "Walkers clear of what stands").
2. **Agents** (`traffic.py`). Every agent lives *on* a network: a route (closed: a cycle of lane edges for cars, out-and-back for walkers) and a phase (where on the route it is at time 0). Pose (x, y, heading) is read off the route geometry. *Households* own the cars on each house lot (1-3); a share is home, parked in the lot's slots. Moving cars are household cars that aren't home, or through traffic. v1 adds the clock: distance along the route advances with a per-lane speed profile (slower on curves and before junctions; position-dependent, so cars on a lane never catch up and the whole system stays periodic). **Loop rule:** each lap time divides the loop length (`loop_seconds`) exactly (speed within ±15 % of the limit or walking pace, a longer wait at an off-map give-way line, waits at the turn for walkers), so pose(end) = pose(0) and playback wraps without a jump. **The loop is 120 s** (`loop_seconds`; any 60 s window is a clip): cars average ~5 m/s with a stop sign every ~125 m and no U-turns at junctions, so the shortest real route through a map exit takes 119–223 s and closed in-map routes ≥ 70 s; at 60 s no car fits without teleporting. **Conflicts** are solved like a timetable: shift agents' phases until no two share a junction at once, checked over one loop. Daily rhythm (stretch): household routines decide, from `hour`, who is home, away or moving.
3. **Output** (`usd_author.py`). One trajectory per agent: samples of (time, x, y, heading, state); v0 has one sample. USD: each agent is an Xform with `translate` + `rotateZ` ops (time-sampled in v1, keys every 0.1 s, heading unwrapped; matrices don't interpolate cleanly) over a reference to an abstract prototype (`class`) car or person, so real models swap in one place. `traffic.usda`: `/World/Traffic/Car_NNN` and `/World/Lots/Lot_NNNN/ParkedCars/Car_N`; `pedestrians.usda`: `/World/Pedestrians/Person_NNN`. v1 sets the scene's start and end time. Houdini cooks the plan once and the export writes the samples (no per-frame cooks; Solaris plays them back). No Houdini crowd solver.

### 4.6 Security cameras
1. **Three per home**, mounted from the house's own points: FrontDoor beside the front door, Drive at the garage corner of the front wall (on a detached garage, its front corner nearest the house), Back beside the back door.
2. Mounted 2.2–3.0 m up (0.2 m under the eaves on low houses). **Sensor preset** (v2, `camera_sensor`, `sensors.py`): a real imager and lens, numbers copied from datasheets or from an Isaac Sim library camera (its asset path recorded in the manifest as information only; nothing references NVIDIA's USD: my call, Dec 6). Default: v1's 1/2.8" 2 MP sensor with a varifocal lens set by the 110–130° Field Of View setting (output unchanged); others are fixed-lens (4 MP 1/2.7" 2.8 mm, 4K 1/1.8" 2.8 mm, Isaac's Luxonis OAK-D Pro W RGB) or **fisheye** (Isaac's Sensing SG8S AR0820 H120YA, ~115° across). A fisheye camera carries Isaac's `OmniLensDistortionOpenCvFisheyeAPI` (equidistant OpenCV fisheye, every attribute written: the schema's own k1 default is not 0); Isaac 6.0 RT 2.0 renders it to 1.7 px of the equations (probe, Dec 7). Karma and Houdini GL ignore the schema and draw the camera's focal length and aperture as a narrower pinhole stand-in. `sensors.project` / `unproject` are the one copy of each lens model: coverage, aim and the clear-lens rays use them. Pinhole presets carry no distortion (see HURDLES: Isaac's OpenCV pinhole lens diverges at wide angles, and no sourced coefficients exist for those lenses).
3. **Aimed at what each guards** (v1, Dec 6), the first the lot has:

   | Camera | Guards | Fallback |
   |---|---|---|
   | FrontDoor | Walk + porch deck | the front lawn's near half |
   | Drive | Drive, garage door to the street | (no garage or drive) a SideYard camera on the longest side wall, guarding the side yard |
   | Back | Patio | Pool + its surround, then the back lawn's near half |

   The camera looks at the guarded area's centre, pitched up only as far as it takes to keep the area's far edge in frame, and never so steeply that the bottom of the frame looks back into its wall (pitch ≤ 90° − half the vertical FOV).
   **Mount search:** if the lens isn't clear at the ideal mount, or more than 5 % of the frame is blocked within 1.5 m (`neighborhood.near_field`, 64 × 36 rays, Dec 14), the first candidate passing both is used (none: the clear one least blocked, reported by `near_misses` and the manifest's `near_blocked_pct`): lowered 0.1 m at a time down to 2.1 m (roof overhangs and lower garage or porch roofs reach below the eave line), then turned towards the wall's normal in quarters (a camera yawed far along its wall sees that wall at the edge of a 120° frame), beside the door on one side, then the other, then above the door (a door in a narrow alcove between a garage and a front gable). Seed 7: clear-lens failures 148 → 0.
4. **Checks** (`cameras.check_cameras`, on export): not inside the walls; under the eaves; looking at its target; the set lens; **clear lens**: nothing within 0.5 m across the whole field of view (the house as built: walls, roofs and eaves, porch posts and railings, garages, gutters, downspouts and trim (`house_details.built_shells`), and every facade kit item as one box per kind of part (`kit_pieces.part_bounds`, Dec 14: coach lanterns stand 0.30 m out, past the camera's 0.15 m mount); yard walls and fences, yard props). **Coverage** (reported, not enforced: `coverage_misses`, the manifest's `covered`): at least 50 % of the guarded area seen. Misses are real blind spots (a patio under its umbrella, a pool behind its own opaque 1.22 m fence, a back lawn wider than the frame), not broken scenes, so they don't block export. The guarded area is sampled on a 0.5 m grid; a sample is seen if it's inside the frustum and its sight line misses every solid (the same solids at their real heights, plus yard props: umbrella canopy, grill, furniture as their yards boxes, approved Dec 6). Rays are tested against the solids' triangles (Möller–Trumbore, numpy), so the measure is exact for the geometry we build. **Trees (v2, `crowns.py`)** are partly see-through: each seen sample is weighted by the light its sight line gets past the trees on it. A trunk (the model's bark cross-section at 0.8–1.6 m, opaque up to where the leaves start) blocks it; a crown (the leaves' outline per height band and heading) passes exp(−σ·L), with σ calibrated per library model so the volume reproduces the leaf cover measured on the real leaf mesh (`coverage_side`, `coverage_below` in library.json; rays steeper than 45° use the from-below value). The clear-lens check leaves trees out (leaves in front of a lens are see-through and move).
5. **Manifest per camera:** position, aim point, lens (focal length, sensor, horizontal FOV), what it guards and its area, coverage % and whether it reaches 50 % (`covered`), clear-lens distance, `near_blocked_pct` (the share of the frame with a solid within 1.5 m, `neighborhood.near_field`), `tree_loss_pct` (the share of the guarded area trees take away), and a `sensor` block: preset, sensor size, resolution, pixel pitch, focal length, horizontal and vertical FOV (through the lens model), projection, distortion (the lens attributes written to the USD, or none), `isaac_notes` (what the Isaac probe found for that projection), source, and `isaac_asset` where the numbers came from Isaac's library.
6. **Night mode** (Dec 8, `camera_night_mode`, NBHD Cameras "Night Mode", on by default; `night_usd.author_camera_night_mode`): the scene's exposure is a night photo's (§4.7: the meter, kept darker in low light), but a security camera auto-exposes, so after dusk each security camera's gain rises by `environment.camera_night_stops(min_lux)` = the low-light darkening it skips, up to its gain limit (0 in daylight; ~1.4 stops at 6:45 PM, ~6.4 at 9 PM, ~5.7 at midnight, seed 7). The scene stays physically lit; the camera decides brightness. Authored in `environment.usda` as an `over` per camera (an hour change still rewrites only that file): Isaac's `OmniRtxCameraExposureAPI_1` with `exposure:fStop` and `exposure:time` equal to Kit's global tonemapper and `exposure:iso` = 100 · 2^Δ, so a renderer that ignores the camera's values draws the scene's picture, never a wrong one. Other cameras (the viewport, media views) keep the scene's exposure. Isaac only (my call, Dec 8): Karma has no ISO input in Houdini 20.5's USD. **Gain limit:** each sensor preset carries its rated minimum illumination (colour, AGC on, from a shipping camera's datasheet: 0.005 lux for the 2 MP and 4 MP presets, 0.003 lux for 8 MP; `sensors.Sensor.min_lux` with its source); below it the camera meters as if it had that light. Seed 7's night ground light is 0.05–0.23 lux, 10–50× those ratings, so the limit doesn't bind: these starlight-class cameras meter the whole night to mid-grey (lit windows and pools clip), as their datasheets claim. The two Isaac library presets (OAK-D Pro W, Sensing SG8S) publish no minimum illumination: no night mode for them (they keep the scene's exposure) until one is sourced. Not modelled: a frame-averaging AE darkening for bright lamps in view, and infrared/monochrome switching. The manifest's environment block records `camera_night_stops`. **Isaac-verified (GPU session, Dec 8; `docs/checks/ISAAC_NIGHT_CHECK.md`, night mode):** the camera's `exposure:iso` is honoured per camera (seed 7, 9 PM, Lot_0001 Drive: mean 8-bit 67.2 with night mode vs 0.9 at ISO 100; a plain camera at the same spot 0.9, so no other camera changes). USD's core camera `exposure` is NOT read by Isaac (0.9). Kit's live per-camera auto exposure (`OmniRtxCameraAutoExposureAPI_1`) is registered but defaults to `omni:rtx:autoExposure:enabled = false`; untested with it on.

| v0 | v1 | v2 |
|---|---|---|
| Three cameras per home with correct position and lens | Aimed at the zones they guard; clear-lens and coverage checks, numbers in the manifest | Sensor presets, lens distortion, trees blocking views |

### 4.7 Time of day and weather
1. **Settings:** any time of day, any date, cloud cover, wetness, fog. Bryn Mawr's real latitude and longitude.
2. **Sun:** placed by a standard sun-position formula; brightness and colour follow its height and the clouds.
3. **Sky:** a physical sky model saved as an image (`assets/environment/sky.exr`, lat-long) that the scene's dome light uses. Works for any time, and stays portable. v1: Preetham's clear sky computed in numpy (`sky.py`), greyed towards the CIE overcast sky by `cloud_cover`. The image is scaled so the dome's intensity stays the sky's equivalent uniform luminance in nits. Karma's own sky can't be baked (§13).
4. **Night (v2, Dec 7; `night.py`, `night_usd.py`):** no light prims except the moon; everything else is faked with emission (the aim: "night, but cheaply… I want night time to look realistic").
   - *Sky and moon:* below the horizon the sky's light follows measured twilight illuminance (log-interpolated: 3.4 lux at civil twilight's end, 0.008 at nautical's), plus a suburb's skyglow (0.019 lux); its image blends from the sunset sky into a night sky (dark blue overhead, a warm light-pollution glow low down) through nautical twilight, and the haze takes that horizon. A full moon (fixed phase, opposite the sun) lights the scene at 0.05–0.3 lux by its height, cool in colour.
   - *Exposure:* the same incident meter, kept darker in low light as eyes and cameras are (`environment.low_light_stops`): below photopic light (a metered grey under 5 cd/m², CIE 191:2010; ~87 lux on the ground, around sunset) the exposure is darker by Ward's (1994) contrast-based display ratio. Daylight is exactly the meter; 6:45 PM reads 1.4 stops darker (dusk, not an overcast afternoon); night lands at EV 2.0–2.2 by itself. It replaced a hand-tuned EV 1.5 floor (Dec 7, night-tune).
   - *Glow:* window glass, coach-light glass and streetlight lenses share one MaterialX material whose emission is the instance's `night_color` (nits) switched by its schedule (primvars on the instance) against the time (constant primvars on `/World`, authored only by `environment.usda`). Exactly 0 by day.
   - *Who is lit:* per household (stream `night:<lot>`): 12 % dark houses; 30–60 % of the rest's windows, downstairs from dusk to ~22:45, upstairs ~20:15 to ~23:30, one window all night in 15 % of homes; 2,700–3,000 K bulbs, some 4,000 K LEDs, a few blue TVs; porch lights dusk to dawn in 55 % of homes.
   - *Streetlights:* wooden poles with a cobra head (5,000 lm, 3,000 K) near junctions and every ≤ 38/48/58 m (arterial/collector/local) on alternating sides (`plan_streetlights`, from the street network).
   - *Pools:* the illuminance of every streetlight, lit porch light and lit ground-floor window (inverse square with each fixture's spread) baked on road_wear's map frame at 0.3 m (twice its 0.15 m: pools are soft, and 0.15 m cost ~10 s of PNG encoding, +10 % generate); the ground graphs add albedo × E / π as emission, scaled by `environment.usda`. `night_pools` (NBHD Streets "Night Light Pools"), **on by default** since Isaac rendered them with no red and no measurable cost (my call, Dec 8; `docs/checks/ISAAC_NIGHT_CHECK.md`). Off: no pool maps and no emission are authored. Seed 7 at 9 PM: generate 98.2 / 106.8 s on vs 99.0 / 107.0 s off, +2.1 MB (three PNG maps).
   - *Settings:* `night_lights` (0–1, Environment) and the hour drive it; changing either rewrites only `environment.usda`.
5. **Weather:** clouds soften the light; wetness makes roads and roofs darker and shinier; fog only if Isaac Sim handles it well. v1: `cloud_cover` (0 clear … 1 overcast). Kasten–Czeplak sets the light on the ground; the sun dims, its disc widens (softer shadows) and it is gone under full overcast.
6. Presets like "dusk" or "after rain" are just saved settings. Changing the time only rewrites one small file.

| v0 | v1 | v2 |
|---|---|---|
| Sun from time and date; plain sky colour | Physical sky image, cloud cover (Dec 6: night lights, streetlights and wetness moved to v2) | Night (Dec 7: moon, twilight, faked lights and pools); wetness, fog, time-lapse, daily rhythm |

### 4.8 Ready for simulation
- Every surface carries a **semantic label** (road, sidewalk, driveway, lawn, wall, roof, window, car, person...), which gives free ground truth for training and testing camera AI.
- Simple **collision shapes** on ground, roads, houses, walls and fences.
- Realistic material values and real-world light units (done for the lights, Dec 5: sun in lux, sky in nits, exposure per renderer). Real-world sizes are checked (door height, storey height, lane width).

---

## 5. The USD output

### 5.1 Files
```
scene.usda              main file: Z-up, metres, 60 fps, default prim /World
 ├─ layout.usdc         roads and their extensions past the edge, curbs, road markings
 ├─ homes.usdc          each house's shell, plus instanceable references to the shared kit (windows, doors...)
 ├─ dressing.usdc       ground by zone (lots, verges, open space), fences, walls, hedges, props, garden plants
 ├─ vegetation.usdc     trees (one instanceable reference each)
 ├─ traffic.usdc        parked and moving cars
 ├─ pedestrians.usdc    people walking
 ├─ security.usdc       3 cameras per home
 ├─ environment.usda    sun or moon, sky, clouds, exposure inputs, night-light schedules
 └─ surroundings.usdc   past the map edge: ground to the horizon, ring trees and houses, tree line, hills, haze
manifest.json           what was generated: settings, seed, per-lot contents, cameras, counts
assets/                 kit pieces, props, plants, trees, cars, people, textures, the sky image (relative paths only)
```
Semantic labels and colliders are authored in each layer on what it owns. A single `sim` layer for them was
planned as a later consolidation and not done.
- **One file per concern** so each can be regenerated alone (e.g. a new time of day rewrites only `environment.usda`).
- **Binary for data, text for glue:** layers of meshes, points, transforms or time samples are binary `.usdc`; `scene.usda` and tiny layers (the lights) stay text so they can be read and diffed. Names live in one place, `scene.LAYERS`; the export HDA's save paths read them. Seed 7: 10.3 MB → 2.0 MB, stage open 0.16 s → 0.05 s.

### 5.2 Inside the scene
```
/World
  /Roads
  /SharedDrives                  driveways used by two flag lots (each lot owns its own branch)
  /Lots/Lot_0042                 what this lot has: {garage: none, drive: street, pool: yes, ...}
    /Ground/{FrontLawn, BackLawn, Beds, Drive?, Walk?, Patio?, Pool?}
    /House                       → house library entry, colour palette
    /Dressing/{Fence?, Wall?, Mailbox, Bins, PoolFence?, Furniture?}
    /Cameras/{FrontDoor, Drive, Back}
    /ParkedCars
  /Vegetation                    map-wide, efficient for thousands of trees
  /Traffic  /Pedestrians  /Environment
```
- **v0 (Dec 4):** `layout.usda` holds `/World/Roads/{Road_007, CulDeSac_03}`. `dressing.usda` holds each lot's ground as zone meshes, `/World/Lots/Lot_0042/Ground/{FrontLawn, BackLawn, Drive, Walk}` (a lot without a house: `Ground/Lawn`), each with `lot_id`, `zone` and `surface` primvars and a flat colour; an estate's Drive includes its stretch through open land. Lot kind, area and frontage are in `manifest.json`. `homes.usda` holds `/World/Lots/Lot_0042/House/{Walls, Roof}`: a box and hip roof per house, flat colours (Houses v0). `vegetation.usda` holds `/World/Vegetation/Trees`, one PointInstancer with prototypes `Prototypes/{Broadleaf, Conifer}` (trunk cylinder + sphere or cone crown, unit size, scaled per tree); tree counts by shape and kind are in `manifest.json` (Trees v0). Names come from `python/neighborhood/scene.py`, shared by the geometry and `manifest.json`.
- **Each lot is one branch**, but its parts come from different files. Open the scene and each lot is complete; regenerate one file and only that part changes.
- **Missing parts are simply not there** (`?` above): no empty or hidden placeholders. What each lot has is recorded on the lot and in `manifest.json`, so a tool or agent can ask "which lots have pools?" without reading geometry.
- **Instancing:** library houses, kit pieces, trees and props are stored once and reused. This is what lets the scene scale to hundreds of homes.
- USD variants are used only for cheap swaps that don't move anything (colour palettes), not for optional parts.
- Anything can still be switched off in USD without regenerating.

---

## 6. Controls

- **API:** `generate(params, seed) -> output folder`, which runs the HDA chain headless. Command line: `hython -m <package> generate --preset bryn_mawr_default --seed 42`. The same parameters appear on the HDAs in Houdini. The full parameter list is published as a JSON schema, so an AI agent can discover what it can change.
- **Required parameters:** home density, map size, road network type, vegetation density.
- **Ours:** setbacks, lot sizes, flag-lot share, longest driveway, shared driveways on/off, green blocks per map, style mix, palette mix, time, date, cloud cover, wetness, fog, traffic density, pedestrian density, camera lens range, scale preset.
- **Presets** (Dec 7): twelve saved setting files, `presets/<name>.json` = `{"description", "seed"?, "road_network"?, "settings": {field: value}}`. Each is a recognisably different place at a date and time: old Main Line estates, grand estates at dusk, a village grid, small-lot infill, postwar cul-de-sacs at dusk, a postwar family tract in summer, wooded lanes, crescents under overcast, parkland superblocks, a weekday rush, a quiet Sunday evening, and the calibrated defaults (`generate --list-presets`). Every key is checked against `LayoutParams` (an unknown name is an error naming the closest field) and every value against its range (`neighborhood.presets`). `generate --preset NAME` sets the preset on the whole chain with every other setting at its HDA default; `--seed`, `--road-network` and `--set` override it. In Houdini, NBHD Streets has a Preset menu and an Apply Preset button that do the same (seed included); neither changes an HDA default. Output: `out/<preset>_<seed>/`. Only what is built is offered: no rain, fog, night or season presets (trees have no seasonal foliage) until those exist (§4.7 v2).
- **Seeds:** one master seed, split into separate seeds per system. Changing the tree settings doesn't reshuffle the houses.
- **Everything is optional, nothing is assumed.** Each lot gets a "program": garage (none / attached / detached / carport), driveway (none / straight / horseshoe / shared / pad), front walk, frontage (wall / hedge / fence / none), patio, pool, lot (street-front / flag / vacant / wooded). Odds come in layers (defaults → road type and street → house style → lot size → Bryn Mawr calibration). Rules link them (a garage needs a driveway; a pool needs a deep enough yard).
- **Overrides:** force any option for the whole map, a street or one lot ("no garages", "every lot has a pool").

---

## 7. Working principles

1. **Breadth first.** Every system goes v0 → v1 → v2. **No system gets v2 polish until every system is at v1.** I tend to go deep on details, so this is a hard rule.
   - **v0:** right data, right USD file, right parameters, crude geometry; tests pass.
   - **v1:** the real thing; looks like Bryn Mawr.
   - **v2:** polish, in order of what shows most in the recording.
2. **The architecture is never a placeholder.** Parameters, seeds, the HDA chain and its plan/build split, the USD file structure, tests and the command line are built properly from v0.
3. **Parking lot.** New detail ideas go in `docs/IDEAS.md` and wait for v2.
4. **Rabbit-hole check.** If one detail runs about 45 minutes over, stop, say so, and decide whether to park it.
5. **Isaac Sim stays off the critical path.** I was new to it. The deliverable is plain USD built and checked on the Mac. Isaac-specific extras are optional.
6. **Flexible by default.** Every feature is optional, and tests run with all options off and all on.
7. **Grounded in prior work.** Standard methods, named in the write-up: road → block → lot → building pipeline (Vanegas), rule-based facades (CGA split grammars), placement along roads and sidewalks (NVIDIA's Structured Domain Randomization).
8. **Measure, don't guess.** Realism numbers against real Bryn Mawr; timing and memory tables for scale.

---

## 8. Build order

Breadth first: every system reaches v0, then v1, before any gets v2.

| Phase | Goal | Done when |
|---|---|---|
| **1. Skeleton** | Repo; architecture built properly: Python package, HDA chain skeleton (all stages present, wired, with parameters), demo .hip, headless command; v0 of streets, lots, house placement, houses, yard layout, time of day; all USD files wired up | Both the .hip and `generate --seed N` write the same valid layered scene with streets, lots and box houses; tests pass |
| **2. Every v0** | Remaining v0s (trees, cars, people, cameras); **first Isaac check** ("does it load and look right?"); Bryn Mawr calibration; start v1 (streets, houses) | Complete placeholder neighborhood for 3+ seeds, checked in Isaac Sim; calibrated parameter ranges |
| **3. Every v1** | v1 for every system, **Surroundings cards first** (bounded cost, §4.4); 10+ presets; scale test (~4× map, 50–100 seed sweep, timing table) | Every system at v1; 10 presets look like Bryn Mawr; scale table exists |
| **4. v2 by visibility** | v2 where it shows most; **second Isaac check** (captures); screen recording; README, write-up, hurdles log | Recording done; docs drafted |
| **5. Release** | Package the zip from a clean checkout, test it elsewhere, final read-through | Release zip built and tested |

**How it went.** Every system reached v1 and most got v2 polish (houses, yards and beds, street edge, camera
sensors, night). Isaac Sim was checked in several short sessions on a rented L4 rather than two. Twelve
presets instead of ten. Cut or parked: the OpenStreetMap real-street mode, daily rhythm, dogs, fog, wetness, rolling
terrain, and the cards for the far ring of trees (instead: real trees near the edge and each model's low-detail stand-in
further out, which keeps the cost bounded). Known limits are in `docs/WRITEUP.md` §6.


---

## 9. How we check it

- **Automated, every run:** Z-up, metres, 60 fps, default prim; same seed → identical files (two headless runs); streets connect (§4.1 checks); 3 cameras per home, none inside geometry; no absolute file paths; real-world sizes; every optional feature forced off and forced on still builds.
- **Visual:** renders from Houdini for each preset and time of day, looked at before a change is called done.
- **Isaac Sim:** short sessions on a rented cloud GPU (NVIDIA L4). Every feature not yet proven in Isaac was probed there before it was built for real (instancing and labels, MaterialX nodes, lens schemas, kinematic bodies, night emission); the last session measured frame rate, curbs and night on full scenes. Anything not checked there is written down as "checked in Houdini / usdview only".

---

## 10. Risks and cut list

**Biggest risks:** scope (nine systems); Isaac Sim surprises (materials, water, fog); messy real-world data during calibration; asset licences for cars and people.

**If behind, cut in this order:**
1. Optional Isaac extras (people-system config, capture script)
2. Dogs
3. Daily rhythm
4. OpenStreetMap real-street mode
5. Shared driveways (keep single flag lots)
6. Fog
7. Rolling terrain (stay flat)
8. Pedestrians (keep cars)
9. Moving cars (keep parked ones)

**Never cut:** correct USD, seed determinism, 10 presets, 3 cameras per home, time of day, README, write-up, recording, **bounded surroundings cost (§4.4)**.

---

## 11. Still to verify (status Dec 8)

- **Houdini.** *Done:* HDAs call the Python package in the UI and in hython, through a Houdini package file
  (`scripts/setup.sh`). *Answered differently:* the sky can't be baked from Karma, so it is computed in numpy (§13).
  *Not done:* PDG seed sweeps (sweeps run as pytest over plans instead); SideFX's OpenStreetMap importer (real-street
  mode parked).
- **Isaac Sim 6.0.** *Verified on an L4:* materials (UsdPreviewSurface and MaterialX, no failures), per-instance colour
  on instanced pieces, labels and boxes on instanceable references, the sky dome image, kinematic bodies on animated
  cars and people, the fisheye lens schema, night emission and light pools, frame rate on full scenes (`WRITEUP.md` §5).
  *Open:* whether the rigged walkers skin in Isaac (an earlier session drew them unskinned). Fog and pool water
  weren't built.
- **Open question (not blocking):** do the people loading the scenes use Houdini and want to regenerate scenes
  themselves? **Working assumption: yes.** Generating scenes needs Houdini + a licence (the headless command is
  hython); loading them needs only USD. If the answer is no, a Houdini-free assembly path (assets pre-built in
  Houdini, scenes assembled in plain Python) is the follow-up.
- **Indie files at a commercial studio:** our `.hiplc`/`.hdalc` are Houdini Indie (limited-commercial) files. SideFX
  says Indie files can't be used in a commercial pipeline and offers a one-time conversion when a studio first buys
  commercial licences; whether commercial Houdini opens them directly is unconfirmed. The USD output carries no Indie
  restriction.
- **Licences:** settled per asset in `ASSETS.md` (CC0, CC BY 4.0 with credits, MIT for the people). No Mixamo or
  Megascans content was used. Open: any condition on SideFX Labs tree geometry made under Indie (none found).
- **Bryn Mawr details:** street and lot numbers are compared with the real town (`scripts/analysis/compare_bryn_mawr.py`);
  styles came from reference photos. Not checked: local pool-fence rules.

---

## 12. Glossary

| Term | Meaning |
|---|---|
| **USD** | Universal Scene Description, Pixar's open 3D scene format; what Isaac Sim loads |
| **Layer / sublayer** | A USD file stacked into the main scene; ours are split by concern |
| **Prim** | One object in the USD scene tree (a lot, a house, a camera) |
| **Reference** | A USD pointer to another file; each house points into the library |
| **Instancing** | Storing a model once and reusing it many times; how scenes scale |
| **Variant** | A switchable alternative inside a USD prim; we use them for colour palettes |
| **UsdPreviewSurface** | The standard, portable USD material |
| **Houdini / hython** | Procedural 3D software / its command-line Python, so the build runs without the UI |
| **HDA** | Houdini Digital Asset: a reusable node with its own parameter interface |
| **PDG** | Houdini's task system, used here to generate many seeds in parallel |
| **Isaac Sim** | NVIDIA's robotics simulator; needs an NVIDIA GPU, hence the rented cloud machine |
| **Seed** | A number that fixes all random choices; same seed, same scene |
| **Arterial / collector / local** | Busy edge road / main roads through the neighborhood / quiet streets with houses |
| **Superblock** | A large area bounded by main roads; each gets one street pattern |
| **Flag lot** | A lot behind the street-front lots, joined to the street only by a long driveway strip (the "pole") |
| **Access path** | The driveway route from a lot to the street; every lot has one |
| **Setback** | Distance from the street to the front of the house |
| **Massing** | The rough boxes that make up a house before details |
| **Split grammar** | Rules that split a wall into floors, bays and openings |
| **Zone** | A part of a lot with one use: front lawn, drive, bed, patio, pool... |
| **Semantic label** | A class name on each surface, used as ground truth for AI training |
| **v0 / v1 / v2** | Placeholder / real / polished quality levels |
| **CC0** | Public-domain licence: free to use and redistribute |

---

## 13. Decision log (what we chose instead, and why)

| Decision | Chosen | Rejected and why |
|---|---|---|
| Where the logic lives | Tested Python, wrapped in one HDA per stage (live viewport + parameters); same chain runs headless | Python only with Houdini as a hidden builder (no viewport, little Houdini on show); native Houdini networks for all logic (hard to test, biggest time risk) |
| Tool | Houdini 20.5 Indie | Apprentice/Education (write `.usdnc`, unreadable outside Houdini); Unreal (visuals don't carry into Isaac Sim, heavy on the Mac) |
| Isaac Sim dependence | Plain USD core, Isaac extras optional | Building on Isaac's people system and capture tools (steep learning curve, off the Mac) |
| Street network | Superblocks + five patterns + green blocks, real-street mode | WFC tiles and warped grids (see §4.1) |
| Road geometry | 2D merge in Python, Houdini adds height | Ready-made road tool; per-road sweeps with hand-built intersections (rabbit hole) |
| Lots | Street-front strips + flag lots behind them, optionally sharing a driveway; every lot stores its access path | Street-front only with empty block interiors (real Bryn Mawr fills them with long-driveway lots) |
| Green blocks | Woods or park only | Campuses with college buildings (needs non-house buildings; parked in `IDEAS.md`) |
| Houses | Boxes + roof per box + wall rules + kit | Ready-made building tool; whole-footprint roofs; downloaded whole-house models |
| House variety (Dec 5) | Each house generated for its lot from a shared instanced kit; unique shells are cheap, kit and materials are shared; neighbours never identical | A fixed library of premade houses per style (identical neighbours; Placement would have to fit lots to library sizes) |
| Garages (Dec 5) | Attached and detached in v1; Placement routes the drive to either | Attached only (older Bryn Mawr houses often have a detached garage at the back) |
| Asset sources (Dec 5) | High fidelity first: free public kit pieces and PBR textures where good ones exist, licence checked per piece; model only what's missing | Building every kit piece in Houdini (slower, lower fidelity) |
| Houses → Yard Layout hand-off (Dec 5) | Doors with landings, parts, garage as its own item, `built()` and `house_walls()`, all in `houses.py`; landed first, filled from the v0 box, so Yard Layout v1 could start in parallel | Yards reading house geometry (couples it to Houdini); waiting for v1 houses (serialises the two workstreams) |
| House roofs (Dec 5, v1) | Python builds everything above the eaves as closed shells (roof slabs with overhang and fascia, gable-end prisms, porch posts; `house_geometry.py`, tested per roof kind and angle); Houdini extrudes each part's walls | The v0 double-extrude hip trick (can't make gables); node tricks per roof kind (untestable, fragile at odd angles) |
| House solid check (Dec 5, v1) | A house is a set of closed shells: every edge matched by as many running the other way, positive volume; Python tests each shell on its own | One closed surface per house (impossible once boxes overlap and roofs overhang); Booleans to merge the boxes (slow, fragile) |
| Detached garages (Dec 5, v1) | Placement draws attached/detached from its own seed stream (odds by style); detached = garage 3 m behind the house, drive straight down the side yard; falls back to attached when it doesn't fit; estates attached | Detached as a Houses-only choice (the drive must be routed before the house exists); one shared random stream (would reshuffle every other lot) |
| Zones around enclosed buildings (Dec 5) | A zone piece with a hole (a detached garage inside the back lawn) is cut into hole-free pieces with a line through the hole | Zones with holes (every consumer and the USD meshes assume none) |
| House facades (Dec 5, v1) | Python places every window, shutter and door as a kit item (piece, position, facing) by per-style bay rules (`house_facades.py`); nbhd::houses copies one prototype per piece onto them as packed instances on a second output (6 prototypes, ~2,700 instances per layout); windows sit on the wall, no holes cut | A model per house; boolean openings (slow and fragile at hundreds of houses) |
| House kit in USD (Dec 5, v1) | Python LOP `house_kit` in the export authors each window/shutter/door as an instanceable reference (translate + rotateZ) to a class prim per piece at /World/Lots/_HouseKit (6 USD prototypes for ~2,700 items); nbhd::houses' packed kit is the viewport preview | SOP Import as a point instancer (one global instancer, no per-house prims) or native instances (prototypes land inside the first house; transforms came out identity) |
| Yards | Zones first, yard style per house style | Scattering props with masks (reads as random) |
| Optional parts in USD | Not authored when absent; contents recorded on the lot | Variant sets (every lot would carry every option) |
| Sky | Houdini physical sky baked to an image | Writing our own sky model; Omniverse's dynamic sky (not portable) |
| Aerial imagery | Calibration and side-by-side reference only | Exact replica of real blocks; aerial photo as ground texture (blurry, baked shadows) |
| Who regenerates scenes | Assume whoever regenerates scenes has Houdini: generation runs in Houdini (UI or hython) | Houdini-free assembly now (more work; kept as the follow-up for teams without Houdini) |
| Y-up → Z-up | Rotate once inside the USD Export HDA; Houdini stays Y-up, `/World` has no transform | A rotation on `/World` (every consumer must compose it); Z-up throughout Houdini (awkward viewport) |
| USD writing | Solaris SOP Import → Configure Layer (flatten, save path, stage metadata) → USD ROP, in the export HDA | Writing layers with pxr from Python (bypasses Houdini's USD conversion and the HDA chain) |
| Lots without room for a house | Merge into the neighbour sharing the most edge, else leave as open land; same fit test as House Placement | Keep them as empty lots (19% empty; Bryn Mawr ~6%); mid-block splitting now (parked, more work) |
| Cul-de-sac lots | Pie slices around each turnaround, cut before street-front strips | Strips only (median 2 lots per turnaround; Bryn Mawr 4) |
| Export settings | Read from the furthest connected chain stage (House Placement adds its own) | From Lots only (House Placement settings would miss the manifest) |
| Houses v0 roof | Hip roof: a second PolyExtrude of the top face, inset by exactly half the short side | Gable (needs gable-end walls: v1 with the wall rules); a roof computed over the footprint (rejected in §4.2) |
| One file per concern in Solaris | Each layer is its own import → Configure Layer chain, joined by a Merge LOP (Separate Layers) | Start New Layer + flatten in one chain (Flatten Input flattens every layer in the stack, so layout and homes would merge) |
| Estate sites | Streets chooses sites so whole lots fit, spaced, drives clear; best of several arrangements per block | Random drive ends with lots cut first come, first served (61% of estates jammed together) |
| Seeds per block | Each block's pattern draws from its own stream (`block:{id}`) | One stream for all blocks (a change in one block reshuffled the rest) |
| Yard zones in v0 | Python computes the finished zone outlines (they must tile the lot exactly and later stages read them); the Yard Layout HDA writes them as flat meshes | Cutting lawns with Boolean/Clip SOPs (the tiling would live outside the tested code; native nodes take over in v1 for fences, hedges, pavers, UVs) |
| Lot ground in USD | `dressing.usda` holds `/World/Lots/Lot_N/Ground/{FrontLawn, BackLawn, Drive, Walk}` (or `Lawn`); `layout.usda` stops writing a single Ground mesh | Keep the whole-lot Ground and lay zones on top (two coplanar surfaces z-fight) |
| Front walk | Straight from the front door to the nearest reachable point of the street lot line in front; joins the drive if it crosses it; estates walk to their drive | Straight ahead from the door (missed the street on pie lots, through lots and slanted lot lines) |
| Sun position | NOAA's general solar-position formulas in plain Python, local clock time via America/New_York (daylight saving) | A solar library dependency; Houdini's sun tools (would put the decision outside the tested code) |
| Environment in USD | The Environment HDA outputs settings only (detail attributes); the export's Dome and Distant Light LOPs read them by expression; a Switch drops the sun below the horizon | Writing the lights from Python (bypasses Solaris); a zero-intensity sun at night (an empty part) |
| Export settings source | The connected stage with the most stages upstream (ancestry), not the last input | Last input (breaks once inputs aren't in chain order) |
| Security cameras v0 | Python places three per house (FrontDoor beside the door, Drive at the garage corner aiming down the driveway, Back mid rear wall) and builds each look-at transform; a Python LOP in the export authors the UsdGeom.Camera prims via `usd_author.author_camera` | One Camera LOP per camera (can't scale to N); Houdini camera objects (outside the USD path) |
| Camera lens units | Focal length and aperture in millimetres (1/2.8" sensor 5.6 × 3.15 mm), the Houdini/Omniverse convention; FOV depends only on the ratio | Tenths of a scene unit (spec wording; not what Isaac's defaults use). Unverified in Isaac |
| Land no road or lot owns | Partition: Terrain/Verge/Road_NNN and Terrain/OpenSpace/{Block_NNN, Margin}, computed last as map minus everything else, in dressing.usda; checked for full coverage | A catch-all ground plane under everything (overlaps every surface: z-fighting, ambiguous labels) |
| Driveway apron | The drive's whole centreline swept from the road surface, across the verge; never onto a neighbour's lot | Stopping at the lot line (unrealistic gap) |
| Open space vegetation | Woods where open land is wide (≥ 20 m) and back from the road (5 m mown edge), parkland on thin strips, woods at the back of deep lots; street trees broadleaf only (RESEARCH §12) | Uniform woods fill (reads as a forest plantation, wall of trees at every curb) |
| Tree USD | One PointInstancer authored by `usd_author.author_trees` from a Python LOP, prototypes under the instancer | Instancer LOP (leaves hidden prototype-source prims in the scene); one prim per tree (doesn't scale) |
| Cars and people architecture | Networks → agents (route + phase) → trajectories → USD translate/rotateZ over referenced prototypes; v0 static, v1 adds the clock | Agents placed by x/y only (nothing to move along); per-frame cooking or the crowd solver (slow, hard to keep deterministic); matrices (bad interpolation) |
| Looping traffic | Periodic by construction: closed routes, lap times dividing the loop, position-based speed profiles, phase-shift timetable at junctions | Car-following (IDM): interactions drift and never repeat, so the loop would jump |
| Parked cars | Owned by households (1-3 cars per house), a share at home | A flat share of driveways (loses whose car it is; blocks the daily rhythm) |
| Distant view | Rings past the edge (mid ring with roads, houses and trees; a closed tree-line band; far hills), haze baked into colours, checked per camera | A skybox or photo backdrop (breaks under Isaac's moving cameras and lighting; kept for v2), relying on fog (Isaac support unverified), a bigger map (cost grows with area and still ends) |
| Far trees | Cards for the deep ring and tree line (v1, top priority): a projection-baked, alpha-cut band; real instanced trees only within ~120 m of the edge | Real trees all the way out (cost grows with tree detail: non-negotiable no); cards everywhere (flat to depth sensors and parallax near the edge); generic tree sprites (still one card per tree) |
| Street edge | Curb, grass strip and sidewalk cut from the verge in Yard Layout's ground pass, decided per street (my call, Dec 5) | In Streets v1 (§4.1 table): the verge is already Ground's, and sidewalks are a per-street yard decision |
| Semantic labels | `SemanticsLabelsAPI:class` applied by name, `token[] semantics:labels:class` (NVIDIA SimReady guide; Isaac Sim 6.0 reads it natively, unverified here); label from the mesh's zone and surface | The legacy `SemanticsAPI` (deprecated in Isaac Sim 5); a separate label primvar (a second source of truth beside zone and surface) |
| Hedges | Built as yard dressing in `dressing.usda` with walls and fences (they are lot boundaries, built from the same lines) | In `vegetation.usda` (§5.1): needs a second export path for one boundary kind; revisit if hedges get real foliage |
| Front, side and back yards | Split by the house's own parts (ahead of / behind any part) | Placement's rectangle (mislabels the strip in front of a set-back wing as back yard) |
| Light units and exposure | Real-world units (sun normalize on, lux; sky in nits); exposure from one incident-meter EV, set where each renderer reads it (Isaac: render settings in scene.usda; Karma: camera exposure in pr_media; Houdini viewport: preview-only light exposure) | "White = 1" levels with the sun's disc radiance (Isaac read it 15,000× too bright and the sky 1,000× too dim); one exposure on the cameras (Karma and Isaac's physical camera read it differently) |
| House finishes (step 6) | CC0 texture per surface (stone, clapboard, stucco, slate, shingle), one material per (texture, palette colour) with the colour as a constant `UsdUVTexture` scale = target ÷ texture mean; world-scale `st` per face; GeomSubsets per `house_surface` (wall / trim / roof); picks via `variety.py`, neighbours within 30 m rarely match | A tint primvar on each house (Isaac only reads a float4 primvar into `scale`, and a palette needs few materials anyway); one material per house (thousands of materials); UVs from Houdini (texture size would vary with each wall's length) |
| Agent motion keys | 10 Hz translate + rotateZ (+ wheel steer and spin) on a 60 tcps stage | 60 fps (6× the data; motion this smooth interpolates to under a centimetre); matrices (don't interpolate cleanly) |
| Car following | Each car's periodic speed profile is fixed (IDM free road, curve limit √(a_lat/κ), braking envelope, stop-sign dwell); phases are searched so no car enters another's s0 + vT zone at any key | Simulating IDM car-following in time (cars bunch up and the loop no longer closes) |
| Through traffic at the map edge | Out along the road extension, round a paved bulb-sized turning circle `exit_turnaround` past the edge (Dec 7: was 2 m), back in on the other lane; a give-way line where it rejoins (a longer wait there, ≤ 12 s, absorbs the loop's slack when the speed band can't) | Portals: hidden cars teleporting between edges (Isaac's 3D box annotator boxes invisible prims, so hidden cars pollute ground truth; and their colliders still exist); driving out beyond every camera (cameras see 6.5 km; users bring their own); closed in-map loops only (0 of 10 cars fit the loop on 16 of 18 seed/network runs) |
| Turn landing (Dec 6) | A turn may end up to its lane's slack towards the road centre and settle back onto the lane line along an S of 2 × the turning radius; each radius tries the lane line first, then landings in 0.25 m steps, then the next wider radius | Ending every turn on the lane line (left turns into a lane beside a far-side parking strip needed 11–18 m arcs, and older 11 none); landing into the oncoming lane |
| Unfittable turns are dropped (Dec 7) | A turn no (radius, landing) can fit on the pavement is left out of the lane graph with its reason (`Mobility.dropped_turns`, manifest `traffic.dropped_turns`); cars route another way and the lane graph must stay strongly connected. Seeds 0–99 are swept on demand (`--sweep`), required before merging street, lot or mobility geometry | Raising (5 of 100 mainline seeds failed to generate); landing past the centreline into the oncoming lane (parked in IDEAS) |
| Walker paths | Keep right 0.4 m where walkers may meet (sidewalks, crossings), down the middle of a private front walk, blended over 2 m between; a round-joined offset smoothed over ±0.5 m; semicircle turnarounds; timing planned on the walk line and mapped onto the walked line | Mitred offsets (fold back at hairpins: walkers faced backwards for a frame); pivoting at corners |
| Physics on agents | Colliders in the prototypes (always); kinematic RigidBodyAPI + MassAPI on each car and person root behind `agent_physics` (pending the Isaac probe of kinematic bodies on time-sampled transforms) | Dynamic bodies (parked cars would settle and drift); no physics (brief asks for colliders and mass) |
| Car blockouts | One class prim per car class (body + cabin + wheel); per-car paint as a constant displayColor primvar on the instance root (the Isaac-verified path) | One shared 4.7 × 1.9 m box (wrong sizes for SUVs and pickups) |
| Driveway parking spaces | Standard 18 ft (5.49 m) stalls from the garage door out; the space nearest the street grows into any room left on the drive, up to the longest car class; each car's class is picked among those that fit its space | One 4.7 m space size (only hatchbacks and compact SUVs fit, so the car-mix weights did nothing on driveways) |
| Loop length | 120 s (my call, Dec 5): the shortest real route through a map exit takes 119–223 s (seed 3 and 7, all networks), closed in-map routes ≥ 70 s; at 120 s seed 7 places 10/10 cars, all through an exit, 0 traffic problems. Any 60 s window is a clip | 60 s (no real route fits: portals only worked by teleporting); dropping the seamless loop (open 60 s routes; the clip stops wrapping, ~3 h rework) |
| Cars while off the map (superseded) | Was: hidden and parked 100 m underground between portals. Replaced by off-map turnarounds after the Isaac session-3 probe found the box annotator still boxes invisible cars | — |
| Junction corners (Streets v1) | Curb returns by road class (local 6 m, collector 9, arterial 12; the smaller road's applies), built once in `streets.junctions` and added to `lots.road_surface`, so the verge, yards, trees and traffic follow them | Rounding in Houdini only (ground and verge bands would not follow it); one global radius |
| Road markings (Streets v1) | Arterial and collectors only (my call, Dec 5): double yellow centre, white edge lines on the arterial; flat strips 5 mm up through `dress_ground` (paint surfaces, label road_marking, no collider) | Markings on local streets (Bryn Mawr's local streets have none); decals (renderer-specific) |
| Road material (Streets v1) | One owner for the whole pavement, so one asphalt pick and no seams at joints; the shared MaterialX ground builder | A different asphalt per road (seams at every joint) |
| Realism numbers (Streets v1) | `realism.py`, one definition for the manifest's `realism` block and `compare_bryn_mawr.py`; real figures recorded in `BRYN_MAWR` | A separate measure in the script (drifted from the manifest) |
| Flag lots (Streets v1) | Estate-like lots cut from block interiors deeper than any street-front lot reaches; each owns a 6 m pole (the drive) on the shortest clear line to a road; one `Lot.private_drive` property for estates and flags downstream | A second mechanism beside estates; poles as separate land owned by no lot (an orphan strip every system must special-case) |
| Flag lots own their drive (Dec 6) | Lots and Placement route a private drive with one function (`lots.flag_house`). Lots accepts a flag part only if the smallest house's drive stays on the lot, the road reserve and land no lot owns yet, and the lot takes that land; Placement tries that same spot last. Every flag lot gets a house | Lots checking only that the house fits (6 of 131 flag lots lost their house to a neighbour cut later); a housed-share floor in the test |
| Layer file format | Binary `.usdc` for heavy layers, text `.usda` for `scene.usda` and `environment.usda` (seed 7: layers 10.3 → 2.0 MB, `Usd.Stage.Open` 0.16 → 0.05 s, serialization 204 → 129 ms) | All text (diffable, but 5× larger and slower to open as the scene grows); `.usd` (format hidden by the name); `.usdnc` (Houdini's non-commercial format; ruled out by the output rules) |
| When the plan checks run | On export only: `export.write` runs every stage's checks (`plan_checks.check_plan`) and writes nothing if one fails, so the Write USD button and headless `generate` both refuse a bad scene; interactive cooks skip them (seed 7 Python SOP cooks 3.3 → 1.2 s) | In every SOP cook (each preview paid ~2.4 s for checks); a per-HDA toggle (one more knob to forget) |
| Road bends (Streets v1 fix) | Every centreline corner becomes a circular curve of at least the class's design radius from the Florida Greenbook (Table 16-3), done in `streets.plan_streets` so road surfaces, curb returns, markings and traffic follow; locals use the 15 mph row (15.2 m) | The 20 mph row for locals (27.1 m): it can't fit inside hairpin crescents (arms ~45 m apart) and cut their ends off by up to 49 m; 15.2 m moves no road over 6.5 m, with the same realism numbers. Smoothing in the traffic code only (cars and roads would disagree) |
| Sky image (Time of day v1, Dec 6) | Preetham 1999 clear sky + CIE overcast blend, computed in numpy (`sky.py`) and written as a lat-long half-float EXR by our own small writer (`exr.py`): same bytes headless and in Houdini, no imaging library needed. The image is scaled so it lights the ground like a white dome of 1; the dome's intensity stays nits, and π × intensity is the sky's lux. Clouds: Kasten–Czeplak 1980, with the diffuse share anchored to the clear model's own, so cloud 0 is exactly the clear sky | Baking Karma's sky (Karma Sky Dome Light / Physical Sky): Houdini 20.5 evaluates its Hosek–Wilkie sky inside the render and has no bake; the only route is a Karma lat-long render of the dome on every export (a renderer in the export path). Hosek–Wilkie in numpy: better at a low sun, but needs its coefficient tables; v2 if dusk looks weak |
| Junction spacing (Dec 6) | Junctions along a road ≥ 45.7 m (150 ft) apart or coincident, from Lower Merion's SALDO (Draft 1.0, Oct 2021) §4.9.M(11)(c): under half that, opposite entries merge into a four-way; otherwise the entry slides to 45.7 m, or merges where it has no room. Moved entries leave the road square for 50 ft (§4.9.M(4)). A cul-de-sac turnaround counts as a junction (the ordinance's own cul-de-sac rule, §4.9.N(5)(c), 250 ft from the last junction, would strip most branches off short cul-de-sacs) | Leaving offset T's 11 m apart (each quadrant placed its entries blind to the one across the road); v1-agents' 125 ft (unsourced) |
| Tree stand-ins by USD purpose (Dec 6) | Each library model carries its own ~820-triangle stand-in: `/Tree/Render` (purpose render: bark and leaves) and `/Tree/Proxy` (purpose proxy) referencing `/Lowpoly`, a purpose-neutral second root prim with the crown hull and trunk. Houdini GL draws proxy by default (OpenGL ROP measured: proxy on, render off); Karma and Isaac draw render. The deep surroundings ring references `/Lowpoly` directly, so it still renders. The library build makes the stand-in (`--proxies` rebuilds stand-ins alone); `check_library` fails a stand-in built from another tree (sha256 of the tree's points), a lost purpose, or a box more than 0.6 m off | Separate proxy files keyed to a library hash (a circular key once the library references them); the deep ring referencing `/Tree/Proxy` (purpose proxy: Karma and Isaac would draw nothing); hiding trees in the viewport (no trees to judge layout by) |
| Ring streets for the continuation blocks (Dec 6) | `streets.plan_ring_streets(net, params, reach)`: a separate network for the ring past the map edge. Continuations of every map road ending on the edge (same class and width, the exact end point and tangent, then one bend out square), a closed collector loop ≤ 150 m out (sides jittered and bowed so rings don't read as rows), radial collectors in the outer band, back-lot lines next to the map (no new road may meet the map edge), corner diagonals; blocks ≤ 300 m long, patterns by the map's rules on `ring_streets/…` streams. A pattern is only used where its junctions measure ≥ 45.7 m apart in that block (ring blocks are smaller than the map's); else another is drawn, or the block is `frontage` (lots along its frame roads only). Road and block ids are list positions, like the map's | Ids from 1000 (lots and placement index roads by position); a perimeter road hugging the map edge (a road along the boundary with lots backing onto the map's); one loop at reach/2 (left the band next to the map empty, surroundings spike); concentric loops alone (read as rows from the oblique, spike) |
| Camera aim and coverage (Cameras v1, Dec 6) | Each camera aims at the centre of the zone it guards (walk + porch, drive, patio / pool / near back lawn), pitched up only enough to keep the zone's far edge in frame. Coverage = share of the zone's 0.5 m samples inside the frustum with a clear sight line, rays against the triangles of the walls, roofs, posts, fences and yard props we build (props added Dec 6: the renders showed a patio umbrella hiding a patio counted 97 % seen). A mount search (lower, turn towards the wall's normal, the door's other side, above the door) keeps every lens clear. Coverage under 50 % is reported (manifest `covered`), not enforced: on 60 plans 9.5 % of cameras miss it (at most 14.4 % of a plan; 0.7 % before props counted): 34 % of Back cameras over a patio (the umbrella sits where they aim), 22 % of pools behind their own fence, 4 % of wide back lawns, ≤ 0.6 % of anything else | A fixed aim 6–8 m out (v0: ignores where the walk or patio is); 2D shadow polygons (can't see over a fence or under an eave); counting trees (crowns are see-through at v1 detail: v2) |
| Style mix (house settings, Dec 6) | Four relative weights, `style_weight_<style>` (0–10, default 1), on House Placement. Equal weights make the old uniform draw, so the default reproduces every earlier layout; otherwise one weighted draw from the same per-lot stream | One tuple setting (no per-style range or help, one HDA field for four numbers); shares that must sum to 1 (every preset would have to re-balance them) |
| House tone (house settings, Dec 6) | `house_tone` (−1 dark … 1 light, default 0) on Houses biases each style's wall and roof finish weights by `TONE_RATIO ** (tone × z)`, z = the finish's luminance within its style's own range, so ±1 makes the lightest finish 4× likelier than the darkest in every style. At 0 every factor is exactly 1 | Weights per wall-finish family (the family is fixed by the style, so they'd repeat the style mix); an absolute-luminance bias (stone and roof shades differ by ~0.02 against paint's ~0.4, so only paint would move); paint warmth (I chose light↔dark) |
| Flag-lot share (house settings, Dec 6) | `flag_lot_share` (0–1, default 1) on Lots keeps each candidate flag part with that probability, from its own stream, drawn only below 1. A dropped part stays open interior, as parts without room for a pole already do | Changing FLAG_TARGET_AREA (changes flag-lot size, not how many interiors become lots); lot_depth_max alone (an indirect lever that also changes every street-front lot) |
| Camera sensor presets (Cameras v2, Dec 6) | Presets copy published numbers (imager datasheet pixel count × pitch, lens focal length; or an Isaac Sim library camera's focal length, aperture and resolution) into `sensors.py`; the manifest records the source and, for Isaac-derived presets, the asset path as information only. Default keeps v1's varifocal 1/2.8" camera, so seeds keep their output | Referencing Isaac's camera USDs (my call, Dec 6: copy the numbers): their licence forbids redistribution and leaves URL references unclear, a URL breaks the relative-paths rule and needs internet to open, and each brings a camera-body mesh under ~900 cameras; generic "wide lens" FOV only (no real imager behind it) |
| Trees in camera coverage (Cameras v2, Dec 6) | Each library model's crown as a radius per height band and heading (99th percentile of its leaf points' distance from the trunk axis, 16 × 16 cells), σ per model solved so mean(1 − exp(−σ·L)) over the leaves' silhouette equals the leaf cover measured on the real mesh (library.json, side and from below); trunk = the bark's cross-section, opaque to the crown base. Instances scale σ by 1/scale (bigger leaves, same count). Coverage = mean transmittance over seen samples; `tree_loss` reported per camera | A σ per species guessed from leaf-area-index tables (not our models); rays against the real leaf triangles (~170k per tree: far too slow per camera); spheres and cones (crowns aren't centred on their trunk: Oak v0's stem stands ~3.5 m off its crown's centre); a single trunk cylinder (library Oak v0 forks below 1 m) |
| Camera lens distortion (Cameras v2 P2, Dec 7) | Fisheye presets as OpenCV fisheye (equidistant + k1..k4) through Isaac's `OmniLensDistortionOpenCvFisheyeAPI`, authored in the file with every attribute explicit; our coverage uses the same equations (`sensors.project`). Isaac's own SG8S fisheye asset copied as its focal length, aperture and principal point, equidistant part only. Probe (Isaac 6.0, RT 2.0): fisheye 1.7 px median / 2.5 px p95 to the equations, +0.7 % frame time | Isaac's deprecated ftheta attributes (what its own assets use: polynomial convention undocumented); OpenCV pinhole barrel on the 2.8 mm presets (renders, but 33 px off the equations at 59°, and no sourced coefficients); the LUT model (broken in 6.0 per the docs) |
| Car routes sized by drive time (Dec 7) | `_car_route` grows a route by estimated lap time (motion's physics edge by edge, two coefficients fitted to real laps: 94 % within 5 %) and stops where time so far plus the quickest way back can divide the loop (speed band or stop waits); `fit_profile` stays the judge and loops it turns down aren't rebuilt | Counting exit legs toward a distance target (they were counted; the error was time per metre); retrying shorter after a failed fit (keeps building tracks to throw away); a larger speed band or longer waits (changes how cars drive to hide a sizing error) |
| Turns join curved lanes on their curve (Dec 7) | A lane keeps its line before the turns' pull-back trims (`Edge.base`); a turn into or out of a lane trimmed on a curve joins that line where its arc fits and follows it to the trimmed end. Every plan's turns move a little (median 0.12 m on 30 plans), overhang unchanged; postwar 52 builds | Use the join only when the plain turn can't fit (touches only 52, but a fallback special case that keeps the chords elsewhere); a wider radius alone (52's chord overhangs the kerb at every radius) |
| Walkers clear of what stands (Dec 6) | Mobility takes yards and trees: front walks follow the yard's own walk (`Yard.walk_line`; down the drive where it ends there), starting `WALK_CLEAR` = 0.7 m from the house walls; the verge walk line is the sidewalk's centre; crossings slide along their arm (0.25 m steps, to mid-piece) clear of street trees and mailboxes. Every walker keeps its 0.3 m body radius from house walls, garages, yard boundaries and props, and trunks (`check_traffic`) | A straight ray from the door (mobility's own) crossed walls with no opening and yard trunks; walking areas computed by subtracting obstacles from a polygon (more general, but a new graph builder; the yard walks, sidewalks and crossings are the only places walkers go) |
| Road extensions and their turnaround (Dec 7) | The map's roads running on past the edge are pavement: authored with the map's roads in the layout layer (`/World/Roads/Extensions`, in `road_looks` before `dress_ground`), so they take the map roads' asphalt look, tint and texture offset (one owner) and carry the marked roads' painted lines up to the turning circle. The turning circle sits `exit_turnaround` (NBHD Streets, default 40 m) along the road, on the `StreetNetwork` so the pavement, mobility's off-map lanes and the surroundings read one value; a disc out of the road's reach fails the checks, one reaching past the full ring trees (`surroundings_near`, now 400 m: the whole ring to the tree line) is a printed warning. Why: renders of the east exit (Dec 6) showed a flat grey disc 2 m past the edge in every exit-road view and a hard seam where the textured road met the Matte extension Why 40 m: each car's lap must divide `loop_seconds` within ±15 % speed, and an exit adds twice its length to every route through it. Sweep of the 30 mobility test plans (driving cars placed, of 10): 20 and 40 m all 30; 60 and 80 m 5 short; 100 m 6 short (postwar-8 and -9: none). An uncapped wait at the turnaround (unobserved slack) didn't help: the routes at 100 m are longer than the loop, not in its fitting gap | Styling the extensions in the surroundings layer (the variety assignment that picks the roads' look sees every road mesh on its stage: duplicating it there could drift); tying the turnaround to `surroundings_near` (set on NBHD Surroundings, downstream of the streets and mobility that also need it); a fixed 160 m constant; 100–160 m (cars dropped, above); an uncapped off-map wait (doesn't fix laps longer than the loop) |
| House details (v2 houses PR 1, Dec 7) | Chimneys, the Tudor's stone ground floor and its half-timber are closed opaque shells in each house's Walls mesh (house_details.py), tagged `stone` / `trim` so the export binds the house's finishes; the stone base is a 4 cm veneer cut around every opening; chimneys stand inside the walls (footprints unchanged). Coach lights are procedural kit pieces (black boxes, opaque glass, ~150 tris). Door and shutter paints are a constant displayColor on each kit instance root that the prototype's painted parts inherit | Splitting the extruded walls per storey for the stone (needs an HDA change for a material swap the veneer gives with real depth); decals or alpha for timbers (Isaac rule: no cut-outs); the downloaded lantern and sconce (a carry lantern and an industrial cage, ~4.6k faces each, a Blender MaterialX graph Karma rejects and that hung a render, ~80 s Isaac compile each); exterior chimneys (would change the footprint Yard Layout reads) |
| House trim (v2 houses PR 2, Dec 7) | The roof slab's own faces carry the trim: its top faces are roof and its soffit and edge faces are trim (per-face surface in house_shells), so fascia and rakes cost no new geometry. Gutters are boxes under every eave edge, with a downspout at the first end clear of other roofs, stopping 0.15 m above the ground (the ground is Yard Layout's). Porch columns are octagonal shafts on the old square posts' plinths, and railings stop 0.75 m each side of the walk. Garage doors take muted paints, never brighter than the trim | A swept gutter profile (curved, more faces, the same read at street distance); the downloaded gutter model (8k faces); separate fascia boards over the slab edge (doubled faces that z-fight) |
| Dormers (v2 houses PR 3, Dec 7) | Gable dormers on colonials' front slopes: a cheek box standing on the roof, its face 0.7 m in from the front wall, reaching back into the roof until its ridge is under the main roof; a gable roof (45°, else 40° or 35° on shallow roofs) and a small kit window. How many a house wants (0–3) is drawn from its own stream; how many fit is geometry (roof ends clear for chimney and rakes; spacing 2.5–3.2 m about the door). 7–8 m deep houses with 33° roofs get none: no dormer fits under the ridge | Cutting the main roof for each dormer (a boolean per dormer; shells meeting inside the attic look the same and stay closed); shed dormers (later); dormers wherever a roof is big enough (Tudors and ranches don't have them on the Main Line) |
| Road grade (v2 road, Dec 7) | One source of truth, `grade.py`: the road sits `ROAD_Z` = −0.15 m (a curb) below the verge and rises over the last 10 m to the ring roads at the map edge; drive aprons slope from a 4 cm depressed curb, curb ramps run flush from the road to the sidewalk, curbless lanes get a 0.6 m grass shoulder. Heights are applied once, when Houdini authors the points (`surface_z`, `road_z`); the plan, mobility and traffic stay 2D | Raising the verge instead (every lot, house and prop would move); heights per consumer (each would drift); sunk ring roads (they'd vanish under the ring ground, which has no cut-outs) |
| Curbs as swept runs (v2 road, Dec 7) | `curbs.py` turns each Curb/Shoulder piece's road edge into a run (road on the right) with per-point road height and section scale (lowered at drives, grooved at joints); `nbhd::yard_layout` sweeps a granite, concrete, gutter or shoulder section along it (Sweep 2.0). Grass strips and sidewalks get skirts down to the lower ground | Extruding the curb piece (a box with no face, nose, gutter or drop); a curb mesh built in Python (geometry belongs to native nodes) |
| Curb ramps first (v2 road, Dec 7) | `ramp_sites` places crossing and corner ramps from the network and the placements' drives (a ramp keeps `RAMP_DRIVE_CLEAR` plus the drive's radius returns off every drive; a blocked crossing slides out along its arm, both sides together), before yards and trees; yards keep mailboxes off them, ground cuts them from the curb and grass, mobility uses them | Ramps where walkers happen to cross (an ordering cycle: walks depend on trees, trees on the verge) |
| Overlay slivers (v2 road + v1 yards, Dec 7) | `lots._open`: every ground piece is opened (mitred, `SLIVER` = 5 mm) after the overlays; `check_ground` flags any sliver spike and any gap wider than `SLIVER` | Fixing each boolean pair (slivers come from any two near-coincident edges after grid snapping); reassigning the removed area to a neighbour (every gap left is narrower than `SLIVER` by construction, and the coverage check proves it) |
| Road cracks and junction wear (Dec 7) | Cracks are a fine tiling detail texture (road_cracks: seeded random walks on a torus, 8 m at 4096 px, ~2 mm/px; value and roughness; size classes: a few long majors, medium and thermal cracks, alligator cells, many hairline networks). The material reads it three times (sizes 1.0 / 0.43 / 1.9, turned, each gated by its own noise) and multiplies the reads, so the 8 m repeat doesn't show and sizes vary, with no extra texture. It is shown through a coarse 0.15 m/px "where" mask in the wear maps (wheel paths, centre joint, edges, noise-gated; none on patches). The material blends 1 + (c − 1)·mask with remap and multiply only (no new MaterialX nodes). Tyre tracks, gutters, crack bands and patches stop at each junction mouth (streets.junction_box); the box gets an even polish and curved turning tracks | Cracks drawn into the 0.15 m/px wear map (15 cm blurred, near-straight lines that crossed into a grid; not realistic); a downloaded crack decal set (repeats, licence, no sealed tar); a normal channel (ND_normalmap isn't verified in Isaac); tracks along whole centrelines (a crosshatch at every junction) |
| Drive width stays 3.5 m (v2 drives/walks, Dec 7) | Lower Merion caps a residential drive at 10 ft (3.05 m), and the branch first used it. Parked: on 3.05 m a car parked on the drive (widest 2.03 m) leaves 0.51 m each side, so walkers going down the drive can't pass it (`test_drive_walk_passes_a_parked_car`, and fewer walkers on 2 plans); and Lots sizes flag-lot poles by `drive_width`, so the width moved lot lines (the lots lock). Pads, curb returns, square walks and the detached Drive-camera mount ship at 3.5 m. To get 3.05 m: decouple the flag-pole width from `drive_width` (zoning sets it, not the paving), and let walkers pass a parked car on the drive's lawn edge (IDEAS). |
| Ground normal maps, on by default (my call, Dec 7) | `ground_normals` (LayoutParams; a toggle on NBHD Streets, on by default; turn it off to drop them) makes the ground MaterialX graphs read layer 0's NormalGL map (`ND_image_vector3` raw → `ND_normalmap` tangent → `standard_surface.normal`). I turned it on by default after reviewing #94: the two nodes compile in Isaac with no red (probe m7, sessions 3-4; m16, session 4), so they joined `MTLX_NODES`; the real-scene check (bump direction, compile and frame time) is still pending: `docs/ISAAC_NORMALS_CHECK.md`. On Streets, not Yard Layout, because the export dresses roads from Streets' output. Instead of: off until the Isaac session (Karma already shows the relief; the switch stays as the way back). |
| Exported faces (Dec 8) | Every face convex and planar: the export splits any other into triangles (constrained Delaunay in its plane; points kept, per-face data follows), on every file it writes; check_scene fails on any left | Leaving n-gons to the renderer (Isaac/RTX fans them from corner 0: concave ground drew thousands of m² outside itself); a Divide SOP per HDA (misses meshes authored in Python and the copied library assets); triangulating every face (house quads are already convex: more triangles for nothing) |
| Presets (Dec 7) | A preset holds its seed and road network at the top level and every other field in `settings`; it is applied over HDA defaults, never merged with whatever the hip held; the Streets menu applies only on a button press and lists `presets/*.json` live. Twelve presets chosen by what the generator can actually vary: street pattern (road network and seed), lot and house size, style weights and finish tone, edge treatment (sidewalks, walls, curbless), tree density, yard extras, traffic, date, time and cloud. NBHD Yard Layout now exposes the yard and street-edge settings (sidewalks, walls, curbless lanes, patios, pools, props, paved share: `scripts/edits/yard_layout_parms.py`); they were LayoutParams fields with no HDA parameter, so no scene, `--set` or preset could change them. Names promise only what renders: the earlier `grand_estates_winter` and `wooded_lanes_fall` were renamed (trees keep summer leaves all year) | Presets without a seed (the block patterns are the seed's, so "crescents" or "parkland" can't be promised without one); a menu that applies on change (one mis-click rewrites every HDA); rain, fog, night or season presets (not built: the same scene under another name); a ring-road preset (no ring-road street pattern exists: `parkland_superblocks` stands in) |
| Night lights, faked (Dec 7) | Zero light prims except the moon: lit windows, coach lights and streetlight lenses are one emissive MaterialX material switched per light by primvar schedules against time primvars on `/World` (only `environment.usda` writes them); light on the ground is a baked illuminance map added as emission (albedo × E / π). Exposure = the incident meter, darker in low light by Ward's (1994) display ratio below photopic light (replaced an EV 1.5 floor, which left dusk metered to a grey day) | Real lights per window and lamp (thousands of lights: Isaac's real-time frame, already ~7–9 fps); an emissive override per window in `environment.usda` (the file grows with the town and with every time change); a material input per light group (can't reach into the prop and kit prototypes); the plain incident meter at night (moonlight 0.1 lux metered to mid-grey reads as a dim day) |
| Full beds by measured fill (v2 beds, Dec 7) | Beds are spaced and judged by how much of its bounds each mesh covers (`Variant.fill`, measured from its triangles, top and side), not by bounding crowns. A kind is dense when both reach 0.5. The dense rounded kind (hydrangea) makes the foundation groups and two mass layers, each spaced on its own, so their crowns add up. The dense upright kind (euonymus) stands only at corners and bed ends (at most 3 in a row) and forms the clipped formal row. See-through kinds (rose, searsia, fern, small shrubs) come as one texture group per bed. Plants under a window or in front of a porch railing stay below it; elsewhere they grow to their own height. Seed 7: 77% / 79% covered (top / front) vs 30% / 41%, with 14.6k plant instances vs 10.4k, in one PointInstancer per lot. I chose this from a measured test of four options | A groundcover layer (+19k instances for +4% front-view cover, mostly hidden under shrubs); a third layer for 82% / 86% (36k instances); searsia as the lush foundation (sparser than the rose it replaced) |
| Ring ground in the lawn material (Dec 8) | The surroundings' ground inside the tree line (`/World/Surroundings/Ground`, 0 to `TREE_LINE`) binds the map's open-space grass material (`/World/Looks/Ground/Mtlx_Grass001_Grass004`) by path, with world-metre `st` at the lawn's 3 m tile, its own tint and offset (look owner `Surroundings`), label terrain, no collider. Past it, `FarGround` (hills, forest colour, haze) keeps the Hazed material. Both stay in the surroundings layer, so switching that layer off hides exactly what it did before. The binding crosses layers: `surroundings.usdc` opened alone has no lawn look; `check_scene` checks the material is on the composed stage. Why: the flat ring grass read 3x brighter than the textured lawn, a pale band at every view of the edge (it has to match the rest of the map) | Calibrating the ring's flat colour to the lawn (fix/ring-grass ac694bb: right brightness, no texture, still a seam); authoring the ring ground in the layout layer with the road extensions (it would stay when the surroundings layer is off, and take a collider); a copy of the lawn material in the surroundings layer (two definitions that could drift) |
| Walkers turning (Dec 8) | Skinned walkers turn about the planted foot (root pivot offsets from the walk clip's foot track, every frame); every walker slows to turn at most `YAW_MAX` 2 rad/s and turns round at the ends in π / YAW_MAX | Slowing alone (the slide is offset × angle, so the total slide stayed 3.5 m); wider corners (same angle, same slide); turn clips or IK foot locking (new assets and a rig per avatar, not doable before the deadline); asserting foot slip only on straight walking (it would hide a real artefact) |
| Camera night mode, per camera (my call, Dec 8) | Night stays a night photo for the scene; each security camera gets its own gain after dusk (`camera_night_mode`, on): the stops the low-light darkening takes away, as Isaac's per-camera `OmniRtxCameraExposureAPI_1` ISO over the global tonemapper's shutter and aperture, in `environment.usda` | Kit's auto exposure (histogram) or a brighter global exposure (both global: every camera and the viewport change); exposure on the camera prims in the cameras layer (an hour change would rewrite it); per-camera live auto exposure (`OmniRtxCameraAutoExposureAPI_1`) is tried in the GPU check as the alternative |
| Night pools on by default (my call, Dec 8) | `night_pools` defaults to 1: Isaac compiled `convert_vector3_vector2` and drew the pools with no red and no measurable frame cost; generate time unchanged within noise, +2.1 MB per scene (seed 7) | Keeping them behind an off switch (the pools are what make streetlights read as lights at night; the switch stays for anyone who wants the ground plain) |
| Cameras' near field (Dec 14, finished Dec 28) | A mount is rejected when more than 5 % of the frame is blocked within 1.5 m (64 × 36 rays, the same grid `scripts/analysis/camera_nearfield.py` measures with (Dec 28: 16 × 9 missed 17 of seed 7's 23 over the limit); the GPU session's near-field filter defaults, now shared from `neighborhood.near_field`), against every solid the house builds: its detail shells and its facade kit as placed (one box per kind of part per kit item, `kit_pieces.part_bounds`: a piece's one bounding box made each door a 0.1 m slab, as deep as its knob). Same solids for both (Dec 28, `camera_nearfield.py`, 64 × 36): seed 7, cameras over 5 % blocked within 1.5 m 119 → 6 (worst 42 % → 28 %); 60 plans (seeds 1–20 × 3 networks) 5,638 → 294 of 13,200, mean coverage 0.768 → 0.779, coverage misses never more in any plan, camera count unchanged. Cameras stage on seed 7 3.1 → 9.9 s CPU (`in_view` frustum culling and an early give-up keep the 64 × 36 search exact) | A list of standoff pieces by name (lantern, sconce): the kit's own geometry says what stands out; counting only pieces deeper than the mount (would leave flush doors seen at the frame's edge, which the GPU session's depth pass counts) |
| Label coverage (Dec 8) | `check_scene` fails on anything drawn (visible gprim, default or render purpose, inside instances too) without a class Isaac reads: a label on the prim or an ancestor (an instance root counts), never on or inside a PointInstancer (Isaac 6.0 reads neither: isaac-feature-probe p7, p7b). Exempt by name in `usd_checks.UNLABELLED_BY_DESIGN`, each with its reason: garden plants (one PointInstancer per lot) and the surroundings (filler). Window boxes labelled `planter` | Labelling the plants' PointInstancer and prototypes (passes a USD check, still "unlabelled" in Isaac's segmentation); plants as labelled instanceable references measured, then dropped (my call, Dec 8): the plants stay unlabelled, cost in docs/IDEAS.md |
