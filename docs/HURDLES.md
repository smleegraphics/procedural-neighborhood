# Hurdles log

Problems hit while building and how they were solved. This feeds the write-up, so write each entry for an outside reader.
Format: **Problem → Root cause → Fix → At scale** (what a studio pipeline would do). Newest day at the bottom.

## The main hurdles

**Making Houdini feel procedural again.** Early on, every change in Houdini rebuilt the whole neighborhood. A new seed took 14–17 seconds, and most of that went into yards, trees and traffic, none of which you need while you're shaping streets and lots. Speeding up each step wouldn't have fixed that, so I stopped building what the moment doesn't need. Each heavy node now has a Preview mode that draws only road ribbons, house boxes and simple tree stand-ins, and a **Cook Full Build** button builds the real thing when you want it. A seed change in Preview takes under a second. I tried real trees in Preview first, but they pulled in the yards and ground and cost 9 seconds an edit, so they became stand-ins. Write USD refuses to export a preview, so a half-built scene can't ship by accident.

**A scene in layers, so parts can be swapped.** I split the USD by concern rather than writing one big file: street layout, homes, yard dressing, trees, people and cars, security cameras, environment (sun, sky, time of day), and the surroundings past the map edge. Each is its own layer, stacked by one small scene file. That makes the scene modular. You can drop the surroundings for a robot test, relight the neighborhood without touching geometry, or swap in different car and people models in one place, because every agent points at a shared prototype.

**Deciding what's tuned in Houdini and what's live in Isaac.** Some settings change the shape of the world: street network, lot sizes, house styles. Those belong in Houdini and need a rebuild. Others only change how the world is seen: time of day, weather, the security cameras' sensor, lens and height. Those should change instantly in a running simulation. I made that split explicit. Of 85 settings, 8 are marked live, and each live setting rewrites only its own layer (plus the sky image and the exposure in the root scene file), so the Isaac agent can change it in seconds without Houdini. A test exports every live setting twice to prove it touches nothing else. The agent reads the same list, so it knows what it can change and what needs a rebuild.

**Karma and Isaac don't see the same file the same way.** USD is meant to be portable, but each renderer reads it its own way. The first Isaac render had a sun about 15,000 times too bright and a sky 1,000 times too dim, because the two renderers read light levels differently. Karma drew the sky black until the dome light was made visible to the camera. The "fat curbs" were Isaac's real-time renderer splitting concave curb faces into wrong triangles, which Karma never showed. Isaac also ignores USD's standard camera exposure, so night mode had to use Isaac's own camera settings. And a leaf tint set on each tree stopped Isaac sharing the tree models, so the trees alone took 16.5 GB of GPU memory; with the tint inside a few shared looks, the whole scene takes 3.9 GB. The lesson: check in the renderer you're actually shipping to. Now the export splits every face into simple convex pieces, uses real-world light units, and every look change is checked in Isaac, not just Karma.

**Built from how neighborhoods actually work.** I tried to make each system mimic the real thing rather than just look plausible:
- **Streets** bend no tighter than road-design standards allow, so a real car could follow every curve.
- **Curb ramps** follow ADA and PennDOT rules: 1.5 m wide with a 1.22 m landing, and no steeper than 1:12 at the default verge.
- **Lots** each get their own "program": garage or none, driveway type, front walk, wall or hedge, because real streets are uneven.
- **Cars** belong to households: some are parked at home, the rest are out driving real routes.
- **People** walk out and back from their own front doors.
- **Security cameras** are real products: sensor and lens numbers from datasheets, mounted where installers put them, aimed at what they guard.
- **Night mode** brightens each camera only as far as its published low-light limit.

That's what makes the output useful as sim data and not just a pretty picture.

## Engineering log

Every problem I hit, in order, with what I measured and how I fixed it.

---

### Dec 4, 2026

#### Houdini launcher crashed on start
- **Problem:** the Houdini Launcher crashed immediately; the log showed the Qt SVG library failing to load (permission denied).
- **Root cause:** a partial earlier update had left root-owned folders without execute permission inside the launcher bundle. macOS App Management also blocks changing permissions inside app bundles, even with admin rights.
- **Fix:** reinstalled the launcher from SideFX.
- **At scale:** pin the toolchain and install it from a clean image (or a container on Linux farm nodes), not by updating in place.

#### Free Houdini licences can't produce the deliverable
- **Problem:** Apprentice and Education licences write `.usdnc` ("non-commercial") USD, which only Houdini can read, so Isaac Sim couldn't load it.
- **Root cause:** SideFX's licence tiers; Indie writes plain `.usd` (since 18.0.317).
- **Fix:** bought Houdini Indie; confirmed with a tiny export that plain `pxr` outside Houdini opens.
- **At scale:** check the licence tier of every machine in the pipeline; a farm needs commercial or Indie-equivalent licences for every generating node.

#### Licence server setup
- **Problem:** Houdini 20.5 rejected an empty licence-server list, and clearing the preferences didn't stick.
- **Root cause:** 20.5 uses login-based licensing; the local licence server (hserver) rewrites the preference file.
- **Fix:** added the SideFX login server (`https://www.sidefx.com/license/sesinetd`) in the licence dialog and logged in.
- **At scale:** document licence setup per machine; headless nodes need a non-interactive licence path.

#### USD exported at 24 fps instead of 60
- **Problem:** the test export wrote `timeCodesPerSecond = 24` even with 60 set on the layer.
- **Root cause:** Houdini's USD writer uses the session frame rate.
- **Fix:** `hou.setFps(60)` before writing; an automated test checks the root layer metadata.
- **At scale:** every metadata requirement gets a test, not a convention.

#### Houdini AI Assistant plugin blocked by macOS
- **Problem:** the plugin failed with "library load disallowed by system policy"; one of its binaries had been moved to the Trash by a Gatekeeper prompt.
- **Root cause:** the downloaded plugin carried macOS quarantine flags; loading it from a command-line test triggered Gatekeeper.
- **Fix:** restored the binary from the plugin's own build folder (checksum matched), and I removed the quarantine flag myself. Rule: never import the plugin from hython.
- **At scale:** distribute internal tools signed, or through a managed install, so Gatekeeper doesn't intervene.

#### Houdini MCP server listened on all network interfaces
- **Problem:** the fxhoudini MCP server (which can run any code in Houdini, with no authentication) listened on port 8100 on every interface.
- **Root cause:** the server's default bind address; the macOS firewall was off.
- **Fix:** turned the firewall on and set Houdini to block incoming connections.
- **At scale:** bind agent-control servers to localhost or put them behind authentication.

#### The latest geometry library doesn't run in Houdini's Python
- **Problem:** the plan code needs `shapely` (2D geometry). The latest release (2.2.0) requires numpy 1.26 or newer; Houdini 20.5.684 bundles numpy 1.24.4.
- **Root cause:** Houdini pins its own Python and numpy; libraries installed into it must fit those versions. Installing the latest shapely would either fail or pull in a newer numpy that could break Houdini's own Python tools.
- **Fix:** pinned shapely 2.1.2 (works with numpy 1.21+). It's installed into a folder inside the repo (`.deps/hython`), not into Houdini, and loaded through a Houdini package file. The test environment uses the same Python minor version, numpy and shapely, and a check confirmed the same geometry operation gives bit-identical output in both (`scripts/setup.sh`).
- **At scale:** pin the DCC's Python dependencies per DCC version in a lockfile, install them outside the DCC, and run determinism tests in the DCC's exact environment in CI.

#### Lots overlapped because a polygon union lost a lot
- **Problem:** in 3 of 120 test layouts, a new lot was placed on top of an existing one (270–1,240 m² of overlap).
- **Root cause:** each new lot is cut against the union of the lots already placed. For two valid, non-touching lots, GEOS (the geometry engine under shapely) returned a union *smaller than one of the inputs*: floating-point overlay is fragile when edges are nearly coincident, which lots along a shared street constantly are.
- **Fix:** every overlay operation runs on a fixed 1 mm grid (snap-rounded overlay), which is robust. Two consequences, handled explicitly: neighbouring lots can disagree about a shared edge by up to half a millimetre, so the overlap check counts only overlap thicker than the grid; and snapping can leave stray lines, so results are reduced to their polygon parts. Tests now include a deliberately overlapping lot to prove the check still catches real faults.
- **At scale:** pick one precision model for all 2D geometry up front and test the checks themselves with planted faults.

#### Two blocks got the same outline
- **Problem:** a preview showed the green block and the grid block sharing one outline, so the grid block got no lots. The junction tests passed.
- **Root cause:** where a collector met the arterial, the junction point lay on the arterial's line but wasn't one of its vertices; floating-point error left the collector a hair short, so the outline step saw no separation.
- **Fix:** every junction is inserted as a shared vertex of both roads (also what Houdini needs to merge road meshes later). New checks: blocks must have distinct outlines, pattern streets must stay inside their block, and each junction must be a vertex of the road it meets.
- **At scale:** check topology (shared vertices, distinct faces), not only distances; look at output, because a distance check passed here.

#### The Streets node didn't recook when its seed changed
- **Problem:** after changing the HDA's seed from 1 to 7, the street plan kept its seed-1 result until forced to recook.
- **Root cause:** the Python SOP read its parent HDA's parameters from inside our imported module; Houdini didn't record those reads as dependencies, so it saw no reason to recook.
- **Fix:** each Python SOP has one string parameter, `hda_parms`, whose Python expression gathers the HDA's parameters as JSON. Expressions do register dependencies, and the glue code reads its values only from that parameter, so there is one tracked path in. Verified: seed changes now recook without forcing.
- **At scale:** route every external input of a code node through tracked parameters, and test that a parameter change alone triggers a recook.

#### Lots and some road strips faced down
- **Problem:** in the viewport, all lots and about half the road strips shaded as back faces. Renderers, Isaac Sim included, may cull back faces, so ground could vanish.
- **Root cause:** two separate ones. Lots: the plan writes outlines counter-clockwise, and the plan → Houdini mapping (x, y) → (x, 0, −y) mirrors them; measured, a counter-clockwise plan outline faces −Y. Roads: Sweep's default up vector is each curve's own normal, which flips with the direction a flat curve runs.
- **Fix:** closed outlines are written in the measured up-facing order; Sweep's up vector is set to world Y. Measured afterwards: every road strip, cul-de-sac disc, lot and block faces +Y.
- **At scale:** an automated "all ground faces up" check on every export.

#### Two geometry imports, one layer file
- **Problem:** roads and lots come from two SOP Import nodes, and each made its own in-memory layer. Without a save path, Houdini would write each to a file named after its node path.
- **Root cause:** in Solaris every SOP Import authors its own layer; a save path set further down applies only to the layer active at that point.
- **Fix:** a Configure Layer node with *Flatten Input Layers* merges the imports into one layer, then gives it the save path `layout.usda` and the stage metadata (Z-up, metres, 60 fps, `/World`). Verified by reading the written files: exactly `scene.usda` → `./layout.usda`, no absolute paths.
- **At scale:** one flatten-and-save node per concern file (`homes.usda`, `vegetation.usda`, ...), and a check that the scene's sublayers are exactly the expected files.

#### Meshes exported without points
- **Problem:** after limiting which attributes are exported (to drop the settings JSON copied onto every mesh), the meshes had topology but no points.
- **Root cause:** SOP Import's attribute filter also governs `P`, the point positions; leaving it out of the list dropped them.
- **Fix:** list `P` explicitly. The new USD check caught it immediately (it computes every face's normal from the points).
- **At scale:** keep the "every ground face points up" check on every export; it fails loudly on missing or flipped geometry.

#### The button and the headless command must write identical files
- **Problem:** the plan promises that the .hip and `hython -m neighborhood_houdini generate` give identical USD.
- **Approach:** both call the same function (`neighborhood_houdini.export.write`) on the same saved scene; the manifest is built from the plan, with no times, hosts or absolute paths; the scene fps is 60 and the layer sets 60 explicitly.
- **Verified (Dec 4):** seed 7, written once with the Write USD button and once headless: all three files byte-identical (sha1). Tests check that two headless runs are identical and that a different seed differs.

#### One lot in five had no room for a house
- **Problem:** the first House Placement left 19% of lots empty (Bryn Mawr: about 6%), and sampled house positions missed narrow gaps.
- **Root cause:** two things. Fitting tried a fixed set of positions, so a house that fitted between them was missed. And Lots kept any piece of land over a minimum area, including wedges, remnant strips and shallow corners where no house can stand.
- **Fix:** fit exactly: along the setback line, the free stretches are the gaps between the blocked parts of the band the house needs (`fit.free_spans`). Lots uses the same test: a piece is a lot only if the smallest house fits at the deepest setback; otherwise it joins the neighbour it shares the most edge with, or stays open land. Empty lots: 19% → 0.2%.
- **At scale:** one fitting function shared by Lots and Placement, so they can't disagree about what's buildable.

#### Cul-de-sacs had one or two houses
- **Problem:** turnarounds had a median of 2 lots around them; Bryn Mawr's have 4.
- **Root cause:** lots were only cut as strips along roads, and the turnaround's short curved edge lost to the long straight strips.
- **Fix:** cut cul-de-sac lots first, as pie slices fanned around each turnaround (3–7, from the lot width at the building line). Median now 4.
- **At scale:** the comparison script reruns the real-data check after any change to Lots.

#### Hip roofs kept a 2 mm sliver at the ridge
- **Problem:** every roof kept a thin top face, so the ridge never closed.
- **Root cause:** PolyExtrude's "Limit Insetting" (on by default) stops the inset about 1 mm short of where opposite eaves meet. Measured on 68 houses: gap median 1.1 mm with it on, 0.03 mm (float precision) with it off.
- **Fix:** turn it off. The inset is exactly half the short side by construction (Python checks it), so nothing needs limiting; the Fuse then welds the ridge and drops the collapsed face. The USD check proves each house is closed and faces outward.
- **At scale:** guarantee exact geometry in the tested plan, and don't rely on a node's safety margin.

#### Estate lots crowded together in empty blocks
- **Problem:** two estates often sat jammed together, the second lot cut where it met the first, while most of the block stayed empty. Measured over 80 layouts: 61% of estate lots touched another, and 20 of 113 estate drives lost their lot entirely.
- **Root cause:** each drive's end was drawn at random on its own, ignoring lot size and the other estates; lots were then cut first come, first served.
- **Fix:** Streets picks the house sites first: a site is kept only if its whole lot fits in the block, 10 m from other estate lots, and its drive keeps 8 m from other drives and lots (the built driveway has width; a centreline check alone let a driveway clip a neighbour). Several arrangements are tried per block and the one holding the most estates wins. Lots cuts the planned lot. Now: no estate lots touch, every drive has its lot, 2–3 estates in 76 of 83 estate blocks.
- **Also fixed:** every block now draws its pattern from its own seed stream. Before, a change in one block's random draws reshuffled every block after it (a test now checks this).
- **At scale:** plan scarce space (sites) before routes to it, and give each independent piece its own sub-seed.


#### Front walks that missed the street
- **Problem:** the first Yard Layout ran each walk straight out from the front door. 3,600 of 13,285 walks failed the check that the walk reaches the street.
- **Root cause:** three lot shapes. A slanted lot line left the walk's square end about 11 cm short at one corner. A through lot also fronts a road behind the house, so "nearest frontage" sometimes found that one. Cul-de-sac pie lots narrow towards the street, so a straight walk from an off-centre door left through the side lot line.
- **Fix:** the walk runs to the nearest point of the street lot line *in front of the house* that a straight walk reaches without leaving the lot, kept a walk's width from the lot corners. It's built past that point and clipped, so its end sits flush on a slanted line. If no such point exists, or the walk crosses the driveway, it joins the drive. Estates walk to their drive.
- **At scale:** the check states the rule ("meets the street lot line, or joins the drive") rather than the construction, so it catches any future lot shape that breaks it.

#### Zero-width needles of land on lots (parked)
- **Problem:** 51 of 13,285 lots (0.4%) have a slit in their outline: the edge runs up to 33 m into the lot and straight back. The polygons are valid, so no check catches them. Yard Layout found one (seed 58, postwar, lot 66) when a walk ended at the slit instead of the street; that is the only yard check that fails in 180 layouts.
- **Root cause (measured by tracing every overlay):** clipping a new lot against a shape whose edge runs almost parallel to its own (a lot from another road, a green or estate block, the road reserve) leaves a sliver of near-zero width. 85% come from lots on other roads.
- **Tried, didn't work:** (1) sharing one dividing line between neighbours on the same road: 51 → 56, since most slivers come from other roads. (2) Trimming land narrower than 0.5 m (shrink and regrow each lot): regrowing curved edges overshot into the road and neighbours (355 lots); clipping back to the original then left hairline notches along every curved edge (141 lots). Both reverted.
- **Parked** (IDEAS): needs lots cut so that neighbouring shapes share edges by construction (e.g. split each block into lots, rather than clip lots out of the world one by one).

### Lights in two unit systems (Dec 4)

**Symptom.** The first Environment export rendered pure white in Houdini.
**Measured.** An 18% grey card in Karma: a dome at intensity 1 reads 0.18 (full daylight already), a distant light at 1 reads 0.000004. UsdLux intensity is radiance; a distant light's radiance is spread over the sun's 0.53° disc (6.7e-5 sr). Houdini's Distant Light LOP also turns `normalize` on by default, which reinterprets the number as irradiance.
**Cause.** Sun 3000 / sky 1000 were copied from Isaac-style defaults without checking units: the sky was 1000× too bright and the sun meaningless.
**Fix.** Both derived from one target (white surface facing the sun reads 1; direct sun 4× skylight): sky 0.25, sun = π / disc solid angle ≈ 46,700, normalize off. The USD check fails a sun with normalize on. Verified: grey card reads 0.179 (sun) and 0.045 (sky). Isaac's exposure handling is unverified (GPU day).

### Holes in the ground: no owner for land outside lots (Dec 4)

**Symptom.** Renders showed bare gaps between roads and lots, and driveways stopping short of the road.
**Measured.** 25-57% of the map had no surface (9 layouts); every driveway stopped exactly 3.5 m (the verge width) short of the road surface.
**Cause.** Each stage covered only its own pieces, so nothing owned verges, green blocks or leftovers. Driveways were cut at the road reserve (road + verge) instead of the road surface, and House Placement's street-lot drive surface ends at the lot line anyway.
**Fix.** A partition, as CityEngine does (street shapes + block remainders), rather than a catch-all plane (overlaps, z-fighting, no single label per point): Verge per road and OpenSpace per block plus the map margin, computed last as the map minus everything else. Driveways sweep their whole centreline (road → lot line → garage) and may pave only their own lot or unowned land. Python's road surface now matches Houdini's exactly (square road ends; 32-sided cul-de-sac discs), found by the USD coverage check: round ends left ~350 m², true circles 6-15 m² of 3 cm slivers.
**Checks.** Python and USD: ground + houses cover the map (measured 1.2-2.1 m² uncovered per 25 ha), no overlaps, every drive meets the road, no drive on a neighbour's lot.

### Pavement notches where two roads meet end to end (Dec 4)

**Symptom.** The new lane-graph check reported turn curves leaving the pavement, only at bends.
**Measured.** 0.3-0.45 m outside the pavement, at points where two road ends meet at an angle (0-6 per map).
**Cause.** Each road is swept separately with square ends, so the outer corner of an angled joint has a wedge with no pavement. Every car turning there would cross it; it was also a small visual hole.
**Fix.** `streets.road_joints` finds those points; the pavement gets a disc of the wider road's half width there, like the cul-de-sac discs (`Roads/Joint_NN`, `road_class = joint`). Houdini needed no new nodes: the disc's class now comes from its point (copied by `copytopoints`), and a stray point-level `road_class` that blanked the label in USD is deleted before output.

### Crossroads missed: junctions only at road ends (Dec 4)

**Symptom.** The network diagram showed lanes running straight through one crossroads per map, with no turns or crossings.
**Cause.** Junctions were found only where a road *ends* on another road; the arterial and the collector cross mid-way (a four-way junction), which no check looked for.
**Fix.** Pairwise road crossings become junctions too (30 four-way junctions over 30 layouts). New check: lanes of different segments may not cross outside a junction (with a planted fault).
**Lesson.** Draw the network: the check passed because nothing asked the question; the picture asked it.

### The map edge: measuring what a camera sees past it (Dec 5)

**Symptom.** Renders from back-yard cameras on edge lots showed the lawn ending in a straight line against the sky.
**Measured.** A 40 × 40 ray grid per camera found 207 of 282 cameras (seed 7) seeing past the edge below the horizon. A 12 × 12 grid found 92, and missed a planted fault (a 1 m tree line) entirely.
**Cause of the miscount.** The edge shows in a sliver just under the horizon, a fraction of a degree tall: any grid is too coarse for it.
**Fix.** The measure also casts, in every image column, the ray just under the horizon. Exact numbers: before, 282 of 282 cameras; after the surroundings, 0, on every seed tested. The planted low-tree-line fault is now caught.
**Lesson.** When a defect lives on a boundary (here the horizon), sample the boundary itself, not a grid.


### Isaac Sim: white-hot sun, black sky, plastic surfaces (Dec 5)

**Symptom.** In Isaac Sim 6.0 the scene rendered near-white, the sky black, and lawns and trees shiny like plastic. Karma looked fine.
**Measured.** A floating 18% grey card in Isaac (session 1) and Karma (on the Mac): the sun lit Isaac's card ~15,000× too bright; the sky dome rendered 0.0002 (black) as exported and blue at 1000× its intensity; an empty authored sky texture made no difference.
**Cause.** Two unit mistakes. (1) The sun was authored with `normalize` off: Karma reads its intensity as the radiance of the sun's disc, RTX as illuminance on the ground; the solid angle of a 0.53° disc (6.7e-5) is the 15,000×. (2) All levels were scaled so "white = 1" at exposure 0, a Karma convention; Isaac's default camera is physical (ISO 100, f/5, 1/50, about 3,000 lux), so the sky at 0.25 was ~1,000× too dim. The plastic look: no materials, so RTX used its glossy fallback.
**Fix.** Real-world units: sun normalize on, 100,000 lux at high sun; sky dome 20,000/π nits. Exposure where each renderer reads it, from one incident-meter EV (log2(E / 2.5) for the light on the ground): Isaac's tonemapper shutter in `scene.usda`'s render settings; Karma's camera exposure added by `pr_media.py`; a viewport-only light exposure in the export HDA's preview branch. A matte UsdPreviewSurface reading displayColor, bound to /World. Karma grey card after: 0.18 at the metered exposure.
**Checks.** Light levels in USD vs the manifest, normalize on, no empty sky texture, every surface has a material, Isaac exposure present and matching (planted faults for each); a Karma grey-card render test.
**At scale.** Author physical units from the start and keep exposure out of the scene: renderers and sensor models disagree about every convention except physics.


### Isaac Sim: black sky after the fix, sun π too bright, slow first image (Dec 6)

**Symptom.** After the Dec 5 fix, Isaac Sim 6.0 still drew the sky black with almost black shadows; sunlit ground read washed out; and the first image of a neighbourhood took 15+ minutes.
**Measured.** On isaac-view3 (L4). Bisecting the scene's layers: the sky goes black as soon as the matte material's binding is composed, with the dome light inheriting it from /World. A probe light with a material bound gives no light and is drawn black. Grey card, sun only: 0.357 under Isaac's default light rules (π × the expected 0.114), 0.113 with `omni:rtx:usdluxVersion = 2505` on the light. Sky to sun ratio 0.347 (spec 0.355); both lights, grey card 0.151 (Karma 0.18). First image: 15+ min in a fresh container; 0.7–0.9 s per view for every scene, old binding and new, from a container whose shaders were already compiled.
**Cause.** Three separate things. (1) Black sky: the matte was bound on /World and USD bindings are inherited, so the dome light had a material. RTX switches off a dome light that has a material (measured; not in NVIDIA's docs). An empty binding below doesn't stop inheritance. (2) Sun π too bright: without `omni:rtx:usdluxVersion`, RTX reads UsdLux by its legacy (2411) rules, under which a normalized distant light is π too bright. (3) Slow first image: Isaac compiling its shaders in a fresh container, not the binding.
**Fix.** `bind_matte` binds the matte on the highest prims with no light below them, so surfaces inherit it and lights never do. The export marks every light `omni:rtx:usdluxVersion = 2505` (the spec's units, the ones Karma uses). Checks: no light has a material bound; every light carries 2505 (planted faults for both). For GPU sessions: run Isaac from a saved container image with its shaders already compiled.
**Lesson.** A renderer that disagrees with the spec rarely says so: test each light alone against a grey card, and bisect the scene by layer instead of guessing.


### Flaky walker count: one shared random stream (Dec 5)

**Symptom.** `test_mobility[older]` flipped between 16 and 15 walkers on branches that never touched traffic (first seen after detached garages).
**Measured.** Bisected to the garages commit: parked cars 105 → 107 used two more draws from the shared `traffic` stream, shifting every later walker's choices. On seed 10, lot 88's door forks into a 21 m dead end; the old search (random branch at each fork, no backing up, 10 tries) picked it every time with that state (~1 in 512). Over 2,000 streams per door, 4 of 100 doors failed at least once.
**Cause.** Two faults together: a search that could be trapped, and one long random stream shared by every household, car and walker, so any upstream change reshuffled everything after it.
**Fix.** The search only picks branches whose longest onward walk can still cover the rest of the route (dead ends pre-measured), so a route is found whenever one exists; a failed household hands over to the next candidate; every lot, car and walker draws from its own named stream. New search: 0 failures in 200 streams × 100 doors; adding a car at one lot leaves every other lot identical.
**At scale.** Seed per entity, not per system: with one stream per system, every edit anywhere becomes a change everywhere, and rare failures move around instead of going away.


### Moving cars: off the road, locked wheels, walkers facing backwards (Dec 5)

**Symptom.** Over 5 seeds × 3 networks, the motion checks found cars leaving the pavement late in the loop, a few kerb spaces poking off a curved kerb, a 0.39 m turn connector, walkers facing up to 180° from where they moved, and (from the samples) wheels not turning while a car moved.
**Measured / causes.** (1) Track grid spacing is L/n but the code used the nominal 0.5 m: distance drifted ~1 % per lap, so cars ended up metres off their lane. (2) Lanes were trimmed back from a junction by the road half-width only; at shallow junctions the lanes still overlapped. (3) A straight 6.7 m space beside a curved kerb bulges by L²/8R. (4) A mitred keep-right offset folds back on itself where the walk turns through a short segment (a hairpin of 0.44 m): the walker stepped backwards. (5) Wheel spin came from route distance, which stands still on the off-map legs at a portal; and the off-map leg restarted one grid step behind the car.
**Fix.** True spacing everywhere; junction trims from the angle between arms, d ≥ (b + C + |o| cos t) / sin t; spaces only where they fit the kerb; a round-joined offset smoothed by arc length (no corner pivots); spin from distance actually driven and a rolling radius fitted to it. New checks catch each: facing vs travel (25°), walkers within half the narrowest walk (0.6 m), wheels rolling to 2 %, gaps ≥ s0 measured from the samples.
**At scale.** Check motion from the samples, not from the planner's own bookkeeping: every one of these was invisible in the planner's state and obvious in the output.


### Hidden cars swept invisible colliders across the map (Dec 5)

**Symptom.** isaac-check, reading the seed-7 traffic layer for the Isaac physics probe: Car_002 moves 817 m between two keys while hidden at a portal.
**Cause.** A car leaves at one portal and comes back at another, usually across the map. Hidden only by `visibility`, it kept its collider, and between the last key on the way out and the first key on the way in, USD (and any physics engine reading the transforms) interpolates in a straight line: an invisible kinematic box flying through houses, roads and people in 0.1 s. Visibility doesn't turn physics off.
**Measured.** Hidden spans per network (seed 7): 1,189–1,604 hidden keys. Also, a car was hidden from 1 m past its portal's exit point, which sits inside the map edge, so a hidden car could still overlap the map by ~0.3 m.
**Fix.** At the source, not with a physics toggle (time-sampled collision switches aren't verified in Isaac): in each hidden span, the first and last keys stay on the road past the edge; in between, the car drops straight down 100 m below the ground and crosses there. Every move while hidden is vertical over an off-map road or entirely underground. "Hidden" is now geometric: the whole car is at least 1 m outside the map rectangle. Result: all but 52 of ~4,100 hidden keys are underground, and the rest have the whole car ≥ 1.03 m off the map. A test checks both rules on every key.
**Why park them rather than remove them.** USD can't create or destroy prims over time: a prim exists for the whole clip or not at all. A through car is one prim for the loop, so while it's off the map it has to be somewhere; underground, below every collider, is the one place it touches nothing. (Superseded the same day: see the next entry.)
**At scale.** Anything a renderer hides is still in the physics scene: hide things by putting them where they can't touch anything, and test the path between keys, not just the keys.

### Hidden cars still got ground-truth boxes; the 60 s loop had no room for real routes (Dec 5)

**Symptom.** Isaac session 3 (isaac-check): the underground fix worked for physics, but the 3D bounding-box annotator still boxed hidden Car_008 at z −100 in a top-down camera. Invisible prims aren't dropped from ground truth.
**Cause.** Hiding is a renderer concept; annotators and physics see the prim. Any design that parks a car somewhere "out of view" depends on knowing every camera, and users bring their own.
**Measured.** Removing portals: cars average 5.2 m/s (a stop sign every ~126 m, no U-turns at junctions). The shortest real route through any map exit (in, quickest way round, back out) takes 119–223 s per lap; closed in-map routes ≥ 70 s; of 3,000 candidate routes on seed 7 none fits 60 s, so 0 of 10 cars placed. Portals had only fitted by teleporting.
**Fix.** Nothing is hidden. Each road extension gets a paved turning circle (bulb-sized, just past the edge); cars leaving the map drive out, round it and back in, giving way where they rejoin (a longer wait there absorbs the loop's slack if the speed band can't). The loop is 120 s (my call): seed 7 places 10/10 cars, all through an exit, none needing an extra wait, and check_traffic finds 0 problems, now checking every key against the pavement and the surroundings' trees and houses.
**At scale.** Don't hide what a simulator can see; make it real. And measure what a seamless loop can hold before choosing its length: the loop has to fit the slowest real cycle, not the average trip.


### Junctions that only knew about road ends (Dec 5)

**Symptom.** Streets v1's realism numbers showed 0 four-way junctions in 30 layouts (T-share 1.00 against Bryn Mawr's 0.84). A render of the two collectors' crossing showed square corners and both double yellow lines running through each other.
**Measured.** 30 mid-line crossings in 30 layouts: the v0 frame's two collectors cross once per map, and neither road ends there.
**Cause.** Junctions were found from road ends only, so a crossing of two through roads was never a junction. Curb returns, markings and the realism count all read that one list, so all three missed it.
**Fix.** `streets.junctions` also finds mid-line crossings and gives each meeting a kind (t, cross, bend). Crossings get four curb returns from the same closing step, and both roads' lines stop at the other's edge. The realism count builds its nodes from junctions. Test: every crossing has four corners; T-share is now 0.91.
**Lesson.** When a count comes out exactly 0 or 1.00, suspect the measure before the model.

### Sliver faces from rounding corners (Dec 5)

**Symptom.** The first export with curb returns failed check_scene: `Return_10: 4 of 40 faces don't face up`.
**Measured.** All four were zero-area triangles: hairline slivers about 1e-5 m wide (up to 20 m long) along straight road edges, plus collinear points. The real triangles all faced up.
**Cause.** Closing (grow then shrink by the corner radius) re-approximates the road edges, so the fill came back with slivers that constrained Delaunay triangulated into faces with noise normals.
**Fix.** Clean the shape, not the triangles: an opening by 2 cm with mitre joins (round joins add arc points 6 mm apart at every corner) and a 1 mm simplify. Over 30 maps, the smallest triangle height is now 1.1 mm. Overlays snap to `lots.GRID` (1 mm), so tests compare against the pavement grown by GRID.

### Road looks: ground_looks never saw the roads (Dec 5)

**Symptom.** After v1-yards routed surface "road" through `dress_ground`, the export still left all 55 road meshes on the matte, with no label or collider.
**Cause.** In nbhd::usd_export, roads are imported on the layout branch (import_roads → matte → layout_layer). `ground_looks` dresses only its own input, the yard import.
**Fix.** A `road_looks` Python LOP between matte and layout_layer runs the same `cook_dressing_lop`, so the pavement's look is authored in the layer that owns the pavement. No geometry is duplicated.
### Trees in house walls: half-width clearance on lopsided crowns, bare footprints (Dec 5)

**Symptom.** In the seed 7 preview a tree's trunk or crown stood in a house wall.
**Measured.** The reviewed placement code, run with houses v1 on seed 7: a trunk 0.99 m from Lot 54's house, oak crowns into Lots 33 and 42. Each library model's furthest point from its trunk axis vs half its crown's bounding-box width: 4–19% further (Oak_v5 12.1 m vs 10.4 m).
**Cause.** Two separate things. (1) Placement and the tree check reserved half the crown's width around the trunk, but Labs crowns are lopsided, and a lean adds height × sin(lean). (2) Trees were cleared against the bare house footprint; houses v1 add garages and porches outside it (`houses.built` is the whole built area).
**Fix.** The library measures `crown_reach` per model; placement reserves the species' furthest reach plus the largest lean, and check_trees uses each tree's own reach + lean against `houses.built`. check_scene flags any trunk inside or within 1 m of a house's authored walls (planted faults for both). Seed 7 after: no crown reaches a house.
**At scale.** Clear against measured geometry, not a summary of it: a bounding box's half-width is not a radius, and a footprint is not the building.


### Test hang and a slow export: editing layers under an open stage (Dec 5)

**Symptom.** The scene-asset tests hung 85+ min at 100% CPU in `test_check_catches[tree missing from the USD]` (a rerun passed in 2.5 min); a seed-7 export of a combined branch took 11 min.
**Measured.** The hang's native stack: a reference-list edit in `localize_layers` → change notice → the still-open stage recomposes → PcpCache's parallel indexing re-opens the tree `.usdc` files → every worker thread waits, forever. With the stages released, no stage gets a change notice during any `localize_layers` call (probe: 0 notices across 52 calls in the tests, 0 in the export). The export's slowness was a separate cost: `localize_layers` took 28 s of a seed-7 export, nearly all reading reference lists through Sdf list-editor proxies, about 1.7 ms per prim in Houdini's pxr (10× the venv's), on all ~57k prim specs, though only ~4k have arcs. Writing the 856 edits took 0.01 s.
**Cause.** (1) Layers were edited while a stage composing them was open (export.write and the tests both did), so each edit could set off a recompose. (2) Arc lists were read through slow proxies, for every prim.
**Fix.** export.write reads `recorded_assets` in a helper whose stage is released before `localize_layers`. Each layer's edits go in one `Sdf.ChangeBlock`, and the tests open their stages only after localizing. Arcs are read whole as list ops (`GetInfo`), only on prims with references or payloads. `localize_layers` 28 s → 0.8 s and `asset_problems` 8.6 s → 1.4 s on seed 7, with byte-identical output.
**At scale.** Edit layers with no stage open on them, or in one change block. Before blaming the composition engine for slowness, time the Python wrapper calls: a proxy you call a few hundred thousand times can cost more than the work itself.


### A full cook took minutes: per-point Python and the plan built eight times (Dec 5)

**Symptom.** Cooking the chain and building the export stage took 2–6 minutes (more with the yards and streets branches merged), too slow to work with interactively.
**Measured.** cProfile of a headless cook (seed 7, this branch's base): 131.9 s. `make_plan` ran 8 times (once per stage SOP/LOP) from identical settings: 79.5 s. `usd_looks._world_xy` transformed 282k ground points one at a time through `Gf.Matrix4d.Transform`: 17.8 s. `house_looks.dress_house_materials` built st face by face in Python: 14.0 s.
**Cause.** Two habits that are fine at prototype size: every stage re-ran the whole plan "so they always agree", and point maths was written as Python loops over USD arrays.
**Fix.** `make_plan` is memoised on the frozen `LayoutParams` (`build_plan` gives a fresh one); callers treat the plan as read-only, a Houdini test checks a full export leaves it byte-equal to a fresh build, and `reload_code()` clears it. World XY, ground st and house st are one numpy pass per mesh, pinned to the old per-point code by tests. Same cook: 18.4 s; seed-7 export byte-identical to before.
**At scale.** Build shared data once per settings and pass it read-only; keep per-element work in array operations. A sweep of hundreds of seeds pays any per-point Python loop hundreds of times.


### Binary layers broke byte-identical exports (Dec 5)

**Symptom.** After the heavy layers became `.usdc`, two headless exports with the same settings (seed 4) gave different bytes in every `.usdc` layer, and even different sizes. The determinism test failed.
**Measured.** The text export of every pair was identical, as was every spec, field and value read back through Sdf. `usddumpcrate` showed the TOKENS and FIELDS tables differing by a few bytes. Re-exporting the same text layer as `.usdc` gave identical bytes in the venv's pxr and in hython, across processes. Re-saving Houdini's crate files crate-to-crate kept the difference; passing them through text removed it. `Sdf.CopySpec` into a new layer fixed 3 of 4 layers, not vegetation.
**Cause.** A crate file's token and field tables follow the order of the in-memory layer data being saved, and Houdini's LOPs build that data in an order that varies from run to run. Text is written in document order, so `.usda` never showed it. Which Houdini structure varies was not pinned down (time-boxed).
**Fix.** `export.write` re-saves each `.usdc` layer through its own text form as the last step (`usd_canonical.save_canonical`). A fresh parse builds the data in document order, so the same content always gives the same bytes. Cost: ~0.1 s per large layer on seed 7.
**At scale.** Binary formats can be canonical in content but not in bytes. When "same input, same file" is a rule, test it after any format change and canonicalize at the final save.


### Houdini tests silently ran the main folder's code from a worktree (Dec 6)

**Symptom.** In a worktree, `pytest -m houdini` failed on code that worked, or passed on stale code, unless HYTHON pointed at that worktree's hython wrapper.
**Measured.** Plain hython from a worktree imported `neighborhood` from the main folder. Setting PYTHONPATH and NEIGHBORHOOD to the worktree didn't help: Python still came from main, while the HDAs then came from the worktree (a mixed state).
**Cause.** My Houdini user prefs hold the package `scripts/setup.sh` writes (packages/neighborhood.json): it sets NEIGHBORHOOD to the main folder and prepends its `python/` and `.deps/hython` to PYTHONPATH, overriding whatever the caller set.
**Fix.** `tests/houdini_run.py`: every hython a test starts gets its own prefs folder (no user packages) and a package folder holding this checkout's package, made from `houdini/neighborhood.json.in` like setup.sh does. The first run checks that the modules and nbhd HDAs load from the checkout and stops the run if not. Side effect: test hythons no longer load other user packages (an MCP server that autostarts).
**At scale.** A tool that installs itself into user-wide prefs serves one checkout. Tests and batch jobs should carry their own environment and assert what they loaded.


### Grass creep's clearance cost 5.5 s, and its fix moved zones by a millimetre (Dec 6)

**Symptom.** After #34, yards took 14 s instead of 8.5 s (seed 7), and the cheaper fix couldn't keep the export byte-identical.
**Cause.** Each creep strip's clearance unioned the whole buffered boundary of every other zone on the 1 mm grid (median 2,938 vertices, for a strip covering 2% of its box). Clipping it to the strip's surroundings is cheap, but a gridded `union_all` isn't local: GEOS unions pieces in a tree grouped by bounding box and snaps every intermediate result, so the snap order depends on all its inputs, and zones moved by up to 1.4 mm. (Clipping before buffering was worse: `buffer` simplifies its input line by 1% of the distance, differently on a cut line.)
**Seen.** On 36 cases: 1,282 zones moved ≤ 2 mm, 27 by sliver-sized changes (≤ 0.0022 m²), and 8 lots' walks, drives or lawns gained or lost a piece at a sub-mm neck, in both directions, so the necks were already that fragile (fix pending in yards: a walk or drive must not split at a sub-mm neck).
**At scale.** Gridded overlays are deterministic but not local: expect grid-scale changes from any change to their inputs, and gate on tolerances plus determinism, not on bytes from before.


### Saving the hip doubled its size, 129 → 270 KB (Dec 6)

**Symptom.** Reverting one parameter (cars_people loop_seconds) and saving the hip from hython doubled the file.
**Measured.** Parsed the `.hiplc` sections directly (`hexpand` doesn't read Indie files). Nearly all of the growth is one section, `.OPdummydefs`: fallback dialog scripts for every built-in node type inside the nbhd HDAs (attribdelete, LOP utilities…), +133 KB. The same load + save with `houdini/scripts/456.py` moved aside gives 133.7 KB; the remaining +4 KB is the cars_people HDA's new parameters. Warm load time is 0.03 s for all three files.
**Cause.** `456.py` loads every nbhd HDA's insides when a scene opens (so anyone can dive into any HDA on a fresh open), and Houdini then writes fallbacks for every node type in use. The hip had last been saved 22 min before 456.py was added, so this was the first save to include them.
**Fix.** None needed: kept 456.py. The committed hip is the size any save now produces, so later saves don't churn 133 KB in and out.
**At scale.** Before blaming an edit for a binary file's growth, re-save the original unchanged and diff the two by section.


### Roads a car couldn't follow: polyline corners (Dec 6)

**Symptom.** v1-agents found local roads on 15 of 30 plans bending at a 2.7–6.5 m centreline radius, under the 8.2 m the largest car needs.
**Measured.** Every bad bend was a polyline vertex: (1) where a pattern street joins its main road, the trimmed end meets the frame with a straight segment, so the next vertex turns 38–45°; (2) each collector is two bends joined at the centre C, a corner on every map; (3) a crescent mapped into a tapered block bends ~30° per 4 m at its top. A circle through points 2 m apart reads any vertex over ~15° as tight, so even gentle sampled curves sat near the limit.
**Cause.** Centrelines were sampled curves joined by straight pieces, with no rule about how sharply a road may turn.
**Fix.** `geom.fillet` turns every corner into a circular curve of at least the class's design radius (Florida Greenbook Table 16-3), the way road alignments are designed: tangent lengths R·tan(Δ/2); corners too close merge into one; a reverse curve without room loses its smaller corner. Streets curves the frame roads first, then each local after the road it tees into, re-projecting branch ends. `check_network` fails any road under its radius.
**Then: slivers.** Junction vertices inserted beside arc points left 0.6 mm–1 cm segments, and Houdini's road sweep flipped a few faces there (the export's face-up check caught it; main's shortest segment was 0.44 m). Two junctions closer than 0.1 m now share one vertex, the curve drops points closer than that, and `check_network` fails any shorter segment.
**At scale.** A geometric rule a downstream consumer depends on (a car's turning circle) belongs in the generator with a check, not in the consumer. And a measure taken through sampled points reads a polyline's vertices, not its curve: step arcs finely enough (a fixed turn per point) for the measure to see the curve.


### Tree leaves: 16-bit alpha read as 8-bit, an atlas that wasn't sprays, a spruce built as a column (Dec 6)

**Symptom.** Moving the trees to Poly Haven atlases: tree_small_02 traced into a few huge blobs; the new spruce still read as a narrow broadleaf.
**Measured.** (1) The alpha maps are 16-bit PNGs (PIL mode I). `convert("L") > 127` clips them, so any non-zero alpha counted as leaf: island_tree_01 26.0% leaf vs 25.1% true, tree_small_02 63% vs 53.5%. (2) Even read correctly, tree_small_02's UV layout overlaps every leaf with petiole and twig strips; only one twig is a spray. (3) The spruce skeleton (Labs branch1 output 1): 22 single branches on a 137° spiral, 38–95° from the trunk, each reaching 0.06–0.12× the height at every height; crown width 0.31× height at the base and still 0.20× at the top. A Norway/blue spruce: whorls, branches ~70–100° from the trunk, base ~0.4–0.5× height tapering to a point. (4) Setting two keys of Labs' 5-key Length Ramp kept the other three and gave branches 0.01× the height.
**Cause.** (1) A lossy image conversion. (2) The atlas was made for its own tree's UVs, not as cut-outs. (3) Labs defaults: "Alternate" pattern ignores branches per node; the default angle ramp tilts upper branches up; the default length ramp has no taper. (4) A ramp parameter is one value.
**Fix.** `alpha_mask` reads at the map's own bit depth. `trace_pieces` traces each piece's outline with holes kept (gaps between needles stay open), with a closing (fewer triangles on needle sprays) and an opening (cuts petiole strips off leaves), and stands sprays upright. Spruce: Radial whorls of 5, angle ramp off at Branching Angle 160 (~80° from the trunk), Length Ramp 0 → 1 → 0.05 set whole (`Ramp`). Leaves stay opaque geometry: alpha cards of the same pieces looked the same from 14, 25 and 38 m (MAD 0.005–0.022), and opaque leaves are faster in Isaac realtime and exact for depth, LiDAR and segmentation.
**At scale.** Read an image at its real bit depth; look at an atlas's alpha before trusting a preview of it; measure a tree's skeleton against the species before tuning its leaves; set ramps whole.

### Flag lots without a house (Dec 6)
- **Problem:** 6 of 131 flag lots over 60 plans had no house (3 of 128 before roads were curved).
- **Root cause:** Lots accepted a flag part when the smallest house fit 6 m behind the pole's end, and tested nothing in front of it. Placement's drive turns sideways across that forecourt to the garage door. Where the part was narrow at the pole, the turn crossed land the street-front lots claimed afterwards (they're cut around the flags), so every spot Placement tried hit a neighbour.
- **Fix:** one search and one drive route (`fit.house_spots`, `lots.flag_house`, `lots.private_drive`), two tests. Lots asks for the smallest house's drive on the lot, the road reserve or land no lot owns yet, and the flag lot takes that land, so later lots can't. Placement tests only that the drive misses other lots and tries the smallest house last, so the spot Lots found always passes. All 131 flag lots are kept and housed; a first version that rejected drives crossing unowned land dropped 33 good flag lots.
- **At scale:** two stages that make the same decision must share the code that makes it; a guard in a test (the 0.85 housed floor) only hid it.

### The sky can't be baked from Karma, and Preetham's light level is too bright with the sun low (Dec 6)
- **Problem:** Isaac Sim needs the sky as an image on the dome light. Houdini 20.5's Karma Physical Sky looked like the source. Then the replacement model's own light level turned out too bright at dusk.
- **Root cause:**
  - Karma's sky dome evaluates its Hosek–Wilkie sky inside the render and has no bake (Houdini help, `lop/karmaskydomelight`).
  - Preetham's (1999) absolute zenith-luminance fit gives these clear-sky illuminances on flat ground, measured from `sky.clear_sky_illuminance`:
    - sun at 0°: 8.8 klux; 10°: 14.2 klux; 30°: 24.0 klux; 41.5°: 28.0 klux; 60°: 31.5 klux;
    - v0's guess was 20 klux at every height;
    - a sky at sunset is usually quoted at a few hundred lux to ~1 klux.
  - Preetham's fit is known to be weak with the sun low.
- **Fix (v1):**
  - The sky is computed in numpy (`sky.py`: Preetham shape and colour, CIE overcast for clouds) and written as an EXR by our own writer.
  - The level stays Preetham's (option a, Dec 6). A measured clear-sky illuminance fit (Krochmann & Seidl 1974, IES) was the preferred level, but its coefficients couldn't be confirmed from a primary source within the 20-minute cap.
  - **Known gap:** dusk and early-morning skies are several times too bright; noon is ~40% above v0.
- **At scale:** take the level from measured data for the site (e.g. TMY illuminance), or a spectral sky model calibrated to it, and validate against a photometer reading.
- **Night haze isn't modelled in v1:** with the sun below the horizon, the haze keeps the horizon hue of the sun-at-horizon sky (0°, where Preetham stops being valid). Normalising the near-black night sky would give a saturated blue (0.25, 0.375, 1.0). *Fixed in night v2 (Dec 7):* the night sky has its own horizon (a suburb's warm skyglow, sky.night_rgb), so the haze takes the real horizon at every sun height.

### Karma drew the sky black: the dome light was hidden from the camera (Dec 6)
- **Problem:** every Karma render of an export had a black, alpha-0 sky, though the dome lit the scene. `pr_media.py` painted a sky in afterwards (`over_sky`).
- **Root cause:** Karma doesn't draw a dome light to the camera unless `karma:light:renderlightgeo` is on. The texture resolved all along (checked from the stage). The headless OpenGL ROP has no dome-background option at all, so in GL the sky shows only through lighting.
- **Fix:** the export HDA's Dome Light LOP authors `inputs:karma:light:renderlightgeo = 1` (`scripts/edits/environment_sky.py`). A plain seed-7 export now renders its Preetham sky in husk.
- **At scale:** when a light "works" but isn't seen, check its camera visibility before its texture; check each renderer's default separately (Isaac's dome is checked in Isaac batch 2).

### A test worker spun for 34 min inside USD (Dec 6, named; fix with trees/surroundings)
- **Problem:** `pytest -m "smoke or not houdini" tests/test_scene_usd.py tests/test_surroundings.py tests/test_houdini_export.py` (4 xdist workers) held a heavy slot for 34 min. Three workers were idle; one spun at ~95% CPU.
- **Measured:** macOS `sample` showed the worker inside pxr: `UsdStage::_Recompose` → `_EvalRefOrPayloadArcs` → `UsdUsdcFileFormat::Read` → `Usd_CrateDataImpl::_PopulateFromCrateFile`, threads spinning in libtbb. A rerun with `-o faulthandler_timeout=240` named it: `test_scene_usd.py::test_check_catches` → `write_scene` → `author_surroundings` → `author_library_trees`, at `inst.ComputeExtentAtTime(t, t)`. Computing the PointInstancer's extent composes every prototype, and in `write_scene` those reference the real repo tree and proxy `.usdc`.
- **Ruled out:** surroundings' layer-order haze test (its reference targets don't exist under tmp_path; 10/10 isolated runs at ~3 s).
- **Also seen, xdist only:** two `check_catches` cases failed in that run and pass serially. Intermittent; no traceback yet.
- **Fix:** open, with the owner of `author_library_trees`. Candidates: an extent from the prototypes' known bounds instead of composing the library; checking whether a single USD work thread (`PXR_WORK_THREAD_LIMIT=1`) avoids it.
- **At scale:** every long suite runs with a faulthandler timeout and a process-group kill (a plain alarm kills only pytest's main process and leaves spinning xdist workers holding the slot), so a hang names itself and frees its resources.

### Real cars: one pack, ten cars, no shared frame (Dec 6)

**Symptom.** The car pack (comrade1280) is one FBX holding ten cars at arbitrary yaws in millimetres, wheels named Wheel_A..H with one object spanning two cars; three of the six cars used came out backwards on the first build.
**Measured.** Bounding boxes per object showed bodies rotated by 18–162°; wheel objects A and E each span two cars; the close-up renders showed the sedan, wagon and minivan with their trunk or tailgate at +X while the hatchback, SUV and pickup were right.
**Cause.** The pack has no per-car frame or FL/FR names, and its cars lie both ways along their own axes, so no single rule gives the nose.
**Fix.** Each car's frame comes from its own four hubs (wheel pieces grouped by overlapping boxes, axles = the closer pairs, so the wheelbase axis is exact at any yaw); the nose direction is a per-car fact in `car_models.MODELS` (from FL/FR names where the file has them, otherwise set once and checked on a close-up render). Scaling is uniform to the class wheelbase, so the wheel arches land on the class hubs exactly; only the track gets up to 8 % extra width.
**At scale.** Derive a model's frame from features it must have (four hubs on the ground), not from its file's axes, and keep the few facts a file can't tell you (which end is the front) as data checked by a picture.

### Offset junctions 11 m apart (Dec 6)
- **Problem:** 126 of 180 plans had two junctions on one road closer than 45.7 m (150 ft), 202 of 208 pairs from opposite sides; mainline 7 had entries 11.4 m apart on a collector.
- **Root cause:** each quadrant's pattern places its entries onto a shared road without seeing the quadrant across it.
- **Fix:** a spacing pass per road once its shape is final (`streets._space_junctions`): merge opposite entries under half the spacing into a four-way, otherwise slide one to the spacing (or merge where it has no room). The moved entry leaves the road square for 50 ft, then rejoins its old line. Two traps: a local road is curved before it's spaced, so its branches' ends must be put back on it first or the pass can't see them; and a taper bends the road others tee into, so a re-attached branch meeting it under 65° is re-aimed square too.
- **At scale:** a rule between neighbours needs a pass that sees both; the check (`check_network`) keeps it.
- **Then: a branch next to a turnaround (Dec 6).** The pass slid a branch toward a cul-de-sac's dead end, 16.5 m from the bulb centre on seed 5, leaving no room for a lane (v1-agents' mobility guard refused it). A turnaround is now spaced like a junction (a fixed node in `_nodes`, so the check sees it too); a branch pressed against one with no room to slide joins the branch across the road instead. The side a moved street lies on now comes from the junction record, not its old next point, which a long move along a curving road misjudged (seed 5: an approach at 33°).


### Real people: walkers that froze, slid or walked 144 m a step (Dec 6)

**Symptom.** Converting 14 Rocketbox avatars into skinned UsdSkel walkers hit five separate faults:
- the posed mesh came out 1.07 m tall, lying down;
- the walk cycle had no travel;
- people in a scene stood frozen in their rest pose;
- two avatars walked 144 m and 122 m per stride and stood idle 4–5 m in the air;
- GL captures showed empty ground where the walker should have been.

**Measured.** Each fault was measured from the written USD, not by eye:
- joint angles against the clip;
- the pelvis translation per frame;
- `UsdSkel` joint transforms at two times (identical);
- stride per avatar;
- the walker's pxr position against the GL frame.

**Cause.**
1. `kinefx::fktransfer` flips the legs with either rest source.
2. VEX: an untyped `point()` inside an expression (`matrix3(point(...))`, `point(1, "P", src) * ratio`) resolves to the float overload. That gave arms 170° off and a pelvis stuck at the origin.
3. USD value clips contribute time samples only. The clip's constant `scales` never reached the person's `Anim`, and without scales UsdSkel silently draws the rest pose.
4. Two avatars carry an extra unweighted root above the pelvis, and folding it assumed the wrong units.
5. A new layer or in-memory stage defaults to 24 time codes per second. Sublayering or referencing a 60-tcps file through it scales time by ×2.5. This hit three tools: a measuring stage, the build's grounding step and the GL capture wrapper.

**Fix.**
- The retarget copies each clip joint's local rotation onto the avatar's own bone offset. The pelvis takes the clip's world transform, scaled by leg length relative to the clip actor (children: ×0.84, ×0.79).
- Typed VEX variables.
- The avatar interface authors `joints` and `scales` on `/Person/Anim`.
- The extra root is folded with full local matrices.
- Every authored stage sets 60 tcps.
- Checks were added: `check_library` flags a stride or walk speed no person has; a test confirms the feet actually swing in a scene and the planted foot slips under 15 cm/s.
- Result: planted-foot slip equals the source mocap's own (8–11 cm/s).

**At scale.** Type every VEX `point()` read. Treat value clips as samples only, and author constants on the prim that uses them. Set `timeCodesPerSecond` on every layer you create. Check animation by measuring motion (joints moving, feet planted), not by checking that the attributes exist.

**Later: a GL capture that never finished (Dec 6).** Headless OpenGL ROP captures of the walk
GIF (hython, the seed-7 scene sublayered under a camera wrapper, one frame per wrapper) hung
on the 5th frame of a run: 19 min at 91% CPU, no output. A stack sample showed the main thread in
`ROP_OpenGL::renderFrame → DM_VPortAgent::setupGeometry → jedi_UsdGLRender::update`, waiting on
a TBB parallel task that never returned. The people code isn't on that stack, and an earlier
run rendered all 25 frames in one process, so it's intermittent. The root cause inside Houdini's
GL USD delegate wasn't found. Workaround for media only: a few frames per fresh hython, each run
killed after 240 s and retried. **At scale:** give headless GL captures a watchdog and batch
them across processes; don't let one hang hold a whole capture.
### A scene write that hung for 34 min: composing library trees to get an extent (Dec 6)
- **Problem:** the fast suite hung for 34 min with one test spinning inside pxr (TBB threads busy, no progress), intermittently and only under 4 xdist workers. Two `check_catches` cases also failed under xdist only, and passed run alone.
- **Root cause:** faulthandler at 240 s (`-o faulthandler_timeout`) put the stack in `author_library_trees`: `inst.ComputeExtentAtTime(...)` on the ring's PointInstancers. Computing an instancer's extent composes every prototype, and here each prototype references a real tree model or proxy `.usdc` in the repo. So every scene write read about 20 crate files under reference arcs, in parallel with other workers doing the same. Not confirmed whether the spin itself is a USD threading bug (`PXR_WORK_THREAD_LIMIT=1` not tried); the write had no business opening those files either way.
- **Fix:** the proxy build records each proxy's and each library model's bounding box in `proxies.json` (points' min/max, rounded outward to 0.1 mm). `usd_author.instanced_extent` builds the instancer extent from those boxes, positions, scales and the stored half-float orientations. It matches USD's own computation to 1e-4 m in a test; USD applies the stored quaternion without renormalizing it, which a first version did and missed by 0.5 mm. A test authors the ring with its tree folders missing and requires the same extents (the old code wrote an empty box then); another checks the recorded boxes against the files. Authoring a reference through a `Usd.Stage` still opens the target layer: only the mesh reads are gone.
- **Then: a segfault in `Stage.Open`.** The test helper `write_scene` copied assets three times (trees, ring, cars), each `copy_assets` deleting `assets/` and recopying it, and opened the earlier layers in between just to read their recorded files. Layers opened since then still pointed at the deleted copies: a segfault in `Stage.Open` and a hang in `CreateNew`, serially too. It now does what `export.write` does: files are collected from what was authored and copied and localized once, after every stage is released.
- **At scale:** writing a layer should never need to compose what it references; facts about assets (bounds, sizes) are recorded when the asset is built and read from its manifest. Copy assets once per scene, after the last stage is released; never delete files that an open layer may still point to.

### A GUI Houdini that ignored SIGTERM held a heavy slot for 40 min (Dec 6)
- **Problem:** a viewport-snapshot job ran a GUI Houdini under a 900 s cap. Houdini froze loading a scene, the cap sent SIGTERM, Houdini kept running, and the wrapper waited on its pid, holding one of three shared heavy slots for 42 min.
- **Root cause:** a GUI Houdini busy in a load does not act on SIGTERM; the cap assumed it would.
- **Fix:** caps on GUI Houdini send SIGTERM, wait a few seconds, then SIGKILL, and log which one ended it.
- **At scale:** any timeout around a GUI app must end in `kill -9`; a cap that can be ignored is not a cap.

### USD's own worker threads crashed the venv tests: PXR_WORK_THREAD_LIMIT=1 (Dec 6)
- **Problem:** after the extent and copy fixes above, long serial runs of `test_surroundings` + `test_scene_usd` still died about once in 8–9 runs: one SIGSEGV and one SIGABRT, each partway through `test_check_catches`, never at the same test. All `-n 4` runs passed.
- **Measured:** macOS crash reports (`~/Library/Logs/DiagnosticReports/python3.11-*.ips`) gave native stacks that the faulthandler output, cut off mid-write, did not. In both:
  - the main thread was recomposing a stage in parallel (`PcpCache::_ParallelIndexer`, `UsdStage::_ComposeSubtreesInParallel`) right after an edit in `write_scene` (a sublayer edit, `AddReference`);
  - a TBB worker was running a *detached* task, `Work_AsyncMoveDestroyHelper`, freeing a `Usd_CrateFile` value-packing map left over from an earlier `.usdc` save. One run hit "pointer being freed was not allocated"; the other segfaulted in TBB's task stealing.
  - Three more reports from the same day show the same family: a layer destructor waiting on its dispatcher, and a crash during parallel indexing.
  - A loop of `write_scene` + `check_scene` in one process hung at iteration 37 with default threads.
- **Root cause:** a race inside usd-core 24.3's threaded composition and crate teardown, not our code: every crashing frame is in pxr or TBB. The venv pins usd-core 24.3 to match Houdini 20.5.684's USD 0.24.3. A newer usd-core may fix it; that was not tried (no upgrade this close to the deadline).
- **Fix:** `tests/conftest.py` sets `PXR_WORK_THREAD_LIMIT=1` before anything imports pxr, so the venv tests' USD runs single-threaded. `houdini_run.hython_env` removes it again, so hython runs keep their threads. The export runs in hython and is unchanged; it has never crashed this way.
- **At scale:** when a crash is in a library's threads, read the native stack (the OS crash report), not only Python's; pin the library's threading in tests, and note the version to revisit.
### Walkers through walls, hedges and their own front door (Dec 6)
- **Problem:** on 30 plans (480 walkers) every walker turned round 0.4 m inside its own house at the door, 89 % came within 0.3 m of a front wall, fence or hedge, 15 % walked through one, and 13 walked through a tree trunk.
- **Root cause:** three, each measured. (1) Two front walks: yards draws the real walk and cuts openings in its boundaries where it crosses, but mobility cast its own straight ray from the door, so where they differed (190 of 597 used walks ran mostly off the yard's paving) walkers crossed walls with no opening and trunks beside the real walk. (2) The verge walk line sat 0.6 m inside the lot line, a number of its own rather than the 1.5 m sidewalk's centre, so keeping right put walkers 0.09–0.25 m from frontage boundaries. (3) A front walk started at the door landing, on the wall line. Crossings were fixed just past the corner, sometimes on a street tree.
- **Fix:** mobility takes yards and trees. A front walk is the yard's own walk (`Yard.walk_line`, on down the drive where it ends there), starting where it is first `WALK_CLEAR` (keep-right + body radius) from the walls; the verge line is the sidewalk's centre (`SIDEWALK_WIDTH / 2`); a crossing slides along its arm to the first place clear of what stands in the verge. `check_traffic` now keeps every walker `PERSON_RADIUS` from everything standing (`mobility.standing`), and the 30-plan test runs it.
- **Then: keeping right on a front walk.** A test that makes other households walk found a curved front walk running with its edge along its house wall: keeping right put the walker 0.21 m off it. Pushing the line off the wall kinked curved walks (walkers facing 30° off). The real rule: people keep right to pass on a sidewalk, but walk down the middle of a private front walk; the walked line now blends between the two over 2 m and is corner-rounded after blending.
- **At scale:** one owner per piece of geometry (the yard owns its walk; mobility reads it, never re-derives it), and a check that measures the agent's body against everything solid, not its path against what its own builder knew about.

### A T junction no car could turn into (Dec 6)
- **Problem:** older seed 11 failed in `build_mobility`: the left turn at node 19 into road 3 swept 0.82 m over the far kerb at the base radius, and no wider arc fitted before the lanes ran out (even at 18 m it was 0.10 m over).
- **Root cause:** a turn had to end exactly on the out-lane's line. On an 8 m local with parking along the far kerb, that lane sits 1.4 m from its own kerb, and the fleet's nose swings out ~2 m on a tight arc: such turns grew to 15–18 m on 3 of the 4 older plans measured (4, 7, 10, 11). On seed 11 road 3 also bends in 0.5 m just past the T, so none fitted.
- **Fix:** a turn may land up to its lane's slack towards the road centre (half the travel width less the fleet's half width, 0.25 m steps) and settle back onto the lane line along an S of 2 × the turning radius (`mobility._turn`). Each radius tries the lane line, then landings, then the next wider radius. On 12 plans most grown turns now fit at the base radius; turns into a lane beside a far-side parking strip (0.41 m slack) still need 11–17 m, because landing further would put the car in the oncoming lane.
- **At scale:** a vehicle's path is a band, not a line: let the planner use the lane's width before it widens the arc.

### Two houses rules that hid each other: colonial fronts and coach-light models (Dec 7)
- **Problem:** on seed 7, 26 of 49 colonials had no ground-floor windows on the street front, and even-bay fronts had no window over the door, so the "symmetric colonial" read as a blank wall with a door. Separately, the downloaded coach lights (CC0 lantern and sconce) hung a one-house Karma render until its 300 s alarm.
- **Root cause:** (1) the door was always centred, but the facade spaced window bays evenly along the wall without regard to it and then dropped every ground-floor bay that collided with the door: on a 6–9 m front the two inner bays always collide. (2) The lantern's USD carries a Blender MaterialX graph next to its UsdPreviewSurface; Karma prefers the MaterialX one, rejects it ("missing source nodes …/Normal_Map") and the render stalls. The models were also the wrong things: a carry lantern with a handle and an industrial bulb cage, ~4.6k faces each.
- **Fix:** (1) colonial fronts are laid out about the door: the same windows each side, as many as fit the narrower side, and upstairs one more over the door; a front too narrow for shuttered windows takes bare ones (`house_facades._centred_bays`). (2) Coach lights are procedural kit pieces like the rest of the kit: black boxes with opaque glass, ~150 tris, the shared matte material, so no new MaterialX graph (~80 s Isaac compile each) and no transparency.
- **At scale:** lay a facade out from what it must frame (the door), not from the wall's ends; and treat any downloaded USD as untrusted until it has rendered on a one-asset stage.
### Garage doors that looked like glossy plastic (Dec 7)
- **Problem:** in Karma close-ups every garage door read as shiny white plastic and dominated the house front; panelled doors, shutters and window sashes had the same soft sheen up close.
- **Root cause:** the kit's meshes (scripts/assets/build_house_kit.py) authored no normals. A renderer then smooths each point's normal over the faces around it, so each bevelled box's big flat sides shade with a gradient from their corners: every panel looked like a pillow. The material was already matte (roughness 0.9).
- **Fix:** the builder writes cusped vertex normals (Normal SOP, 40°), so box sides shade flat and only the 4 mm bevel faces blend; a test checks every kit mesh has face-varying normals and flat sides.
- **At scale:** author normals on every mesh we write; don't leave shading to each renderer's default.

### One plan in twenty failed to generate at a junction (Dec 7)
- **Problem:** mainline seed 42 failed in `build_mobility` ("a wider arc pulled the lanes back without reducing the sweep"), so cars, cameras and the USD export failed after it. Seeds 0–99 on main: 5 of 100 failed (42, 47, 54, 81, 87).
- **Root cause:** two. (1) A progress guard assumed a turn's geometry stays put between choices. On 42 (node 17) the second choice landed the 6.43 m arc 0.25 m inside its lane; its settling S needs ~3.6 m, so the out lane was trimmed ~4 m back along a curving road, and the trimmed lane starts in a new direction: the turn went from 102° to 111° and swept 0.28 m instead of 0.25 m. That is new geometry, not a failed search (81 is the same). (2) On 47, 54 and 87 a 92–110° turn into a narrow street with a far-side parking strip has 0.41 m of its lane to land in and sweeps ~0.3 m over the far kerb at every radius the lanes leave room for. Generation raised instead of dropping that turn.
- **Fix:** the guard is gone. The loop ends anyway: each turn's choice only moves on in its fixed (radius, landing) order and lanes only shrink. A turn no arc can fit is dropped from routing with its reason (`Mobility.dropped_turns`, listed in the manifest under `traffic.dropped_turns`); cars route another way and `check_mobility` still requires every lane to reach every other. The turns main already dropped silently (lanes too short for the arc) are listed too. Seeds 0–99: 0 build failures, 7 turns dropped in 5 plans; mobility time unchanged. A seeds 0–99 sweep runs with `pytest -m sweep --sweep` (README, Tests).
- **At scale:** a search that can change its own inputs needs a termination argument, not a progress check on one number. Sweep many seeds before trusting a geometric pipeline: ten seeds missed a 5 % failure.

### Most car routes were built only to be thrown away (Dec 7)
- **Problem:** with the off-map turnarounds 60–100 m out, 5–6 of the 30 test plans placed fewer than their 10 cars (postwar 8 and 9 placed none), and the traffic stage slowed; at 40 m every plan filled, but postwar 8 still built ~200 routes for 10 cars.
- **Root cause:** `_car_route` sized routes by length as if cars drove at the top of the speed band everywhere. Turns, stops and the turning circles make real laps ~1.5× that: routes the generator thought were 0.6 of the loop took ~1.5 loops (fastest possible lap, median 186 s against a 120 s loop), so `fit_profile` rejected them. Short routes fitted by chance; farther exits made none short enough. Exit legs were already counted in the length; it was the time per metre that was wrong.
- **Fix:** routes grow by estimated drive time (`motion.edge_seconds`, `stop_seconds`: curve-capped cruise, the loss of slowing for a curve or stop, the dwell, and short lanes that never get back up to the limit), with two coefficients fitted to real laps on 1,200 routes (94 % within 5 %). A route wanders for a share of the loop, then stops at the first edge whose time so far plus the quickest way back (one reverse search per start lane) can divide the loop, tuned within the speed band or waiting at its stops. Where laps hardly change with speed (short lanes between stops: postwar 8 is 123.5–125.4 s across the whole band) the band can't fit them, so a loop `fit_profile` turns down is recorded and not built again. Exits much farther out are a limit of the loop length, not of the generator (IDEAS).
- **At scale:** a generate-and-test loop is only as cheap as its generator's model of the test. Measure the rejection rate; when most candidates fail, move the test's physics into the generator.

### Turns aimed at a straight line where the lane curves (Dec 7)
- **Problem:** postwar seed 52 failed to generate: at node 4 a right turn from road 4 into road 3 swept 0.14–0.39 m over the inside kerb at every radius and try, and it was its lane's only turn out.
- **Root cause:** turns are filleted between the in lane's end and the out lane's start as straight lines (their end directions). When the turns at a junction pull a lane back (room for their arcs), the trimmed end sits on the road's curve, and the turn met it along a straight extension of that end: a chord. On 52 the opposite left turn pulled lane 21 back ~14 m along a curving road, so the right turn ran a 12.7 m chord across the inside kerb, whatever its radius. Measured on 30 plans, the same chords were on almost every plan (most roads here curve), up to 1.5 m off the lane's line but still on the pavement.
- **Fix:** each lane keeps its line before the turns' trims (`Edge.base`). A turn into (or out of) a lane trimmed on a curve joins that line at the point nearest the junction where its arc (and landing) fits, in 0.25 m steps, and follows the lane's own curve to the trimmed end. Where the trimmed piece is straight it's the same turn as before. Postwar 52 builds; on 30 plans the turns move (median 0.12 m, max 1.49 m), swept overhang unchanged (±5 mm), mobility 3.5 % faster.
- **At scale:** geometry built from end tangents is only right while the thing it extends is straight. Keep the original curve and join it, rather than extrapolating a trimmed one.

### Isaac's own cameras don't use Isaac's lens schema; its OpenCV pinhole drifts at wide angles (Dec 7)
- **Problem:** the plan was to give fisheye and wide presets the lens distortion of Isaac's own library cameras, written with the OmniLensDistortion schemas Isaac 6.0's docs point to.
- **Root cause:** measured in the container (`scripts/isaac/sensor_asset_dump.py`, 741 camera prims): none of Isaac's library cameras applies an OmniLensDistortion schema. They carry the deprecated `ftheta*` / `cameraProjectionType` attributes, whose polynomial convention isn't documented. A probe (`scripts/isaac/lens_distortion_probe.py`: emissive markers, RT 2.0, centroids against the equations) showed that schemas authored in a file do render. `OpenCvFisheyeAPI` matches OpenCV's fisheye to 1.7 px median / 2.5 px p95. `OpenCvPinholeAPI` (barrel k1 −0.3, k2 0.08) matches to 1–3 px within ~54° off-axis, but at 59° Isaac puts points 33 px nearer the centre than OpenCV does (the markers were fully in frame, so this is not clipping). Neither schema defaults to zero: the fisheye's k1 is 0.00245.
- **Fix:** fisheye presets only, through `OpenCvFisheyeAPI` with every attribute written explicitly. Isaac's SG8S fisheye is copied as its focal length, aperture and principal point (the equidistant part), not its ftheta polynomial. Pinhole presets carry no distortion. Coverage uses the same equations as the USD (`sensors.project`). `scripts/isaac/lens_export_check.py` checks a real export's cameras render where `project` says.
- **At scale:** measure a renderer's lens against its own equations before trusting a schema name, and keep one copy of the lens maths that both the planner and the file use.

### Narrower drives blinded the detached-garage Drive cameras (Dec 7)
- **Problem:** drives went from 3.5 m to 3.05 m (Lower Merion's 10 ft cap). `test_cameras_valid_for_many_seeds` then failed its miss-share limit on 5 of 12 plans.
- **Root cause:**
  - Measured on seed 7: the width alone did it. Main at 3.05 m: Drive-camera misses rose 4 → 14; every other camera was unchanged. The new pads and returns made it slightly better.
  - 13 of the 14 were detached garages, where the camera sat on the garage's front corner nearest the house, looking back down the side drive.
  - 95% of the drive was in frame, but solids blocked about 60%: the house body, not trees or yard things. The sight line grazes the house's back corner, and a narrower drive moves it closer.
- **Fix:** mount the camera on the garage's front corner farther from the house (`cameras._drive_mount`). On 12 plans: Drive misses 73 → 7, plans over the limit 5 → 0. A test pins the corner.
- **At scale:** a mount picked from one geometry ("the corner nearest the house") can be fine at one size and blind at another. When a dimension changes, re-measure what each sensor sees, not only whether it fits.

### Walks that turned back into the house (Dec 7)
- **Problem:** with square-then-turn walks, pedestrians walked through houses on 5 plans (`test_networks_and_agents_valid_for_many_seeds`). Yet `check_yards` found nothing.
- **Root cause:**
  - A walk whose target sat almost beside the door (a drive next to it) went out 1.5 m, then turned back more than 90°. It ran back past the door's wall line, and its run-on carried it into the house (mainline-4 lot 31).
  - The walk's polygon is cut by the house afterwards, so the yard checks saw a clean walk. Pedestrians, however, follow the centreline.
- **Fix:** a square walk only takes targets ahead of its turn's corner, so the turn is at most 90°. A drive beside the door is joined further along. A test asserts that every walk centreline stays out of every house past the door.
- **At scale:** when two products come from one decision (here a clipped polygon and a centreline), check both. Clipping one hides faults in the other.

### A line across every slate roof, once per texture repeat (Dec 7)
- **Problem:** colonial and Tudor roofs showed a pale horizontal line every 3 m up the slope.
- **Root cause:** the slate texture (Poly Haven `roof_slates_03`) is a photo of a real roof, and its top ~7% is the roof's ridge: a pale flashing strip and a row of angled capping slates. Tiled up a roof, the ridge repeats. Once that was cropped, the 3×3 tiled sheet showed two quieter seams the ridge had hidden: the photo's light falls off toward the ridge, and the normal map carries the photographed plane's tilt as a ramp (green 103 → 124, about 9°).
- **Fix:** `scripts/assets/crop_roof_slates.py` crops all three maps identically to the slate body. The course period is measured from the row autocorrelation of the diffuse (70.63 px), and the cut sits on course boundaries (the darkest rows on that comb). It keeps 26 courses: an even count, because the running bond alternates A/B (joint profiles of courses two apart correlate 0.74, adjacent ones 0.55). The diffuse and normal map lose their slow drift over two-course windows. The width isn't resampled; the material's tile becomes 3.0 × 2.69 m, so a slate keeps its real size. After the fix, each wrap step falls inside the range of the image's own course boundaries. RoofingTiles001 and grey_roof_01 were checked and have no baked edge.
- **At scale:** check a scanned texture for baked edges (ridges, eaves, flashing) and slow lighting drift with a tiled 3×3 sheet before it goes on a material, and keep the crop as a script that measures, so the edit can be redone from the source.
### Karma renders that never finished, and outlived the jobs that started them (Dec 7)
- **Problem:** five husk processes ran at full CPU for 1.3–7.8 hours, keeping the machine's load near 27. Four had been orphaned: their callers (PR-media scripts, a test run) had been stopped, and the husks were reparented to launchd. Frames that normally take seconds to minutes never finished, and one of them was a 480×480 test scene. Every Karma test then hung, even a 64×64 grey card.
- **Root cause:** husk inherited `PXR_WORK_THREAD_LIMIT=1`. Since Dec 6, `tests/conftest.py` sets it so the venv's own USD runs single-threaded (it crashed in its worker threads otherwise), and `houdini_run.hython_env` removes it for hython, but husk was started with a bare `subprocess` and kept it. With one USD/TBB worker, Karma livelocks: stack samples showed every render thread spinning in TBB (`receive_or_steal_task → sched_yield`) inside `UT_TaskExclusive<BRAY_VexMaterial::ShaderItem::ResolveTask>`, the lazy compile of a material's surface shader, waiting on a nested task no worker is left to run. Measured on one scene, under the same guard: 16–17 s with the variable unset, killed at 150 s with it set, twice each. Unset, the same scene also rendered 20 times out of 20. Our callers then made it worse: a bare `subprocess.run` has no timeout, and a child of a killed process isn't killed with it. A test shows exactly that: a stand-in child outlives its SIGKILLed caller, with parent pid 1. Not established: whether the stuck PR-media stills had the variable too. Their processes had exited before their environments could be read, so they may have been another cause.
- **Fix:** every husk call goes through `neighborhood.husk.run_husk` (pr_media, both Karma tests, and so preview_people). (1) Its environment drops the USD thread limit (`husk_env`; husk sets its own threads with `--threads`), which is the cause. (2) husk runs under a small `/bin/sh` supervisor that leads its own process group and checks once a second: at the deadline, or as soon as the caller is gone (SIGKILL included; macOS has no parent-death signal), it kills the whole group. So any hang that's left costs at most its timeout, and an orphan can't outlive its job. A note for SideFX on the single-thread livelock is in `docs/bug-reports/karma-shader-resolve-livelock.md`.
- **At scale:** a variable set for one process's library (here USD in the venv) leaks to every child it starts: give each external tool the environment it's meant to have, not the caller's. And treat every external renderer call as able to hang. Give each one a deadline and its own process group, and tie its life to its caller's. A farm scheduler does this for you; ad-hoc scripts and tests need it too.

### The hour leaked into the root layer (Dec 7)
- **Problem:** exports at 3 PM, 8 PM and 11 PM differed in `scene.usda`, not just `environment.usda`, so a live hour change would have had to rewrite the root layer.
- **Root cause:** `author_isaac_light_rules` wrote `omni:rtx:usdluxVersion` as an `over` in the root layer on whichever lights existed (the Sun by day, the Moon by night).
- **Fix:** it now writes into the layer that defines each light (the environment layer for the sun, moon and sky). The root layer still holds Kit's exposure (`customLayerData.renderSettings`), because Kit reads it only from the root. `test_the_hour_rewrites_only_the_environment_layer_and_its_sky` guards both.
- **At scale:** anything time-dependent belongs in the environment layer; a live time change in Isaac sets the exposure through Kit's settings.

### Dusk looked like an overcast afternoon; lit windows burned white (Dec 7, night-tune)
- **Problem:** to my eye, 6:45 PM read as a white-skied, flat overcast afternoon; at 9 PM the lit windows looked a little too bright.
- **Measured (seed 7, Oct 15):**
  - Dusk: 12 lux on the ground metered to EV 2.26, exactly what the incident meter wants: a grey card read 0.18, as at noon. The EV 1.5 floor only starts below ~7 lux (after 6:50 PM), so dusk got full compensation.
  - Windows: glow 2–6 nits. Under the 9 PM exposure (EV 1.5: pixel = 0.44 × nits) anything over 2.25 nits clips, so most windows rendered pure white, like the streetlight head. In `night_street.png`, of 1,592 clipped pixels (≥ 0.95): windows ~36 %, coach and drive lights ~24 %, the streetlight's ground pool ~33 %, the streetlight head 4 %.
  - Real windows: evening rooms are lit to ~40 lux or less (Wright et al. 2013; PNNL 2018); lit flat windows measured an average 6 cd/m² (Novák et al., CIE 2025). The glow level itself was realistic; the exposure was what made it burn out.
- **Root cause:** one cause for both. The incident meter fully compensates for any light level, and the EV floor was a special case added for night only. Eyes and cameras don't fully compensate: in mesopic light a scene looks darker as the light falls.
- **Fix:** `environment.low_light_stops` replaces the floor with one curve. Ward (1994)'s contrast-based scale factor (a fit to threshold-vs-intensity data) gives a grey's display level as L / (1.219 + L^0.4)^2.5. It is anchored at the photopic limit (CIE 191:2010: 5 cd/m²), so daylight is exactly the meter (tested). Below it the exposure is darker by Ward's ratio: 6:45 PM +1.4 stops, 7:30 PM EV 2.0, 9 PM EV 2.1 (it lands near the old hand-tuned floor by itself). Windows now come from room light: 20–40 lux × wall 0.5 × glazing 0.75 × sheers 0.5 or none = 1.19–4.77 nits (`night.WINDOW_NITS`).
- **At scale:** exposure is part of the look in every renderer (Kit's `cameraShutter` is authored from it). Model the observer's adaptation once, from a published curve, rather than adding floors per time of day; and check emissive levels against measured luminance before blaming them.

### Fat curbs and wacky sidewalks in Isaac: renderers fan concave faces (Dec 8)
- **Problem:** in Isaac, seed 7's curbs looked metres wide, sidewalks and grass strips swept across corners, and pale bands hugged the corner returns. Karma and Houdini showed none of it, and the plan geometry was correct (sidewalks 1.4–2.0 m behind the road, 0 overlaps).
- **Root cause, measured:** every ground piece was written as one polygon per shapely shape, up to 1,583 corners. USD leaves triangulation to the renderer. Houdini and Karma triangulate properly; Hydra in Isaac/RTX fans a polygon from its first corner, so a concave or curved piece fills across its bend. A 90 m² curb drew 5,095 m², and a grass strip on the oval loop swept the whole oval. Seed 7: 2,891 faces in 2,165 meshes (verges, open space, every lot zone, surroundings ground, and the copied car and tree assets).
- **Fix:**
  - The export splits every face that isn't convex and planar into triangles: a constrained Delaunay triangulation in the face's own plane, corners mapped back, so points don't move.
  - Per-face data follows each face; convex planar faces (house quads) stay as they are.
  - It runs on every file written, library copies included: 8.9 s for seed 7.
  - check_scene fails on any face that isn't convex and planar, and `python -m neighborhood.mesh_faces SCENE` runs the same check alone (the presets' real runs use it).
- **At scale:** when one renderer is the target and another is the preview, export what both read the same way. For meshes, that's convex planar faces; don't leave triangulation to the reader. And a visual bug the preview can't show needs a numeric check (here, fan area against true area) that runs on every export.

### A curb "fin" standing at a T-junction corner (Dec 7)
- **Problem:** in Isaac, I saw a thin white wedge standing along a T-junction's corner, next to a drive and a sidewalk.
- **Measured:** no Streets or Yard SOP prim stood above a curb's 0.15 m, so it wasn't a tall piece. The ground pieces on seed 7 held 67 long "spikes" (outline vertices turning back under 10° with arms over 10 cm); `Verge/Road_011/Curb` had one 5.49 m long, ~1 mm wide, all three vertices on the pavement edge, 2.6 cm from a curb return and 6 m from a junction. The Yard HDA's raise stood it up as a 15 cm wall one millimetre thick.
- **Root cause:** grid-snapped overlays (`lots.GRID` = 1 mm) leave zero-width tongues wherever two boundaries should coincide; they are valid polygons, so `check_ground` passed them. v1-yards found the same class independently (sub-mm slivers along paving edges rejecting grass-creep strips).
- **Fix:** one shared helper, `lots._open` (a mitred open at `SLIVER` = 5 mm, buffered in floating point and gridded once), applied to every ground piece; `check_ground` now flags sliver spikes and any gap wider than `SLIVER`. Seed 7: spikes 33 → 0 for 0.08 m² of 55,470 m².
- **At scale:** after any snapped boolean, remove what is narrower than the working precision, and check the invariant ("no feature thinner than X"), not only validity.

### Sweep 2.0 put every curb at the origin (Dec 7)
- **Problem:** the curb sweep in `nbhd::yard_layout` cooked 67,656 faces, every point at (0, 0, 0).
- **Measured:** a toy line and square swept correctly with every one of our settings; fresh sweeps on the real runs, adding settings one at a time, collapsed exactly when `attribsfrombackbone` or `attribsfromcrosssection` held anything but its default (even an empty string). Repeated twice in one process: deterministic.
- **Fix:** both fields stay at their defaults (which copy point attributes only); the runs' name, zone, surface, lot_id and Cd ride through as point attributes (Attribute Promote before and after the sweep), and the runs' own `grime` is deleted first so the sections' grime wins.
- **At scale:** when a node misbehaves, bisect its settings on the real inputs in a throwaway network, one change per cook, and print counts and a sample point, not only the bounding box (an empty and a collapsed result both read (0, 0, 0)).

### A curb lying across the road at every map exit (Dec 7)
- **Problem:** perf found a 15 cm curb across the road where seed 7's east road leaves the map (`Verge/Road_002/Curb` along x = 300).
- **Measured:** every one of 150 map-edge road ends on 30 plans exits at a slight angle (up to 17.8°, the arterial); 77 curb or gutter runs lay along the map edge, the longest 6.2 m.
- **Root cause:** the road surface was swept with square ends. Between a slanted square end and the map edge lay a wedge of verge, and the verge's curb (the band beside the road) ran along the road's end.
- **Fix:** `streets.surface_points` runs an exit's centreline on past the edge (its reach × (1 + tan of the exit angle)); `lots.road_surface` and the verge bands sweep it and are clipped to the map, so the road meets the edge flush. 77 → 0 runs along the edge; `tests/test_map_edge.py`. In Houdini the Streets ribbon is written run past the edge and cut by four Clip SOPs (`scripts/edits/streets_map_clip.py`); a Python SOP then sets every ribbon point to `grade.road_z` at its own position (a sweep keeps each cross-section level at its centreline's height, so one side of a slanted exit sat up to ~16 mm off the ring extensions).
- **Then: the reserve stays put.** Running the road reserve on past the edge too changed lots on 8 of 30 plans, by up to 3,100 m², far from any exit: lots are placed one after another, so one small change at an exit re-lays every lot after it. The reserve keeps its round ends, which reach past the road's flush end for exits under ~50°; the test fails if the road ever reaches a lot.
- **Then: lanes off the pavement.** With the road cut at the edge, the traffic checks failed on all 30 test plans: a lane is the centreline offset sideways, so at a slanted exit one lane ended d·tanθ past the edge (up to 31 cm, off the pavement) and the other stopped short of it. Lanes and painted lines at exits are now offset from the centreline run past the edge (`streets.run_past_edge`) and cut at it (`within_map`), so each ends exactly on the edge line, where the off-map turnaround and the ring's road extension start. The 37 mobility/motion tests that failed on the edge cut pass again with this and the ring-extension fix (each extension starts back inside the map by the slant + 0.5 m and is cut by the map box: 30 plans, overlap 0, gap 0).
- **At scale:** with sequential placement, any change to the reserve or the order is a whole-plan change; measure the lot diff on many plans before touching either.

### Notches where curb returns met the road edge, and sidewalks ending in wedges at corners (Dec 7)
- **Problem:** the seed-7 export failed its own checks: Road_001's gutter folded (10 faces flipped), and curb and shoulder footprints ran over tolerance. Separately, I saw sidewalks at junction corners end in sharp, grass-bound wedges short of the corner instead of wrapping round it.
- **Measured:** 1,890 notches over 30 plans (a step under 10 cm between two sharp turns in the paved outline; median 2.5 cm, max 9.6 cm), 1,869 where a return met a road edge and the rest at road-joint discs. Each step made a swept run turn ±90° within less than its section's width: the fold. Sidewalk polygons near junctions had 83 (mainline 7) and 91 (older 5) tips under 35°, at T and cross corners and at bends.
- **Root cause (notches):** a return was the closing of the two roads (grown, then shrunk by the corner radius) minus the roads, then opened by 2 cm to drop the closing's hairline slivers. The opening blunted the fill's thin tangent tips, so the fill stopped short of the road edge. A joint disc's chords dipped inside the road edge the same way. Snapping the closing to the roads (shapely.snap moves vertices onto vertices, not onto segments) left 232; the 1 mm grid left needles wherever a fill's point lay part way along a road edge.
- **Fix (notches):** `streets._fillets` builds each return from the roads' own outline: the circle's centre is the concave corner of the roads grown by the radius, refined to lie exactly r from one contact on each leg (curved legs: the pair that keeps the circle clear of the whole outline). The fill runs along the outline's own vertices between the contacts and back round the arc. A bend's outer corner is a sector from the two road ends' cap corners, replacing the joint disc. `lots.road_surface` gives each road a vertex where a fill meets it (snap to the fills' points), so the gridded union shares that side exactly. 30 plans: notches 1,890 → 1; same lot count everywhere, 508/2,129 lots shift (median 0.011 m², max 3.8 m², corner lots).
- **Root cause (wedges):** each road, in id order, took all the verge within its reach (a round-ended buffer of its centreline). That boundary is a straight line or a circle, while the sidewalk follows the curved pavement, so they crossed at a shallow angle: a wedge on both sides of the cut. A round end also reached past a bend into the next road's verge.
- **Fix (wedges):** `street_edge.corner_claims` hands each corner's verge, cut on the corner's two normals (centre → each contact), to the road whose side has a sidewalk there. Where the next road's side has none, the wrap carries on along it to its crossing and ends square at the existing end-of-sidewalk ramp. Roads then take their own verge with square ends, round ends only for what nobody reached. Sharp sidewalk tips near junctions: 83 → 0 (mainline 7), 91 → 0 (older 5). `streets.mouths` gives the chord across each arm between its two contacts, for stop bars and crosswalks.
- **At scale:** build shapes that must meet from the same vertices rather than boolean them and clean up; and cut shared land along lines normal to the thing both sides follow, not along each side's own reach.

### The road-edge gate: lost corners, folded sweeps, ramps on drives, slanted ends (Dec 7)
- **Problem:** the final gate on the street-edge branch failed four ways. A car turn left the pavement (mainline 17 sweep). Gutter sweeps had flipped faces and a curb return was missing from USD (seed 8). A hedge sweep raised a GEOS error (mainline 3). Ramp and shoulder footprints missed their plan areas (seed 8, postwar 4). Preview also cooked the full curb sweep.
- **Root causes, measured:**
  - **Lost corners:** a fillet's first guess at its centre (the grown outline's corner) is ~1 cm off on curved legs. A 1 cm contact gate, and a refinement locked to its first segments while the true contact slid along the curve, silently dropped 25 corners on 30 plans. A notch count can't see a fill that isn't there.
  - **Folds:** a section swept round a vertex turning by θ overshoots it on the inside by (its reach across) × tan(θ/2). That's 22 mm for the 0.45 m gutter at a return's 5.6° arc step, and stations a few mm from an arc vertex folded the faces back. A first fix assumed half the reach and missed the 11.2° turns.
  - **Ramps on drives:** ramps were placed from the network alone, before drives existed, so 24 on 17 of 30 plans sat on a drive's lowered curb.
  - **Slanted ends:** a curb or shoulder is swept with square ends, but where a drive crosses the verge at a slant, its plan piece ended on the slant (a triangle missed or overshot, up to 2.5× tolerance).
  - **Hedge:** rounding to 0.1 mm put two vertices on one point, and a zero-length segment has no direction.
  - **Preview:** the curb edit script wired its build straight into OUT_yards, past preview_mode's switch.
- **Fix:**
  - **Corners:** a 5 cm candidate gate, refined exactly. A contact may slide along its own leg, and two guesses on one circle give one fill. A test now checks every junction's count against the network (T 2, crossing 4, bend by its turn), so a missing fill fails.
  - **Folds:** each turning vertex keeps its own overshoot clear, the smaller of two crowded turns is dropped, and joints slide up to 10 cm. Folds on 6 plans: 73 → 0.
  - **Ramps:** the ramps stage follows the placements and keeps 1 m off drives; a blocked crossing slides out along its arm, both sides together. 30 plans: 22 slid, 16 crossing sides now have none. That's the baseline for keeping drives back from corners.
  - **Sidewalk scraps:** pieces shorter than a ramp beside its landing are grass.
  - **Swept pieces:** each is its run's square-ended band.
  - **Hedge:** repeated vertices are dropped.
  - **Preview:** the edit script feeds the switch's full-build input.
- **At scale:** a test that counts defects can't catch a missing part; also test that every expected part exists. Derive tolerances from the geometry that fails (overshoot = reach × tan(turn/2)), not from one observed case. And a later stage's footprint must be what the earlier plan says it is: the plan should own the exact shape that gets built.

### Stone ranches had no garden beds (Dec 7)
- **Problem:** every stone ranch came out with no beds (seed 7: 0 of 21), so no plants by the door.
- **Root cause:** ranch beds reach only `bed_reach` either side of the door, so `yards._beds` clipped each front wall line to a circle round the door with `_inter`. `_inter` keeps only polygons, so the clipped line was always empty and the wall was skipped.
- **Fix:** clip the line with a plain line intersection. Every ranch now has beds (seed 7: 21 of 21); a test asserts ranches are among the planted styles.
- **At scale:** a helper that filters by geometry type silently drops other types. Check the result type when a helper's name doesn't say it.

### Garden beds measured full but read empty (Dec 7)
- **Problem:** after the beds rework, lush beds measured 72% covered from above, yet from the street they read as separate plants with mulch between them. Making foundation shrubs taller didn't change the read.
- **Root cause:** spacing and coverage both used each plant's bounding crown, a full disc as wide as the plant. Most downloaded meshes are see-through (leaf cards, open twigs). Rasterising every variant's triangles shows how much of its bounds each mesh covers (top / side): hydrangea 0.84 / 0.67, euonymus 0.65 / 0.83, rose 0.52 / 0.38, searsia 0.27–0.39 / 0.24–0.29, the low mound shrub 0.04 / 0.09. Weighted by that, the same beds were 30% covered from above and 41% in a front view.
- **Fix:**
  - Each variant's measured fill (`plant_models.mesh_fill`, top and side) is stored in the library: `build_plants` records it, and `scripts/build/measure_plant_fill.py` measures already-built variants.
  - A kind is dense when both fills reach 0.5. Rose passes from above but not from the side, and a formal row of it rendered see-through, so the side counts too.
  - Dense rounded kinds (hydrangea) make the foundation groups and two mass layers, each spaced on its own by effective crown (radius × √fill).
  - The dense upright kind (euonymus) stands at corners and bed ends, and forms the clipped formal row.
  - See-through kinds (rose, searsia, fern, the small shrubs) are planted as one texture group per bed.
  - Result, seed 7: fill-weighted coverage 30% → 77% from above and 41% → 79% in front view, for 40% more plant instances.
- **At scale:** a bounding volume says where a plant is, not how much of the view it hides. Measure coverage on what renders (the mesh, or a rendered mask), from the views that matter, and keep the number with the asset so layout can use it.

### Creep crashed a yard on a waved drive edge (Dec 8)
- **Problem:** on a 580 × 406 m map, mainline seed 70 and older seed 45 failed in `yards._same_pieces` with GEOS "side location conflict".
- **Root cause:** the neck check opens the paving by the neck width (a mitred erode, then dilate) to find paving that is already narrow. A drive edge waved by an earlier creep pass (3 cm zig-zags every 6 cm) eroded to a polygon with a thin tooth: a 7 mm edge between two 35° corners. GEOS returned that tooth's mitred dilation as two shells, one nested in the other: each part valid, the whole invalid. The difference with it then failed. The line was a copy of `lots._open` without its last step, a gridded union of the parts.
- **Fix:** the check calls `lots._open(pave, neck)`. Paving on seeds 1–5 of every network is unchanged (0 of 1,728 zones differ). A test covers both plans. Round joins also fixed the crash, but a disc can't fill a rectangle's corner, so every paving corner counted as narrow (997 zones changed, and the narrow-neck test failed).
- **At scale:** when a geometric step exists as a helper, call it rather than inlining its buffers: the helper's last step is often the one that handles the hard case.

### Cloud cover that jumped for some seeds (Dec 7)
- **Problem:** `cloud_cover` 0.3 gave 29% of the sky behind cloud on most seeds but 40–46% on others; 0.9 gave 100% on all.
- **Root cause:** two things. (1) Near the horizon a pixel's footprint on the cloud ceiling is wider than the largest noise octave, so the anti-aliased field is exactly 0 across whole rows: a big block of ties in the quantile, so the cut landed either side of it. (2) The thin cloud filling the gaps as cover rises (c⁴) passed opacity ½ by 0.9, so every gap counted as cloud.
- **Fix:** unresolved pixels hold opacity = `cloud_cover` (the expected value of a mix they can't resolve) and the cut is found over the resolved rows only; the gap fill is capped at opacity ½. Coverage now within 0.04 of `cloud_cover` on 8 seeds (`test_coverage_tracks_cloud_cover`).
- **At scale:** anything thresholded after filtering needs a rule for the samples the filter flattened; check it across seeds, not one.

### A live night switch crashed Isaac Sim (Dec 8, isaac-agent)
- **Problem:** `set_time_of_day at=night` on an open seed 7 in Isaac Sim 6.0 (rented L4) killed Kit. It segfaulted in `librtx.hydra.so` on a USD-notice worker thread, mid-stream, while I was watching.
- **Measured** (in the one Isaac container on the box, a copy of seed 7 opened fresh before each try; the live change applied with `refresh_layers`, 60 frames rendered, then a liveness check; GPU memory logged every second):

  | applied in place | tries | crashed |
  |---|---|---|
  | environment.usda, one edit kind each (values, sky texture, /World primvars added, Moon added, Sun removed) | 10 | 0 |
  | environment.usda, the full 3 PM → night switch, and Sun → Moon in one batch | 8 | 0 |
  | scene.usda only (the exposure) | 2 | 0 |
  | **both: the real call** | 8 | **4** |
  | both, the exposure applied a few frames after the layer edits | (in the 8 above: 2 of 4) | |
  | **both, with the fix (root layer not synced)** | 8 | **0** |

  Not memory: 19.0–19.5 of 23 GB just before every crash, and no `OUT_OF_DEVICE_MEMORY`. Every crash log, and only those, has RTX's `Invalid USD RenderProduct Prim: /Render/OmniverseKit/HydraTextures/omni_kit_widget_viewport_ViewportTexture_0`, then `Unable to find RP Prim from previous update pass!`, then the segfault.
- **Root cause:** `refresh_layers` synced every rewritten layer to its file, the root layer (`scene.usda`) included. In Kit the open root layer also holds what Kit authors at runtime, the viewport's render product under `/Render`, which the file doesn't have, so the sync deleted it. RTX then renders into a render product that no longer exists. A live change only ever rewrites the root layer's render settings (`customLayerData`). Disproved on the way: prim adds and removes (a stable prim set, so a change would be attribute-only, was proposed), and a same-frame race with the exposure change (sequencing them didn't help).
- **Fix:** `layer_sync.refresh_files` never syncs the root layer: it reads the rewritten file's render settings and Kit applies them, as on open. Test: an open root layer's runtime `/Render` prim survives a live change. Also: `agent_up.sh` keeps a crashed container's log in `~/isaac/logs` (the first crash's log went with `docker rm`), and `open_scene` no longer reports a scene it didn't open (Kit's "UsdContext busy" at startup).
- **Then a second crash, through the real agent path:** with the root layer fixed, night → 3 PM ran out of GPU memory (`ERROR_OUT_OF_DEVICE_MEMORY`, segfault in `librtx.scenedb`). Traced at 4 Hz: 19.2 GB → 22.5 GB (the L4's limit) within ~1 s of the live edit that adds the Sun. Opening the same scene at 3 PM needs 19.2 GB in all, so it is the live addition of a light that costs RTX ~3.3 GB at once, not the light. The probe had only ever gone 3 PM → night, so it missed this.
- **Fix 2:** `refresh_layers` first does a dry run on copies (`layer_sync.structural_changes`). A change that adds or removes prims (the sun or moon at sunrise and sunset) reopens the scene from its files and puts back the view: the prims the agent hid, and the camera. Value changes (the hour within the day or the night, clouds, a lens) stay in place. Traced: a reopen frees the old stage (down to ~3 GB), loads again, peaks at 21.4 GB briefly, and settles at 18.9 GB. Five live changes in a row (3 PM, night, 3 PM, night, clouds) all survived, at ~20 s for each reopen and ~1 s in place.
- **At scale:** a file is not the same thing as the open layer it came from: the host app writes into open layers, the root one especially. Sync only the layers you own, and only what you changed. Measure a live edit's GPU memory peak, not just the steady state: on a card that a scene nearly fills, the transient is what kills it. And when a crash is intermittent, count it: one survivor proves nothing (the first full-switch probe survived, which pointed at the wrong layer).

### Skinned walkers slid their planted foot through every turn (Dec 8)
- **Problem:** `test_skinned_feet_keep_pace_in_a_scene` failed on main after #93 (Person_001's planted foot slid 0.17 m/s, against 0.15). #93 changed no people code; it moved a front-walk corner into the test's 4 s window.
- **Measured (seed 7, 3 skinned walkers × 30 s, per frame):** on straight walking the planted foot slides 0.12 m/s, before and after #93 (clip and stride stay in sync). Turning, it slid 0.17 m/s at 0.3–1 rad/s, 0.25 at 1–1.5, 0.33 at 1.5–2, 0.63 at 2.5–4 and 0.88 above 4. Walkers took front-walk corners at full pace: 4–8 rad/s at the peak, on every walker of seeds 1–4. Capping the turn rate at 2 rad/s (the first fix) left the total slide while turning unchanged (3.51 m → 3.52 m): a slower turn slides at a lower rate for longer.
- **Root cause:** the walk clip strides straight, in place, and the person's root turns it about the hips. A planted foot then swings round the hips by (its offset from the root) × (the angle turned), whatever the speed or the corner's radius.
- **Fix:** (1) While walking, the root also moves so the planted foot stays put: `people_models.pivot_offsets` adds c' = −θ' · J f (f is the planted foot's offset, from a per-avatar table of the walk clip, `foot_table`), eases back to the path at 0.03 m/s, and is solved over laps so the loop stays seamless. The offset goes on the skinned body (its SkelRoot, sampled every frame: a stance lasts ~0.35 s, 3–4 motion keys); the person prim, its collider and the manifest stay on the planned path. The offset stays under 0.22 m (32 walkers), inside PERSON_RADIUS of the planned path. Turning slide is now 0.15 m/s at every turn rate, total 2.70 m. (2) Walkers slow through tight corners so they turn no faster than `motion.YAW_MAX` (2 rad/s), and the end turn-rounds take `TURN_PAUSE` = π / YAW_MAX. Pace is solved on a grid of distance *walked*: an outside corner's arc sits beside a single base point, so knots in base distance could not pace it.
- **At scale:** an in-place locomotion clip needs foot locking wherever the root turns. Here it's done analytically from the clip's own foot track; a production rig would use IK foot locking or turn clips. Test foot slide over whole loops, split by turn rate: a fixed window passes or fails on whichever corner it happens to contain.

### Walkers stood still for a minute, then jumped (Dec 8)
- **Problem:** one walker (seed 1, while the turn pace was being built) held still at the far end of its walk for the time it takes to walk 63 m, then jumped and walked on.
- **Root cause:** `motion._walked` maps each sample of the line walked to the base distance beside it by projecting it onto the nearest point of the whole base line, then keeps the result non-decreasing. Where an out-and-back route comes back within a metre or two of itself, the nearest point belongs to the later pass, and once the running maximum takes it, the samples between are stuck. On main: 1 of 727 walk paths built over 15 plans.
- **Fix:** `_locate_along` searches the base only a little past the previous sample (2 × (KEEP_RIGHT + CORNER_REACH) plus the sample spacing), and further only when nothing there is close enough (an inside hairpin). 0 of 800 walk paths jump now. `test_a_walked_line_is_located_on_the_pass_it_walks_beside`.
- **At scale:** map a path onto its centreline by walking along both together, never by a global nearest point: a route that comes near itself breaks the nearest-point map.

### A live cloud change turned every frame black (Dec 8, GPU session)
- **Problem:** filming the agent clip "Make it cloudy" (`set_time_of_day {"cloud_cover": 0.7}`), every pixel went to 0 the moment the change landed, and stayed black: the clip's render product and the agent's own viewport capture alike. Kit logged "Attempted to get value of type 'float' from empty VtValue" three times. Dusk and night use the same path.
- **Measured (seed 7, Lot_0001 Drive, fresh container each, mean RGB):** the agent's layer sync of `environment.usda` alone: 91.7 → 0.0, still 0.0 after 4 s; the exposure settings were not needed. The six new values (dome intensity and texture, sun angle, intensity and transform, haze colour) set one at a time: never black, ending at 81.5. Not specs Kit adds to the open layer (0 found), not the `Sdf.ChangeBlock` (black without it), not timing (all six back to back with `.default`: 81.5). The same six back to back with `SetInfo("default", v)`, as `layer_sync._sync_info` wrote them: 0.0.
- **Root cause:** `SdfSpec.SetInfo("default", <Python float>)` in Kit 110's USD (0.25) keeps the value as a double on a `float` attribute; RTX's typed read of the light's intensity or angle fails and the lights go out. The typed setter `AttributeSpec.default` casts to the attribute's type. (Isaac Sim 6.0's build; the Mac's pxr casts either way, which is why the Mac tests passed.)
- **Fix:** `_sync_info` writes an attribute's value with `dst.default = src.default`; every other field still goes through `SetInfo`. Tests: `test_sync_layer_matches_the_new_file`, `test_sync_layer_writes_values_through_the_typed_setter` (both fail on the old code).
- **At scale:** write USD values through the typed API, not the generic field setter: the generic one skips the cast, and a renderer reading by type sees nothing. Test the live path in the host application: here the bug existed only in Kit's build of USD.

### Holes in the ground beside beds and walks (Dec 8)
- **Problem:** the merge-train export gate failed on infill_small_lots: "8.3 m² of the map has no ground surface" (tolerance 5). Seed 7 was close behind at 4.2.
- **Measured:** 8,252 slivers, none over 0.06 m², most along Beds|Walk and Beds|Drive edges. Splitting faces (#106/#113) didn't cause them: on the Dec 7 exports from before the split, `split_folder` left the gap unchanged (2.44 and 1.87 m²), and the walk's triangles tile its ring exactly. The holes were already in the Python yard plan: 30.9 m² of lawn crumbs over 1,694 pieces, 3.75 cm median width.
- **Root cause:** opening the beds (`buffer(-h).buffer(h)`, h = 0.3 m) rounds each bed corner. Where the corner sits against the walk or drive, the lawn left there is cut off from its lawn: a crumb of ~0.02 m², under MIN_PIECE. `_zones` dropped every piece under MIN_PIECE without giving it to anyone, so each crumb became a hole. It also dropped small pieces made by cutting a holed zone (0.13 m²). The v2 walk strips and curved beds (#96) made these corners common. `check_yards` compared only total areas (0.5 m² a lot), so it never saw ~0.1 m² a lot.
- **Fix:** `_give_crumbs` gives each crumb to the zone it shares the longest edge with (ties: zone order), among the zones it actually joins (the union piece overlapping it most is at least MIN_PIECE), so the zones tile the lot by construction. Three gridding traps on the way, each found by the seed sweep: a neighbour met only within the 1 mm grid keeps the crumb a separate piece (a drive "in 2 pieces"); the gridded `_inter` snaps a 1 mm band to zero area (so the shared edge is measured unsnapped); and a gridded union can re-snap a 1 mm cell elsewhere, or move the edge a test point sits on (so joining is judged by the piece overlapping the crumb). A crumb with no zone neighbour is still dropped, and `check_yards` now reports any land no zone or the house covers, wider than SLIVER. `_zones` keeps every piece a hole cut makes. In-lot gaps are now 0 on infill, seed 7 and bryn_mawr_default (they were 33.8 m² on infill).
- **At scale:** an overlay that discards anything should give it to a neighbour, never to nobody. Check tiling with an opened difference, not an area total: many small holes hide inside a total's tolerance.

### Night in Isaac with no lights: a stale export under a live time change (Dec 8)
- **Problem:** at 9 PM in live Isaac Sim, no lit windows or streetlights, only a dark sky.
- **Measured:** the time inputs on `/World` were right (`night_scale` 1, `night_dark` 12.1), but 0 meshes were bound to `/World/Looks/Night/Glow`; all 1,528 window-glass meshes were on Matte. A 7-panel probe stage showed the Glow material resolves its primvars in RTX through every authoring path we use (on the mesh, a parent, `/World`, an instanceable root).
- **Root cause:** the scene on the GPU machine was exported before the night system merged (#98). Its geometry layers dated from Dec 7, 9:48 PM; the agent's live `set_time_of_day` had rewritten only `environment.usda`, `scene.usda` and `manifest.json`, so it authored night inputs that no material read.
- **Fix:** re-export. A fresh export from main lit up in Isaac: 498 of 1,528 windows lit at 9 PM, warm 0.75/0.58/0.30 sRGB and cool LED 0.63/0.65/0.71, 0% clipped; open 151 s, first lit frame ~200 s. Guard: `set_time_of_day` already detected a scene without Glow (`live.has_night_lights`); it now returns that as a top-level warning, first in the reply, and the agent tells the user (#104).
- **At scale:** a live tool must check that the scene supports what it is asked to change, and say so, rather than silently author inputs nothing reads. Scenes on remote machines should carry the generator version they were built with, checked on open.

### Tree canopies read dark from below (Dec 8, GPU session; not fixed)
- **Problem:** in security frames, trees seen from below were near-black: tree pixels were 34× darker than lawn (median).
- **Measured (Isaac, 3 PM sun):** a vertical card seen from behind and below is ~12× darker than from the sun side, for our leaf material and for a grey 0.18 card alike. So the leaf colour itself is right (calibrated albedo ~0.12); the rest of the 34× comes from a dense crown shading itself.
- **Root cause:** leaves use UsdPreviewSurface, which can't transmit light. A leaf's underside is lit only by sky through gaps in the crown, never by the sun shining through the leaf.
- **Fix (planned, not done yet):** a translucent leaf material (MDL thin-walled transmission) in place of UsdPreviewSurface for leaves.
- **At scale:** foliage needs a transmissive material in the target renderer; check it from below, where cameras under trees see it, not only from the sun side.

### Trees took 16.5 GB of GPU memory in Isaac (Dec 8, GPU session)
- **Problem:** seed 7 used 20.0 GB of the L4's 23 GB (`nvidia-smi` median, fresh container, 1280 × 720). A live dusk → night change adds a transient of a few GB, enough to run out.
- **Measured:** Isaac itself with an empty stage, 2.0 GB; the map's trees, 16.5; surroundings (PointInstancers), 0.26; homes, 0.17; the rest, ~1.4. Probe with 200 oaks: as exported, 7,158 MiB; the same without the per-tree tint (label kept), 2,081; one tree, 2,081; empty stage, 1,974.
- **Root cause:** each instanceable tree root carried its own `leafTint` primvar. RTX shares an instanceable prototype's geometry only when nothing below the label differs per copy, so every tree got its own copy (~26 MB per oak). Labels don't break sharing.
- **Fix (#117):** each tree's tint snaps to one of 4 looks per model (the random streams are unchanged). Each (model, look) is a class the trees reference, with the tint inside the shared model, and tree roots carry no primvar. Seed 7: 816 trees → 36 prototypes, all labelled. After: 3.9 GB in all, trees ~0.33 GB, the `tree` label on 10% of a frame, the trees unchanged side by side. The first open took 302 s against 126 s, likely a one-time shader compile for the new looks (unconfirmed).
- **At scale:** per-instance variation belongs in a small set of shared variants, not in values on each instance. Measure GPU memory by layer in the target renderer early: the file sizes showed none of this.

### Three Karma renders at once hung (Dec 8, website asset sheets)
- **Problem:** three asset-sheet jobs ran side by side (`heavy.sh`, one husk each). All three stopped on one tile at about the same time and sat there 17–28 minutes, on tiles that take ~20 s each.
- **Measured:** `sample` on a stuck husk showed its main thread asleep in `UTnap` inside `hdRender::render`, waiting for the render, with the worker threads idle in the work queue. Killed and run one at a time, every render finished in normal time (53 of them: tiles ~20 s, houses ~60 s; none hit a 3-minute cap).
- **Root cause:** not found. Concurrency is the trigger; whether it is a render-licence wait or thread oversubscription wasn't tested.
- **Fix (working rule):** render with Karma one husk at a time until the cause is understood, with a hard per-render timeout (`pr_media.render(timeout=…)`; its default, 30 minutes, is too long to notice a hang).
- **At scale:** a farm needs a per-render timeout sized to the expected time and a check that it actually fires; a hung renderer looks like a slow one until something measures it.

### A porch post in front of the front door (Dec 14)
- **Problem:** a render of seed 7 showed a porch post standing in the walk to lot 59's front door.
- **Measured:** sweeping the door's width straight out across the porch, 514 of 1,089 porches (47 %, seeds 0–19 on all three road networks) had a post in it. That is every porch with 3, 5 or 7 posts.
- **Root cause:** `houses._posts` spaced the posts evenly along the whole porch front and never looked at the door. The clapboard colonial's door is centred on its porch, so any odd post count put the middle post on the door's centreline. The railing already left a gap for the walk (`RAIL_DOOR_GAP`), so the post stood alone in that gap. `check_houses` checked the door's wall and landing but not the porch in front of it.
- **Fix:** one door bay (`_door_bay`: the railing's opening, `RAIL_DOOR_GAP` either side of the landing) is shared by the posts and the railing. There is a post at each porch end and one either side of the bay. Each side is filled in at most `POST_SPACING` apart, and the railing runs from post face to post face. `check_houses` now fails a post that crosses the door's width swept out to the porch edge (`_door_opening`), so the export refuses it. After the fix, 0 of 1,089 porches are blocked.
- **At scale:** lay repeated elements out around the functional openings, not just evenly over a length. Check the opening itself, not only the element's spacing.

### Door cameras behind their own coach lights (Dec 8 GPU session; fixed Dec 28)
- **Problem:** Isaac showed Lot_0046's front-door camera with a coach lantern half a metre in front of the lens, filling about a third of the frame. On seed 7, 119 of 270 cameras had more than 5% of the frame blocked within 1.5 m.
- **Root cause:** the camera planner tested its mounts against walls, roofs, porches and yard solids, but not the facade kit (windows, doors, coach lights) or the house's detail shells. And the clear-lens test only asked how near the nearest solid was. A lantern 0.51 m away passed the 0.5 m minimum while taking a third of the view.
- **Fix:** every kit item the facade places is now a solid, built from its own parts, with no list of names. A mount is also rejected when more than 5% of the frame is blocked within 1.5 m, and the search moves on (lower, turned, the other side of the door). Two traps along the way. One box per piece made every door a 10 cm slab, as deep as its knob, so it became one box per kind of part. And a 16 × 9 ray grid in the planner missed 17 of seed 7's 23 cameras that a 64 × 36 grid caught, so the planner and the analysis script now share the 64 × 36 grid. Culling triangles outside each camera's frustum keeps that at 9.9 s CPU for seed 7's cameras (3.1 s before the fix).
- **At scale:** test placements against everything the scene actually builds, and measure how much of the view is blocked, not only the nearest distance. Plan with the same rays you measure with: a coarser check in the planner quietly passes what the report flags.

### Striped sides on every lawn and curb (Dec 29)
- **Problem:** a close render showed the side of the grass strip, where a driveway cuts through it, as vertical stripes instead of grass.
- **Measured:** seed 7 with fewer trees: 13,394 sides of verge, sidewalk, shoulder and concrete curb edges (26 meshes) had their texture stretched more than 2.5 times.
- **Root cause:** ground texture coordinates are world XY, laid on from above. The side of an edge has no width from above, so its whole height drew one line of texels. The checks only asked whether a mesh had coordinates, not whether they fit.
- **Fix:** `usd_looks.unfolded_xy` folds each side out flat from its top edge, so the texture runs over the edge at its own scale. Meshes with sides carry their coordinates per face corner, as house walls do; flat ones are unchanged. `look_problems` now fails an export with a stretched side. After: 0 stretched, +2% on `dressing.usdc`.
- **Then: 9 leftovers in other neighborhoods.** The Houdini tests export other settings, and the new check failed three of them, each time on a few sides only centimetres high. Three causes: (1) sides folded out by their height, right only for an upright side, and curb faces that lean back under their edge came out stretched 2.5 to 3 times: they now fold by their length down the slope; (2) the export splits bent faces (`mesh_faces.split_folder`) after the ground is dressed, so the new triangles kept coordinates made for the old face: `usd_looks.refold_ground` lays those meshes again after the split; (3) an upright sliver 4 cm high and 2 m long has no steep edge to hang from: it folds from its own highest corner. After: 0 stretched sides on the suite's exports. My first recheck missed (2) and (3) because it recomputed the coordinates instead of reading the ones in the file.
- **At scale:** check texel density on the exported mesh, not only that a UV set exists. A projection is only right for the faces that face it.
