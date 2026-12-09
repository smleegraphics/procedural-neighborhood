# Research

Prior work behind each design decision, with sources. **What we decided lives in `PLAN.md`**; this file records why, so the reasoning can be defended in review and cited in the write-up.

Collected Dec 4, 2026 from papers, SideFX and NVIDIA docs, and forums. Forum reports are secondhand; anything marked *unverified* was not confirmed against a primary source.

| Topic | Outcome | Plan |
|---|---|---|
| [Overall pipeline](#1-overall-pipeline) | Standard road → block → lot → building order | §3 |
| [Street layout](#2-street-layout) | Superblocks + street patterns; WFC rejected | §4.1 |
| [Road geometry in Houdini](#3-road-geometry-in-houdini) | 2D polygons in Python, Houdini adds height | §4.1 |
| [Lots](#4-lots) | Frontage strips, our own code | §4.1 |
| [Houses](#5-houses) | Boxes + roof per box + split-grammar facade + kit | §4.2 |
| [Placement](#6-placement-of-cars-people-props) | Structured Domain Randomization | §4.3–4.5 |
| [Sky and time of day](#7-sky-and-time-of-day) | Karma Physical Sky baked to the dome | §4.7 |
| [Isaac Sim people and capture tools](#8-isaac-sim-people-and-capture-tools) | Optional extras only | §4.5, §10 |
| [Comparable projects](#9-comparable-projects) | Our scope matches; security-camera angle is new | §1 |
| [Bryn Mawr street map check](#10-bryn-mawr-street-map-check) | Framework fits; added flag lots and green blocks | §4.1 |

---

## 1. Overall pipeline
- **Standard order:** road network → blocks → parcels → buildings (Parish & Müller 2001; Vanegas et al. 2010 survey). We follow it, and the write-up names it.

## 2. Street layout
| Approach | Notes | For us |
|---|---|---|
| L-systems with global goals (Parish & Müller 2001) | Grows roads from rules | Tuned for cities; hard to control |
| Tensor fields (Chen et al. 2008) | Organic, flowing networks | Strong but slow to build; parked in `IDEAS.md` |
| Hierarchical growth (Beneš et al. 2014) | Main roads first, then local | **The idea we use:** arterial + collectors, then local patterns |
| Wave Function Collapse tiles | Local tile rules | **Rejected:** uniform tile size, weak global coherence (loops, connectivity), grids read as wrong for suburbs, too few blocks for WFC to help |
| Real street data (OpenStreetMap; SideFX OSM Import; CityEngine) | Industry pattern: real layout + procedural content | Kept as a second mode (cut list #4) |

**Why superblocks + patterns:** real suburbs were built one development at a time, so each block has one coherent pattern (cul-de-sacs, loop, crescent, grid fragment, estate) inside a frame of older main roads. Real suburbs are mostly T-junctions, which grids and warped grids don't give.

## 3. Road geometry in Houdini
| Approach | Strengths | Weaknesses for us |
|---|---|---|
| SideFX Labs Road Generator | Off the shelf, OSM-ready | Forum: intersections don't resolve, straight segments collapse, intersection piece not editable |
| Sweeps + solved intersection patches (Dokai "Complex Roads", Nick Owens, Intersection Stitch SOP) | Lane-aligned UVs, precise markings | Intricate intersection solving: biggest rabbit-hole risk |
| **2D polygons (GIS / CityEngine style)** | Intersections, cul-de-sac bulbs and curb returns fall out of the union; blocks fall out too | No lane-aligned UVs (suburban streets rarely have markings). Houdini's PolyExpand2D errors on intersecting curves, so we do the 2D step in shapely |
| Labs Lot Subdivision | Off the shelf | Not frontage-aware (as far as docs show) |

**Recipe we use:** buffer each centerline by its class width → union → closing (out by r, in by r; r ≈ 5–8 m) for curb returns → circle per cul-de-sac end → sidewalk ring outside the curb. Blocks = map minus roads and sidewalks. Houdini triangulates and adds curb (~15 cm) and sidewalk height, world-space UVs. Centerline sweeps only for linear detail (center lines, car lanes).

**OSM note:** width tags are rare (~1.3% of ways), so widths come from a per-class table, as CityEngine does.

## 4. Lots
- Standard methods: oriented-bounding-box splitting and straight-skeleton parcels (Vanegas et al. 2012).
- **We use frontage strips** along each street, cut at lot widths, because suburban lots face their street; leftover corners become woods or big yards. Better splitting for odd blocks is v2.

## 5. Houses
| Approach | Notes | For us |
|---|---|---|
| Modular kits placed by rules (SideFX "Procedural building from modules", "House generation with modular models", Project Titan) | Massing → floors → modules per slot | **Used** for windows, doors, shutters, chimneys |
| Split / shape grammars (CGA, Müller et al. 2006) | Facade → floors → bays → openings; one rule set per style | **Used**, as Python data |
| Roofs from the straight skeleton (Held & Palfrader 2016; Labs Straight Skeleton 2D) | Hip roofs over any footprint | Rejected: gables need post-processing; brittle on complex footprints |
| Roofs as rectangle primitives (Roof-GAN; ShellMaker 2026 *unverified*) | Residential roofs = a few gable/hip boxes; valleys form where they meet | **Used:** one roof per massing box |
| SideFX Labs Building Generator | Facade tool for tall buildings | Rejected: not for pitched-roof houses; reported breakage in Houdini 20 |

**Bryn Mawr / Main Line styles:**
- Stone colonial is the classic look (often symmetric, centre door, shutters, end chimneys).
- Tudor Revival is common (steep cross-gables, stucco and half-timber over stone or brick).
- Also Colonial Revival, shingle and clapboard, 1920s Cotswold-cottage revivals, and smaller post-war stone ranches (my Bala Cynwyd reference).
- Local stone: **Wissahickon schist**, grey-brown and micaceous, used across the Philadelphia suburbs from the 1700s to the 1900s.

## 6. Placement of cars, people, props
- **Structured Domain Randomization** (Prakash et al., NVIDIA, ICRA 2019): global settings → context splines (lanes, sidewalks) → objects placed along them. Beats uniform random placement for sim-to-real. Our zones and road graph are this structure; cite it in the write-up.
- Vehicles in sim content usually follow splines (SDR, CARLA-style traffic). We bake them along the road graph.

## 7. Sky and time of day
- **Hosek-Wilkie** is the standard analytic sky; Houdini 20.5's **Karma Physical Sky** implements it, paired with a distant-light sun.
- Omniverse has a native Dynamic Sky + Sun Study (`omni.kit.environment.core`), but it is runtime Kit state, not portable USD, and forum reports say it only works with some skies.
- **We bake the physical sky to the dome texture**, with the sun from a standard solar-position formula. The native Omniverse sky stays an option to test in Isaac Sim.
- **Karma's sky can't be baked (checked Dec 6, Houdini 20.5 help: `lop/karmaskydomelight`, `lop/karmaphysicalsky`).** It is a special dome light whose Hosek–Wilkie sky is evaluated at render time, with no bake option. Getting an image would mean a Karma lat-long render of the dome on every export.
- **v1 computes the sky itself (`sky.py`):** Preetham, Shirley & Smits 1999 (Perez distribution, turbidity fits, absolute zenith luminance in kcd/m²), turbidity 3 (a clear temperate day). Hosek & Wilkie 2012 is more accurate with the sun low but needs its coefficient tables.
- **Overcast:** CIE standard overcast sky, L(θ) ∝ (1 + 2 cos θ)/3 (Moon & Spencer 1942), blended in by `cloud_cover`.
- **Clouds and light:** Kasten & Czeplak 1980: global G = G0 (1 − 0.75 c^3.4), diffuse share 0.3 + 0.7 c². The 0.3 is replaced by our clear model's own share, so no cloud reproduces the clear sky.
- **Visible clouds (Dec 7, `sky.clouds`):** painted into the dome image, numpy only, seeded (`sky:clouds`).
  - *Where:* a flat ceiling at 1.8 km (fair-weather cumulus bases, ~1–2 km; WMO Cloud Atlas). Each pixel's ray meets it at `1.8 km / sin(elevation)`, so clouds shrink and flatten towards the horizon by perspective alone.
  - *Shape:* fBm value noise (Ebert et al., *Texturing & Modeling*), 6 octaves from 1.6 km to 50 m, lattice drawn from Python's Mersenne Twister (same on every platform). An octave fades out where a pixel's footprint on the ceiling is over ¼ of its wavelength, so far clouds don't alias. Pixels that can't resolve even the largest octave (below ~7° at width 2048) hold opacity = `cloud_cover`, the expected value of an unresolved mix.
  - *Coverage:* the field is cut at its solid-angle-weighted quantile over the resolved sky, so the fraction of sky behind cloud equals `cloud_cover` for every seed (measured within 0.04 over 8 seeds; overhead alone varies by seed, a few km of ceiling holding only a handful of clouds). Gaps fill with thin cloud (opacity ≤ ½) as cover → 1; at 1.0 it's a full deck whose texture averages to the CIE overcast sky (3:1 zenith to horizon).
  - *Light:* undersides greyer where thicker; a second lookup 300 m towards the sun measures the cloud between a point and the sun and dims its sunlight by Beer–Lambert (a gradient "bump" version first gave dark rings inside clouds); a Henyey–Greenstein (g = 0.6) term lights thin edges near the sun (silver lining); the direct part takes the sun's colour from Rayleigh (Leckner 1978) and aerosol (Ångström, τ = 0.1) extinction along the Kasten–Young (1989) air mass, so clouds go warm at dusk, and fades through civil twilight. At night clouds are a flat 0.85 × the night sky: faint, no sun term.
  - *Aerial perspective:* the scene's own haze (`haze_distance`, as the surroundings use) along the slant path to the cloud base, with haze thinning with height (aerosol scale height 1.2 km; typically 1–2 km, OPAC): contrast = exp(−1.2 km (1 − e^(−1.8/1.2)) / sin(elevation) / haze_distance). At the default 6 km: 84% overhead, 41% at 10°, 16% at 5°, so the band above the horizon fades into haze rather than a strip of small clouds.
  - *Units:* after compositing, the image is rescaled so ∫ Y cos θ dω over the upper half = π, as before: clouds move light around the dome but don't change sky_intensity, the ground illuminance, exposure or the lights. `cloud_cover` 0 skips all of it: today's clear sky bit for bit.
  - *Cost (Dec 7, M1 Pro under load ~90):* width 2048 needed (1024 blurred the cloud edges near the horizon, where a street camera looks). With clouds: image ≤ 0.4 s CPU + EXR ≤ 0.27 s (1.1–1.4 MB; a full deck 0.1 MB); clear: 0.1 + 0.22 s (0.4 MB). Wall time ran up to ~1 s at load 76–90. The sky's averages (`clear_sky_illuminance`, `sky_colors`) stay at width 1024.
  - *Limits:* static clouds; ground shadows don't follow cloud positions (uniform dimming); one layer, no towering cumulus or cirrus.
- **Dome orientation:** USD's lat-long has its pole on the dome's local +Y (UsdLux DomeLight doc, after OpenEXR). In our Z-up stage the dome is turned +90° about X. Renderers have disagreed on this, so it is probed in Isaac before we rely on it.

## 8. Isaac Sim people and capture tools
- **Replicator Agent (IRA 1.x, Isaac Sim 6.0):** NVIDIA characters, NavMesh, behaviour trees, YAML configs (breaking change from 0.x). The most native route for an Isaac shop, but a learning-curve risk for us.
- **Replicator:** randomizes lights, materials, poses and cameras at capture time and writes annotations (boxes, segmentation).
- **Our use:** scenes stay plain USD with baked animation. An IRA config and a Replicator capture script are optional extras (first on the cut list).

## 9. Comparable projects
- **ProcTHOR** (10k procedural houses, interiors), **Infinigen** (fully procedural, exports to Omniverse), **PeopleSansPeople** (synthetic people with automatic labels), **Epic City Sample** (Houdini-built city).
- Our scope and automatic labels match these. **Residential security-camera content has little prior art**, a modest differentiator.


## 10. Bryn Mawr street map check
A 15-minute structural check against OpenStreetMap (Dec 4), 3.4 × 3.3 km around Bryn Mawr. Numbers are indicators, not calibration: map coverage is uneven, and short driveways are likely under-mapped.

| Measure | Result | What it means for us |
|---|---|---|
| Junctions away from the map edge | 249 T, 46 four-way, 59 dead ends: **84% T-junctions** | Confirms superblocks + patterns over grids |
| Main roads | Lancaster Ave and Montgomery Ave run parallel, the railway between them; curving connector roads form blocks of ~400–800 m | Arterial + collectors framework fits |
| Pattern placement | Straight grid fragments near the town centre; cul-de-sacs and loops further out | Matches the pattern rules |
| Driveways (428 mapped) | Median 60 m, 90th percentile 110 m | **Gap:** deep lots behind the street-front lots, reached by long drives. Added flag lots |
| Large non-residential areas | Villanova 102 ha, Haverford 77 ha, Bryn Mawr College 38 ha, parks, woods | **Gap:** added green blocks |
| Sidewalks | ~24 km mapped against ~73 km of residential street | Confirms per-street sidewalks |

Query: all `highway` ways plus rail, campuses, parks, woods and retail in bbox (40.010, −75.335, 40.040, −75.295) via the Overpass API.
**Ours (Streets v1, Dec 5; 30 layouts: 3 networks × seeds 1–10, `realism.junction_counts`):** 317 T, 30 four-way, 81 dead ends: **91% T-junctions** (Bryn Mawr 84%). The four-ways are the frame's collector crossing, one per map; Bryn Mawr has more short grid crossings near the town centre. Driveways p50 20 m, p90 32 m (Bryn Mawr 60 m, 110 m): the gap the flag lots close. Each scene's manifest carries its own `realism` block.

**Road surface albedo (Dec 5).** Asphalt: 0.05–0.10 new, 0.10–0.15 weathered ([Caltrans, Cool Pavements preliminary investigation](https://dot.ca.gov/-/media/dot-media/programs/research-innovation-system-information/documents/preliminary-investigations/cool-pavements-pi-a11y.pdf), citing EPA and LBNL; a [cool-pavements review](https://arxiv.org/pdf/2409.12242) gives ~0.05 new, rising to ~0.15). Measured with an 18% grey card on the sunlit road in Karma: our road was 0.19 (the Asphalt031 photo's mean, 0.199), about 30% above weathered. Fix: each texture set gets a cited target albedo (luminance) and the shared builder scales to it.

## 11. Bryn Mawr lots and houses check (calibration targets)
Real parcels (Montgomery County via PASDA: 1,783 residential, 1,553 single-family) and OSM building footprints against our layouts, Dec 4. Rerun with `scripts/analysis/compare_bryn_mawr.py` (downloads into `.cache/`, no owner data). Percentiles p10, p25, p50, p75, p90.

| Measure | Bryn Mawr | Ours (60 layouts, after the Lots fix) | Action |
|---|---|---|---|
| Lot area m² | 173, 391, 1,780, 3,285, 4,679 | 1,011, 1,201, 1,489, 1,967, 2,617 | Saturday: wider spread, bigger large lots |
| Frontage m | 6, 9, 28, 49, 68 | 18, 24, 28, 32, 35 | Saturday: wider spread |
| Lots with no house | 6.2% | 0.2% | Fine: open land now stays unlotted instead |
| House footprint m² | 122, 186, 257, 327, 420 | 120, 134, 151, 170, 190 | Saturday: bigger houses |
| House to road centreline m | 14, 19, 23, 30, 52 | 16, 17, 19, 20, 22 | Saturday: deeper, more varied setbacks |
| Setback std per street side m (p25/50/75) | 3.8, 8.4, 16.7 | 0.3, 0.4, 0.5 | Saturday: much looser shared setback |
| Lots per cul-de-sac | 1, 2, 4, 5, 6 | 3, 4, 4, 5, 6 | Matches (median 4) |
| Pools | 20% of houses | not built | Yard Layout |

Real lots are long rectangles whose back lines meet mid-block; ours are frontage strips with leftovers (parked: mid-block lot splitting, `IDEAS.md`).

## 12. Open space and trees (Dec 4)
- **Open land is wooded.** Lower Merion's open space is mostly stream-valley woodland and nature parks (Mill Creek Valley 88.6 acres, Ashbridge with riparian plantings); steep slopes and stream valleys stay wooded and an ordinance protects mature woodland. Not mown fields.
- **Canopy:** Lower Merion has some of the county's highest and lowest tree cover; the low (< 25%) areas named are Ardmore, Bala and Penn Wynne, not Bryn Mawr. Montgomery County overall ~41% (older county study). No Bryn Mawr figure found: calibrate from a tree-cover map in v1.
- **Street trees:** ~30,000 on 214 miles of township road (2015), so ~1 per 11.5 m of road. A 2015 planting: London plane, swamp white oak, cherry, red maple, European hornbeam, ginkgo (all broadleaf). Ours: ~1 per 12 m (measured, 6 layouts).
- **Used for v0:** woods with a mown edge in wide open land, parkland on thin strips, woods at the back of deep lots, tree line at the map margin, broadleaf street trees.

## 13. Frontage stone walls (Dec 6)
- **Upper bound:** Lower Merion's zoning code caps fences and walls in a residential front yard at 4 ft (1.22 m) in the LDR and MDR districts (Chapter 155, § 155-3.7B, Table 3.7.1, "primary frontage"). Estate fencing may reach 6 ft. Unverified against the ordinance: the official code site refused automated reads, so this comes from a secondary summary that cites it.
- **Chosen:** 3 ft (0.9 m), a typical low garden wall under that cap (`yards.STONE_WALL_HEIGHT`). I found the earlier 0.6 m too short.
- **Where:** road frontage only. Side and back lot lines get fences or hedges from the yard-style odds.

---

## 14. Camera exposure in Isaac Sim (Dec 8, night mode)
- Kit's RTX USD schemas include per-camera exposure, `OmniRtxCameraExposureAPI_1` (`exposure:fStop`, `exposure:iso`, `exposure:time`, `exposure:responsivity`), and per-camera auto exposure, `OmniRtxCameraAutoExposureAPI_1` (adaptation speed, histogram filter, white point scale; attribute names not published). Their auto-apply to every UsdGeom.Camera is "currently disabled", so a stage applies them itself ([omni.usd.schema.render_settings.rtx 1.0.3 overview](https://docs.omniverse.nvidia.com/kit/docs/omni.usd.schema.render_settings.rtx/1.0.3/Overview.html), [settings](https://docs.omniverse.nvidia.com/kit/docs/omni.usd.schema.render_settings.rtx/1.0.3/SETTINGS.html)).
- Isaac Lab applies both APIs on each camera prim and authors `exposure:*` there ([Isaac Lab camera](https://isaac-sim.github.io/IsaacLab/develop/source/concepts/sensors/camera.html)); a forum report (Isaac 5.1) saw `exposure:iso` on such a camera brighten meshes ([forum](https://forums.developer.nvidia.com/t/camera-iso-exposure-affects-mesh-objects-but-not-3d-gaussian-splat-usd-in-isaac-sim/371844)).
- Kit's auto exposure is a histogram-based post-process setting (Auto Exposure, Histogram Filter, Adaptation Speed, White Point Scale, EV clamping; [RTX post-processing](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx_post-processing.html)): global, so it is not used for a per-camera mode. Its carb key names are not in any page found: unverified, dumped in the GPU check.
- GPU check (Dec 8): Isaac 6.0 honours the camera's `exposure:iso` per camera, on top of the global tonemapper; USD's core camera `exposure` is ignored. Kit's auto-exposure carb keys are `/rtx/post/histogram/*` (enabled, whiteScale, tau, filterType, useExposureClamping, minEV, maxEV); the per-camera AE API's attributes are `omni:rtx:autoExposure:*`, off by default.

## Sources

**Sky and weather**
- Preetham, Shirley, Smits, A Practical Analytic Model for Daylight (SIGGRAPH 1999): https://www.cs.utah.edu/~shirley/papers/sunsky/sunsky.pdf
- Hosek, Wilkie, An Analytic Model for Full Spectral Sky-Dome Radiance (SIGGRAPH 2012): https://cgg.mff.cuni.cz/projects/SkylightModelling/
- Kasten, Czeplak, Solar and terrestrial radiation dependent on the amount and type of cloud (Solar Energy 24, 1980)
- Moon, Spencer, Illumination from a non-uniform sky (Illuminating Engineering 37, 1942): the CIE standard overcast sky
- Kasten, Young, Revised optical air mass tables and approximation formula (Applied Optics 28, 1989)
- Leckner, The spectral distribution of solar radiation at the earth's surface (Solar Energy 20, 1978): Rayleigh optical depth 0.008735 λ^-4.08
- Henyey, Greenstein, Diffuse radiation in the galaxy (Astrophysical Journal 93, 1941): the phase function
- Hess, Koepke, Schult, Optical Properties of Aerosols and Clouds: the software package OPAC (BAMS 79, 1998): aerosol scale heights
- Ebert, Musgrave, Peachey, Perlin, Worley, Texturing & Modeling: A Procedural Approach (3rd ed., 2003): fBm and value noise
- WMO International Cloud Atlas, cumulus (cloud base heights; link not checked)
- OpenEXR file layout: https://openexr.com/en/latest/OpenEXRFileLayout.html

**Pipeline and streets**
- Vanegas et al., Modelling the Appearance and Behaviour of Urban Spaces (CGF 2010): https://www.cs.purdue.edu/cgvlab/www/resources/papers/Vanegas-CGF-2010-Modelling_the_Appearance_and_Behaviour_of_Urban_Spaces.pdf
- Vanegas et al., Procedural generation of parcels in urban modeling (EG 2012): https://cs.purdue.edu/cgvlab/www/publications/vanegas2012procedural
- Chen et al., Interactive Procedural Street Modeling (SIGGRAPH 2008): https://www.sci.utah.edu/~chengu/street_sig08/street_project.htm
- Urban layouts course notes (SIGGRAPH 2011): https://www.cs.purdue.edu/cgvlab/urban/sg_2011_course/umc_SG11_02_urban_layouts.pdf
- Beneš et al. 2014: https://cgg.mff.cuni.cz/~jaroslav/papers/2014-cities/2014-cities-paper.pdf
- WFC limits: https://orca.cardiff.ac.uk/id/eprint/148029/1/3465085.3465103.pdf ; https://logan169.github.io/2025/01/18/Graph-Based-WFC.html ; https://arxiv.org/pdf/2308.07307.pdf

**Frontage walls**
- Lower Merion fence and wall rules, summarising Zoning Code § 155-3.7 and Table 3.7.1 (secondary; read Dec 6): https://cityrulelookup.com/cities/lower-merion-pa/fences
- Lower Merion Code on eCode360 (primary; not reachable by automated fetch): https://ecode360.com/LO0641

**Roads and lots in Houdini**
- Labs Road Generator reports: https://www.sidefx.com/forum/topic/43400/?page=1 ; https://www.sidefx.com/forum/post/386138/ ; https://www.sidefx.com/forum/topic/89237
- Complex Roads (Dokai): https://sidefx.com/tutorials/complex-roads ; https://www.sidefx.com/learn/talks/complex-roads/ ; https://80.lv/articles/complex-roads-in-houdini-tutorial-series
- Nick Owens procedural city: https://nickowens.artstation.com/blog
- PolyExpand2D limits: https://www.sidefx.com/forum/topic/98079/?page=1 ; https://www.sidefx.com/ja/forum/topic/77435/?page=1
- Labs Lot Subdivision: https://sidefxlabs.artstation.com/projects/kQ3wgn
- OSM: https://sidefx.com/tutorials/osm-importer/ ; https://www.sidefx.com/tutorials/city-building-with-osm-data/ ; https://www.sidefx.com/docs/houdini/nodes/sop/labs--osm_filter.html ; https://www.sidefx.com/forum/topic/69636 ; https://help.openstreetmap.org/questions/80728/extract-the-taghighway-width-from-osm ; https://doc.arcgis.com/en/cityengine/2025.0/help/help-import-osm.htm

**Houses**
- SideFX tutorials: https://www.sidefx.com/tutorials/procedural-building-from-modules-in-houdini/ ; https://www.sidefx.com/tutorials/house-generation-with-modular-models/ ; https://sidefx.com/tutorials/project-titan-building-tool
- Labs Building Generator reports: https://www.sidefx.com/forum/topic/74033/ ; https://www.sidefx.com/forum/post/407584/
- Held & Palfrader 2016: https://www.arxiv.org/pdf/1604.03362
- Roof-GAN: https://ar5iv.labs.arxiv.org/html/2012.09340 ; ShellMaker (unverified): https://arxiv.org/pdf/2606.31680
- Labs Straight Skeleton 2D: https://www.sidefx.com/docs/houdini/nodes/sop/labs--straight_skeleton_2D.html ; PolyExpand roof trick: https://www.sidefx.com/forum/topic/50292/
- Main Line styles: https://larisabevan.com/blog/stone-colonials-to-tudors-lower-merion-home-styles-explained ; https://www.lowermerionhistory.org/texts/first300/part26.html ; https://EN.wikipedia.com/wiki/Philadelphia_Main_Line
- Wissahickon schist: https://eastfallshouse.com/wissahickon-rock-formations-schist/ ; https://planning.org/greatplaces/neighborhoods/2012/chestnuthill.htm

**Placement, sky, Isaac Sim**
- Prakash et al., Structured Domain Randomization (ICRA 2019): https://arxiv.org/abs/1810.10093
- Karma Physical Sky (20.5): https://sidefx.com/docs/houdini/nodes/lop/karmaphysicalsky.html
- Omniverse environment / sun study: https://docs.omniverse.nvidia.com/kit/docs/omni.kit.environment.core/latest/Overview.html ; https://forums.developer.nvidia.com/t/sun-study-does-not-work-with-all-dynamic-skies-in-omniverse-issac-sim/210672 ; https://forums.developer.nvidia.com/t/randomize-time-of-day-in-dynamic-sky/273833
- Replicator Agent: https://docs.isaacsim.omniverse.nvidia.com/6.0.0/migration_guides/isaac_sim_6_0/ext_isaacsim_replicator_agent_migration_guide.html ; https://docs.isaacsim.omniverse.nvidia.com/6.0.1/action_and_event_data_generation/ext_replicator-agent/ext_isaacsim_replicator_agent_configuration.html ; https://docs.isaacsim.omniverse.nvidia.com/6.0.1/action_and_event_data_generation/tutorial_replicator_agent.html
- Replicator randomizers: https://docs.isaacsim.omniverse.nvidia.com/6.1.0/replicator_tutorials/tutorial_replicator_isaac_randomizers.html ; https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator/randomizer_details.html

**Bryn Mawr map data**
- OpenStreetMap contributors, via the Overpass API (ODbL): https://www.openstreetmap.org/copyright

**Comparable projects**
- ProcTHOR: https://arxiv.org/abs/2206.06994 ; Infinigen Indoors: https://arxiv.org/pdf/2406.11824 ; PeopleSansPeople: https://arxiv.org/abs/2112.09290
- Epic City Sample + Houdini: https://dev.epicgames.com/documentation/unreal-engine/city-sample-quick-start-for-generating-a-city-and-freeway-using-houdini

**Open space and trees**
- Lower Merion Open Space Plan, green infrastructure: https://www.lowermerion.org/departments/building-and-planning-department/long-range-plans-projects/township-wide-planning/comprehensive-plan/open-space-plan/osp-infrastructure
- Lower Merion, inventory of existing protected land: https://www.lowermerion.org/departments/building-and-planning-department/long-range-plans-projects/township-wide-planning/comprehensive-plan/open-space-plan/osp-inventory-of-existing
- Montgomery County tree canopy report: https://montgomeryconservation.org/wp-content/uploads/2012/11/Tree-Canopy-Report-Montgomery-County.pdf
- Patch, 75 trees planted in Lower Merion (2015): https://patch.com/pennsylvania/ardmore/75-trees-planted-lower-merion-throughout-fall-township-says
- Lower Merion Shade Tree Commission: https://www.lowermerion.org/government/other-boards-and-commissions/shade-tree-commission
