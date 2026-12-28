# DRAFT: MaterialX ground materials (plan, not built)

For me and v1-houses (who share the builder). Based on the MaterialX probe
(`isaac-feature-probe/results/materialx`, Dec 5).

## In short

One MaterialX material per surface type (lawn, concrete, asphalt, flagstone, bluestone, brick,
pavers; later verge, mulch, gravel, pool tile): about 10 for yards. Every per-lot difference
(colour, texture offset, rotation) moves out of the material and into primvars on each mesh.
The repeat is broken by sampling each texture twice, at two scales and rotations, and blending
the two by a slow world-space noise, plus a faint macro noise on colour and roughness. Every
graph is checked at export against the probe's tested node list.

## Why this shape

- **Compile cost.** Isaac compiles each distinct MaterialX material to MDL when the stage opens,
  ~77 s each in a cold container. Today's per-lot texture picks would give ~13 yard materials
  (~15 min cold). One material per surface type gives ~10 for yards (~13 min) and fewer if
  similar surfaces share one. **Open question for me:** is a 10-15 min first open in a fresh
  Isaac container acceptable, adding houses' and streets' materials? (The probe measured
  "first load"; whether Isaac's MDL cache persists between runs of the same container wasn't
  measured.)
- **No fallback.** A node Isaac doesn't know renders solid red; Karma renders white. So graphs use
  only nodes the probe rendered in both, and a check fails the export on anything else.
- **No hex tiling in MaterialX 1.38.** Breaking up the repeat has to use nodes 1.38 has.

## Tested nodes (allow-list from the probe)

`standard_surface`, `image` (color3, float), `geompropvalue` (vector2, vector3, color4),
`position`, `fractal3d` (float), `remap`, `clamp`, `mix` (color3), `multiply` (float, color3,
color3FA, vector3FA), `convert` (color4→color3, vector3→color3).

## Needs a probe first (not in the list)

| Node | For | Without it |
|---|---|---|
| `normalmap` (+ `image` vector3) | normal maps | **Built behind `ground_normals` (Dec 7, on by default: my call)**: compiles in Isaac (probe m7, m16); the real-scene check is `docs/ISAAC_NORMALS_CHECK.md` |
| `mix` float | blending the two roughness samples | roughness from one sample only, times macro noise |
| `geompropvalue` float | a per-mesh scalar (noise seed) | the seed rides in an unused colour4 channel |

I'd ask isaac-check to add these three to the MaterialX probe before building. The rest of the
plan doesn't wait on them.

## How it's built

1. **Python decides, per mesh** (dress_ground, already per owner): a tint (colour4 primvar
   `tint`), and two texture coordinates `st` and `st2` = world XY / tile, each with its own
   per-owner offset, and `st2` rotated ~37° at the same scale. Computing `st2` in Python
   avoids untested 2D transform nodes.
2. **One graph per surface type**: image(st) and image(st2) → mix by fractal3d(world position /
   ~15 m) → × macro fractal3d (±8% value) → × tint → base_color. Roughness: image(st) remapped
   into the set's real-world range (the remap we just shipped, as multiply + add) × macro noise.
3. **Where textures alternate today** (Grass001 vs Grass004, Asphalt031/033/025C,
   Concrete034/046): one material samples two sets and blends them by low-frequency noise
   instead of picking one per lot. Neighbours then differ by tint and offset, with no hard seam
   at the lot line. Patterned pavings (brick, pavers, flagstone) keep one set per material.
4. **Edges** (grass against drive and walk): first try a noise-masked fade in the lawn material
   near hard surfaces, using a per-vertex primvar holding distance to the nearest hard edge
   (computed in Python). Geometry wobble only if that isn't enough.
5. **Builder interface**: `author_textured` becomes `author_mtlx(stage, path, layers:
   list[TextureLayer], macro: MacroNoise, stream) -> Material`; v1-houses' walls and roofs and
   streets' roads use the same one. To be agreed with v1-houses before I change the signature.
   UsdPreviewSurface stays only as `outputs:surface` for viewers without MaterialX (the probe
   had both outputs).
6. **Checks**: export fails on any node outside the allow-list; check_scene counts distinct
   MaterialX materials against a budget; tests cover the graph shape and the primvars.

## Measured before and after

- Repetition: top-down Karma render of a 40 m lawn; autocorrelation peak at the tile period
  before vs after (lower = less visible repeat).
- Look: low street-level and top-down Karma renders of lawn, drive, walk and patio, run to
  completion.

## Order

1. Measure today's repetition (baseline). 2. Agree the interface with v1-houses. 3. Lawn
material end to end, measure. 4. Concrete, asphalt, pavings. 5. Edges. 6. Checks. Checkpoint
after 3 and after 6.

## What building it showed (Dec 5)

- **Blend masks must be sharp.** A mask remapped from ±0.6 sits near 0.5 almost everywhere, and a
  50/50 average of two unrelated samples cut the lawn's fine contrast by 22%. Remapped from ±0.08,
  each spot shows one sample; contrast is back (0.059 → 0.066, 40 m lawn, top-down).
- **Same scale for the second sample.** At 0.62x its blades were a different size; at 1.0 the
  repeat is broken just as well (autocorrelation excess 0.220 → 0.108) and contrast is slightly up.
- **The street-level softness is the missing normal map, nothing else.** Mid-distance lawn
  contrast: old 0.137, new 0.107, old with its normal map disconnected 0.108. It returns when
  ND_normalmap passes the re-probe.
- **Edges (step 5) not built.** Close-ups show lawn meeting walk and drive in a crisp line, as an
  edged Bryn Mawr lawn does. A soft fade would also need either a float primvar reader (untested)
  or many more lawn vertices near edges (the lawn meshes have vertices only at their corners).
  Revisit only if a render shows a problem.

## Normal maps behind `ground_normals` (Dec 7)

- **Built, on by default** (my call, Dec 7); the real-scene Isaac check is pending (`docs/ISAAC_NORMALS_CHECK.md`):
  layer 0's NormalGL → `normalmap` → `standard_surface.normal` on every ground graph.
- **Green channel:** MaterialX 1.38's normalmap takes B = cross(N, T), T along +u, so green leans
  towards +v (OpenGL, as NormalGL maps are). Karma check (`scripts/dev/normal_orientation.py`,
  four ramp quads, default sun): brightness ranks like N.L, PASS.
- **Street-level contrast**, seed 7, Karma 960x540, 6 spp, off → on, measured as
  std(L − blur₄ₚₓ(L)) / mean(L) on the same crop (the Dec 5 method wasn't recorded, so compare
  ratios, not values): Lot_0042 FrontDoor camera, mid-distance lawn 0.137 → 0.145 (+6%), near
  lawn 0.105 → 0.122 (+16%), brick walk 0.094 → 0.098; the arterial T (oblique at
  (160.5, −31.7)), asphalt 0.123 → 0.126 and 0.109 → 0.116, verge lawn 0.133 → 0.145. Smaller
  than the Dec 5 gap (0.108 → 0.137, +27%); 6-spp noise adds the same floor to both renders.
  Grass doesn't read noisy at 1.0, so every set keeps `normal_scale` 1.0.
- **Cost:** generate 101.4 s off vs 101.5 s on (same machine load, seed 7). GPU: the scene loads
  10 distinct NormalGL maps (Asphalt031 and Grass001 at 2K, the rest 1K): 78 MiB as RGBA8 with
  mips (×4/3), ~156 MiB if a renderer keeps them as half floats; the budget is +1 GB.
