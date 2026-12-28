# DRAFT: yard assets (survey only, nothing downloaded)

For me to pick from. Split with v1-houses: this list covers the ground and the yard; everything on
the house (walls, roofs, kit pieces) is in v1-houses' `DRAFT-assets-houses.md`. Merge both
into one list before downloading.

Licence bar: redistributable in our zip. CC0 first; CC-BY only with an attribution line in
`ASSETS.md`. Polycounts are from each site's API. Looks are unchecked: I read metadata and
haven't opened previews.

## How they'd go in

- **Models.** One USD prototype per prop kind (and finish) under `/World/Prototypes/Yard/<Kind>`.
  Every lot's prop (`Lots/Lot_N/Dressing/Table`, ...) becomes an instanceable reference to it,
  placed at the position and heading Yard Layout already writes. **Isaac probe, Dec 5:** Isaac
  reads a class label only on the instance root with `SemanticsLabelsAPI` applied (as the house
  kit does), not on a prototype or a PointInstancer prototype. So the label goes on each
  instance root; collision on instanceable refs passes; a per-instance tint works as a constant
  primvar on the instance root. The checks keep using the box footprints (`PROPS` sizes become each model's
  measured bounds). Poly Haven ships USD directly; Sketchfab ships glTF, converted once with
  `usdcat` or a hython import and saved as `.usd`.
- **Textures.** 1K JPGs (2K for lawn and asphalt, the biggest areas on camera), as a
  UsdUVTexture into the existing `/World/Looks/Ground/*` UsdPreviewSurfaces. Planar UVs come
  from world XY in the yard SOP, so tiling is the same on every lot.

## What Bryn Mawr actually has (Street View, Dec 5)

Checked ~10 Bryn Mawr and Haverford streets (imagery Sep 2024) and one block from above.
Already in the generator as boxes:
- Curbside post mailboxes, black or white (so mailbox finishes are black, white; flag red).
- Black iron picket fences on older streets; no chain-link seen.
- Black lantern posts beside drives; the odd basketball hoop.
- Granite curbs on ordinary streets; none on narrow wooded lanes; sidewalks mostly on main roads.
- Pools: one kidney among ~3 on a block, so 35% free-form.
New kit kinds this adds: **iron fence** (posts, rails, pickets: procedural), **lamp post**
(pole + lantern: kit), **basketball hoop** (pole, backboard, rim: kit or one model).

## Models: 2–4 per kind, or a procedural parts kit

I want variety per kind: several models × shared finishes (paint colour; clean, weathered or
dirty) × seeded transform jitter, with neighbours rarely matching. The pick, jitter and neighbour
logic is the shared module v1-trees builds. Yards supplies the candidate list per kind and calls it.

**Kit or models?** A kind made of a few simple shapes is better as a procedural parts kit:
variety comes from combining parts, there are no downloads or licences, it's exact to our
sizes, and it's labelled and collided like the other yard solids. Kinds with real detail
(grills, chairs) are better as models.

| Kind | Recommendation | Candidates (licence, polys) |
|---|---|---|
| Mailbox | **Kit**: post (wood 4×4, black metal, brick or stone pier) × box (US rural arch, square, wall-style) × flag up/down × finish | Models as an alternative: [glowbox3d US Mailbox](https://sketchfab.com/3d-models/132c790ac74c42a0bb1a5fc7e3d43d7e) (BY, 2.1k), [Raffey Mailbox](https://sketchfab.com/3d-models/b96a14c5c5284835aee749bf888c2073) (BY, 2.8k), [Blender3D Simple Mailbox](https://sketchfab.com/3d-models/d3768223323e4462bbe6c048c9b400ab) (BY, 1.8k), [few_blend Old mailbox](https://sketchfab.com/3d-models/e4fc2f46453a40509628ee0a21e9023f) (BY, 1.9k) |
| Trash bin | **Kit** for the wheelie bin (body, lid, wheels; township colours) + 1–2 models | [Poly Haven Metal Trash Can](https://polyhaven.com/a/metal_trash_can) (CC0, 14k), [bazz4r Trash can](https://sketchfab.com/3d-models/3836ff67877248c2a820e6a969984aac) (BY, 6k). No free wheelie bin found |
| Grill | **Models**, 3 | [caboose3d BBQ Grills](https://sketchfab.com/3d-models/99f8e23e8d38459eb75a82d5092251af) (BY, 9.5k, several in one file), [wendyanna Gas Grill](https://sketchfab.com/3d-models/bf4c7bcb6d184667822986614a7c5e97) (BY, 8.3k), [ghostbusterjeffrey Propane Grill](https://sketchfab.com/3d-models/cef10222f7fa40e183d0ee8e35652ed5) (BY, 4.7k) |
| Dining chair | **Models**, 3–4 | [PH Outdoor Table Chair Set 01](https://polyhaven.com/a/outdoor_table_chair_set_01) chair (CC0), [PH Plastic Monobloc Chair](https://polyhaven.com/a/plastic_monobloc_chair_01) (CC0, 3.4k), [Aged Plastic Garden Chair](https://sketchfab.com/3d-models/4a92b3b9964c446cb5ec9eff053d830c) (BY, 2.1k), [Metallic garden table set](https://sketchfab.com/3d-models/3059668094e847e286d2a95716694b87) (BY, 4.8k) |
| Adirondack chair | **Models**, 2 | [MoralesRandy](https://sketchfab.com/3d-models/e7ee61ce3f8448d39983edb5455c93c8) (BY, 1.1k), [j_montague](https://sketchfab.com/3d-models/5116e583108b4181847b19370d965495) (BY, 0.9k) |
| Table | **Models**, 3–4 | PH Outdoor set table (CC0), [PH Round Wooden Table 01](https://polyhaven.com/a/round_wooden_table_01) (CC0, 8.6k), [PH Wooden Picnic Table](https://polyhaven.com/a/wooden_picnic_table) (CC0, 10k), [mark-peters Picnic Table](https://sketchfab.com/3d-models/c7d39c0bcee04553894d0de081d3aa9c) (BY, 1.7k) |
| Lounger | **Models**, 2–3 | [hotdoghans Sunchair](https://sketchfab.com/3d-models/c2c86c8f882d46abb01d06ddf9d1d7a8) (BY, 3.2k), [rodestrela Sun lounger](https://sketchfab.com/3d-models/974e74f55bbd4dc9a85c4a48fc987a18) (BY, 4.8k), [que_3d Lounge Set](https://sketchfab.com/3d-models/6a6c0f882e0e444c9d95dee1b0cadda1) (BY, 4.7k) |
| Umbrella | **Kit**: pole + 6/8-sided canopy, market or tilted, canopy colour from a palette | Models as an alternative: [White outdoor Umbrella](https://sketchfab.com/3d-models/d6c9705a4f8e421ea473196ab9910088) (BY, 1.7k), [Beach Umbrella Parasol](https://sketchfab.com/3d-models/32f72bc573424202a04bbb069c45a015) (BY, 6.1k) |
| Planter | **Models**, 4 | [PH Planter Box 01](https://polyhaven.com/a/planter_box_01), 02, 03, [Planter Pot Clay](https://polyhaven.com/a/planter_pot_clay) (all CC0, 3–11k), [longtail Garden Urn](https://sketchfab.com/3d-models/c0c7f5fa24704a23b0f3cbdd689b8176) (BY, 4.7k) |
| Fire pit, bench | Models, 1 each (minor) | [PH Stone Fire Pit](https://polyhaven.com/a/stone_fire_pit), [PH Painted Wooden Bench](https://polyhaven.com/a/painted_wooden_bench) (CC0) |
| Pool ladder | **Kit**: two bent rails + 2–3 treads | [plaggy Pool Ladder 3](https://sketchfab.com/3d-models/43cbe4e6e68140e1ad202cf8a3e53650) (BY on Sketchfab, though titled CC0) |
| Fences, gates | **Kit** (already procedural): add posts, rails, pickets and boards from the same lines | Poly Haven chain-link is 89k polys per 8 m: too heavy |

Every Sketchfab licence above was read from the model's own record; all are CC-BY 4.0 (no
NonCommercial or NoDerivs). Sketchfab downloads need a logged-in account, so I may have to
fetch those. Poly Haven ships USD; Sketchfab ships glTF, converted once.

**Finishes** (shared with the module): paint colour per kind from a small palette, plus
clean/weathered/dirty. How a finish reaches each instance (a per-instance primvar or a material
variant) waits on the Isaac probe (features are proven in Isaac before they are built). Until then each kit part gets a flat material
per finish, which is the verified baseline.

## Textures (ambientCG and Poly Haven, all CC0)

| Surface | Candidates | Note |
|---|---|---|
| Lawn | ambientCG Grass001–008; Poly Haven `leafy_grass`, `sparse_grass` | Lawn and verge grass from different sets, so the strip reads apart |
| Verge grass | Poly Haven `withered_grass`, `grass_path_2` | Drier and patchier |
| Mulch | ambientCG WoodChips001–003; Poly Haven `yellow_flower_mulch` | |
| Gravel drive | ambientCG Gravel022/023/040; Poly Haven `gravel`, `gravel_road` | |
| Asphalt drive | ambientCG Asphalt025C/031/033 | Roads too, if Streets wants it |
| Concrete (walks, sidewalk, curb, pool deck) | ambientCG Concrete030–049 | |
| Brick paving | Poly Haven `square_brick_paving`; ambientCG Bricks105+ (check they're pavers, not walls) | Wall brick is v1-houses' |
| Flagstone | ambientCG PavingStones (irregular ones, e.g. 053/054); Poly Haven `precast_stone_paving` | No asset named "flagstone": pick by preview |
| Patio pavers | Poly Haven `patio_tiles`, `rectangular_paving`, `patterned_paving` | |
| Stone wall (frontage) | Same as the house stone: Poly Haven `castle_wall_slates` (v1-houses' pick; alt `rustic_stone_wall_02`) | One texture for house and yard walls, so the street's stone reads as one material |
| Pool water and tile | ambientCG Tiles132A–D (pool tile) | Water stays a flat material (Isaac water unverified) |
| Hedge | none found | Hedges stay flat-coloured boxes until a foliage card or leaf texture is chosen (ambientCG Ground/ScatteredLeaves are leaf litter, not hedge) |

## Recommendation

1. Kits (no downloads): mailbox, wheelie bin, umbrella, pool ladder, fences and gates.
2. Poly Haven CC0 models: chairs, tables, planters, fire pit, bench, metal bin.
3. Sketchfab CC-BY only where detail matters and there's no CC0: grills (3), Adirondack chairs
   (2), loungers (2–3), and 1–2 chairs. That's 8–10 attribution lines.
4. Nothing goes in for real until the Isaac probe has verified imported Poly Haven USD,
   converted glTF, and labels and collision on instances (to be proven in Isaac first).

## Downloaded (Dec 5, I approved): ground textures

All CC0. Only colour, OpenGL normal and roughness kept. In `assets/yards/textures/<set>/`
(git LFS). Moves into the "## Yards" section of `ASSETS.md` once v1-houses' PR lands.

| Use | Set | Source | Res |
|---|---|---|---|
| Lawn | Grass001, Grass004 | ambientCG | 2K |
| Lawn | leafy_grass, sparse_grass | Poly Haven | 2K |
| Verge grass | grass_path_2 | Poly Haven | 1K |
| Mulch | WoodChips001, WoodChips002 | ambientCG | 1K |
| Gravel drive | Gravel022, Gravel023, Gravel040 | ambientCG | 1K |
| Asphalt drive | Asphalt025C, Asphalt031, Asphalt033 | ambientCG | 2K |
| Concrete | Concrete034, Concrete040, Concrete046 | ambientCG | 1K |
| Brick paving | square_brick_paving | Poly Haven | 1K |
| Flagstone | PavingStones053, PavingStones054 (683×1024, not square) | ambientCG | 1K |
| Flagstone | precast_stone_paving | Poly Haven | 1K |
| Patio pavers | patio_tiles, rectangular_paving, patterned_paving | Poly Haven | 1K |
| Pool tile | Tiles132A, Tiles132B | ambientCG | 1K |

Sources: `https://ambientcg.com/view?id=<Set>`, `https://polyhaven.com/a/<set>`. 160 MB in all.
