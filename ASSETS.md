# Third-party assets

Every third-party asset in the repo, with its source, licence and what we changed. Paths are relative to the repo root.
Licences: **CC0** (public domain) unless the row says otherwise. The **CC BY 4.0** rows (cars, the Sketchfab yard props,
the Sketchfab garden plants) require attribution: keep these rows with any copy. The people are **MIT** (keep the notice).
Texture sets keep only the colour, OpenGL normal and roughness maps; models are kept as delivered unless a row lists changes.
Our own procedural assets (house kit, prop kit, fences and walls, trees grown in Houdini, the sky image, road crack and wear
maps) are listed at the end. Anything we could not confirm is marked **unconfirmed**.

## Houses
| Surface | Asset | Source | Licence | Res | Used for | Path |
|---|---|---|---|---|---|---|
| Stone wall | `castle_wall_slates` | [Poly Haven](https://polyhaven.com/a/castle_wall_slates) | CC0 | 2K | Stone colonial, ranch, Tudor ground floor (main pick) | `assets/houses/textures/castle_wall_slates/` |
| Stone wall | `rustic_stone_wall_02` | [Poly Haven](https://polyhaven.com/a/rustic_stone_wall_02) | CC0 | 2K | Stone alternative | `assets/houses/textures/rustic_stone_wall_02/` |
| Stone wall | `stone_wall_04` | [Poly Haven](https://polyhaven.com/a/stone_wall_04) | CC0 | 2K | Stone alternative | `assets/houses/textures/stone_wall_04/` |
| Stucco | `white_stucco_02` | [Poly Haven](https://polyhaven.com/a/white_stucco_02) | CC0 | 1K | Tudor upper floor (main pick) | `assets/houses/textures/white_stucco_02/` |
| Stucco | `white_rough_plaster` | [Poly Haven](https://polyhaven.com/a/white_rough_plaster) | CC0 | 1K | Stucco alternative | `assets/houses/textures/white_rough_plaster/` |
| Clapboard | `WoodSiding009` | [ambientCG](https://ambientcg.com/view?id=WoodSiding009) | CC0 | 1K | Clapboard colonial (main pick), tinted per house | `assets/houses/textures/WoodSiding009/` |
| Clapboard | `white_planks_clean` | [Poly Haven](https://polyhaven.com/a/white_planks_clean) | CC0 | 1K | Clapboard alternative | `assets/houses/textures/white_planks_clean/` |
| Half-timber | `PaintedWood005` | [ambientCG](https://ambientcg.com/view?id=PaintedWood005) | CC0 | 1K | Tudor beams, darkened | `assets/houses/textures/PaintedWood005/` |
| Slate roof | `roof_slates_03` | [Poly Haven](https://polyhaven.com/a/roof_slates_03) | CC0 | 2K, edited | Colonial and Tudor roofs (main pick). Edited: the photographed ridge (flashing strip and capping slates, top ~7%) cropped off all three maps, leaving 26 whole courses (2048 × 1836 px); the diffuse and normal map's slow drift down the image flattened so it tiles in V (`scripts/assets/crop_roof_slates.py`, Dec 7) | `assets/houses/textures/roof_slates_03/` |
| Slate roof | `RoofingTiles001` | [ambientCG](https://ambientcg.com/view?id=RoofingTiles001) | CC0 | 2K | Slate alternative | `assets/houses/textures/RoofingTiles001/` |
| Shingle roof | `grey_roof_01` | [Poly Haven](https://polyhaven.com/a/grey_roof_01) | CC0 | 1K | Ranch and garage roofs: stand-in for asphalt shingle | `assets/houses/textures/grey_roof_01/` |
| Shingle roof | `bitumen` | [Poly Haven](https://polyhaven.com/a/bitumen) | CC0 | 1K | Shingle alternative | `assets/houses/textures/bitumen/` |

House kit pieces (windows, doors, shutters, garage doors, coach lights) in `assets/houses/kit/` are our own,
modelled in Houdini by `scripts/assets/build_house_kit.py`.


## Yard props
Built by `scripts/build/build_props.py` into `assets/props/` (`library.json` lists them). Finish
materials have their colour map neutralised to grey (`*_neutral.jpg`) so each prop's finish tints it.

| Prop | Asset | Source | Licence | Res | Used for | Path |
|---|---|---|---|---|---|---|
| Chair | `plastic_monobloc_chair_01` | [Poly Haven](https://polyhaven.com/a/plastic_monobloc_chair_01) | CC0 | 1K | Patio chairs | `assets/props/ph_monobloc_chair/` |
| Chair | `painted_wooden_chair_01` | [Poly Haven](https://polyhaven.com/a/painted_wooden_chair_01) | CC0 | 1K | Patio chairs | `assets/props/ph_painted_chair/` |
| Table | `round_wooden_table_02` | [Poly Haven](https://polyhaven.com/a/round_wooden_table_02) | CC0 | 1K | Dining (4) and bistro tables | `assets/props/ph_round_table/` |
| Side table | `side_table_01` | [Poly Haven](https://polyhaven.com/a/side_table_01) | CC0 | 1K | Between loungers | `assets/props/ph_side_table/` |
| Grill | Gas Grill, by wendyanna | [Sketchfab](https://sketchfab.com/3d-models/gas-grill-bf4c7bcb6d184667822986614a7c5e97) | CC BY 4.0 | 1K | Grills | `assets/props/sf_gas_grill/` |
| Grill | Propane Grill, by ghostbusterjeffrey | [Sketchfab](https://sketchfab.com/3d-models/propane-grill-cef10222f7fa40e183d0ee8e35652ed5) | CC BY 4.0 | 1K | Grills | `assets/props/sf_propane_grill/` |
| Lounger | Sun lounger 3D, by rodestrela | [Sketchfab](https://sketchfab.com/3d-models/sun-lounger-3d-974e74f55bbd4dc9a85c4a48fc987a18) | CC BY 4.0 | 1K | Pool loungers | `assets/props/sf_sun_lounger/` |
| Lounger | teak sun lounger, by nonsenseblve | [Sketchfab](https://sketchfab.com/3d-models/teak-sun-lounger-a150189e9a92485897ed2dcfc1856c17) | CC BY 4.0 | 1K | Pool loungers | `assets/props/sf_teak_lounger/` |
| Mailbox | Home US Mailbox 📫, by Glowbox 3D | [Sketchfab](https://sketchfab.com/3d-models/home-us-mailbox-132c790ac74c42a0bb1a5fc7e3d43d7e) | CC BY 4.0 | 1K | Mailboxes | `assets/props/sf_us_mailbox/` |
| Mailbox | Mailbox LP, by yevheniia | [Sketchfab](https://sketchfab.com/3d-models/mailbox-lp-52cd14f6b8f54bb6bb26d728c02fd9e2) | CC BY 4.0 | 1K | Mailboxes (black and white) | `assets/props/sf_rural_mailbox/` |
| Umbrella | White outdoor Umbrella, by Ngo.Phuoc.Truong | [Sketchfab](https://sketchfab.com/3d-models/white-outdoor-umbrella-d6c9705a4f8e421ea473196ab9910088) | CC BY 4.0 | 1K | Patio umbrellas (pole and canopy split) | `assets/props/sf_market_umbrella_*/` |
| Umbrella | Outdoor umbrella, by Khoa Nguyen | [Sketchfab](https://sketchfab.com/3d-models/outdoor-umbrella-258d0f6f96274a06b806e6f0ca399a8c) | CC BY 4.0 | 1K | Patio umbrellas (pole and canopy split) | `assets/props/sf_patio_umbrella_*/` |
| Shed | Wooden Garden Shed, by Poligonik | [Sketchfab](https://sketchfab.com/3d-models/wooden-garden-shed-9211065317ae4705b4b42bcb336585a4) | CC BY 4.0 | 1K | Garden sheds in back corners (glass made opaque) | `assets/props/sf_garden_shed/` |
| Play set | Backyard playset (scanned with Dot3D + Claude), by DotProduct | [Sketchfab](https://sketchfab.com/3d-models/backyard-playset-scanned-with-dot3d-claude-d53382042f2f424e83f5e4368866fb96) | CC BY 4.0 | 1K | Wooden play sets in back yards | `assets/props/sf_play_set/` |
| Wood texture | `oak_veneer_01` | [Poly Haven](https://polyhaven.com/a/oak_veneer_01) | CC0 | 1K | Long dining table (procedural) | `assets/props/textures/kit_table_long/` |

Lamp post, basketball hoop, long dining table and pool gate (`assets/props/kit_*`) are our own,
built from `neighborhood/prop_kit.py`. Sketchfab models are CC BY 4.0: the credit lines above
(title, author, link, licence) must travel with any build that includes them. Each was converted
to metres, Z up, and refitted to its layout box; umbrellas are split into pole and canopy.

## Yard boundaries
Fences, walls and hedges are built procedurally along each run (`neighborhood/boundary_geometry.py`).
The stone wall reuses house textures already listed above (`rustic_stone_wall_02`, `stone_wall_04`).

| Asset | Source | Licence | Res | Used for | Path |
|---|---|---|---|---|---|
| `raw_plank_wall` | [Poly Haven](https://polyhaven.com/a/raw_plank_wall) | CC0 | 1K | Privacy fence boards: each board one plank of the photo, its own weathering tint | `assets/yards/textures/raw_plank_wall/` |
| `hedge_leaves` (baked) | [Poly Haven `shrub_04`](https://polyhaven.com/a/shrub_04) leaf atlas (colour, alpha, roughness) | CC0 | 1K | Hedges: a seamless leaf-scatter tile, green leaves only, normal map from the stacking depth; `scripts/build/build_hedge_texture.py` | `assets/yards/textures/hedge_leaves/` |

## Garden plants
Bed shrubs and flowers, corner lilacs and window-box flowers (`neighborhood/plant_beds.py`), built by
`scripts/build/build_plants.py` into `assets/plants/` (`library.json` lists each variant's height, spread, leaf
size and albedo). Every model: alpha cards cut to their leaf outline (Isaac takes no alpha cut-outs), reduced to a
triangle budget, one unit scale per download, colours fitted into the plausible albedo band. Downloaded Dec 6, 2026.

| Kind | Model, author | Source | Licence | Used as | Files |
|---|---|---|---|---|---|
| rose | Rose bush, by RosticOstafi | [Sketchfab](https://sketchfab.com/3d-models/rose-bush-3f97dc47b0fd4b1382f169d2f1d3b309) | CC BY 4.0 | Foundation shrub | `assets/plants/rose_v*/` |
| hydrangea | Hydrangea, by hui.an.michelle.li | [Sketchfab](https://sketchfab.com/3d-models/hydrangea-d2213888b4974bd8a58a8c82e70a79db) | CC BY 4.0 | Foundation shrub | `assets/plants/hydrangea_v*/` |
| stachys | Stachys monieri 'Hummelo'_A, by Livin Vision | [Sketchfab](https://sketchfab.com/3d-models/stachys-monieri-hummelo-a-0c1f1e1bc488444c8c5931d8c51ffedc) | CC BY 4.0 | Bed front perennial | `assets/plants/stachys_v*/` |
| lupine | Realistic HD Large-leaved lupine (5/18), by PlantCatalog | [Sketchfab](https://sketchfab.com/3d-models/realistic-hd-large-leaved-lupine-518-787816e2961c45849c2d6a4fe13e212a) | CC BY 4.0 | Bed front perennial | `assets/plants/lupine_v*/` |
| euonymus | Japanese Spindle Tree - Japanese Euonymus, by ezda.zvezda | [Sketchfab](https://sketchfab.com/3d-models/japanese-spindle-tree-japanese-euonymus-d51fd5892b304fd19acac6b080525923) | CC BY 4.0 | Foundation shrub | `assets/plants/euonymus_v*/` |
| lilac | Lilac bush pack (12 vars, LODs, game ready), by LOLIPOP | [Sketchfab](https://sketchfab.com/3d-models/lilac-bush-pack-12-vars-lods-game-ready-10312697ec994fc99355cb94f1963a2e) | CC BY 4.0 | Back-corner specimen (3 of 12, LOD0) | `assets/plants/lilac_v*/` |
| calendula | Orange flowers - calendula, by Maf'j Alvarez | [Sketchfab](https://sketchfab.com/3d-models/orange-flowers-calendula-59a9c7226ded4090809783702d5da478) | CC BY 4.0 | Bed front, window boxes | `assets/plants/calendula_v*/` |
| margarita | Margarita flower bush, by Maf'j Alvarez | [Sketchfab](https://sketchfab.com/3d-models/margarita-flower-bush-c88faac7729b49e688dbc4d95f182168) | CC BY 4.0 | Bed front, window boxes | `assets/plants/margarita_v*/` |
| gazania | flower_gazania | [Poly Haven](https://polyhaven.com/a/flower_gazania) | CC0 | Bed front, window boxes | `assets/plants/gazania_v*/` |
| empodium | flower_empodium | [Poly Haven](https://polyhaven.com/a/flower_empodium) | CC0 | Bed front | `assets/plants/empodium_v*/` |
| shrub_02 | shrub_02 | [Poly Haven](https://polyhaven.com/a/shrub_02) | CC0 | Foundation shrub | `assets/plants/shrub_02_v*/` |
| shrub_03 | shrub_03 | [Poly Haven](https://polyhaven.com/a/shrub_03) | CC0 | Bed front perennial | `assets/plants/shrub_03_v*/` |
| searsia | Searsia lucida | [Poly Haven](https://polyhaven.com/a/searsia_lucida) | CC0 | Foundation and mass shrub (2 of 7, the pruned-height ones) | `assets/plants/searsia_v*/` |
| shrub_04 | Shrub 04 | [Poly Haven](https://polyhaven.com/a/shrub_04) | CC0 | Low mass shrub between groups | `assets/plants/shrub_04_v*/` |
| fern | Fern 02 | [Poly Haven](https://polyhaven.com/a/fern_02) | CC0 | Filler, shade | `assets/plants/fern_v*/` |

Sketchfab models are CC BY 4.0 ([licence](https://creativecommons.org/licenses/by/4.0/)): the credit lines above
are the attribution. Changes to all: re-cut, decimated, rescaled, recoloured into the albedo band.

## People
| Asset | Source | Licence | Used for | Path |
|---|---|---|---|---|
| Microsoft Rocketbox avatars + animations (pinned subset: Adults, Children, everyday professions; walk, idle and waiting clips) | [Microsoft Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox) @ `0943055` | **MIT** (not CC0: keep the notice, `assets/agents/LICENSE-rocketbox.md`) | Pedestrians (phase 2, after the Isaac probe) | `assets/agents/rocketbox/`, **not in git**: `scripts/assets/fetch_rocketbox.py` downloads and checks it from `assets/agents/rocketbox.lock.json` |
| 14 people converted from Rocketbox (6 women, 6 men, 2 children: Female_Adult_01/04/06/09/14, Business_Female_01, Male_Adult_03/04/08/12/17, Delivery_Male_01, Female_Child_01, Male_Child_02) | [Microsoft Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox) @ `0943055` | **MIT** (notice: `assets/agents/LICENSE-rocketbox.md`) | Pedestrians. **Changes:** posed once in the walk clip (f_walk_neutral_01 / m_walk_neutral_02) at heel strike, the clip's joint rotations retargeted onto each avatar's own bones; turned to Z up, facing +X, feet on z = 0; written as USD (one mesh per material); colour textures resized to 1K (JPEG, PNG for hair cut-outs); normal and specular maps not used. Skinned rig (default): UsdSkel skeleton and skinned meshes, joint scale baked out, a child's hip travel scaled to its legs; the walk clip as an in-place cycle and an idle (f/m_idle_neutral_01) as shared SkelAnimation clips | `assets/people/`, built by `scripts/build/build_people.py` |

Rocketbox credit: Gonzalez-Franco, M., Ofek, E., Pan, Y., et al. (2020). *The Rocketbox Library and the
Utility of Freely Available Rigged Avatars.* Frontiers in Virtual Reality 1:561558.


## Cars
All **CC BY 4.0** ([licence](https://creativecommons.org/licenses/by/4.0/)), downloaded from Sketchfab on Dec 6, 2026.
Built into `assets/cars/` by `scripts/build/build_cars.py` (manifest `assets/cars/library.json`).
**Changes made to every model:** converted from FBX to USD (UsdPreviewSurface materials, one UV set);
wheels removed from the body and one wheel kept as its own asset; turned to nose +X, Z up, metres; scaled
to a car class from `python/neighborhood/vehicles.py` (uniform scale to the class wheelbase, up to 8 %
extra width for the track, body raised or lowered to the class wheel height, wheel scaled to the class
tyre radius); textures resized to 1K and re-encoded; paint recoloured per car in the scene.

| Model | Author | Source | Licence | Class | Extra changes | Path |
|---|---|---|---|---|---|---|
| Generic passenger car pack (Sedan, Wagon, Hatchback, SUV, minivan, Pickup used) | comrade1280 | [Sketchfab](https://sketchfab.com/3d-models/generic-passenger-car-pack-20f9af9b8a404d5cb022ac6fe87f21f5) | CC BY 4.0 | sedan, sedan, hatchback, suv_large, minivan, pickup | Split out of one file into six cars; paint pixels found by hue and turned grey (`*_paint.jpg`) so the scene can recolour them; the SUV keeps its baked black paint; glass made a flat transparent material; Compact, Coupe, Sport and Offroad not used | `assets/cars/pack_*/`, `assets/cars/textures/generic-passenger-car-pack/` |
| Kiri '10 - Low poly model | DanielZhabotinsky | [Sketchfab](https://sketchfab.com/3d-models/kiri-10-low-poly-model-7fd6e15785fa4aa9bfd6e31eb7c97ba6) | CC BY 4.0 | sedan | Height (bump) and car-paint flake maps not used | `assets/cars/kiri10/`, `assets/cars/textures/kiri-10-low-poly-model/` |
| Ace '11 - Low Poly model | DanielZhabotinsky | [Sketchfab](https://sketchfab.com/3d-models/ace-11-low-poly-model-055ff8a21b8d4d279debca089e2fafcd) | CC BY 4.0 | hatchback | As Kiri '10 | `assets/cars/ace11/`, `assets/cars/textures/ace-11-low-poly-model/` |
| Urban '10 - Low poly model | DanielZhabotinsky | [Sketchfab](https://sketchfab.com/3d-models/urban-10-low-poly-model-2866efdfa943484391ef8313768e074d) | CC BY 4.0 | suv | As Kiri '10 | `assets/cars/urban10/`, `assets/cars/textures/urban-10-low-poly-model/` |
| 2015 Hyundai Tucson | razor24 | [Sketchfab](https://sketchfab.com/3d-models/2015-hyundai-tucson-7674a3bd168a451daf73fc0a33d39589) | CC BY 4.0 | suv | Untextured: flat materials made from its material names; wheel decimated from 3,046 to ~1,900 triangles | `assets/cars/tucson15/` |


## Trees
The tree models are our own: grown with the SideFX Labs tree tools in Houdini (`neighborhood_houdini.tree_library`,
species and settings in `python/neighborhood/tree_library.py`) and saved as `assets/trees/<Species>_v<N>.usdc`
(`library.json` lists them). Leaves and needle sprays are pieces traced from the photographed atlases below, keeping
the photo's colour; bark uses the bark maps.

| Map | Asset | Source | Licence | Res | Used for | Path |
|---|---|---|---|---|---|---|
| Oak leaves | `tree_small_02` (leaf atlas) | [Poly Haven](https://polyhaven.com/a/tree_small_02) | CC0 | 1K | Oak leaf pieces | `assets/trees/textures/tree_small_02_leaves_diff_1k.jpg` |
| Spruce twigs | `fir_tree_01` (twig atlas) | [Poly Haven](https://polyhaven.com/a/fir_tree_01) | CC0 | 1K | Spruce needle sprays | `assets/trees/textures/fir_tree_01_twig_diff_1k.jpg` |
| Azalea leaves | `shrub_04` (leaf atlas) | [Poly Haven](https://polyhaven.com/a/shrub_04) | CC0 | 1K | Azalea leaf pieces | `assets/trees/textures/shrub_04_diff_1k.jpg` |
| Bark | `bark_brown_02` | [Poly Haven](https://polyhaven.com/a/bark_brown_02) | CC0 | 1K | Broadleaf bark | `assets/trees/textures/bark_brown_02_diff_1k.jpg` |
| Bark | `pine_bark` | [Poly Haven](https://polyhaven.com/a/pine_bark) | CC0 | 1K | Spruce bark | `assets/trees/textures/pine_bark_diff_1k.jpg` |

**Unconfirmed:** whether geometry grown with SideFX Labs under a Houdini Indie licence carries any condition when
shipped as USD. We found no such restriction for Labs output and the USD itself carries no Indie marker, but we have no
SideFX statement on it.

## Ground textures
Lawns, verges, drives, walks, patios, curbs, sidewalks and roads (`python/neighborhood/yard_textures.py` picks a set per
surface; the ground MaterialX graphs blend two sets by noise where a surface has two). All downloaded Dec 5, 2026.
Changes: none to the files; colour is tinted in the material (target albedo ÷ the map's measured mean).

| Asset | Source | Licence | Res | Used for | Path |
|---|---|---|---|---|---|
| `Grass001`, `Grass004` | [ambientCG](https://ambientcg.com/view?id=Grass001), [ambientCG](https://ambientcg.com/view?id=Grass004) | CC0 | 2K | Lawns, verge grass strips | `assets/yards/textures/Grass00*/` |
| `Asphalt031`, `Asphalt033` | [ambientCG](https://ambientcg.com/view?id=Asphalt031), [ambientCG](https://ambientcg.com/view?id=Asphalt033) | CC0 | 2K | Roads (031 only), asphalt drives | `assets/yards/textures/Asphalt03*/` |
| `Concrete034`, `Concrete046` | [ambientCG](https://ambientcg.com/view?id=Concrete034), [ambientCG](https://ambientcg.com/view?id=Concrete046) | CC0 | 1K | Walks, sidewalks, curbs, pool decks | `assets/yards/textures/Concrete0*/` |
| `Gravel022`, `Gravel023` | [ambientCG](https://ambientcg.com/view?id=Gravel022), [ambientCG](https://ambientcg.com/view?id=Gravel023) | CC0 | 1K | Gravel drives | `assets/yards/textures/Gravel02*/` |
| `WoodChips002` | [ambientCG](https://ambientcg.com/view?id=WoodChips002) | CC0 | 1K | Mulch beds | `assets/yards/textures/WoodChips002/` |
| `PavingStones054` | [ambientCG](https://ambientcg.com/view?id=PavingStones054) | CC0 | 1K | Flagstone walks | `assets/yards/textures/PavingStones054/` |
| `precast_stone_paving` | [Poly Haven](https://polyhaven.com/a/precast_stone_paving) | CC0 | 1K | Flagstone, bluestone (tinted) | `assets/yards/textures/precast_stone_paving/` |
| `rectangular_paving`, `patterned_paving` | [Poly Haven](https://polyhaven.com/a/rectangular_paving), [Poly Haven](https://polyhaven.com/a/patterned_paving) | CC0 | 1K | Brick walks (tinted brick red), patio pavers | `assets/yards/textures/{rectangular,patterned}_paving/` |
| `patio_tiles`, `square_brick_paving` | [Poly Haven](https://polyhaven.com/a/patio_tiles), [Poly Haven](https://polyhaven.com/a/square_brick_paving) | CC0 | 1K | Patio pavers | `assets/yards/textures/{patio_tiles,square_brick_paving}/` |


## Made by us (no third-party source)
| What | Built by | Path |
|---|---|---|
| House kit: windows, doors, shutters, garage doors, coach lights | `scripts/assets/build_house_kit.py` | `assets/houses/kit/` |
| Prop kit: lamp post, basketball hoop, long dining table, pool gate | `python/neighborhood/prop_kit.py` | `assets/props/kit_*/` |
| Fences, walls, hedges, curbs, sidewalks, roads, house shells and roofs | the HDA chain, per scene | (in each scene's layers) |
| Trees (geometry) | SideFX Labs tree tools, `neighborhood_houdini.tree_library` | `assets/trees/*.usdc` |
| Sky image | Preetham clear sky + CIE overcast, computed in numpy (`python/neighborhood/sky.py`), per scene | `assets/environment/sky.exr` in each scene |
| Road crack and wear maps | `python/neighborhood/road_cracks.py`, `road_wear.py`, per scene | (in each scene's assets) |
| Hedge leaf tile | baked from Poly Haven `shrub_04` (above) by `scripts/build/build_hedge_texture.py` | `assets/yards/textures/hedge_leaves/` |
