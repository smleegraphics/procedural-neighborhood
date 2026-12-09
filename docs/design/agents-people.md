# DRAFT: people for the pedestrians (phase 2 planning, Dec 5)

Draft for my review. Nothing here is built yet. Measured = by `scripts/assets/inventory_rocketbox.py` on the
fetched textures; **by eye** = looked at the delivered thumbnails, unverified.

## In short
1. **Rocketbox can't give a balanced skin-tone mix on its own.** Of the 72 avatars we fetched, 8 have brown or
   dark skin, **all men**. There are **no brown or dark-skinned women or girls** in the whole catalogue: the
   43 uniformed avatars we skipped add 11 more brown/dark heads, also all men (police, military, fire,
   construction). The "female" firefighters reuse male head textures behind full masks.
2. **Other gaps:** 4 children (2 girls, 2 boys); about 4 adults look older (grey or white hair, by eye), all men.
3. **My call (parked for 9 pm):** (a) MakeHuman (CC0) to fill brown/dark women, girls and older adults;
   (b) the one useful free RenderPeople scan (Carla: rigged, brown-skinned woman); (c) balance as far as the
   catalogue allows, with a reuse cap. Until I decide, the default is **(c)**.
4. **Clothes recolour works, with one mesh step:** each Rocketbox body has **one** texture holding skin (hands,
   forearms, sometimes legs) **and** clothes, so a per-person tint on that material would tint the skin too.
   The fix is to split the body faces into a clothing subset and a skin subset, both reading the same texture;
   only the clothing subset gets the tint (details below).

## How skin tone was measured
Median colour of the head texture's nose/forehead window (above the mouth, so beards don't count; darkest 25 %
and brightest 5 % of pixels dropped: brows, eyes, nostrils, highlights) → CIELAB → **ITA°** = atan((L* − 50) / b*),
banded as in Chardon et al. 1991 (very light > 55°, light 41–55°, intermediate 28–41°, tan 10–28°, brown −30–10°,
dark < −30°). Each measurement was checked by eye: a swatch of the measured colour was drawn under each
avatar's face texture. Two earlier methods failed that check (beards; black hair plus black clothes), so they
were dropped. These are texture albedos, not skin measured under a lamp: the bands rank the avatars against
each other and aren't absolute. That is why nobody lands in "very light": texture albedos sit darker than
measured skin.

## Counts (ITA bands: very light / light / intermediate / tan / brown / dark)
| Set | Counts | Note |
|---|---|---|
| Our 72 (fetched) | 0 / 0 / 44 / 19 / 5 / 3 | Female_Adult_16 not measured (burqa, single atlas texture) |
| Street-suitable (no swimwear, sports kit, scrubs, chef) | 0 / 0 / 33 / 16 / 5 / 3 | |
| … women and girls | 0 / 0 / 16 / 9 / **0 / 0** | darkest woman: Business_Female_01, ITA 14.5 (tan) |
| … men and boys | 0 / 0 / 17 / 7 / 5 / 3 | brown: Male_Adult_04, _15, _17, Business_Male_05, Delivery_Male_01; dark: Male_Adult_12, _18, Male_Child_02 |
| The 43 skipped (uniforms) | 0 / 1 / 12 / 13 / 10 / 5 | all brown/dark are men; 5 pairs share one head texture (e.g. Fire_Female_02 = Fire_Male_02), so it's 11 distinct brown/dark heads; Police_Female_01 / Police_Male_02 not measurable (masked head texture) |

Skipped avatars' skin can't be "recoloured in": their faces are the issue, not their clothes. Their uniforms
could be recoloured, but uniformed police, military and firefighters aren't everyday pedestrians on a
residential street.

## Inventory: our 72
| # | Avatar | Sex | Age (by eye) | L* | ITA° | Band | Outfit (by eye) | Sleeves/legs | Street |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Female_Adult_01 | F | adult | 66.1 | 33.6 | intermediate | pink shirt, jeans | L/L | yes |
| 2 | Female_Adult_02 | F | adult | 66.5 | 33.6 | intermediate | white blouse, denim skirt | L/S | yes |
| 3 | Female_Adult_03 | F | adult | 64.2 | 31.0 | intermediate | purple tank top, black trousers | S/L | yes |
| 4 | Female_Adult_04 | F | adult | 68.1 | 36.6 | intermediate | leather jacket, khakis, boots | L/L | yes |
| 5 | Female_Adult_05 | F | adult | 64.2 | 29.6 | intermediate | pink cardigan, jeans | L/L | yes |
| 6 | Female_Adult_06 | F | adult | 63.9 | 28.0 | tan | white hijab, olive long dress | L/L | yes |
| 7 | Female_Adult_07 | F | adult | 65.7 | 32.2 | intermediate | brown jacket, jeans, boots | L/L | yes |
| 8 | Female_Adult_08 | F | adult | 65.5 | 32.4 | intermediate | grey T-shirt, jeans | S/L | yes |
| 9 | Female_Adult_09 | F | adult | 60.4 | 21.4 | tan | grey cardigan, black trousers | L/L | yes |
| 10 | Female_Adult_10 | F | adult | 67.2 | 27.3 | tan | black abaya + niqab | L/L | yes |
| 11 | Female_Adult_11 | F | adult | 65.1 | 27.0 | tan | brown dress, boots | L/S | yes |
| 12 | Female_Adult_12 | F | adult | 63.3 | 27.1 | tan | black hoodie, denim shorts | L/S | yes |
| 13 | Female_Adult_13 | F | adult | 65.5 | 29.8 | intermediate | grey vest top, jeans | S/L | yes |
| 14 | Female_Adult_14 | F | adult | 64.8 | 28.3 | intermediate | beige jacket, dark jeans | L/L | yes |
| 15 | Female_Adult_15 | F | adult | 64.2 | 29.2 | intermediate | blue blouse, black skirt, boots | L/S | yes |
| 16 | Female_Adult_16 | F | adult | — | — | not measured | blue burqa (face covered) | L/L | yes |
| 17 | Female_Adult_17 | F | adult | 67.6 | 34.0 | intermediate | green T-shirt, jeans | S/L | yes |
| 18 | Female_Party_01 | F | adult | 65.8 | 31.4 | intermediate | white tank top, denim shorts | S/S | yes |
| 19 | Female_Party_02 | F | adult | 64.6 | 23.2 | tan | dark top, mini skirt | S/S | yes |
| 20 | Male_Adult_01 | M | adult | 63.7 | 32.5 | intermediate | striped T-shirt, khaki shorts | S/S | yes |
| 21 | Male_Adult_02 | M | adult | 67.1 | 36.6 | intermediate | beige sweater, black trousers | L/L | yes |
| 22 | Male_Adult_03 | M | older? | 60.2 | 23.8 | tan | grey blazer, dark trousers | L/L | yes |
| 23 | Male_Adult_04 | M | adult | 45.0 | -12.4 | brown | black jacket, olive trousers | L/L | yes |
| 24 | Male_Adult_05 | M | older? | 62.8 | 29.0 | intermediate | tan vest, green jacket | L/L | yes |
| 25 | Male_Adult_06 | M | adult | 66.9 | 34.4 | intermediate | red long-sleeve shirt, jeans | L/L | yes |
| 26 | Male_Adult_07 | M | adult | 60.1 | 19.6 | tan | grey cardigan, jeans | L/L | yes |
| 27 | Male_Adult_08 | M | adult | 64.8 | 29.9 | intermediate | light-blue shirt, dark trousers | L/L | yes |
| 28 | Male_Adult_09 | M | adult | 65.5 | 31.7 | intermediate | navy T-shirt, jeans | S/L | yes |
| 29 | Male_Adult_10 | M | adult | 65.5 | 23.2 | tan | red track jacket, black trousers | L/L | yes |
| 30 | Male_Adult_11 | M | adult | 72.5 | 40.0 | intermediate | black polo, jeans | S/L | yes |
| 31 | Male_Adult_12 | M | adult | 35.6 | -36.1 | dark | denim jacket, jeans | L/L | yes |
| 32 | Male_Adult_13 | M | adult | 66.6 | 33.8 | intermediate | argyle sweater, jeans | L/L | yes |
| 33 | Male_Adult_14 | M | adult | 64.9 | 29.8 | intermediate | grey shirt, khakis | L/L | yes |
| 34 | Male_Adult_15 | M | adult | 52.9 | 5.4 | brown | white kurta, cap | L/L | yes |
| 35 | Male_Adult_16 | M | adult | 70.2 | 40.3 | intermediate | blue T-shirt, jeans | S/L | yes |
| 36 | Male_Adult_17 | M | adult | 50.4 | 0.7 | brown | blue/white hoodie, jeans | L/L | yes |
| 37 | Male_Adult_18 | M | adult | 29.6 | -47.0 | dark | grey hoodie, black trousers | L/L | yes |
| 38 | Male_Adult_19 | M | adult | 56.4 | 13.3 | tan | white thobe, keffiyeh | L/L | yes |
| 39 | Male_Adult_20 | M | adult | 63.6 | 34.5 | intermediate | brown T-shirt, jeans | S/L | yes |
| 40 | Male_Adult_21 | M | adult | 61.5 | 19.6 | tan | white thobe, keffiyeh | L/L | yes |
| 41 | Female_Child_01 | F | child | 63.9 | 27.2 | tan | pink top, jeans | L/L | yes |
| 42 | Female_Child_02 | F | child | 66.5 | 26.1 | tan | hijab, green long dress | L/L | yes |
| 43 | Male_Child_01 | M | child | 68.0 | 35.9 | intermediate | blue sweatshirt, jeans | L/L | yes |
| 44 | Male_Child_02 | M | child | 32.0 | -46.4 | dark | orange T-shirt, shorts | S/S | yes |
| 45 | Business_Female_01 | F | adult | 58.9 | 14.5 | tan | black suit | L/L | yes |
| 46 | Business_Female_02 | F | adult | 65.5 | 32.1 | intermediate | red blazer, trousers | L/L | yes |
| 47 | Business_Female_03 | F | adult | 64.6 | 30.3 | intermediate | skirt suit | L/S | yes |
| 48 | Business_Female_04 | F | adult | 67.8 | 36.7 | intermediate | black suit | L/L | yes |
| 49 | Business_Male_01 | M | adult | 65.0 | 33.7 | intermediate | black suit | L/L | yes |
| 50 | Business_Male_02 | M | adult | 71.3 | 39.0 | intermediate | navy suit | L/L | yes |
| 51 | Business_Male_03 | M | adult | 68.4 | 37.0 | intermediate | black suit | L/L | yes |
| 52 | Business_Male_04 | M | older? | 58.9 | 20.6 | tan | grey suit | L/L | yes |
| 53 | Business_Male_05 | M | adult | 52.7 | 5.8 | brown | black suit | L/L | yes |
| 54 | Business_Male_06 | M | adult | 60.7 | 21.5 | tan | white shirt, black trousers | L/L | yes |
| 55 | Business_Male_07 | M | adult | 65.2 | 29.1 | intermediate | white shirt, jeans | L/L | yes |
| 56 | Chef_Female_01 | F | adult | 64.3 | 31.3 | intermediate | chef whites | L/L | no |
| 57 | Delivery_Male_01 | M | adult | 47.9 | -5.6 | brown | red plaid shirt, jeans | L/L | yes |
| 58 | Gardener_Male_01 | M | older? | 63.5 | 31.4 | intermediate | brown workwear, yellow boots | L/L | yes |
| 59 | Medical_Female_01 | F | adult | 65.1 | 27.0 | tan | white tunic, trousers | S/L | no |
| 60 | Medical_Female_02 | F | adult | 67.8 | 36.9 | intermediate | white coat | L/L | no |
| 61 | Medical_Female_03 | F | adult | 63.7 | 25.2 | tan | paramedic uniform | L/L | no |
| 62 | Medical_Male_01 | M | adult | 63.6 | 28.1 | intermediate | white tunic | L/L | no |
| 63 | Medical_Male_02 | M | adult | 67.2 | 34.8 | intermediate | paramedic uniform | L/L | no |
| 64 | Medical_Male_03 | M | adult | 63.8 | 28.1 | intermediate | doctor coat | L/L | no |
| 65 | Medical_Male_04 | M | adult | 63.9 | 33.0 | intermediate | green scrubs, mask | S/L | no |
| 66 | Medical_Male_05 | M | adult | 64.8 | 33.9 | intermediate | scrubs, apron, mask | S/L | no |
| 67 | Sports_Female_01 | F | adult | 65.1 | 30.8 | intermediate | bikini | S/S | no |
| 68 | Sports_Female_02 | F | adult | 65.0 | 30.0 | intermediate | vest top, black trousers | S/L | yes |
| 69 | Sports_Male_01 | M | adult | 68.1 | 35.5 | intermediate | swim shorts, no top | S/S | no |
| 70 | Sports_Male_02 | M | adult | 66.5 | 33.7 | intermediate | football kit | S/S | no |
| 71 | Sports_Male_03 | M | adult | 56.0 | 11.3 | tan | football kit | S/S | no |
| 72 | Sports_Male_04 | M | adult | 66.8 | 34.0 | intermediate | basketball vest, shorts | S/S | no |


Ages: only "Child" folders are children (Rocketbox labels them). "older?" = grey or white hair, by eye from the
textures and thumbnails (U). No woman looks older.

## Clothes: recolouring without breaking instancing
- **Avatars' own outfits** come first: 58 street-suitable outfits, of which **45 have long sleeves and 49 long legs**.
  Season weighting (Oct 15) works off those two columns (e.g. weight × 0.3 for short sleeves, × 0.2 for shorts).
- **Recolour (my rule: clothing only, never skin):** the Isaac-verified path is a float4 primvar per instance root →
  `UsdUVTexture.inputs:scale` (Isaac-verified). Each Rocketbox body has one material whose texture holds both skin and
  clothes, so the body mesh is split into two **GeomSubsets** by UV island (an offline step, once per avatar):
  *skin* faces (hands, bare arms and legs) keep the plain material; *clothing* faces get a second material that
  reads the same texture through the scale. The tint multiplies the texture, so a red shirt can't turn light
  blue. The clothing material reads a **desaturated copy** of the texture (made offline) so any palette colour
  works; the skin material keeps the original. Faces whose UV island mixes skin and cloth (a sleeve edge) go
  with the larger share. Count per avatar: not measured yet (needs the FBX UVs).
- **Palette:** real clothing colours (navy, black, grey, denim, olive, burgundy, camel, white, a few brights),
  weighted per garment kind; picked per person through `variety.py` (own random stream per person; neighbour
  rule so people walking near each other differ).

## Mix, tunable (variety.py)
- One variety Spec per age group, with a variant per avatar. Weights: `balanced` (equal weight per skin band,
  split across the avatars in it) or `match_area` (Lower Merion / Bryn Mawr census mix; figures to fill from
  the Census tables, not looked up yet).
- **Reuse cap (default until I decide):** at most `people_avatar_repeat` copies of one avatar within
  `people_repeat_radius` metres (variety.py's neighbour rule already does "drop pairs used within the radius").
  With 8 brown/dark avatars and a cap of 1 per 80 m, a balanced crowd of 30 can't stay balanced: the weights
  give way to the cap, and the manifest records the mix actually achieved.
- Heights: real ranges by age and sex (e.g. US adult women ~1.52–1.75 m, men ~1.65–1.90 m, CDC NHANES; to cite
  properly), Rocketbox's own height ±3 % scale.

## Options for the gaps (I decide at 9)
| Option | Fills | Effort (estimate, U) | Risk |
|---|---|---|---|
| (a) MakeHuman / MPFB (CC0) | brown/dark women and girls, older adults, any body | ~0.5 day for the first 6–8 (Blender + MPFB, CC0 skins/clothes, export FBX), +0.5 day to retarget Rocketbox walks onto the MakeHuman skeleton in Houdini; clothing is plainer | plainer look next to Rocketbox; retarget quality unmeasured |
| (b) RenderPeople free scans (CC-BY, Sketchfab; by eye from public previews, no download) | **Carla** (rigged, brown-skinned woman, business wear). The rest: Claudia, Sophia, Nathan (walking), Eric, Dennis: light; Mei: East Asian woman, posed (static); Fabienne & Percy: mother and child, posed (static) | ~1–2 h each with my Sketchfab login; Carla needs a walk retargeted (rigged, not animated) | 1 rigged person only; scan quality far above Rocketbox, so she stands out |
| (c) Catalogue as is + reuse cap | nothing new | none (part of the build) | no brown/dark women at all; say so in the write-up |
| (d) Head swap: brown/dark uniformed men's heads onto civilian men's bodies | more variety among men only | ~2 h, plus re-tinting the body's skin to match | doesn't help women; seams |

Recommendation: (c) now; (a) for brown/dark women and girls and older adults once cars and people work end to
end; (b) Carla if I log in.

## Phase 2 animation: shared walk clips (added Dec 5, from isaac-check's measured build)

- **Problem.** Crowd Import bakes skeleton animation per person per frame: about 9 MB per person for 60 s at 60 fps (isaac-check's corrected number; the first 22 MB figure came from a ROP writing 600 frames). 100 people would be about 0.9 GB of joint data.
- **Design.** One `SkelAnimation` per walk cycle (a few per gait), in `walk_cycle.usd`. Each person's animation prim keeps only `joints` and pulls rotations, translations and scales through USD **value clips**: `clipAssetPaths` = the cycle file, `clipPrimPath` = the cycle, `clipTimes` a sawtooth with a per-person phase. The person's root stays what phase 1 already writes: translate + rotateZ at 10 Hz.
  - A reference with a layer offset can shift or stretch a clip but can't repeat it: people freeze after one cycle. Value clips loop.
  - **Stride rate matches speed, so feet don't slide.** Each sawtooth segment is (s, 0) → (s + CYCLE/rate, CYCLE) with rate = walking speed / 1.214 m/s, the clip's measured in-place speed. Walkers stand still at crosswalk waits and turnarounds: those spans get an idle clip (Rocketbox `static/`), not a stretched walk.
- **Measured (isaac-check, Mac):** 20 people for 4 s: 11.8 MB baked → 0.66 MB shared, mostly root matrices. Karma renders it skinned mid-stride (`results/agents/karma_p1_shared_020_*.png`).
- **Unverified:** whether Isaac Sim 6.0 plays value-clipped skeletal animation. It's in isaac-check's next GPU run (scene `ag_p1_shared_020` against the baked `ag_p1_people_020`). Until it passes, phase 2 builds this behind a switch, with the baked path as the fallback.
- **Reuse, don't fork.** isaac-check's `isaac_probe/build_people_shared.py` is the builder; phase 2 calls it, adding the speed-matched rate and the idle spans.
