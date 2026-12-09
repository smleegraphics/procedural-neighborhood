# Streets v1, DRAFT plan for my OK (no code yet)

## In short
Streets v1 covers PLAN §4.1's v1 column, in breadth-first order (what the reviewers see first comes first):
1. **Roads that look like roads.**
   - Asphalt texture, using the shared material builder, so MaterialX anti-tiling applies to roads too.
   - Rounded curb corners at junctions.
   - Centre lines on the main roads.
2. **Realism numbers** in the manifest and tests, checked against the real Bryn Mawr figures we already measured.
3. **Flag lots and shared driveways**: the deep block interiors, reached by long drives. Half of Bryn Mawr's mapped driveways are over 60 m; ours are short.
4. **Calibration:** a wider spread of lot sizes, frontages and setbacks (RESEARCH §11 targets).
5. **Real-street mode** (OpenStreetMap): needs a download and a licence decision. Proposed to park.

Already done (v0 and yards): main roads and superblocks, the five street patterns plus green blocks, snapped streets with checks, street-front lots with access paths, and per-street sidewalks, curbs and grass strips (`street_edge.py`).

## 1. Roads (the visual jump; about half a day)
- **One merged road surface** per map, with rounded corners where a street meets its parent road. The corner radius is a real curb return by road class: about 6 m local, 9 m collector, 12 m arterial.
  - Built in Python (shapely: union, then close each inside corner with that radius), so the verge, curb and sidewalk bands still follow it exactly.
  - Today `lots.road_surface` and Houdini's per-road sweep are kept in step by measurement (about 1 m² apart). One polygon, used by both, removes that.
- **Mesh:** Houdini triangulates the merged polygon (one `Roads/Surface` mesh, or one per connected piece) instead of sweeping each road.
  - Same prim names downstream: cameras, traffic and checks read centrelines, not meshes.
- **Material:** `author_textured` with the asphalt sets v1-yards already downloaded (Asphalt031 grey, Asphalt033 warm). One per road class, or per street as weathering, picked with `variety.py`.
  - World-scale st, like the houses.
  - Label `road`, a static collider.
  - When the MaterialX probe passes, roads get the same anti-tiling as the ground, because nothing is hand-rolled.
- **Markings:** a double yellow centre line on the arterial and collectors, and white edge lines on the arterial.
  - Thin quads 5 mm above the asphalt, with a paint material. Local streets have none, as in Bryn Mawr.
  - Label `road_marking`, no collider.
- **Checks:**
  - roads cover every centreline
  - no corner sharper than its radius
  - the surface meets the curbs with no gap (the existing ground-gap check)
  - every road face has a material and st

## 2. Realism numbers (about an hour)
- **New manifest block `realism`:**
  - share of T-junctions
  - four-way junctions
  - dead ends
  - winding (path length ÷ straight distance, per street)
  - driveway length p50 and p90
  - lot area, frontage and setback percentiles
- **Measured on 3 networks × 10 seeds** and set beside Bryn Mawr's (RESEARCH §10–11):
  - 84% T-junctions
  - driveway median 60 m, p90 110 m
  - lot and setback percentiles
- **Tests** guard the ones that already match (T-share, lots per cul-de-sac). The rest are reported, not enforced, until 3–4 land.

## 3. Flag lots and shared driveways (about a day; the biggest piece)
- **Where:** a block interior deeper than the street-front lots, at least about 1,000 m² clear after them, becomes 1 or 2 flag lots.
  - Each gets a private drive (3 m) between two street-front lots, to the street.
  - Two neighbouring flag lots can share the first part and fork near the back.
  - The shared part is its own prim (`/World/SharedDrives/...`); each lot owns its branch (PLAN §4.1.6).
- **Hand-off:**
  - Lots already record an `access` path and nothing assumes a lot touches its street, so Placement, Yards (the drive zone), Cameras and Traffic read the access path as they do today.
  - Two to check: Yards' drive zone along a long access path, and Traffic's parked cars on shared drives.
- **Checks:**
  - every lot reachable from a street
  - drives don't cross other lots' houses
  - a shared drive serves at most 2 lots
  - driveway lengths reported (item 2)

### Item 3 design (Dec 5, after measuring)
- **Measured room:** over 15 layouts, the block interiors left after street-front lots hold 80 pieces of at least 600 m² (after a 6 m opening). Median 2,800 m², largest about 15,000 m², mostly in cul-de-sac and grid blocks.
- **Reuse the estate path.** An estate is already a lot reached by a private drive, with a house framed from the drive's end. A flag lot is the same thing cut from an ordinary block's interior:
  - Lots: a new kind `flag`, planned after estates and before street-front strips. A site is block land farther from every road than a street-front lot's deepest reach (verge + lot_depth_max), where the smallest house fits.
  - The lot owns its pole: a 6 m strip (the 3.5 m drive and its verges) along the shortest straight line to a road the block borders. The pole never crosses another lot or another pole. Street-front strips are cut around it, so the two lots either side of the pole lose a little frontage, as in a real flag subdivision.
  - Placement, yards and the rest use the estate path, through one property, `Lot.private_drive` (kind estate or flag), rather than more `kind == "estate"` checks.
- **Shared drives (second step):** two flag sites in one interior, within about 40 m of each other, share one pole that forks near the back.
  - The shared part is its own prim, `/World/SharedDrives/Drive_NN` (PLAN §4.1.6); each lot owns only its branch.
  - Checks: a shared drive serves at most 2 lots, and every lot is reachable.
- **Checks:**
  - the pole is inside the lot and touches the road reserve
  - drives don't cross houses or other lots
  - the flag part fits a house
  - the realism numbers report driveway p50 and p90 before and after
- **Touches other streams:** yards.py (one line: `lot.kind == "estate"` becomes `lot.private_drive`). I'll ask v1-yards first.

## 4. Calibration (about half a day, after 3)
- RESEARCH §11 targets:
  - lot area p10–p90 from 173 to 4,679 m² (ours 1,011–2,617)
  - frontage 6–68 m (ours 18–35)
  - setback spread per street side 3.8–16.7 m (ours 0.3–0.5)
  - bigger house footprints
- These touch Lots (widths) and Placement (setbacks, sizes). Flag lots add most of the spread at the large end. Rerun `scripts/analysis/compare_bryn_mawr.py` before and after.

## 5. Real-street mode (proposed: park)
- **What it would take:**
  - an OpenStreetMap extract of Bryn Mawr. The data is **ODbL**: free to use, but anything shipped must credit OSM and stay open.
  - converting its ways into our StreetNetwork: classes, snapping, blocks.
- **Why park it:** about a day with uncertain edges (real junctions are messy), and the brief asks for procedural generation. Item 2's numbers already compare us with the real town.

## Order and checkpoints
Each item is its own commit and checkpoint with before/after media: 1, then 2, then 3, then 4. Item 5 stays parked unless you want it.

## What I need from you
1. OK to the order (roads look first, then numbers, flag lots, calibration)?
2. Markings: centre lines on the main roads only, none on local streets: OK?
3. Real-street mode: park it, OK?
