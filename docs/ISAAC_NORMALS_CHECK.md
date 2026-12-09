# Isaac check: ground normal maps (≤ 10 minutes)

For the next Isaac GPU session. Decides whether `ground_normals` (LayoutParams; the
"Ground Normal Maps" toggle on NBHD Streets) can stay on by default (I turned it on, Dec 7,
before this check).

## What it is

With the switch on, every ground MaterialX graph (lawns, walks, drives, patios, roads;
`mtlx_looks.author_mtlx`) samples layer 0's NormalGL map at `st` (`ND_image_vector3`, raw) and
feeds it through `ND_normalmap` (tangent space, `scale` = the set's `normal_scale`, 1.0) into
`standard_surface.normal`. On by default; off, the graphs read colour and roughness only.

Already known: both nodes compile in Isaac 6.0 with no red on the probe quads (m7, sessions 3 and
4; m16, session 4). Not known: the real scene's compile time and frame time with them, and whether
Isaac's tangent frame leans the bumps the way Karma does.

## Export (on the Mac, before the session)

    ../heavy.sh .venv/bin/python -c "import sys; sys.path.insert(0, 'tests'); from houdini_run import run_hython; \
      r = run_hython(['-m', 'neighborhood_houdini', 'generate', '--seed', '7', \
      '-o', 'out/st7_normals'], timeout=2400); print(r.stdout[-2000:]); print(r.stderr[-2000:])"

(defaults; or, in the demo hip: Cook Full Build, Write USD). `/World`
customData must read `ground_normals = 1`. Also take `out/orient/` (written by
`scripts/dev/normal_orientation.py`: four tilted quads, Karma reference `orient.png`).

## In Isaac (≤ 10 min)

1. **Orientation (2 min):** open `out/orient/scene.usda` with the default sun and dome. The four
   quads' normal maps lean away from a ramp rising +u, -u, +v, -v. Pass: the same two quads are
   bright as in Karma's `orient.png` (with the 3 pm south-west sun: "+u" and "+v" bright, "-u" and
   "-v" dark). If "+v"/"-v" swap, Isaac's green channel is flipped relative to Karma.
2. **Scene (6 min):** open `out/st7_normals/scene.usda` cold. Note the time until the first frame
   (compile; minimal graph without normals: ~77 s per MaterialX material cold). Look from the
   Lot_0094 Drive camera and one street-level view of the seed-7 arterial T near (160.5, −31.7).
3. **Frame time (2 min):** real-time ms per frame and GPU memory at the same camera, against the
   session-4 minimal numbers (Lot_0094 Drive: 110.5 ms RT, 3.4 GB).

## Pass

- No red pixels anywhere (a failed MaterialX node renders solid red in Isaac).
- Orientation matches Karma (step 1).
- Lawn and asphalt show fine relief at street level, not a flat print.
- Compile time and frame time noted; GPU memory within +1 GB of main (estimate: +78 MiB as RGBA8 with mips, ~156 MiB as half floats; see
  `design/materialx-ground.md`).

Then: add the session's notes to the `MTLX_NODES` comment. If it fails (red, bumps lit the wrong
way, or a cost over budget), set `ground_normals` default off: LayoutParams and the Streets toggle
(`scripts/edits/streets_ground_normals.py`), and note why in PLAN §13.

## Also this session: the cloudy sky dome (≤ 5 min)

The dome image is now 2048 × 1024 (was 1024 × 512) and carries clouds (`sky.clouds`, Dec 7).

- **Dome texture refresh live:** with a scene open, have the scene agent write a new sky EXR
  (a different `cloud_cover` or hour) and point the DomeLight's `inputs:texture:file` at it. Pass: the
  sky in the viewport updates without reopening the stage; note how long the swap takes.
- **2048 dome cost:** frame time and GPU memory with the 2048 dome against a 1024 one
  (`sky.sky_image(..., width=1024)`). Expected: +~17 MB (2048 × 1024 RGBA half floats with mips ≈ 22 MB, against ≈ 6 MB); no frame-time change.
- **Look:** at `cloud_cover` 0.3, 3 pm, clouds visible in a street-level view, not upside down or
  mirrored (the dome's orientation, PLAN / sky.py module doc).
