# Neighborhood Generator

I built a generator that turns a seed and a few settings into a whole suburban neighborhood: streets, houses, yards, trees, cars, people and security cameras, written as layered USD that opens in NVIDIA Isaac Sim, ready to produce labelled camera data. Robots and camera AI need many varied, realistic scenes to train and test on; every new seed is another one. It runs in Houdini 20.5 as a chain of HDAs, in the UI or headless, and the look is my hometown, Bryn Mawr, Pennsylvania.

- **20.0 GB → 3.9 GB of Isaac GPU memory.** A tint on every tree stopped the renderer sharing the tree models; four shared looks per model fixed it.
- **Same seed, same files.** Two runs write byte-identical USD, and a test checks it. The Houdini UI and the headless command share one writer.
- **85 settings, 12 presets.** 8 of the settings change a running Isaac scene live, without Houdini.
- **Ground truth built in.** Labels on nearly every object, colliders, and 3 cameras per home with real sensor presets. Isaac gives RGB, semantic classes, depth and 3D boxes.

- Website (the quickest way to see it): https://smleegraphics.github.io/procedural-neighborhood/
- Code: https://github.com/smleegraphics/procedural-neighborhood

![Karma render of seed 7 at golden hour: the main road curving away between stone, brick and clapboard houses, with a crosswalk, parked cars, lawns and hydrangeas, and the woods behind.](site/img/shots/hero_main_road.jpg)

![Karma render of a white clapboard house with a front porch at dusk: lit windows and coach lights, hydrangeas and a picket fence.](docs/media/porch_house_dusk.jpg)

Both are Karma renders of seed 7 with fewer trees, so the streets show.

The full overview video is [`docs/media/overview.mp4`](docs/media/overview.mp4) (98 s, no sound).

## Quick start

You need a Mac with Houdini 20.5.684 (Indie or higher), [uv](https://docs.astral.sh/uv/) and [Git LFS](https://git-lfs.com). The textures, models and the demo hip are LFS files, so run `git lfs install` before cloning (or `git lfs pull` after).

**1. Set up.**
```bash
./scripts/setup.sh   # test env (.venv), shapely for Houdini (.deps/hython), Houdini package file; then restart Houdini
```
It ends by printing the Python, numpy and shapely versions from both environments. The two lines should match.

**2. Generate.** In Houdini, open `houdini/neighborhood.hiplc`, pick a preset or change settings on **NBHD Streets**, press **Cook Full Build**, then **Write USD** on **NBHD USD Export**. Or run the same nodes headless, which writes the same files:
```bash
HYTHON=/Applications/Houdini/Houdini20.5.684/Frameworks/Houdini.framework/Versions/Current/Resources/bin/hython
$HYTHON -m neighborhood_houdini generate --list-presets
$HYTHON -m neighborhood_houdini generate --preset wooded_lanes_morning -o out/wooded_lanes_morning
$HYTHON -m neighborhood_houdini generate --seed 4 --road-network postwar --set hour=17 -o out/postwar_4
$HYTHON -m neighborhood_houdini generate --set home_density=1.3 -o out/dense
```
`--seed`, `--road-network` and `--set name=value` override whatever the preset says. Each export checks the plan before writing and writes nothing if that fails. The headless run then checks the written USD, prints any problems and exits with an error. You can also run that check yourself, without Houdini:
```bash
PYTHONPATH=python .venv/bin/python -m neighborhood.usd_checks out/postwar_4
```

**3. Open it in Isaac Sim 6.0.** Copy the whole output folder to the GPU machine (assets are referenced by relative path) and open its `scene.usda` with File → Open.

## What you get

One folder per scene. `scene.usda` (Z up, meters, 60 fps, default prim `/World`) stacks these layers:

| Layer | Holds |
|---|---|
| `layout.usdc` | Roads, curbs, markings |
| `homes.usdc` | Houses: the shells plus an instanced kit of windows, doors, shutters and coach lights |
| `dressing.usdc` | Each lot's ground (drive, walk, lawns, beds), verges and open space; fences, walls, hedges, props, garden plants |
| `vegetation.usdc` | Trees: each one labeled, sharing a few models |
| `traffic.usdc` | Parked and moving cars |
| `pedestrians.usdc` | People |
| `security.usdc` | 3 cameras per home, with real sensor and lens presets |
| `surroundings.usdc` | Past the map edge: ground to the horizon, roads running on, trees and houses, hills, haze |
| `environment.usda` | Sun or moon, sky, exposure, night-light schedules |

Next to them are `manifest.json` (the settings, the seed, what's on each lot, each camera's lens and coverage) and `assets/` (the textures and models the scene uses). Almost everything on the map has a semantic label (the garden-bed plants don't yet). Ground, roads, houses and boundaries are static colliders, and cars and people are kinematic bodies.

## How it works

There are 85 settings in `python/neighborhood/params.py`, each with a range and a description. You can set them with `--set`, in a preset, or on the HDAs. The main ones:

| Control | Settings |
|---|---|
| Home density | `home_density` |
| Map size | `map_width`, `map_depth` |
| Road network | `road_network`: `mainline`, `postwar` (cul-de-sacs and loops), `older` (grids and estates) |
| Vegetation | `street_tree_share`, `yard_trees_max`, `woods_spacing`, `parkland_spacing`, `ring_tree_cover` |
| Time and weather | `month`, `day`, `hour`, `cloud_cover`, `night_lights` |
| Security cameras | `camera_sensor`, `camera_fov`, `camera_height`, `camera_night_mode` |
| Traffic and people | `moving_cars`, `walkers`, `cars_home_share` |

The 12 presets in `presets/` are saved settings with a short description, and sometimes a seed and road network. In Houdini, pick one on NBHD Streets under **Preset** and press **Apply Preset**.

8 of the settings are live: the time, date, clouds and night lights, plus the camera sensor, field of view and height. Changing one rewrites only the environment or security-camera layer, so a running Isaac scene updates without Houdini or a new export (`python/neighborhood/live.py`; `tests/test_live.py` exports twice to check each one). Every other setting changes the layout, so you generate again.

Each HDA makes its decisions in plain Python (`python/neighborhood/`), which I can test without Houdini, and uses Houdini nodes for the geometry. The website walks through the stages one at a time. For more depth:

| | |
|---|---|
| [`docs/WRITEUP.md`](docs/WRITEUP.md) | The write-up: what I built, how, results, known limits, what's next |
| [`docs/PLAN.md`](docs/PLAN.md) | The stages, the USD layout and the decision log |
| [`docs/HURDLES.md`](docs/HURDLES.md) | The main hurdles, then every problem I hit and how I solved it |
| [`docs/RESEARCH.md`](docs/RESEARCH.md) | Prior work and the sources behind each decision |
| [`docs/IDEAS.md`](docs/IDEAS.md) | Ideas parked for later |
| [`docs/design/`](docs/design/) · [`docs/checks/`](docs/checks/) · [`docs/reports/`](docs/reports/) | Design notes per system, Isaac checks, and the final GPU-session report |

## Isaac Sim and the scene agent

The scene agent is one Claude agent (model `claude-opus-5-5`) that can generate scenes with Houdini and change a running Isaac Sim scene, through one tool list (`agent/tools.json`). The agent, Houdini and Isaac can run on different machines, and `agent/topologies/` has 4 setups: one workstation, a Mac plus a rented GPU, Isaac only, and Houdini only. `python -m scene_agent status --config <file>` prints what runs where and which tools are off and why. You bring your own credentials (`ant auth login` or `ANTHROPIC_API_KEY`); nothing is stored in the repo.

```bash
# On the GPU machine (Isaac Sim 6.0), streaming:
/isaac-sim/runheadless.sh --ext-folder /work/repo/isaac/exts --enable neighborhood.agent \
    --/exts/neighborhood.agent/scene=/work/scenes/NAME/scene.usda
# or headless (the agent gets pictures back):
/isaac-sim/python.sh /work/repo/isaac/run_headless.py --scene /work/scenes/NAME/scene.usda
# From the Mac, through a tunnel (the extension listens on 127.0.0.1:8899 only, unauthenticated):
ssh -N -L 8899:127.0.0.1:8899 <gpu-host>
PYTHONPATH=python .venv/bin/python -m scene_agent chat --config agent/topologies/mac_remote_isaac.toml --scene NAME
# Rehearse on a Mac against a fake Isaac (no GPU, no model):
PYTHONPATH=python .venv/bin/python -m scene_agent rehearse --config agent/topologies/mac_remote_isaac.toml --scene NAME
```

Example prompts: "Pick a house with a backyard camera and tell me about its cameras.", "Switch to dusk.", "Give the cameras a wider lens.", "Make me a denser postwar cul-de-sac neighborhood at dusk." On the Mac I test it against a fake Isaac that runs the extension's own channel code (`tests/test_scene_agent.py`), and the live changes ran in Isaac Sim during the Dec 8 GPU session.

## How I built it

I designed the system, set the look and made the calls, and Claude Code agents did much of the building. One session acted as coordinator: it kept the plan and a board of work streams, and handed each piece to an agent working in its own git worktree and branch, so several could work at once without stepping on each other. A Houdini MCP let the agents drive a live Houdini session: build nodes, cook them and look at the viewport. Isaac Sim doesn't run on my Mac, so I rented an NVIDIA L4 on Brev for the Isaac checks and tried each feature there before building it for real. The guard rails were tests: plain-Python plan checks, USD checks on every export, Houdini end-to-end tests, and a 300-plan sweep before any change to streets or lots merges. Changes came in as pull requests, and nothing merged without my okay.

## Tests

```bash
.venv/bin/python -m pytest -m "not houdini"   # fast suite: plan + USD checks, no Houdini (a few minutes)
.venv/bin/python -m pytest -m houdini         # Houdini end-to-end exports (needs hython; slower)
.venv/bin/python -m pytest -m sweep --sweep tests/test_mobility.py   # seeds 0-99 on every road network (~60 CPU-min)
```
Tests run on 4 workers by default (`pytest.ini`). Use `-n auto` for every core, or `-n 0` to run them one at a time (for pdb). The Houdini tests run the code of the checkout they live in (`tests/houdini_run.py`). Run the sweep before merging any change to street, lot or mobility geometry, because it can catch a rare junction that a handful of seeds usually misses.

## Repo layout

```
houdini/            the demo hip (neighborhood.hiplc) and the HDAs (otls/), hip_overrides.json
python/
  neighborhood/         every decision, in plain Python: plan stages, USD authoring, checks (no Houdini needed)
  neighborhood_houdini/ the Houdini side: HDA callbacks, Python SOPs, headless `generate`, the USD export
  scene_agent/          the scene agent: tools, configs, a fake Isaac for tests
presets/            the 12 presets (JSON)
assets/             third-party and generated models and textures (Git LFS); credits in ASSETS.md
isaac/              the Isaac Sim extension the agent talks to (exts/), headless runner, GPU-session tooling
agent/              the agent's tool list and the 4 machine setups (topologies/)
scripts/
  setup.sh, check_env.py, package.py, pr_media.py   setup, environment check, the release zip, renders
  edits/            repeatable HDA and hip edits (how every HDA change was made)
  build/            asset builds (cars, people, plants, props)
  assets/           asset fetching, kit building and texture measuring
  analysis/         layout digests, Bryn Mawr comparison, camera maps and calibration, previews
  isaac/            Isaac probes and checks
  site/             builds the website's data
  dev/              look-development stages
site/               the website (static HTML; open site/index.html)
tests/              pytest: fast plan and USD tests, Houdini end-to-end exports, many-seed sweeps
docs/               write-up, plan, research, hurdles, ideas; design/ notes, checks/, reports/, media/
```

## Packaging

```bash
.venv/bin/python scripts/package.py --ref origin/main --out dist/neighborhood-generator.zip
```
This builds the release zip from a committed ref (with `git archive`, so nothing untracked gets in) and fills in the Git LFS files from the local store. It leaves out `CLAUDE.md`, `.claude/`, secret-looking files, PDFs and build junk, then scans every file and fails on an LFS pointer, a credential-looking string or a hit from a deny list kept outside the repo (`--deny`, default `~/.config/nbhd-package-deny.txt`). A shipped hip shouldn't hold an absolute home path, so save and close Houdini, then run `.venv/bin/python scripts/edits/neutral_hip_save.py`. `--with-scene out/seed_7` adds a pre-generated export.

## Credits and licenses

The houses, the house kit, the trees and a few props are my own, built in Houdini. The rest come from Poly Haven and ambientCG (CC0), Sketchfab (CC BY 4.0) and Microsoft Rocketbox (MIT). [`ASSETS.md`](ASSETS.md) lists every third-party asset with its source, license and what I changed. The CC BY 4.0 credits there should travel with any copy.

The scene files are Houdini Indie files (`.hiplc`, `.hdalc`). A studio on commercial Houdini would probably want them converted, and SideFX offers a one-time conversion of Indie files and HDAs when a studio first buys a perpetual Houdini FX or Core license ([SideFX FAQ](https://www.sidefx.com/faq/studio/)). The exported USD is the hand-off format and any USD tool can read it, so a studio probably only needs Houdini to generate new scenes.
