# Neighborhood Generator

Procedural Bryn Mawr-style suburban neighbourhoods from Houdini, as layered USD for NVIDIA Isaac Sim 6.0.

![Highlights: 15 s](docs/media/overview.gif)

Full overview video (98 s, silent): [`docs/media/overview.mp4`](docs/media/overview.mp4)

Repository: https://github.com/smleegraphics/neighborhood-generator

Generates suburban neighbourhoods in the style of Bryn Mawr, Pennsylvania (streets, lots, houses, yards, trees,
parked and moving cars, walking people, and three security cameras per home) from a few settings and a seed. It runs
in Houdini 20.5 as a chain of HDAs and writes each neighbourhood as layered USD that loads in NVIDIA Isaac Sim 6.0.
Twelve presets. What was built, how, results and known limits: [`docs/WRITEUP.md`](docs/WRITEUP.md).

![A drive security camera in Isaac Sim 6.0: the bryn_mawr_default preset (seed 7), Oct 15, 3 PM](site/img/shots/hero.jpg)

## Quick start
**1. Set up (macOS).** Needs Houdini 20.5.684 (Indie or higher), [uv](https://docs.astral.sh/uv/) and
[Git LFS](https://git-lfs.com) (textures, models and the demo hip are LFS files: `git lfs install` before cloning, or
`git lfs pull` after).
```bash
./scripts/setup.sh   # test env (.venv), shapely for Houdini (.deps/hython), Houdini package file; then restart Houdini
```
It ends by printing the Python, numpy and shapely versions from both environments; the two lines must match.

**2. Generate.** In Houdini: open `houdini/neighborhood.hiplc`, pick a preset or change settings on **NBHD Streets**,
press **Cook Full Build**, then **Write USD** on **NBHD USD Export**. Headless (same nodes, identical files):
```bash
HYTHON=/Applications/Houdini/Houdini20.5.684/Frameworks/Houdini.framework/Versions/Current/Resources/bin/hython
$HYTHON -m neighborhood_houdini generate --list-presets
$HYTHON -m neighborhood_houdini generate --preset wooded_lanes_morning -o out/wooded_lanes_morning
$HYTHON -m neighborhood_houdini generate --seed 4 --road-network postwar --set hour=17 -o out/postwar_4
```
`--seed`, `--road-network` and `--set name=value` override a preset. Every export is checked and refuses to write a
failing scene. To check a scene yourself (no Houdini needed): `PYTHONPATH=python .venv/bin/python -m neighborhood.usd_checks out/postwar_4`.

**3. Open in Isaac Sim 6.0.** Copy the output folder to the GPU machine as a whole (assets are referenced by relative
path) and open its `scene.usda` (File → Open). To drive it live from a chat, see [Scene agent](#scene-agent).

## Main controls
All in `python/neighborhood/params.py` (85 settings, each with a range and a description; `neighborhood.params.schema()`
gives them as JSON), settable with `--set`, in a preset or on the HDAs:

| Control | Settings |
|---|---|
| Home density | `home_density` |
| Map size | `map_width`, `map_depth` |
| Road network | `road_network`: `mainline`, `postwar` (cul-de-sacs and loops), `older` (grids and estates) |
| Vegetation | `street_tree_share`, `yard_trees_max`, `woods_spacing`, `parkland_spacing`, `ring_tree_cover` |
| Time and weather | `month`, `day`, `hour`, `cloud_cover`, `night_lights` |
| Security cameras | `camera_sensor`, `camera_fov`, `camera_height`, `camera_night_mode` |
| Traffic and people | `moving_cars`, `walkers`, `cars_home_share` |

**Presets** are saved settings in `presets/<name>.json`: a description, optionally a seed and road network, and any
settings (unknown names and out-of-range values are refused). In Houdini: NBHD Streets → **Preset** → **Apply Preset**.

**Live and structural settings.** Eight settings are *live* (time, date, clouds, night lights; camera sensor, field of
view, height): changing one rewrites only the environment or security-camera files, so a running Isaac updates in
seconds without Houdini (`python/neighborhood/live.py`; `tests/test_live.py` proves each by exporting twice). Every
other setting is *structural*: generate again.

## Outputs
One folder per scene. `scene.usda` (Z-up, metres, 60 fps, default prim `/World`) sublayers:

| Layer | Holds |
|---|---|
| `layout.usdc` | Roads, curbs, markings |
| `homes.usdc` | Houses: shells plus an instanced kit (windows, doors, shutters, coach lights) |
| `dressing.usdc` | Each lot's ground (drive, walk, lawns, beds), verges and open space; fences, walls, hedges, props, garden plants |
| `vegetation.usdc` | Trees: one labelled, instanceable reference each; copies of a model with the same leaf tint share one prototype |
| `traffic.usdc` | Parked and moving cars |
| `pedestrians.usdc` | People |
| `security.usdc` | Three cameras per home, with real sensor and lens presets |
| `surroundings.usdc` | Past the map edge: ground to the horizon, roads running on, ring trees and houses, hills, haze |
| `environment.usda` | Sun or moon, sky, exposure, night-light schedules |

Plus `manifest.json` (settings, seed, per-lot contents, per-camera lens and coverage, counts) and `assets/` (the
textures and models the scene uses). Heavy layers are binary `.usdc`; the root and the lights stay text. Every surface
and object on the map carries a semantic label except the garden-bed plants; static colliders on ground, roads,
houses and boundaries; kinematic bodies on cars and people.

## Where everything lives
```
houdini/            the demo hip (neighborhood.hiplc) and the HDA chain (otls/), hip_overrides.json
python/
  neighborhood/         every decision, in plain Python: plan stages, USD authoring, checks (no Houdini needed)
  neighborhood_houdini/ the Houdini side: HDA callbacks, Python SOPs, headless `generate`, the USD export
  scene_agent/          the scene agent (Claude): tools, configs, fake Isaac for tests
presets/            the twelve presets (JSON)
assets/             third-party and generated models and textures (Git LFS); credits in ASSETS.md
isaac/              the Isaac Sim extension the agent talks to (exts/), headless runner, GPU-session tooling
agent/              agent tool list and the four machine setups (topologies/)
scripts/
  setup.sh, check_env.py, package.py, pr_media.py   setup, environment check, the reviewers' zip, Karma renders
  edits/            idempotent HDA and hip edits (how every HDA change was made)
  build/            one-off asset builds (cars, people, plants, props)
  assets/           asset fetching, kit building and texture measuring
  analysis/         layout digests, Bryn Mawr comparison, camera maps and calibration, previews
  isaac/            Isaac probes and checks
  site/             builds the project website's data
  dev/              look-development stages
site/               the project website (static HTML; open site/index.html)
tests/              pytest: fast plan and USD tests, Houdini end-to-end exports, many-seed sweeps
docs/               write-up, plan, research, hurdles, ideas; design/ notes, checks/, reports/, media/
```

## Docs
| | |
|---|---|
| [`docs/WRITEUP.md`](docs/WRITEUP.md) | The write-up: what was built, how, hurdles, results, known limits, what's next |
| [`ASSETS.md`](ASSETS.md) | Every third-party asset: source, licence, changes |
| [`docs/PLAN.md`](docs/PLAN.md) | How it works in detail: the stages, the USD layout, the decision log |
| [`docs/HURDLES.md`](docs/HURDLES.md) | The main hurdles, then every problem hit and how it was solved |
| [`docs/RESEARCH.md`](docs/RESEARCH.md) | Prior work and sources behind each decision |
| [`docs/IDEAS.md`](docs/IDEAS.md) | Ideas parked for later |
| [`docs/design/`](docs/design/) · [`docs/checks/`](docs/checks/) · [`docs/reports/`](docs/reports/) | Design notes per system; Isaac checks; the Dec 8 GPU-session report |

## Tests
```bash
.venv/bin/python -m pytest -m "not houdini"   # fast suite: plan + USD checks, no Houdini (a few minutes)
.venv/bin/python -m pytest -m houdini         # Houdini end-to-end exports (needs hython; slower)
.venv/bin/python -m pytest -m sweep --sweep tests/test_mobility.py   # seeds 0–99 on every road network (~60 CPU-min)
```
Tests run on 4 workers by default (`pytest.ini`); `-n auto` uses every core, `-n 0` runs serially (for pdb). Houdini
tests run the code of the checkout they live in (own prefs and package, `tests/houdini_run.py`). Run the sweep before
merging any change to street, lot or mobility geometry: it catches the rare junction a handful of seeds can't.

## Scene agent
Talk to the neighbourhood: one Claude agent (model `claude-opus-5-5`) that generates scenes with Houdini and drives a
live Isaac Sim scene, through one tool list (`agent/tools.json`). Its three parts (agent, Houdini, Isaac) can run on
different machines; four setups are in `agent/topologies/` (one workstation; Mac + rented GPU; Isaac only; Houdini
only). `python -m scene_agent status --config <file>` prints what runs where and which tools are off and why.
Credentials are your own: `ant auth login` (or `ANTHROPIC_API_KEY`); nothing is stored in the repo.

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
Example prompts: "Pick a house with a backyard camera and tell me about its cameras." · "Show me the backyard one." ·
"Hide the traffic and people." · "Switch to dusk." · "Give the cameras a wider lens." · "Fly down the main street
toward the cul-de-sac." · "Make me a denser postwar cul-de-sac neighbourhood at dusk."
Tested on the Mac against a fake Isaac that runs the extension's own channel code (`tests/test_scene_agent.py`); the
live changes ran in Isaac Sim during the Dec 8 GPU session.

## Packaging
```bash
.venv/bin/python scripts/package.py --ref origin/main --out dist/neighborhood-generator.zip
```
Builds the reviewers' zip from a committed ref (`git archive`, so nothing untracked reaches it), resolves Git LFS files
from the local store, leaves out `docs/internal/`, `CLAUDE.md`, `.claude/`, secret-looking files, PDFs and build junk,
then scans every file and fails on an LFS pointer, a credential-looking string or a hit from a deny list kept outside
the repo (`--deny`, default `~/.config/nbhd-package-deny.txt`). A shipped hip must hold no absolute home path: save and
close Houdini, then run `.venv/bin/python scripts/edits/neutral_hip_save.py`. `--with-scene out/seed_7` adds a
pre-generated export.

## Houdini Indie
The scene files are Houdini Indie (`.hiplc`, `.hdalc`). SideFX says Indie files can't be used in a commercial pipeline
and offers a one-time conversion when a studio first buys commercial licences
([SideFX FAQ](https://www.sidefx.com/faq/studio/), [forum thread 217237](https://www.sidefx.com/forum/topic/217237/)).
The hand-off format is the exported USD, which any USD tool reads, so a studio needs Houdini only to *regenerate*.
