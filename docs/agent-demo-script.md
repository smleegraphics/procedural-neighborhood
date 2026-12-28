# Scene agent demo script (~3–4 min)

Screen: the Isaac Sim stream large on the left (WebRTC Streaming Client), the agent terminal on the right.
Topology (b): agent + Houdini on the Mac, Isaac on the rented GPU machine (README, "Scene agent").
Type the prompts exactly. Each beat lists what should happen and what to do if it doesn't.

## Before recording

The demo scene isn't exported yet. It waits for #106 (convex faces) and my merges, then comes from final
main. `night/out/seed7_main_9pm` (main 24a347d) has the night lights but not #106. `out/seed7` in the
isaac-agent worktree predates the night lights: at night it only darkens (the agent says so).

1. GPU machine up (I start it). Copy the extension and the scenes:
   ```bash
   ssh isaac-s2-gcp 'mkdir -p ~/isaac/repo ~/isaac/scenes'        # a fresh box has neither
   rsync -a isaac/ isaac-s2-gcp:isaac/repo/isaac/
   rsync -a out/DEMO/ isaac-s2-gcp:isaac/scenes/DEMO/          # DEMO = the demo scene: seed 7, mainline defaults, exported from final main
   ssh isaac-s2-gcp 'bash ~/isaac/repo/isaac/gpu/agent_up.sh /work/scenes/DEMO/scene.usda'
   ssh -o ControlMaster=no -o ControlPath=none -N -L 8899:127.0.0.1:8899 isaac-s2-gcp &   # the agent's channel; the -o keep
                                                                # it off Brev's shared ssh connection (it dies with it)
   ```
2. Connect the streaming client. Wait for the scene to show: the first open compiles MaterialX (4 min 44 s
   for seed 7 on a cold container). After that first load, snapshot it: `ssh isaac-s2-gcp 'docker commit isim
   isaac-warm:DEMO'` (~3 min; it pauses the container). Restarting from the snapshot
   (`ISAAC_IMAGE=isaac-warm:DEMO`) opened seed 7 in ~5 min with MaterialX at 16 s; the extension's own
   open_scene then takes ~1 s.
   Check by eye that the viewport shows no grid or HUD. `agent_up.sh` passes `displayOptions=3094`, but on
   Dec 8 the grid still showed in the agent's captures with it, so expect to switch it off by hand:
   viewport eye icon → Grid off.
3. `PYTHONPATH=python .venv/bin/python -m scene_agent status --config agent/topologies/mac_remote_isaac.toml`
   must say `isaac ping: {... 'ok': True ...}` and list every tool as on.
4. Start the agent:
   `PYTHONPATH=python .venv/bin/python -m scene_agent chat --config agent/topologies/mac_remote_isaac.toml --scene DEMO`

## Beats

| # | Prompt | Expected | If it goes wrong |
|---|---|---|---|
| 1a | Pick a house with a backyard camera and tell me about its cameras. | `find_lots`, then `list_cameras` on a lot it chose from the scene (lot numbers change between exports, so none is named here): its cameras (FrontDoor, Drive, Back), what each guards and its coverage | No answer: check the tunnel (`status`) |
| 1b | Show me the backyard one. | `show_camera` on that lot's Back camera: the stream switches; the agent describes the returned frame | No stream: the agent still gets and describes the frame; show the PNG it saved (path printed) |
| 1c | Hide the traffic and people. | `set_visible` traffic and people off; cars and pedestrians vanish | |
| 2a | Switch to dusk. | `set_time_of_day at=dusk`: the hour the sun is 2° below the horizon on the scene's date (6:29 PM on Oct 15), worked out from the sun model; live: the lighting layer is rewritten as a fresh export at that hour would be, Isaac updates it in place (no reload) | Black or blown-out frame: exposure keys unverified on 6.0; cut |
| 2b | Now night. | `set_time_of_day at=night` (sun 12° down: 7:22 PM on Oct 15, dark sky, lights on), live | as 2a |
| 2c | Give the cameras a wider lens. | `set_camera fov=130` (or a fisheye `sensor`), live: every camera re-aimed for the new lens as an export would, coverage before/after reported | |
| 3 | Fly down the main street toward the cul-de-sac. | `list_streets`, then `fly` along the arterial into a local road ending in a cul-de-sac | Fly stutters: the agent reports fps; record again with fewer waypoints |
| 4a | Make me a denser postwar cul-de-sac neighbourhood at dusk. | Agent names the preset (`postwar_culdesacs_dusk`) and the change (higher home density), `generate` on the Mac (minutes: cut), rsync, `load_scene` in Isaac | Reload hangs: restart with the new scene (automatic). GPU gone: switch to topology (d), below |
| 4b | Show me a front-door camera on a corner lot. | `find_lots corner=true`, then `show_camera` on that lot's FrontDoor; the agent says which roads the lot sits on | |
| 5 | (closing card, in the edit) | | |

Closing card:
> One agent, four setups. Everything on one workstation · Houdini on a laptop with Isaac on a rented GPU ·
> Isaac only, exploring scenes made earlier · Houdini only, generating and rendering with Karma.
> Tools switch on from what's configured; the agent says what's missing and why.

## Fallbacks

- **No stream**: everything still works; each view comes back to the agent as a picture, saved under
  `out/agent_images/`. Record the terminal and cut the pictures in.
- **Reload hang**: automatic. The watchdog sees Kit stop updating and runs `isaac.restart_cmd`
  (`isaac/gpu/agent_restart.sh`), which restarts the container with the scene opened at startup.
  If that fails too, the agent prints the exact restart command.
- **GPU won't start**: topology (d), Houdini only. Run
  `chat --config agent/topologies/houdini_only.toml` and do beats 1a, 2, 4a and 4b with Karma stills
  (`render`; live changes rewrite the scene's files, the next still shows them); skip 1b, 1c and 3
  (they need the live viewport) and say so.

## Rehearsal on the Mac (no GPU, no model)

```bash
# every beat's tool calls against a fake Isaac, including a forced reload hang -> restart:
PYTHONPATH=python .venv/bin/python -m scene_agent rehearse --config agent/topologies/mac_remote_isaac.toml --scene DEMO
# the real model against the fake Isaac (needs your Anthropic credentials):
PYTHONPATH=python .venv/bin/python -m scene_agent chat --config agent/topologies/mac_remote_isaac.toml --fake-isaac --scene DEMO
```
The fake returns placeholder pictures (a card naming the camera and its lens as the fake's open layer
has it); everything else is real: cameras from the manifest, live changes through `neighborhood.live`
and the same in-place layer sync Kit runs, streets and corner lots from the plan.

## GPU probe (first ~15 min of the GPU session)

Checks every Kit call the demo depends on, against the real extension:
```bash
PYTHONPATH=python .venv/bin/python scripts/isaac/agent_probe.py --out out/agent_probe \
  --scene /work/scenes/DEMO/scene.usda --second /work/scenes/OTHER/scene.usda \
  --restart "ssh isaac-s2-gcp 'bash ~/isaac/repo/isaac/gpu/agent_restart.sh {scene}'"
```
P1 channel · P2 open · P3 cameras + captures · P4 hide · P5 refresh_layers (in-place layer sync) · P6 fly fps ·
P7 second scene in one process (the resource-descriptor hang risk) · P8 restart with a scene.
Then one real live change from the Mac, timed end to end:
`PYTHONPATH=python .venv/bin/python -m scene_agent tool --config agent/topologies/mac_remote_isaac.toml --scene DEMO set_camera '{"fov": 112}'`.
Decision: P1–P3 pass → record the live demo. P7 fails but P8 passes → the demo still works, with a
restart cut in beats 2b and 4a. P1 or P2 fails → topology (d) for the recording; read `docker logs isim`.
