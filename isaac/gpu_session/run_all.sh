#!/bin/bash
# GPU-session driver, ON THE GPU MACHINE (docs/internal/GPU_SESSION_RUNBOOK.md §2-3). Each launch = one fresh container
# from the warm image = one Kit process, so GPU memory is measured clean and one scene's hang can't poison the next
# (Dec 6: "Out of resource descriptors" after a whole neighbourhood, then a hang).
#
#   bash ~/isaac/repo/isaac/gpu_session/run_all.sh setup               # warm image from NGC + our cache (skip if present)
#   bash ~/isaac/repo/isaac/gpu_session/run_all.sh core                # L1-L3: baseline, perf lever, people, night
#   bash ~/isaac/repo/isaac/gpu_session/run_all.sh looks               # L4-L7: dusk, clouds, orient, normals off
#   bash ~/isaac/repo/isaac/gpu_session/run_all.sh phaseA              # Dec 8: curbs, night pair + tonemap, fps, preset stills
#   bash ~/isaac/repo/isaac/gpu_session/run_all.sh curb                # PR #106 curbs before/after (3 views x 2 scenes)
#   bash ~/isaac/repo/isaac/gpu_session/run_all.sh shots <scene> [ids] # recording image sequences (after decisions)
#   bash ~/isaac/repo/isaac/gpu_session/run_all.sh presets             # website: one still per preset scene
#   bash ~/isaac/repo/isaac/gpu_session/run_all.sh clip-host [scene]   # website clips: agent extension + recorder
#   bash ~/isaac/repo/isaac/gpu_session/run_all.sh cold                # optional: cold MaterialX compile time
#   bash ~/isaac/repo/isaac/gpu_session/run_all.sh one <id> <scene> <tasks> [cap_min] [extra runner args]
#
# Launch it detached so an ssh drop can't kill it (Dec 6 lesson), from the Mac:
#   ssh -f $HOST 'setsid nohup bash ~/isaac/repo/isaac/gpu_session/run_all.sh core </dev/null >/dev/null 2>&1 &'
# and follow with:  ssh $HOST 'tail -f ~/isaac/results/session.log'
#
# Watchdog, per launch: KILL when (a) the cap passes (timeout --signal=KILL), (b) the runner's log is silent for
# SILENCE_S (a hung Kit stops printing even at 100 % GPU: the CPU-only check missed a 25-min hang on Dec 6), or
# (c) HARD_STOP (HH:MM, machine local time) passes: then nothing else starts either.
set -u
IMG=${ISAAC_IMAGE:-isaac-warm:local}
# Kit's compiled shaders live in the container (/isaac-sim/kit/cache: shadercache/, nv_shadercache/ - measured Dec 8 by
# listing the files a running open writes; NOT ~/.cache/ov) and die with it: every launch recompiled the scene's
# MaterialX (Dec 8: open_s 546 s). Keep them on the box, shared by every container (one at a time). Seed once from a
# container that has opened the scene:  docker cp gs_<id>:/isaac-sim/kit/cache/. ~/isaac/kitcache/kit/
KITCACHE=${KITCACHE:-$HOME/isaac/kitcache/kit}
CACHE_MOUNT=(); [ -d "$KITCACHE" ] && [ -n "$(ls -A "$KITCACHE" 2>/dev/null)" ] && CACHE_MOUNT=(-v "$KITCACHE:/isaac-sim/kit/cache:rw")
SILENCE_S=${SILENCE_S:-480}
HARD_STOP=${HARD_STOP:-}
W=~/isaac
RES=$W/results
mkdir -p "$RES"
LOG=$RES/session.log
say() { echo "$(date +%T) $*" | tee -a "$LOG"; }

past_hard_stop() {
  [ -z "$HARD_STOP" ] && return 1
  [ "$(date +%s)" -ge "$(date -d "$HARD_STOP" +%s)" ]
}

gpu_sampler() {   # GPU memory/util once a minute into its own file (NOT the runner log: it would mask silence)
  while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader)" >> $RES/gpu.log; sleep 60; done
}

launch() {   # launch ID SCENE_DIR TASKS CAP_MIN [runner args...]
  local id=$1 scene=$2 tasks=$3 cap=$(( ${4:-20} * 60 )); shift 4 2>/dev/null || shift $#
  if past_hard_stop; then say "SKIP $id: past HARD_STOP $HARD_STOP"; return 2; fi
  if [ -n "$scene" ] && [ ! -f "$W/scenes/$scene/scene.usda" ]; then say "SKIP $id: $W/scenes/$scene/scene.usda missing"; return 3; fi
  local out=$RES/$id L=$RES/$id.log
  local other; other=$(docker ps --format '{{.Names}}' | grep -E '^(gs_|isim$)' | head -1)
  if [ -n "$other" ]; then say "SKIP $id: Isaac container $other is still running (one at a time)"; return 4; fi
  if [ -e "$out" ]; then rm -rf "$out.prev"; mv "$out" "$out.prev"; mv "$L" "$L.prev" 2>/dev/null; fi   # keep the last run
  docker logs "gs_$id" >> "$L.prev" 2>/dev/null; docker rm -f "gs_$id" >/dev/null 2>&1
  say "START $id scene=$scene tasks=$tasks cap=$((cap/60))min image=$IMG"
  local sc=(); [ -n "$scene" ] && sc=(--scene "/work/scenes/$scene/scene.usda")
  ( timeout --signal=KILL $cap docker run --rm --name "gs_$id" --runtime nvidia --gpus all --network=host \
      -e NVIDIA_DRIVER_CAPABILITIES=all -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -v $W:/work:rw ${CACHE_MOUNT[@]+"${CACHE_MOUNT[@]}"} \
      --entrypoint /isaac-sim/python.sh "$IMG" ${RUNNER:-/work/repo/isaac/gpu_session/session_runner.py} \
      $( [ -z "${RUNNER:-}" ] && echo "${sc[@]} --out /work/results/$id --tasks $tasks" ) "$@" > "$L" 2>&1
    echo "exit=$?" >> "$L" ) &
  local pid=$! last=-1 idle=0 t0=$(date +%s)
  while kill -0 $pid 2>/dev/null; do
    sleep 30
    local n; n=$(stat -c %s "$L" 2>/dev/null || echo 0)
    if [ "$n" = "$last" ]; then idle=$((idle+30)); else idle=0; last=$n; fi
    if [ $idle -ge $SILENCE_S ]; then say "KILL $id: log silent ${idle}s (last: $(grep '\[gpu\]' "$L" | tail -1))"; docker kill "gs_$id" >/dev/null 2>&1; fi
    if past_hard_stop; then say "KILL $id: HARD_STOP $HARD_STOP"; docker kill "gs_$id" >/dev/null 2>&1; fi
  done
  wait $pid
  say "END $id in $(( $(date +%s) - t0 ))s: $(tail -1 "$L") | $(grep '\[gpu\]' "$L" | tail -1 | cut -c1-160)"
  grep -q 'ALL DONE' "$L"
}

cmd=${1:-}
shift || true
gpu_sampler & SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT
case "$cmd" in
  setup)
    if docker image inspect "$IMG" >/dev/null 2>&1; then say "image $IMG present"; exit 0; fi
    NGC=nvcr.io/nvidia/isaac-sim:6.0.0
    CACHE=${CACHE:-$W/isaac-6.0.0-caches-seed7.tgz}; [ -f "$CACHE" ] || CACHE=$W/isaac-6.0.0-caches.tgz
    say "pull $NGC"; timeout 1200 docker pull -q $NGC || { say "PULL FAILED"; exit 1; }
    say "restore $CACHE into $IMG"
    docker rm -f warm >/dev/null 2>&1
    docker run --name warm -v "$CACHE":/tmp/c.tgz:ro --entrypoint bash $NGC -c 'tar xzf /tmp/c.tgz -C / 2>/dev/null; true' \
      && docker commit warm "$IMG" >/dev/null && docker rm warm >/dev/null && say "image $IMG ready" ;;
  core)
    # Highest value + risk first. L1 carries a), c), the normals/materials look, the dome swap and g) metrics.
    launch L1_day      bryn_mawr_default    control,open,site,fps,ablate,people,look,dome 40 --alt-sky /work/scenes/st7_clouds/assets/environment/sky.exr
    launch L2_near80   st7_near80 control,open,fps,look 20
    launch L3_night    st7_night  control,open,night,fps 20 --fast \
      --cams Lot_0001/Cameras/FrontDoor,Lot_0002/Cameras/FrontDoor,Lot_0003/Cameras/FrontDoor \
      --views-json "${NIGHT_VIEWS:-/work/repo/isaac/gpu_session/night_views.json}"
    launch L3b_nopools st7_night_nopools control,open,fps 15 --fast ;;      # pools cost: fps vs L3 (night-tune)
  looks)
    launch L4_dusk     st7_dusk      open,look 12
    launch L5_clouds   st7_clouds    open,look 12
    launch L6_orient   orient        open,orient 8
    launch L8_glow     night_glow_probe open,cams 8 --cams /World/ProbeCam      # night-tune's optional glow probe
    launch L7_nonormal st7_nonormals control,open,fps,look 20 --fast ;;
  curb)
    # PR #106 before/after (v2-road): same seed-7 defaults, same three cameras; BEFORE = main without the convex split.
    V=/work/repo/isaac/gpu_session/curb_views.json
    launch C_before st7_before_convex open,cams 12 --views-json $V
    launch C_after  bryn_mawr_default open,cams 12 --views-json $V ;;
  shots)
    scene=${1:?scene}; ids=${2:-}
    launch "S_$scene" "$scene" open,shots 45 ${ids:+--shot-filter "$ids"} ;;
  presets)
    # Website preset stills (§2h): one per preset scene, 4 scenes per container (no memory numbers are taken here);
    # a rerun skips stills already in results/isaac-captures/.
    names=(); for d in $W/scenes/*/; do n=$(basename "$d"); [ -f "$d/preset.flag" ] && names+=("$n"); done
    [ ${#names[@]} = 0 ] && { say "no preset scenes (scenes/<name>/preset.flag; preflight upload marks them)"; exit 1; }
    i=0; batch=()
    for n in "${names[@]}"; do batch+=("/work/scenes/$n/scene.usda"); i=$((i+1))
      if [ ${#batch[@]} = 4 ] || [ $i = ${#names[@]} ]; then
        launch "P$i" "" presets 20 --scenes "$(IFS=,; echo "${batch[*]}")" ${PRESET_CAPTURES:+--captures $PRESET_CAPTURES}; batch=(); fi
    done ;;
  phaseA)
    # Dec 8 morning, from last night's local-merge exports (main + #99 + #106), one container at a time, ONE open per
    # scene (an open costs minutes): curbs before -> day (curbs after, motion, tonemap, fps) -> night pair -> presets.
    V=/work/repo/isaac/gpu_session/curb_views.json
    NV=/work/repo/isaac/gpu_session/night_views.json
    FD=Lot_0001/Cameras/FrontDoor,Lot_0002/Cameras/FrontDoor,Lot_0003/Cameras/FrontDoor
    launch C_before  st7_before_convex open,cams 15 --views-json $V
    launch A_day     bryn_mawr_default control,open,cams,motion,tonemap,fps 35 --views-json $V --motion-n 3
    launch N_pools   st7_night         open,night,tonemap,fps 25 --fast --views-json $NV --cams $FD
    launch N_nopools st7_night_nopools open,cams,tonemap,fps 20 --fast --views-json $NV --cams $FD
    PRESET_CAPTURES=/work/results/isaac-captures-premerge "$0" presets ;;
  road001)
    # Sam saw fat curbs at a Road_001 intersection in the streaming viewport (12:01 AM screenshot, scene seed7). Same 12
    # candidate views (3 intersections x 4 azimuths, 28 m up, Kit's default 18.15 mm) through Replicator AND the viewport,
    # in Sam's exact scene, the pre-#106 export (24a347d) and the #106 export.
    RV=/work/repo/isaac/gpu_session/road001_views.json
    launch R_seed7  seed7             open,cams,vpcap 25 --views-json $RV
    launch R_before st7_before_convex open,cams,vpcap 25 --views-json $RV
    launch R_after  bryn_mawr_default open,cams,vpcap 25 --views-json $RV ;;
  tasks)
    # any session_runner tasks on any scene:  tasks <id> <scene> <task,task> <cap_min> [runner args]
    launch "$@" ;;
  script)
    # another worker's Kit script, under the same watchdog/cache/one-container rule:  script <id> <cap_min> <script> [args]
    id=$1; cap=$2; RUNNER=$3; shift 3
    RUNNER=$RUNNER launch "$id" "" "-" "$cap" "$@" ;;
  phaseb-day)
    # Phase B security clips (Dec 8): SCENE (default final_day_c30 = seed 7, cloud_cover 0.3), security_clips.json
    # (near-field filter, first frames, gate). NOT the labels: labels after the clips segfaulted at 20.7 GB of the
    # L4's 23 (the 6 annotators need ~20 GB on their own), so labels-clip runs in its own container.
    launch S_day ${SCENE:-final_day_c30} open,secclips 40 --sec-json /work/repo/isaac/gpu_session/security_clips.json ;;
  secclips)
    # Phase B security clips: SCENE (default final_day), candidates in security_clips.json (pick_security.py on the
    # same export), near-field filter, first frames + a gate (touch results/S_sec/go to skip the wait), then the clips
    launch S_sec ${SCENE:-final_day} open,secclips 40 --sec-json /work/repo/isaac/gpu_session/security_clips.json ;;
  expo)
    # plain open vs the scene agent's renderSettings (exposure), same cameras + frame, one container (Dec 8)
    launch E_expo bryn_mawr_default open,expo,nearfield 30 --views-json /work/repo/isaac/gpu_session/curb_views.json ;;
  vram-nosurr)
    # write-up: how much of seed 7's ~19.7 GB is the surroundings layer. bmd_nosurr = bryn_mawr_default minus
    # @./surroundings.usdc@ in scene.usda (the other files symlinked). Compare open.gpu_mem_after_open_mib with A_day's.
    launch V_nosurr bmd_nosurr open 15 ;;
  phaseA2)
    # the rest of phase A after A_day (Dec 8 restart with the right cache path)
    NV=/work/repo/isaac/gpu_session/night_views.json
    FD=Lot_0001/Cameras/FrontDoor,Lot_0002/Cameras/FrontDoor,Lot_0003/Cameras/FrontDoor
    launch N_pools   st7_night         open,night,tonemap,fps 25 --fast --views-json $NV --cams $FD
    launch N_nopools st7_night_nopools open,cams,tonemap,fps 20 --fast --views-json $NV --cams $FD
    PRESET_CAPTURES=/work/results/isaac-captures-premerge "$0" presets ;;
  labels1)
    # Labelled-data frame-1 check (Phase B prep): Lot_0031 FrontDoor @77.5 s (a walker + a moving car in frame), all
    # six annotators, GPU memory before/after, car/person classes + boxes vs the USD's movers in view.
    launch LB_frame1 bryn_mawr_default open,labels 20 --labels-frames 1 ;;
  labels-clip)
    # The 9 s labelled clip: 270 frames at 30 fps from 72.5 s (the walker passes close at ~75.5 s, cars from 76.5 s).
    # LCAM / LT pick another camera + start (Phase B: the top security pick that passes the near-field filter).
    launch LB_clip "${1:-bryn_mawr_default}" open,labels 40 --labels-camera "${LCAM:-Lot_0031/Cameras/FrontDoor}" \
      --labels-t "${LT:-72.5}" --labels-frames 270 ;;
  clip-host)
    # The website clips' Kit process (§2h): neighborhood.agent + the clip recorder, detached (docker -d, name isim so the
    # agent's restart command and `docker logs isim` work as in DEMO_SCRIPT). clips.py on the Mac drives it.
    scene=${1:-/work/scenes/agent/bryn_mawr_default/scene.usda}
    mkdir -p $W/clips/ctl $RES/clips && chmod a+rwx $W/clips $W/clips/ctl $RES/clips   # made here: the container's
                                                     # uid (1234) would own them and the Mac's control files (ssh as ubuntu) fail
    docker logs isim > "$RES/isim_$(date +%H%M%S).log" 2>&1 || true    # keep the old container's log before rm
    docker rm -f isim >/dev/null 2>&1
    docker run -d --name isim --runtime nvidia --gpus all --network=host -e NVIDIA_DRIVER_CAPABILITIES=all \
      -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -v $W:/work:rw ${CACHE_MOUNT[@]+"${CACHE_MOUNT[@]}"} --entrypoint /isaac-sim/python.sh "$IMG" \
      /work/repo/isaac/gpu_session/clip_host.py --scene "$scene" >> $RES/clip_host.log 2>&1
    ( docker logs -f isim >> $RES/clip_host.log 2>&1 & )
    say "clip host started (scene $scene); log $RES/clip_host.log"
    trap - EXIT; kill $SAMPLER 2>/dev/null; exit 0 ;;
  cold)
    # MaterialX compile cost for the website tile: the PLAIN NGC image (no cache) opens bryn_mawr_default; open_s minus the
    # warm L1 open_s = compile. The empty-stage control first absorbs the generic shader warm-up (~5 min).
    IMG=nvcr.io/nvidia/isaac-sim:6.0.0 launch L0_cold bryn_mawr_default control,open 30 ;;
  one)
    launch "$@" ;;
  *) sed -n '2,20p' "$0"; exit 1 ;;
esac
say "DONE $cmd"
