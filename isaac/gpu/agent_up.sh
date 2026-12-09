#!/bin/bash
# On the GPU machine: (re)start Isaac Sim 6.0 with the neighborhood.agent extension, optionally opening a scene.
#   bash ~/isaac/repo/isaac/gpu/agent_up.sh [SCENE_IN_CONTAINER] [stream|headless]
# Layout on the machine: ~/isaac is mounted at /work; this repo's isaac/ folder synced to ~/isaac/repo/isaac
# (rsync -a isaac/ <host>:isaac/repo/isaac/), scenes under ~/isaac/scenes (= /work/scenes).
# stream (default): the WebRTC streaming app (what Sam watches in the Isaac Sim WebRTC Streaming Client).
#   Brev's port gateway renumbers ports, so the container listens on the gateway's numbers (Dec 6 setup):
#   STREAM_IP, SIGNAL_PORT, MEDIA_PORT override them.
# displayOptions=3094: no grid or HUD, the value Isaac 6.0's SimulationApp sets (isaac-feature-probe session 3,
#   run_s3_A.log:384). UNVERIFIED for the streaming app's viewport: DEMO_SCRIPT says to check by eye.
# headless: no viewer; the agent gets PNGs back (isaac/run_headless.py).
# The extension listens on 127.0.0.1:8899 inside the host network; reach it with ssh -L 8899:127.0.0.1:8899 <host>.
set -u
SCENE=${1:-}
MODE=${2:-stream}
IMG=${ISAAC_IMAGE:-isaac-warm:local}
LOG=~/isaac/agent_up.log
STREAM_IP=${STREAM_IP:-75.2.122.140}
SIGNAL_PORT=${SIGNAL_PORT:-26663}
MEDIA_PORT=${MEDIA_PORT:-16555}
echo "$(date +%T) agent_up scene=${SCENE:-none} mode=$MODE image=$IMG" >> $LOG
# Keep the old container's log before removing it: a crash's only evidence is in there (the 08:30 Dec 8
# refresh crash's log was lost to this rm).
mkdir -p ~/isaac/logs
if docker inspect isim >/dev/null 2>&1; then
  docker logs isim > ~/isaac/logs/isim-$(date +%Y%m%d-%H%M%S).log 2>&1
  docker inspect isim --format '{{.State.Status}} exit={{.State.ExitCode}} oom={{.State.OOMKilled}} finished={{.State.FinishedAt}}' >> ~/isaac/logs/isim-$(date +%Y%m%d-%H%M%S).log
fi
docker rm -f isim >/dev/null 2>&1
COMMON=(--name isim --runtime nvidia --gpus all --network=host -e NVIDIA_DRIVER_CAPABILITIES=all -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -v $HOME/isaac:/work:rw)
if [ "$MODE" = headless ]; then
  docker run -d "${COMMON[@]}" --entrypoint /isaac-sim/python.sh "$IMG" /work/repo/isaac/run_headless.py --scene "$SCENE" >> $LOG 2>&1
else
  docker run -d "${COMMON[@]}" --entrypoint /isaac-sim/runheadless.sh "$IMG" \
    --/exts/omni.kit.livestream.app/primaryStream/publicIp=$STREAM_IP \
    --/exts/omni.kit.livestream.app/primaryStream/signalPort=$SIGNAL_PORT \
    --/exts/omni.kit.livestream.app/primaryStream/streamPort=$MEDIA_PORT \
    --/persistent/app/viewport/displayOptions=3094 \
    --/app/player/useFixedTimeStepping=false --/app/runLoops/main/manualModeEnabled=false \
    --/exts/isaacsim.core.throttling/enable_manualmode=false \
    --ext-folder /work/repo/isaac/exts --enable neighborhood.agent \
    "--/exts/neighborhood.agent/scene=$SCENE" >> $LOG 2>&1
fi
echo "$(date +%T) started container isim" >> $LOG
