#!/bin/bash
# Set up a fresh Brev GPU box for a session (Dec 8: fallback isaac-aws-l4 when isaac-s2-gcp could not be placed).
# Run on the Mac from the integration worktree (the code that is filmed):
#   bash isaac/gpu_session/box_setup.sh <host>
# 1. checks the GPU and Docker's GPU runtime; makes ~/isaac/{repo,scenes,results,kitcache/kit,clips/ctl,site}
# 2. pulls NVIDIA's Isaac Sim 6.0.0 image from NGC ON THE BOX (no private-registry copy: licence) and tags it
#    isaac-warm:local, the scripts' default image name; prints how long the pull took. If the pull needs an NGC login,
#    it stops and says so (Sam logs in; this script never reads or writes tokens).
# 3. sends the code the box runs: isaac/{gpu_session,exts,gpu,run_headless.py} from this checkout.
# The scenes go up with preflight.py upload; the shader cache starts empty (the first open compiles, ~9 min on seed 7;
# run_all.sh mounts ~/isaac/kitcache/kit once it holds files: seed it with `docker cp gs_<id>:/isaac-sim/kit/cache/. ~/isaac/kitcache/kit/`).
set -u
H=${1:?host}
IMG=nvcr.io/nvidia/isaac-sim:6.0.0
say() { echo "$(date +%H:%M:%S) $*"; }
say "GPU + docker on $H"
ssh -o ConnectTimeout=20 "$H" 'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && docker --version && df -h ~ | tail -1 && nproc' || { say "cannot reach $H"; exit 1; }
ssh "$H" 'mkdir -p ~/isaac/repo/isaac ~/isaac/scenes ~/isaac/results ~/isaac/kitcache/kit ~/isaac/clips/ctl ~/isaac/site && chmod a+rwx ~/isaac ~/isaac/results ~/isaac/clips ~/isaac/clips/ctl'
say "code -> $H:isaac/repo/isaac"
rsync -a --delete isaac/gpu_session isaac/exts isaac/gpu "$H":isaac/repo/isaac/ && rsync -a isaac/run_headless.py "$H":isaac/repo/isaac/
say "pull $IMG on the box"
t0=$(date +%s)
if ! ssh "$H" "docker pull -q $IMG > ~/isaac/pull.log 2>&1 || sudo docker pull -q $IMG >> ~/isaac/pull.log 2>&1"; then
  ssh "$H" 'tail -3 ~/isaac/pull.log'
  say "PULL FAILED: if it says unauthorized, Sam runs: ssh $H 'docker login nvcr.io' (key from NGC); then rerun"; exit 1
fi
ssh "$H" "docker tag $IMG isaac-warm:local && docker images --format '{{.Repository}}:{{.Tag}} {{.Size}}' | grep -E 'isaac'"
say "pulled in $(( $(date +%s) - t0 )) s"
say "docker GPU runtime check"
ssh "$H" "docker run --rm --gpus all --entrypoint nvidia-smi $IMG -L" || { say "docker cannot see the GPU"; exit 1; }
say "BOX READY: $H (image isaac-warm:local = $IMG; empty shader cache)"
