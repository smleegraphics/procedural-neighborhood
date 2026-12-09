#!/bin/bash
# The REAL preset export run (docs/internal/GPU_SESSION_RUNBOOK.md §1), one command, from the worktrees root:
#
#   bash gpu-runbook/isaac/gpu_session/presets_real_run.sh \
#        --merge origin/feat/presets-12 --merge origin/fix/convex-faces \
#        --face-check 'PYTHONPATH=python .venv/bin/python -m neighborhood.mesh_faces {scene}'
#   (v2-road's check, on fix/convex-faces until it merges: one line per mesh whose faces aren't convex + planar,
#    exit 1 if any; pxr + numpy, ~12 s on seed 7. Today's exports fail it, fix/convex-faces exports pass.)
#
# 1. a fresh worktree presets-real at --base (origin/main) on a local branch (never pushed); merges each --merge ref
#    with --no-commit; any code/asset conflict stops it (docs/*.md-only conflicts keep both sides) (merging is the branch owners' job: a binary HDA conflict needs the
#    edit scripts re-run in Houdini), then an import check, then a local merge commit;
# 2. .venv / .deps/hython from a sibling checkout (a new worktree has neither), the gpu_session scripts from
#    feat/gpu-runbook;
# 3. exports bryn_mawr_default + every preset (minus --skip) one at a time through ../heavy.sh at normal priority,
#    recording queue wait vs export time (out/gpu_session/exports.json);
# 4. runs the face check on every exported scene ({scene} -> its scene.usda) and preflight's own check;
#    exit 1 if any export, face check or file check fails. Nothing is uploaded.
# --only: which preflight variants/groups to export (default presets,bryn_mawr_default). HEAVY_PRIORITY=1 in the
# environment reaches ../heavy.sh (first in line; it cannot pre-empt a running job).
set -u
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)            # the worktrees root (this file is in <root>/<wt>/isaac/gpu_session)
REPO=~/Documents/repos/neighborhood-generator
BASE=origin/main; MERGES=(); FACE=""; SKIP=""; NAME=presets-real; SIBLING=presets2; ONLY=presets,bryn_mawr_default
while [ $# -gt 0 ]; do case "$1" in
  --base) BASE=$2; shift 2;; --merge) MERGES+=("$2"); shift 2;; --face-check) FACE=$2; shift 2;;
  --skip) SKIP=$2; shift 2;; --name) NAME=$2; shift 2;; --sibling) SIBLING=$2; shift 2;; --only) ONLY=$2; shift 2;;
  *) sed -n '2,18p' "$0"; exit 2;; esac; done
WT=$ROOT/$NAME
say() { echo "$(date +%H:%M:%S) $*"; }
[ -e "$WT" ] && { say "$WT exists: remove it (git worktree remove $WT) or pass --name"; exit 2; }
git -C $REPO fetch -q origin || exit 1
git -C $REPO worktree add -q "$WT" -b "test/$NAME-$(date +%m%d%H%M)" "$BASE" || exit 1
cd "$WT"
for m in "${MERGES[@]}"; do
  say "merge $m"
  if ! git merge --no-autostash --no-commit --no-ff "$m" >/dev/null 2>&1; then
    U=$(git diff --name-only --diff-filter=U)
    if [ -n "$U" ] && ! echo "$U" | grep -qv '^docs/.*\.md$'; then
      # Only docs conflict (two branches appending rows to the same table): keep both sides. This branch is a
      # local test merge, never pushed; the exports don't read docs. Any code/asset conflict still stops below.
      for f in $U; do
        git merge-file -p --union <(git show ":2:$f") <(git show ":1:$f") <(git show ":3:$f") > "$f" && git add "$f"
      done
      say "docs-only conflict in $(echo $U) resolved by keeping both sides (local test branch)"
    else
      say "CONFLICT merging $m into $BASE: $(echo $U)"
      git merge --abort 2>/dev/null; say "stopped: the branch owner must merge main first"; exit 1
    fi
  fi
  git commit -q -m "local test merge: $m (presets real run, not pushed)" || true
done
ln -s "../$SIBLING/.venv" .venv 2>/dev/null; cp -R "../$SIBLING/.deps" .deps 2>/dev/null
git checkout -q origin/feat/gpu-runbook -- isaac/gpu_session 2>/dev/null || git checkout -q feat/gpu-runbook -- isaac/gpu_session
git reset -q isaac/gpu_session
say "import check"
.venv/bin/python -c "import sys; sys.path[:0]=['python']; import neighborhood.params, neighborhood.presets, neighborhood.usd_checks; print('imports ok')" || exit 1
say "exports (one at a time, ../heavy.sh normal lane)"
.venv/bin/python isaac/gpu_session/preflight.py export --only "$ONLY" ${SKIP:+--skip "$SKIP"}
EXP=$?
FAIL=0
if [ -n "$FACE" ]; then
  for d in out/gpu_session/*/; do
    [ -f "$d/scene.usda" ] || continue
    cmd=${FACE//\{scene\}/$d/scene.usda}
    if bash -c "$cmd" > "$d/../$(basename $d).faces.log" 2>&1; then say "faces OK   $(basename $d)"; else say "faces FAIL $(basename $d) (log $(basename $d).faces.log)"; FAIL=1; fi
  done
else
  say "WARNING: no --face-check given: the convex-faces check was NOT run"
fi
.venv/bin/python isaac/gpu_session/preflight.py check --only "$ONLY" ${SKIP:+--skip "$SKIP"}
CHK=$?
.venv/bin/python -c "import json; r=json.load(open('out/gpu_session/exports.json'))
print(f\"{'preset':26} {'queue s':>8} {'export s':>8} {'MB':>6}  check\")
[print(f\"{k:26} {str(v['queue_s']):>8} {str(v['export_s']):>8} {str(v['size_mb']):>6}  {v['check'] if v['check']=='OK' else 'FAIL'}\") for k,v in r.items()]"
[ $EXP = 0 ] && [ $FAIL = 0 ] && [ $CHK = 0 ] && { say "PRESETS REAL RUN OK ($WT/out/gpu_session)"; exit 0; }
say "PRESETS REAL RUN FAILED (export=$EXP faces=$FAIL check=$CHK)"; exit 1
