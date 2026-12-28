#!/usr/bin/env bash
# One-time setup on a new machine. Safe to rerun.
#  1. .venv: Python 3.11 test environment matching Houdini's versions
#  2. .deps/hython: shapely for Houdini's Python (Houdini's own install is not modified)
#  3. Houdini package file so the Houdini UI and hython find our code and HDAs
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
HOUDINI_VERSION="20.5"
HYTHON="${HYTHON:-/Applications/Houdini/Houdini20.5.684/Frameworks/Houdini.framework/Versions/Current/Resources/bin/hython}"
HYTHON_DEPS="shapely==2.1.2"   # keep in step with requirements-dev.txt
PACKAGES_DIR="$HOME/Library/Preferences/houdini/$HOUDINI_VERSION/packages"

echo "== 1/3 test environment (.venv)"
uv venv --quiet --allow-existing --python 3.11 "$REPO/.venv"
uv pip install --quiet --python "$REPO/.venv/bin/python" -r "$REPO/requirements-dev.txt"

echo "== 2/3 shapely for Houdini (.deps/hython)"
"$HYTHON" -m pip install --quiet --disable-pip-version-check --no-deps --upgrade \
    --target "$REPO/.deps/hython" $HYTHON_DEPS

echo "== 3/3 Houdini package file"
mkdir -p "$PACKAGES_DIR"
sed "s|@REPO@|$REPO|" "$REPO/houdini/neighborhood.json.in" > "$PACKAGES_DIR/neighborhood.json"
echo "wrote $PACKAGES_DIR/neighborhood.json (restart Houdini to load it)"

echo "== check: both lines must match"
PYTHONPATH="$REPO/python" "$REPO/.venv/bin/python" "$REPO/scripts/check_env.py"
"$HYTHON" "$REPO/scripts/check_env.py"
