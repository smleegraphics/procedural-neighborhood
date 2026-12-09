"""Fetch the pinned Microsoft Rocketbox subset (MIT) into the git-ignored asset cache.

    .venv/bin/python scripts/assets/fetch_rocketbox.py                 # download what's missing or wrong
    .venv/bin/python scripts/assets/fetch_rocketbox.py --check         # verify only, download nothing
    .venv/bin/python scripts/assets/fetch_rocketbox.py --from-clone ~/rocketbox   # copy from a local checkout

The avatars and clips are ~6.8 GB, too big for git (Sam, Dec 5: "keep it out of git and fetch
when necessary"). `assets/agents/rocketbox.lock.json` pins the repo commit and lists every file
with its size and git blob hash; this script reproduces exactly those files under
`assets/agents/rocketbox/` (git-ignored) and checks each one, so a fresh clone plus this script
gives the same assets. Exported scenes carry what they use (scene_assets.copy_assets), so a scene
never needs the cache.

Which files (see the lock): all Adults and Children avatars, the everyday professions (Business,
Sports, Medical, Chef, Gardener, Delivery), each as FBX without the facial rig plus its TGA
textures; and the walk, idle and waiting clips. Uniformed professions, animals and the 3ds Max
sources are left out.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "assets" / "agents" / "rocketbox.lock.json"
CACHE = ROOT / "assets" / "agents" / "rocketbox"
RAW = "https://raw.githubusercontent.com/microsoft/Microsoft-Rocketbox/{commit}/{path}"
CHUNK = 1 << 20


def git_blob_sha1(path: Path) -> str:
    """The hash git gives a file's contents (sha1 of "blob <size>\\0" + bytes)."""
    h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def ok(path: Path, entry: dict) -> bool:
    return path.is_file() and path.stat().st_size == entry["size"] and git_blob_sha1(path) == entry["git_sha1"]


def _download(url: str, dest: Path) -> None:
    tmp = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
        shutil.copyfileobj(r, f, CHUNK)
    tmp.replace(dest)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="verify the cache only")
    ap.add_argument("--from-clone", type=Path, help="copy from a local checkout of the pinned commit instead of downloading")
    ap.add_argument("--cache", type=Path, default=CACHE)
    a = ap.parse_args(argv)
    lock = json.loads(LOCK.read_text())
    files = lock["files"]
    bad, fetched, total = [], 0, sum(e["size"] for e in files)
    print(f"Rocketbox @ {lock['commit'][:10]}: {len(files)} files, {total / 1e9:.2f} GB -> {a.cache}")
    for i, e in enumerate(files, 1):
        dest = a.cache / e["path"]
        if ok(dest, e):
            continue
        if a.check:
            bad.append(e["path"])
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        if a.from_clone:
            shutil.copyfile(a.from_clone / e["path"], dest)
        else:
            _download(RAW.format(commit=lock["commit"], path=urllib.parse.quote(e["path"])), dest)
        if not ok(dest, e):
            bad.append(e["path"])
            dest.unlink(missing_ok=True)
        else:
            fetched += 1
            print(f"[{i}/{len(files)}] {e['path']}")
    print(f"{fetched} fetched, {len(files) - fetched - len(bad)} already there, {len(bad)} missing or wrong")
    for p in bad[:20]:
        print("  ", p)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
