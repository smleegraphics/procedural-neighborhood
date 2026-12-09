"""Build the zip sent to the reviewers from a clean checkout of one git ref.

    .venv/bin/python scripts/package.py                      # HEAD -> dist/neighborhood-generator-<sha>.zip
    .venv/bin/python scripts/package.py --ref origin/main --out /tmp/nbhd.zip
    .venv/bin/python scripts/package.py --with-scene out/seed_7   # adds a pre-generated export under scene/
    .venv/bin/python scripts/package.py --exclude site            # also leaves out these repo paths (repeatable)

How it works
- The tree comes from `git archive <ref>`: only committed files, so nothing untracked or
  uncommitted in a working copy (out/, caches, .venv) can reach the zip.
- Excluded paths (EXCLUDE below: internal docs, CLAUDE.md, secrets, PDFs, build junk) are dropped.
- `git archive` runs with the LFS filter off, so it writes LFS files as pointers. Each pointer is replaced by its object from
  the local LFS store (`<git-common-dir>/lfs/objects`), checked against the pointer's sha256 and
  size. Nothing is downloaded: a missing object fails the build with the `git lfs fetch` command
  that gets it.
- The finished zip is checked again, entry by entry: an excluded path, a leftover LFS pointer, a
  secret-looking string or a deny-list hit fails the build. The deny list (one string per line,
  `#` comments, case-insensitive) is read at run time from a file outside the repo, default
  ~/.config/nbhd-package-deny.txt, and its strings are never printed: hits are reported as
  "N deny-list hits in <file>". Every file is scanned, binaries too (a .hiplc stores paths).
  An absolute home path in a shipped hip fails the build (HIP_EXT below); elsewhere home and
  worktree paths are warnings.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT_NAME = "neighborhood-generator"     # the folder the zip unpacks to
DEFAULT_DENY = Path("~/.config/nbhd-package-deny.txt")

# fnmatch patterns, matched against every path and against each of its components
# (so "CLAUDE.md" drops it at any depth and "__pycache__" drops the whole folder).
EXCLUDE = (
    "docs/internal",             # working notes, not for the reviewers
    "CLAUDE.md", ".claude",      # agent instructions and settings
    ".env", ".env.*", "*.key", "*.pem", "*.p12", "id_rsa*",   # secrets
    "*secret*", "*credential*", "*api_key*", "*apikey*",
    "ai_assistant*",             # Houdini AI Assistant config (holds API keys; lives in Houdini prefs)
    "*.pdf",                     # the brief's PDF and any other
    "out", "dist", "__pycache__", "*.pyc", ".venv", ".deps", ".pytest_cache",
    ".DS_Store", "*.orig", "*.rej", "*~",
)
LFS_POINTER = b"version https://git-lfs.github.com/spec/v1"
# Strings that look like credentials, whatever the deny list says.
SECRET_RE = re.compile(rb"sk-ant-[A-Za-z0-9_-]{16,}|sk-[A-Za-z0-9]{32,}|AKIA[0-9A-Z]{16}"
                       rb"|gh[pousr]_[A-Za-z0-9]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----")
# Machine-specific paths: warnings only (a hip or manifest may embed them).
LOCAL_PATH_RE = re.compile(rb"/Users/[^/\s\"']+/|/home/[^/\s\"']+/|~/Documents/|\.nosync/|\.claude/worktrees/")
# In a shipped hip these fail the build, not warn: Houdini writes the save location ($HIP, $HIPFILE),
# $JOB, $POSE and each HDA's library path into the hip as absolute paths, so they name the user, and
# an absolute HDA path that exists is loaded ahead of the package (README, Packaging).
HIP_EXT = (".hip", ".hiplc", ".hipnc")
HOME_PATH_RE = re.compile(rb"/Users/[^/\s\"']+|/home/[^/\s\"']+")
TEXT_SNIFF = 8192


class PackageError(RuntimeError):
    pass


@dataclass
class Report:
    files: list = field(default_factory=list)          # (path in zip, bytes)
    lfs_resolved: int = 0
    excluded: list = field(default_factory=list)       # repo paths dropped
    local_paths: dict = field(default_factory=dict)    # path in zip -> where (lines or count)

    def text(self, zip_path: Path, ref: str, sha: str) -> str:
        total = sum(n for _, n in self.files)
        out = [f"package: {zip_path}", f"ref: {ref} ({sha[:12]})",
               f"files: {len(self.files)}  total: {_mb(total)} uncompressed, "
               f"{_mb(zip_path.stat().st_size)} zipped",
               f"LFS files resolved: {self.lfs_resolved}",
               f"excluded paths matched: {len(self.excluded)}"]
        out += [f"  - {p}" for p in self.excluded]
        out.append("biggest 15 files:")
        for p, n in sorted(self.files, key=lambda f: -f[1])[:15]:
            out.append(f"  {_mb(n):>10}  {p}")
        if self.local_paths:
            out.append(f"warning: absolute home/worktree paths in {len(self.local_paths)} file(s):")
            out += [f"  {p}: {where}" for p, where in sorted(self.local_paths.items())]
        out.append("checks: no excluded paths, no LFS pointers, no secret-looking strings, no deny-list hits")
        return "\n".join(out)


def _mb(n: int) -> str:
    return f"{n / 1e6:.1f} MB"


def is_excluded(rel: str, extra: tuple[str, ...] = ()) -> bool:
    """EXCLUDE patterns match any component or prefix; `extra` (--exclude) are repo paths from the root:
    a file or a folder and everything under it, so --exclude site never drops some other folder named site."""
    parts = rel.split("/")
    prefixes = ["/".join(parts[:i + 1]) for i in range(len(parts))]
    if any(e.strip("/") in prefixes for e in extra):
        return True
    return any(fnmatch.fnmatch(s, pat) for pat in EXCLUDE for s in parts + prefixes)


def load_deny(path: Path) -> list[bytes]:
    path = path.expanduser()
    if not path.is_file():
        raise PackageError(f"deny list not found: {path} (one string per line; pass --deny)")
    words = [ln.strip() for ln in path.read_text().splitlines()]
    words = [w.lower().encode() for w in words if w and not w.startswith("#")]
    if not words:
        raise PackageError(f"deny list is empty: {path}")
    return words


def _git(repo: Path, *args: str, binary: bool = False):
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=False)
    if r.returncode:
        raise PackageError(f"git {' '.join(args)} failed: {r.stderr.decode().strip()}")
    return r.stdout if binary else r.stdout.decode().strip()


def parse_pointer(data: bytes) -> tuple[str, int] | None:
    """(sha256 oid, size) if data is a Git LFS pointer file, else None."""
    if not data.startswith(LFS_POINTER) or len(data) > 1024:
        return None
    fields = dict(ln.split(" ", 1) for ln in data.decode("ascii", "replace").splitlines() if " " in ln)
    oid = fields.get("oid", "")
    if not oid.startswith("sha256:") or "size" not in fields:
        raise PackageError("malformed LFS pointer")
    return oid[len("sha256:"):], int(fields["size"])


def resolve_lfs(tree: Path, lfs_dir: Path, ref: str, report: Report) -> None:
    missing = []
    for f in sorted(p for p in tree.rglob("*") if p.is_file()):
        with f.open("rb") as fh:
            head = fh.read(1025)
        try:
            ptr = parse_pointer(head)
        except PackageError as e:
            raise PackageError(f"{e}: {f.relative_to(tree)}") from None
        if ptr is None:
            continue
        oid, size = ptr
        obj = lfs_dir / oid[:2] / oid[2:4] / oid
        if not obj.is_file():
            missing.append(str(f.relative_to(tree)))
            continue
        digest = hashlib.sha256()
        with obj.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != oid or obj.stat().st_size != size:
            raise PackageError(f"LFS object for {f.relative_to(tree)} does not match its pointer")
        shutil.copyfile(obj, f)
        report.lfs_resolved += 1
    if missing:
        raise PackageError(f"{len(missing)} LFS object(s) not in the local store {lfs_dir}, e.g. "
                           f"{missing[:5]}; fetch them first: git lfs fetch origin {ref}")


def scan(zip_path: Path, deny: list[bytes], report: Report, extra: tuple[str, ...] = ()) -> None:
    """Check the finished zip itself, so whatever went in is what is checked."""
    problems = []
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            rel = info.filename.split("/", 1)[1]
            if is_excluded(rel, extra):
                problems.append(f"excluded path in zip: {rel}")
            data = z.read(info)
            if data.startswith(LFS_POINTER):
                problems.append(f"LFS pointer in zip: {rel}")
            if SECRET_RE.search(data):
                problems.append(f"secret-looking string in {rel}")
            if rel.endswith(HIP_EXT):
                n = len(HOME_PATH_RE.findall(data))
                if n:
                    problems.append(f"{n} absolute home path(s) in {rel}: re-save it from a neutral "
                                    f"location (README, Packaging)")
            # Binary files too: a hip (.hiplc is binary) stores its own path, HDA paths and $HOME.
            low = data.lower()
            hits = sum(low.count(w) for w in deny)
            if hits:
                problems.append(f"{hits} deny-list hits in {rel}")
            if b"\0" in data[:TEXT_SNIFF]:
                n = len(LOCAL_PATH_RE.findall(data))
                if n:
                    report.local_paths[rel] = f"{n} match(es), binary"
                continue
            lines = [i + 1 for i, ln in enumerate(data.splitlines()) if LOCAL_PATH_RE.search(ln)]
            if lines:
                shown = ", ".join(map(str, lines[:8])) + (" ..." if len(lines) > 8 else "")
                report.local_paths[rel] = f"{len(lines)} line(s) [{shown}]"
    # Deny-listed strings in file names as well as contents (names count as text).
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if any(w in name.lower().encode() for w in deny):
                problems.append(f"deny-list hit in a file name: {name.split('/', 1)[1]}")
    if problems:
        raise PackageError("package check failed:\n  " + "\n  ".join(problems))


def build(repo: Path, ref: str, out: Path | None, deny_path: Path, scene: Path | None = None,
          exclude: tuple[str, ...] = ()) -> tuple[Path, Report, str]:
    repo = repo.resolve()
    deny = load_deny(deny_path)
    sha = _git(repo, "rev-parse", "--verify", f"{ref}^{{commit}}")
    common = Path(_git(repo, "rev-parse", "--git-common-dir"))
    lfs_dir = (repo / common if not common.is_absolute() else common) / "lfs" / "objects"
    out = (out or repo / "dist" / f"{ROOT_NAME}-{sha[:10]}.zip").resolve()
    report = Report()
    with tempfile.TemporaryDirectory(prefix="nbhd-package-") as tmp:
        tree = Path(tmp) / ROOT_NAME
        tree.mkdir()
        # The LFS filter is switched off so the archive holds pointers and resolve_lfs() fills them in,
        # checked and offline; left on, git archive runs the smudge filter, which may download.
        no_lfs = ("-c", "filter.lfs.smudge=", "-c", "filter.lfs.process=", "-c", "filter.lfs.required=false")
        archive = _git(repo, *no_lfs, "archive", "--format=tar", sha, binary=True)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            members = []
            for m in tar.getmembers():
                if is_excluded(m.name, exclude):
                    if not any(m.name.startswith(e + "/") for e in report.excluded):
                        report.excluded.append(m.name)
                elif m.isfile() or m.isdir():
                    members.append(m)
                else:
                    raise PackageError(f"unsupported entry (link?) in {ref}: {m.name}")
            tar.extractall(tree, members=members, filter="data")
        resolve_lfs(tree, lfs_dir, ref, report)
        if scene is not None:
            if not scene.is_dir():
                raise PackageError(f"--with-scene: not a folder: {scene}")
            shutil.copytree(scene, tree / "scene" / scene.name, symlinks=False)
            resolve_lfs(tree / "scene", lfs_dir, ref, report)   # a pointer here fails in scan()
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            out.unlink()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for f in sorted(p for p in tree.rglob("*") if p.is_file()):
                rel = f.relative_to(tree.parent).as_posix()
                z.write(f, rel)
                report.files.append((rel.split("/", 1)[1], f.stat().st_size))
    try:
        scan(out, deny, report, exclude)
    except PackageError:
        out.unlink()                             # never leave a failed package lying around
        raise
    return out, report, sha


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ref", default="HEAD", help="git ref to package (default HEAD)")
    ap.add_argument("--out", type=Path, help="zip path (default dist/neighborhood-generator-<sha>.zip)")
    ap.add_argument("--deny", type=Path, default=DEFAULT_DENY, help=f"deny list (default {DEFAULT_DENY})")
    ap.add_argument("--with-scene", type=Path, help="add a pre-generated export folder under scene/")
    ap.add_argument("--exclude", action="append", default=[], metavar="PATH",
                    help="also leave out this repo path (file or folder, from the repo root); repeatable")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1], help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    try:
        out, report, sha = build(a.repo, a.ref, a.out, a.deny, a.with_scene, tuple(a.exclude))
    except PackageError as e:
        print(f"package.py: {e}", file=sys.stderr)
        return 1
    print(report.text(out, a.ref, sha))
    return 0


if __name__ == "__main__":
    sys.exit(main())
