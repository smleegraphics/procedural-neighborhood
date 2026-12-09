"""scripts/package.py: the reviewer zip is built from committed files only, leaves out internal and
secret files, carries real LFS content (never pointer files) and fails on a deny-list hit.

Runs on a small fixture repo in tmp_path with a hand-made LFS object and its own deny list.
"""
import hashlib
import importlib.util
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "package", Path(__file__).resolve().parents[1] / "scripts" / "package.py")
package = sys.modules["package"] = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(package)

ASSET = b"\x89PNG fake binary asset \x00\x01" * 50


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _pointer(data: bytes) -> bytes:
    oid = hashlib.sha256(data).hexdigest()
    return f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {len(data)}\n".encode()


@pytest.fixture
def repo(tmp_path):
    """A repo whose committed tree mixes shipped files, excluded files and one LFS-pointer asset
    (committed as a pointer with its object in .git/lfs/objects, as git-lfs leaves it)."""
    r = tmp_path / "repo"
    files = {
        "README.md": "# Fixture\n",
        "python/mod.py": "print('hi')\n",
        "docs/PLAN.md": "plan\n",
        "docs/internal/CONTEXT.md": "internal notes\n",
        "CLAUDE.md": "agent notes\n",
        "python/CLAUDE.md": "nested agent notes\n",
        ".claude/settings.json": "{}\n",
        ".env": "KEY=1\n",
        "brief.pdf": "%PDF-1.4\n",
        "tools/__pycache__/x.cpython-311.pyc": "junk",
        "houdini/notes.txt": "/Users/someone/Documents/x.hip\n",   # a local path: warning only
    }
    for rel, text in files.items():
        (r / rel).parent.mkdir(parents=True, exist_ok=True)
        (r / rel).write_text(text)
    (r / "assets").mkdir()
    (r / "assets/tex.png").write_bytes(_pointer(ASSET))
    _git(r, "init", "-q")
    _git(r, "add", "-A")
    _git(r, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "fixture")
    oid = hashlib.sha256(ASSET).hexdigest()
    obj = r / ".git/lfs/objects" / oid[:2] / oid[2:4] / oid
    obj.parent.mkdir(parents=True)
    obj.write_bytes(ASSET)
    (r / "out").mkdir()
    (r / "out/untracked.usda").write_text("never committed\n")   # working-tree junk
    return r


@pytest.fixture
def deny(tmp_path):
    p = tmp_path / "deny.txt"
    p.write_text("# fixture deny list\nForbiddenCo\n\n")
    return p


def _names(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        return {n.split("/", 1)[1] for n in z.namelist()}


def test_excludes_internal_secret_and_untracked(repo, deny, tmp_path):
    out, report, _ = package.build(repo, "HEAD", tmp_path / "p.zip", deny)
    names = _names(out)
    assert names == {"README.md", "python/mod.py", "docs/PLAN.md", "houdini/notes.txt", "assets/tex.png"}
    assert {"CLAUDE.md", "python/CLAUDE.md", ".env", "brief.pdf", "docs/internal"} <= set(report.excluded)
    assert "houdini/notes.txt" in report.local_paths                 # warned, not failed


def test_lfs_pointer_resolved_to_real_content(repo, deny, tmp_path):
    out, report, _ = package.build(repo, "HEAD", tmp_path / "p.zip", deny)
    with zipfile.ZipFile(out) as z:
        assert z.read("neighborhood-generator/assets/tex.png") == ASSET
    assert report.lfs_resolved == 1


def test_missing_lfs_object_fails(repo, deny, tmp_path):
    for obj in (repo / ".git/lfs/objects").rglob("*"):
        if obj.is_file():
            obj.unlink()
    with pytest.raises(package.PackageError, match="git lfs fetch"):
        package.build(repo, "HEAD", tmp_path / "p.zip", deny)


def test_pointer_in_scene_folder_fails_scan(repo, deny, tmp_path):
    scene = tmp_path / "seed_7"
    scene.mkdir()
    (scene / "layer.usdc").write_bytes(_pointer(b"not in the store"))
    with pytest.raises(package.PackageError, match="LFS object"):
        package.build(repo, "HEAD", tmp_path / "p.zip", deny, scene=scene)


def test_deny_list_hit_fails_without_printing_the_word(repo, deny, tmp_path):
    (repo / "docs/PLAN.md").write_text("Reviewed by forbiddenco.\n")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qam", "leak")
    with pytest.raises(package.PackageError) as e:
        package.build(repo, "HEAD", tmp_path / "p.zip", deny)
    assert "1 deny-list hits in docs/PLAN.md" in str(e.value)
    assert "forbiddenco" not in str(e.value).lower()
    assert not (tmp_path / "p.zip").exists()                         # a failed package is removed


def test_scan_rejects_excluded_path_and_pointer(deny, tmp_path):
    z = tmp_path / "bad.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("neighborhood-generator/docs/internal/x.md", "x")
        zf.writestr("neighborhood-generator/a.usdc", _pointer(b"abc"))
    with pytest.raises(package.PackageError) as e:
        package.scan(z, package.load_deny(deny), package.Report())
    assert "excluded path in zip: docs/internal/x.md" in str(e.value)
    assert "LFS pointer in zip: a.usdc" in str(e.value)


def _commit_file(repo, rel, data: bytes):
    (repo / rel).write_bytes(data)
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", rel)


def test_binary_files_are_scanned(repo, deny, tmp_path):
    _commit_file(repo, "assets/blob.bin", b"\0\x01 /Users/someone/x.hda \0 ForbiddenCo\0")
    with pytest.raises(package.PackageError, match="1 deny-list hits in assets/blob.bin"):
        package.build(repo, "HEAD", tmp_path / "p.zip", deny)
    _commit_file(repo, "assets/blob.bin", b"\0\x01 /Users/someone/x.hda \0")
    _, report, _ = package.build(repo, "HEAD", tmp_path / "p.zip", deny)
    assert report.local_paths["assets/blob.bin"] == "1 match(es), binary"


def test_home_path_in_hip_fails(repo, deny, tmp_path):
    """Houdini saves $HIP, $JOB and HDA library paths as absolute paths (they name the user)."""
    _commit_file(repo, "houdini/scene.hiplc", b"\0set -g JOB = '/Users/someone'\nset -g HIP = '/Users/someone/x'\0")
    with pytest.raises(package.PackageError, match="2 absolute home path.s. in houdini/scene.hiplc"):
        package.build(repo, "HEAD", tmp_path / "p.zip", deny)
    _commit_file(repo, "houdini/scene.hiplc", b"\0set -g HIP = '/tmp/neighborhood-generator/houdini'\0")
    package.build(repo, "HEAD", tmp_path / "p.zip", deny)            # a neutral save location passes


def test_missing_deny_list_fails(repo, tmp_path):
    with pytest.raises(package.PackageError, match="deny list not found"):
        package.build(repo, "HEAD", tmp_path / "p.zip", tmp_path / "nope.txt")


def test_extra_exclude_drops_a_root_path_only(repo, deny, tmp_path):
    """--exclude takes repo paths from the root: docs drops docs/ and nothing named docs elsewhere."""
    out, report, _ = package.build(repo, "HEAD", tmp_path / "p.zip", deny, exclude=("docs",))
    assert _names(out) == {"README.md", "python/mod.py", "houdini/notes.txt", "assets/tex.png"}
    assert package.is_excluded("docs/PLAN.md", ("docs",))
    assert not package.is_excluded("python/docs/x.md", ("docs",))
    assert not package.is_excluded("docsite/x.md", ("docs",))
