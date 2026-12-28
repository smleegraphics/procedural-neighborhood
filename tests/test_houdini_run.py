"""tests/houdini_run.py: the hython that tests start must run this checkout's code."""
from pathlib import Path

import houdini_run
from houdini_run import PREFS, REPO, TEMPLATE, hython_env, loaded_elsewhere, user_packages


def test_probe_output_from_another_checkout_is_flagged():
    other = "/elsewhere/neighborhood-generator"
    own = f"MODULE {REPO}/python/neighborhood/__init__.py\nHDA {REPO}/houdini/otls/nbhd_streets.hdalc\n"
    assert loaded_elsewhere(own) == []
    mixed = own + f"HDA {other}/houdini/otls/nbhd_lots.hdalc\n"    # HDAs from one folder, Python from another
    assert loaded_elsewhere(mixed) == [f"{other}/houdini/otls/nbhd_lots.hdalc"]
    assert loaded_elsewhere("Traceback ...") is None               # the probe never got as far as the HDAs


def test_hython_gets_its_own_prefs_and_this_checkouts_package():
    env = hython_env()
    assert env["HOUDINI_USER_PREF_DIR"].startswith(str(PREFS))     # not Sam's prefs and their packages
    package = (Path(env["HOUDINI_PACKAGE_DIR"]) / "neighborhood.json").read_text()
    assert package == TEMPLATE.read_text().replace("@REPO@", str(REPO))


def test_only_allowlisted_user_packages_come_along(tmp_path, monkeypatch):
    """SideFX Labs comes along from the user's packages; any other user package doesn't."""
    user = tmp_path / "user" / "packages"
    user.mkdir(parents=True)
    (user / "SideFXLabs20.5.json").write_text('{"env": [{"SIDEFXLABS": "/labs"}]}')
    (user / "neighborhood.json").write_text('{"env": [{"NEIGHBORHOOD": "/main/checkout"}]}')
    (user / "fxhoudinimcp.json").write_text("{}")
    monkeypatch.setattr(houdini_run, "PREFS", tmp_path / "prefs")
    monkeypatch.setattr(houdini_run, "user_packages", lambda: user)
    packages = Path(hython_env()["HOUDINI_PACKAGE_DIR"])
    assert sorted(p.name for p in packages.glob("*.json")) == ["SideFXLabs20.5.json", "neighborhood.json"]
    assert (packages / "SideFXLabs20.5.json").read_text() == (user / "SideFXLabs20.5.json").read_text()
    assert "/main/checkout" not in (packages / "neighborhood.json").read_text()       # ours, not the user's
    (user / "SideFXLabs20.5.json").unlink()                                            # uninstalled
    assert [p.name for p in Path(hython_env()["HOUDINI_PACKAGE_DIR"]).glob("*.json")] == ["neighborhood.json"]


def test_user_packages_follow_the_pref_dir_and_the_hython_version():
    hython = "/Applications/Houdini/Houdini20.5.684/Frameworks/hython"
    assert user_packages({}, hython) == Path.home() / "Library/Preferences/houdini/20.5/packages"
    assert user_packages({"HOUDINI_USER_PREF_DIR": "/w/hprefs-x/houdini__HVER__"}, hython) == Path("/w/hprefs-x/houdini20.5/packages")
    assert user_packages({}, "/usr/local/bin/hython") is None
