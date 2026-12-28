"""Every packaged USD asset is Z up in metres (the spec's rule for every asset), clips included."""
from pathlib import Path

import pytest
from pxr import Sdf, UsdGeom

ASSETS = Path(__file__).resolve().parents[1] / "assets"


@pytest.mark.parametrize("path", sorted(p for p in ASSETS.rglob("*.usd*") if p.suffix in (".usd", ".usda", ".usdc", ".usdz")),
                         ids=lambda p: str(p.relative_to(ASSETS)))
def test_asset_is_z_up_in_metres(path):
    layer = Sdf.Layer.FindOrOpen(str(path))
    assert layer is not None, "can't read it"
    info = layer.pseudoRoot.ListInfoKeys()
    assert "upAxis" in info and layer.pseudoRoot.GetInfo("upAxis") == UsdGeom.Tokens.z, "not Z up"
    assert "metersPerUnit" in info and layer.pseudoRoot.GetInfo("metersPerUnit") == 1.0, "not metres"
