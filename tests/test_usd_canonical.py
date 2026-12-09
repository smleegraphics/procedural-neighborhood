"""save_canonical: a binary layer keeps its content and saves the same bytes every time."""
from pxr import Sdf, Usd, UsdGeom

from neighborhood.usd_canonical import save_canonical


def test_content_kept_and_bytes_stable(tmp_path):
    path = tmp_path / "layer.usdc"
    st = Usd.Stage.CreateNew(str(path))
    st.SetDefaultPrim(UsdGeom.Xform.Define(st, "/World").GetPrim())
    for i in range(20):
        m = UsdGeom.Mesh.Define(st, f"/World/Lot_{i:03d}/Ground")
        m.CreatePointsAttr([(i, 0, 0), (0, i, 0), (0, 0, i)])
        m.GetPrim().GetReferences().AddReference(f"./assets/piece_{i % 3}.usda")
    st.GetRootLayer().Save()
    before = Sdf.Layer.FindOrOpen(str(path)).ExportToString()
    del st
    save_canonical(path)
    first = path.read_bytes()
    assert first.startswith(b"PXR-USDC")                                  # still binary
    assert Sdf.Layer.FindOrOpen(str(path)).ExportToString() == before    # same content, asset paths as authored
    save_canonical(path)
    assert path.read_bytes() == first                                     # idempotent
