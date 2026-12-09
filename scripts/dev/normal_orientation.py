"""Karma check that a NormalGL map leans the way MaterialX's normalmap says (green = +v).

    ../heavy.sh .venv/bin/python scripts/dev/normal_orientation.py      (repo root; writes out/orient/)

Four flat quads, st = world XY, each with a NormalGL map encoded from a height ramp rising along
+u, -u, +v or -v (n = normalize(-dh/du, -dh/dv, 1), OpenGL: green = n.y), so each quad's shading
normal leans 30 degrees away from its ramp's rise. Graph as mtlx_looks.author_mtlx builds it:
image_vector3 (raw) at st → normalmap (tangent) → standard_surface normal. Lit by pr_media's
default sun and sky (the default Environment: 3 pm, Oct 15, sun in the south-west), so the
rendered brightness must rank like each quad's N.L with the sun (a slope facing the sun is
bright). A flipped green channel would swap the v pair; a tangent frame not from st would
scramble the u pair.
Prints PASS or FAIL with the numbers; exit status 0 on PASS.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "python"), str(REPO / "scripts")]

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade  # noqa: E402

import pr_media  # noqa: E402
from neighborhood.environment import plan_environment  # noqa: E402
from neighborhood.params import LayoutParams  # noqa: E402

OUT = REPO / "out" / "orient"
SLOPE = math.tan(math.radians(30))           # height ramp dh/ds: tilts the normal 30 degrees
RAMPS = {"+u": (1, 0), "-u": (-1, 0), "+v": (0, 1), "-v": (0, -1)}   # direction the height rises
QUAD, GAP = 2.0, 1.0                         # metres


def gl_pixel(rise) -> np.ndarray:
    """The 8-bit NormalGL texel of a ramp rising SLOPE along `rise` (u, v)."""
    n = np.array([-SLOPE * rise[0], -SLOPE * rise[1], 1.0])
    n /= np.linalg.norm(n)
    return np.uint8(np.round(255 * (n * 0.5 + 0.5))), n


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    st = Usd.Stage.CreateNew(str(OUT / "scene.usda"))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    st.SetTimeCodesPerSecond(60)
    st.SetDefaultPrim(UsdGeom.Xform.Define(st, "/World").GetPrim())
    env = plan_environment(LayoutParams())        # the sun pr_media adds to a scene without lights
    az, el = math.radians(env.sun_azimuth_deg), math.radians(env.sun_elevation_deg)
    to_light = np.array([math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)])   # azimuth cw from north
    print(f"sun azimuth {env.sun_azimuth_deg:.1f} (cw from north), elevation {env.sun_elevation_deg:.1f}")
    expected = {}
    for i, (name, rise) in enumerate(RAMPS.items()):
        px, n = gl_pixel(rise)
        expected[name] = float(n @ to_light)
        Image.fromarray(np.tile(px, (8, 8, 1))).save(OUT / f"n{i}.png")
        path = f"/World/Looks/M{i}"
        mat = UsdShade.Material.Define(st, path)

        def sh(n_, kind):
            s = UsdShade.Shader.Define(st, f"{path}/{n_}")
            s.CreateIdAttr(kind)
            return s
        s_st = sh("st", "ND_geompropvalue_vector2")
        s_st.CreateInput("geomprop", Sdf.ValueTypeNames.String).Set("st")
        img = sh("nrm", "ND_image_vector3")
        a = img.CreateInput("file", Sdf.ValueTypeNames.Asset)
        a.Set(f"./n{i}.png")
        a.GetAttr().SetColorSpace("raw")
        img.CreateInput("texcoord", Sdf.ValueTypeNames.Float2).ConnectToSource(s_st.CreateOutput("out", Sdf.ValueTypeNames.Float2))
        nm = sh("nmap", "ND_normalmap")
        nm.CreateInput("in", Sdf.ValueTypeNames.Float3).ConnectToSource(img.CreateOutput("out", Sdf.ValueTypeNames.Float3))
        nm.CreateInput("scale", Sdf.ValueTypeNames.Float).Set(1.0)
        surf = sh("Surface", "ND_standard_surface_surfaceshader")
        surf.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.5, 0.5, 0.5))
        surf.CreateInput("specular", Sdf.ValueTypeNames.Float).Set(0.0)
        surf.CreateInput("normal", Sdf.ValueTypeNames.Float3).ConnectToSource(nm.CreateOutput("out", Sdf.ValueTypeNames.Float3))
        mat.CreateOutput("mtlx:surface", Sdf.ValueTypeNames.Token).ConnectToSource(surf.CreateOutput("out", Sdf.ValueTypeNames.Token))
        m = UsdGeom.Mesh.Define(st, f"/World/Q{i}")
        x0 = i * (QUAD + GAP)
        pts = [(x0, 0), (x0 + QUAD, 0), (x0 + QUAD, QUAD), (x0, QUAD)]
        m.CreatePointsAttr([(x, y, 0) for x, y in pts])
        m.CreateFaceVertexCountsAttr([4])
        m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
            [(x / QUAD, y / QUAD) for x, y in pts])
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    st.GetRootLayer().Save()
    span = 4 * QUAD + 3 * GAP
    width = span + 1.0
    centre = (span / 2, QUAD / 2)
    res = (640, 160)
    pr_media.render(OUT, OUT / "orient.png", "top", centre, width, res, samples=6)
    lum = np.asarray(Image.open(OUT / "orient.png").convert("L"), float)
    h, w = lum.shape
    got = {}
    for i, name in enumerate(RAMPS):
        cx = (i * (QUAD + GAP) + QUAD / 2 - (centre[0] - width / 2)) / width * w
        got[name] = float(lum[h // 2 - 8:h // 2 + 8, int(cx) - 8:int(cx) + 8].mean())
    for name in RAMPS:
        print(f"ramp rising {name}: rendered {got[name]:6.1f}   expected N.L {expected[name]:.3f}")
    ok = sorted(got, key=got.get) == sorted(expected, key=expected.get)
    print("PASS: brightness ranks like N.L" if ok else "FAIL: brightness doesn't rank like N.L")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
