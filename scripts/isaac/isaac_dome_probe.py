"""Isaac probe (batch 2): does a USD DomeLight with our lat-long EXR load, face the right way,
and light the scene as brightly as the plain-colour dome? (WORKSTREAMS rule 12c)

    .venv/bin/python scripts/isaac/isaac_dome_probe.py <out folder>

Writes three stages (Z-up, metres, Isaac light rules on every light) and their images, plus
the README that says what each camera should show. Images come from the export's own code
(exr.py, sky.py) and the dome is authored by usd_author.author_sky_texture, so a pass here
covers what the scenes ship.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from neighborhood import exr, sky                                    # noqa: E402
from neighborhood.environment import METER_CONSTANT, plan_environment  # noqa: E402
from neighborhood.params import LayoutParams                         # noqa: E402
from neighborhood.usd_author import (author_isaac_light_rules, author_isaac_render_settings,  # noqa: E402
                                     author_sky_texture)

WIDTH = 1024
GREY = 0.25                  # marker image background (upper half)
FLOOR = 0.05                 # marker image lower half
MARK_DEG = 12.0              # marker patch radius
BRIGHT_NITS = 1000.0         # dome luminance for the brightness stage
CARD_ALBEDO = 0.18
# Each marker: (name, colour, azimuth from north clockwise, elevation).
MARKERS = (("north", (1.0, 0.0, 0.0), 0.0, 5.0), ("east", (0.0, 1.0, 0.0), 90.0, 5.0),
           ("zenith", (0.0, 0.0, 1.0), 0.0, 90.0))
# Each camera: (name, rotateXYZ). A USD camera looks down -Z with +Y up; rotate X +90 looks
# north at the horizon, then Z turns it clockwise seen from above by -angle.
CAMERAS = (("Cam_North", (90.0, 0.0, 0.0)), ("Cam_East", (90.0, 0.0, -90.0)),
           ("Cam_South", (90.0, 0.0, 180.0)), ("Cam_Up", (180.0, 0.0, 0.0)))


def marker_image() -> np.ndarray:
    dirs, _ = sky.grid(WIDTH)
    img = np.full(dirs.shape, GREY)
    img[WIDTH // 4:] = FLOOR
    for _, color, az, el in MARKERS:
        near = np.degrees(np.arccos(np.clip(dirs @ sky.sun_vector(az, el), -1, 1))) < MARK_DEG
        img[near] = color
    return img


def new_stage(path: Path) -> Usd.Stage:
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    st.SetDefaultPrim(UsdGeom.Xform.Define(st, "/World").GetPrim())
    return st


def dome(st: Usd.Stage, path: str, nits: float, texture: str | None) -> UsdLux.DomeLight:
    d = UsdLux.DomeLight.Define(st, path)
    d.CreateIntensityAttr(nits)
    d.CreateColorAttr(Gf.Vec3f(1.0))
    if texture:
        author_sky_texture(st, path, texture)
    return d


def camera(st: Usd.Stage, path: str, rotate, at=(0.0, 0.0, 1.6), fov_deg: float = 90.0) -> None:
    cam = UsdGeom.Camera.Define(st, path)
    cam.CreateFocalLengthAttr(18.0)
    cam.CreateHorizontalApertureAttr(2 * 18.0 * math.tan(math.radians(fov_deg / 2)))
    cam.CreateVerticalApertureAttr(2 * 18.0 * math.tan(math.radians(fov_deg / 2)))
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 10000.0))
    xf = UsdGeom.Xformable(cam)
    xf.AddTranslateOp().Set(Gf.Vec3d(*at))
    xf.AddRotateXYZOp().Set(Gf.Vec3f(*rotate))


def grey_card(st: Usd.Stage, path: str, x: float) -> None:
    mesh = UsdGeom.Mesh.Define(st, path)
    mesh.CreatePointsAttr([(x - 0.5, -0.5, 0), (x + 0.5, -0.5, 0), (x + 0.5, 0.5, 0), (x - 0.5, 0.5, 0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mat = UsdShade.Material.Define(st, f"{path}_Look")
    surf = UsdShade.Shader.Define(st, f"{path}_Look/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(CARD_ALBEDO))
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    surf.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    surf.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0))
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)


# --- haze material (agreed with surroundings-v1, Dec 6): reference graph for the probe ----------
HAZE_DEFAULT = (0.53, 0.70, 0.92)       # v0's day sky: the material's own default
HAZE_OVERRIDE = (1.0, 0.45, 0.15)       # what environment.usda would set at dusk (exaggerated orange)
BASE_GREEN = (0.10, 0.35, 0.08)


def hazed_material(st: Usd.Stage, path: str) -> UsdShade.Material:
    """diffuse = mix(displayColor, haze_color, haze): MaterialX, the interface input
    inputs:haze_color on the Material (overridden from another layer), primvars read by
    geompropvalue. Every node is on mtlx_looks.MTLX_NODES except ND_geompropvalue_float (Isaac
    session 3 m15 compiled it, vertex) and reading displayColor (a color3f primvar) through
    ND_geompropvalue_vector3: both are what this probe checks."""
    mat = UsdShade.Material.Define(st, path)
    haze_in = mat.CreateInput("haze_color", Sdf.ValueTypeNames.Color3f)
    haze_in.Set(Gf.Vec3f(*HAZE_DEFAULT))

    def node(kind, name):
        sh = UsdShade.Shader.Define(st, f"{path}/{name}")
        sh.CreateIdAttr(kind)
        return sh

    base = node("ND_geompropvalue_vector3", "base")
    base.CreateInput("geomprop", Sdf.ValueTypeNames.String).Set("displayColor")
    base_out = base.CreateOutput("out", Sdf.ValueTypeNames.Float3)
    base_rgb = node("ND_convert_vector3_color3", "base_rgb")
    base_rgb.CreateInput("in", Sdf.ValueTypeNames.Float3).ConnectToSource(base_out)
    amount = node("ND_geompropvalue_float", "haze")
    amount.CreateInput("geomprop", Sdf.ValueTypeNames.String).Set("haze")
    mix = node("ND_mix_color3", "mix")
    mix.CreateInput("bg", Sdf.ValueTypeNames.Color3f).ConnectToSource(base_rgb.CreateOutput("out", Sdf.ValueTypeNames.Color3f))
    mix.CreateInput("fg", Sdf.ValueTypeNames.Color3f).ConnectToSource(haze_in)
    mix.CreateInput("mix", Sdf.ValueTypeNames.Float).ConnectToSource(amount.CreateOutput("out", Sdf.ValueTypeNames.Float))
    surf = node("ND_standard_surface_surfaceshader", "Surface")
    surf.CreateInput("base", Sdf.ValueTypeNames.Float).Set(1.0)
    surf.CreateInput("specular", Sdf.ValueTypeNames.Float).Set(0.0)
    surf.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(mix.CreateOutput("out", Sdf.ValueTypeNames.Color3f))
    mat.CreateOutput("mtlx:surface", Sdf.ValueTypeNames.Token).ConnectToSource(surf.CreateOutput("out", Sdf.ValueTypeNames.Token))
    return mat


def haze_strip(st: Usd.Stage, path: str, mat: UsdShade.Material) -> None:
    """A 4 m x 1 m strip lying flat, haze 0 at its west end to 1 at its east end (vertex primvar)."""
    xs = [-2.0, -1.0, 0.0, 1.0, 2.0]
    pts = [(x, y, 0.0) for x in xs for y in (-0.5, 0.5)]
    mesh = UsdGeom.Mesh.Define(st, path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr([4] * 4)
    mesh.CreateFaceVertexIndicesAttr([i for k in range(4) for i in (2 * k, 2 * k + 2, 2 * k + 3, 2 * k + 1)])
    pv = UsdGeom.PrimvarsAPI(mesh)
    pv.CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.constant).Set([Gf.Vec3f(*BASE_GREEN)])
    pv.CreatePrimvar("haze", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex).Set(
        [(x + 2) / 4 for x in xs for _ in (0, 1)])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)


def haze_stages(out: Path) -> None:
    """(a) a plain mesh, its haze colour overridden from a second sublayer; (b) the same material
    inside PointInstancer prototypes (one constant haze per prototype, as ring houses)."""
    base = new_stage(out / "haze_base.usda")
    UsdLux.DistantLight.Define(base, "/World/Sun").CreateIntensityAttr(1.0)
    dome(base, "/World/Sky", 0.3, None)
    mat = hazed_material(base, "/World/Surroundings/Looks/Hazed")
    haze_strip(base, "/World/Surroundings/Strip", mat)
    pi = UsdGeom.PointInstancer.Define(base, "/World/Surroundings/Houses")
    protos = []
    for k, amount in enumerate((0.0, 0.5, 1.0)):
        cube = UsdGeom.Cube.Define(base, f"/World/Surroundings/Houses/Prototypes/Ring_{k}")
        cube.CreateSizeAttr(0.6)
        pv = UsdGeom.PrimvarsAPI(cube)
        pv.CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.constant).Set([Gf.Vec3f(*BASE_GREEN)])
        pv.CreatePrimvar("haze", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.constant).Set([amount])
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)
        protos.append(cube.GetPath())
    pi.CreatePrototypesRel().SetTargets(protos)
    pi.CreateProtoIndicesAttr([0, 1, 2])
    pi.CreatePositionsAttr([(-1.5, 1.5, 0.3), (0.0, 1.5, 0.3), (1.5, 1.5, 0.3)])
    camera(base, "/World/Cam_Top", (0.0, 0.0, 0.0), at=(0.0, 0.6, 6.0), fov_deg=60.0)
    finish(base, math.pi * 0.3 + 1.0)

    st = Usd.Stage.CreateInMemory()                                  # what environment.usda authors
    UsdShade.Material(st.OverridePrim("/World/Surroundings/Looks/Hazed")).CreateInput(
        "haze_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*HAZE_OVERRIDE))
    st.GetRootLayer().Export(str(out / "haze_env_over.usda"))

    scene = new_stage(out / "haze_scene.usda")                      # env layer first: the stronger one
    scene.GetRootLayer().subLayerPaths = ["./haze_env_over.usda", "./haze_base.usda"]
    scene.GetRootLayer().Save()


def finish(st: Usd.Stage, ground_lux: float) -> None:
    author_isaac_light_rules(st)
    author_isaac_render_settings(st.GetRootLayer(), math.log2(ground_lux / METER_CONSTANT))
    st.GetRootLayer().Save()


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "marker.exr").write_bytes(exr.encode_rgb(marker_image()))
    (out / "uniform.exr").write_bytes(exr.encode_rgb(np.ones((WIDTH // 2, WIDTH, 3))))

    # 1. Orientation: markers on the dome, four cameras.
    st = new_stage(out / "dome_orientation.usda")
    dome(st, "/World/Sky", 1.0, "./marker.exr")
    for name, rot in CAMERAS:
        camera(st, f"/World/{name}", rot)
    finish(st, math.pi * GREY)

    # 2. Brightness: grey cards under a textured white dome and under a plain dome, same nits.
    for name, tex in (("dome_brightness_texture.usda", "./uniform.exr"), ("dome_brightness_plain.usda", None)):
        st = new_stage(out / name)
        dome(st, "/World/Sky", BRIGHT_NITS, tex)
        grey_card(st, "/World/Card", 0.0)
        camera(st, "/World/Cam_Down", (0.0, 0.0, 0.0), at=(0.0, 0.0, 1.5), fov_deg=30.0)
        finish(st, math.pi * BRIGHT_NITS)

    # 3. The haze material (surroundings-v1's, Dec 6): base stage alone, and with environment's over.
    haze_stages(out)

    # 4. The real sky: noon, dusk and overcast from sky.py with the scene's sun.
    for label, kw in (("noon", {"hour": 12.5}), ("dusk", {"hour": 18.2}), ("overcast", {"hour": 12.5, "cloud_cover": 1.0})):
        env = plan_environment(LayoutParams(**kw))
        tex = f"sky_{label}.exr"
        (out / tex).write_bytes(exr.encode_rgb(env.sky_image()))
        st = new_stage(out / f"sky_{label}.usda")
        dome(st, "/World/Sky", env.sky_intensity, f"./{tex}")
        if env.sun_rotate_xyz_deg is not None:
            sun = UsdLux.DistantLight.Define(st, "/World/Sun")
            sun.CreateIntensityAttr(env.sun_intensity)
            sun.CreateNormalizeAttr(True)
            sun.CreateColorAttr(Gf.Vec3f(*env.sun_color))
            sun.CreateAngleAttr(env.sun_angle_deg)
            UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(*env.sun_rotate_xyz_deg))
        grey_card(st, "/World/Card", 0.0)
        camera(st, "/World/Cam_Sun", (100.0, 0.0, -env.sun_azimuth_deg))   # 10° up, facing the sun's azimuth
        camera(st, "/World/Cam_Down", (0.0, 0.0, 0.0), at=(0.0, 0.0, 1.5), fov_deg=30.0)
        finish(st, env.ground_illuminance)
        print(f"sky_{label}: sun az {env.sun_azimuth_deg:.1f} el {env.sun_elevation_deg:.1f}, "
              f"sun {env.sun_intensity} lux, sky {env.sky_intensity} nits, ground {env.ground_illuminance:.0f} lux, "
              f"EV100 {env.exposure_ev100:.2f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
