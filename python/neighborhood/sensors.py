"""Security camera sensor presets (docs/PLAN.md §4.6, Cameras v2).

Each preset is a real camera's imager and lens: sensor size (millimetres), resolution
(pixels), focal length (millimetres; None = varifocal, set from the `camera_fov` setting),
projection, and where the numbers come from. Presets copy published numbers; nothing here
references a vendor's USD. A preset copied from an Isaac Sim library camera records that
asset's path (`isaac_asset`, relative to Isaac's asset root) as information only: a later
switch could reference it, but the scene never depends on Isaac's content (Sam, Dec 6).

Projections:
- PINHOLE (rectilinear): a plain UsdGeom.Camera, the same in Karma, Houdini GL and Isaac.
- FISHEYE: OpenCV's fisheye model (equidistant, θ_d = θ(1 + k1θ² + k2θ⁴ + k3θ⁶ + k4θ⁸), pixel
  radius = f·θ_d), authored for Isaac as OmniLensDistortionOpenCvFisheyeAPI on the camera.
  Isaac 6.0 RT 2.0 renders it from the file to 1.7 px median / 2.5 px p95 of these equations
  (lens_distortion_probe, Dec 7). Karma and Houdini GL ignore the schema and draw the
  camera's focal length and aperture as a pinhole: a narrower stand-in view.
`project` / `unproject` hold the one copy of each model; the cameras' coverage, aim and
clear-lens rays use them, so what is measured is what Isaac draws.

Not used: OpenCV's pinhole distortion (OmniLensDistortionOpenCvPinholeAPI). Isaac renders it,
but 33 px nearer the centre than OpenCV's equations at 59° off-axis (1–3 px within ~54°;
probe, Dec 7), and no sourced coefficients exist for the 2.8 mm security lenses here.

Sensor sizes are the active pixel area: pixel count × pixel pitch from the imager's
datasheet, which is a little smaller than the optical-format name suggests (1/2.8" names a
format, not a size).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

PINHOLE = "pinhole"
FISHEYE = "opencvFisheye"
# What the Isaac probe found for each model (Dec 7, Isaac 6.0, RT 2.0, lens_distortion_probe).
ISAAC_NOTES = {
    PINHOLE: "Plain camera, no lens distortion authored. Isaac 6.0's OmniLensDistortionOpenCvPinholeAPI renders "
             "but sits 33 px nearer the centre than OpenCV's equations at 59 deg off-axis (1-3 px within ~54 deg); "
             "with that and no sourced coefficients for these lenses, none is authored.",
    FISHEYE: "OmniLensDistortionOpenCvFisheyeAPI from the file: Isaac 6.0 RT2.0 matches the OpenCV fisheye "
             "equations to 1.7 px median, 2.5 px p95; +0.7% frame time. Karma/Houdini GL draw the pinhole stand-in.",
}


@dataclass(frozen=True)
class Sensor:
    key: str
    label: str
    sensor_mm: tuple[float, float]       # active area, horizontal × vertical
    resolution_px: tuple[int, int]
    focal_length_mm: float | None        # None: varifocal, from the camera_fov setting
    source: str
    projection: str = PINHOLE
    k: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)   # FISHEYE: OpenCV k1..k4
    principal_px: tuple[float, float] | None = None              # (cx, cy); None = the image centre
    isaac_asset: str | None = None       # the Isaac Sim 6.0 library camera these numbers are copied from
    min_lux: float | None = None         # rated minimum illumination, colour, AGC on (night mode's gain limit); None: unsourced
    min_lux_source: str = ""

    @property
    def pixel_um(self) -> float:
        return round(1000 * self.sensor_mm[0] / self.resolution_px[0], 3)

    @property
    def principal(self) -> tuple[float, float]:
        return self.principal_px or (self.resolution_px[0] / 2, self.resolution_px[1] / 2)

    def focal_length(self, fov_deg: float) -> float:
        """The lens in millimetres: fixed, or (varifocal) the one giving `fov_deg` across the sensor."""
        if self.focal_length_mm is not None:
            return self.focal_length_mm
        return round(self.sensor_mm[0] / 2 / math.tan(math.radians(fov_deg) / 2), 4)

    def focal_px(self, focal_length_mm: float) -> tuple[float, float]:
        return tuple(focal_length_mm * n / s for n, s in zip(self.resolution_px, self.sensor_mm))

    def fov_deg(self, fov_setting: float) -> tuple[float, float]:
        """Horizontal and vertical field of view in degrees, through the principal point."""
        f = self.focal_length(fov_setting)
        if self.projection == PINHOLE:
            return tuple(math.degrees(2 * math.atan(s / 2 / f)) for s in self.sensor_mm)
        (w, h), (cx, cy) = self.resolution_px, self.principal
        edges = np.array([[0.0, cy], [w, cy], [cx, 0.0], [cx, h]])
        d = unproject(self, f, edges)
        ang = np.degrees(np.arctan2(np.hypot(d[:, 0], d[:, 1]), -d[:, 2]))
        return float(ang[0] + ang[1]), float(ang[2] + ang[3])

    def lens(self, focal_length_mm: float) -> dict | None:
        """The OmniLensDistortion attributes for this lens (None: plain pinhole)."""
        if self.projection == PINHOLE:
            return None
        (fx, fy), (cx, cy) = self.focal_px(focal_length_mm), self.principal
        return {"model": self.projection, "fx": round(fx, 4), "fy": round(fy, 4), "cx": cx, "cy": cy,
                "imageSize": list(self.resolution_px), "k1": self.k[0], "k2": self.k[1], "k3": self.k[2], "k4": self.k[3]}


def project(s: Sensor, focal_length_mm: float, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates (u right, v down; (N, 2)) of camera-space directions d (N, 3: USD
    camera axes, looking down -Z, +Y up), and which lie in front of the lens."""
    d = np.asarray(d, dtype=float)
    (fx, fy), (cx, cy) = s.focal_px(focal_length_mm), s.principal
    x, y, z = d[:, 0], -d[:, 1], -d[:, 2]                         # OpenCV camera axes: y down, z forward
    if s.projection == PINHOLE:
        front = z > 1e-12
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.stack([fx * x / z + cx, fy * y / z + cy], axis=1), front
    r = np.hypot(x, y)
    th = np.arctan2(r, z)
    t2 = th * th
    k1, k2, k3, k4 = s.k
    thd = th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(r > 1e-12, thd / r, 0.0)
    return np.stack([fx * scale * x + cx, fy * scale * y + cy], axis=1), th < math.pi   # a fisheye sees past 90°


def unproject(s: Sensor, focal_length_mm: float, uv: np.ndarray) -> np.ndarray:
    """Unit camera-space directions (USD camera axes) through pixel coordinates uv (N, 2)."""
    uv = np.asarray(uv, dtype=float)
    (fx, fy), (cx, cy) = s.focal_px(focal_length_mm), s.principal
    a, b = (uv[:, 0] - cx) / fx, (uv[:, 1] - cy) / fy
    if s.projection == PINHOLE:
        x, y, z = a, b, np.ones_like(a)
    else:
        thd = np.hypot(a, b)
        th = thd.copy()
        k1, k2, k3, k4 = s.k
        for _ in range(20):                                     # Newton: θ(1 + k1θ² + ...) = θ_d
            t2 = th * th
            f = th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - thd
            df = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
            th = th - f / df
        with np.errstate(divide="ignore", invalid="ignore"):
            sr = np.where(thd > 1e-12, np.sin(th) / thd, 1.0)
        x, y, z = a * sr, b * sr, np.cos(th)
    d = np.stack([x, -y, -z], axis=1)                               # back to USD camera axes
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def in_image(s: Sensor, focal_length_mm: float, d: np.ndarray) -> np.ndarray:
    uv, front = project(s, focal_length_mm, d)
    w, h = s.resolution_px
    with np.errstate(invalid="ignore"):
        return front & (uv[:, 0] >= 0) & (uv[:, 0] <= w) & (uv[:, 1] >= 0) & (uv[:, 1] <= h)


DEFAULT = "2mp_varifocal"

# Rated minimum illumination (colour, AGC on): night mode's gain limit (environment.camera_night_stops).
# From a shipping security camera of each preset's class; a datasheet's figure is the light at which
# the picture still reaches ~30 IRE (below a mid-grey target), so treating it as where auto exposure runs out
# is a little generous.
HIK_2MP = ("Hikvision DS-2CD2023G2-I datasheet (2026-01-05): 1/2.8in CMOS, 1920x1080, colour 0.005 lux @ (F1.6, AGC ON); "
           "https://assets.hikvision.com/prd/normal/all/doc/sm000058898/DS-2CD2023G2-I_Datasheet_20260105.pdf")
HIK_4MP = ("Hikvision DS-2CD2043G2-I(U) product page: 4 MP 2688x1520 (a 1/3in imager, the nearest sourced 4 MP 2.8 mm "
           "camera), colour 0.005 lux @ (F1.6, AGC ON); "
           "https://www.hikvision.com/en/products/IP-Products/Network-Cameras/Pro-Series-EasyIP-/ds-2cd2043g2-i-u-/")
DAHUA_8MP = ("Dahua IPC-HDW5842TM-SE 8 MP, 2.8 mm fixed: colour 0.003 lux @ F1.6 (30 IRE); https://www.dahuasecurity.com/th/"
             "products/All-Products/Network-Cameras/WizMind-8-Series/5-Series/8MP/IPC-HDW5842TM-SE-S2(For-Project)")

SENSORS: dict[str, Sensor] = {s.key: s for s in (
    # v1's camera, unchanged so existing seeds keep their output: the nominal 1/2.8" 16:9 size
    # (a 1920×1080 imager at 2.9 µm, e.g. Sony IMX327, measures 5.57 × 3.13 mm).
    Sensor(DEFAULT, "1/2.8in 2 MP, varifocal (Field Of View setting)", (5.6, 3.15), (1920, 1080), None,
           "1/2.8in 16:9 nominal format; 1920x1080 at 2.9 um (Sony IMX327 class)",
           min_lux=0.005, min_lux_source=HIK_2MP),
    # The common 4 MP turret / bullet: a 2688×1520 imager at 2.0 µm behind a fixed 2.8 mm lens.
    Sensor("4mp_2p8mm", "1/2.7in 4 MP, 2.8 mm fixed", (5.376, 3.04), (2688, 1520), 2.8,
           "2688x1520 at 2.0 um (OmniVision OS04A10 class, 1/2.7in); 2.8 mm fixed lens, the usual wide option",
           min_lux=0.005, min_lux_source=HIK_4MP),
    # 4K security cameras: a 3840×2160 imager at 2.0 µm (1/1.8") behind a fixed 2.8 mm lens.
    Sensor("8mp_2p8mm", "1/1.8in 8 MP (4K), 2.8 mm fixed", (7.68, 4.32), (3840, 2160), 2.8,
           "3840x2160 at 2.0 um (Sony IMX334 class, 1/1.8in); 2.8 mm fixed lens",
           min_lux=0.003, min_lux_source=DAHUA_8MP),
    # Isaac Sim 6.0 library: Luxonis OAK-D Pro W PoE, its RGB camera (pinhole in Isaac's asset).
    Sensor("isaac_oak_d_pro_w", "Isaac library: Luxonis OAK-D Pro W PoE (RGB)", (5.952, 3.348), (3840, 2160), 3.5467,
           "Isaac Sim 6.0 asset oak_d_pro_w_poe.usd, prim Camera_rgb_imx378: focalLength 3.5467 mm, apertures "
           "5.952 x 3.348 mm, ftheta width/height 3840x2160, no projection type (pinhole); read from the asset in "
           "Isaac 6.0 (sensor_asset_dump, Dec 7)",
           isaac_asset="/Isaac/Sensors/Luxonis/OAK-D_Pro_W_PoE/oak_d_pro_w_poe.usd",
           min_lux_source="none published: Luxonis gives the IMX378's auto-exposure limit (33 ms at 30 fps) but no "
                          "maximum gain, lens f-number or minimum illumination (docs.luxonis.com IMX378, OAK-D Pro W PoE)"),
    # Isaac Sim 6.0 library: Sensing SG8S-AR0820C H120YA, an 8 MP (AR0820, 2.1 µm) equidistant
    # fisheye. Its asset's extra fthetaPoly terms use an undocumented convention and aren't
    # copied: the plain equidistant lens (k = 0) is the model the Isaac probe verified.
    Sensor("isaac_sensing_sg8s_h120", "Isaac library: Sensing SG8S AR0820 H120YA (8 MP fisheye)", (8.064, 4.536),
           (3840, 2160), 4.01,
           "Isaac Sim 6.0 asset SG8S-AR0820C-5300-G2A-H120YA.usd: focalLength 4.01 mm, apertures 8.064 x 4.536 mm, "
           "fthetaCx/Cy 1919.109/1087.727, 3840x2160, cameraProjectionType fisheyeEquidistant, fthetaMaxFov 120 "
           "(sensor_asset_dump, Dec 7); equidistant part only (fthetaPoly residual terms not converted)",
           projection=FISHEYE, principal_px=(1919.109, 1087.727),
           isaac_asset="/Isaac/Sensors/Sensing/SG8/H120YA/SG8S-AR0820C-5300-G2A-H120YA.usd",
           min_lux_source="none found: Sensing's SG8S/JV8S AR0820 sheets give the lens (F1.6) but no minimum illumination"),
)}

KEYS = tuple(SENSORS)


def sensor(key: str) -> Sensor:
    return SENSORS[key]


def manifest(s: Sensor, focal_length_mm: float) -> dict:
    """The manifest's `sensor` block for one camera."""
    hfov, vfov = s.fov_deg(0.0) if s.focal_length_mm is not None else (
        math.degrees(2 * math.atan(a / 2 / focal_length_mm)) for a in s.sensor_mm)
    out = {"preset": s.key, "label": s.label, "sensor_mm": list(s.sensor_mm), "resolution_px": list(s.resolution_px),
           "pixel_um": s.pixel_um, "focal_length_mm": focal_length_mm, "hfov_deg": round(hfov, 2), "vfov_deg": round(vfov, 2),
           "projection": s.projection, "distortion": s.lens(focal_length_mm), "source": s.source,
           "min_lux": s.min_lux, "min_lux_source": s.min_lux_source}
    if s.projection in ISAAC_NOTES:
        out["isaac_notes"] = ISAAC_NOTES[s.projection]
    if s.isaac_asset:
        out["isaac_asset"] = s.isaac_asset
    return out
