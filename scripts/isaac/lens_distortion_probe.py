"""Isaac Sim 6.0 (inside the container): does lens distortion authored IN A FILE render, does it
match the OpenCV equations, and what does it cost? (Cameras v2 P2, WORKSTREAMS rule 12c)

    /isaac-sim/python.sh lens_distortion_probe.py [/work/out/lens]

Builds lens_probe.usda (Z-up, metres): a dark floor with a grid of small emissive markers and
three cameras 6 m above it looking straight down, all with our 8 MP 2.8 mm preset's intrinsics
(focal 2.8 mm on 7.68 x 4.32 mm, 1280 x 720):
- Cam_Plain    no distortion schema (the control);
- Cam_Pinhole  OmniLensDistortionOpenCvPinholeAPI, barrel k1 = -0.3, k2 = 0.08;
- Cam_Fisheye  OmniLensDistortionOpenCvFisheyeAPI, equidistant, 160 deg across the width.
The schemas' attribute names, types and the `model` token are read from the schema registry
at run time (printed to schema.json), not guessed. Each camera is rendered in RT 2.0
(RealTimePathTracing) to <name>.png, every marker's centroid is found near where each
hypothesis puts it, and results.json records, per camera: median and p95 pixel error
against its own lens model AND against the plain pinhole (so "schema ignored, fell back to
pinhole" is told apart from "distorted correctly"), and ms per frame / fps with that camera's
render product active. Nothing outside OUT is written.
"""
import json
import math
import sys
import time
from pathlib import Path

from isaacsim import SimulationApp

W, H = 1280, 720
app = SimulationApp({"headless": True, "width": W, "height": H})

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade  # noqa: E402

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/work/out/lens")
OUT.mkdir(parents=True, exist_ok=True)
FOCAL, AP = 2.8, (7.68, 4.32)            # sensors.py "8mp_2p8mm"
HEIGHT = 6.0                             # camera height above the markers, metres
GRID, SPAN, MARK_R = 2.0, 40.0, 0.12     # marker spacing, half-extent, radius (metres)
PINHOLE_K = {"k1": -0.3, "k2": 0.08}
FISHEYE_FOV = 160.0                      # degrees across the image width (equidistant)
WARM, FRAMES = 60, 240                   # updates before measuring / measured
SEARCH = 14                              # px: centroid window around each predicted marker
FX = FOCAL / AP[0] * W                   # pixels
FY = FOCAL / AP[1] * H
CX, CY = W / 2, H / 2
FISH_F = (W / 2) / math.radians(FISHEYE_FOV / 2)
SCHEMAS = {"pinhole": "OmniLensDistortionOpenCvPinholeAPI", "fisheye": "OmniLensDistortionOpenCvFisheyeAPI"}


def log(*a):
    print("[lens]", *a, flush=True)


# --- projection models (camera looks down -Z, +Y up; OpenCV: x right, y down, z forward) -------

def to_cv(p_world, cam_pos):
    v = np.asarray(p_world, float) - cam_pos       # the cameras aren't rotated: camera axes = world axes
    return np.stack([v[:, 0], -v[:, 1], -v[:, 2]], axis=1)


def project_pinhole(c, k=None):
    x, y = c[:, 0] / c[:, 2], c[:, 1] / c[:, 2]
    if k:
        r2 = x * x + y * y
        k1, k2, k3 = k.get("k1", 0), k.get("k2", 0), k.get("k3", 0)
        p1, p2 = k.get("p1", 0), k.get("p2", 0)
        radial = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        x, y = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([FX * x + CX, FY * y + CY], axis=1)


def project_fisheye(c, f=FISH_F, k=(0, 0, 0, 0)):
    r = np.hypot(c[:, 0], c[:, 1])
    th = np.arctan2(r, c[:, 2])
    thd = th * (1 + k[0] * th ** 2 + k[1] * th ** 4 + k[2] * th ** 6 + k[3] * th ** 8)
    s = np.where(r > 1e-12, thd / np.maximum(r, 1e-12), 0.0)
    return np.stack([f * s * c[:, 0] + CX, f * s * c[:, 1] + CY], axis=1)


# --- schema introspection ------------------------------------------------------------------------

def schema_info(name):
    reg = Usd.SchemaRegistry()
    d = reg.FindAppliedAPIPrimDefinition(name)
    if d is None:
        return None
    out = {}
    for prop in d.GetPropertyNames():
        spec = d.GetSchemaAttributeSpec(prop)
        if spec is None:
            continue
        out[prop] = {"type": str(spec.typeName), "default": str(spec.default),
                     "allowedTokens": [str(t) for t in (spec.GetInfo("allowedTokens") or [])]}
    return out


def pick_model_token(info, want):
    for prop, meta in info.items():
        if prop.endswith(":model"):
            toks = meta["allowedTokens"]
            hit = [t for t in toks if want.lower() in t.lower()]
            return prop, (hit[0] if hit else meta["default"]), toks
    return None, None, []


def apply_lens(prim, kind, values):
    """Apply SCHEMAS[kind] and set `values` (suffix -> value) on its attributes, by registry name."""
    name = SCHEMAS[kind]
    info = schema_info(name)
    if info is None:
        return {"applied": False, "why": f"{name} not in the schema registry"}
    prim.AddAppliedSchema(name)
    model_prop, token, toks = pick_model_token(info, "opencvPinhole" if kind == "pinhole" else "opencvFisheye")
    if model_prop is None:
        model_prop, token, toks = pick_model_token(info, kind)
    if model_prop:
        prim.GetAttribute(model_prop).Set(token)
    set_ = {}
    for suffix, v in values.items():
        prop = next((p for p in info if p.split(":")[-1] == suffix), None)
        if prop is None:
            set_[suffix] = "NO SUCH ATTRIBUTE"
            continue
        attr = prim.GetAttribute(prop)
        tn = info[prop]["type"]
        val = Gf.Vec2i(*v) if tn.startswith("int2") else Gf.Vec2f(*v) if tn.startswith("float2") else float(v)
        attr.Set(val)
        set_[prop] = str(val)
    return {"applied": True, "schema": name, "model": [model_prop, token, toks], "set": set_}


# --- scene ---------------------------------------------------------------------------------------

def build():
    path = OUT / "lens_probe.usda"
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    st.SetDefaultPrim(UsdGeom.Xform.Define(st, "/World").GetPrim())
    UsdLux.DomeLight.Define(st, "/World/Sky").CreateIntensityAttr(50.0)

    def material(p, rgb, emit):
        m = UsdShade.Material.Define(st, p)
        s = UsdShade.Shader.Define(st, f"{p}/Surface")
        s.CreateIdAttr("UsdPreviewSurface")
        s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        s.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emit))
        s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
        m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
        return m

    floor = UsdGeom.Mesh.Define(st, "/World/Floor")
    e = SPAN + 20
    floor.CreatePointsAttr([(-e, -e, 0), (e, -e, 0), (e, e, 0), (-e, e, 0)])
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(material("/World/Looks/Floor", (0.02, 0.02, 0.02), (0, 0, 0)))
    glow = material("/World/Looks/Marker", (1, 1, 1), (20, 20, 20))
    ticks = np.arange(-SPAN, SPAN + 1e-6, GRID)
    marks = np.array([(x, y, MARK_R) for x in ticks for y in ticks])
    proto = UsdGeom.Sphere.Define(st, "/World/Markers/Proto/Ball")
    proto.CreateRadiusAttr(MARK_R)
    UsdShade.MaterialBindingAPI.Apply(proto.GetPrim()).Bind(glow)
    pi = UsdGeom.PointInstancer.Define(st, "/World/Markers")
    pi.CreatePrototypesRel().SetTargets([Sdf.Path("/World/Markers/Proto")])
    pi.CreateProtoIndicesAttr([0] * len(marks))
    pi.CreatePositionsAttr([Gf.Vec3f(*p) for p in marks])

    lens = {}
    for name, kind in (("Cam_Plain", None), ("Cam_Pinhole", "pinhole"), ("Cam_Fisheye", "fisheye")):
        cam = UsdGeom.Camera.Define(st, f"/World/{name}")
        cam.CreateFocalLengthAttr(FOCAL)
        cam.CreateHorizontalApertureAttr(AP[0])
        cam.CreateVerticalApertureAttr(AP[1])
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 1000.0))
        UsdGeom.Xformable(cam).AddTranslateOp().Set(Gf.Vec3d(0, 0, HEIGHT + MARK_R))
        if kind == "pinhole":
            lens[name] = apply_lens(cam.GetPrim(), kind, {"fx": FX, "fy": FY, "cx": CX, "cy": CY, "imageSize": (W, H), **PINHOLE_K})
        elif kind == "fisheye":
            lens[name] = apply_lens(cam.GetPrim(), kind, {"fx": FISH_F, "fy": FISH_F, "cx": CX, "cy": CY, "imageSize": (W, H),
                                                          "k1": 0.0, "k2": 0.0, "k3": 0.0, "k4": 0.0})
    st.GetRootLayer().Save()
    return path, marks, lens


# --- render and measure --------------------------------------------------------------------------

def centroids(img, pred):
    lum = img[..., :3].astype(float).mean(axis=2)
    thr = max(lum.max() * 0.3, 20)
    found = np.full((len(pred), 2), np.nan)
    for i, (u, v) in enumerate(pred):
        if not (SEARCH <= u < W - SEARCH and SEARCH <= v < H - SEARCH):
            continue
        u0, v0 = int(round(u)), int(round(v))
        win = lum[v0 - SEARCH:v0 + SEARCH + 1, u0 - SEARCH:u0 + SEARCH + 1]
        wgt = np.where(win > thr, win, 0.0)
        if wgt.sum() <= 0:
            continue
        ys, xs = np.mgrid[-SEARCH:SEARCH + 1, -SEARCH:SEARCH + 1]
        found[i] = (u0 + (wgt * xs).sum() / wgt.sum(), v0 + (wgt * ys).sum() / wgt.sum())
    return found


def errors(found, pred):
    ok = ~np.isnan(found[:, 0])
    if not ok.any():
        return {"matched": 0}
    d = np.hypot(*(found[ok] - pred[ok]).T)
    return {"matched": int(ok.sum()), "median_px": round(float(np.median(d)), 2), "p95_px": round(float(np.percentile(d, 95)), 2)}


def separated(pred, min_px=2.5 * SEARCH):
    """Markers whose predicted neighbours are far enough apart that a window can't grab the wrong one."""
    keep = np.ones(len(pred), bool)
    for i in range(len(pred)):
        d = np.hypot(*(pred - pred[i]).T)
        d[i] = np.inf
        keep[i] = d.min() > min_px
    return keep


def main():
    settings = carb.settings.get_settings()
    settings.set("/rtx/rendermode", "RealTimePathTracing")
    path, marks, lens = build()
    (OUT / "schema.json").write_text(json.dumps({k: schema_info(v) for k, v in SCHEMAS.items()}, indent=1))
    log("lens authoring:", json.dumps(lens))
    ctx = omni.usd.get_context()
    ctx.open_stage(str(path))
    for _ in range(30):
        app.update()
    import omni.replicator.core as rep
    cam_pos = np.array([0.0, 0.0, HEIGHT + MARK_R])
    cv = to_cv(marks, cam_pos)
    hyp = {"pinhole_plain": project_pinhole(cv), "pinhole_k": project_pinhole(cv, PINHOLE_K), "fisheye": project_fisheye(cv)}
    own = {"Cam_Plain": "pinhole_plain", "Cam_Pinhole": "pinhole_k", "Cam_Fisheye": "fisheye"}
    results = {"lens": lens, "intrinsics": {"fx": FX, "fy": FY, "cx": CX, "cy": CY, "fisheye_f": FISH_F, "res": [W, H]},
               "rendermode": settings.get("/rtx/rendermode"), "cameras": {}}
    for name in ("Cam_Plain", "Cam_Pinhole", "Cam_Fisheye"):
        rp = rep.create.render_product(f"/World/{name}", (W, H))
        ann = rep.AnnotatorRegistry.get_annotator("rgb")
        ann.attach([rp])
        for _ in range(WARM):
            app.update()
        t = time.perf_counter()
        for _ in range(FRAMES):
            app.update()
        ms = (time.perf_counter() - t) / FRAMES * 1000
        rep.orchestrator.step()
        img = np.asarray(ann.get_data())
        try:
            from PIL import Image
            Image.fromarray(img[..., :3].astype(np.uint8)).save(OUT / f"{name}.png")
        except Exception as e:   # noqa: BLE001
            np.save(OUT / f"{name}.npy", img)
            log("PIL save failed, wrote .npy:", repr(e))
        row = {"ms_per_frame": round(ms, 2), "fps": round(1000 / ms, 1), "image_mean": round(float(img[..., :3].mean()), 2)}
        for h, pred in hyp.items():
            keep = separated(pred)
            row[f"vs_{h}"] = errors(centroids(img, pred[keep]), pred[keep])
        row["own_model"] = own[name]
        results["cameras"][name] = row
        log(name, json.dumps(row))
        ann.detach([rp])
        rp.destroy()
    for name, row in results["cameras"].items():
        own_err = row[f"vs_{row['own_model']}"].get("median_px", float("inf"))
        plain_err = row["vs_pinhole_plain"].get("median_px", float("inf"))
        row["verdict"] = ("control" if name == "Cam_Plain" else
                          "DISTORTED as authored" if own_err < 2.0 and plain_err > 5.0 else
                          "IGNORED (renders as plain pinhole)" if plain_err < 2.0 else "MISMATCH: read the images")
    plain_ms = results["cameras"]["Cam_Plain"]["ms_per_frame"]
    for row in results["cameras"].values():
        row["ms_vs_plain_pct"] = round(100 * (row["ms_per_frame"] / plain_ms - 1), 1)
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    log("verdicts:", {k: v["verdict"] for k, v in results["cameras"].items()})


try:
    main()
finally:
    app.close()
