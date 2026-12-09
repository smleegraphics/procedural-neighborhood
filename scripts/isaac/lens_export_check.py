"""Isaac Sim 6.0 (inside the container): do our exported fisheye cameras render with their lens,
where sensors.project says? (Cameras v2 P2; follows lens_distortion_probe.py)

    /isaac-sim/python.sh lens_export_check.py <export dir> [<export dir> ...] [--out /work/out/lens_export]

Each export dir is a seed export made with a fisheye Sensor preset, with lens_check.json beside
its scene.usda (from scripts/isaac/lens_check_points.py, run on the Mac: the expected pixels come
from our own lens code, not a copy of it here). Per camera listed there:
1. Schema: the camera prim as exported carries the applied API, Isaac's schema registry knows
   it (GetAppliedSchemas lists only registered schemas), and every omni:lensdistortion
   attribute has the registry's type.
2. Render: the export's scene.usda is opened; a session layer hides everything but the
   cameras, adds a dark dome and that camera's emissive markers at the world points; one RT 2.0
   frame from the exported camera prim at the lens's imageSize -> <out>/<export>_<camera>.png.
3. Measure: each marker's centroid near its expected pixel; median / p95 error against our
   project() and against a plain pinhole (the "schema ignored" case).
results.json gets a verdict per camera. Nothing outside --out is written (the session layer
is never saved).
"""
import json
import math
import sys
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade  # noqa: E402

args = sys.argv[1:]
OUT = Path(args[args.index("--out") + 1]) if "--out" in args else Path("/work/out/lens_export")
EXPORTS = [Path(a) for i, a in enumerate(args) if a != "--out" and (i == 0 or args[i - 1] != "--out")]
OUT.mkdir(parents=True, exist_ok=True)
PREFIX = "omni:lensdistortion"
WARM = 60                     # updates before grabbing the frame (path tracing converges)
MATCH_PX_AT_1280 = (2.0, 4.0)  # median, p95: pass limits at 1280 px wide, scaled with width (probe: 1.7 / 2.5)


def log(*a):
    print("[lens_export]", *a, flush=True)


def schema_check(prim):
    authored = list(prim.GetMetadata("apiSchemas").GetAddedOrExplicitItems()) if prim.HasAuthoredMetadata("apiSchemas") else []
    reg = Usd.SchemaRegistry()
    row = {"authored_api": authored, "recognised": [str(s) for s in prim.GetAppliedSchemas()], "types": {}}
    for name in authored:
        d = reg.FindAppliedAPIPrimDefinition(name)
        row[f"registry_has_{name}"] = d is not None
        if d is None:
            continue
        for a in prim.GetAuthoredAttributes():
            if a.GetName().startswith(PREFIX):
                spec = d.GetSchemaAttributeSpec(a.GetName())
                row["types"][a.GetName()] = ("NOT IN SCHEMA" if spec is None else
                                             "ok" if str(spec.typeName) == str(a.GetTypeName()) else
                                             f"{a.GetTypeName()} != {spec.typeName}")
    row["ok"] = (bool(authored) and all(n in row["recognised"] for n in authored)
                 and all(v == "ok" for v in row["types"].values()))
    return row


def isolate(stage, cameras):
    """Session layer: only the cameras stay active; a dark dome; one marker set per camera."""
    keep = {Sdf.Path(c["camera"]) for c in cameras}
    stage.SetEditTarget(stage.GetSessionLayer())

    def walk(prim):
        for child in prim.GetChildren():
            path = child.GetPath()
            if any(k == path for k in keep) or path == Sdf.Path("/Render"):   # /Render: replicator's products go there
                continue
            if any(k.HasPrefix(path) for k in keep):
                walk(child)
            else:
                child.SetActive(False)
    walk(stage.GetPseudoRoot())
    UsdLux.DomeLight.Define(stage, "/LensCheck/Sky").CreateIntensityAttr(1.0)
    m = UsdShade.Material.Define(stage, "/LensCheck/Glow")
    s = UsdShade.Shader.Define(stage, "/LensCheck/Glow/Surface")
    s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1, 1, 1))
    s.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(20, 20, 20))
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    sets = []
    for i, c in enumerate(cameras):
        root = UsdGeom.Xform.Define(stage, f"/LensCheck/Markers_{i}")
        for j, p in enumerate(c["points"]):
            ball = UsdGeom.Sphere.Define(stage, f"/LensCheck/Markers_{i}/M_{j:03d}")
            ball.CreateRadiusAttr(c["marker_radius_m"])
            ball.AddTranslateOp().Set(Gf.Vec3d(*p))
            UsdShade.MaterialBindingAPI.Apply(ball.GetPrim()).Bind(m)
        sets.append(root)
    return sets


def centroids(img, pred, search):
    lum = img[..., :3].astype(float).mean(axis=2)
    h, w = lum.shape
    thr = max(lum.max() * 0.3, 20)
    found = np.full((len(pred), 2), np.nan)
    ys, xs = np.mgrid[-search:search + 1, -search:search + 1]
    for i, (u, v) in enumerate(pred):
        if not (np.isfinite(u) and np.isfinite(v) and search <= u < w - search and search <= v < h - search):
            continue
        u0, v0 = int(round(u)), int(round(v))
        win = lum[v0 - search:v0 + search + 1, u0 - search:u0 + search + 1]
        wgt = np.where(win > thr, win, 0.0)
        if wgt.sum() > 0:
            found[i] = (u0 + (wgt * xs).sum() / wgt.sum(), v0 + (wgt * ys).sum() / wgt.sum())
    return found


def errors(found, pred):
    ok = ~np.isnan(found[:, 0]) & np.isfinite(pred[:, 0])
    if not ok.any():
        return {"matched": 0, "of": len(pred)}
    d = np.hypot(*(found[ok] - pred[ok]).T)
    return {"matched": int(ok.sum()), "of": len(pred), "median_px": round(float(np.median(d)), 2),
            "p95_px": round(float(np.percentile(d, 95)), 2)}


def main():
    import omni.replicator.core as rep
    carb.settings.get_settings().set("/rtx/rendermode", "RealTimePathTracing")
    results = {"rendermode": "RealTimePathTracing", "exports": {}}
    for export in EXPORTS:
        spec = json.loads((export / "lens_check.json").read_text())
        cams = spec["cameras"]
        ctx = omni.usd.get_context()
        ctx.open_stage(str(export / "scene.usda"))
        for _ in range(20):
            app.update()
        stage = ctx.get_stage()
        rows = {}
        for c in cams:
            rows[c["camera"]] = {"preset": c["preset"], "schema": schema_check(stage.GetPrimAtPath(c["camera"]))}
            log(c["camera"], "schema", json.dumps(rows[c["camera"]]["schema"]))
        sets = isolate(stage, cams)
        for i, c in enumerate(cams):
            for j, root in enumerate(sets):
                UsdGeom.Imageable(root).GetVisibilityAttr().Set("inherited" if j == i else "invisible")
            w, h = c["resolution"]
            rp = rep.create.render_product(c["camera"], (w, h))
            ann = rep.AnnotatorRegistry.get_annotator("rgb")
            ann.attach([rp])
            for _ in range(WARM):
                app.update()
            rep.orchestrator.step()
            img = np.asarray(ann.get_data())
            name = f"{export.name}_{c['camera'].strip('/').replace('/', '_')}"
            try:
                from PIL import Image
                Image.fromarray(img[..., :3].astype(np.uint8)).save(OUT / f"{name}.png")
            except Exception as e:   # noqa: BLE001
                np.save(OUT / f"{name}.npy", img)
                log("PIL save failed, wrote .npy:", repr(e))
            exp, pin = np.array(c["expected_px"], float), np.array(c["pinhole_px"], float)
            spacing = min(w / 9, h / 5)
            search = max(6, int(spacing / 4))
            row = rows[c["camera"]]
            row.update({"image": f"{name}.png", "image_mean": round(float(img[..., :3].mean()), 2),
                        "vs_project": errors(centroids(img, exp, search), exp),
                        "vs_pinhole_fallback": errors(centroids(img, pin, search), pin)})
            scale = w / 1280
            own, fall = row["vs_project"], row["vs_pinhole_fallback"]
            good = (own.get("matched", 0) >= 0.8 * own["of"] and own["median_px"] <= MATCH_PX_AT_1280[0] * scale
                    and own["p95_px"] <= MATCH_PX_AT_1280[1] * scale)
            row["verdict"] = ("MATCHES project()" if good and row["schema"]["ok"] else
                              "SCHEMA PROBLEM: see schema" if not row["schema"]["ok"] else
                              "IGNORED (pinhole fallback)" if fall.get("median_px", math.inf) <= 2 * scale else
                              "MISMATCH: read the image")
            log(name, json.dumps({k: row[k] for k in ("vs_project", "vs_pinhole_fallback", "verdict")}))
            ann.detach([rp])
            rp.destroy()
        results["exports"][export.name] = rows
        ctx.close_stage()
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    log("verdicts:", {f"{e}:{cam}": r["verdict"] for e, rows in results["exports"].items() for cam, r in rows.items()})


try:
    main()
finally:
    app.close()
