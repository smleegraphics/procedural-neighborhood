"""Pick Phase-B security-clip windows from an export's own animation (Mac, pxr + numpy, no GPU).

    .venv/bin/python isaac/gpu_session/pick_security.py <scene.usda> -o isaac/gpu_session/security_clips.json

For every lot camera and every start time (--step s apart, a --dur s window, up to --t-max), count the samples where
a MOVING car (/World/Traffic/Car_*) is at least --car-px wide and a walker (/World/Pedestrians/Person_*) at least
--walker-px tall on screen, both inside the frame and in front of the camera (sizes from distance: car 4.5 m long,
walker 1.75 m; at --width px across). Occlusion is NOT modelled: the GPU session's near-field filter and the
first-frame gate catch blocked views. Planting beds (the site shows none): each candidate's share of the frame
covered by bed surfaces (*/Ground/Beds) and plants (*/Garden/Plants instances, as upright boxes) is rasterised at 1/10
of the clip resolution with no occlusion (so an over-estimate); cameras above --max-bed are dropped. Ranked by samples with both big, then the biggest walker; one window per
camera; --keep candidates written (the session takes the first --sec-n that pass the near-field filter).
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
from PIL import Image, ImageDraw
from pxr import Usd, UsdGeom

CAR_M, WALKER_M = 4.5, 1.75


def bed_geometry(st) -> list[np.ndarray]:
    """World-space polygons of every planting bed and plant: bed faces as-is; each plant instance as the 4 upright
    faces of its prototype's (scaled) bounding box."""
    polys = []
    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
    for p in st.Traverse():
        if p.GetName() == "Beds" and p.IsA(UsdGeom.Mesh):
            m = UsdGeom.Mesh(p)
            pts = np.array(m.GetPointsAttr().Get(), float)
            xf = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            pts = (np.c_[pts, np.ones(len(pts))] @ xf)[:, :3]
            i = 0
            for c in m.GetFaceVertexCountsAttr().Get():
                polys.append(pts[np.array(m.GetFaceVertexIndicesAttr().Get()[i:i + c])])
                i += c
        elif p.GetName() == "Plants" and p.IsA(UsdGeom.PointInstancer):
            pi = UsdGeom.PointInstancer(p)
            protos = [st.GetPrimAtPath(t) for t in pi.GetPrototypesRel().GetTargets()]
            ext = [bb.ComputeLocalBound(q).GetRange() for q in protos]
            ids = pi.GetProtoIndicesAttr().Get() or []
            for k, m4 in enumerate(pi.ComputeInstanceTransformsAtTime(Usd.TimeCode.Default(), Usd.TimeCode.Default())):
                rg = ext[ids[k]]
                lo, hi = np.array(rg.GetMin()), np.array(rg.GetMax())
                cx = np.array([[x, y, z] for z in (lo[2], hi[2]) for x, y in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]))])
                xf = np.array(m4) @ np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
                w = (np.c_[cx, np.ones(8)] @ xf)[:, :3]
                for f in ((0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)):
                    polys.append(w[list(f)])
    return polys


def bed_share(polys, inv, gc, w, h, near=0.3) -> float:
    """Share of a w x h frame covered by the bed polygons (no occlusion). Polygons crossing the near plane are
    clipped to it."""
    img = Image.new("1", (w, h), 0)
    dr = ImageDraw.Draw(img)
    fx = gc.focalLength / gc.horizontalAperture * w
    fy = gc.focalLength / gc.verticalAperture * h
    for pg in polys:
        c = (np.c_[pg, np.ones(len(pg))] @ inv)[:, :3]
        z = -c[:, 2]
        if (z < near).all() or np.linalg.norm(c.mean(0)) > 120:
            continue
        if (z < near).any():                        # clip to the near plane (Sutherland-Hodgman, one plane)
            out = []
            for i in range(len(c)):
                a, b = c[i], c[(i + 1) % len(c)]
                za, zb = -a[2], -b[2]
                if za >= near:
                    out.append(a)
                if (za >= near) != (zb >= near):
                    t = (za - near) / (za - zb)
                    out.append(a + t * (b - a))
            if len(out) < 3:
                continue
            c = np.array(out)
            z = -c[:, 2]
        u = w / 2 + fx * c[:, 0] / z
        v = h / 2 - fy * c[:, 1] / z
        dr.polygon(list(zip(u.tolist(), v.tolist())), fill=1)
    return float(np.asarray(img, bool).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--dur", type=float, default=9.0)
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--t-max", type=float, default=110.0)
    ap.add_argument("--width", type=int, default=1920, help="the clip render width (sizes are measured at the resolution filmed)")
    ap.add_argument("--car-px", type=float, default=150.0)
    ap.add_argument("--walker-px", type=float, default=80.0)
    ap.add_argument("--keep", type=int, default=10)
    ap.add_argument("--max-bed", type=float, default=0.05, help="drop cameras whose frame is more than this share beds/plants")
    a = ap.parse_args()
    st = Usd.Stage.Open(a.scene)
    tcps = st.GetTimeCodesPerSecond()
    times = np.arange(0.0, a.t_max + a.dur + 1e-6, a.step)
    movers = {}
    for root, kind in (("/World/Traffic", "car"), ("/World/Pedestrians", "walker")):
        for p in st.GetPrimAtPath(root).GetChildren():
            if not p.GetName().startswith(("Car_", "Person_")):
                continue
            xf = UsdGeom.Xformable(p)
            pos = np.array([list(xf.ComputeLocalToWorldTransform(Usd.TimeCode(t * tcps)).ExtractTranslation()) for t in times])
            pos[:, 2] += 0.9                                    # aim at the body, not the feet
            moving = np.r_[np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1) > 0.05 * a.step, False]
            movers[p.GetPath().pathString] = (kind, pos, moving)
    cams = [p for p in Usd.PrimRange(st.GetPrimAtPath("/World/Lots")) if p.IsA(UsdGeom.Camera) and "/Cameras/" in str(p.GetPath())]
    win = int(round(a.dur / a.step))
    rows = []
    for cp in cams:
        gc = UsdGeom.Camera(cp).GetCamera(Usd.TimeCode.Default())
        inv = np.array(UsdGeom.Xformable(cp).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse())
        fpx = gc.focalLength / gc.horizontalAperture * a.width
        tx, ty = gc.horizontalAperture / 2 / gc.focalLength, gc.verticalAperture / 2 / gc.focalLength
        car_big = np.zeros(len(times), bool)
        walker_big = np.zeros(len(times), bool)
        walker_px = np.zeros(len(times))
        car_px = np.zeros(len(times))
        for kind, pos, moving in movers.values():
            hom = np.c_[pos, np.ones(len(pos))] @ inv           # row vectors (USD matrices are row-major, v * M)
            z = -hom[:, 2]
            ok = (z > 0.5) & (np.abs(hom[:, 0] / np.maximum(z, 1e-6)) <= tx) & (np.abs(hom[:, 1] / np.maximum(z, 1e-6)) <= ty)
            size = np.where(ok, (CAR_M if kind == "car" else WALKER_M) * fpx / np.maximum(z, 1e-6), 0.0)
            if kind == "car":
                car_big |= ok & moving & (size >= a.car_px)
                car_px = np.maximum(car_px, np.where(moving, size, 0))
            else:
                walker_big |= ok & (size >= a.walker_px)
                walker_px = np.maximum(walker_px, size)
        best = None
        for s in range(0, len(times) - win, 1):
            sl = slice(s, s + win)
            both = int((car_big[sl] & walker_big[sl]).sum())
            key = (both, int(walker_big[sl].sum()), int(car_big[sl].sum()), float(walker_px[sl].max()))
            if both and (best is None or key > best[0]):
                best = (key, s)
        if best:
            (both, wb, cb, wmax), s = best
            rows.append({"id": "sec_" + str(cp.GetPath()).split("/")[3].lower() + "_" + cp.GetName().lower(),
                         "camera": str(cp.GetPath()), "start_s": float(times[s]), "dur_s": a.dur, "both_big": both,
                         "walker_big": wb, "car_big": cb, "max_walker_px": round(wmax),
                         "max_car_px": round(float(car_px[s:s + win].max()))})
    polys = bed_geometry(st)
    for row in rows:
        cp = st.GetPrimAtPath(row["camera"])
        inv = np.array(UsdGeom.Xformable(cp).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse())
        row["bed_share"] = round(bed_share(polys, inv, UsdGeom.Camera(cp).GetCamera(Usd.TimeCode.Default()), a.width // 10,
                                           a.width * 9 // 160), 3)
    dropped = [r_["id"] for r_ in rows if r_["bed_share"] > a.max_bed]
    rows = [r_ for r_ in rows if r_["bed_share"] <= a.max_bed]
    if dropped:
        print(f"dropped for beds > {a.max_bed}: {dropped}")
    rows.sort(key=lambda r: (r["both_big"], r["walker_big"], r["max_walker_px"]), reverse=True)
    out = {"note": f"Ranked from {a.scene}: lot cameras + {a.dur:g} s windows where a MOVING car >= {a.car_px:g} px wide and a "
                   f"walker >= {a.walker_px:g} px tall are both in view (at {a.width} px across; sizes from distance, no "
                   "occlusion), beds/plants <= {a.max_bed} of the frame. The session takes the first --sec-n that pass its near-field filter.",
           "clips": rows[:a.keep]}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"{len(rows)} cameras have a window; top {min(a.keep, len(rows))}:")
    for r in rows[:a.keep]:
        print(f"  {r['id']:30} t={r['start_s']:6.1f}  both {r['both_big']:2}  walker {r['max_walker_px']:4} px  car {r['max_car_px']:4} px  beds {r['bed_share']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
