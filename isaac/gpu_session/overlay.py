"""No viewport grid, gizmos or HUD in any capture (docs/internal/GPU_SESSION_RUNBOOK.md §3b). Used by session_runner.py and
clip_host.py, inside Kit, right after SimulationApp starts and before any scene opens.

The setting: `/persistent/app/viewport/displayOptions = 3094`. Cited, not guessed: it is the value Isaac Sim 6.0's own
SimulationApp passes on its command line (`--/persistent/app/viewport/displayOptions=3094`, in every probe run log, e.g.
isaac-feature-probe/results/session3/A/run_s3_A.log:384), and every SimulationApp + Replicator capture so far is free of
the grid (e.g. results/s5/A/ys_st7_safe/*.png). The grid in last night's seed7_night_* shots came from another path
(the streaming app's viewport). We re-assert the value rather than decode its bits (their meaning is not verified here).

The check is the evidence. On an EMPTY stage, a camera looks down at the z = 0 plane where Kit draws its grid. With no
geometry the image is flat or a smooth gradient. A grid, axis gizmo or HUD text gives thin, hard-edged lines. The
metric is the share of pixels that differ from their 3x3 neighbourhood mean by > 10 levels (a high-pass filter: smooth
gradients pass, lines fail). Above 0.1 % the overlay is ON: the caller stops before spending GPU time on captures.
"""
from __future__ import annotations

import numpy as np

DISPLAY_OPTIONS_KEY = "/persistent/app/viewport/displayOptions"
DISPLAY_OPTIONS_VALUE = 3094          # SimulationApp's own launch value (see the module doc)
EDGE_LEVELS = 10
MAX_EDGE_SHARE = 0.001


def pin_display_options(settings) -> dict:
    before = settings.get(DISPLAY_OPTIONS_KEY)
    settings.set(DISPLAY_OPTIONS_KEY, DISPLAY_OPTIONS_VALUE)
    return {"key": DISPLAY_OPTIONS_KEY, "before": before, "after": settings.get(DISPLAY_OPTIONS_KEY)}


def edge_share(rgb) -> float:
    x = np.asarray(rgb)[..., :3].astype(np.float32).mean(-1)
    p = np.pad(x, 1, mode="edge")
    local = sum(p[1 + dy:p.shape[0] - 1 + dy, 1 + dx:p.shape[1] - 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9.0
    return float((np.abs(x - local) > EDGE_LEVELS).mean())


def check(app, ctx, rep, settings, out_png=None, write_png=None) -> dict:
    """Pin the setting, open an empty stage, capture the ground plane once and measure line content."""
    from pxr import Gf, UsdGeom
    pinned = pin_display_options(settings)
    ctx.new_stage()
    for _ in range(10):
        app.update()
    st = ctx.get_stage()
    cam = UsdGeom.Camera.Define(st, "/OverlayCheckCam")
    cam.CreateFocalLengthAttr(18.0)
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(0, -20, 12), Gf.Vec3d(0, 10, 0), Gf.Vec3d(0, 0, 1))
    UsdGeom.Xformable(cam).AddTransformOp().Set(view.GetInverse())
    w, h = 640, 360
    rp = rep.create.render_product("/OverlayCheckCam", (w, h))
    an = rep.AnnotatorRegistry.get_annotator("rgb")
    an.attach(rp)
    data = None
    for _ in range(6):
        rep.orchestrator.step(rt_subframes=4)
        data = np.asarray(an.get_data())
        if data.size:
            break
    an.detach()
    rp.destroy()
    rgb = data.reshape(h, w, -1)
    if out_png and write_png:
        write_png(out_png, rgb)
    share = edge_share(rgb)
    st.RemovePrim("/OverlayCheckCam")
    return {"pinned": pinned, "edge_share": round(share, 5), "max": MAX_EDGE_SHARE, "pass": share <= MAX_EDGE_SHARE,
            "image": str(out_png) if out_png else None}
