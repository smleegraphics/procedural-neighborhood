"""Compose the labelled-data 2x2 panel from t_labels' raw per-frame outputs, on the Mac (PIL + numpy + ffmpeg).

    .venv/bin/python isaac/gpu_session/compose_labels.py <results>/LB_clip/labels -o <out_dir> [--still 0]

Layout (each panel = the render's resolution, so the grid is 2x it):
    Camera picture (RGB)                 | Class of every pixel (semantic ids, one colour per class)
    A box per road user (car, person)    | Depth, X to Y m (distance_to_camera, colour-mapped)
Sky (no surface) is black. The depth range X..Y is fixed for the whole clip (2nd..98th percentile over all frames), so colours mean the same
distance in every frame. Class colours are fixed per class name (a palette in order of first appearance, with car and
person pinned), with a legend of the classes present. Writes panel_NNNNN.png per frame, labels_panel.mp4 (30 fps,
H.264) and labels_still.png (--still frame).
--clean also writes the same views with no titles or legends, for layouts that crop or caption them their own way:
clean/<view>/NNNNN.png and clean/<view>.mp4 for each view (rgb, semantic, boxes, depth) and the 2x2 panel.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
ROAD_USERS = {"car": (255, 140, 0), "person": (0, 210, 255)}
PINNED = {"car": (255, 140, 0), "person": (0, 210, 255), "BACKGROUND": (0, 0, 0), "UNLABELLED": (40, 40, 40)}
PALETTE = [(31, 119, 180), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75), (227, 119, 194),
           (127, 127, 127), (188, 189, 34), (23, 190, 207), (174, 199, 232), (152, 223, 138), (255, 152, 150),
           (197, 176, 213), (196, 156, 148), (247, 182, 210), (199, 199, 199), (219, 219, 141), (158, 218, 229),
           (57, 59, 121), (82, 84, 163), (107, 110, 207), (99, 121, 57), (140, 162, 82), (181, 207, 107),
           (140, 109, 49), (189, 158, 57), (231, 186, 82), (132, 60, 57), (173, 73, 74), (214, 97, 107)]


def class_name(label) -> str:
    """idToLabels values look like {"class": "car"} or "car" or {"class": "car,vehicle"}."""
    if isinstance(label, dict):
        label = label.get("class", next(iter(label.values()), ""))
    return str(label).split(",")[0].strip() or "UNLABELLED"


def turbo(x: np.ndarray) -> np.ndarray:
    """Google's Turbo colormap, polynomial fit (Mikhailov 2019), x in 0..1 -> uint8 RGB."""
    x = np.clip(x, 0, 1)[..., None]
    r = 0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))))
    g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))))
    b = 0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))))
    return (np.clip(np.concatenate([r, g, b], -1), 0, 1) * 255).astype(np.uint8)


def caption(img: Image.Image, text: str, size: int) -> None:
    d = ImageDraw.Draw(img, "RGBA")
    f = ImageFont.truetype(FONT, size)
    pad = size // 3
    w = d.textlength(text, font=f)
    d.rectangle([0, 0, w + 2 * pad, size + 2 * pad], fill=(0, 0, 0, 170))
    d.text((pad, pad - size // 10), text, font=f, fill=(255, 255, 255))


# Display names for the legend only (stats keep the annotator's names). BACKGROUND = no surface hit: those pixels have
# no depth (measured on the Dec 8 Lot_0034 frame), i.e. the sky. UNLABELLED = a surface with no class.
DISPLAY = {"BACKGROUND": "sky", "UNLABELLED": "unlabelled"}


def display_name(n: str) -> str:
    base, _, rest = n.partition(" (")                # "car (10)" keeps its count
    base = DISPLAY.get(base, base.replace("_", " "))
    return f"{base} ({rest}" if rest else base


def legend(img: Image.Image, items: list[tuple[str, tuple]], size: int) -> None:
    items = [(display_name(n), c) for n, c in items]
    d = ImageDraw.Draw(img, "RGBA")
    f = ImageFont.truetype(FONT, size)
    y = img.height - (len(items) * (size + 4)) - 8
    w = max(d.textlength(n, font=f) for n, _ in items) + size + 20
    d.rectangle([img.width - w - 8, y - 6, img.width, img.height], fill=(0, 0, 0, 150))
    for n, c in items:
        d.rectangle([img.width - w, y + 2, img.width - w + size, y + size], fill=tuple(c))
        d.text((img.width - w + size + 8, y), n, font=f, fill=(255, 255, 255))
        y += size + 4


def grid(p1: Image.Image, p2: Image.Image, p3: Image.Image, p4: Image.Image) -> Image.Image:
    """The 2x2 panel: RGB | semantic over boxes | depth."""
    w, h = p1.size
    g = Image.new("RGB", (2 * w, 2 * h))
    for k, p in enumerate((p1, p2, p3, p4)):
        g.paste(p, ((k % 2) * w, (k // 2) * h))
    return g


def encode(frames: str, mp4: Path, fps: int, max_mb: float) -> tuple[float, int]:
    """H.264 for the web, at most 1920 wide, at the best quality that fits max_mb. Returns (MB, crf)."""
    for crf in (20, 23, 26, 29, 32):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", frames,
                        "-vf", "scale='min(1920,iw)':-2", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(mp4)], check=True)
        if mp4.stat().st_size / 1e6 <= max_mb:
            break
    return round(mp4.stat().st_size / 1e6, 2), crf


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", type=Path, help="the labels/ folder: one NNNNN/ folder per frame")
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--still", type=int, default=0, help="frame index for labels_still.png")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--max-mb", type=float, default=8.0)
    ap.add_argument("--clean", action="store_true", help="also write each view and the panel without titles or legends")
    a = ap.parse_args()
    frames = sorted(p for p in a.labels.iterdir() if p.is_dir() and p.name.isdigit())
    if not frames:
        raise SystemExit(f"no frames under {a.labels}")
    a.out.mkdir(parents=True, exist_ok=True)
    # fixed depth range and class colours over the whole clip
    samples, colours = [], dict(PINNED)
    for fd in frames:
        dep = np.load(fd / "depth.npz")["m"]
        fin = dep[np.isfinite(dep) & (dep > 0) & (dep < 1e4)]
        if fin.size:
            samples.append(np.percentile(fin, [2, 98]))
        for lab in json.loads((fd / "semantic_labels.json").read_text()).values():
            n = class_name(lab)
            if n not in colours:
                colours[n] = PALETTE[(len(colours) - len(PINNED)) % len(PALETTE)]
    lo = float(np.min([s[0] for s in samples])) if samples else 0.0
    hi = float(np.max([s[1] for s in samples])) if samples else 1.0
    stats = {"frames": len(frames), "depth_range_m": [round(lo, 1), round(hi, 1)], "classes": sorted(colours)}
    for i, fd in enumerate(frames):
        rgb = np.asarray(Image.open(fd / "rgb.png").convert("RGB"))
        h, w = rgb.shape[:2]
        fs = max(14, h // 26)
        # 1 RGB
        p1 = Image.fromarray(rgb)
        clean = {"rgb": p1.copy()}
        caption(p1, "Camera picture", fs)
        # 2 semantic
        ids = np.load(fd / "semantic.npz")["ids"]
        id2l = json.loads((fd / "semantic_labels.json").read_text())
        lut_names = {int(k): class_name(v) for k, v in id2l.items()}
        sem = np.zeros((h, w, 3), np.uint8)
        present = []
        for k, n in lut_names.items():
            m = ids == k
            if m.any():
                sem[m] = colours[n]
                present.append((int(m.sum()), n))
        p2 = Image.fromarray(sem)
        clean["semantic"] = p2.copy()
        caption(p2, "Class of every pixel", fs)
        legend(p2, [(n, colours[n]) for _, n in sorted(present, reverse=True)[:12]], max(12, fs * 2 // 3))
        # 3 boxes on RGB
        p3 = Image.fromarray(rgb.copy())
        d3 = ImageDraw.Draw(p3)
        boxes = json.loads((fd / "boxes.json").read_text())
        n_by = {}
        for b in boxes:
            n = class_name(b["cls"])
            if n in ROAD_USERS:
                d3.rectangle([b["x0"], b["y0"], b["x1"], b["y1"]], outline=ROAD_USERS[n], width=max(2, h // 240))
                n_by[n] = n_by.get(n, 0) + 1
        clean["boxes"] = p3.copy()
        caption(p3, "A box per road user", fs)
        legend(p3, [(f"{n} ({n_by.get(n, 0)})", c) for n, c in ROAD_USERS.items()], max(12, fs * 2 // 3))
        # 4 depth
        dep = np.load(fd / "depth.npz")["m"]
        sky = ~np.isfinite(dep) | (dep <= 0) | (dep >= 1e4)          # no surface: black, not "far"
        x = (np.where(sky, hi, dep) - lo) / max(hi - lo, 1e-6)
        dimg = turbo(x)
        dimg[sky] = 0
        p4 = Image.fromarray(dimg)
        clean["depth"] = p4.copy()
        caption(p4, f"Depth, {lo:.0f} to {hi:.0f} m", fs)
        panel = grid(p1, p2, p3, p4)
        panel.save(a.out / f"panel_{i:05d}.png")
        if a.clean:
            clean["panel"] = grid(*clean.values())
            for view, img in clean.items():
                (a.out / "clean" / view).mkdir(parents=True, exist_ok=True)
                img.save(a.out / "clean" / view / f"{i:05d}.png")
        if i == a.still:
            panel.save(a.out / "labels_still.png")
    if len(frames) > 1:
        stats["mp4_mb"], stats["crf"] = encode(a.out / "panel_%05d.png", a.out / "labels_panel.mp4", a.fps, a.max_mb)
        if a.clean:
            for view in ("rgb", "semantic", "boxes", "depth", "panel"):
                encode(a.out / "clean" / view / "%05d.png", a.out / "clean" / f"{view}.mp4", a.fps, a.max_mb)
    (a.out / "compose_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
