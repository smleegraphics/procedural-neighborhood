"""Cut the hero clip from existing media with ffmpeg: a captioned cut for the portfolio and a clean cut for the site.

    .venv/bin/python scripts/site/build_hero.py --captures ../isaac-captures/dec8 \
        --sensor-views out/sensor_views/clean -o dist/portfolio --variety top1.png="caption" top2.png="caption" ...

Order: several neighborhoods from the same generator, then one of them in Isaac Sim, then a security camera in it
and what that camera records. Stills get a slow push-in so the clip never sits still. Silent.

Two cuts from the same shots:
- portfolio (hero.mp4, hero_1280.mp4, hero.gif): captions, and the labelled 2x2 sensor panel full frame.
- site (hero_site.mp4, hero_site_1280.mp4): no captions, and every frame filled, because the page crops the video
  to whatever shape the hero box has (object-fit: cover; about 3.5:1 on a laptop, the middle half of the frame's
  height; 16:9 on a tablet; about 1.65:1 on a phone). A 2x2 panel would be cut through both rows by the laptop
  band, so the four sensor views play full frame one after another, wiping from one to the next on the same
  moment of the clip: picture, boxes, labels, depth. Their subjects sit in the middle band. The portfolio cut's
  plain security-camera shot is left out: it is the same picture as the first view.
Captions are drawn with PIL (this ffmpeg has no drawtext) and laid on after the crossfades, cut in the middle of
each fade, so two captions never show at once. --sensor-views is compose_labels.py --clean's output.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 30
FADE = 0.4               # s: crossfade between shots
STILL = 1.7              # s: each variety still
# The Dec 8 aerial (1280x720) shows the edge of the ground, khaki beyond the woods, in its top corners. Measured: the
# largest 16:9 crop that stays 6 px clear of that edge in every frame of the shot (sampled at 8 fps, 2-6 s). It is
# enlarged 1.33x in the 1280 cut and 2.0x in the 1920 one.
AERIAL_CROP = (960, 540, 154, 178)
SENSOR_VIEW = 2.4        # s: each sensor view in the site cut
PUSH = 0.05              # a still grows by this fraction over its shot
FONT = "/System/Library/Fonts/Helvetica.ttc"
MAX_MB = {1920: 8.0, 1280: 4.0}  # web budgets: the site autoplays the clip on its first screen
CRFS = range(23, 33)             # best quality first; the first that fits its budget wins
GIF_START, GIF_LEN, GIF_FPS, GIF_MAX_MB = 0.0, 7.5, 8, 6.0   # 8 fps: the push-in changes every frame
GIF_WIDTHS = (560, 480, 400)     # widest first; the first that fits GIF_MAX_MB wins


@dataclass
class Shot:
    src: Path                       # an image or a video
    start: float                    # s into a video source
    length: float                   # s on screen
    caption: str = ""
    place: str = "corner"           # corner | centre
    into: str = "fade"              # the xfade transition into this shot
    crop: tuple[int, int, int, int] | None = None   # w, h, x, y in source pixels, before scaling to the frame


def plan(cap: Path, views: Path, variety: list[tuple[Path, str]]) -> dict[str, list[Shot]]:
    """Both cuts' shots. Isaac sources are the Dec 8 GPU session's captures. The labelled panel titles its quadrants
    and puts legends along their edges, so its caption sits at the centre, above the seam."""
    common = [Shot(f, 0.0, STILL, c) for f, c in variety] + [
        Shot(cap / "recording/aerial_seed7.mp4", 2.0, 4.0, "Seed 7 in Isaac Sim 6.0", crop=AERIAL_CROP)]
    # The panel's own camera, unlabelled first. The site cut opens its sensor views on that same picture instead.
    portfolio = common + [
        Shot(cap / "sec_lot_0034_drive_c30.mp4", 0.0, 3.5, "A security camera on one of its driveways"),
        Shot(cap / "LB_c30/clip/labels_panel.mp4", 0.0, 7.0, "What it records: picture, labels, boxes, depth", "centre")]
    site = [replace(s, caption="") for s in common]          # same shots, uncaptioned
    t = 0.0
    for i, view in enumerate(("rgb", "boxes", "semantic", "depth")):   # one camera: each wipe lands on the same moment
        site.append(Shot(views / f"{view}.mp4", t, SENSOR_VIEW, into="wipeleft" if i else "fade"))
        t += SENSOR_VIEW - FADE
    return {"portfolio": portfolio, "site": site}


def caption(text: str, place: str, out: Path) -> None:
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT, 42)
    # centre: on the panel's vertical seam, just above its horizontal one, clear of the quadrant titles below it
    x, y, anchor = (60, H - 64, "ls") if place == "corner" else (W // 2, H // 2 - 36, "ms")
    x0, y0, x1, y1 = d.textbbox((x, y), text, font=f, anchor=anchor)
    d.rounded_rectangle((x0 - 18, y0 - 14, x1 + 18, y1 + 16), 8, fill=(0, 0, 0, 200))
    d.text((x, y), text, font=f, fill=(255, 255, 255, 255), anchor=anchor)
    im.save(out)


def segment(shot: Shot, out: Path) -> None:
    n = round(shot.length * FPS)
    if shot.src.suffix.lower() in (".png", ".jpg", ".jpeg"):
        # Push-in: scale up 2x first so zoompan's integer crop steps don't judder.
        base = (f"scale={2*W}:{2*H}:force_original_aspect_ratio=decrease,pad={2*W}:{2*H}:(ow-iw)/2:(oh-ih)/2,"
                f"zoompan=z='1+{PUSH}*on/{n}':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d={n}:s={W}x{H}:fps={FPS}")
        inp = ["-loop", "1", "-framerate", str(FPS), "-t", f"{shot.length}", "-i", str(shot.src)]
    else:
        crop = "crop={}:{}:{}:{},".format(*shot.crop) if shot.crop else ""
        base = f"{crop}scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={FPS}"
        inp = ["-ss", f"{shot.start}", "-t", f"{shot.length}", "-i", str(shot.src)]
    fc = f"[0:v]{base},trim=end_frame={n},setpts=PTS-STARTPTS,format=yuv420p[v]"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *inp, "-filter_complex", fc,
                    "-map", "[v]", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", str(out)], check=True)


def join(segs: list[Path], shots: list[Shot], caps: list[Path | None], out: Path) -> None:
    """Crossfade the segments into one near-lossless master, then lay each caption over its shot from the
    middle of the fade in to the middle of the fade out."""
    capped = [(i, c) for i, c in enumerate(caps) if c is not None]
    inp = [a for s in segs + [c for _, c in capped] for a in ("-i", str(s))]
    fc, prev, t, starts = [], "[0:v]", 0.0, [0.0]
    for i in range(1, len(segs)):
        t += shots[i - 1].length - FADE
        starts.append(t)
        fc.append(f"{prev}[{i}:v]xfade=transition={shots[i].into}:duration={FADE}:offset={t:.3f}[x{i}]")
        prev = f"[x{i}]"
    total = starts[-1] + shots[-1].length
    for k, (i, _) in enumerate(capped):
        a = starts[i] + (FADE / 2 if i else 0.0)
        b = starts[i + 1] + FADE / 2 if i + 1 < len(segs) else total
        fc.append(f"{prev}[{len(segs) + k}:v]overlay=0:0:enable='gte(t,{a:.3f})*lt(t,{b:.3f})'[c{k}]")
        prev = f"[c{k}]"
    fc.append(f"{prev}format=yuv420p[out]")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *inp, "-filter_complex", ";".join(fc),
                    "-map", "[out]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", str(out)], check=True)


def encode(master: Path, out: Path, width: int) -> int:
    """H.264 for the web at the best quality that fits MAX_MB[width]. Returns the crf used."""
    for crf in CRFS:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(master), "-vf", f"scale={width}:-2:flags=lanczos",
                        "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-profile:v", "high", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", "-an", str(out)], check=True)
        if out.stat().st_size / 1e6 <= MAX_MB[width]:
            return crf
    raise SystemExit(f"{out}: over {MAX_MB[width]} MB even at crf {crf}")


def gif(master: Path, out: Path) -> int:
    """The opening seconds as a palette GIF at the widest size that fits GIF_MAX_MB. Returns the width used."""
    for w in GIF_WIDTHS:
        vf = (f"fps={GIF_FPS},scale={w}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];"
              "[b][p]paletteuse=dither=bayer:bayer_scale=5")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{GIF_START}", "-t", f"{GIF_LEN}", "-i", str(master),
                        "-vf", vf, str(out)], check=True)
        if out.stat().st_size / 1e6 <= GIF_MAX_MB:
            return w
    raise SystemExit(f"{out}: over {GIF_MAX_MB} MB even at {w} px")


def cut(shots: list[Shot], tmp: Path, captions: bool) -> Path:
    segs, caps = [], []
    for i, s in enumerate(shots):
        sp = tmp / f"seg{i:02d}.mp4"
        segment(s, sp)
        segs.append(sp)
        cp = None
        if captions and s.caption:
            cp = tmp / f"cap{i:02d}.png"
            caption(s.caption, s.place, cp)
        caps.append(cp)
    master = tmp / "master.mp4"
    join(segs, shots, caps, master)
    return master


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", type=Path, required=True, help="the Isaac capture folder (isaac-captures/dec8)")
    ap.add_argument("--sensor-views", type=Path, required=True, help="compose_labels.py --clean's clean/ folder")
    ap.add_argument("--variety", nargs="+", required=True, metavar="IMAGE=CAPTION",
                    help="the variety stills in order, each image=caption")
    ap.add_argument("-o", "--out", type=Path, required=True)
    a = ap.parse_args(argv)
    variety = [(Path(v.split("=", 1)[0]), v.split("=", 1)[1]) for v in a.variety]
    cuts = plan(a.captures, a.sensor_views, variety)
    missing = sorted({str(s.src) for shots in cuts.values() for s in shots if not s.src.is_file()})
    if missing:
        raise SystemExit(f"missing: {missing}")
    a.out.mkdir(parents=True, exist_ok=True)
    outs = []
    for name, shots in cuts.items():
        tmp = Path(tempfile.mkdtemp(prefix=f"hero_{name}_"))
        master = cut(shots, tmp, captions=name == "portfolio")
        stem = "hero" if name == "portfolio" else "hero_site"
        for width, f in ((W, f"{stem}.mp4"), (1280, f"{stem}_1280.mp4")):
            outs.append((f, f"crf {encode(master, a.out / f, width)}"))
        if name == "portfolio":
            outs.append(("hero.gif", f"{gif(master, a.out / 'hero.gif')} px wide"))
        shutil.rmtree(tmp)
    for f, how in outs:
        print(f, f"{(a.out / f).stat().st_size / 1e6:.2f} MB", how)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
