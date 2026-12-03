#!/usr/bin/env python3
"""
De-identify a pilot video: mask the face, strip the audio, strip the metadata.

Two steps, on purpose.

  1. --preview   draw the proposed mask on frames sampled across the whole clip
                 and tile them into one PNG, so you can SEE that the head never
                 leaves the box.  Nothing is written to the video.
  2. --apply     burn the mask in, drop the audio track, drop all metadata.

Why a static box and not a tracked blur:
  - the subject is seated and the phone is fixed, so the head barely moves;
  - it is deterministic and auditable -- there is no detector that can miss a
    frame and leak one;
  - no pose/face model is installed in this venv anyway.
The preview step is what makes the static box safe: you check every part of the
clip before you commit.

Why a box and not a crop:
  cropping moves the principal point and changes the frame aspect.  This whole
  project reasons about camera geometry, so the frame must stay as shot.

Why the box must stop ABOVE the shoulders:
  03_predict_error_from_2d.py uses shoulder width and shoulder-width-over-torso
  as features.  A full-width band that swallows the shoulders kills them.

Why -an:
  a voice counting reps is identifying too.

Why -map_metadata -1:
  phone video carries GPS (com.apple.quicktime.location.ISO6709), device model
  and creation time.  Masking the face and shipping the coordinates is not
  de-identification.

Order of operations:
  run pose estimation on the ORIGINAL, then mask.  Masking removes the nose,
  eye and ear keypoints, which person detectors lean on; the knee angle does
  not need them but the detector does.  The masked copy is for slides and the
  appendix, not for the pipeline.

Usage
  python3 src/08_deidentify.py --preview data/raw/pilot_t0/video/side.mp4
  python3 src/08_deidentify.py --preview data/raw/pilot_t0/video/side.mp4 \
          --box 0.28,0.02,0.44,0.17
  python3 src/08_deidentify.py --apply   data/raw/pilot_t0/video/side.mp4
"""
from __future__ import annotations
import argparse, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path

from PIL import Image, ImageDraw

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
ROOT = Path(__file__).resolve().parents[1]

# x, y, w, h as fractions of the DISPLAYED frame.  Default: a head-sized box
# centred across the top fifth.  Tighten it with --box after the preview.
DEFAULT_BOX = (0.25, 0.00, 0.50, 0.20)


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True)


TONEMAP = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
           "tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p")


def is_hdr(path: Path) -> bool:
    """iPhone records HLG / BT.2020 10-bit by default.

    Transcoding that straight to yuv420p without tonemapping gives a washed-out,
    flat picture -- the mask would be correct and the clip would look broken.
    """
    p = run([FFMPEG, "-i", str(path)])
    return bool(re.search(r"bt2020|arib-std-b67|smpte2084", p.stderr, re.I))


def probe(path: Path) -> tuple[int, int, float]:
    """Displayed width, height and duration.

    There is no ffprobe in this environment, so instead of parsing rotation
    metadata we decode one frame and measure it.  ffmpeg applies the display
    matrix before the filter graph, so that frame is already upright and its
    size IS the displayed size.  No rotation arithmetic, nothing to get wrong.
    """
    with tempfile.TemporaryDirectory() as td:
        png = Path(td) / "probe.png"
        p = run([FFMPEG, "-v", "error", "-y", "-i", str(path),
                 "-frames:v", "1", "-f", "image2", str(png)])
        if not png.exists():
            sys.exit(f"could not decode {path}\n{p.stderr}")
        with Image.open(png) as im:
            w, h = im.size

    p = run([FFMPEG, "-i", str(path)])
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.?\d*)", p.stderr)
    dur = (int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))) if m else 0.0
    return w, h, dur


def box_px(frac: tuple[float, float, float, float], w: int, h: int) -> tuple[int, int, int, int]:
    fx, fy, fw, fh = frac
    x, y = int(round(fx * w)), int(round(fy * h))
    bw, bh = int(round(fw * w)), int(round(fh * h))
    # clamp into frame, and keep even numbers so the crop filter is happy
    x, y = max(0, min(x, w - 2)), max(0, min(y, h - 2))
    bw, bh = max(2, min(bw, w - x)), max(2, min(bh, h - y))
    return x, y, bw - bw % 2, bh - bh % 2


def crop_filter(frac: float, w: int, h: int, pre: str = "") -> tuple[list[str], int, int]:
    """Remove the top `frac` of the frame.

    Simpler and more final than a mask: what is cut is not in the file at all.
    The cost is that the frame geometry changes -- the principal point moves and
    the aspect changes -- so a cropped clip is for showing, not for any analysis
    that reasons about the camera.
    """
    cut = int(round(frac * h))
    cut -= cut % 2
    nh = h - cut
    nh -= nh % 2
    head = f"{pre}," if pre else ""
    return ["-vf", f"{head}crop={w}:{nh}:0:{cut}"], nh, cut


def mask_filter(mode: str, x: int, y: int, bw: int, bh: int, pre: str = "") -> list[str]:
    head = f"{pre}," if pre else ""
    if mode == "fill":
        return ["-vf", f"{head}drawbox=x={x}:y={y}:w={bw}:h={bh}:color=black@1.0:t=fill"]
    if mode == "blur":
        inner = "boxblur=luma_radius=min(h\\,w)/8:luma_power=3:chroma_radius=min(cw\\,ch)/8:chroma_power=3"
    elif mode == "pixelate":
        inner = "pixelize=w=16:h=16:mode=avg"
    else:
        sys.exit(f"unknown mode {mode}")
    return ["-filter_complex",
            f"[0:v]{head}split[a][b];"
            f"[b]crop={bw}:{bh}:{x}:{y},{inner}[m];[a][m]overlay={x}:{y}"]


def preview(src: Path, frac, mode: str, n: int, out: Path, trim=None) -> None:
    w, h, dur = probe(src)
    pre = TONEMAP if is_hdr(src) else ""
    t0, t1 = (trim if trim else (0.0, dur))
    x, y, bw, bh = box_px(frac, w, h)
    if pre:
        print("  HDR source      : tonemapping HLG/BT.2020 -> BT.709")
    print(f"  displayed frame : {w} x {h}   duration {dur:.2f}s")
    print(f"  mask box        : x={x} y={y} w={bw} h={bh}   "
          f"(bottom edge at {(y + bh) / h:.0%} of frame height)")

    span = max(0.0, t1 - t0)
    times = [t0 + span * (i + 0.5) / n for i in range(n)] if span > 0 else [0.0]
    tiles = []
    with tempfile.TemporaryDirectory() as td:
        for i, t in enumerate(times):
            png = Path(td) / f"f{i}.png"
            # -ss before -i is a fast seek; accurate enough for a contact sheet
            cmd = [FFMPEG, "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(src)]
            if pre:
                cmd += ["-vf", pre]
            run(cmd + ["-frames:v", "1", "-f", "image2", str(png)])
            if not png.exists():
                continue
            im = Image.open(png).convert("RGB")
            d = ImageDraw.Draw(im)
            # the proposed mask, drawn semi-transparently so you can still see
            # whether the head is fully inside it
            ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
            ImageDraw.Draw(ov).rectangle([x, y, x + bw, y + bh], fill=(255, 0, 0, 110))
            im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")
            d = ImageDraw.Draw(im)
            d.rectangle([x, y, x + bw, y + bh], outline=(255, 0, 0), width=max(3, w // 250))
            tiles.append((im, f"t={t:.1f}s"))

    if not tiles:
        sys.exit("no frames could be extracted")

    cols = min(3, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    tw = 420
    th = int(round(tw * tiles[0][0].height / tiles[0][0].width))
    pad, bar = 6, 26
    sheet = Image.new("RGB", (cols * (tw + pad) + pad, rows * (th + bar + pad) + pad), (20, 20, 20))
    sd = ImageDraw.Draw(sheet)
    for i, (im, label) in enumerate(tiles):
        ox = pad + (i % cols) * (tw + pad)
        oy = pad + (i // cols) * (th + bar + pad)
        sheet.paste(im.resize((tw, th), Image.LANCZOS), (ox, oy))
        sd.text((ox + 4, oy + th + 6), label, fill=(255, 220, 0))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"  wrote {out}")
    print("  LOOK AT IT.  The head must be inside the red box in every tile, and")
    print("  the box must not reach the shoulders.  Adjust with --box x,y,w,h.")


def apply(src: Path, frac, mode: str, out: Path, crf: int, trim=None,
          crop_top: float = 0.0) -> None:
    w, h, _ = probe(src)
    pre = TONEMAP if is_hdr(src) else ""
    x, y, bw, bh = box_px(frac, w, h)
    out.parent.mkdir(parents=True, exist_ok=True)
    pre_in = ["-ss", f"{trim[0]:.3f}"] if trim else []
    post_in = ["-to", f"{trim[1] - trim[0]:.3f}"] if trim else []
    if mode == "crop":
        vf, nh, cut = crop_filter(crop_top, w, h, pre)
        print(f"  cropping {cut} px off the top: {w}x{h} -> {w}x{nh}")
    else:
        vf = mask_filter(mode, x, y, bw, bh, pre)
    cmd = ([FFMPEG, "-v", "error", "-y"] + pre_in + ["-i", str(src)] + post_in
           + vf
           + ["-an",                    # voice is identifying
              "-map_metadata", "-1",    # GPS, device model, creation time
              "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
              "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)])
    p = run(cmd)
    if p.returncode != 0 or not out.exists():
        sys.exit(f"ffmpeg failed:\n{p.stderr}")
    print(f"  wrote {out}  ({out.stat().st_size / 1e6:.1f} MB, mode={mode}, no audio, no metadata)")


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--preview", metavar="VIDEO")
    g.add_argument("--apply", metavar="VIDEO")
    ap.add_argument("--box", default=",".join(str(v) for v in DEFAULT_BOX),
                    help="x,y,w,h as fractions of the displayed frame")
    ap.add_argument("--mode", default="fill", choices=["fill", "blur", "pixelate", "crop"])
    ap.add_argument("--crop-top", type=float, default=0.0, metavar="FRAC",
                    help="with --mode crop: fraction of the frame height to remove "
                         "from the TOP, taking the head out of the picture entirely "
                         "rather than covering it")
    ap.add_argument("--frames", type=int, default=6, help="preview tiles")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--trim", default=None, metavar="START,END",
                    help="seconds; drops setup/teardown, where the head wanders")
    ap.add_argument("-o", "--out")
    a = ap.parse_args()

    frac = tuple(float(v) for v in a.box.split(","))
    if len(frac) != 4:
        sys.exit("--box needs four comma-separated fractions")
    trim = None
    if a.trim:
        trim = tuple(float(v) for v in a.trim.split(","))
        if len(trim) != 2 or trim[1] <= trim[0]:
            sys.exit("--trim needs START,END in seconds with END > START")

    if a.preview:
        src = Path(a.preview)
        out = Path(a.out) if a.out else ROOT / "results_full" / f"deid_preview_{src.stem}.png"
        print(f"preview {src}")
        preview(src, frac, a.mode, a.frames, out, trim)
    else:
        src = Path(a.apply)
        out = Path(a.out) if a.out else src.with_name(f"{src.stem}_deid.mp4")
        if out.resolve() == src.resolve():
            sys.exit("refusing to overwrite the original")
        print(f"apply {src}")
        apply(src, frac, a.mode, out, a.crf, trim, a.crop_top)


if __name__ == "__main__":
    main()
