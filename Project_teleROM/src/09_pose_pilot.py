#!/usr/bin/env python3
"""
Pose estimation on the pilot clips -> <clip>_kpts.csv (17 COCO keypoints per frame).

Estimator: torchvision Keypoint R-CNN (ResNet50-FPN), COCO-pretrained.

Not the protocol's first choice. docs/TIER0-PILOT.md names YOLOv8-Pose so the pilot's
numbers sit on the same scale as Zenodo 18399031. ultralytics is not installed here and
pip install is blocked in this environment, while torch and torchvision already are, so
this is what can actually be run today. Both emit the same 17 COCO keypoints, so the
angle code does not care; only cross-dataset comparability does. Re-run under YOLOv8
before quoting any number against that dataset.

Runs on the ORIGINAL clip, not the de-identified copy: masking removes the nose, eye and
ear keypoints that person detectors lean on to find and scale a body. The knee angle does
not use them, the detector does.

Frames come from ffmpeg over a pipe (there is no cv2 here), tonemapped if the source is
HLG/BT.2020, which the iPhone clips are.

Usage
  python3 src/09_pose_pilot.py data/raw/pilot_t0/video/LeftVertical.MOV --trim 7.5,24.5
  python3 src/09_pose_pilot.py <clip> --max-frames 20        # smoke test
"""
from __future__ import annotations
import argparse, csv, re, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch
from torchvision.models.detection import (keypointrcnn_resnet50_fpn,
                                          KeypointRCNN_ResNet50_FPN_Weights)

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "pilot_t0" / "keypoints"

COCO = ["nose", "eye_L", "eye_R", "ear_L", "ear_R", "shoulder_L", "shoulder_R",
        "elbow_L", "elbow_R", "wrist_L", "wrist_R", "hip_L", "hip_R",
        "knee_L", "knee_R", "ankle_L", "ankle_R"]
LEG = [11, 12, 13, 14, 15, 16]   # hips, knees, ankles


def pick(r) -> int:
    """Choose a detection by LEG keypoint confidence, not by detection score.

    Keypoint R-CNN routinely returns two boxes for one seated person: a
    high-scoring torso-only box that stops at the seat, and a slightly
    lower-scoring full-body box. Taking argmax(scores) takes the torso one,
    whose knee and ankle keypoints are then placed by a flat heatmap and land
    near the image corner -- an impossible knee at y = 35 px in a 1920 px frame.

    Observed at t = 10 s of LeftVertical: #0 score 0.980, box height 755,
    mean leg confidence 0.28; #1 score 0.949, box height 1164, mean leg
    confidence 5.96. #1 is the one that holds a knee.

    The angle needs hip, knee and ankle, so rank on exactly that and use the
    detection score only to discard junk.
    """
    sc = r["scores"]
    ok = (sc > 0.5).nonzero().flatten()
    if len(ok) == 0:
        return int(torch.argmax(sc))
    legs = r["keypoints_scores"][ok][:, LEG].mean(dim=1)
    return int(ok[int(torch.argmax(legs))])

TONEMAP = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
           "tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv")


def probe(path: Path) -> tuple[int, int, float, float]:
    """Displayed w, h, fps, duration. One decoded frame gives the upright size."""
    import tempfile
    from PIL import Image
    with tempfile.TemporaryDirectory() as td:
        png = Path(td) / "p.png"
        subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(path),
                        "-frames:v", "1", "-f", "image2", str(png)], capture_output=True)
        if not png.exists():
            sys.exit(f"cannot decode {path}")
        w, h = Image.open(png).size
    p = subprocess.run([FFMPEG, "-i", str(path)], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.?\d*)", p.stderr)
    dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0.0
    m = re.search(r"([\d.]+)\s*fps", p.stderr)
    fps = float(m.group(1)) if m else 30.0
    hdr = bool(re.search(r"bt2020|arib-std-b67|smpte2084", p.stderr, re.I))
    return w, h, fps, dur, hdr


def frames(path: Path, w: int, h: int, hdr: bool, trim):
    """Yield (index, HxWx3 uint8) straight off an ffmpeg pipe."""
    cmd = [FFMPEG, "-v", "error"]
    if trim:
        cmd += ["-ss", f"{trim[0]:.3f}"]
    cmd += ["-i", str(path)]
    if trim:
        cmd += ["-to", f"{trim[1] - trim[0]:.3f}"]
    if hdr:
        cmd += ["-vf", TONEMAP]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    nbytes = w * h * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            bufsize=nbytes * 2)
    i = 0
    try:
        while True:
            buf = proc.stdout.read(nbytes)
            if len(buf) < nbytes:
                break
            yield i, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            i += 1
    finally:
        proc.stdout.close()
        proc.wait()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--trim", default=None, metavar="START,END")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--stride", type=int, default=2,
                    help="keep every Nth frame; reps last ~2 s so 15 fps is ample")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--min-size", type=int, default=0,
                    help="torchvision resizes so the short side is min_size and the long "
                         "side is at most max_size. The defaults (800/1333) shrink a "
                         "1080x1920 phone frame to 750x1333, which costs the leg "
                         "keypoints resolution they need. Pass 1080 with --max-size 1920 "
                         "to run native.")
    ap.add_argument("--max-size", type=int, default=0)
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args()

    src = Path(a.clip)
    trim = tuple(float(v) for v in a.trim.split(",")) if a.trim else None
    w, h, fps, dur, hdr = probe(src)
    t0 = trim[0] if trim else 0.0
    print(f"{src.name}  {w}x{h}  {fps:.2f} fps  {dur:.2f}s"
          f"{'  HDR->BT.709' if hdr else ''}{f'  trim {trim[0]}-{trim[1]}s' if trim else ''}")

    # This GPU is shared; it is usually full. Try it, fall back without drama.
    dev = a.device
    if dev == "auto":
        dev = "cpu"
        if torch.cuda.is_available():
            # This box has four GPUs and they are shared. Looking only at cuda:0
            # finds it full and falls back to CPU at 0.3 fps while another card
            # sits idle, so check them all and take the emptiest.
            best, best_free = None, 0.0
            for i in range(torch.cuda.device_count()):
                try:
                    free, _ = torch.cuda.mem_get_info(i)
                except Exception:
                    continue
                if free > best_free:
                    best, best_free = i, free
            if best is not None and best_free > 3e9:
                dev = f"cuda:{best}"
                print(f"  cuda:{best} has {best_free/1e9:.2f} GB free")
            else:
                print(f"  no gpu with 3 GB free (best {best_free/1e9:.2f} GB) -- using cpu")
    weights = KeypointRCNN_ResNet50_FPN_Weights.COCO_V1
    kw = {}
    if a.min_size:
        kw["min_size"] = a.min_size
    if a.max_size:
        kw["max_size"] = a.max_size
    model = keypointrcnn_resnet50_fpn(weights=weights, **kw).eval().to(dev)
    if kw:
        print(f"  inference size: min {kw.get('min_size','-')} max {kw.get('max_size','-')}")
    print(f"  Keypoint R-CNN on {dev}, stride {a.stride} "
          f"(effective {fps/a.stride:.1f} fps)")

    out = Path(a.out) if a.out else OUT / f"{src.stem}_kpts.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    cols = ["frame", "t_s", "det_score", "leg_conf"]
    for k in COCO:
        cols += [f"{k}_x", f"{k}_y", f"{k}_conf"]

    n_found = n_total = 0
    start = time.time()
    with out.open("w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(cols)
        batch, idxs = [], []

        def flush():
            nonlocal n_found, n_total
            if not batch:
                return
            nonlocal dev
            try:
                with torch.inference_mode():
                    res = model([t.to(dev) for t in batch])
            except torch.OutOfMemoryError:
                print("  cuda OOM -- falling back to cpu", flush=True)
                torch.cuda.empty_cache()
                model.to("cpu"); dev = "cpu"
                with torch.inference_mode():
                    res = model([t.to(dev) for t in batch])
            for j, r in enumerate(res):
                n_total += 1
                fi = idxs[j]
                row = [fi, round(t0 + fi / fps, 4)]
                if len(r["scores"]) == 0:
                    wr.writerow(row + [0.0, ""] + [""] * (3 * 17))
                    continue
                b = pick(r)
                kp = r["keypoints"][b].cpu().numpy()        # 17 x 3 (x, y, visible)
                sc = r["keypoints_scores"][b].cpu().numpy() # 17
                row += [round(float(r["scores"][b]), 4),
                        round(float(sc[LEG].mean()), 3)]
                for k in range(17):
                    row += [round(float(kp[k, 0]), 2), round(float(kp[k, 1]), 2),
                            round(float(sc[k]), 3)]
                wr.writerow(row)
                n_found += 1
            batch.clear(); idxs.clear()

        for i, img in frames(src, w, h, hdr, trim):
            if a.max_frames and i >= a.max_frames:
                break
            if i % a.stride:
                continue
            batch.append(torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 255.0)
            idxs.append(i)
            if len(batch) >= a.batch:
                flush()
                if n_total % 100 == 0:
                    el = time.time() - start
                    print(f"  {n_total} frames  {n_total/el:.1f} fps", flush=True)
        flush()

    el = time.time() - start
    print(f"  wrote {out}  ({n_total} frames, person found in {n_found}, "
          f"{n_total/max(el,1e-9):.1f} fps, {el:.0f}s)")


if __name__ == "__main__":
    main()
