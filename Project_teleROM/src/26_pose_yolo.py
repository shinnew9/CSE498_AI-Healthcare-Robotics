#!/usr/bin/env python
"""Re-run pose estimation under YOLOv8-Pose, the estimator the protocol actually names.

docs/TIER0-PILOT.md:397 specifies YOLOv8-Pose -- specifically YOLOv8n-Pose, because
Zenodo 18399031 (the paired front/side dataset) used it, so our numbers sit on the
same scale as theirs. src/09 and src/23 ran torchvision Keypoint R-CNN instead,
because ultralytics could not be installed at the time. It can now, so this script
closes that gap.

Note what that means: YOLOv8n is the SMALLEST model in its family, chosen for
comparability and not for accuracy. Keypoint R-CNN ResNet50-FPN is the heavier
network. So "the protocol's estimator" is not automatically "the better estimator",
and that is a result to report, not to hide. Pass --weights yolov8x-pose.pt to run
the largest one as well and separate the two questions.

Emits byte-compatible CSVs so every downstream script (10, 12, 17, 24, 25) runs
unchanged:

    rehab mode  -> <out-dir>/<video>-<cam>.csv   frame,det_score,leg_conf,<17 x x/y/conf>
    pilot mode  -> <out-dir>/<stem>_kpts.csv     frame,t_s,det_score,leg_conf,<17 x ...>

Usage
    python src/26_pose_yolo.py rehab --weights yolov8n-pose.pt --out-dir data/raw/REHAB24-6/keypoints_yolov8n
    python src/26_pose_yolo.py pilot data/raw/pilot_t0/video/LeftVertical.MOV --trim 7.5,24.5
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import re
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/raw/REHAB24-6"
VID = DATA / "extracted_video"
GT = ROOT / "results_full/rehab_knee_gt.csv"
CAMS = {"Camera17": "-Camera17-30fps.mp4",
        "Camera18": "-Camera18-30fps-transposed.mp4"}


def load_p9():
    """src/09 owns ffmpeg decoding, HDR tonemapping and the COCO name list."""
    spec = importlib.util.spec_from_file_location("p9", ROOT / "src/09_pose_pilot.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def size_of(path: Path) -> tuple[int, int]:
    p = subprocess.run(["ffmpeg", "-i", str(path)], capture_output=True, text=True)
    vid = re.search(r"Video:.*", p.stderr).group(0)
    m = re.search(r",\s(\d{3,5})x(\d{3,5})[\s,]", vid)
    return int(m.group(1)), int(m.group(2))


LEG = [11, 12, 13, 14, 15, 16]   # hips, knees, ankles -- same COCO indices as src/09


def pick(kconf: np.ndarray, bconf: np.ndarray) -> int:
    """Choose a detection by LEG keypoint confidence, not by box score.

    Same rule as src/09.pick, restated for ultralytics' layout. The reason is
    unchanged: a high-scoring torso-only box can outrank the full-body box that
    actually holds a knee, and the angle needs hip, knee and ankle.
    """
    ok = np.flatnonzero(bconf > 0.5)
    if len(ok) == 0:
        return int(np.argmax(bconf))
    return int(ok[int(np.argmax(kconf[ok][:, LEG].mean(axis=1)))])


class Pose:
    """YOLOv8-Pose wrapped to return one detection per frame, R-CNN-style."""

    def __init__(self, weights: str, device: str, imgsz: int):
        from ultralytics import YOLO
        self.m = YOLO(weights)
        self.device = device
        self.imgsz = imgsz

    def infer(self, imgs_rgb: list[np.ndarray]):
        """-> list of (det_score, kp[17,2] float, conf[17] float) or None per frame."""
        # ultralytics reads a numpy array as BGR; src/09.frames yields RGB.
        bgr = [im[:, :, ::-1] for im in imgs_rgb]
        res = self.m.predict(bgr, imgsz=self.imgsz, device=self.device,
                             verbose=False)
        out = []
        for r in res:
            if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
                out.append(None)
                continue
            bconf = r.boxes.conf.cpu().numpy()
            kxy = r.keypoints.xy.cpu().numpy()                 # (N, 17, 2)
            kc = r.keypoints.conf
            kconf = (kc.cpu().numpy() if kc is not None
                     else np.ones(kxy.shape[:2], dtype=float))
            j = pick(kconf, bconf)
            out.append((float(bconf[j]), kxy[j], kconf[j]))
        return out


def pick_device(arg):
    import torch
    if arg:
        return arg
    if not torch.cuda.is_available():
        return "cpu"
    # Four shared cards. Take the emptiest and leave the rest to other people.
    free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
    i = int(max(range(len(free)), key=lambda k: free[k]))
    print(f"picked cuda:{i} ({free[i] / 1e9:.1f} GB free of "
          f"{torch.cuda.device_count()} cards)")
    return str(i)


def row_for(det, n_t_s, frame, t_s, COCO_n=17):
    if det is None:
        return None
    score, kp, kconf = det
    row = [frame]
    if n_t_s:
        row.append(round(t_s, 4))
    row += [round(score, 4), round(float(kconf[LEG].mean()), 3)]
    for n in range(COCO_n):
        row += [round(float(kp[n, 0]), 1), round(float(kp[n, 1]), 1),
                round(float(kconf[n]), 3)]
    return row


def run_rehab(a, p9, pose):
    out_dir = Path(a.out_dir) if a.out_dir else DATA / "keypoints_yolo"
    out_dir.mkdir(parents=True, exist_ok=True)

    cols = ["frame", "det_score", "leg_conf"]
    for k in p9.COCO:
        cols += [f"{k}_x", f"{k}_y", f"{k}_conf"]

    reps = list(csv.DictReader(GT.open()))
    by_video = defaultdict(list)
    for r in reps:
        by_video[(r["exercise_id"], r["video_id"])].append(r)
    vids = sorted(by_video)
    if a.limit:
        vids = vids[:a.limit]

    t_start = time.time()
    for vi, (ex, vid) in enumerate(vids, 1):
        rs = by_video[(ex, vid)]
        for cam, suffix in CAMS.items():
            src = VID / f"Ex{ex}" / f"{vid}{suffix}"
            out = out_dir / f"{vid}-{cam}.csv"
            if not src.exists():
                print(f"  missing {src.name}", flush=True)
                continue
            if out.exists() and not a.force:
                print(f"  [{vi}/{len(vids)}] {out.name} exists, skipping", flush=True)
                continue

            want = set()
            for r in rs:
                want.update(range(int(r["first_frame"]), int(r["last_frame"]) + 1,
                                  a.stride))
            W, H = size_of(src)

            n = 0
            with out.open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(cols)
                batch, idxs = [], []

                def flush():
                    nonlocal n
                    if not batch:
                        return
                    for k, det in enumerate(pose.infer(batch)):
                        row = row_for(det, False, idxs[k], 0.0)
                        if row is not None:
                            w.writerow(row)
                            n += 1
                    batch.clear()
                    idxs.clear()

                for i, img in p9.frames(src, W, H, False, None):
                    if i not in want:
                        continue
                    batch.append(img.copy())
                    idxs.append(i)
                    if len(batch) >= a.batch:
                        flush()
                flush()
            print(f"  [{vi}/{len(vids)}] {out.name}: {n} frames of {len(want)} wanted "
                  f"({W}x{H})  {time.time() - t_start:.0f}s elapsed", flush=True)

    print(f"\nkeypoints in {out_dir}  ({time.time() - t_start:.0f}s total)")


def run_pilot(a, p9, pose):
    src = Path(a.clip)
    trim = tuple(float(v) for v in a.trim.split(",")) if a.trim else None
    W, H, fps, dur, hdr = p9.probe(src)
    t0 = trim[0] if trim else 0.0
    print(f"{src.name}  {W}x{H}  {fps:.2f} fps  {dur:.2f}s"
          f"{'  HDR->BT.709' if hdr else ''}")

    out_dir = Path(a.out_dir) if a.out_dir else ROOT / "data/raw/pilot_t0/keypoints_yolo"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{src.stem}_kpts.csv"

    cols = ["frame", "t_s", "det_score", "leg_conf"]
    for k in p9.COCO:
        cols += [f"{k}_x", f"{k}_y", f"{k}_conf"]

    n_found = n_total = 0
    t_start = time.time()
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        batch, idxs = [], []

        def flush():
            nonlocal n_found, n_total
            if not batch:
                return
            for k, det in enumerate(pose.infer(batch)):
                n_total += 1
                fi = idxs[k]
                row = row_for(det, True, fi, t0 + fi / fps)
                if row is None:
                    w.writerow([fi, round(t0 + fi / fps, 4), 0.0, ""] + [""] * 51)
                    continue
                w.writerow(row)
                n_found += 1
            batch.clear()
            idxs.clear()

        for i, img in p9.frames(src, W, H, hdr, trim):
            if a.max_frames and i >= a.max_frames:
                break
            if i % a.stride:
                continue
            batch.append(img.copy())
            idxs.append(i)
            if len(batch) >= a.batch:
                flush()
        flush()

    el = time.time() - t_start
    print(f"  wrote {out}  ({n_total} frames, person found in {n_found}, "
          f"{n_total / max(el, 1e-9):.1f} fps, {el:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["rehab", "pilot"])
    ap.add_argument("clip", nargs="?", default=None, help="pilot mode only")
    ap.add_argument("--weights", default="yolov8n-pose.pt",
                    help="yolov8n-pose.pt is what the protocol names; "
                         "yolov8x-pose.pt is the largest in the family")
    ap.add_argument("--imgsz", type=int, default=1280,
                    help="ultralytics defaults to 640, which shrinks a 1080x1920 "
                         "phone frame and costs the leg keypoints resolution")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--trim", default=None, metavar="START,END")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    p9 = load_p9()
    dev = pick_device(a.device)
    pose = Pose(a.weights, dev, a.imgsz)
    print(f"{a.weights} on device {dev}, imgsz {a.imgsz}, stride {a.stride}")

    if a.mode == "rehab":
        run_rehab(a, p9, pose)
    else:
        if not a.clip:
            raise SystemExit("pilot mode needs a clip path")
        run_pilot(a, p9, pose)


if __name__ == "__main__":
    main()
