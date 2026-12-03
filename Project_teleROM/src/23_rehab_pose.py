#!/usr/bin/env python
"""Run the pose estimator over the REHAB24-6 knee repetitions.

This is the measurement the project is asking you to trust: 2D keypoints from
ordinary video, with no calibration and no markers, on the same recordings for
which OptiTrack gives a true answer.

    python src/23_rehab_pose.py                  # all 36 videos, stride 2
    python src/23_rehab_pose.py --stride 3 --limit 2

    -> data/raw/REHAB24-6/keypoints/<video>-<cam>.csv   one row per sampled frame

Reuses src/09_pose_pilot.py: the same model, the same leg-confidence detection
choice. Picking a detection by score instead of by leg-keypoint confidence put
a knee at y = 35 px in a 1920 px frame on the pilot, so the same guard applies
here, where other people walk through the background of several recordings.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import subprocess
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/raw/REHAB24-6"
VID = DATA / "extracted_video"
KP = DATA / "keypoints"
GT = ROOT / "results_full/rehab_knee_gt.csv"
CAMS = {"Camera17": "-Camera17-30fps.mp4",
        "Camera18": "-Camera18-30fps-transposed.mp4"}


def load_p9():
    spec = importlib.util.spec_from_file_location("p9", ROOT / "src/09_pose_pilot.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def size_of(path: Path) -> tuple[int, int]:
    p = subprocess.run(["ffmpeg", "-i", str(path)], capture_output=True, text=True)
    vid = re.search(r"Video:.*", p.stderr).group(0)
    m = re.search(r",\s(\d{3,5})x(\d{3,5})[\s,]", vid)
    return int(m.group(1)), int(m.group(2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=2,
                    help="sample every Nth frame within a repetition (default 2 = 15 fps)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    import torch
    p9 = load_p9()

    if a.device is None:
        free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
        a.device = f"cuda:{int(max(range(len(free)), key=lambda i: free[i]))}"
        print(f"picked {a.device} ({max(free)/1e9:.1f} GB free)")
    dev = torch.device(a.device)

    from torchvision.models.detection import (keypointrcnn_resnet50_fpn,
                                              KeypointRCNN_ResNet50_FPN_Weights)
    weights = KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
    model = keypointrcnn_resnet50_fpn(weights=weights).eval().to(dev)
    print("pose model loaded")

    reps = list(csv.DictReader(GT.open()))
    by_video = defaultdict(list)
    for r in reps:
        by_video[(r["exercise_id"], r["video_id"])].append(r)
    vids = sorted(by_video)
    if a.limit:
        vids = vids[:a.limit]

    KP.mkdir(parents=True, exist_ok=True)
    cols = ["frame", "det_score", "leg_conf"]
    for k in p9.COCO:
        cols += [f"{k}_x", f"{k}_y", f"{k}_conf"]

    for vi, (ex, vid) in enumerate(vids, 1):
        rs = by_video[(ex, vid)]
        for cam, suffix in CAMS.items():
            src = VID / f"Ex{ex}" / f"{vid}{suffix}"
            out = KP / f"{vid}-{cam}.csv"
            if not src.exists():
                print(f"  missing {src.name}")
                continue
            if out.exists():
                print(f"  [{vi}/{len(vids)}] {out.name} exists, skipping")
                continue

            want = set()
            for r in rs:
                want.update(range(int(r["first_frame"]), int(r["last_frame"]) + 1,
                                  a.stride))
            W, H = size_of(src)

            rows = []
            with out.open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(cols)
                for i, img in p9.frames(src, W, H, False, None):
                    if i not in want:
                        continue
                    t = torch.from_numpy(img.copy()).permute(2, 0, 1).float().div(255).to(dev)
                    with torch.no_grad():
                        res = model([t])[0]
                    if len(res["scores"]) == 0:
                        continue
                    j = p9.pick(res)
                    kp = res["keypoints"][j].cpu().numpy()
                    ks = res["keypoints_scores"][j].cpu().numpy()
                    row = [i, round(float(res["scores"][j]), 4),
                           round(float(ks[p9.LEG].mean()), 3)]
                    for n in range(17):
                        row += [round(float(kp[n, 0]), 1), round(float(kp[n, 1]), 1),
                                round(float(ks[n]), 3)]
                    w.writerow(row)
                    rows.append(i)
            print(f"  [{vi}/{len(vids)}] {out.name}: {len(rows)} frames "
                  f"of {len(want)} wanted  ({W}x{H})", flush=True)

    print(f"\nkeypoints in {KP}")


if __name__ == "__main__":
    main()
