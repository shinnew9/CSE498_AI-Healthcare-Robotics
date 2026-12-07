#!/usr/bin/env python
"""E2 for the app's own model: MediaPipe Pose over the REHAB24-6 knee repetitions.

src/23 ran Keypoint R-CNN, the comparison model. This runs the model the app actually ships, set up the way the app sets it up (index.html, createFromOptions):
pose_landmarker_full, VIDEO mode, one pose, all three confidences 0.2. Same frames as src/23 (every 2nd frame inside each repetition, 15 fps), same 17-column COCO
layout, so src/24 scores it unchanged:

    python src/42_rehab_pose_mediapipe.py
    python src/24_rehab_measure.py --kp-dir data/raw/REHAB24-6/keypoints_mediapipe \
        --min-kp 0.5 --out results_full/rehab_measure_mediapipe.csv

MediaPipe's visibility is a 0-1 probability, so the confidence floor is 0.5, as for YOLO in src/26 and for MediaPipe in src/31. Each camera's video is one VIDEO-mode stream, so the tracker carries across the gaps between repetitions the same way it would in a phone recording.
"""
from __future__ import annotations

import csv
import importlib.util
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/raw/REHAB24-6"
VID = DATA / "extracted_video"
KP = DATA / "keypoints_mediapipe"
GT = ROOT / "results_full/rehab_knee_gt.csv"
MODEL = ROOT / "app/vendor/pose_landmarker_full.task"
CAMS = {"Camera17": "-Camera17-30fps.mp4", "Camera18": "-Camera18-30fps-transposed.mp4"}
BP = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]   # COCO order, as src/31
LEG = [11, 12, 13, 14, 15, 16]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def main():
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    p9 = load("p9", "src/09_pose_pilot.py"); p23 = load("p23", "src/23_rehab_pose.py")
    stride = 2
    reps = list(csv.DictReader(GT.open()))
    by_video = defaultdict(list)
    for r in reps:
        by_video[(r["exercise_id"], r["video_id"])].append(r)
    KP.mkdir(parents=True, exist_ok=True)
    cols = ["frame", "det_score", "leg_conf"]
    for k in p9.COCO:
        cols += [f"{k}_x", f"{k}_y", f"{k}_conf"]
    vids = sorted(by_video)
    if len(sys.argv) == 3:   # optional shard: <k> <n>, to run several at once
        k, n_sh = int(sys.argv[1]), int(sys.argv[2]); vids = vids[k::n_sh]
    for vi, (ex, vid) in enumerate(vids, 1):
        for cam, suffix in CAMS.items():
            src = VID / f"Ex{ex}" / f"{vid}{suffix}"
            out = KP / f"{vid}-{cam}.csv"
            if not src.exists():
                print(f"  missing {src.name}"); continue
            if out.exists():
                print(f"  [{vi}/{len(vids)}] {out.name} exists, skipping"); continue
            want = set()
            for r in by_video[(ex, vid)]:
                want.update(range(int(r["first_frame"]), int(r["last_frame"]) + 1, stride))
            W, H = p23.size_of(src)
            opts = vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(MODEL)),
                running_mode=vision.RunningMode.VIDEO, num_poses=1,
                min_pose_detection_confidence=0.2, min_pose_presence_confidence=0.2,
                min_tracking_confidence=0.2)
            n = 0
            tmp = out.with_suffix(".part")
            with vision.PoseLandmarker.create_from_options(opts) as pl, tmp.open("w", newline="") as fh:
                w = csv.writer(fh); w.writerow(cols)
                for i, img in p9.frames(src, W, H, False, None):
                    if i not in want:
                        continue
                    res = pl.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                       data=np.ascontiguousarray(img)),
                                              int(round(i * 1000 / 30)))
                    if not res.pose_landmarks:
                        continue
                    lm = res.pose_landmarks[0]
                    vis = np.array([lm[j].visibility for j in BP], dtype=float)
                    row = [i, round(float(vis.mean()), 4), round(float(vis[LEG].mean()), 3)]
                    for j in BP:
                        row += [round(lm[j].x * W, 1), round(lm[j].y * H, 1), round(float(lm[j].visibility), 3)]
                    w.writerow(row); n += 1
            tmp.rename(out)
            print(f"  [{vi}/{len(vids)}] {out.name}: {n} frames of {len(want)} wanted ({W}x{H})", flush=True)
    print(f"\nkeypoints in {KP}")


if __name__ == "__main__":
    main()
