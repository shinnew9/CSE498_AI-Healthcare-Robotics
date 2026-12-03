#!/usr/bin/env python
"""Third estimator: MediaPipe Pose Landmarker (BlazePose), in VIDEO mode.

Why this one, after YOLOv8x and Keypoint R-CNN both failed on the same frames.
Those two are general COCO keypoint detectors that see each frame on its own. On the
2026-11-29 `FrameIn_*Vertical` takes, which keep the leg in frame but crop the torso,
neither would commit to a hip: YOLO scored it in 1% of frames, R-CNN in 7%, and the
direction from knee to hip -- the only thing the knee angle actually uses -- swung by
tens or hundreds of degrees.

BlazePose differs in two ways that bear directly on that failure:

1. It was built for fitness video from a phone, where a limb is routinely half out of
   shot, rather than for whole-people-in-a-scene detection.
2. Run in VIDEO mode it carries a tracked pose from frame to frame instead of
   re-detecting from scratch, so a joint it has located once is not re-guessed every
   frame. A hip that is genuinely stationary should stay put.

Emits the same 17-column COCO layout as src/09 and src/26, so src/10, src/29 and
src/30 read it unchanged. MediaPipe's `visibility` is used as the confidence and is a
0-1 probability, so the floor is 0.5, as for YOLO.

    rom/bin/python src/31_pose_mediapipe.py data/raw/pilot_t1/video/FrameIn_RightVertical.MOV
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models/pose_landmarker_heavy.task"

# COCO name -> BlazePose landmark index. BlazePose has 33 landmarks; these are the
# seventeen the rest of the pipeline expects, in src/09's order.
COCO = ["nose", "eye_L", "eye_R", "ear_L", "ear_R", "shoulder_L", "shoulder_R",
        "elbow_L", "elbow_R", "wrist_L", "wrist_R", "hip_L", "hip_R",
        "knee_L", "knee_R", "ankle_L", "ankle_R"]
BP = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
LEG = [11, 12, 13, 14, 15, 16]      # indices into COCO, as in src/09


def load_p9():
    spec = importlib.util.spec_from_file_location("p9", ROOT / "src/09_pose_pilot.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--trim", default=None, metavar="START,END")
    ap.add_argument("--out-dir", default=str(ROOT / "data/raw/pilot_t1/keypoints_mediapipe"))
    ap.add_argument("--model", default=str(MODEL))
    a = ap.parse_args()

    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions

    src = Path(a.clip)
    p9 = load_p9()
    W, H, fps, dur, hdr = p9.probe(src)
    trim = tuple(float(v) for v in a.trim.split(",")) if a.trim else None
    print(f"{src.name}  {W}x{H}  {fps:.2f} fps  {dur:.2f}s" + ("  HDR->BT.709" if hdr else ""))

    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=a.model),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3,
        min_tracking_confidence=0.3,
        output_segmentation_masks=False,
    )

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{src.stem}_kpts.csv"

    cols = ["frame", "t_s", "det_score", "leg_conf"]
    for k in COCO:
        cols += [f"{k}_x", f"{k}_y", f"{k}_conf"]

    t0 = time.time()
    n = found = 0
    with vision.PoseLandmarker.create_from_options(opts) as pl, \
            out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for i, img in p9.frames(src, W, H, hdr, trim):
            if i % a.stride:
                continue
            t_s = (trim[0] if trim else 0.0) + i / fps
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                              data=np.ascontiguousarray(img))
            res = pl.detect_for_video(mp_img, int(round(t_s * 1000)))
            n += 1
            if not res.pose_landmarks:
                continue
            found += 1
            lm = res.pose_landmarks[0]
            vis = np.array([lm[j].visibility for j in BP], dtype=float)
            row = [i, round(t_s, 4), round(float(vis.mean()), 4),
                   round(float(vis[LEG].mean()), 3)]
            for j in BP:
                row += [round(lm[j].x * W, 1), round(lm[j].y * H, 1),
                        round(float(lm[j].visibility), 3)]
            w.writerow(row)
            if n % 100 == 0:
                print(f"  {n} frames  {n / (time.time() - t0):.1f} fps", flush=True)

    print(f"  wrote {out}  ({found} frames with a pose of {n} read, "
          f"{time.time() - t0:.0f}s)")


if __name__ == "__main__":
    sys.exit(main())
