#!/usr/bin/env python
"""Can any estimator put the hip where the hip is, on a clip framed tight on the leg?

The 2026-11-29 `FrameIn_*Vertical` takes keep the exercised leg in frame but cut the
torso. On those, YOLOv8x places the hip keypoint roughly halfway down the thigh and
scores it near 0.2, while the knee and ankle score 0.93. The knee angle is built from
hip, knee and ankle, so the whole angle inherits that error.

This scores every keypoint directory under data/raw/pilot_t1/ on the same clips and
asks three questions that need no ground truth:

1. IS THE LEG A POSSIBLE SHAPE? thigh and shank are close in length on a person, so
   shank/thigh far from 1 means the hip is not where a hip is. (It can also mean the
   limb points at the camera; on these clips the keypoints drawn on a frame show it is
   the hip.)
2. DOES THE HIP HOLD STILL? The subject is seated. The hip should be the most
   stationary point in the picture — more stationary than the knee. If it travels
   further than the knee does, it is being re-guessed every frame.
3. DOES THE THIGH HOLD ITS DIRECTION? The knee angle uses only the DIRECTION from knee
   to hip, never the distance. A hip too close to the knee costs nothing by itself; a
   direction that swings by tens of degrees goes straight into the measured angle.

Question 3 is the one that decides whether a clip can be measured, and it is the one
that looking at a single frame cannot answer.

    rom/bin/python src/30_hip_compare.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "data/raw/pilot_t1"

# keypoint dir -> (label, gate, report)
#   gate   = the floor that decides which frames the geometry is measured over
#   report = the floor behind the "hip scored" column, i.e. what share of the clip
#            that estimator claims to be sure about
# They are the same number for everything except MediaPipe. Its `visibility` means
# "this joint is not occluded", not "I know where this joint is": on a seated side
# view the exercised leg is the far one, so it scores near zero exactly when it is
# the leg being measured. Gating on it selects the still leg and inverts the answer
# (see the note in src/29). So MediaPipe is gated at 0 and only REPORTED at 0.5.
DIRS = [
    ("keypoints_yolov8x", "YOLOv8x @1280", 0.5, 0.5),
    ("keypoints_yolo_hires", "YOLOv8x @1920", 0.5, 0.5),
    ("keypoints_rcnn", "Keypoint R-CNN", 2.0, 2.0),
    ("keypoints_mediapipe", "MediaPipe VIDEO", 0.0, 0.5),
]
CLIPS = ["FrameIn_RightVertical", "FrameIn_LeftVertical",
         "FrameOut_RightVertical", "FrameOut_LeftVertical"]


def seated(kx, ky, thigh):
    """The longest run of near-stationary knee, as src/29's seated_window.

    Every clip opens and closes with walking to and from the chair. Those frames
    swamp every figure in this table: a knee carried across the room travels
    further than any hip, which is the opposite of what the table is asking.
    This used to be handled by accident -- the confidence gate happened to drop
    the walking frames -- so it had to become explicit when that gate went.
    """
    n = len(kx)
    cx, cy = np.nanmedian(kx), np.nanmedian(ky)
    near = np.hypot(kx - cx, ky - cy) < 0.60 * thigh
    best, i = (0, 0, 0), 0
    while i < n:
        if not near[i]:
            i += 1
            continue
        j, gap = i, 0
        while j + 1 < n and gap < 10:
            j += 1
            gap = 0 if near[j] else gap + 1
        j -= gap
        if j - i > best[0]:
            best = (j - i, i, j)
        i = j + 1
    if best[0] < 30:
        return np.ones(n, bool)
    m = np.zeros(n, bool)
    m[best[1]:best[2] + 1] = True
    return m


def cols(rows):
    def c(n):
        return np.array([float(r[n] or "nan") for r in rows])
    return c


def score(path: Path, gate: float, report: float):
    rows = list(csv.DictReader(path.open()))
    if len(rows) < 50:
        return None
    c = cols(rows)

    # travel of each joint, 5th-95th percentile box diagonal
    def travel(x, y):
        return float(np.hypot(np.nanpercentile(x, 95) - np.nanpercentile(x, 5),
                              np.nanpercentile(y, 95) - np.nanpercentile(y, 5)))

    out = None
    for s in ("L", "R"):
        thigh = float(np.nanmedian(np.hypot(c(f"hip_{s}_x") - c(f"knee_{s}_x"),
                                            c(f"hip_{s}_y") - c(f"knee_{s}_y"))))
        ok = ((c(f"knee_{s}_conf") > gate) & (c(f"ankle_{s}_conf") > gate)
              & seated(c(f"knee_{s}_x"), c(f"knee_{s}_y"), thigh))
        if ok.sum() < 50:
            continue
        # The hip's own score decides which frames may speak about the hip. Mixing in
        # the frames where the model says it does not know makes every estimator look
        # equally bad and hides the thing being compared.
        hok = ok & (c(f"hip_{s}_conf") > gate)
        use = hok if hok.sum() >= 30 else ok
        hip_share = 100.0 * (ok & (c(f"hip_{s}_conf") > report)).sum() / max(ok.sum(), 1)
        kx, ky = c(f"knee_{s}_x")[use], c(f"knee_{s}_y")[use]
        hx, hy = c(f"hip_{s}_x")[use], c(f"hip_{s}_y")[use]
        ax, ay = c(f"ankle_{s}_x")[use], c(f"ankle_{s}_y")[use]
        th = np.hypot(hx - kx, hy - ky)
        sh = np.hypot(ax - kx, ay - ky)
        ratio = float(np.nanmedian(sh) / np.nanmedian(th))
        knee_tr, hip_tr = travel(kx, ky), travel(hx, hy)
        d = np.degrees(np.unwrap(np.arctan2(hy - ky, hx - kx)))
        dir_spread = float(np.nanpercentile(d, 95) - np.nanpercentile(d, 5))
        # Report the leg that was EXERCISED, which is the one whose ankle travels.
        # Ranking by how many confident frames a leg has picks the still leg
        # whenever the worked one is the far leg, and ties outright once the gate
        # is 0, so the ankle is what decides.
        cand = (travel(ax, ay), s, ratio, knee_tr, hip_tr, dir_spread, hip_share)
        if out is None or cand[0] > out[0]:
            out = cand
    return out


def main():
    print("A possible leg has shank/thigh near 1.0.")
    print("A seated hip should travel LESS than the knee does.")
    print("The thigh direction is what the knee angle actually uses.\n")
    header = (f"{'clip':<24}{'estimator':<16}{'leg':>4}{'shank/thigh':>12}"
              f"{'knee moves':>12}{'hip moves':>11}{'thigh dir':>11}{'hip scored':>12}")
    print(header)
    print("-" * len(header))
    any_rows = False
    for clip in CLIPS:
        shown = False
        for d, label, gate, report in DIRS:
            p = BASE / d / f"{clip}_kpts.csv"
            if not p.exists():
                continue
            r = score(p, gate, report)
            if r is None:
                continue
            any_rows = True
            _, s, ratio, knee_tr, hip_tr, dsp, hshare = r
            flag = "  <-- hip wanders more than the knee" if hip_tr > knee_tr else ""
            print(f"{(clip if not shown else ''):<24}{label:<16}{s:>4}{ratio:12.2f}"
                  f"{knee_tr:9.0f} px{hip_tr:8.0f} px{dsp:10.1f}°{hshare:11.0f}%{flag}")
            shown = True
        if shown:
            print()
    if not any_rows:
        raise SystemExit("no keypoint files found yet — has the pose run finished?")
    print("Reading the table: a clip is measurable when the thigh direction holds still.")
    print("The leg shown is the one whose ankle travelled furthest, i.e. the exercised one.")
    print("The last column is what share of the clip that estimator claims to be sure of.")
    print("For MediaPipe that column is reported but NOT used to choose frames -- its")
    print("`visibility` falls to near zero on the far leg while the position stays right,")
    print("so gating on it would measure the still leg instead. See src/29's note.")


if __name__ == "__main__":
    sys.exit(main())
