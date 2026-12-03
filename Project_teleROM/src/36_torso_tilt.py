"""Where the app's upper-body check comes from.

Reads the landmarks that the app itself saw on each pilot recording
(data/derived/pilot_t1_app_landmarks/, written by src/35_app_landmark_dump.py)
and prints, per recording, how far the line from hip to shoulder leans from
upright: 0 degrees with the shoulder straight above the hip, 90 with the two
level.

In a close-up the upper body is cut off, the tracker draws the shoulder beside
the hip, and the lean is large. Filmed from further back it is small. The app's
threshold, TORSO_TILT = 60 in app/index.html, sits in the gap between the two.

    rom/bin/python src/36_torso_tilt.py
"""
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DUMP = os.path.join(HERE, "..", "data", "derived", "pilot_t1_app_landmarks")
SHOULDER_HIP = {"L": (11, 23), "R": (12, 24)}

print(f"{'recording':26s} leg | lean from upright, degrees: p25  median  p75 | frames past 60 | what the app said before the check")
for path in sorted(glob.glob(os.path.join(DUMP, "*.json"))):
    d = json.load(open(path))
    raw, side = d["raw"], d["r"].get("side", "L")
    lm = np.array([f["lm"] for f in raw])
    W, H = raw[0]["W"], raw[0]["H"]
    sh, hip = SHOULDER_HIP[side]
    v = (lm[:, sh, :2] - lm[:, hip, :2]) * [W, H]
    lean = np.degrees(np.arctan2(np.abs(v[:, 0]), -v[:, 1]))
    q = np.percentile(lean, [25, 50, 75])
    print(f"{d['tag']:26s} {side}   | {q[0]:28.0f} {q[1]:7.0f} {q[2]:4.0f} | {100 * (lean > 60).mean():13.0f}% | {d['hero'][:44]}")
