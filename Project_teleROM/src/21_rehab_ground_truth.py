#!/usr/bin/env python
"""Per-repetition knee ground truth for REHAB24-6, from the OptiTrack skeleton.

This is the first reference in the project that is an *instrument* rather than
another pose estimate. Every number the gate and the VLM are scored against on
real video comes from here.

Only the two knee exercises are used: Ex5 (leg lunge) and Ex6 (squats). The
other four are arm, hip or push-up movements in which the knee barely bends,
and §4.1 of the report is about what happens when a small arc is mistaken for
the clinical range.

    python src/21_rehab_ground_truth.py
    -> results_full/rehab_knee_gt.csv

Skeleton (joints_names.txt): 16 LeftUpLeg, 17 LeftLeg, 18 LeftFoot and
21 RightUpLeg, 22 RightLeg, 23 RightFoot, so the knee angle is taken at index
17 and 22 with the hip and ankle as the two arms. Positions are in metres
despite the dataset page saying centimetres; the 4th column of each row is a
validity flag and is 1.0 throughout.

The .npy frame index and Segmentation.csv frame numbers are both the 30 fps
video timeline, so repetition boundaries index the array directly.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/raw/REHAB24-6"
JOINTS = DATA / "extracted_3d"
OUT = ROOT / "results_full/rehab_knee_gt.csv"

KNEE_EX = {"5": "leg lunge", "6": "squats"}
CHAIN = {"L": (16, 17, 18), "R": (21, 22, 23)}


def flexion(P: np.ndarray, hip: int, knee: int, ankle: int) -> np.ndarray:
    """0° is a straight leg, larger is more bent."""
    u = P[:, hip] - P[:, knee]
    v = P[:, ankle] - P[:, knee]
    c = (u * v).sum(-1) / np.maximum(
        np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-9)
    return 180 - np.degrees(np.arccos(np.clip(c, -1, 1)))


def rom(t: np.ndarray) -> float:
    """5th-95th percentile span, the same definition used everywhere else in
    this project, so REHAB24-6 numbers are comparable to UI-PRMD ones."""
    return float(np.percentile(t, 95) - np.percentile(t, 5))


def main():
    rows = list(csv.DictReader((DATA / "Segmentation.csv").open(), delimiter=";"))
    reps = [r for r in rows if r["exercise_id"] in KNEE_EX]
    print(f"{len(reps)} knee repetitions "
          f"({len(set(r['person_id'] for r in reps))} subjects, "
          f"{len(set(r['video_id'] for r in reps))} videos)")

    cache: dict[str, np.ndarray] = {}
    out, skipped = [], []
    for r in reps:
        ex, vid = r["exercise_id"], r["video_id"]
        key = f"Ex{ex}/{vid}"
        if key not in cache:
            f = JOINTS / f"Ex{ex}" / f"{vid}-30fps.npy"
            if not f.exists():
                skipped.append((key, "no joint file"))
                cache[key] = None
            else:
                cache[key] = np.load(f)[..., :3]
        P = cache[key]
        if P is None:
            continue

        s, e = int(r["first_frame"]), int(r["last_frame"])
        if e >= len(P):
            skipped.append((f"{key} rep{r['repetition_number']}",
                            f"frames {s}-{e} past end {len(P)}"))
            continue
        seg = P[s:e + 1]

        rec = {
            "video_id": vid, "rep": int(r["repetition_number"]),
            "exercise_id": ex, "exercise": KNEE_EX[ex],
            "person_id": int(r["person_id"]),
            "first_frame": s, "last_frame": e, "n_frames": e - s + 1,
            # cam18 is orthogonal to cam17, so one label fixes both views
            "cam17_orientation": r["cam17_orientation"],
            "cam18_orientation": {"front": "side", "half-profile": "half-profile",
                                  "profile": "front"}[r["cam17_orientation"]],
            "correctness": int(r["correctness"]),
            "mocap_erroneous": int(r["mocap_erroneous"]),
            "subtype": r["exercise_subtype"],
            "lights_on": int(r["lights_on"]),
            "extra_person_cam17": int(r["extra_person_in_cam17"]),
            "extra_person_cam18": int(r["extra_person_in_cam18"]),
        }
        for side, (h, k, a) in CHAIN.items():
            t = flexion(seg, h, k, a)
            rec[f"arc_{side}"] = round(rom(t), 2)
            rec[f"min_{side}"] = round(float(t.min()), 2)
            rec[f"max_{side}"] = round(float(t.max()), 2)

        # Which leg the measurement should be taken from. The lunge names it;
        # in a squat both knees bend together, so the busier one is used and
        # the other is kept in the row for anyone who wants to check.
        if ex == "5" and r["exercise_subtype"]:
            rec["target_leg"] = "L" if "left" in r["exercise_subtype"] else "R"
        else:
            rec["target_leg"] = "L" if rec["arc_L"] >= rec["arc_R"] else "R"
        rec["arc_true"] = rec[f"arc_{rec['target_leg']}"]
        out.append(rec)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"wrote {OUT}  ({len(out)} rows)")
    if skipped:
        print(f"skipped {len(skipped)}:")
        for k, why in skipped[:10]:
            print(f"   {k}: {why}")

    arcs = np.array([r["arc_true"] for r in out])
    print(f"\nknee arc, all reps: median {np.median(arcs):.1f}°  "
          f"p5 {np.percentile(arcs, 5):.1f}°  p95 {np.percentile(arcs, 95):.1f}°  "
          f"max {arcs.max():.1f}°")
    print(f"{'exercise':12s} {'n':>5s} {'median arc':>11s} {'range':>16s}")
    for ex, name in KNEE_EX.items():
        a = np.array([r["arc_true"] for r in out if r["exercise_id"] == ex])
        print(f"{name:12s} {len(a):5d} {np.median(a):10.1f}° "
              f"{a.min():7.1f}-{a.max():.1f}°")
    print(f"\n{'orientation (cam17)':24s} {'n':>5s}")
    import collections
    for o, n in collections.Counter(r["cam17_orientation"] for r in out).items():
        print(f"{o:24s} {n:5d}")
    print(f"\nreps whose arc is at least 90°: "
          f"{(arcs >= 90).sum()} of {len(arcs)} "
          f"({100 * (arcs >= 90).mean():.0f}%) — the clinical range")


if __name__ == "__main__":
    main()
