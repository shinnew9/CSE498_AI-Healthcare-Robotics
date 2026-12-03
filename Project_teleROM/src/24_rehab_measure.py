#!/usr/bin/env python
"""Measure knee ROM from REHAB24-6 video, score it against OptiTrack, run the gate.

This is the first time in the project that a 2D measurement is compared with an
instrument rather than with another projection of the same skeleton. Everything
in §4.1-4.3 of the report rests on a virtual camera; this rests on two real
ones.

    python src/24_rehab_measure.py
    -> results_full/rehab_measure.csv

For each repetition and each camera:
  arc_2d     knee flexion ROM measured from the keypoints, 5th-95th span
  arc_true   the same quantity from the OptiTrack skeleton (src/21)
  abs_err    |arc_2d - arc_true|
  gate_*     what src/gate.py's framing checks say about this view

The framing checks could not fire on UI-PRMD or IntelliRehabDS, because a
projected 3D skeleton never leaves the frame and never loses a leg. On real
video they can, which is what makes this the first honest test of them beyond
the four pilot clips.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import subprocess
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/raw/REHAB24-6"
KP = DATA / "keypoints"
VID = DATA / "extracted_video"
GT = ROOT / "results_full/rehab_knee_gt.csv"
CLIPS = ROOT / "results_full/rehab_clips.jsonl"
OUT = ROOT / "results_full/rehab_measure.csv"

CAMS = {"Camera17": "-Camera17-30fps.mp4",
        "Camera18": "-Camera18-30fps-transposed.mp4"}
# COCO indices as written by src/23
IDX = {"hip_L": 11, "hip_R": 12, "knee_L": 13, "knee_R": 14,
       "ankle_L": 15, "ankle_R": 16}


def load_gate():
    spec = importlib.util.spec_from_file_location("gate", ROOT / "src/gate.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def size_of(path: Path) -> tuple[int, int]:
    p = subprocess.run(["ffmpeg", "-i", str(path)], capture_output=True, text=True)
    vid = re.search(r"Video:.*", p.stderr).group(0)
    m = re.search(r",\s(\d{3,5})x(\d{3,5})[\s,]", vid)
    return int(m.group(1)), int(m.group(2))


def flexion(pos: np.ndarray) -> np.ndarray:
    """pos is (frames, 3, 2) for hip/knee/ankle. 0 = straight."""
    u = pos[:, 0] - pos[:, 1]
    v = pos[:, 2] - pos[:, 1]
    c = (u * v).sum(-1) / np.maximum(
        np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-9)
    return 180 - np.degrees(np.arccos(np.clip(c, -1, 1)))


def rom(t: np.ndarray) -> float:
    return float(np.percentile(t, 95) - np.percentile(t, 5))


def chain(rows, side: str):
    """(frames,3,2) positions and (frames,3) confidences for one leg."""
    pos = np.array([[[float(r[f"{j}_{side}_x"]), float(r[f"{j}_{side}_y"])]
                     for j in ("hip", "knee", "ankle")] for r in rows])
    conf = np.array([[float(r[f"{j}_{side}_conf"])
                      for j in ("hip", "knee", "ankle")] for r in rows])
    return pos, conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-frames", type=int, default=8,
                    help="a repetition with fewer sampled frames is dropped")
    ap.add_argument("--kp-dir", default=None,
                    help="keypoint CSVs to measure (default: the src/23 output)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-kp", type=float, default=None,
                    help="confidence floor for the gate. Keypoint R-CNN emits logits "
                         "(gate.MIN_KP = 2.0); YOLOv8-Pose emits probabilities "
                         "(gate.MIN_KP_PROB = 0.5). Wrong scale = every clip refused.")
    a = ap.parse_args()
    kp_dir = Path(a.kp_dir) if a.kp_dir else KP
    out_path = Path(a.out) if a.out else OUT

    gate = load_gate()
    min_kp = a.min_kp if a.min_kp is not None else gate.MIN_KP
    reps = list(csv.DictReader(GT.open()))
    meta = {json.loads(l)["clip_id"]: json.loads(l)["meta"]
            for l in CLIPS.read_text().splitlines() if l.strip()}

    kp_cache: dict[str, list] = {}
    size_cache: dict[str, tuple[int, int]] = {}
    out, dropped = [], []

    for r in reps:
        ex, vid = r["exercise_id"], r["video_id"]
        for cam in CAMS:
            clip_id = f"{vid}-{cam}-rep{r['rep']}"
            f = kp_dir / f"{vid}-{cam}.csv"
            if not f.exists():
                dropped.append((clip_id, "no keypoints"))
                continue
            if str(f) not in kp_cache:
                kp_cache[str(f)] = list(csv.DictReader(f.open()))
                size_cache[str(f)] = size_of(VID / f"Ex{ex}" / f"{vid}{CAMS[cam]}")
            rows = [x for x in kp_cache[str(f)]
                    if int(r["first_frame"]) <= int(x["frame"]) <= int(r["last_frame"])]
            if len(rows) < a.min_frames:
                dropped.append((clip_id, f"only {len(rows)} frames"))
                continue
            W, H = size_cache[str(f)]

            tgt = r["target_leg"]
            oth = "R" if tgt == "L" else "L"
            pos, conf = chain(rows, tgt)
            opos, _ = chain(rows, oth)

            t2d = flexion(pos)
            arc2d = rom(t2d)
            arc_true = float(r["arc_true"])

            reasons = gate.framing_report(pos, W, H, conf=conf, other=opos,
                                          min_kp=min_kp)
            codes = [c for c, _ in reasons]

            m = meta.get(clip_id, {})
            out.append({
                "clip_id": clip_id, "video_id": vid, "cam": cam,
                "rep": int(r["rep"]), "exercise": r["exercise"],
                "person_id": int(r["person_id"]),
                "orientation": m.get("orientation", ""),
                "target_leg": tgt, "n_frames": len(rows),
                "arc_true": round(arc_true, 2),
                "arc_2d": round(arc2d, 2),
                "signed_err": round(arc2d - arc_true, 2),
                "abs_err": round(abs(arc2d - arc_true), 2),
                "rel_err": round(abs(arc2d - arc_true) / max(arc_true, 1e-9), 4),
                "min_2d": round(float(t2d.min()), 2),
                "max_2d": round(float(t2d.max()), 2),
                "leg_conf": round(float(np.mean([float(x["leg_conf"]) for x in rows])), 2),
                "gate_decision": "refilm" if reasons else "measure",
                "gate_reasons": "|".join(codes),
                "correctness": m.get("correctness", ""),
                "extra_person": m.get("extra_person", ""),
                "lights_on": m.get("lights_on", ""),
            })

    if not out:
        raise SystemExit("nothing measured — has src/23_rehab_pose.py finished?")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"wrote {out_path}  ({len(out)} clip-views)")
    if dropped:
        print(f"dropped {len(dropped)}; first few: {dropped[:4]}")

    # ---- what it says -------------------------------------------------------
    import collections
    e = np.array([r["abs_err"] for r in out])
    print(f"\nabsolute ROM error, all views: median {np.median(e):.1f}°  "
          f"mean {e.mean():.1f}°  within 5° {100*(e<=5).mean():.0f}%  "
          f"within 10° {100*(e<=10).mean():.0f}%")

    print(f"\n{'view':16s} {'n':>5s} {'median err':>11s} {'within 5°':>10s} {'within 10°':>11s}")
    for o in ("side", "half-profile", "front"):
        s = [r for r in out if r["orientation"] == o]
        if not s:
            continue
        ee = np.array([r["abs_err"] for r in s])
        print(f"{o:16s} {len(s):5d} {np.median(ee):10.1f}° "
              f"{100*(ee<=5).mean():9.0f}% {100*(ee<=10).mean():10.0f}%")

    print(f"\n{'gate says':10s} {'n':>5s} {'median err':>11s} {'within 5°':>10s} {'within 10°':>11s}")
    for d in ("measure", "refilm"):
        s = [r for r in out if r["gate_decision"] == d]
        if not s:
            continue
        ee = np.array([r["abs_err"] for r in s])
        print(f"{d:10s} {len(s):5d} {np.median(ee):10.1f}° "
              f"{100*(ee<=5).mean():9.0f}% {100*(ee<=10).mean():10.0f}%")

    print("\ngate reasons raised:")
    c = collections.Counter(x for r in out for x in r["gate_reasons"].split("|") if x)
    for k, n in c.most_common():
        print(f"   {k:20s} {n:5d}")
    print(f"\nsigned error, all views: mean {np.mean([r['signed_err'] for r in out]):+.1f}° "
          "(positive = the video overstates the arc)")


if __name__ == "__main__":
    main()
