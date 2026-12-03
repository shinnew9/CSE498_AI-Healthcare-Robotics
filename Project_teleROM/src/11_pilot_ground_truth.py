#!/usr/bin/env python3
"""
Ground-truth knee flexion from the pilot side clips, with explicit validity.

10_pilot_knee_angle.py answers "may I quote an arc for this clip?" and for the
2026-11-15 shoot the answer is no. This script answers the useful question
instead: *over which frames is the angle real, and what is it there?*

Two things differ from 10:

1. **The moving leg is chosen by range of motion, not by confidence.** The most
   confidently tracked leg in a side view is the stationary support leg, planted
   on the floor and fully visible. The leg being exercised swings, is partly
   occluded, and scores lower -- but it is the one the study is about.

2. **Validity is per frame, not per clip.** A frame is valid when the hip, knee
   and ankle are all inside the frame with margin, all above the keypoint score
   floor, and the two leg chains are far enough apart that the estimator has not
   collapsed them onto one leg. Invalid frames are not dropped silently: they are
   written to the output with valid=0 and a reason, so the censoring is visible
   to whatever uses this as ground truth.

The output is a per-frame CSV, not a single number. A clip that covers 35-87 deg
is ground truth for 35-87 deg; what it is not is evidence about 0-35.

Usage
  python3 src/11_pilot_ground_truth.py data/raw/pilot_t0/keypoints/LeftVertical_kpts.csv ...
"""
from __future__ import annotations
import argparse, csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import medfilt, find_peaks

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results_full"
GT = ROOT / "data" / "raw" / "pilot_t0" / "ground_truth"

MARGIN = 25     # px from the frame border; a keypoint nearer than this is a clamp
MIN_KP = 2.0    # Keypoint R-CNN scores are logits: a tracked joint sits near 10
SEP_FRAC = 0.30 # ankle separation below this fraction of thigh length = one leg


def load(path: Path, W: int, H: int):
    rows = list(csv.DictReader(path.open()))
    t = np.array([float(r["t_s"]) for r in rows])
    J = ("hip", "knee", "ankle")
    P = {s: {j: np.array([[float(r[f"{j}_{s}_x"]), float(r[f"{j}_{s}_y"])] for r in rows])
             for j in J} for s in "LR"}
    C = {s: {j: np.array([float(r[f"{j}_{s}_conf"]) for r in rows]) for j in J} for s in "LR"}

    sep = np.linalg.norm(P["L"]["ankle"] - P["R"]["ankle"], axis=1)
    thigh = np.median(np.linalg.norm(P["L"]["hip"] - P["L"]["knee"], axis=1))
    distinct = sep > SEP_FRAC * thigh

    out = {"t": t, "n": len(rows), "distinct": distinct, "sep": sep, "thigh": thigh}
    for s in "LR":
        ba = P[s]["hip"] - P[s]["knee"]
        bc = P[s]["ankle"] - P[s]["knee"]
        cos = (ba * bc).sum(1) / (np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1) + 1e-9)
        flex = 180.0 - np.degrees(np.arccos(np.clip(cos, -1, 1)))
        inside = np.ones(len(rows), bool)
        for j in J:
            p = P[s][j]
            inside &= (p[:, 0] > MARGIN) & (p[:, 0] < W - MARGIN) \
                    & (p[:, 1] > MARGIN) & (p[:, 1] < H - MARGIN)
        conf = np.minimum.reduce([C[s][j] for j in J]) >= MIN_KP
        out[s] = {"flex": flex, "inside": inside, "conf": conf,
                  "valid": inside & conf & distinct}
    return out


def reason(d, s, i) -> str:
    if not d["distinct"][i]:
        return "legs_merged"
    if not d[s]["inside"][i]:
        return "joint_off_frame"
    if not d[s]["conf"][i]:
        return "low_confidence"
    return ""


def analyse(path: Path, W: int, H: int, ax=None) -> dict:
    d = load(path, W, H)
    # The moving leg: largest spread of flexion over its own valid frames.
    span = {}
    for s in "LR":
        v = d[s]["valid"]
        span[s] = (np.percentile(d[s]["flex"][v], 95) - np.percentile(d[s]["flex"][v], 5)
                   if v.sum() >= 5 else -1.0)
    s = "L" if span["L"] >= span["R"] else "R"
    v = d[s]["valid"]
    if v.sum() < 5:
        print(f"{path.stem}: fewer than 5 valid frames")
        return {}

    t, flex = d["t"], d[s]["flex"]
    fs = flex.copy()
    fs[v] = medfilt(flex[v], 5) if v.sum() >= 5 else flex[v]
    fv, tv = fs[v], t[v]

    lo, hi = float(fv.min()), float(fv.max())
    p5, p95 = np.percentile(fv, 5), np.percentile(fv, 95)
    prom = max(8.0, 0.25 * (p95 - p5))
    troughs, _ = find_peaks(-fv, prominence=prom)

    r = {"clip": path.stem.replace("_kpts", ""), "leg": s, "n": d["n"],
         "valid": int(v.sum()), "cov": 100 * v.mean(),
         "lo": lo, "hi": hi, "p5": p5, "p95": p95, "arc": p95 - p5,
         "n_ext": len(troughs), "other_span": span["R" if s == "L" else "L"]}

    if ax is not None:
        inval = ~v
        ax.plot(t, flex, lw=0.6, color="0.8", zorder=1)
        # shade the censored stretches
        edges = np.flatnonzero(np.diff(inval.astype(int)))
        bounds = np.concatenate(([0], edges + 1, [len(t)]))
        for a_, b_ in zip(bounds[:-1], bounds[1:]):
            if inval[a_]:
                ax.axvspan(t[a_], t[min(b_, len(t) - 1)], color="#d62728", alpha=0.08, zorder=0)
        ax.plot(tv, fv, ".", ms=4, color="#1f77b4", zorder=3,
                label=f"valid knee_{s}  ({v.sum()}/{d['n']} frames, {100*v.mean():.0f}%)")
        ax.plot(tv[troughs], fv[troughs], "v", color="#2ca02c", ms=9, zorder=4,
                label=f"extension end (n={len(troughs)})")
        ax.axhspan(lo, hi, color="#1f77b4", alpha=0.08, zorder=0)
        ax.set_title(f"{r['clip']}  —  ground truth over {lo:.0f}–{hi:.0f}°  "
                     f"(arc {p95-p5:.1f}°, red = censored)", fontsize=10)
        ax.set_ylabel("knee flexion (°)")
        ax.set_ylim(-5, 110)
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(alpha=0.25)

    # per-frame ground truth file
    GT.mkdir(parents=True, exist_ok=True)
    gt = GT / f"{r['clip']}_gt.csv"
    with gt.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t_s", "leg", "flexion_deg", "valid", "reason"])
        for i in range(d["n"]):
            w.writerow([round(float(t[i]), 4), s, round(float(fs[i]), 2),
                        int(v[i]), reason(d, s, i)])
    r["gt_file"] = gt
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("-o", "--out", default=str(RES / "pilot_ground_truth.png"))
    a = ap.parse_args()
    paths = [Path(p) for p in a.csvs if Path(p).exists()]
    fig, axes = plt.subplots(len(paths), 1, figsize=(11, 3.2 * len(paths)), squeeze=False)
    out = []
    for ax, p in zip(axes[:, 0], paths):
        W, H = (1920, 1080) if "Horizontal" in p.stem else (1080, 1920)
        r = analyse(p, W, H, ax)
        if r:
            out.append(r)
    axes[-1, 0].set_xlabel("time in clip (s)")
    fig.tight_layout()
    fig.savefig(a.out, dpi=140)

    print(f"\n{'clip':17s} {'leg':4s} {'valid':>12s} {'covered range':>16s} "
          f"{'arc':>7s} {'ext reps':>9s}")
    for r in out:
        print(f"{r['clip']:17s} {r['leg']:4s} {r['valid']:5d}/{r['n']:<4d} "
              f"{r['cov']:3.0f}% {r['lo']:7.1f} – {r['hi']:5.1f}° {r['arc']:7.1f} {r['n_ext']:9d}")
    for r in out:
        print(f"  {r['clip']}: ground truth written to {r['gt_file'].relative_to(ROOT)}")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
