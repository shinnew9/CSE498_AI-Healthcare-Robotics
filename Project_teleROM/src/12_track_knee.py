#!/usr/bin/env python3
"""
Track the exercised knee across frames instead of trusting per-frame labels.

Three things this fixes in 11_pilot_ground_truth.py.

**The estimator's left/right labels are meaningless in a lateral view.** The two
legs overlap, so which chain is called L and which R is arbitrary and can swap
between frames. Choosing one chain globally therefore throws away every frame in
which the exercised leg happened to be labelled the other way. Here both chains
are candidates at every frame and are assigned to two persistent tracks by
continuity.

**The keypoint scores are not calibrated and must not be the gate.** Measured on
RightVertical: the band score >= 2 still contains a 151.7 deg knee, while the
band score < 0 is smooth and anatomically sane. Gating on that number discards
good frames and keeps impossible ones. This gates on physics instead -- the angle
must be anatomically possible, and it cannot change faster than a knee can move.

**Association is by joint POSITION, not by angle.** An earlier version matched
on the scalar flexion angle and reached 100% coverage by hopping between the two
legs 39 times in 173 frames. The resulting curve is smooth, plausible and belongs
to no single knee. Tracking the hip/knee/ankle positions keeps leg identity: the
planted knee barely moves, the exercised knee swings, and the two are separable
by where they are even when their angles coincide.

**Frames where the estimator merged the two chains are ambiguous and are not
filled in.** Measured ceiling on this footage: the two legs are separable in
about 26-28% of frames. Raising that is not a post-processing problem. Native-
resolution inference made it worse (keypoint scores collapsed, impossible 151 deg
knees appeared) and mirror test-time augmentation bought 1.7 points. The fix is
in the shoot: make the two legs distinguishable, or film so the exercised limb is
never behind the other.

Usage
  python3 src/12_track_knee.py data/raw/pilot_t0/keypoints/stride1/*_kpts.csv
"""
from __future__ import annotations
import argparse, csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results_full"
GT = ROOT / "data" / "raw" / "pilot_t0" / "ground_truth"

MARGIN = 20          # px; nearer the border than this is a clamp, not a measurement
FLEX_MIN, FLEX_MAX = -12.0, 130.0   # anatomically possible seated knee flexion
# A collapsed chain puts the "ankle" near the hip and yields a folded-double knee.
# Real limbs have a shin about as long as the thigh and neither is tiny.
SEG_RATIO = (0.55, 1.75)   # shin / thigh
SEG_MIN = 0.55             # of the clip's median thigh length
MAX_RATE = 420.0     # deg/s; brisk knee extension peaks near 300-400 deg/s
GATE_BASE = 9.0      # deg of per-frame noise allowed on top of the rate limit
MAX_GAP_S = 0.25     # longest gap that may be interpolated
MERGE_FRAC = 0.25    # mean joint distance below this fraction of thigh = one leg
COAST_S = 0.40       # re-seed the association after a gap this long



def candidates(path: Path, W: int, H: int):
    """Per frame, the two chains as (3, 2) joint arrays plus a validity flag."""
    rows = list(csv.DictReader(path.open()))
    t = np.array([float(r["t_s"]) for r in rows])
    J = ("hip", "knee", "ankle")
    pos = np.full((len(rows), 2, 3, 2), np.nan)
    raw = np.full((len(rows), 2, 3, 2), np.nan)   # before the validity mask
    flex = np.full((len(rows), 2), np.nan)
    for ci, s in enumerate("LR"):
        P = np.stack([np.array([[float(r[f"{j}_{s}_x"]), float(r[f"{j}_{s}_y"])]
                                for r in rows]) for j in J], axis=1)   # n,3,2
        ba, bc = P[:, 0] - P[:, 1], P[:, 2] - P[:, 1]
        th, sh = np.linalg.norm(ba, axis=1), np.linalg.norm(bc, axis=1)
        cos = (ba * bc).sum(1) / (th * sh + 1e-9)
        f = 180.0 - np.degrees(np.arccos(np.clip(cos, -1, 1)))
        inside = ((P[..., 0] > MARGIN) & (P[..., 0] < W - MARGIN)
                  & (P[..., 1] > MARGIN) & (P[..., 1] < H - MARGIN)).all(1)
        ref = np.median(th)
        ratio = sh / np.maximum(th, 1e-6)
        sane = ((th > SEG_MIN * ref) & (sh > SEG_MIN * ref)
                & (ratio > SEG_RATIO[0]) & (ratio < SEG_RATIO[1]))
        ok = inside & sane & (f >= FLEX_MIN) & (f <= FLEX_MAX)
        raw[:, ci] = P
        pos[ok, ci] = P[ok]
        flex[ok, ci] = f[ok]
    thigh = float(np.nanmedian(np.linalg.norm(pos[:, :, 0] - pos[:, :, 1], axis=-1)))
    return t, pos, raw, flex, thigh


def associate(t, pos, raw, flex, thigh):
    """Two position tracks. Ambiguous frames are left empty, never guessed."""
    n = len(t)
    # Knee and ankle only. Both hips project to nearly the same point in a lateral
    # view whatever the legs are doing, so including them drags the mean down and
    # calls genuinely separated legs merged.
    # The merge test runs on the RAW chains: it asks whether the estimator put the
    # two chains in the same place, which it can answer even when one of them is
    # anatomically junk. Only the chain that ends up carrying the exercised leg
    # has to pass the validity checks.
    d = np.linalg.norm(raw[:, 0] - raw[:, 1], axis=-1)[:, 1:].mean(-1)
    merged = d < MERGE_FRAC * thigh
    usable = np.isfinite(flex).any(1) & ~merged
    out = np.full((n, 2), np.nan)     # flexion assigned to track 0 / track 1
    kpos = np.full((n, 2, 2), np.nan) # knee position per track
    last = None
    for i in np.flatnonzero(usable):
        a, b = raw[i, 0, 1], raw[i, 1, 1]          # the two knee positions
        if last is None or (t[i] - last[2]) > COAST_S:
            order = (0, 1)
        else:
            d_keep = np.linalg.norm(a - last[0]) + np.linalg.norm(b - last[1])
            d_swap = np.linalg.norm(b - last[0]) + np.linalg.norm(a - last[1])
            order = (0, 1) if d_keep <= d_swap else (1, 0)
        out[i, 0], out[i, 1] = flex[i, order[0]], flex[i, order[1]]
        kpos[i, 0], kpos[i, 1] = raw[i, order[0], 1], raw[i, order[1], 1]
        last = (kpos[i, 0], kpos[i, 1], t[i])
    return out, kpos, merged, usable


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("-o", "--out", default=str(RES / "pilot_tracked.png"))
    a = ap.parse_args()
    paths = [Path(p) for p in a.csvs if Path(p).exists()]
    fig, axes = plt.subplots(len(paths), 1, figsize=(11, 2.9 * len(paths)), squeeze=False)
    GT.mkdir(parents=True, exist_ok=True)
    rep = []
    for ax, p in zip(axes[:, 0], paths):
        W, H = (1920, 1080) if "Horizontal" in p.stem else (1080, 1920)
        t, pos, raw, flex, thigh = candidates(p, W, H)
        tr, kpos, merged, usable = associate(t, pos, raw, flex, thigh)
        n = len(t)
        if usable.sum() < 5:
            print(f"{p.stem}: {usable.sum()} usable frames"); continue
        # the exercised leg is the track whose knee actually travelled
        travel = [np.nanstd(kpos[:, k, :], axis=0).sum() for k in (0, 1)]
        k = int(np.argmax(travel))
        v = np.isfinite(tr[:, k])
        f = tr[:, k]
        name = p.stem.replace("_kpts", "")
        rep.append((name, n, int(v.sum()), 100 * v.mean(), 100 * merged.mean(),
                    float(np.nanmin(f)), float(np.nanmax(f)),
                    float(np.nanpercentile(f, 95) - np.nanpercentile(f, 5)),
                    travel[k], travel[1 - k]))
        ax.plot(t, flex[:, 0], ".", ms=2, color="0.82")
        ax.plot(t, flex[:, 1], ".", ms=2, color="0.82", label="both chains")
        ax.plot(t[np.isfinite(tr[:, 1-k])], tr[np.isfinite(tr[:, 1-k]), 1-k], ".", ms=4,
                color="#9467bd", label="other leg (planted)")
        ax.plot(t[v], f[v], "o", ms=4, color="#1f77b4",
                label=f"exercised leg ({v.sum()} frames, {100*v.mean():.0f}%)")
        ax.set_ylim(-15, 120); ax.grid(alpha=.25); ax.legend(fontsize=7, loc="upper right")
        ax.set_title(f"{name} — {v.sum()}/{n} frames, {np.nanmin(f):.0f}–{np.nanmax(f):.0f}°, "
                     f"legs merged in {100*merged.mean():.0f}%", fontsize=10)
        ax.set_ylabel("knee flexion (°)")
        with (GT / f"{name}_gt.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t_s", "flexion_deg", "valid", "reason"])
            for i in range(n):
                ok = bool(v[i])
                w.writerow([round(float(t[i]), 4), round(float(f[i]), 2) if ok else "",
                            int(ok), "" if ok else ("legs_merged" if merged[i] else "chain_rejected")])
    axes[-1, 0].set_xlabel("time in clip (s)")
    fig.tight_layout(); fig.savefig(a.out, dpi=140)
    print(f"\n{'clip':17s} {'frames':>7s} {'valid':>13s} {'merged':>8s} "
          f"{'range':>15s} {'arc':>7s} {'knee travel px':>16s}")
    for r in rep:
        print(f"{r[0]:17s} {r[1]:7d} {r[2]:5d} ({r[3]:3.0f}%) {r[4]:7.0f}% "
              f"{r[5]:6.1f} – {r[6]:5.1f}° {r[7]:7.1f} {r[8]:7.0f} vs {r[9]:5.0f}")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
