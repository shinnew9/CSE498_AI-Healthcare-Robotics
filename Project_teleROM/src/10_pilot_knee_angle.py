#!/usr/bin/env python3
"""
Knee flexion from pilot keypoints: *_kpts.csv -> arc, per-rep endpoints, plot.

Flexion is 180 - angle(hip, knee, ankle), so a dead-straight knee reads 0.

The headline number is the ARC (p95 - p5), not the absolute angle at either end.
That is deliberate and matches `rom()` in 02_error_vs_viewpoint.py, so the pilot
and the simulation are on the same definition. It also sidesteps the neutral-zero
problem measured on IntelliRehabDS: a straight standing knee read a median 5.2
there and ranged 1.9-28.2 across subjects, so an absolute endpoint carries a
per-subject offset that a single-subject pilot cannot calibrate away. A
difference of arcs between two viewpoints is free of that offset; a difference of
endpoints is not.

Which leg: the near leg in a side view, chosen by median knee keypoint confidence.
The far leg is occluded by the near one and its keypoints are guesses. Both are
reported so the choice is visible rather than assumed.

Usage
  python3 src/10_pilot_knee_angle.py data/raw/pilot_t0/keypoints/*_kpts.csv
"""
from __future__ import annotations
import argparse, csv, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, medfilt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results_full"


def p9_probe(path: Path):
    """src/09.probe -- displayed (upright) width, height, fps, duration, hdr."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("p9", ROOT / "src/09_pose_pilot.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.probe(path)

# A keypoint score below this is a guess, not a measurement. Keypoint R-CNN
# scores are logits, not probabilities; on these clips a tracked knee sits near
# 10 and a hallucinated one goes negative.
MIN_KP = 2.0
# YOLOv8-Pose (src/26) returns 0-1 probabilities instead, where a tracked joint
# sits near 0.98. Scoring those against 2.0 marks every frame unusable and the
# script reports "too few usable frames" for a clip that is perfectly fine, so
# the caller states which scale the CSV is on. Same split as src/gate.py.
MIN_KP_PROB = 0.5


def load(path: Path, min_kp: float = MIN_KP):
    rows = list(csv.DictReader(path.open()))
    t = np.array([float(r["t_s"]) for r in rows])
    out = {"t": t, "n": len(rows)}
    for side in ("L", "R"):
        pts, conf = {}, {}
        for j in ("hip", "knee", "ankle"):
            k = f"{j}_{side}"
            pts[j] = np.array([[float(r[f"{k}_x"] or "nan"),
                                float(r[f"{k}_y"] or "nan")] for r in rows])
            conf[j] = np.array([float(r[f"{k}_conf"] or "nan") for r in rows])
        ba = pts["hip"] - pts["knee"]
        bc = pts["ankle"] - pts["knee"]
        cos = (ba * bc).sum(1) / (np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1) + 1e-9)
        flex = 180.0 - np.degrees(np.arccos(np.clip(cos, -1, 1)))
        good = np.minimum.reduce([conf["hip"], conf["knee"], conf["ankle"]]) >= min_kp
        out[side] = {"flex": flex, "good": good, "knee_conf": conf["knee"],
                     "hip": pts["hip"], "knee": pts["knee"], "ankle": pts["ankle"]}
    return out


def smooth(x: np.ndarray, k: int = 5) -> np.ndarray:
    if len(x) < k:
        return x
    return medfilt(x, kernel_size=k if k % 2 else k + 1)


def guards(d, W, H) -> list[str]:
    """Reasons this clip cannot yield a knee angle. Checked before any number is quoted.

    A measurement that is merely noisy can be averaged. A measurement of the wrong
    limb, or of a limb that is partly outside the frame, cannot, and reporting an
    arc for it would be worse than reporting nothing.
    """
    bad = []

    # 1. Both keypoint chains on the same leg. When the swinging limb leaves the
    #    frame the estimator has nothing to anchor it to and collapses the left
    #    and right chains onto the one leg it can see. The arc that comes out
    #    then belongs to the stationary support leg.
    sep = np.nanmean(np.linalg.norm(d["L"]["ankle"] - d["R"]["ankle"], axis=1))
    thigh = np.nanmedian(np.linalg.norm(d["L"]["hip"] - d["L"]["knee"], axis=1))
    if thigh > 0 and sep < 0.30 * thigh:
        bad.append(f"left and right leg chains coincide (mean ankle separation "
                   f"{sep:.0f} px vs thigh {thigh:.0f} px): only one leg is tracked, "
                   f"and it is not the one that moved")

    # 2. Limb leaving the frame. A keypoint pinned to the border is a clamp, not
    #    a measurement, and it biases the angle toward the border.
    M = 15
    for s in ("L", "R"):
        for j in ("knee", "ankle"):
            P = d[s][j]
            onedge = ((P[:, 0] < M) | (P[:, 0] > W - M) |
                      (P[:, 1] < M) | (P[:, 1] > H - M))
            if onedge.mean() > 0.02:
                bad.append(f"{j}_{s} sits on the frame border in "
                           f"{100*onedge.mean():.0f}% of frames")
    return bad


def analyse(path: Path, ax=None, frame=None, min_kp: float = MIN_KP) -> dict:
    d = load(path, min_kp)
    med = {s: np.nanmedian(d[s]["knee_conf"][d[s]["good"]]) if d[s]["good"].any() else -99
           for s in ("L", "R")}
    near = "L" if med["L"] >= med["R"] else "R"
    far = "R" if near == "L" else "L"
    blocked = guards(d, *frame) if frame else []

    t, g = d["t"], d[near]["good"]
    flex_raw = d[near]["flex"]
    tv, fv = t[g], smooth(flex_raw[g])

    if len(fv) < 10:
        print(f"{path.name}: too few usable frames ({len(fv)})")
        return {}

    p5, p95 = np.percentile(fv, 5), np.percentile(fv, 95)
    arc = p95 - p5

    # Extension reps: troughs in flexion. Require a real excursion, not jitter.
    prom = max(10.0, 0.25 * arc)
    troughs, _ = find_peaks(-fv, prominence=prom, distance=max(3, int(0.6 * len(fv) / 12)))
    peaks, _ = find_peaks(fv, prominence=prom, distance=max(3, int(0.6 * len(fv) / 12)))

    r = {"clip": path.stem.replace("_kpts", ""), "near_leg": near, "blocked": blocked,
         "frames": d["n"], "usable": int(g.sum()), "usable_pct": 100 * g.sum() / d["n"],
         "knee_conf_near": med[near], "knee_conf_far": med[far],
         "p5": p5, "p95": p95, "arc": arc,
         "min": float(fv.min()), "max": float(fv.max()),
         "n_ext": len(troughs), "n_flex": len(peaks),
         "ext_ends": fv[troughs], "flex_ends": fv[peaks]}

    if ax is not None:
        ax.plot(t, flex_raw, lw=0.7, color="0.75", label="raw")
        ax.plot(tv, fv, lw=1.8, color="#1f77b4", label=f"knee_{near} (median-filtered)")
        bad = ~g
        if bad.any():
            ax.plot(t[bad], flex_raw[bad], ".", ms=3, color="#d62728",
                    label=f"below conf {min_kp}")
        ax.axhspan(p5, p95, color="#1f77b4", alpha=0.10)
        ax.axhline(p5, color="#1f77b4", ls=":", lw=1)
        ax.axhline(p95, color="#1f77b4", ls=":", lw=1)
        ax.plot(tv[troughs], fv[troughs], "v", color="#2ca02c", ms=8,
                label=f"extension end (n={len(troughs)})")
        ax.plot(tv[peaks], fv[peaks], "^", color="#ff7f0e", ms=8,
                label=f"flexion end (n={len(peaks)})")
        if blocked:
            ax.set_title(f"{r['clip']}  —  NOT MEASURABLE: {blocked[0]}",
                         color="#b30000", fontsize=9)
            ax.text(0.5, 0.5, "arc not reported", transform=ax.transAxes,
                    ha="center", va="center", fontsize=20, color="#b30000", alpha=0.35,
                    rotation=12, weight="bold")
        else:
            ax.set_title(f"{r['clip']}  —  arc {arc:.1f}°  (p5 {p5:.1f}° → p95 {p95:.1f}°)")
        ax.set_ylabel("knee flexion (°)")
        ax.legend(fontsize=7, loc="upper right", ncol=2)
        ax.grid(alpha=0.25)
    return r


def probe_sizes(paths, video_dir):
    """Displayed frame size per clip, so guards() tests the real border.

    Falls back to the 2026-11-15 phone output when no video directory is given,
    which is what this script assumed unconditionally before the clips started
    being cropped by hand.
    """
    out = {}
    vd = Path(video_dir) if video_dir else None
    for p in paths:
        stem = p.stem.replace("_kpts", "")
        vid = None
        if vd and vd.is_dir():
            for q in sorted(vd.iterdir()):
                if q.stem == stem and q.suffix.lower() in {".mov", ".mp4", ".m4v", ".avi"}:
                    vid = q
                    break
        if vid is None:
            out[p] = (1920, 1080) if "Horizontal" in stem else (1080, 1920)
            if vd:
                print(f"  ! no video for {stem}; assuming {out[p][0]}x{out[p][1]}")
            continue
        # The STORED size is not the displayed size: a phone writes 1796x1080 plus
        # a rotation flag and plays it as 1080x1796. src/09.probe decodes one frame
        # to get the upright size, and the keypoints are in those coordinates, so
        # reading the "Video:" line here would test the border against swapped
        # axes and report a limb pinned to an edge it is nowhere near.
        out[p] = p9_probe(vid)[:2]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("-o", "--out", default=str(RES / "pilot_knee_angle.png"))
    ap.add_argument("--min-kp", type=float, default=MIN_KP,
                    help=f"keypoint score floor: {MIN_KP} for Keypoint R-CNN logits "
                         f"(src/09), {MIN_KP_PROB} for YOLOv8-Pose probabilities (src/26)")
    ap.add_argument("--video-dir", default=None,
                    help="read each clip's real width/height from the matching video "
                         "instead of assuming the 2026-11-15 phone output; required for "
                         "hand-cropped clips, whose frame size is not 1920x1080")
    ap.add_argument("--csv-out", default=None)
    a = ap.parse_args()
    paths = [Path(p) for p in a.csvs if Path(p).exists()]
    if not paths:
        sys.exit("no keypoint csv found")

    fig, axes = plt.subplots(len(paths), 1, figsize=(11, 3.4 * len(paths)), squeeze=False)
    out = []
    sizes = probe_sizes(paths, a.video_dir)
    for ax, p in zip(axes[:, 0], paths):
        fr = sizes[p]
        r = analyse(p, ax, frame=fr, min_kp=a.min_kp)
        if r:
            out.append(r)
    axes[-1, 0].set_xlabel("time in clip (s)")
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=140)

    print(f"\n{'clip':18s} {'leg':4s} {'usable':>8s} {'conf':>6s} "
          f"{'p5':>7s} {'p95':>7s} {'arc':>7s} {'min':>7s} {'max':>7s} {'reps':>5s}")
    for r in out:
        if r["blocked"]:
            print(f"{r['clip']:18s} {r['near_leg']:4s} {r['usable_pct']:7.1f}% "
                  f"{r['knee_conf_near']:6.1f} {'--':>7s} {'--':>7s} {'--':>7s} "
                  f"{'--':>7s} {'--':>7s} {'--':>5s}   NOT MEASURABLE")
        else:
            print(f"{r['clip']:18s} {r['near_leg']:4s} {r['usable_pct']:7.1f}% "
                  f"{r['knee_conf_near']:6.1f} {r['p5']:7.1f} {r['p95']:7.1f} {r['arc']:7.1f} "
                  f"{r['min']:7.1f} {r['max']:7.1f} {r['n_ext']:5d}")
    for r in out:
        for b in r["blocked"]:
            print(f"  ! {r['clip']}: {b}")
    for r in [x for x in out if not x["blocked"]]:
        print(f"\n{r['clip']}: extension ends "
              f"{np.round(r['ext_ends'],1).tolist()}  (flexion degrees; 0 = dead straight)")
        print(f"{' '*len(r['clip'])}  flexion  ends {np.round(r['flex_ends'],1).tolist()}")
        print(f"{' '*len(r['clip'])}  far leg knee conf {r['knee_conf_far']:.1f} "
              f"(near {r['knee_conf_near']:.1f}) -- far leg not used")

    csv_out = Path(a.csv_out) if a.csv_out else RES / "pilot_knee_angle.csv"
    with csv_out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "near_leg", "frames", "usable", "usable_pct",
                    "knee_conf_near", "knee_conf_far", "p5", "p95", "arc",
                    "min", "max", "n_ext_reps", "n_flex_reps"])
        for r in out:
            if r["blocked"]:
                w.writerow([r["clip"], r["near_leg"], r["frames"], r["usable"],
                            round(r["usable_pct"],1), round(r["knee_conf_near"],2),
                            round(r["knee_conf_far"],2), "", "", "", "", "", "", ""])
                continue
            w.writerow([r["clip"], r["near_leg"], r["frames"], r["usable"],
                        round(r["usable_pct"], 1), round(r["knee_conf_near"], 2),
                        round(r["knee_conf_far"], 2), round(r["p5"], 2), round(r["p95"], 2),
                        round(r["arc"], 2), round(r["min"], 2), round(r["max"], 2),
                        r["n_ext"], r["n_flex"]])
    print(f"\nwrote {a.out}\nwrote {csv_out}")


if __name__ == "__main__":
    main()
