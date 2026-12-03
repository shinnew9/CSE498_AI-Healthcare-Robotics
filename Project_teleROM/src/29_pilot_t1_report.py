#!/usr/bin/env python
"""What the 2026-11-29 self-filmed clips settle, and what they do not.

Eight clips, shot by the patient with a phone, in four pairs: `FrameIn_` keeps the
exercised leg inside the frame, `FrameOut_` deliberately lets it leave. `Left`/`Right`
is the leg being exercised; `Vertical` is the side view and `Horizontal` the front one
(the words record how the phone was held, not where the camera stood -- see
data/raw/pilot_t1/README.md).

There is no goniometer and no angle board in these clips, so nothing here is an
accuracy claim. Three things can still be established without a known answer:

1. WHICH LEG the estimator followed, from how far each ankle travels. A seated knee
   extension swings one ankle about two thigh-lengths and leaves the other still.
2. WHETHER THE LIMB GEOMETRY IS POSSIBLE, from shank/thigh in the image. The two
   segments are close in length on a person, so a ratio far from 1 says the shape being
   measured is not a leg. It does NOT say which of the two causes did it: the limb may be
   pointing at the camera, or the hip keypoint may simply be in the wrong place. On these
   clips it is the second -- with the torso out of frame the hip is dragged roughly
   halfway down the thigh -- so read this number with the keypoints drawn on a frame
   before blaming the camera angle.
3. WHETHER THE MEASUREMENT REPEATS, from rep-to-rep spread within one clip. Precision
   is not accuracy, but a measurement that cannot repeat cannot be accurate either.

The hip is the part that fails on these clips: framed on the leg alone, with no torso
in shot, YOLOv8x places the hip in a plausible spot but scores it near 0.2, and the
angle needs all three joints. For a SEATED exercise the hip does not move, so it can
be pinned to its median position over the frames where the model is sure. That is a
modelling assumption, stated here rather than hidden: it is what takes one clip from
10% usable frames to 87%, and it is only legitimate because the exercise is seated.

A NOTE ON THE CONFIDENCE FLOOR, added 2026-11-30.

This script was written against YOLOv8-Pose, whose keypoint score is a 0-1 probability,
and `CONF = 0.5` meant "the model is sure enough to be worth listening to". Running the
same floor over MediaPipe output is wrong, and wrong in a way that silently inverts the
answer rather than failing.

MediaPipe's `visibility` does not say "I know where this joint is". It says "this joint
is not occluded". On a seated side view the exercised leg is the FAR one, behind the
near leg, so it scores low exactly when it is the leg being measured. On
`FrameOut_RightVertical` the right knee clears 0.5 in 1% of frames and the right ankle
in 2% (medians 0.06 and 0.13) while their positions are correct and were checked by eye.
With the 0.5 floor, `ankle_travel["R"]` comes out `nan`, the exercised leg is discarded,
and the analysis falls through to the still left leg -- reporting a 13.9 degree arc on
a clip that actually swings about 50 degrees, and calling it `measurable`.

So the floor is now per-estimator, as it already is in src/30, and MediaPipe's is 0:
nothing is gated on that number, and the geometry does the judging. Pass a second
argument to override it.

    rom/bin/python src/29_pilot_t1_report.py
    rom/bin/python src/29_pilot_t1_report.py keypoints_mediapipe
    rom/bin/python src/29_pilot_t1_report.py keypoints_mediapipe 0.5   # the old behaviour
    -> results_full/pilot_t1_report_<dir>.{json,png}
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, medfilt

ROOT = Path(__file__).resolve().parent.parent
import sys as _sys
KP = ROOT / ("data/raw/pilot_t1/" + (_sys.argv[1] if len(_sys.argv) > 1
                                                        else "keypoints_yolov8x"))
RES = ROOT / "results_full"

# Confidence floor per estimator -- these numbers are on three different scales.
# See the note in the docstring for why MediaPipe's is 0 rather than 0.5.
FLOORS = {
    "keypoints_rcnn": 2.0,        # torchvision emits logits, not probabilities
    "keypoints_mediapipe": 0.0,   # `visibility` means "unoccluded", not "located"
}
CONF = float(_sys.argv[2]) if len(_sys.argv) > 2 else FLOORS.get(KP.name, 0.5)
MERGE_FRAC = 0.30   # ankle separation below this fraction of a thigh = one leg tracked
MOVER = 1.2         # ankle travel, in thigh-lengths, that marks the exercised leg
ARC_MARGIN = 1.25   # how much more knee arc one leg needs before the arc decides
PLAUSIBLE = (0.55, 1.75)   # shank/thigh in the image, as in src/gate.py


def cols(rows):
    def c(n):
        return np.array([float(r[n] or "nan") for r in rows])
    return c


def flexion(hip, knee, ankle):
    ba, bc = hip - knee, ankle - knee
    cos = (ba * bc).sum(1) / (np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1) + 1e-9)
    return 180.0 - np.degrees(np.arccos(np.clip(cos, -1, 1)))


def seated_window(c, n):
    """Frames where the person is sitting still and exercising.

    Every clip opens and closes with walking to and from the chair, and the
    2026-11-15 log flagged the same thing. Those frames swamp the measurement:
    a knee that travels across the room reads as a huge arc and gives the
    standing leg a perfect-looking thigh. During the exercise the knee itself
    barely moves -- the shank swings under it -- so the longest run of frames
    with a near-stationary knee is the seated window.
    """
    kx, ky = c("knee_L_x"), c("knee_L_y")
    kc = c("knee_L_conf")
    ok = kc > CONF
    if ok.sum() < 30:
        return np.ones(n, bool)
    # median knee position over the clip's confident frames, then per-frame travel
    cx, cy = np.median(kx[ok]), np.median(ky[ok])
    thigh = np.nanmedian(np.hypot(kx[ok] - c("hip_L_x")[ok], ky[ok] - c("hip_L_y")[ok]))
    near = ok & (np.hypot(kx - cx, ky - cy) < 0.60 * thigh)
    # longest contiguous run of `near`, allowing short gaps
    best = (0, 0, 0)
    i = 0
    while i < n:
        if not near[i]:
            i += 1
            continue
        j = i
        gap = 0
        while j + 1 < n and gap < 10:
            j += 1
            gap = 0 if near[j] else gap + 1
        j -= gap
        if j - i > best[0]:
            best = (j - i, i, j)
        i = j + 1
    if best[0] < 30:
        return np.ones(n, bool)
    w = np.zeros(n, bool)
    w[best[1]:best[2] + 1] = True
    return w


def analyse(path: Path) -> dict:
    rows = list(csv.DictReader(path.open()))
    c0 = cols(rows)
    win = seated_window(c0, len(rows))
    rows = [r for r, k in zip(rows, win) if k]
    c = cols(rows)
    name = path.stem.replace("_kpts", "")
    r = {"clip": name, "frames": len(rows), "frames_before_trim": int(len(win)),
         "seated_window_s": [round(float(c("t_s")[0]), 1), round(float(c("t_s")[-1]), 1)],
         "view": "side" if "Vertical" in name else "front",
         "intended": "leg kept in frame" if name.startswith("FrameIn") else "leg allowed to leave",
         "exercised_leg": "L" if "Left" in name else "R"}

    thigh0 = np.nanmedian(np.hypot(c("hip_L_x") - c("knee_L_x"), c("hip_L_y") - c("knee_L_y")))

    # 1. which leg moved, and are the two chains on top of each other
    travel = {}
    for s in ("L", "R"):
        ok = c(f"ankle_{s}_conf") > CONF
        if ok.sum() < 20:
            travel[s] = float("nan")
            continue
        x, y = c(f"ankle_{s}_x")[ok], c(f"ankle_{s}_y")[ok]
        travel[s] = float(np.hypot(np.percentile(x, 95) - np.percentile(x, 5),
                                   np.percentile(y, 95) - np.percentile(y, 5)) / thigh0)
    both = (c("knee_L_conf") > CONF) & (c("knee_R_conf") > CONF)
    sep = float(np.nanmean(np.hypot(c("ankle_L_x") - c("ankle_R_x"),
                                    c("ankle_L_y") - c("ankle_R_y"))[both])) if both.any() else float("nan")
    r["ankle_travel"] = {k: round(v, 2) for k, v in travel.items()}
    r["ankle_separation_thighs"] = round(sep / thigh0, 2) if thigh0 else None
    r["legs_merged"] = bool(sep < MERGE_FRAC * thigh0)
    moved = [s for s in ("L", "R") if travel.get(s, 0) > MOVER]
    r["tracker_found_the_moving_leg"] = bool(moved) and not r["legs_merged"]

    if np.all(np.isnan(list(travel.values()))):
        r["verdict"] = "no ankle stayed in frame long enough to track a leg"
        return r

    # Which leg is being exercised. This used to be "the leg whose ankle travels
    # furthest", which is how far the FOOT moves across the picture. That is
    # confounded by the whole body shifting on the chair and by the planted foot
    # sliding, and it picks the wrong leg often: against the clip filenames it is
    # right on two of five side-view takes. src/28 already had the better
    # definition -- the leg whose KNEE ANGLE moves -- and that one is right on
    # four of five. Ankle travel stays as the fallback for when no leg has enough
    # confident frames to form an angle, and `ankle_travel` is still reported.
    arcs, shapes = {}, {}
    for s_ in ("L", "R"):
        ok3 = ((c(f"hip_{s_}_conf") > CONF) & (c(f"knee_{s_}_conf") > CONF)
               & (c(f"ankle_{s_}_conf") > CONF))
        if ok3.sum() < 20:
            arcs[s_] = shapes[s_] = float("nan")
            continue
        hip_ = np.c_[c(f"hip_{s_}_x"), c(f"hip_{s_}_y")][ok3]
        knee_ = np.c_[c(f"knee_{s_}_x"), c(f"knee_{s_}_y")][ok3]
        ankle_ = np.c_[c(f"ankle_{s_}_x"), c(f"ankle_{s_}_y")][ok3]
        fv_ = flexion(hip_, knee_, ankle_)
        arcs[s_] = float(np.percentile(fv_, 95) - np.percentile(fv_, 5))
        shapes[s_] = float(np.nanmedian(np.linalg.norm(ankle_ - knee_, axis=1)
                                        / np.linalg.norm(hip_ - knee_, axis=1)))
    r["knee_arc_per_leg"] = {k: (round(v, 1) if v == v else None) for k, v in arcs.items()}

    # ...but only when the knee arc actually separates the two legs. The arc is
    # built from the hip, and the hip is the thing that is broken on the YOLO and
    # R-CNN runs: there both legs come out with a similar meaningless arc, and a
    # one- or two-degree difference flips the choice at random. Ankle travel uses
    # no hip at all, so it is the more robust answer precisely when the hip is
    # untrustworthy. A quarter more arc on one leg is the line; it is a judgement
    # call, not a measured constant, and it only decides which rule gets used.
    # The arc only gets to decide when it is an arc of something leg-shaped. On a
    # front view YOLO puts the hip so far wrong that shank/thigh reaches 4, and an
    # angle hinged on that point separates the legs confidently and wrongly.
    clear = False
    if all(v == v for v in arcs.values()):
        win = max(arcs, key=lambda k: arcs[k])
        lose = "L" if win == "R" else "R"
        clear = (PLAUSIBLE[0] < shapes[win] < PLAUSIBLE[1]
                 and arcs[win] >= ARC_MARGIN * max(arcs[lose], 1e-9))
    pick = arcs if clear else travel
    r["leg_chosen_by"] = "knee arc" if clear else "ankle travel"
    s = max(pick, key=lambda k: (pick[k] if pick[k] == pick[k] else -1))
    r["leg_used"] = s

    # 2. the hip, and whether it has to be pinned
    solid = (c(f"knee_{s}_conf") > CONF) & (c(f"ankle_{s}_conf") > CONF)
    hip_sure = c(f"hip_{s}_conf") > CONF
    r["hip_confident_frames"] = int(hip_sure.sum())
    r["hip_confident_pct"] = round(100 * hip_sure.mean(), 1)

    pinned = False
    if hip_sure.sum() >= 20 and hip_sure.mean() < 0.5:
        HX, HY = np.median(c(f"hip_{s}_x")[hip_sure]), np.median(c(f"hip_{s}_y")[hip_sure])
        th_sure = np.hypot(c(f"hip_{s}_x")[hip_sure] - c(f"knee_{s}_x")[hip_sure],
                           c(f"hip_{s}_y")[hip_sure] - c(f"knee_{s}_y")[hip_sure])
        scatter = float(np.median(np.hypot(c(f"hip_{s}_x")[hip_sure] - HX,
                                           c(f"hip_{s}_y")[hip_sure] - HY)))
        r["hip_pin_scatter_thighs"] = round(scatter / np.nanmedian(th_sure), 2)
        hip = np.c_[np.full(len(rows), HX), np.full(len(rows), HY)]
        use = solid
        pinned = True
    else:
        hip = np.c_[c(f"hip_{s}_x"), c(f"hip_{s}_y")]
        use = solid & hip_sure
    r["hip_pinned"] = pinned
    r["usable_pct"] = round(100 * use.mean(), 1)

    # 3. is the limb geometry possible -- measured from the SAME hip the angle uses,
    #    because a ratio taken from the low-scoring raw hip would condemn a clip for
    #    the very noise the pinning removes.
    th = np.hypot(hip[:, 0] - c(f"knee_{s}_x"), hip[:, 1] - c(f"knee_{s}_y"))
    sh = np.hypot(c(f"ankle_{s}_x") - c(f"knee_{s}_x"), c(f"ankle_{s}_y") - c(f"knee_{s}_y"))
    m = use if use.sum() > 5 else solid
    ratio = float(np.nanmedian(sh[m] / th[m]))
    r["shank_over_thigh"] = round(ratio, 2)
    r["limb_plausible"] = bool(PLAUSIBLE[0] < ratio < PLAUSIBLE[1])

    if use.sum() < 20:
        r["verdict"] = "too few frames with a complete leg"
        return r

    knee = np.c_[c(f"knee_{s}_x"), c(f"knee_{s}_y")]
    ankle = np.c_[c(f"ankle_{s}_x"), c(f"ankle_{s}_y")]
    fv = medfilt(flexion(hip[use], knee[use], ankle[use]), 5)
    t = c("t_s")[use]
    p5, p95 = np.percentile(fv, 5), np.percentile(fv, 95)
    arc = p95 - p5
    prom = max(8.0, 0.25 * arc)
    tro, _ = find_peaks(-fv, prominence=prom, distance=8)
    pk, _ = find_peaks(fv, prominence=prom, distance=8)
    r.update({"p5": round(float(p5), 1), "p95": round(float(p95), 1), "arc": round(float(arc), 1),
              "n_extensions": int(len(tro)), "n_flexions": int(len(pk)),
              "extension_ends": np.round(fv[tro], 1).tolist(),
              "flexion_ends": np.round(fv[pk], 1).tolist()})
    if len(tro) >= 3 and len(pk) >= 3:
        r["rep_spread_extension"] = round(float(np.std(fv[tro])), 1)
        r["rep_spread_flexion"] = round(float(np.std(fv[pk])), 1)
    r["_trace"] = (t.tolist(), fv.tolist())

    if r["legs_merged"]:
        r["verdict"] = ("both chains on one leg -- the arc belongs to the leg that did not move")
    elif not r["limb_plausible"]:
        thigh_short = r["shank_over_thigh"] > PLAUSIBLE[1]
        r["verdict"] = ("hip misplaced or limb foreshortened -- the thigh is "
                        + ("far shorter" if thigh_short else "far longer")
                        + " than the shank, so this is not the shape of a leg")
    else:
        r["verdict"] = "measurable"
    return r


def main():
    paths = sorted(KP.glob("*_kpts.csv"))
    if not paths:
        raise SystemExit(f"no keypoints in {KP}")
    out = [analyse(p) for p in paths]

    print(f"{KP.name}, confidence floor {CONF}"
          + ("  (nothing gated on confidence; geometry decides)" if CONF <= 0 else "")
          + "\n")
    w = 26
    print(f"{'clip':<{w}}{'view':>6}{'leg':>4}{'merged':>8}{'ratio':>7}"
          f"{'hip ok':>8}{'used':>7}{'arc':>7}{'reps':>6}  verdict")
    print("-" * 120)
    for r in out:
        print(f"{r['clip']:<{w}}{r['view']:>6}{r.get('leg_used','--'):>4}"
              f"{('YES' if r.get('legs_merged') else 'no'):>8}"
              f"{r.get('shank_over_thigh','--'):>7}"
              f"{str(r.get('hip_confident_pct','--'))+'%':>8}"
              f"{str(r.get('usable_pct','--'))+'%':>7}"
              f"{r.get('arc','--'):>7}{r.get('n_extensions','--'):>6}  {r['verdict']}")

    good = [r for r in out if r["verdict"] == "measurable" and "rep_spread_extension" in r]
    print()
    for r in good:
        print(f"{r['clip']}: {r['n_extensions']} extensions, {r['n_flexions']} flexions. "
              f"Straightest {r['p5']}°, most bent {r['p95']}°.")
        print(f"   rep-to-rep spread: {r['rep_spread_extension']}° at the straight end, "
              f"{r['rep_spread_flexion']}° at the bent end")
        if r.get("hip_pinned"):
            print(f"   hip pinned (model sure in only {r['hip_confident_pct']}% of frames; "
                  f"those frames scatter {r.get('hip_pin_scatter_thighs')} of a thigh)")

    fig, axes = plt.subplots(len(out), 1, figsize=(10, 2.3 * len(out)), squeeze=False, sharex=False)
    for ax, r in zip(axes[:, 0], out):
        if "_trace" in r:
            t, fv = r["_trace"]
            colour = "#1f77b4" if r["verdict"] == "measurable" else "#b30000"
            ax.plot(t, fv, lw=1.5, color=colour)
            ax.set_ylabel("flexion (deg)", fontsize=8)
        else:
            ax.text(0.5, 0.5, "no angle", transform=ax.transAxes, ha="center", va="center",
                    color="#b30000")
        ax.set_title(f"{r['clip']}  —  {r['verdict']}", fontsize=9,
                     color="black" if r["verdict"] == "measurable" else "#b30000")
        ax.grid(alpha=0.25)
    axes[-1, 0].set_xlabel("time in clip (s)")
    fig.tight_layout()
    RES.mkdir(parents=True, exist_ok=True)
    fig.savefig(RES / f"pilot_t1_report_{KP.name}.png", dpi=140)

    for r in out:
        r.pop("_trace", None)
    (RES / f"pilot_t1_report_{KP.name}.json").write_text(json.dumps(out, indent=1))
    print(f"\nwrote {RES / f'pilot_t1_report_{KP.name}.json'} "
          f"and {RES / f'pilot_t1_report_{KP.name}.png'}")


if __name__ == "__main__":
    sys.exit(main())
