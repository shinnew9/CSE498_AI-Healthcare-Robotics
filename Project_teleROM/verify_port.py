#!/usr/bin/env python
"""Does the web app give the same answer as src/29?

`app/index.html` re-implements the measurement in JavaScript so it can run on a
phone. A second implementation is a second chance to be wrong, so this one is
transcribed straight back out of that JavaScript -- same thresholds, same order
of operations, same lack of a confidence gate -- and run over the MediaPipe
keypoints that src/29 already has an answer for.

It is not a copy of src/29. src/29 gates frames on the model's confidence; the
app does not, because that confidence was shown to be unusable on this footage.
So the two are expected to agree on the VERDICTS and to land within a degree or
two on the angles. A larger gap means the port drifted.

    rom/bin/python app/verify_port.py
"""
from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
KP = ROOT / "data/raw/pilot_t1/keypoints_mediapipe"
VID = ROOT / "data/raw/pilot_t1/video"

# --- the constants at the top of app/index.html -------------------------
MARGIN_PX = 20
MERGE_FRAC = 0.30
PLAUSIBLE = (0.55, 1.75)
MIN_FRAMES = 20
MIN_ARC = 15.0   # src/28: below this the knee did not do a repetition
ARC_MARGIN = 1.25  # how much more knee arc one leg needs before it decides the leg

# src/29's MOVER = 1.2 thigh-lengths of ankle travel is NOT used as a gate here.
# It is the right tool for picking which leg moved and the wrong one for deciding
# whether a take is measurable: an ankle swinging 1.2 thigh-lengths implies an arc
# of about 74 degrees, so it would throw out every range of motion below that --
# which is the whole clinically interesting range. Arc is gated directly instead.


def probe(clip: Path):
    spec = importlib.util.spec_from_file_location("p9", ROOT / "src/09_pose_pilot.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    W, H, fps, dur, hdr = m.probe(clip)
    return W, H


def flexion(hip, knee, ankle):
    a, c = hip - knee, ankle - knee
    cos = (a * c).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(c, axis=-1) + 1e-9)
    return 180.0 - np.degrees(np.arccos(np.clip(cos, -1, 1)))


def medfilt5(y):
    out = y.copy()
    for i in range(2, len(y) - 2):
        out[i] = np.median(y[i - 2:i + 3])
    return out


def peaks(y, prom, gap):
    """The prominence peak finder written in app/index.html."""
    cand = [i for i in range(1, len(y) - 1) if y[i] >= y[i - 1] and y[i] > y[i + 1]]
    kept = []
    for i in cand:
        l, lmin = i, y[i]
        while l > 0 and y[l - 1] <= y[i]:
            l -= 1
            lmin = min(lmin, y[l])
        r, rmin = i, y[i]
        while r < len(y) - 1 and y[r + 1] <= y[i]:
            r += 1
            rmin = min(rmin, y[r])
        if y[i] - max(lmin, rmin) >= prom:
            kept.append(i)
    kept.sort(key=lambda i: -y[i])
    out = []
    for i in kept:
        if all(abs(i - j) >= gap for j in out):
            out.append(i)
    return sorted(out)


def seated_window(rec, thigh):
    n = len(rec)
    if n < 60:
        return rec
    kx = np.array([f["L"]["knee"][0] for f in rec])
    ky = np.array([f["L"]["knee"][1] for f in rec])
    cx, cy = np.median(kx), np.median(ky)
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
    return rec if best[0] < 30 else rec[best[1]:best[2] + 1]


def load(path: Path):
    rows = list(csv.DictReader(path.open()))
    rec = []
    for r in rows:
        f = {"t": float(r["t_s"])}
        for s in ("L", "R"):
            f[s] = {j: np.array([float(r[f"{j}_{s}_x"]), float(r[f"{j}_{s}_y"])])
                    for j in ("hip", "knee", "ankle")}
        rec.append(f)
    return rec


def in_frame(p, W, H):
    return MARGIN_PX < p[0] < W - MARGIN_PX and MARGIN_PX < p[1] < H - MARGIN_PX


def measure(all_frames, W, H):
    r = {"ok": False}
    if len(all_frames) < MIN_FRAMES:
        return dict(r, fail="too short")

    def thighs(fs):
        return [np.linalg.norm(f[s]["hip"] - f[s]["knee"]) for f in fs for s in ("L", "R")]

    rec = seated_window(all_frames, float(np.median(thighs(all_frames))))
    r["frames"] = len(rec)
    r["seconds"] = round(rec[-1]["t"] - rec[0]["t"], 1)
    thigh = float(np.median(thighs(rec)))

    # The exercised leg is the one whose KNEE ANGLE moves (src/28's rule) in
    # preference to the one whose ankle travels furthest (src/29's) -- but the
    # knee angle hinges on the hip, so it only decides when the limb is
    # leg-shaped and when it separates the legs by a clear margin. Otherwise
    # ankle travel, which uses no hip at all, is the more robust answer.
    # Identical to src/29 as of 2026-11-30.
    travel, arcs, shapes = {}, {}, {}
    for s in ("L", "R"):
        hip = np.array([f[s]["hip"] for f in rec])
        knee = np.array([f[s]["knee"] for f in rec])
        ankle = np.array([f[s]["ankle"] for f in rec])
        x, y = ankle[:, 0], ankle[:, 1]
        travel[s] = float(np.hypot(np.percentile(x, 95) - np.percentile(x, 5),
                                   np.percentile(y, 95) - np.percentile(y, 5)) / thigh)
        fv = flexion(hip, knee, ankle)
        arcs[s] = float(np.percentile(fv, 95) - np.percentile(fv, 5))
        shapes[s] = float(np.nanmedian(np.linalg.norm(ankle - knee, axis=1)
                                       / (np.linalg.norm(hip - knee, axis=1) + 1e-9)))
    win = "L" if arcs["L"] >= arcs["R"] else "R"
    lose = "R" if win == "L" else "L"
    clear = (PLAUSIBLE[0] < shapes[win] < PLAUSIBLE[1]
             and arcs[win] >= ARC_MARGIN * max(arcs[lose], 1e-9))
    side = win if clear else ("L" if travel["L"] >= travel["R"] else "R")
    r["side"], r["travel"] = side, round(travel[side], 2)
    r["legBy"] = "knee arc" if clear else "ankle travel"

    # Told apart at their furthest, not on average: in a seated extension both
    # ankles genuinely meet under the chair at the bent end of every repetition,
    # so an average would condemn the exercise for doing what it is meant to do.
    gaps = np.array([np.linalg.norm(f["L"]["ankle"] - f["R"]["ankle"]) for f in rec])
    r["separation"] = round(float(np.percentile(gaps, 95)) / thigh, 2)
    r["legsApart"] = bool(np.percentile(gaps, 95) >= MERGE_FRAC * thigh)

    # Frames with a joint off the edge are dropped rather than held against the
    # take, as src/29 does. They cluster at full stretch, so a take that loses
    # many of them under-reports the straight end -- said out loud, not hidden.
    whole = [f for f in rec
             if all(in_frame(f[side][j], W, H) for j in ("hip", "knee", "ankle"))]
    r["inShot"] = round(len(whole) / len(rec), 3)
    r["cropped"] = r["inShot"] < 0.90
    if len(whole) < MIN_FRAMES:
        return dict(r, fail="left the frame", ok=False)
    rec = whole

    ratios = [np.linalg.norm(f[side]["knee"] - f[side]["ankle"]) /
              (np.linalg.norm(f[side]["hip"] - f[side]["knee"]) + 1e-9) for f in rec]
    r["ratio"] = round(float(np.median(ratios)), 2)
    r["plausible"] = bool(PLAUSIBLE[0] < r["ratio"] < PLAUSIBLE[1])

    t = np.array([f["t"] - rec[0]["t"] for f in rec])
    fv = medfilt5(flexion(np.array([f[side]["hip"] for f in rec]),
                          np.array([f[side]["knee"] for f in rec]),
                          np.array([f[side]["ankle"] for f in rec])))
    r["p5"], r["p95"] = float(np.percentile(fv, 5)), float(np.percentile(fv, 95))
    r["arc"] = round(r["p95"] - r["p5"], 1)

    fps = len(rec) / max(0.5, t[-1] - t[0])
    prom = max(8.0, 0.25 * (r["p95"] - r["p5"]))
    gap = max(4, round(fps * 0.5))
    bent = peaks(fv, prom, gap)
    straight = peaks(-fv, prom, gap)
    r["reps"] = min(len(bent), len(straight))
    if len(bent) >= 3:
        r["spreadBent"] = round(float(np.std(fv[bent])), 1)
        r["spreadStraight"] = round(float(np.std(fv[straight])), 1)

    r["moved"] = r["arc"] >= MIN_ARC
    r["ok"] = bool(r["moved"] and r["legsApart"] and r["plausible"] and r["reps"] >= 2)
    if not r["ok"]:
        r["fail"] = ("limb shape" if not r["plausible"] else
                     "legs merged" if not r["legsApart"] else
                     "nothing moved" if not r["moved"] else "too few reps")
    return r


def main():
    paths = sorted(KP.glob("*_kpts.csv"))
    if not paths:
        raise SystemExit(f"no MediaPipe keypoints in {KP} -- run src/31 first")

    hdr = (f"{'clip':<26}{'leg':>4}{'ratio':>7}{'sep':>6}{'travel':>8}"
           f"{'in shot':>9}{'arc':>7}{'reps':>6}  what the app would show")
    print(hdr)
    print("-" * len(hdr))
    for p in paths:
        clip = p.stem.replace("_kpts", "")
        vid = next((VID / f"{clip}{e}" for e in (".MOV", ".mov", ".mp4")
                    if (VID / f"{clip}{e}").exists()), None)
        if vid is None:
            print(f"{clip:<26}  (video missing, cannot know the frame size)")
            continue
        W, H = probe(vid)
        r = measure(load(p), W, H)
        shown = (f"{r['arc']}° over {r['reps']} reps" if r["ok"]
                 else f"no angle -- {r.get('fail', '?')}")
        print(f"{clip:<26}{r.get('side', '-'):>4}{r.get('ratio', '-'):>7}"
              f"{r.get('separation', '-'):>6}{r.get('travel', '-'):>8}"
              f"{str(round(100 * r.get('inShot', 0))) + '%':>9}"
              f"{r.get('arc', '-'):>7}{r.get('reps', '-'):>6}  {shown}")
        if r["ok"]:
            print(f"{'':<26}  straightest {r['p5']:.1f}°, most bent {r['p95']:.1f}°, "
                  f"rep spread {r.get('spreadStraight')}° / {r.get('spreadBent')}°")

    print("\nsrc/29 on the same keypoints said: FrameOut_RightVertical measurable, "
          "arc 51.3° over 5 reps (21.5° to 72.8°); every other clip not measurable.")


if __name__ == "__main__":
    sys.exit(main())
