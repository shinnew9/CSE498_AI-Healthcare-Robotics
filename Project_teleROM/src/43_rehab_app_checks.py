#!/usr/bin/env python
"""43 - E3 on the app's own checks: does the app refuse the clips it would measure wrongly?

src/24 ran the FIRST version of the checks (src/gate.py, four checks) on REHAB24-6 and found
that check 3, "both legs in one place", refused the best clips. The app has since moved on:
measure() in app/index.html runs its own set, with the legs check judged at the moment the legs
are furthest apart, a torso check, and the patient naming the knee (v31). This is that set,
ported line for line, run on the app's own model (MediaPipe, src/42), with the dataset's
target leg standing in for the knee the patient names.

What carries over from measure(), with the same thresholds:
  joint out     fewer than MIN_FRAMES frames with hip, knee and ankle all inside the picture
  torso         median hip-to-shoulder lean (the straighter side) over TORSO_TILT
  proportion    median shank/thigh of the named leg outside PLAUSIBLE
  legs apart    95th percentile ankle gap under MERGE_FRAC of a thigh
  moved         arc (5th-95th, after a 5-frame median filter) under MIN_ARC
  cropped       under 90% of frames in shot -- a warning in the app, never a refusal

  guessed hip   (v34) facing, but the upper body cut off in at least half of all frames: the
                hip gap is then a guess, and the refusal is given as the upper body instead.
  facing        (v33) median gap between the two hips over FACING_FRAC of a thigh.
                The first run of this script showed the five checks above let two in
                three front views through; the hip gap separated the views cleanly on
                these clips and on the home videos, so it was added to the app.
                Its threshold was chosen looking at these same clips.

What does not carry over, and why:
  - "more than one repetition": every lab clip here IS one repetition, cut by the dataset.
  - the seated window: lunges and squats are standing; there is no walk to a chair to trim.
So five of the app's six refusing checks are tested (six of seven since v33), on standing exercises, not the seated knee
extension the app is built for.

    ./rom/bin/python src/43_rehab_app_checks.py
    -> results_full/rehab_app_checks.csv
"""
from __future__ import annotations
import csv, importlib.util, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("m24", ROOT / "src/24_rehab_measure.py")
m24 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m24)

KP = ROOT / "data/raw/REHAB24-6/keypoints_mediapipe"
OUT = ROOT / "results_full/rehab_app_checks.csv"

# app/index.html, v32
MARGIN_PX, MERGE_FRAC, PLAUSIBLE = 20, 0.30, (0.55, 1.75)
MIN_FRAMES, MIN_ARC, TORSO_TILT = 20, 15, 60
FACING_FRAC = 0.30   # added to the app (v33) after the first run of this script; see below


def pts(rows, j, s):
    return np.array([[float(r[f"{j}_{s}_x"]), float(r[f"{j}_{s}_y"])] for r in rows])


def flex(h, k, a):
    u, v = h - k, a - k
    c = (u * v).sum(-1) / np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-9)
    return 180 - np.degrees(np.arccos(np.clip(c, -1, 1)))


def medfilt5(x):
    p = np.pad(x, 2, mode="edge")
    return np.array([np.median(p[i:i + 5]) for i in range(len(x))])


def tilt(sh, hp):
    return np.degrees(np.arctan2(np.abs(sh[:, 0] - hp[:, 0]), hp[:, 1] - sh[:, 1]))


def app_checks(rows, side, W, H):
    o = "R" if side == "L" else "L"
    g = {j: pts(rows, j, side) for j in ("hip", "knee", "ankle", "shoulder")}
    h = {j: pts(rows, j, o) for j in ("hip", "knee", "ankle", "shoulder")}
    thigh = np.median(np.r_[np.linalg.norm(g["hip"] - g["knee"], axis=1),
                            np.linalg.norm(h["hip"] - h["knee"], axis=1)])
    r = {}
    gap = np.linalg.norm(g["ankle"] - h["ankle"], axis=1)
    r["separation"] = round(float(np.percentile(gap, 95) / thigh), 2)
    r["legs_apart"] = bool(np.percentile(gap, 95) >= MERGE_FRAC * thigh)
    inside = lambda p: (p[:, 0] > MARGIN_PX) & (p[:, 0] < W - MARGIN_PX) & (p[:, 1] > MARGIN_PX) & (p[:, 1] < H - MARGIN_PX)
    whole = inside(g["hip"]) & inside(g["knee"]) & inside(g["ankle"])
    r["in_shot"] = round(float(whole.mean()), 2)
    r["cropped"] = bool(whole.mean() < 0.90)
    r["joint_out"] = bool(whole.sum() < MIN_FRAMES)
    if r["joint_out"]:
        return r
    sel = {k: v[whole] for k, v in g.items()}; oth = {k: v[whole] for k, v in h.items()}
    tl = np.minimum(tilt(sel["shoulder"], sel["hip"]), tilt(oth["shoulder"], oth["hip"]))
    hips = np.linalg.norm(sel["hip"] - oth["hip"], axis=1) / thigh
    r["hip_gap"] = round(float(np.median(hips)), 2)
    r["side_on"] = bool(np.median(hips) <= FACING_FRAC)
    r["tilt"] = round(float(np.median(tl)), 1)
    r["torso_seen"] = bool(np.median(tl) <= TORSO_TILT)
    # v34: a wide hip gap with the upper body cut off in most of the recording is a guessed
    # hip, not a person facing the camera. The app then refuses for the upper body instead.
    tl_all = np.minimum(tilt(g["shoulder"], g["hip"]), tilt(h["shoulder"], h["hip"]))
    r["cut_share"] = round(float((tl_all > TORSO_TILT).mean()), 2)
    r["hip_guessed"] = bool(not r["side_on"] and r["torso_seen"] and r["cut_share"] >= 0.5)
    if r["hip_guessed"]:
        r["torso_seen"] = False
    ratio = np.linalg.norm(sel["knee"] - sel["ankle"], axis=1) / np.maximum(np.linalg.norm(sel["hip"] - sel["knee"], axis=1), 1e-9)
    r["ratio"] = round(float(np.median(ratio)), 2)
    r["plausible"] = bool(PLAUSIBLE[0] < np.median(ratio) < PLAUSIBLE[1])
    fv = medfilt5(flex(sel["hip"], sel["knee"], sel["ankle"]))
    r["arc_app"] = round(float(np.percentile(fv, 95) - np.percentile(fv, 5)), 2)
    r["moved"] = bool(r["arc_app"] >= MIN_ARC)
    return r


def main():
    reps = list(csv.DictReader(m24.GT.open()))
    meta = {json.loads(l)["clip_id"]: json.loads(l)["meta"] for l in m24.CLIPS.read_text().splitlines() if l.strip()}
    cache, sizes, out = {}, {}, []
    for r in reps:
        for cam, suffix in m24.CAMS.items():
            cid = f"{r['video_id']}-{cam}-rep{r['rep']}"
            f = KP / f"{r['video_id']}-{cam}.csv"
            if not f.exists():
                continue
            if f not in cache:
                cache[f] = list(csv.DictReader(f.open()))
                sizes[f] = m24.size_of(m24.VID / f"Ex{r['exercise_id']}" / f"{r['video_id']}{suffix}")
            rows = [x for x in cache[f] if int(r["first_frame"]) <= int(x["frame"]) <= int(r["last_frame"])]
            if len(rows) < 8:
                continue
            W, H = sizes[f]
            c = app_checks(rows, r["target_leg"], W, H)
            refused = [k for k, bad in (("joint_out", c["joint_out"]), ("torso", not c.get("torso_seen", True)),
                                         ("facing", not c.get("side_on", True)),
                                         ("proportion", not c.get("plausible", True)),
                                         ("legs_apart", not c["legs_apart"]), ("moved", not c.get("moved", True))) if bad]
            arc_true = float(r["arc_true"])
            row = {"clip_id": cid, "exercise": r["exercise"], "person_id": r["person_id"],
                   "orientation": meta.get(cid, {}).get("orientation", ""), "target_leg": r["target_leg"],
                   "n_frames": len(rows), "arc_true": round(arc_true, 2), **c,
                   "abs_err": round(abs(c["arc_app"] - arc_true), 2) if "arc_app" in c else "",
                   "decision": "refuse" if refused else "measure", "refused_by": "|".join(refused)}
            out.append(row)
    keys = []
    for row in out:
        keys += [k for k in row if k not in keys]
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(out)
    print(f"wrote {OUT} ({len(out)} clip-views)")

    def line(name, s):
        e = np.array([x["abs_err"] for x in s if x["abs_err"] != ""], float)
        if len(e) == 0:
            print(f"  {name:28s} n={len(s):4d}"); return
        print(f"  {name:28s} n={len(s):4d}  median {np.median(e):5.1f}  within5 {100*(e<=5).mean():3.0f}%  over10 {100*(e>10).mean():3.0f}%")
    for o in ("side", "half-profile", "front", None):
        s = [x for x in out if o is None or x["orientation"] == o]
        print(o or "ALL")
        line("all", s)
        line("app measures", [x for x in s if x["decision"] == "measure"])
        line("app refuses", [x for x in s if x["decision"] == "refuse"])
    import collections
    print("refused by:", collections.Counter(k for x in out for k in x["refused_by"].split("|") if k))
    for ex in ("leg lunge", "squats"):
        s = [x for x in out if x["exercise"] == ex]
        print(ex, collections.Counter(k for x in s for k in x["refused_by"].split("|") if k), "of", len(s))


if __name__ == "__main__":
    main()
