#!/usr/bin/env python
"""Answer "is this take usable?" in under a minute, while the chair is still there.

docs/SHOOT-2026-11-29.md lists five framing checks that the 2026-11-15 shoot failed.
Four of them can be read straight off the keypoints, so there is no reason to make
a person squint at a preview and guess. This samples a few dozen frames spread over
the clip, runs YOLOv8n-Pose on them, and prints a verdict per take.

It is deliberately NOT the measurement. It decides whether a full run is worth doing:

    rom/bin/python src/28_framing_check.py data/raw/pilot_t1/video
    rom/bin/python src/28_framing_check.py clip.MOV --trim 4,22 --samples 60

A take that comes back "reshoot" should be reshot before the setup is torn down.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VIDEO_EXT = {".mov", ".mp4", ".m4v", ".avi", ".mkv"}

MARGIN_PX = 20          # same border as src/gate.py
TIGHT_FRAC = 0.03       # within 3% of an edge is "about to leave"
MERGE_FRAC = 0.25       # same as src/gate.py
MIN_CONF = 0.5          # YOLO probabilities


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def knee_angle(hip, knee, ankle):
    """Flexion in degrees: 0 = straight leg, larger = more bent."""
    a = hip - knee
    b = ankle - knee
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    cos = (a * b).sum(-1) / np.maximum(na * nb, 1e-9)
    return 180.0 - np.degrees(np.arccos(np.clip(cos, -1, 1)))


def r1(v):
    """round() on a numpy scalar returns a numpy scalar, which json refuses."""
    return round(float(v), 1)


def check(name, kp, conf, W, H, hdr):
    """kp (n,17,2), conf (n,17). Returns a dict of findings and a verdict."""
    out = {"clip": name, "frames_scored": int(len(kp)), "size": f"{W}x{H}",
           "hdr": bool(hdr), "problems": [], "notes": []}
    if len(kp) < 8:
        out["problems"].append(("no_person", f"a person was found in only {len(kp)} "
                                             "sampled frames"))
        out["verdict"] = "reshoot"
        return out

    legs = {"left": [11, 13, 15], "right": [12, 14, 16]}
    arcs, poss = {}, {}
    for side, idx in legs.items():
        pos = kp[:, idx, :]
        poss[side] = pos
        ang = knee_angle(pos[:, 0], pos[:, 1], pos[:, 2])
        arcs[side] = float(np.percentile(ang, 95) - np.percentile(ang, 5))

    # The exercised leg is the one that actually moves.
    side = max(arcs, key=arcs.get)
    other = "right" if side == "left" else "left"
    idx = legs[side]
    pos, oth = poss[side], poss[other]
    c = conf[:, idx]
    out["leg"] = side
    out["arc_deg"] = r1(arcs[side])
    out["arc_other_leg_deg"] = r1(arcs[other])

    # 1 + 2. Does the whole hip-knee-ankle chain stay in frame, and which edge is tight?
    x, y = pos[..., 0], pos[..., 1]
    inside = ((x > MARGIN_PX) & (x < W - MARGIN_PX)
              & (y > MARGIN_PX) & (y < H - MARGIN_PX)).all(1)
    off = 1.0 - inside.mean()
    jnames = ["hip", "knee", "ankle"]
    if off > 0.02:
        per = [((x[:, j] > MARGIN_PX) & (x[:, j] < W - MARGIN_PX) &
                (y[:, j] > MARGIN_PX) & (y[:, j] < H - MARGIN_PX)).mean()
               for j in range(3)]
        worst = jnames[int(np.argmin(per))]
        out["problems"].append(
            ("joint_off_frame",
             f"the {worst} leaves the frame in {100 * off:.0f}% of sampled frames"))

    edges = {"left": x.min() / W, "right": (W - x.max()) / W,
             "top": y.min() / H, "bottom": (H - y.max()) / H}
    out["edge_margins"] = {k: r1(100 * v) for k, v in edges.items()}
    tight = sorted(k for k, v in edges.items() if v < TIGHT_FRAC)
    if tight and off <= 0.02:
        out["problems"].append(
            ("edge_tight",
             "the leg comes within a hair of the "
             + " and ".join(tight)
             + f" edge ({min(edges[k] for k in tight) * 100:.1f}% of the frame to spare)"))

    # 3. Are the two legs told apart?
    thigh = np.linalg.norm(pos[:, 0] - pos[:, 1], axis=-1)
    ref = float(np.median(thigh))
    d = np.linalg.norm(pos[:, 1:] - oth[:, 1:], axis=-1).mean(-1)
    merged = float((d < MERGE_FRAC * ref).mean())
    out["legs_merged_frac"] = round(float(merged), 3)
    if merged > 0.25:
        out["problems"].append(
            ("legs_merged",
             f"the tracker puts both legs in the same place in {100 * merged:.0f}% of "
             "frames, so one of the two traces is invented"))

    # 4. Is the frame spent on the leg?
    span_y = float(np.median(y.max(1) - y.min(1))) / H
    span_x = float(np.median(x.max(1) - x.min(1))) / W
    out["leg_spans_pct"] = {"height": r1(100 * span_y), "width": r1(100 * span_x)}
    waste = {"below the foot": edges["bottom"], "above the hip": edges["top"],
             "to the left": edges["left"], "to the right": edges["right"]}
    big = {k: v for k, v in waste.items() if v > 0.20}
    if big:
        worst_k = max(big, key=big.get)
        out["notes"].append(
            f"{100 * big[worst_k]:.0f}% of the frame is empty {worst_k} — resolution "
            "spent away from the knee, but the measurement still works")

    # 5. Confidence and HDR.
    low = float((c.min(-1) < MIN_CONF).mean())
    out["low_conf_frac"] = round(float(low), 3)
    if low > 0.20:
        out["problems"].append(
            ("low_confidence",
             f"the tracker is unsure where the leg is in {100 * low:.0f}% of frames"))
    if hdr:
        out["notes"].append("filmed in HDR — everything downstream has to tonemap first")

    if arcs[side] < 15:
        out["problems"].append(
            ("no_movement",
             f"the knee only moves {arcs[side]:.0f}° across the clip — either the reps "
             "are not in the trimmed window or the leg being tracked is the still one"))

    out["verdict"] = "reshoot" if out["problems"] else "usable"
    return out


def render(r):
    mark = {"usable": "OK  ", "reshoot": "BAD "}[r["verdict"]]
    L = [f"{mark}{r['clip']}  ({r['size']}, {r['frames_scored']} frames scored)"]
    if "leg" in r:
        L.append(f"      tracking the {r['leg']} leg; it moves {r['arc_deg']}° "
                 f"(other leg {r['arc_other_leg_deg']}°)")
        e = r["edge_margins"]
        L.append(f"      closest to an edge: left {e['left']}%  right {e['right']}%  "
                 f"top {e['top']}%  bottom {e['bottom']}%  of the frame")
    for code, detail in r["problems"]:
        L.append(f"      X [{code}] {detail}")
    for n in r["notes"]:
        L.append(f"      - {n}")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="clip files, or a directory of clips")
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--trim", default=None, metavar="START,END",
                    help="seconds; only meaningful with a single clip")
    ap.add_argument("--weights", default="yolov8n-pose.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    clips = []
    for p in a.paths:
        p = Path(p)
        if p.is_dir():
            clips += sorted(q for q in p.iterdir() if q.suffix.lower() in VIDEO_EXT)
        else:
            clips.append(p)
    if not clips:
        raise SystemExit("no video files found")

    p9 = load(ROOT / "src/09_pose_pilot.py", "p9")
    p26 = load(ROOT / "src/26_pose_yolo.py", "p26")
    pose = p26.Pose(a.weights, p26.pick_device(a.device), a.imgsz)
    trim = tuple(float(v) for v in a.trim.split(",")) if a.trim else None

    results = []
    for src in clips:
        W, H, fps, dur, hdr = p9.probe(src)
        total = max(int(round(dur * fps)), 1)
        if trim:
            total = max(int(round((trim[1] - trim[0]) * fps)), 1)
        want = set(np.linspace(0, total - 1, min(a.samples, total)).astype(int).tolist())

        kps, confs = [], []
        batch, idxs = [], []

        def flush():
            if not batch:
                return
            for det in pose.infer(batch):
                if det is not None:
                    _, kp, kc = det
                    kps.append(kp)
                    confs.append(kc)
            batch.clear()
            idxs.clear()

        for i, img in p9.frames(src, W, H, hdr, trim):
            if i not in want:
                continue
            batch.append(img.copy())
            idxs.append(i)
            if len(batch) >= 8:
                flush()
        flush()

        r = check(src.name, np.array(kps), np.array(confs), W, H, hdr)
        r["duration_s"] = round(float(dur), 2)
        r["fps"] = round(float(fps), 2)
        results.append(r)
        print(render(r), flush=True)

    bad = [r for r in results if r["verdict"] == "reshoot"]
    print(f"\n{len(results) - len(bad)} of {len(results)} takes usable.")
    if bad:
        print("reshoot before taking the setup down: "
              + ", ".join(r["clip"] for r in bad))

    out = Path(a.out) if a.out else ROOT / "results_full/framing_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
