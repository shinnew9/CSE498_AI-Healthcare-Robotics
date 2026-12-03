#!/usr/bin/env python
"""Find every second of every clip in which a face is on screen.

Written because two earlier answers to this question were both wrong, in opposite
directions, and both came from asking a POSE model where the head is:

* `src/26` (YOLOv8-Pose) reported a face in only two of the eight clips. It had missed
  the head in the others: a COCO pose model scores head keypoints by how well it can
  place them, and a head at the frame edge or turned away scores low even while it is
  plainly in shot.
* `src/31` (MediaPipe Pose) reported a face in 11-75% of frames in all eight. A pose
  model emits all 33 landmarks whether or not they are visible and attaches a
  `visibility` it is happy to overstate, so that count is an upper bound, not a fact.

Neither is a face detector. This uses one -- MediaPipe's BlazeFace, short-range and
full-range models together, which answer the only question that matters here: is there
a face in this image, and where. A clip is scanned at full frame rate so a half-second
of face between reps cannot slip through a stride.

Output is the list of time windows to cut or mask before any clip leaves this machine,
and `results_full/face_scan.json` for the record.

    rom/bin/python src/32_face_scan.py data/raw/pilot_t1/video
    rom/bin/python src/32_face_scan.py data/raw/pilot_t1/video --save-frames
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results_full"
VIDEO_EXT = {".mov", ".mp4", ".m4v", ".avi", ".mkv"}
GAP_S = 0.5      # detections closer than this belong to the same window
PAD_S = 0.3      # widen every window by this much at both ends, for safety


def load_p9():
    spec = importlib.util.spec_from_file_location("p9", ROOT / "src/09_pose_pilot.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def windows(times, gap=GAP_S, pad=PAD_S, end=None):
    if not times:
        return []
    out = []
    a = last = times[0]
    for t in times[1:]:
        if t - last > gap:
            out.append((a, last))
            a = t
        last = t
    out.append((a, last))
    merged = []
    for a, b in out:
        a, b = max(0.0, a - pad), b + pad
        if end is not None:
            b = min(b, end)
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="clip files, or a directory of clips")
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--stride", type=int, default=1,
                    help="1 = every frame; a face can appear for well under a second")
    ap.add_argument("--save-frames", action="store_true",
                    help="write one detected frame per window, to check by eye")
    ap.add_argument("--out", default=str(RES / "face_scan.json"))
    a = ap.parse_args()

    import mediapipe as mp

    clips = []
    for p in a.paths:
        p = Path(p)
        clips += (sorted(q for q in p.iterdir() if q.suffix.lower() in VIDEO_EXT)
                  if p.is_dir() else [p])
    if not clips:
        raise SystemExit("no video files found")

    p9 = load_p9()
    fd = mp.solutions.face_detection
    results = []
    shots = RES / "face_frames"
    if a.save_frames:
        shots.mkdir(parents=True, exist_ok=True)

    # model_selection 0 is tuned for a face within about 2 m, 1 for further away.
    # Both are cheap and they miss different things, so run both and take the union.
    with fd.FaceDetection(model_selection=0, min_detection_confidence=a.min_conf) as near, \
            fd.FaceDetection(model_selection=1, min_detection_confidence=a.min_conf) as far:
        for src in clips:
            W, H, fps, dur, hdr = p9.probe(src)
            hits, best = [], {}
            for i, img in p9.frames(src, W, H, hdr, None):
                if i % a.stride:
                    continue
                t = i / fps
                conf = 0.0
                for det in (near, far):
                    r = det.process(np.ascontiguousarray(img))
                    if r.detections:
                        conf = max(conf, max(d.score[0] for d in r.detections))
                if conf >= a.min_conf:
                    hits.append(round(t, 2))
                    best[round(t, 2)] = (conf, i, img.copy() if a.save_frames else None)
            wins = windows(hits, end=dur)
            face_s = sum(b - a_ for a_, b in wins)
            r = {"clip": src.name, "duration_s": round(dur, 2),
                 "frames_with_a_face": len(hits),
                 "seconds_with_a_face": round(face_s, 1),
                 "share_of_clip_pct": round(100 * face_s / dur, 1) if dur else 0,
                 "windows_s": [[round(x, 2), round(y, 2)] for x, y in wins]}
            results.append(r)
            print(f"{src.name:<30} {len(wins):>2} window(s), {face_s:5.1f}s of "
                  f"{dur:5.1f}s ({r['share_of_clip_pct']:4.1f}%)")
            for x, y in wins:
                print(f"    {x:6.2f}s - {y:6.2f}s")
            if a.save_frames and hits:
                from PIL import Image
                for k, (x, y) in enumerate(wins):
                    mid = min((h for h in hits if x <= h <= y),
                              key=lambda h: abs(h - (x + y) / 2), default=None)
                    if mid is None or best[mid][2] is None:
                        continue
                    Image.fromarray(best[mid][2]).save(
                        shots / f"{src.stem}_w{k}_{mid:.2f}s.jpg", quality=80)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=1))
    clean = [r["clip"] for r in results if not r["windows_s"]]
    print(f"\nwrote {a.out}")
    print(f"clips with no face anywhere: {', '.join(clean) if clean else 'none'}")
    print("Every other clip needs those windows cut or masked (src/08_deidentify.py)")
    print("before it is published, shared or handed to anyone.")


if __name__ == "__main__":
    sys.exit(main())
