#!/usr/bin/env python
"""Cut REHAB24-6 into per-repetition frame sets, one per camera.

Produces what the VLM is shown and what the head-to-head is indexed by. Each
repetition appears twice, once per camera, because the two cameras are
orthogonal: the same movement is simultaneously a good view and a bad one, and
that pairing is the whole point of the comparison.

    python src/22_rehab_frames.py            # all 368 reps x 2 cameras
    python src/22_rehab_frames.py --limit 20

Outputs
    data/raw/REHAB24-6/clips/<video>-<cam>-rep<N>/f0..f5.jpg
    results_full/rehab_clips.jsonl           one line per clip, for src/20

One ffmpeg decode per source video rather than one seek per frame: 36 decodes
instead of ~4,400 seeks.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/raw/REHAB24-6"
VID = DATA / "extracted_video"
CLIPS = DATA / "clips"
GT = ROOT / "results_full/rehab_knee_gt.csv"
OUT = ROOT / "results_full/rehab_clips.jsonl"

# Camera17 is landscape 1920x1080 and sees the subject as the orientation
# column says; Camera18 is portrait 1080x1920 and orthogonal to it.
CAMS = {"Camera17": "-Camera17-30fps.mp4",
        "Camera18": "-Camera18-30fps-transposed.mp4"}
N_FRAMES = 6
WIDTH = 512          # what the VLM sees; it is not measuring, only judging


def decode(path: Path, width: int):
    """Yield (index, HxWx3 uint8) for every frame, one ffmpeg pass."""
    probe = subprocess.run(["ffmpeg", "-i", str(path)], capture_output=True, text=True)
    import re
    vid = re.search(r"Video:.*", probe.stderr).group(0)
    m = re.search(r",\s(\d{3,5})x(\d{3,5})[\s,]", vid)
    W, H = int(m.group(1)), int(m.group(2))
    h = int(round(width * H / W));  h -= h % 2
    p = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale={width}:{h}",
         "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    n = width * h * 3
    i = 0
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        yield i, np.frombuffer(buf, np.uint8).reshape(h, width, 3)
        i += 1
    p.stdout.close(); p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="first N videos only")
    ap.add_argument("--width", type=int, default=WIDTH)
    a = ap.parse_args()

    from PIL import Image
    reps = list(csv.DictReader(GT.open()))
    print(f"{len(reps)} repetitions from {GT.name}")

    # group by (exercise, video) so each file is decoded once
    by_video = defaultdict(list)
    for r in reps:
        by_video[(r["exercise_id"], r["video_id"])].append(r)
    vids = sorted(by_video)
    if a.limit:
        vids = vids[:a.limit]

    CLIPS.mkdir(parents=True, exist_ok=True)
    records, missing = [], []
    for vi, (ex, vid) in enumerate(vids, 1):
        rs = by_video[(ex, vid)]
        for cam, suffix in CAMS.items():
            src = VID / f"Ex{ex}" / f"{vid}{suffix}"
            if not src.exists():
                missing.append(str(src))
                continue

            # which frame indices this camera needs, and where each one goes
            want: dict[int, list[tuple[str, int]]] = defaultdict(list)
            for r in rs:
                s, e = int(r["first_frame"]), int(r["last_frame"])
                idx = np.linspace(s, e, N_FRAMES).astype(int)
                key = f"{vid}-{cam}-rep{r['rep']}"
                for j, fi in enumerate(idx):
                    want[int(fi)].append((key, j))

            saved: dict[str, dict[int, str]] = defaultdict(dict)
            for i, img in decode(src, a.width):
                if i not in want:
                    continue
                im = Image.fromarray(img)
                for key, j in want[i]:
                    d = CLIPS / key
                    d.mkdir(exist_ok=True)
                    p = d / f"f{j}.jpg"
                    im.save(p, quality=88)
                    saved[key][j] = str(p)

            for r in rs:
                key = f"{vid}-{cam}-rep{r['rep']}"
                fr = [saved[key][j] for j in sorted(saved[key])]
                if not fr:
                    continue
                records.append({
                    "clip_id": key,
                    "frames": fr,
                    "meta": {
                        "video_id": vid, "cam": cam, "rep": int(r["rep"]),
                        "exercise": r["exercise"], "person_id": int(r["person_id"]),
                        "first_frame": int(r["first_frame"]),
                        "last_frame": int(r["last_frame"]),
                        # the view this camera has of the subject
                        "orientation": r["cam17_orientation"] if cam == "Camera17"
                                       else r["cam18_orientation"],
                        "target_leg": r["target_leg"],
                        "arc_true": float(r["arc_true"]),
                        "correctness": int(r["correctness"]),
                        "extra_person": int(r["extra_person_cam17"] if cam == "Camera17"
                                            else r["extra_person_cam18"]),
                        "lights_on": int(r["lights_on"]),
                    },
                })
        print(f"  [{vi}/{len(vids)}] Ex{ex} {vid}: {len(rs)} reps x 2 cameras",
              flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    print(f"\nwrote {OUT}  ({len(records)} clips)")
    if missing:
        print(f"missing {len(missing)} source videos, first few:")
        for m in missing[:5]:
            print("   ", m)

    import collections
    c = collections.Counter(r["meta"]["orientation"] for r in records)
    print("\nviews:", dict(c))
    print("the comparison rests on this: the same repetition appears as both "
          "a front view and a side view")


if __name__ == "__main__":
    main()
