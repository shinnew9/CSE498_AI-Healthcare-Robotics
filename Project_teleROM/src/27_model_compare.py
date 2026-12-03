#!/usr/bin/env python
"""Score the same 736 clip-views under each pose estimator and print one table.

Answers the question a reader of the deck will ask: do these conclusions depend
on which pose model was used? Runs src/24 (measure + gate) and src/25 (gate vs
VLM) once per keypoint directory, then puts the headline numbers side by side.

The confidence floor in src/gate.py is scale-dependent and has to match the
model: Keypoint R-CNN emits logits (floor 2.0), YOLOv8-Pose emits probabilities
(floor 0.5). Passing the wrong one makes the gate refuse everything.

    python src/27_model_compare.py
    -> results_full/model_compare.json  (+ per-model measure CSVs and h2h JSONs)
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/raw/REHAB24-6"
RES = ROOT / "results_full"
PY = str(ROOT / "rom/bin/python")
EXPECTED = 36   # 18 videos x 2 cameras

# label -> (keypoint dir, confidence floor for the gate)
MODELS = [
    ("Keypoint R-CNN (used in the report)", DATA / "keypoints",          2.0),
    ("YOLOv8n-Pose (what the protocol names)", DATA / "keypoints_yolov8n", 0.5),
    ("YOLOv8x-Pose (largest in that family)",  DATA / "keypoints_yolov8x", 0.5),
]


def run(cmd):
    print("  $", " ".join(str(c) for c in cmd[1:]), flush=True)
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if p.returncode:
        print(p.stdout[-3000:])
        print(p.stderr[-3000:])
        raise SystemExit(f"failed: {cmd}")
    return p.stdout


def main():
    rows = []
    for label, kp, floor in MODELS:
        n_csv = len(list(kp.glob("*.csv"))) if kp.exists() else 0
        if n_csv < EXPECTED:
            # A pose run still in flight leaves a half-filled directory. Scoring
            # it would compare 736 clip-views against a few hundred and read as
            # a model difference, so it is left out until it is complete.
            print(f"-- skipping {label}: {n_csv}/{EXPECTED} videos at {kp}")
            continue
        tag = kp.name
        meas = RES / f"rehab_measure__{tag}.csv"
        h2h = RES / f"rehab_headtohead__{tag}.json"
        print(f"\n== {label}  ({len(list(kp.glob('*.csv')))} videos, floor {floor})")
        run([PY, ROOT / "src/24_rehab_measure.py",
             "--kp-dir", kp, "--out", meas, "--min-kp", floor])
        run([PY, ROOT / "src/25_rehab_headtohead.py", "--meas", meas, "--out", h2h])
        d = json.loads(h2h.read_text())
        d["_label"] = label
        d["_tag"] = tag
        d["_measure_csv"] = str(meas)
        rows.append(d)

    if not rows:
        raise SystemExit("no keypoint directories found — has the pose run finished?")

    (RES / "model_compare.json").write_text(json.dumps(rows, indent=1))

    def line(title, fn, width=13):
        print(f"{title:<34}" + "".join(f"{fn(d):>{width}}" for d in rows))

    print("\n" + "=" * (34 + 13 * len(rows)))
    print(f"{'':<34}" + "".join(f"{d['_tag'].replace('keypoints', 'kp'):>13}"
                                for d in rows))
    print("=" * (34 + 13 * len(rows)))

    print("\n-- how good is the measurement --")
    line("side view, median error", lambda d: f"{d['by_view']['side']['median_err']}°")
    line("side view, within 5°", lambda d: f"{d['by_view']['side']['pct_good']}%")
    line("half-profile, median error",
         lambda d: f"{d['by_view']['half-profile']['median_err']}°")
    line("front view, median error", lambda d: f"{d['by_view']['front']['median_err']}°")
    line("all views, within 5° (base rate)", lambda d: f"{d['base_rate']}%")

    print("\n-- does the gate help or hurt --")
    line("gate lets through",
         lambda d: f"{d['systems']['geometric gate']['accept_rate']}%")
    line("  of those, within 5°",
         lambda d: f"{d['systems']['geometric gate']['precision']}%")
    line("vs letting everything through", lambda d: f"{d['base_rate']}%")
    line("gate keeps front views",
         lambda d: f"{d['by_view']['front']['gate_keeps']}%")
    line("gate keeps side views",
         lambda d: f"{d['by_view']['side']['gate_keeps']}%")
    line("clips refused for merged legs",
         lambda d: str(d['gate_reasons'].get('legs_merged', 0)))

    print("\n-- the zero-shot VLM, same clips --")
    line("VLM lets through",
         lambda d: f"{d['systems']['VLM zero-shot']['accept_rate']}%")
    line("  of those, within 5°",
         lambda d: f"{d['systems']['VLM zero-shot']['precision']}%")
    matched = "VLM at gate's accept rate"
    line("VLM at the gate's accept rate",
         lambda d: f"{d['systems'][matched]['precision']}%")

    print(f"\nwrote {RES / 'model_compare.json'}")
    print("per-model CSVs: " + ", ".join(Path(d["_measure_csv"]).name for d in rows))


if __name__ == "__main__":
    sys.exit(main())
