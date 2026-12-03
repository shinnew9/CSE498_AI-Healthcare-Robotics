"""04 - knee coverage.

Scans every recording and reports what knee motion IntelliRehabDS actually contains,
in clinical terms, so the project can say plainly which part of the post-surgical
range (roughly 0-120deg of flexion) the dataset does and does not cover.

Flexion is 180 - angle(Hip, Knee, Ankle): 0deg = leg straight, 90deg = seated right angle.
Per recording and per side we report the robust arc (p95-p5 of flexion) and the two
endpoints (p5 = extension end, p95 = flexion end), which is how a clinician states ROM.

Usage: ./rom/bin/python src/04_knee_coverage.py data/raw/IntelliRehabDS results_full
"""
import sys, os, glob, csv, collections
import numpy as np

ROOT = sys.argv[1]
OUT  = sys.argv[2] if len(sys.argv) > 2 else "results_full"
CAP  = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9

J = {n: i for i, n in enumerate("""SpineBase SpineMid Neck Head ShoulderLeft ElbowLeft WristLeft HandLeft
ShoulderRight ElbowRight WristRight HandRight HipLeft KneeLeft AnkleLeft FootLeft HipRight KneeRight
AnkleRight FootRight SpineShoulder HandTipLeft ThumbLeft HandTipRight ThumbRight""".split())}
SIDES = {"knee_L": ("HipLeft", "KneeLeft", "AnkleLeft"),
         "knee_R": ("HipRight", "KneeRight", "AnkleRight")}

def load(p):
    rows = []
    with open(p) as f:
        for line in f:
            v = line.strip().rstrip(',').split(',')
            if len(v) != 75:
                continue
            try:
                rows.append([float(x) for x in v])
            except ValueError:
                continue
    return np.asarray(rows, float).reshape(len(rows), 25, 3) if rows else None

def angle(a, b, c):
    u, v = a - b, c - b
    cos = np.clip((u * v).sum(-1) / np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-9), -1, 1)
    return np.degrees(np.arccos(cos))

files = sorted(glob.glob(os.path.join(ROOT, 'Simplified', '*.txt')))
rows, skipped = [], 0
for p in files[:CAP]:
    P = load(p)
    if P is None or len(P) < 20:
        skipped += 1
        continue
    b = os.path.basename(p)[:-4].split('_')
    subject, gesture, rep, correct, position = b[0], b[2], b[3], b[4], b[5]
    for nm, (a, bb, c) in SIDES.items():
        flex = 180.0 - angle(P[:, J[a]], P[:, J[bb]], P[:, J[c]])
        p5, p95 = np.percentile(flex, 5), np.percentile(flex, 95)
        rows.append(dict(subject=subject, gesture=gesture, rep=rep, correct=correct,
                         position=position, side=nm, frames=len(P),
                         ext_end=round(float(p5), 2), flex_end=round(float(p95), 2),
                         arc=round(float(p95 - p5), 2),
                         peak_flex=round(float(flex.max()), 2),
                         min_flex=round(float(flex.min()), 2)))

os.makedirs(OUT, exist_ok=True)
dst = os.path.join(OUT, 'knee_coverage.csv')
with open(dst, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print(f"recordings scanned: {len(files[:CAP])}   too short/unreadable: {skipped}   knee-sides: {len(rows)}")
print(f"wrote {dst}")

arc = np.array([r['arc'] for r in rows])
fend = np.array([r['flex_end'] for r in rows])
eend = np.array([r['ext_end'] for r in rows])

def band(v, edges, label):
    print(f"\n### {label}")
    for lo, hi in zip(edges, edges[1:] + [None]):
        m = (v >= lo) if hi is None else ((v >= lo) & (v < hi))
        tag = f">={lo}" if hi is None else f"{lo}-{hi}"
        print(f"  {tag:>9}deg  {m.sum():5d}  ({100*m.mean():5.1f}%)")

print(f"\narc (p95-p5 of flexion): min {arc.min():.1f}  p25 {np.percentile(arc,25):.1f}  median {np.median(arc):.1f}  p75 {np.percentile(arc,75):.1f}  max {arc.max():.1f}")
band(arc, [0, 5, 10, 20, 30, 60, 90], "how much knee motion is in a recording (arc)")
print(f"\nflexion endpoint (p95): median {np.median(fend):.1f}  max {fend.max():.1f}")
band(fend, [0, 30, 60, 90, 120], "how far the knee actually bends (flexion endpoint)")
print(f"\nextension endpoint (p5): median {np.median(eend):.1f}  min {eend.min():.1f}")

print("\n### arc by position")
by = collections.defaultdict(list)
for r in rows:
    by[r['position']].append(r['arc'])
for k in sorted(by, key=lambda k: -len(by[k])):
    v = np.array(by[k])
    print(f"  {k:12s} n={len(v):5d}  median arc {np.median(v):5.1f}deg  >=20deg {100*(v>=20).mean():5.1f}%")

print("\n### arc by gesture")
by = collections.defaultdict(list)
for r in rows:
    by[r['gesture']].append(r['arc'])
for k in sorted(by):
    v = np.array(by[k])
    print(f"  gesture {k}  n={len(v):5d}  median arc {np.median(v):5.1f}deg  >=20deg {100*(v>=20).mean():5.1f}%  median flex-end {np.median([r['flex_end'] for r in rows if r['gesture']==k]):5.1f}deg")

keep = arc >= 20
print(f"\nthe 02/03 filter (true 3D ROM >= 20deg) keeps {keep.sum()} of {len(arc)} knee-sides ({100*keep.mean():.1f}%)")
