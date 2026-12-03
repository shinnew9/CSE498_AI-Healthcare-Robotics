"""13 - the error budget of 02, re-run on UI-PRMD, where the knee reaches the clinical range.

Why this exists. 02 runs on IntelliRehabDS, whose knee arcs top out at 75.8 deg (median 27.8).
The project is about rehabilitation after knee surgery, roughly 0-120 deg. So every number in
the original error budget describes an angular range the project never operates in. UI-PRMD
does cover it: deep squat 4-128 deg, sit-to-stand 0-109 deg.

Same method as 02, deliberately unchanged so the two are comparable:
  * sweep a virtual camera in azimuth, 0-170 deg in 10 deg steps, about the subject's own
    vertical axis;
  * project through a pinhole (f = 700 px) and measure ROM in the 2D image as the 5th-95th
    percentile span of the joint angle;
  * define error against each recording's OWN best view, not against the sensor's frontal
    view, and fold the deviation to 0-90.

Three things had to be handled that 02 did not face:

1. **Forward kinematics.** UI-PRMD stores each joint relative to its parent, with only the
   waist absolute, plus a per-joint Euler triplet. Nothing can be measured before the chain is
   accumulated from the waist down. The convention is YXZ; the widely-copied GitHub visualiser
   uses ZYX and produces an impossible ~165 deg knee. The standing shoulder movements are the
   check: the knee must read ~0 there, and it does (see 05).

2. **Units.** UI-PRMD is in centimetres (shin 35.9, waist height 85.6), IntelliRehabDS in
   metres. Perspective projection is not scale-invariant, so the subject is converted to metres
   and placed at a fixed 3.0 m from the camera -- the distance IntelliRehabDS subjects sit at.
   Without this the amount of perspective distortion, and therefore the error, is arbitrary.

3. **Multiple repetitions per file.** UI-PRMD recordings run 700-4700 frames and contain
   several repetitions; IntelliRehabDS files hold one. A percentile span is unaffected by how
   many repetitions it covers, so no segmentation is needed.

Usage: ./rom/bin/python src/13_uiprmd_error_vs_viewpoint.py data/raw/UI-PRMD/Movements/Kinect results_full/uiprmd_error_vs_viewpoint.csv
"""
import sys, os, glob, csv, collections
import numpy as np

ROOT = sys.argv[1]
OUT  = sys.argv[2] if len(sys.argv) > 2 else "results_full/uiprmd_error_vs_viewpoint.csv"

# 0-indexed parents. 0 Waist 1 Spine 2 Chest 3 Neck 4 Head 5 HeadTip 6 Lcollar 7 Luarm
# 8 Lforearm 9 Lhand 10 Rcollar 11 Ruarm 12 Rforearm 13 Rhand 14 Luleg 15 Llleg 16 Lfoot
# 17 Ltoes 18 Ruleg 19 Rlleg 20 Rfoot 21 Rtoes
PAR = [-1,0,1,2,3,4, 2,6,7,8, 2,10,11,12, 0,14,15,16, 0,18,19,20]

ANGLES = {"knee_L":     (14, 15, 16),
          "knee_R":     (18, 19, 20),
          "elbow_L":    (7, 8, 9),
          "elbow_R":    (11, 12, 13),
          "shoulder_L": (14, 7, 8),
          "shoulder_R": (18, 11, 12)}

MOVES = {1:"deep squat", 2:"hurdle step", 3:"inline lunge", 4:"side lunge", 5:"sit to stand",
         6:"straight leg raise", 7:"shoulder abduction", 8:"shoulder extension",
         9:"shoulder int-ext rotation", 10:"shoulder scaption"}

CM_TO_M = 0.01
CAM_DIST = 3.0          # metres; IntelliRehabDS subjects sit 2.0-3.4 m from the Kinect
AZ = list(range(0, 180, 10))


def euler_yxz(a):
    gx, by, az = a[...,0], a[...,1], a[...,2]
    cx, sx = np.cos(gx), np.sin(gx); cy, sy = np.cos(by), np.sin(by); cz, sz = np.cos(az), np.sin(az)
    Z, O = np.zeros_like(cx), np.ones_like(cx)
    Rx = np.stack([O,Z,Z, Z,cx,-sx, Z,sx,cx], -1).reshape(*cx.shape,3,3)
    Ry = np.stack([cy,Z,sy, Z,O,Z, -sy,Z,cy], -1).reshape(*cy.shape,3,3)
    Rz = np.stack([cz,-sz,Z, sz,cz,Z, Z,Z,O], -1).reshape(*cz.shape,3,3)
    return Ry @ Rx @ Rz


def fk(p, a):
    """Parent-relative offsets + per-joint Euler angles -> absolute joint positions."""
    n = len(p)
    P = np.zeros((n, 22, 3)); M = np.zeros((n, 22, 3, 3))
    P[:, 0] = p[:, 0]; M[:, 0] = euler_yxz(a[:, 0])
    for j in range(1, 22):
        par = PAR[j]
        P[:, j] = np.einsum('fij,fj->fi', M[:, par], p[:, j]) + P[:, par]
        M[:, j] = M[:, par] @ euler_yxz(a[:, j])
    return P


def angle(a, b, c):
    u, v = a - b, c - b
    cos = np.clip((u*v).sum(-1)/np.maximum(np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1),1e-9),-1,1)
    return np.degrees(np.arccos(cos))


def rom(th):
    return float(np.percentile(th, 95) - np.percentile(th, 5))


def rot_y(P, deg, c):
    t = np.radians(deg); s, co = np.sin(t), np.cos(t)
    R = np.array([[co,0,s],[0,1,0],[-s,0,co]])
    return (P - c) @ R.T + c


def proj(P, f=700.0):
    z = np.maximum(P[...,2:3], 0.3)
    return np.concatenate([f*P[...,0:1]/z, f*P[...,1:2]/z], -1)


rows = []; best_az = collections.Counter(); n_used = 0
for pf in sorted(glob.glob(os.path.join(ROOT, 'Positions', '*_positions.txt'))):
    base = os.path.basename(pf).replace('_positions.txt', '')
    af = os.path.join(ROOT, 'Angles', base + '_angles.txt')
    if not os.path.exists(af):
        continue
    p = np.loadtxt(pf).reshape(-1, 22, 3) * CM_TO_M
    a = np.radians(np.loadtxt(af).reshape(-1, 22, 3))
    if len(p) < 20:
        continue
    P = fk(p, a)
    # put the subject CAM_DIST in front of the camera, standing on the same spot
    centre = P[:, 0].mean(0)
    P = P - centre + np.array([0.0, centre[1], CAM_DIST])
    centre = P[:, 0].mean(0)
    n_used += 1

    mv, sb = int(base[1:3]), int(base[5:7])
    cache = {az: proj(rot_y(P, az, centre)) for az in AZ}
    for nm, (i, j, k) in ANGLES.items():
        th3 = angle(P[:, i], P[:, j], P[:, k]); r3 = rom(th3)
        if r3 < 20:                      # this joint is not the one being exercised
            continue
        errs = {}
        for az in AZ:
            Q = cache[az]
            errs[az] = abs(rom(angle(Q[:, i], Q[:, j], Q[:, k])) - r3)
        bz = min(errs, key=errs.get); best_az[bz] += 1
        for az in AZ:
            dev = min(abs(az - bz), 180 - abs(az - bz))
            rows.append((sb, mv, MOVES.get(mv, '?'), nm, az, dev, round(r3, 3), round(errs[az], 4)))

os.makedirs(os.path.dirname(OUT) or '.', exist_ok=True)
with open(OUT, 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['subject','movement','movement_name','joint','azimuth','dev_from_best','rom_true','rom_abs_err'])
    w.writerows(rows)

print(f"recordings used: {n_used}   joint-recordings kept: {len(rows)//len(AZ)}   rows: {len(rows)}")

knee = [r for r in rows if r[3].startswith('knee')]
print(f"\n### knee joint-recordings: {len(knee)//len(AZ)}")
rt = np.array([r[6] for r in knee[::len(AZ)]])
if len(rt):
    print(f"    true knee ROM: median {np.median(rt):.1f}  p95 {np.percentile(rt,95):.1f}  max {rt.max():.1f}")

for label, sel in (("KNEE ONLY", knee), ("ALL JOINTS", rows)):
    by = collections.defaultdict(list)
    for r in sel: by[r[5]].append(r[7])
    print(f"\n### {label} — ROM error vs deviation from that recording's best view")
    print(f"{'deviation':>10} {'n':>6} {'mean':>8} {'median':>8} {'p95':>8}   {'<=5deg':>7} {'<=10deg':>8}")
    print("-"*62)
    for d in sorted(by):
        e = np.array(by[d])
        print(f"{d:>8}deg {len(e):>6} {e.mean():>7.1f}d {np.median(e):>7.1f}d {np.percentile(e,95):>7.1f}d   "
              f"{100*(e<=5).mean():>6.0f}% {100*(e<=10).mean():>7.0f}%")
