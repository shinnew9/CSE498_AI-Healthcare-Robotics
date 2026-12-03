"""05 - does UI-PRMD contain the knee flexion that IntelliRehabDS lacks?

UI-PRMD Kinect files store each joint's position RELATIVE to its parent (only the waist is
absolute), so forward kinematics with the per-joint Euler angles is needed before any angle
can be measured.  The data descriptor states a YXZ Euler triplet; that convention is the one
that reproduces anatomically plausible knee flexion here (a deep squat reaching ~120deg and
a sit-to-stand ~100deg, with the knee straight during the standing shoulder exercises).
The authors' own visualiser (github.com/aakash2016/ui-prmd-python) applies ZYX instead,
which yields an impossible ~165deg of flexion, so its convention is not used.

22-joint order: 1 Waist 2 Spine 3 Chest 4 Neck 5 Head 6 Head tip 7 L collar 8 L upper arm
9 L forearm 10 L hand 11 R collar 12 R upper arm 13 R forearm 14 R hand 15 L upper leg
16 L lower leg 17 L foot 18 L leg toes 19 R upper leg 20 R lower leg 21 R foot 22 R leg toes

Leg chain (0-indexed): waist 0 -> upper leg 14/18 -> lower leg 15/19 -> foot 16/20, with the
offset of each joint rotated by the chain accumulated through its parent's own Euler angles.

Knee flexion = 180 - angle(upper leg, lower leg, foot); 0deg = straight leg.

Usage: ./rom/bin/python src/05_uiprmd_knee_coverage.py data/raw/UI-PRMD/Movements results_full
"""
import sys, os, glob, csv
import numpy as np

ROOT = sys.argv[1]
OUT  = sys.argv[2] if len(sys.argv) > 2 else "results_full"
NKP = 22

MOVES = {1: "deep squat", 2: "hurdle step", 3: "inline lunge", 4: "side lunge",
         5: "sit to stand", 6: "standing active straight leg raise",
         7: "standing shoulder abduction", 8: "standing shoulder extension",
         9: "standing shoulder int-ext rotation", 10: "standing shoulder scaption"}
KNEE_MOVES = (1, 2, 3, 4, 5, 6)
STRAIGHT_LEG_MOVES = (7, 9, 10)       # standing shoulder work: the knee should read ~0deg

def euler_yxz(a):
    gx, by, az = a[..., 0], a[..., 1], a[..., 2]
    cx, sx = np.cos(gx), np.sin(gx); cy, sy = np.cos(by), np.sin(by); cz, sz = np.cos(az), np.sin(az)
    Z, O = np.zeros_like(cx), np.ones_like(cx)
    Rx = np.stack([O, Z, Z,  Z, cx, -sx,  Z, sx, cx], -1).reshape(*cx.shape, 3, 3)
    Ry = np.stack([cy, Z, sy,  Z, O, Z,  -sy, Z, cy], -1).reshape(*cy.shape, 3, 3)
    Rz = np.stack([cz, -sz, Z,  sz, cz, Z,  Z, Z, O], -1).reshape(*cz.shape, 3, 3)
    return Ry @ Rx @ Rz

def leg_joints(p, a):
    """Absolute positions of hip, knee and ankle for both legs. p,a: (frames,22,3), a in radians."""
    out = {}
    for side, (hip, knee, ankle) in (('L', (14, 15, 16)), ('R', (18, 19, 20))):
        c_hip   = euler_yxz(a[:, 0])                    # waist angles carry the pelvis
        P_hip   = np.einsum('fij,fj->fi', c_hip, p[:, hip]) + p[:, 0]
        c_knee  = c_hip @ euler_yxz(a[:, hip])
        P_knee  = np.einsum('fij,fj->fi', c_knee, p[:, knee]) + P_hip
        c_ankle = c_knee @ euler_yxz(a[:, knee])
        P_ankle = np.einsum('fij,fj->fi', c_ankle, p[:, ankle]) + P_knee
        out[side] = (P_hip, P_knee, P_ankle)
    return out

def angle(a, b, c):
    u, v = a - b, c - b
    cos = np.clip((u*v).sum(-1)/np.maximum(np.linalg.norm(u, axis=-1)*np.linalg.norm(v, axis=-1), 1e-9), -1, 1)
    return np.degrees(np.arccos(cos))

rows = []
for pp in sorted(glob.glob(os.path.join(ROOT, 'Kinect', 'Positions', '*_positions.txt'))):
    ap = pp.replace('Positions', 'Angles').replace('_positions', '_angles')
    if not os.path.exists(ap):
        continue
    p = np.loadtxt(pp); a = np.loadtxt(ap)
    n = min(len(p), len(a))
    p = p[:n].reshape(n, NKP, 3); a = np.radians(a[:n].reshape(n, NKP, 3))
    legs = leg_joints(p, a)
    b = os.path.basename(pp).split('_')
    mv, sb = int(b[0][1:]), int(b[1][1:])
    for side, (H, K, A) in legs.items():
        flex = 180.0 - angle(H, K, A)
        p5, p95 = np.percentile(flex, 5), np.percentile(flex, 95)
        rows.append(dict(movement=mv, movement_name=MOVES[mv], subject=sb, side='knee_'+side,
                         frames=n, ext_end=round(float(p5), 2), flex_end=round(float(p95), 2),
                         arc=round(float(p95-p5), 2), peak=round(float(flex.max()), 2)))

os.makedirs(OUT, exist_ok=True)
dst = os.path.join(OUT, 'uiprmd_knee_coverage.csv')
with open(dst, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"recordings: {len(rows)//2}   knee-sides: {len(rows)}   subjects: {len(set(r['subject'] for r in rows))}")
print(f"wrote {dst}\n")

print(f"{'mv':>3} {'movement':<36} {'n':>4} {'med ext-end':>12} {'med flex-end':>13} {'med arc':>9} {'max arc':>9}")
print("-" * 92)
for mv in sorted(MOVES):
    s = [r for r in rows if r['movement'] == mv]
    if not s: continue
    arc = np.array([r['arc'] for r in s])
    print(f"{mv:3d} {MOVES[mv]:<36} {len(s):4d} "
          f"{np.median([r['ext_end'] for r in s]):11.1f}d {np.median([r['flex_end'] for r in s]):12.1f}d "
          f"{np.median(arc):8.1f}d {arc.max():8.1f}d")

knee = np.array([r['arc'] for r in rows if r['movement'] in KNEE_MOVES])
print(f"\n### the six knee-loaded movements: n={len(knee)}  median arc {np.median(knee):.1f}deg  max {knee.max():.1f}deg")
for th in (20, 60, 90, 110, 120):
    print(f"  arc >= {th:3d}deg: {(knee>=th).sum():4d}  ({100*(knee>=th).mean():5.1f}%)")

z = [r['ext_end'] for r in rows if r['movement'] in STRAIGHT_LEG_MOVES]
print(f"\n### neutral-zero check on the standing shoulder exercises (knee should read 0deg)")
print(f"  n={len(z)}  median {np.median(z):.1f}deg  p25 {np.percentile(z,25):.1f}  p75 {np.percentile(z,75):.1f}  max {max(z):.1f}")
per = {}
for r in rows:
    if r['movement'] in STRAIGHT_LEG_MOVES:
        per.setdefault(r['subject'], []).append(r['ext_end'])
med = sorted((float(np.median(v)), s) for s, v in per.items())
print(f"  per-subject median offset: {med[0][0]:.1f}deg (s{med[0][1]:02d}) .. {med[-1][0]:.1f}deg (s{med[-1][1]:02d})   sd {np.std([m for m,_ in med]):.1f}deg")
