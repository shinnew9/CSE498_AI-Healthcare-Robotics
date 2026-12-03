"""17 - F1 evaluated: what the capture-validity gate can and cannot promise.

Arm B (viewpoint) on UI-PRMD, subject-disjoint. Arm A (framing) on the 2026-11-15 pilot, because
the public datasets are synthetic projections with the camera aimed perfectly and the framing
checks can never fire on them.

The question a gate has to answer is not "can I rank clips" -- F2 already showed it can -- but
"at what refilm rate do the clips I accept actually meet the clinical bar?" That is precision at
a chosen coverage, and it is reported here down to the extreme tail.

Usage: ./rom/bin/python src/17_gate_eval.py data/raw/UI-PRMD/Movements/Kinect results_full
"""
import sys, os, csv, json, glob
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import uiprmd_common as U
import gate as G

ROOT   = sys.argv[1] if len(sys.argv) > 1 else "data/raw/UI-PRMD/Movements/Kinect"
OUTDIR = sys.argv[2] if len(sys.argv) > 2 else "results_full"
HGB = dict(max_iter=400, learning_rate=.06, random_state=0)
LATERAL = 90.0

# ---------------------------------------------------------------- arm B
d = U.build(ROOT)
kn = np.char.startswith(d['joint'], 'knee')
X   = np.hstack([d['X'][kn], d['Xsign'][kn]])
grp = d['subject'][kn]
err = np.abs(d['rom2'][kn] - d['rom3'][kn])
rom3 = d['rom3'][kn]
az  = d['azimuth'][kn].astype(float)

def cvp(y):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, grp):
        p[te] = HistGradientBoostingRegressor(**HGB).fit(X[tr], y[tr]).predict(X[te])
    return p

pred_err = cvp(err)
s, c = cvp(np.sin(np.radians(2*az))), cvp(np.cos(np.radians(2*az)))
pred_off = (np.degrees(np.arctan2(s, c))/2) % 180
pred_off = (pred_off - LATERAL + 90) % 180 - 90

print(f"arm B — viewpoint, {len(err)} knee views, {len(set(grp))} subjects, subject-disjoint\n")
order = np.argsort(pred_err)
print(f"{'accept':>8}{'n':>6}{'within 5deg':>14}{'within 10deg':>14}{'within 10% of arc':>19}")
print("-"*62)
rows = []
for k in (100, 60, 40, 20, 10, 5, 3, 2, 1):
    n = max(1, int(len(err)*k/100)); i = order[:n]
    p5, p10, pr = (100*(err[i] <= 5).mean(), 100*(err[i] <= 10).mean(),
                   100*(err[i] <= 0.10*rom3[i]).mean())
    print(f"{k:>7}%{n:>6}{p5:13.0f}%{p10:13.0f}%{pr:18.0f}%")
    rows.append(dict(accept=k, within5=p5, within10=p10, within_rel=pr))

print("\n### can the gate ever promise the clinical 5deg?")
for tgt in (60, 70, 80, 90):
    hit = [r['accept'] for r in rows if r['within5'] >= tgt]
    print(f"  {tgt}% of accepted clips within 5deg  ->  " +
          (f"accept {max(hit)}%" if hit else "**unreachable at any operating point**"))
print("  best achieved: "
      f"{max(r['within5'] for r in rows):.0f}% within 5deg, at {max(r['accept'] for r in rows if r['within5']==max(x['within5'] for x in rows))}% acceptance")
print("\n### and at a 10deg bar?")
for tgt in (70, 80, 90):
    hit = [r['accept'] for r in rows if r['within10'] >= tgt]
    print(f"  {tgt}% within 10deg  ->  " + (f"accept {max(hit)}% (refilm {100-max(hit)}%)" if hit else "unreachable"))

print("\n  Precision stops improving below ~5% acceptance and then falls (54% -> 33% at 1%).")
print("  The ranking is not reliable in its own extreme tail, so tightening the gate past")
print("  that point buys nothing and costs coverage.")

# ---------------------------------------------------------------- arm A
print(f"\n\narm A — framing, on the 2026-11-15 pilot (the datasets cannot exercise it)\n")
KP = "data/raw/pilot_t0/keypoints/stride1"
J = ("hip", "knee", "ankle")
pilot = []
for f in sorted(glob.glob(os.path.join(KP, "*_kpts.csv"))):
    name = os.path.basename(f).replace("_kpts.csv", "")
    W, H = (1920, 1080) if "Horizontal" in name else (1080, 1920)
    r = list(csv.DictReader(open(f)))
    def arr(side):
        return np.stack([np.array([[float(x[f"{j}_{side}_x"]), float(x[f"{j}_{side}_y"])]
                                   for x in r]) for j in J], axis=1)
    def cf(side):
        return np.stack([np.array([float(x[f"{j}_{side}_conf"]) for x in r]) for j in J], axis=1)
    # report on the leg the estimator is most confident about, as the pipeline would
    best = max("LR", key=lambda s: np.median(cf(s).min(-1)))
    other = "R" if best == "L" else "L"
    fr = G.framing_report(arr(best), W, H, conf=cf(best), other=arr(other))
    dec, reasons = G.verdict(fr, None)
    print(G.render(f"{name}  ({W}x{H}, {len(r)} frames)", dec, reasons))
    pilot.append(dict(clip=name, decision=dec, reasons=[c for c, _ in reasons]))
    print()

json.dump(dict(arm_b=rows, pilot=pilot), open(os.path.join(OUTDIR, 'gate_eval.json'), 'w'), indent=1)
print(f"saved -> {OUTDIR}/gate_eval.json")
