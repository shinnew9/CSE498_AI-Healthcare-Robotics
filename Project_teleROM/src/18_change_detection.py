"""18 - F3: can a between-visit change be told from measurement noise?
(F3 here is the proposal's numbering. In the app and the deck since 2026-12-05 this is F4, History;
 F3 is now the clinician call.)

No dataset available here contains the same person on two occasions -- all 30 IntelliRehabDS
subjects have exactly one session, and UI-PRMD likewise -- so F3 cannot be measured as designed.
It can, however, be *bounded*, and the bound turns out to answer the clinical question outright.

Two things are computed, and neither invents a rubric.

**Minimum detectable change.** The standard clinical quantity: MDC95 = 1.96 * sqrt(2) * SEM,
where SEM is the standard deviation of the measurement error and the sqrt(2) is because a change
is a difference of two measurements. If MDC95 exceeds the change a clinician cares about, no
decision rule can help -- the question is settled before any detector is built.

**The failure mode F3 exists to prevent**, simulated exactly. The patient films the next visit
from a different angle. True change is zero *by construction* -- it is the same recording -- so
every reported change is a false alarm. Pairing the same recording across two camera azimuths
gives that set without assuming anything.

Usage: ./rom/bin/python src/18_change_detection.py data/raw/UI-PRMD/Movements/Kinect results_full
"""
import sys, os, json, itertools, collections
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import uiprmd_common as U

ROOT   = sys.argv[1] if len(sys.argv) > 1 else "data/raw/UI-PRMD/Movements/Kinect"
OUTDIR = sys.argv[2] if len(sys.argv) > 2 else "results_full"
HGB = dict(max_iter=400, learning_rate=.06, random_state=0)
CLINICAL_CHANGE = (5.0, 15.0)   # degrees of knee ROM that matter in rehabilitation

d = U.build(ROOT)
kn = np.char.startswith(d['joint'], 'knee')
X   = np.hstack([d['X'][kn], d['Xsign'][kn]])
grp = d['subject'][kn]
r2, r3 = d['rom2'][kn], d['rom3'][kn]
az, mov, jnt = d['azimuth'][kn], d['movement'][kn], d['joint'][kn]
signed = r2 - r3
err = np.abs(signed)

pe = np.zeros(len(err))
for tr, te in GroupKFold(n_splits=5).split(X, err, grp):
    pe[te] = HistGradientBoostingRegressor(**HGB).fit(X[tr], err[tr]).predict(X[te])
order = np.argsort(pe)

print(f"knee views {len(err)}, subjects {len(set(grp))}\n")
print("### 1. minimum detectable change")
print("MDC95 = 1.96 * sqrt(2) * SEM   — the smallest change distinguishable from noise\n")
print(f"{'gate accepts':>14}{'n':>7}{'SEM':>9}{'MDC95':>10}   {'detects a 5-15 deg gain?':>26}")
print("-"*68)
mdc_rows = []
for k in (100, 40, 20, 10, 5):
    n = max(1, int(len(err)*k/100)); i = order[:n]
    sem = float(signed[i].std(ddof=1)); mdc = 1.96*np.sqrt(2)*sem
    ok = "yes" if mdc <= CLINICAL_CHANGE[1] else "no"
    print(f"{k:>13}%{n:>7}{sem:8.1f}d{mdc:9.1f}d   {ok:>26}")
    mdc_rows.append(dict(accept=k, sem=sem, mdc95=float(mdc)))
best = min(mdc_rows, key=lambda r: r['mdc95'])
print(f"\nBest attainable MDC95: {best['mdc95']:.0f} deg, accepting {best['accept']}% of clips.")
print(f"Clinically meaningful knee change: {CLINICAL_CHANGE[0]:.0f}-{CLINICAL_CHANGE[1]:.0f} deg.")
print("The bound exceeds the target by a factor of about "
      f"{best['mdc95']/CLINICAL_CHANGE[1]:.1f}.")

print("\n\n### 2. the failure mode F3 exists to prevent")
print("Same recording, two camera angles. True change is zero by construction, so every")
print("reported change is a false alarm.\n")

# index rows by (subject, movement, joint) -> {azimuth: row index}
groups = collections.defaultdict(dict)
for i in range(len(err)):
    groups[(grp[i], mov[i], jnt[i])][int(az[i])] = i

pairs = []
for g, byaz in groups.items():
    for a, b in itertools.combinations(sorted(byaz), 2):
        ia, ib = byaz[a], byaz[b]
        pairs.append((ia, ib, abs(((a-b+90) % 180) - 90)))
pairs = np.array(pairs)
ia, ib, dsep = pairs[:,0].astype(int), pairs[:,1].astype(int), pairs[:,2]
delta = np.abs(r2[ia] - r2[ib])          # the change the system would report
print(f"zero-change pairs: {len(pairs)}")
print(f"reported change: median {np.median(delta):.1f}d  mean {delta.mean():.1f}d  "
      f"p95 {np.percentile(delta,95):.1f}d  max {delta.max():.1f}d\n")

acc = np.zeros(len(err), bool)
n10 = max(1, int(len(err)*0.10)); acc[order[:n10]] = True
both = acc[ia] & acc[ib]
print(f"{'decision rule':>34}{'false alarms, all pairs':>26}{'both clips accepted':>22}")
print("-"*82)
rows = []
for thr, lab in ((5.0, "report change if > 5 deg"),
                 (10.0, "report change if > 10 deg"),
                 (15.0, "report change if > 15 deg"),
                 (best['mdc95'], f"report change if > MDC95 ({best['mdc95']:.0f} deg)")):
    fa_all = 100*(delta > thr).mean()
    fa_acc = 100*(delta[both] > thr).mean() if both.sum() else float('nan')
    print(f"{lab:>34}{fa_all:24.0f}%{fa_acc:21.0f}%")
    rows.append(dict(rule=lab, threshold=float(thr), fa_all=float(fa_all), fa_accepted=float(fa_acc)))
print(f"\n(both-accepted set: {both.sum()} of {len(pairs)} pairs, gate at 10% acceptance)")

print("\n### how the false alarm depends on how much the camera moved between visits")
print(f"{'camera moved':>14}{'n':>8}{'median reported change':>26}{'false alarm at 15 deg':>24}")
print("-"*74)
for lo, hi in [(-1,10),(10,30),(30,50),(50,70),(70,91)]:
    m = (dsep > lo) & (dsep <= hi)
    if m.sum() < 20: continue
    print(f"{f'{max(lo,0)}-{hi} deg':>14}{m.sum():8d}{np.median(delta[m]):24.1f}d"
          f"{100*(delta[m] > 15).mean():23.0f}%")

json.dump(dict(mdc=mdc_rows, best_mdc95=best['mdc95'], clinical=CLINICAL_CHANGE,
               n_pairs=int(len(pairs)), false_alarm=rows),
          open(os.path.join(OUTDIR, 'change_detection.json'), 'w'), indent=1)
print(f"\nsaved -> {OUTDIR}/change_detection.json")
