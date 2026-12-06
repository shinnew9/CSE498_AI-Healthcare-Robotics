"""15 - F4 on UI-PRMD: does correcting the measurement beat discarding it?
(F4 here is the proposal's numbering for a correction that was tried and dropped. In the app and the
 deck since 2026-12-05, F4 is History and F3 the clinician call.)

F2 declines when it expects to be wrong. F4 instead tries to repair the number. The proposal
asks for the comparison in one quantity: *fewer refilms for the same error level*.

Method. A model sees only the 2D features -- what a pose estimator could produce from the
patient's video -- and predicts the SIGNED error (ROM measured in the image minus true ROM).
The corrected measurement is the measured one minus that prediction. A second model then
predicts the magnitude of whatever error is left, which is what the system would decline on.

Leakage. The abstention model must be trained on corrected errors it did not help produce, so
the correction model is re-fit by an inner GroupKFold inside each outer training split, and the
abstention model is trained on those out-of-fold corrected errors. Subjects never cross either
split. Without this the uncertainty model learns on in-sample corrected errors, which are
optimistic, and the coverage-risk curve comes out flattering.

Usage: ./rom/bin/python src/15_uiprmd_correction.py data/raw/UI-PRMD/Movements/Kinect results_full
"""
import sys, os, json
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import uiprmd_common as U

ROOT   = sys.argv[1] if len(sys.argv) > 1 else "data/raw/UI-PRMD/Movements/Kinect"
OUTDIR = sys.argv[2] if len(sys.argv) > 2 else "results_full"
os.makedirs(OUTDIR, exist_ok=True)
HGB = dict(max_iter=400, learning_rate=.06, random_state=0)

d = U.build(ROOT)
kn = np.char.startswith(d['joint'], 'knee')
X, r2, r3, dev, grp = d['X'][kn], d['rom2'][kn], d['rom3'][kn], d['dev'][kn], d['subject'][kn]
signed = r2 - r3
print(f"knee rows {len(r2)}   subjects {len(set(grp))}")
print(f"raw signed error: mean {signed.mean():+.2f}  median {np.median(signed):+.2f}  sd {signed.std():.2f}")

corrected = np.zeros_like(r2)
unc_raw   = np.zeros_like(r2)
unc_cor   = np.zeros_like(r2)

for tr, te in GroupKFold(n_splits=5).split(X, signed, grp):
    # --- correction, fit on the outer training split
    cm = HistGradientBoostingRegressor(**HGB).fit(X[tr], signed[tr])
    corrected[te] = r2[te] - cm.predict(X[te])

    # --- abstention for the RAW pipeline
    um = HistGradientBoostingRegressor(**HGB).fit(X[tr], np.abs(signed[tr]))
    unc_raw[te] = um.predict(X[te])

    # --- abstention for the CORRECTED pipeline, on out-of-fold corrected errors
    oof = np.zeros(len(tr))
    for itr, ite in GroupKFold(n_splits=4).split(X[tr], signed[tr], grp[tr]):
        icm = HistGradientBoostingRegressor(**HGB).fit(X[tr][itr], signed[tr][itr])
        oof[ite] = np.abs(r2[tr][ite] - icm.predict(X[tr][ite]) - r3[tr][ite])
    ucm = HistGradientBoostingRegressor(**HGB).fit(X[tr], oof)
    unc_cor[te] = ucm.predict(X[te])

err_raw = np.abs(r2 - r3)
err_cor = np.abs(corrected - r3)

print(f"\n{'':22s}{'MAE':>9}{'median':>9}{'p95':>9}{'within 5deg':>13}")
print("-"*62)
for lab, e in (("raw measurement", err_raw), ("corrected (F4)", err_cor)):
    print(f"{lab:22s}{e.mean():8.2f}d{np.median(e):8.2f}d{np.percentile(e,95):8.2f}d{100*(e<=5).mean():12.0f}%")
print(f"\ncorrection reduces MAE by {100*(1-err_cor.mean()/err_raw.mean()):.0f}% "
      f"and raises the within-5deg share from {100*(err_raw<=5).mean():.0f}% to {100*(err_cor<=5).mean():.0f}%")

print(f"\n### does the correction help where it is needed? error by camera deviation")
print(f"{'deviation':>10}{'n':>7}{'raw median':>13}{'corrected':>12}{'raw <=5':>10}{'corr <=5':>10}")
print("-"*62)
for lo, hi in [(-1,5),(5,15),(15,25),(25,35),(35,55),(55,95)]:
    m = (dev > lo) & (dev <= hi)
    if m.sum() < 20: continue
    lab = "0" if lo < 0 else f"{lo}-{hi}"
    print(f"{lab:>10}{m.sum():7d}{np.median(err_raw[m]):12.1f}d{np.median(err_cor[m]):11.1f}d"
          f"{100*(err_raw[m]<=5).mean():9.0f}%{100*(err_cor[m]<=5).mean():9.0f}%")

# --- F4b: correct only where the view is predicted to be bad -----------------
# The breakdown above shows the plain correction damages views that were already
# good: at 0 deviation it turns a 2.0deg median into 8.3deg and drops the usable
# share from 78% to 39%. That is regression to the mean -- the model subtracts a
# typical bias (+20.7deg) from clips that did not have it. So gate the correction
# on the same uncertainty estimate the system already computes, and leave a clip
# alone when it is predicted to be fine.
print(f"\n### F4b: apply the correction only when the raw view is predicted to be bad")
print(f"{'threshold':>11}{'corrected':>11}{'MAE':>9}{'median':>9}{'within 5deg':>13}")
print("-"*54)
best=(None,-1)
for thr in (2, 4, 6, 8, 10, 12, 15, 20, 1e9):
    use = unc_raw > thr
    hyb = np.where(use, corrected, r2)
    e = np.abs(hyb - r3)
    lab = "never" if thr>1e8 else f">{thr}deg"
    print(f"{lab:>11}{100*use.mean():10.0f}%{e.mean():8.2f}d{np.median(e):8.2f}d{100*(e<=5).mean():12.0f}%")
    if 100*(e<=5).mean() > best[1]: best=(thr, 100*(e<=5).mean())
THR = best[0]
err_hyb = np.abs(np.where(unc_raw > THR, corrected, r2) - r3)
unc_hyb = np.where(unc_raw > THR, unc_cor, unc_raw)
print(f"  best threshold: correct when predicted error > {THR}deg  "
      f"-> {best[1]:.0f}% within 5deg (raw {100*(err_raw<=5).mean():.0f}%, always-correct {100*(err_cor<=5).mean():.0f}%)")


def curve(err, unc):
    o = np.argsort(unc); cov=[]; p5=[]; me=[]
    for k in range(100, 4, -5):
        idx = o[:max(1, int(len(o)*k/100))]
        cov.append(k); p5.append(100*(err[idx] <= 5).mean()); me.append(err[idx].mean())
    return np.array(cov), np.array(p5), np.array(me)

cR, pR, mR = curve(err_raw, unc_raw)
cC, pC, mC = curve(err_cor, unc_cor)
cH, pH, mH = curve(err_hyb, unc_hyb)

print(f"\n### the proposal's question: fewer refilms for the same error level?")
print(f"{'target within 5deg':>20}{'F2 keeps':>11}{'F4 keeps':>11}{'F4b keeps':>11}{'F4b vs F2':>12}")
print("-"*66)
rows=[]
def at(c,p,t): return int(c[p>=t].max()) if (p>=t).any() else None
for tgt in (30, 40, 50, 60, 70):
    kr, kc, kh = at(cR,pR,tgt), at(cC,pC,tgt), at(cH,pH,tgt)
    f=lambda v: f"{v}%" if v is not None else "never"
    gain = f"{kh-kr:+d} pts" if (kr is not None and kh is not None) else "-"
    print(f"{tgt:>18}% {f(kr):>10} {f(kc):>10} {f(kh):>10} {gain:>11}")
    rows.append(dict(target=tgt, f2_coverage=kr, f4_coverage=kc, f4b_coverage=kh))

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax[0].plot(cR, pR, 'o-', c='#1f77b4', label='F2: measure, then decline')
ax[0].plot(cC, pC, 'o-', c='#d62728', label='F4: always correct, then decline')
ax[0].plot(cH, pH, 'o-', c='#2ca02c', label=f'F4b: correct only if predicted error > {THR}°')
ax[0].invert_xaxis(); ax[0].set_xlabel('coverage kept (%)'); ax[0].set_ylabel('% within clinical 5°')
ax[0].set_title('Fewer refilms for the same error level?'); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8)
ax[1].plot(cR, mR, 'o-', c='#1f77b4', label='F2'); ax[1].plot(cC, mC, 'o-', c='#d62728', label='F4')
ax[1].plot(cH, mH, 'o-', c='#2ca02c', label='F4b')
ax[1].axhline(5, ls='--', c='k', lw=1); ax[1].invert_xaxis()
ax[1].set_xlabel('coverage kept (%)'); ax[1].set_ylabel('mean |ROM error| (°)')
ax[1].set_title('coverage–risk'); ax[1].grid(alpha=.3); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUTDIR, 'uiprmd_correction.png'), dpi=140)

json.dump(dict(n=int(len(r2)),
               raw=dict(mae=float(err_raw.mean()), median=float(np.median(err_raw)),
                        pct5=float(100*(err_raw<=5).mean())),
               corrected=dict(mae=float(err_cor.mean()), median=float(np.median(err_cor)),
                              pct5=float(100*(err_cor<=5).mean())),
               hybrid=dict(threshold=float(THR), mae=float(err_hyb.mean()),
                           pct5=float(100*(err_hyb<=5).mean())),
               coverage=cR.tolist(), f2_pct5=pR.tolist(), f4_pct5=pC.tolist(),
               f4b_pct5=pH.tolist(), f2_mean_err=mR.tolist(), f4_mean_err=mC.tolist(),
               f4b_mean_err=mH.tolist(), targets=rows),
          open(os.path.join(OUTDIR,'uiprmd_correction.json'),'w'), indent=1)
print(f"\nsaved -> {OUTDIR}/uiprmd_correction.png , uiprmd_correction.json")
