"""16 - W2's missing piece: estimate the CAMERA ANGLE from the 2D keypoints.

Everything built so far predicts the *error*. That is enough to decline, and not enough to
instruct. F1 is supposed to say "film from your left, two steps back", and nothing in the
pipeline could produce the word *left*. This supplies it.

Two separate quantities needing different evidence:

* **How far off** the camera is -- the existing features carry this; they are foreshortening cues.
* **Which way** -- the existing features carry this only weakly. Most of `FEATS` is
  mirror-symmetric, but `cv_prox`, `cv_dist` and `limb_len_ratio` are computed on the measured
  limb, which sits on one side of the body, so a little side information leaks in. Measured:
  75% direction accuracy from those alone, against 50% chance. `FEATS_SIGN` compares the two
  sides explicitly and takes it to 98%, while halving the magnitude error.

**A target that is noise cannot be learned.** The first version of this script regressed the
deviation from each recording's own best view, as 02 and 13 define it, and failed completely:
MAE 21.8 deg on a quantity averaging 45, direction 57% against a 50% chance, and a model that
returned ~45 deg whatever it was shown. The cause was the target, not the features. "Best view"
is chosen by minimising ROM error, and that argmin is unstable -- it lands on all 18 azimuths
across the dataset. Regressing the camera's **absolute azimuth**, which is exact by
construction, works: median error 5.1 deg, direction 98%. The lesson is worth keeping: defining
error against each recording's own best view is right for *measuring an error budget* and wrong
as a *regression target*.

Usage: ./rom/bin/python src/16_estimate_deviation.py data/raw/UI-PRMD/Movements/Kinect results_full
"""
import sys, os, json, collections
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import uiprmd_common as U

ROOT   = sys.argv[1] if len(sys.argv) > 1 else "data/raw/UI-PRMD/Movements/Kinect"
OUTDIR = sys.argv[2] if len(sys.argv) > 2 else "results_full"
os.makedirs(OUTDIR, exist_ok=True)
HGB = dict(max_iter=400, learning_rate=.06, random_state=0)
LATERAL = 90.0        # azimuth of the side-on view; 0 is the sensor's frontal view

d = U.build(ROOT)
kn = np.char.startswith(d['joint'], 'knee')
Xg, Xs = d['X'][kn], d['Xsign'][kn]
Xb = np.hstack([Xg, Xs])
az  = d['azimuth'][kn].astype(float)
err = np.abs(d['rom2'][kn] - d['rom3'][kn])
grp = d['subject'][kn]
print(f"knee rows {len(az)}   subjects {len(set(grp))}")


def cvp(X, y):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, grp):
        p[te] = HistGradientBoostingRegressor(**HGB).fit(X[tr], y[tr]).predict(X[te])
    return p


def predict_az(X):
    """Azimuth is circular with period 180, so regress sin/cos of the doubled angle."""
    s = cvp(X, np.sin(np.radians(2*az)))
    c = cvp(X, np.cos(np.radians(2*az)))
    return (np.degrees(np.arctan2(s, c)) / 2) % 180


def wrap(x):   # to (-90, 90]
    return (x + 90) % 180 - 90


print(f"\n### estimating the camera azimuth")
print(f"{'features':28s}{'median err':>12}{'mean':>9}{'within 10deg':>15}{'direction':>12}")
print("-"*78)
res = {}
for lab, X in (("symmetric only", Xg), ("symmetric + asymmetric", Xb)):
    p = predict_az(X)
    e = np.abs(wrap(p - az))
    off_true, off_pred = wrap(az - LATERAL), wrap(p - LATERAL)
    far = np.abs(off_true) > 10
    acc = 100 * (np.sign(off_pred[far]) == np.sign(off_true[far])).mean()
    print(f"{lab:28s}{np.median(e):10.1f}d{e.mean():8.1f}d{100*(e<=10).mean():14.0f}%{acc:11.0f}%")
    res[lab] = dict(median=float(np.median(e)), mean=float(e.mean()),
                    within10=float(100*(e<=10).mean()), direction_acc=float(acc))
    if lab.startswith("symmetric +"):
        pred, perr, poff = p, e, off_pred
print("  direction scored where the camera is more than 10deg off the side view; 50% = chance")

print(f"\n### accuracy by how far the camera really is from the side view")
print(f"{'true offset':>13}{'n':>7}{'median err':>13}{'direction':>12}")
print("-"*47)
off_true = wrap(az - LATERAL)
for lo, hi in [(-1,10),(10,30),(30,50),(50,70),(70,91)]:
    m = (np.abs(off_true) > lo) & (np.abs(off_true) <= hi)
    if m.sum() < 20: continue
    a = 100*(np.sign(poff[m]) == np.sign(off_true[m])).mean() if lo >= 10 else float('nan')
    print(f"{f'{lo}-{hi}':>13}{m.sum():7d}{np.median(perr[m]):11.1f}d"
          f"{(f'{a:.0f}%' if lo>=10 else '-'):>12}")

print(f"\n### which azimuth actually measures the knee best")
print(f"{'azimuth':>9}{'n':>7}{'median ROM err':>17}{'within5':>10}")
for a in sorted(set(az.tolist())):
    m = az == a
    print(f"{a:9.0f}{m.sum():7d}{np.median(err[m]):15.1f}d{100*(err[m]<=5).mean():9.0f}%")
print("  Error dips at 90deg (side on) as expected, and again near 170deg. Front and back are")
print("  NOT mirror images here: the camera is perspective, not orthographic, so rotating the")
print("  subject swaps which leg is nearer and changes the projected segment lengths. Picking")
print("  the TARGET view is therefore a separate question from estimating where the camera is.")

print(f"\n### does a gate on predicted camera offset beat one on predicted error?")
pe = cvp(Xb, err)
print(f"{'keep':>6}{'by predicted offset':>23}{'by predicted error':>22}")
print(f"{'':6}{'mean err    within5':>23}{'mean err    within5':>22}")
print("-"*51)
rows = []
for k in (100, 80, 60, 40, 20, 10):
    n = max(1, int(len(err)*k/100))
    io = np.argsort(np.abs(poff))[:n]; ie = np.argsort(pe)[:n]
    print(f"{k:>5}%{err[io].mean():13.1f}d{100*(err[io]<=5).mean():9.0f}%"
          f"{err[ie].mean():12.1f}d{100*(err[ie]<=5).mean():9.0f}%")
    rows.append(dict(keep=k, offset_mean=float(err[io].mean()),
                     offset_pct5=float(100*(err[io]<=5).mean()),
                     error_mean=float(err[ie].mean()),
                     error_pct5=float(100*(err[ie]<=5).mean())))

print(f"\n### the instruction F1 could not previously produce")
for q in (0.15, 0.5, 0.85):
    i = np.argsort(np.abs(poff))[int(len(poff)*q)]
    side  = "left" if poff[i] > 0 else "right"
    move  = "right" if poff[i] > 0 else "left"      # move the OPPOSITE way to close the gap
    tside = "left" if off_true[i] > 0 else "right"
    print(f"  \"the camera is about {abs(poff[i]):.0f} deg too far to the {side} "
          f"-- move it {move}\"")
    print(f"      truth: {abs(off_true[i]):.0f} deg {tside}, ROM error {err[i]:.1f} deg")

json.dump(dict(n=int(len(az)), azimuth=res, gate=rows), 
          open(os.path.join(OUTDIR,'uiprmd_deviation.json'),'w'), indent=1)
print(f"\nsaved -> {OUTDIR}/uiprmd_deviation.json")
