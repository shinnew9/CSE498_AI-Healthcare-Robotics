"""W2/W3/W4 — can we tell, from the 2D keypoints ALONE, that this view will give a bad ROM?

No 3D is available at inference time: the model sees only what a pose estimator would output
from the patient's single video.  Ground truth (true 3D ROM, and hence the error) is used for
training/evaluation only.  Subjects are never split across train/test.
"""
import sys, os, glob, collections, json
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT, OUTDIR = sys.argv[1], sys.argv[2]
CAP = int(sys.argv[3]) if len(sys.argv)>3 else 800
os.makedirs(OUTDIR, exist_ok=True)

JN = """SpineBase SpineMid Neck Head ShoulderLeft ElbowLeft WristLeft HandLeft ShoulderRight ElbowRight
WristRight HandRight HipLeft KneeLeft AnkleLeft FootLeft HipRight KneeRight AnkleRight FootRight
SpineShoulder HandTipLeft ThumbLeft HandTipRight ThumbRight""".split()
J = {n:i for i,n in enumerate(JN)}
ANGLES = {"elbow_L":("ShoulderLeft","ElbowLeft","WristLeft"),
          "elbow_R":("ShoulderRight","ElbowRight","WristRight"),
          "knee_L":("HipLeft","KneeLeft","AnkleLeft"),
          "knee_R":("HipRight","KneeRight","AnkleRight"),
          "shoulder_L":("HipLeft","ShoulderLeft","ElbowLeft"),
          "shoulder_R":("HipRight","ShoulderRight","ElbowRight")}
AZ = list(range(0,180,10))

def load(p):
    rows=[]
    with open(p) as f:
        for line in f:
            v=line.strip().rstrip(',').split(',')
            if len(v)!=75: continue
            try: rows.append([float(x) for x in v])
            except ValueError: continue
    return np.asarray(rows,float).reshape(len(rows),25,3) if rows else None

def angle(a,b,c):
    u,v=a-b,c-b
    cos=np.clip((u*v).sum(-1)/np.maximum(np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1),1e-9),-1,1)
    return np.degrees(np.arccos(cos))
def rom(t): return float(np.percentile(t,95)-np.percentile(t,5))
def rot_y(P,d,c):
    t=np.radians(d); s,co=np.sin(t),np.cos(t)
    return (P-c)@np.array([[co,0,s],[0,1,0],[-s,0,co]]).T+c
def proj(P,f=700.):
    z=np.maximum(P[...,2:3],.3); return np.concatenate([f*P[...,0:1]/z, f*P[...,1:2]/z],-1)
def seglen(Q,a,b): return np.linalg.norm(Q[:,J[a]]-Q[:,J[b]],axis=-1)
def cv(x): m=x.mean(); return float(x.std()/m) if m>1e-9 else 0.

FEATS=["cv_prox","cv_dist","mm_prox","mm_dist","cv_shoulderw","cv_hipw",
       "shoulderw_over_torso","hipw_over_torso","rom_measured_2d","n_frames","limb_len_ratio"]

X=[];y=[];grp=[];meta=[]
files=sorted(glob.glob(os.path.join(ROOT,'Simplified','*.txt')))
used=0
for p in files:
    P=load(p)
    if P is None or len(P)<20: continue
    used+=1
    if used>CAP: break
    b=os.path.basename(p)[:-4].split('_'); subj=b[0]
    centre=P[:,J['SpineBase']].mean(0)
    views={az:proj(rot_y(P,az,centre)) for az in AZ}
    for nm,(a,bb,c) in ANGLES.items():
        r3=rom(angle(P[:,J[a]],P[:,J[bb]],P[:,J[c]]))
        if r3<20: continue
        for az in AZ:
            Q=views[az]
            lp,ld=seglen(Q,a,bb),seglen(Q,bb,c)
            sw=seglen(Q,'ShoulderLeft','ShoulderRight'); hw=seglen(Q,'HipLeft','HipRight')
            th=seglen(Q,'SpineShoulder','SpineBase')
            r2=rom(angle(Q[:,J[a]],Q[:,J[bb]],Q[:,J[c]]))
            X.append([cv(lp),cv(ld),float(lp.min()/max(lp.max(),1e-9)),float(ld.min()/max(ld.max(),1e-9)),
                      cv(sw),cv(hw),float(sw.mean()/max(th.mean(),1e-9)),float(hw.mean()/max(th.mean(),1e-9)),
                      r2,len(P),float(lp.mean()/max(ld.mean(),1e-9))])
            y.append(abs(r2-r3)); grp.append(subj); meta.append((subj,nm,az,r3,r2))

X=np.array(X); y=np.array(y); grp=np.array(grp)
print(f"samples {len(y)}   subjects {len(set(grp))}   features {X.shape[1]}")
print(f"baseline (predict the mean error for everything): MAE = {np.abs(y-y.mean()).mean():.2f} deg\n")

pred=np.zeros_like(y)
for tr,te in GroupKFold(n_splits=5).split(X,y,grp):
    m=HistGradientBoostingRegressor(max_iter=400,learning_rate=.06,random_state=0).fit(X[tr],y[tr])
    pred[te]=m.predict(X[te])
mae=np.abs(pred-y).mean()
ss=1-((y-pred)**2).sum()/((y-y.mean())**2).sum()
print(f"grouped 5-fold CV (subject-disjoint):  MAE = {mae:.2f} deg   R2 = {ss:.3f}")
print(f"corr(predicted, actual) = {np.corrcoef(pred,y)[0,1]:.3f}\n")

# --- the payoff: abstain on the clips the model expects to be wrong ---
print("### coverage-risk: keep only the clips with the lowest predicted error")
print(f"{'keep':>6} {'n':>6} {'mean err':>10} {'median':>9} {'p95':>8} {'% within 5 deg':>15}")
print("-"*60)
order=np.argsort(pred); cov=[];res=[];pct5=[]
for k in [100,90,80,70,60,50,40,30,20,10]:
    idx=order[:int(len(order)*k/100)]; e=y[idx]
    cov.append(k); res.append(e.mean()); pct5.append(100*(e<=5).mean())
    print(f"{k:>5}% {len(idx):>6} {e.mean():>9.1f}d {np.median(e):>8.1f}d {np.percentile(e,95):>7.1f}d {100*(e<=5).mean():>14.0f}%")

fig,ax=plt.subplots(1,2,figsize=(11,4))
ax[0].plot(cov,res,'o-'); ax[0].invert_xaxis(); ax[0].set_xlabel('coverage (% of clips kept)')
ax[0].set_ylabel('mean |ROM error| (deg)'); ax[0].axhline(5,ls='--',c='r'); ax[0].set_title('coverage-risk'); ax[0].grid(alpha=.3)
ax[1].plot(cov,pct5,'o-',c='g'); ax[1].invert_xaxis(); ax[1].set_xlabel('coverage (% of clips kept)')
ax[1].set_ylabel('% within clinical 5 deg'); ax[1].set_title('clinically usable fraction'); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(OUTDIR,'coverage_risk.png'),dpi=130)

imp=[]
rng=np.random.default_rng(0)
m=HistGradientBoostingRegressor(max_iter=400,learning_rate=.06,random_state=0).fit(X,y)
base=np.abs(m.predict(X)-y).mean()
for j in range(X.shape[1]):
    Xp=X.copy(); rng.shuffle(Xp[:,j]); imp.append(np.abs(m.predict(Xp)-y).mean()-base)
print("\n### permutation importance (MAE increase when the feature is shuffled)")
for n,v in sorted(zip(FEATS,imp),key=lambda t:-t[1]): print(f"  {n:<24}{v:>7.2f} deg")

json.dump({"n":len(y),"mae":mae,"r2":ss,"coverage":cov,"mean_err":res,"pct_within_5":pct5},
          open(os.path.join(OUTDIR,'coverage_risk.json'),'w'),indent=1)
print(f"\nsaved -> {OUTDIR}/coverage_risk.png , coverage_risk.json")


# --- robustness: does it still work without the measured-ROM feature? ---
keep=[i for i,n in enumerate(FEATS) if n!="rom_measured_2d"]
pred2=np.zeros_like(y)
for tr,te in GroupKFold(n_splits=5).split(X,y,grp):
    m2=HistGradientBoostingRegressor(max_iter=400,learning_rate=.06,random_state=0).fit(X[tr][:,keep],y[tr])
    pred2[te]=m2.predict(X[te][:,keep])
print(f"\n### ablation: drop rom_measured_2d")
print(f"  MAE = {np.abs(pred2-y).mean():.2f} deg   R2 = {1-((y-pred2)**2).sum()/((y-y.mean())**2).sum():.3f}   corr = {np.corrcoef(pred2,y)[0,1]:.3f}")
o2=np.argsort(pred2)
print(f"  keep best 20%: mean err {y[o2[:len(o2)//5]].mean():.1f} deg, {100*(y[o2[:len(o2)//5]]<=5).mean():.0f}% within 5 deg")
