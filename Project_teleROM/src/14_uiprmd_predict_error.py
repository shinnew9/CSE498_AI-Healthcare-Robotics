"""14 - F2 on UI-PRMD: can the ROM error be predicted from the 2D keypoints alone?

This is 03 re-run where the knee reaches the clinical range. The question and the method are
unchanged: at inference the model sees only what a pose estimator would produce from the
patient's single video -- segment lengths, their variation over time, body-width ratios, the
ROM measured in the image. The true 3D ROM, and therefore the error, is used only to train and
to score. Subjects never cross the train/test split.

What differs from 03, and both matter when reading the numbers:

* **10 subjects, not 30.** GroupKFold(5) leaves 2 subjects per test fold, so the spread across
  folds is reported as well as the pooled figure. A single unusual subject moves it.
* **Larger arcs.** 13 showed the error scales with the arc being measured; a model trained here
  is predicting a quantity with a much wider spread than in 03.

Usage: ./rom/bin/python src/14_uiprmd_predict_error.py data/raw/UI-PRMD/Movements/Kinect results_full
"""
import sys, os, glob, json
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT   = sys.argv[1]
OUTDIR = sys.argv[2] if len(sys.argv) > 2 else "results_full"
os.makedirs(OUTDIR, exist_ok=True)

PAR = [-1,0,1,2,3,4, 2,6,7,8, 2,10,11,12, 0,14,15,16, 0,18,19,20]
WAIST, CHEST = 0, 2
SHO_L, SHO_R = 7, 11          # upper arm roots stand in for the shoulder joints
HIP_L, HIP_R = 14, 18
ANGLES = {"knee_L":(14,15,16), "knee_R":(18,19,20),
          "elbow_L":(7,8,9),   "elbow_R":(11,12,13),
          "shoulder_L":(14,7,8), "shoulder_R":(18,11,12)}
AZ = list(range(0,180,10))
CM_TO_M, CAM_DIST = 0.01, 3.0
FEATS = ["cv_prox","cv_dist","mm_prox","mm_dist","cv_shoulderw","cv_hipw",
         "shoulderw_over_torso","hipw_over_torso","rom_measured_2d","n_frames","limb_len_ratio"]


def euler_yxz(a):
    gx,by,az=a[...,0],a[...,1],a[...,2]
    cx,sx=np.cos(gx),np.sin(gx); cy,sy=np.cos(by),np.sin(by); cz,sz=np.cos(az),np.sin(az)
    Z,O=np.zeros_like(cx),np.ones_like(cx)
    Rx=np.stack([O,Z,Z, Z,cx,-sx, Z,sx,cx],-1).reshape(*cx.shape,3,3)
    Ry=np.stack([cy,Z,sy, Z,O,Z, -sy,Z,cy],-1).reshape(*cy.shape,3,3)
    Rz=np.stack([cz,-sz,Z, sz,cz,Z, Z,Z,O],-1).reshape(*cz.shape,3,3)
    return Ry@Rx@Rz

def fk(p,a):
    n=len(p); P=np.zeros((n,22,3)); M=np.zeros((n,22,3,3))
    P[:,0]=p[:,0]; M[:,0]=euler_yxz(a[:,0])
    for j in range(1,22):
        q=PAR[j]
        P[:,j]=np.einsum('fij,fj->fi',M[:,q],p[:,j])+P[:,q]
        M[:,j]=M[:,q]@euler_yxz(a[:,j])
    return P

def angle(a,b,c):
    u,v=a-b,c-b
    return np.degrees(np.arccos(np.clip((u*v).sum(-1)/np.maximum(
        np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1),1e-9),-1,1)))
def rom(t): return float(np.percentile(t,95)-np.percentile(t,5))
def rot_y(P,d,c):
    t=np.radians(d); s,co=np.sin(t),np.cos(t)
    return (P-c)@np.array([[co,0,s],[0,1,0],[-s,0,co]]).T+c
def proj(P,f=700.):
    z=np.maximum(P[...,2:3],.3); return np.concatenate([f*P[...,0:1]/z,f*P[...,1:2]/z],-1)
def seg(Q,i,j): return np.linalg.norm(Q[:,i]-Q[:,j],axis=-1)
def cv(x):
    m=x.mean(); return float(x.std()/m) if m>1e-9 else 0.

X=[]; y=[]; grp=[]; joint=[]
for pf in sorted(glob.glob(os.path.join(ROOT,'Positions','*_positions.txt'))):
    base=os.path.basename(pf).replace('_positions.txt','')
    af=os.path.join(ROOT,'Angles',base+'_angles.txt')
    if not os.path.exists(af): continue
    p=np.loadtxt(pf).reshape(-1,22,3)*CM_TO_M
    a=np.radians(np.loadtxt(af).reshape(-1,22,3))
    if len(p)<20: continue
    P=fk(p,a)
    c=P[:,0].mean(0); P=P-c+np.array([0.,c[1],CAM_DIST]); c=P[:,0].mean(0)
    subj=base[4:7]
    views={az:proj(rot_y(P,az,c)) for az in AZ}
    for nm,(i,j,k) in ANGLES.items():
        r3=rom(angle(P[:,i],P[:,j],P[:,k]))
        if r3<20: continue
        for az in AZ:
            Q=views[az]
            lp,ld=seg(Q,i,j),seg(Q,j,k)
            sw,hw=seg(Q,SHO_L,SHO_R),seg(Q,HIP_L,HIP_R)
            th=seg(Q,CHEST,WAIST)
            r2=rom(angle(Q[:,i],Q[:,j],Q[:,k]))
            X.append([cv(lp),cv(ld),float(lp.min()/max(lp.max(),1e-9)),float(ld.min()/max(ld.max(),1e-9)),
                      cv(sw),cv(hw),float(sw.mean()/max(th.mean(),1e-9)),float(hw.mean()/max(th.mean(),1e-9)),
                      r2,len(P),float(lp.mean()/max(ld.mean(),1e-9))])
            y.append(abs(r2-r3)); grp.append(subj); joint.append(nm)

X=np.array(X); y=np.array(y); grp=np.array(grp); joint=np.array(joint)
print(f"samples {len(y)}   subjects {len(set(grp))}   features {X.shape[1]}")

def run(mask,label):
    Xs,ys,gs=X[mask],y[mask],grp[mask]
    print(f"\n{'='*64}\n### {label}   n={len(ys)}   subjects={len(set(gs))}")
    print(f"baseline (always predict the mean error): MAE = {np.abs(ys-ys.mean()).mean():.2f} deg")
    pred=np.zeros_like(ys); fold_mae=[]
    for tr,te in GroupKFold(n_splits=5).split(Xs,ys,gs):
        m=HistGradientBoostingRegressor(max_iter=400,learning_rate=.06,random_state=0).fit(Xs[tr],ys[tr])
        pred[te]=m.predict(Xs[te]); fold_mae.append(np.abs(pred[te]-ys[te]).mean())
    mae=np.abs(pred-ys).mean(); r2=1-((ys-pred)**2).sum()/((ys-ys.mean())**2).sum()
    print(f"subject-disjoint 5-fold CV:  MAE = {mae:.2f} deg   R2 = {r2:.3f}   corr = {np.corrcoef(pred,ys)[0,1]:.3f}")
    print(f"  per-fold MAE: {np.round(fold_mae,2).tolist()}  (2 subjects per fold)")
    order=np.argsort(pred); cov=[];res=[];p5=[]
    print(f"\n{'keep':>6} {'n':>6} {'mean err':>10} {'median':>9} {'p95':>8} {'within 5 deg':>14}")
    print("-"*58)
    for k in [100,90,80,70,60,50,40,30,20,10]:
        idx=order[:max(1,int(len(order)*k/100))]; e=ys[idx]
        cov.append(k); res.append(float(e.mean())); p5.append(float(100*(e<=5).mean()))
        print(f"{k:>5}% {len(idx):>6} {e.mean():>9.1f}d {np.median(e):>8.1f}d {np.percentile(e,95):>7.1f}d {100*(e<=5).mean():>13.0f}%")
    return dict(label=label,n=int(len(ys)),mae=float(mae),r2=float(r2),
                coverage=cov,mean_err=res,pct_within_5=p5,fold_mae=list(map(float,fold_mae)))

out={}
out['knee']=run(np.char.startswith(joint,'knee'),"KNEE ONLY (clinical range)")
out['all']=run(np.ones(len(y),bool),"ALL JOINTS")

fig,ax=plt.subplots(1,2,figsize=(11,4))
try:
    ref=json.load(open(os.path.join(OUTDIR,'coverage_risk.json')))
    ax[0].plot(ref['coverage'],ref['mean_err'],'s--',c='#1f77b4',label='IntelliRehabDS (all joints)')
    ax[1].plot(ref['coverage'],ref['pct_within_5'],'s--',c='#1f77b4',label='IntelliRehabDS (all joints)')
except Exception: pass
for k,c in (('knee','#d62728'),('all','#ff7f0e')):
    ax[0].plot(out[k]['coverage'],out[k]['mean_err'],'o-',c=c,label=f"UI-PRMD {k}")
    ax[1].plot(out[k]['coverage'],out[k]['pct_within_5'],'o-',c=c,label=f"UI-PRMD {k}")
ax[0].invert_xaxis(); ax[0].axhline(5,ls='--',c='k',lw=1)
ax[0].set_xlabel('coverage (% of clips kept)'); ax[0].set_ylabel('mean |ROM error| (deg)')
ax[0].set_title('coverage-risk'); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8)
ax[1].invert_xaxis(); ax[1].set_xlabel('coverage (% of clips kept)')
ax[1].set_ylabel('% within clinical 5 deg'); ax[1].set_title('clinically usable fraction')
ax[1].grid(alpha=.3); ax[1].legend(fontsize=8); ax[1].set_ylim(0,105)
plt.tight_layout(); plt.savefig(os.path.join(OUTDIR,'uiprmd_coverage_risk.png'),dpi=140)

kn=np.char.startswith(joint,'knee')
rng=np.random.default_rng(0)
m=HistGradientBoostingRegressor(max_iter=400,learning_rate=.06,random_state=0).fit(X[kn],y[kn])
base=np.abs(m.predict(X[kn])-y[kn]).mean()
imp=[]
for j in range(X.shape[1]):
    Xp=X[kn].copy(); rng.shuffle(Xp[:,j]); imp.append(np.abs(m.predict(Xp)-y[kn]).mean()-base)
print("\n### permutation importance, knee only (MAE increase when shuffled)")
for n,v in sorted(zip(FEATS,imp),key=lambda t:-t[1]): print(f"  {n:<24}{v:>7.2f} deg")

keep=[i for i,n in enumerate(FEATS) if n!="rom_measured_2d"]
pred2=np.zeros(kn.sum())
for tr,te in GroupKFold(n_splits=5).split(X[kn],y[kn],grp[kn]):
    m2=HistGradientBoostingRegressor(max_iter=400,learning_rate=.06,random_state=0).fit(X[kn][tr][:,keep],y[kn][tr])
    pred2[te]=m2.predict(X[kn][te][:,keep])
yk=y[kn]; o2=np.argsort(pred2)
print(f"\n### ablation, knee only: drop rom_measured_2d")
print(f"  MAE = {np.abs(pred2-yk).mean():.2f} deg   corr = {np.corrcoef(pred2,yk)[0,1]:.3f}")
print(f"  keep best 20%: mean err {yk[o2[:len(o2)//5]].mean():.1f} deg, {100*(yk[o2[:len(o2)//5]]<=5).mean():.0f}% within 5 deg")

json.dump(out, open(os.path.join(OUTDIR,'uiprmd_coverage_risk.json'),'w'), indent=1)
print(f"\nsaved -> {OUTDIR}/uiprmd_coverage_risk.png , uiprmd_coverage_risk.json")
