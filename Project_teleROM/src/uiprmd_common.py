"""Shared UI-PRMD loading, forward kinematics and 2D feature extraction.

Factored out of 13 and 14, which each carry their own copy. Those two are left alone because
they have already produced the numbers in docs/STATUS-2026-11-15.md and re-running them through
new code would invalidate that provenance for no gain; 15 onwards imports from here.

The three things that have to be right, all of them documented in 13's docstring: YXZ Euler
convention (not the GitHub visualiser's ZYX), centimetres converted to metres, and the subject
placed at a fixed 3.0 m because perspective projection is not scale-invariant.
"""
import glob, os
import numpy as np

PAR = [-1,0,1,2,3,4, 2,6,7,8, 2,10,11,12, 0,14,15,16, 0,18,19,20]
WAIST, CHEST = 0, 2
SHO_L, SHO_R = 7, 11
HIP_L, HIP_R = 14, 18
ANGLES = {"knee_L":(14,15,16), "knee_R":(18,19,20),
          "elbow_L":(7,8,9),   "elbow_R":(11,12,13),
          "shoulder_L":(14,7,8), "shoulder_R":(18,11,12)}
MOVES = {1:"deep squat", 2:"hurdle step", 3:"inline lunge", 4:"side lunge", 5:"sit to stand",
         6:"straight leg raise", 7:"shoulder abduction", 8:"shoulder extension",
         9:"shoulder int-ext rotation", 10:"shoulder scaption"}
AZ = list(range(0,180,10))
CM_TO_M, CAM_DIST = 0.01, 3.0
FEATS = ["cv_prox","cv_dist","mm_prox","mm_dist","cv_shoulderw","cv_hipw",
         "shoulderw_over_torso","hipw_over_torso","rom_measured_2d","n_frames","limb_len_ratio"]

# Every feature in FEATS is mirror-symmetric: it takes the same value for a camera 30 deg to
# the left and 30 deg to the right, because lengths and their ratios do not care about sign.
# A gate that has to say "film from your LEFT" needs features that break that symmetry. These
# compare the two sides of the body, so their sign tells which way the subject is turned.
FEATS_SIGN = ["asym_thigh","asym_shank","asym_uarm","order_shoulders","order_hips",
              "sho_hip_offset"]


def euler_yxz(a):
    gx,by,az=a[...,0],a[...,1],a[...,2]
    cx,sx=np.cos(gx),np.sin(gx); cy,sy=np.cos(by),np.sin(by); cz,sz=np.cos(az),np.sin(az)
    Z,O=np.zeros_like(cx),np.ones_like(cx)
    Rx=np.stack([O,Z,Z, Z,cx,-sx, Z,sx,cx],-1).reshape(*cx.shape,3,3)
    Ry=np.stack([cy,Z,sy, Z,O,Z, -sy,Z,cy],-1).reshape(*cy.shape,3,3)
    Rz=np.stack([cz,-sz,Z, sz,cz,Z, Z,Z,O],-1).reshape(*cz.shape,3,3)
    return Ry@Rx@Rz


def fk(p, a):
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

def _seg(Q,i,j): return np.linalg.norm(Q[:,i]-Q[:,j],axis=-1)

def _cv(x):
    m=x.mean(); return float(x.std()/m) if m>1e-9 else 0.


def build(root, min_rom=20.0):
    """-> dict of arrays: X, rom2, rom3, dev, subject, joint, movement.

    One row per (recording, joint, camera azimuth). `dev` is the deviation from that
    recording's own best view, folded to 0-90, exactly as in 02/13.
    """
    X=[];Xs=[];r2s=[];r3s=[];dev=[];sdev=[];azs=[];bzs=[];subj=[];jnt=[];mov=[]
    for pf in sorted(glob.glob(os.path.join(root,'Positions','*_positions.txt'))):
        base=os.path.basename(pf).replace('_positions.txt','')
        af=os.path.join(root,'Angles',base+'_angles.txt')
        if not os.path.exists(af): continue
        p=np.loadtxt(pf).reshape(-1,22,3)*CM_TO_M
        a=np.radians(np.loadtxt(af).reshape(-1,22,3))
        if len(p)<20: continue
        P=fk(p,a)
        c=P[:,0].mean(0); P=P-c+np.array([0.,c[1],CAM_DIST]); c=P[:,0].mean(0)
        views={az:proj(rot_y(P,az,c)) for az in AZ}
        s=base[4:7]; m=int(base[1:3])
        for nm,(i,j,k) in ANGLES.items():
            r3=rom(angle(P[:,i],P[:,j],P[:,k]))
            if r3<min_rom: continue
            r2={az:rom(angle(views[az][:,i],views[az][:,j],views[az][:,k])) for az in AZ}
            bz=min(AZ,key=lambda az:abs(r2[az]-r3))
            for az in AZ:
                Q=views[az]
                lp,ld=_seg(Q,i,j),_seg(Q,j,k)
                sw,hw=_seg(Q,SHO_L,SHO_R),_seg(Q,HIP_L,HIP_R); th=_seg(Q,CHEST,WAIST)
                X.append([_cv(lp),_cv(ld),float(lp.min()/max(lp.max(),1e-9)),
                          float(ld.min()/max(ld.max(),1e-9)),_cv(sw),_cv(hw),
                          float(sw.mean()/max(th.mean(),1e-9)),float(hw.mean()/max(th.mean(),1e-9)),
                          r2[az],len(P),float(lp.mean()/max(ld.mean(),1e-9))])
                # --- asymmetric (sign-bearing) features
                tL,tR=_seg(Q,HIP_L,15).mean(),_seg(Q,HIP_R,19).mean()
                sL,sR=_seg(Q,15,16).mean(),_seg(Q,19,20).mean()
                aL,aR=_seg(Q,7,8).mean(),_seg(Q,11,12).mean()
                shx=float((Q[:,SHO_L,0]-Q[:,SHO_R,0]).mean())
                hpx=float((Q[:,HIP_L,0]-Q[:,HIP_R,0]).mean())
                scale=max(float(th.mean()),1e-9)
                Xs.append([ (tL-tR)/max(tL+tR,1e-9), (sL-sR)/max(sL+sR,1e-9),
                            (aL-aR)/max(aL+aR,1e-9), shx/scale, hpx/scale,
                            float((Q[:,[SHO_L,SHO_R],0].mean()-Q[:,[HIP_L,HIP_R],0].mean()))/scale ])
                r2s.append(r2[az]); r3s.append(r3); jnt.append(nm); subj.append(s); mov.append(m)
                dev.append(min(abs(az-bz),180-abs(az-bz)))
                # signed offset from the best view, wrapped to (-90, 90]
                sd=(az-bz+90)%180-90
                sdev.append(sd); azs.append(az); bzs.append(bz)
    return dict(X=np.array(X), Xsign=np.array(Xs), rom2=np.array(r2s), rom3=np.array(r3s),
                dev=np.array(dev), dev_signed=np.array(sdev), azimuth=np.array(azs),
                best_az=np.array(bzs), subject=np.array(subj),
                joint=np.array(jnt), movement=np.array(mov))
