"""v2 — fixes two confounds in v1:
   (1) azimuth 0 = the Kinect's own view, which for sagittal-plane arm raises is the WORST view,
       not the reference.  So sweep the full circle and define error relative to each
       recording's own best view.
   (2) ROM as max-minus-min is inflated by per-frame noise.  Use the 5th-95th percentile span.
"""
import sys, os, glob, csv, collections
import numpy as np

ROOT, OUT = sys.argv[1], sys.argv[2]
CAP = int(sys.argv[3]) if len(sys.argv)>3 else 800
J = {n:i for i,n in enumerate("""SpineBase SpineMid Neck Head ShoulderLeft ElbowLeft WristLeft HandLeft
ShoulderRight ElbowRight WristRight HandRight HipLeft KneeLeft AnkleLeft FootLeft HipRight KneeRight
AnkleRight FootRight SpineShoulder HandTipLeft ThumbLeft HandTipRight ThumbRight""".split())}
ANGLES = {"elbow_L":("ShoulderLeft","ElbowLeft","WristLeft"),
          "elbow_R":("ShoulderRight","ElbowRight","WristRight"),
          "knee_L":("HipLeft","KneeLeft","AnkleLeft"),
          "knee_R":("HipRight","KneeRight","AnkleRight"),
          "shoulder_L":("HipLeft","ShoulderLeft","ElbowLeft"),
          "shoulder_R":("HipRight","ShoulderRight","ElbowRight")}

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

def rom(th):                      # robust range: 5th-95th percentile
    return float(np.percentile(th,95)-np.percentile(th,5))

def rot_y(P,deg,c):
    t=np.radians(deg); s,co=np.sin(t),np.cos(t)
    R=np.array([[co,0,s],[0,1,0],[-s,0,co]])
    return (P-c)@R.T+c

def proj(P,f=700.0):
    z=np.maximum(P[...,2:3],0.3)
    return np.concatenate([f*P[...,0:1]/z, f*P[...,1:2]/z],-1)

AZ = list(range(0,180,10))
files = sorted(glob.glob(os.path.join(ROOT,'Simplified','*.txt')))

rows=[]; best_az=collections.Counter(); n_used=0
for p in files:
    P=load(p)
    if P is None or len(P)<20: continue
    n_used+=1
    if n_used>CAP: break
    centre=P[:,J['SpineBase']].mean(0)
    b=os.path.basename(p)[:-4].split('_')
    proj_cache={az:proj(rot_y(P,az,centre)) for az in AZ}
    for nm,(a,bb,c) in ANGLES.items():
        th3=angle(P[:,J[a]],P[:,J[bb]],P[:,J[c]]); r3=rom(th3)
        if r3<20: continue                      # this joint isn't the one being exercised
        errs={}
        for az in AZ:
            Q=proj_cache[az]
            errs[az]=abs(rom(angle(Q[:,J[a]],Q[:,J[bb]],Q[:,J[c]]))-r3)
        bz=min(errs,key=errs.get); best_az[bz]+=1
        for az in AZ:
            dev=min(abs(az-bz),180-abs(az-bz))   # deviation from this recording's best view
            rows.append((b[0],b[2],b[4],b[5],nm,az,dev,r3,r3+errs[az] if False else None,errs[az]))

with open(OUT,'w',newline='') as fh:
    w=csv.writer(fh); w.writerow(['subject','gesture','correct','position','joint','azimuth','dev_from_best','rom_true','_','rom_abs_err'])
    w.writerows(rows)

print(f"recordings used: {n_used}   joint-recordings kept: {len(rows)//len(AZ)}   rows: {len(rows)}")
print("\n### which camera azimuth is actually best?  (0deg = the Kinect's own frontal view)")
tot=sum(best_az.values())
for az in AZ:
    if best_az[az]: print(f"  {az:>3}deg  {best_az[az]:>5}  ({100*best_az[az]/tot:4.1f}%)  {'#'*int(60*best_az[az]/tot)}")

print("\n### ROM error vs deviation from that recording's best camera view")
by=collections.defaultdict(list)
for r in rows: by[r[6]].append(r[9])
print(f"{'deviation':>10} {'n':>6} {'mean':>8} {'median':>8} {'p95':>8}   {'<=5deg':>7} {'<=10deg':>8}")
print("-"*62)
for d in sorted(by):
    e=np.array(by[d])
    print(f"{d:>8}deg {len(e):>6} {e.mean():>7.1f}d {np.median(e):>7.1f}d {np.percentile(e,95):>7.1f}d   "
          f"{100*(e<=5).mean():>6.0f}% {100*(e<=10).mean():>7.0f}%")
