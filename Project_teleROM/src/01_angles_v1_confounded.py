"""IntelliRehabDS: true 3D joint angles vs. what an off-axis camera would have measured."""
import sys, os, glob
import numpy as np

ROOT = sys.argv[1]
OUT  = sys.argv[2]

J = {n:i for i,n in enumerate("""SpineBase SpineMid Neck Head ShoulderLeft ElbowLeft WristLeft HandLeft
ShoulderRight ElbowRight WristRight HandRight HipLeft KneeLeft AnkleLeft FootLeft HipRight KneeRight
AnkleRight FootRight SpineShoulder HandTipLeft ThumbLeft HandTipRight ThumbRight""".split())}

ANGLES = {   # name: (proximal, vertex, distal)
    "elbow_L":    ("ShoulderLeft","ElbowLeft","WristLeft"),
    "elbow_R":    ("ShoulderRight","ElbowRight","WristRight"),
    "knee_L":     ("HipLeft","KneeLeft","AnkleLeft"),
    "knee_R":     ("HipRight","KneeRight","AnkleRight"),
    "shoulder_L": ("HipLeft","ShoulderLeft","ElbowLeft"),
    "shoulder_R": ("HipRight","ShoulderRight","ElbowRight"),
}

def load(path):
    rows=[]
    with open(path) as f:
        for line in f:
            v=line.strip().rstrip(',').split(',')
            if len(v)!=75: continue
            try: rows.append([float(x) for x in v])
            except ValueError: continue
    if not rows: return None
    return np.asarray(rows, float).reshape(len(rows),25,3)   # (T,25,3) metres, Kinect: X right, Y up, Z depth

def ang(a,b,c):
    """angle at b, in degrees; works for (...,3) arrays"""
    u,v = a-b, c-b
    nu = np.linalg.norm(u,axis=-1); nv = np.linalg.norm(v,axis=-1)
    cos = np.clip((u*v).sum(-1)/np.maximum(nu*nv,1e-9), -1, 1)
    return np.degrees(np.arccos(cos))

def rotate_y(P, phi_deg, centre):
    """rotate the skeleton about the vertical (Y) axis through `centre` — i.e. move the camera round the person"""
    t=np.radians(phi_deg); c,s=np.cos(t),np.sin(t)
    R=np.array([[c,0,s],[0,1,0],[-s,0,c]])
    return (P-centre) @ R.T + centre

def project(P, f=700.0):
    """pinhole projection to pixels; Kinect Z is already metric depth from the sensor"""
    z=np.maximum(P[...,2:3], 0.3)
    return np.concatenate([f*P[...,0:1]/z, f*P[...,1:2]/z], axis=-1)

def ang2d(a,b,c):
    u,v=a-b,c-b
    nu=np.linalg.norm(u,axis=-1); nv=np.linalg.norm(v,axis=-1)
    cos=np.clip((u*v).sum(-1)/np.maximum(nu*nv,1e-9),-1,1)
    return np.degrees(np.arccos(cos))

PHIS = [0,10,15,20,30,45,60,75]

files = sorted(glob.glob(os.path.join(ROOT,'Simplified','*.txt')))
print(f"recordings found: {len(files)}")

# --- which joint actually moves, per gesture ---
print("\n### mean true 3D ROM (max-minus-min, degrees) by gesture, first 40 recordings each")
import collections
rom_by_g = collections.defaultdict(lambda: collections.defaultdict(list))
seen = collections.Counter()
for p in files:
    g = os.path.basename(p).split('_')[2]
    if seen[g] >= 40: continue
    P = load(p)
    if P is None or len(P) < 10: continue
    seen[g]+=1
    for nm,(a,b,c) in ANGLES.items():
        th = ang(P[:,J[a]], P[:,J[b]], P[:,J[c]])
        rom_by_g[g][nm].append(th.max()-th.min())
hdr = f"{'gest':<5}" + "".join(f"{n:>12}" for n in ANGLES) + f"{'n':>6}"
print(hdr); print("-"*len(hdr))
for g in sorted(rom_by_g):
    row=f"{g:<5}"+"".join(f"{np.mean(rom_by_g[g][n]):>12.1f}" for n in ANGLES)+f"{seen[g]:>6}"
    print(row)

# --- the experiment: how wrong is the measurement if the camera is off-axis? ---
print("\n### ROM error vs camera azimuth  (true 3D ROM  vs  ROM measured from the projected 2D view)")
rows=[]
N=0
for p in files:
    P=load(p)
    if P is None or len(P)<10: continue
    N+=1
    if N>600: break
    centre = P[:,J['SpineBase']].mean(0)
    base = os.path.basename(p)[:-4].split('_')
    for nm,(a,b,c) in ANGLES.items():
        th3 = ang(P[:,J[a]],P[:,J[b]],P[:,J[c]])
        rom3 = th3.max()-th3.min()
        if rom3 < 15: continue              # joint barely moves in this recording — skip
        for phi in PHIS:
            Q = project(rotate_y(P,phi,centre))
            th2 = ang2d(Q[:,J[a]],Q[:,J[b]],Q[:,J[c]])
            rows.append((base[0],base[2],base[4],base[5],nm,phi,rom3,th2.max()-th2.min(),
                         float(np.mean(np.abs(th2-th3)))))

import csv
with open(OUT,'w',newline='') as fh:
    w=csv.writer(fh); w.writerow(['subject','gesture','correct','position','joint','azimuth_deg',
                                  'rom_true_3d','rom_measured_2d','mean_abs_frame_err'])
    w.writerows(rows)

arr = {}
for r in rows: arr.setdefault(r[5],[]).append((r[6],r[7],r[8]))
print(f"{'azimuth':>8} {'n':>6} {'ROM err mean':>13} {'ROM err p95':>12} {'ROM err max':>12} {'frame err mean':>15}")
print("-"*72)
for phi in PHIS:
    v=np.array(arr[phi]); e=np.abs(v[:,1]-v[:,0])
    print(f"{phi:>6}° {len(v):>6} {e.mean():>12.1f}° {np.percentile(e,95):>11.1f}° {e.max():>11.1f}° {v[:,2].mean():>14.1f}°")
print(f"\nrows written: {len(rows)}  ->  {OUT}")
print("each row is one (camera azimuth -> measured ROM, true ROM) training pair")
