"""41 - Stage 1 with a second axis: the phone tilted up or down, and corrected from its own sensor.

Why this exists. Stage 1 (02, 13) only turned the camera AROUND the person (azimuth, 0-170 deg in
10 deg steps). A phone propped on a shelf or the floor is also tilted up or down (pitch). The two
differ in one way that matters for the app:

  * azimuth is the phone's direction relative to the PERSON. The phone's sensors cannot know which
    way the person faces, so azimuth cannot be measured, only guided ("sit side-on");
  * pitch is the phone's tilt relative to GRAVITY. The accelerometer measures it directly (in a web
    page: DeviceOrientationEvent.beta), so it can be undone after the fact.

Roll (turning the phone in its own screen plane) rotates the whole picture and leaves every angle in
it unchanged, so it is not simulated.

Method, identical to 13 except for the new axis:
  * UI-PRMD Kinect joints, forward kinematics, metres, subject 3.0 m in front of the camera;
  * turn the person by azimuth a (0-170, step 10) about their own vertical axis, as in 13;
  * tilt the CAMERA by pitch p (-30..+30, step 10) about its own centre: X_cam = R_x(p) X;
  * project through the pinhole, f = 700 px; knee ROM = 5th-95th percentile span of the 2D angle;
  * correction: the app knows p from the phone's sensor (exactly, or with a sensor error e of
    +-2 deg). It turns each 2D point back into a ray, rotates the ray by -(p+e), and re-projects.
    A camera that only rotates about its own centre makes this exact, which is why a pure rotation
    is the model here; a phone that is also moved up or down is a different, untested case.
  * error = |2D ROM - 3D ROM|, with azimuth expressed as the deviation from that recording's own
    best view at pitch 0, folded to 0-90, exactly as in 13.

Usage: ./rom/bin/python src/41_phone_tilt.py data/raw/UI-PRMD/Movements/Kinect results_full/phone_tilt.csv
"""
import sys, os, glob, csv, collections
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from uiprmd_common import fk, angle, rom, rot_y, CM_TO_M, CAM_DIST, AZ, MOVES

ROOT = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else "results_full/phone_tilt.csv"
F = 700.0
PITCH = list(range(-30, 31, 10))
SENSOR_ERR = (-2.0, 2.0)
KNEES = {"knee_L": (14, 15, 16), "knee_R": (18, 19, 20)}


def rx(deg):
    t = np.radians(deg); c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def shoot(P, pitch):
    """Camera at the origin, tilted by `pitch`: world points -> image points (px)."""
    X = P @ rx(pitch).T
    z = np.maximum(X[..., 2:3], 0.3)
    return F * X[..., :2] / z


def untilt(Q, pitch_est):
    """Undo a known camera tilt on image points: pixel -> ray, rotate back, re-project."""
    ray = np.concatenate([Q / F, np.ones_like(Q[..., :1])], -1)
    R = ray @ rx(pitch_est)          # row-vector form of R_x(p)^T applied to each ray
    z = np.maximum(R[..., 2:3], 1e-6)
    return F * R[..., :2] / z


def rom2(Q, i, j, k):
    return rom(angle(Q[:, i], Q[:, j], Q[:, k]))


rows = []; n_rec = 0
for pf in sorted(glob.glob(os.path.join(ROOT, "Positions", "*_positions.txt"))):
    base = os.path.basename(pf).replace("_positions.txt", "")
    af = os.path.join(ROOT, "Angles", base + "_angles.txt")
    if not os.path.exists(af):
        continue
    p = np.loadtxt(pf).reshape(-1, 22, 3) * CM_TO_M
    a = np.radians(np.loadtxt(af).reshape(-1, 22, 3))
    if len(p) < 20:
        continue
    P = fk(p, a)
    c = P[:, 0].mean(0); P = P - c + np.array([0.0, c[1], CAM_DIST]); c = P[:, 0].mean(0)
    mv, sb = int(base[1:3]), int(base[5:7])
    turned = {az: rot_y(P, az, c) for az in AZ}
    used = False
    for nm, (i, j, k) in KNEES.items():
        r3 = rom(angle(P[:, i], P[:, j], P[:, k]))
        if r3 < 20:
            continue
        used = True
        flat = {az: abs(rom2(shoot(turned[az], 0), i, j, k) - r3) for az in AZ}
        bz = min(flat, key=flat.get)
        for az in AZ:
            dev = min(abs(az - bz), 180 - abs(az - bz))
            for pt in PITCH:
                Q = shoot(turned[az], pt)
                e_none = abs(rom2(Q, i, j, k) - r3)
                e_fix = abs(rom2(untilt(Q, pt), i, j, k) - r3)
                e_noisy = max(abs(rom2(untilt(Q, pt + e), i, j, k) - r3) for e in SENSOR_ERR)
                rows.append((sb, mv, MOVES.get(mv, "?"), nm, az, dev, pt, round(r3, 3),
                             round(e_none, 4), round(e_fix, 4), round(e_noisy, 4)))
    n_rec += used

os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["subject", "movement", "movement_name", "joint", "azimuth", "dev_from_best", "pitch",
                "rom_true", "err_uncorrected", "err_corrected", "err_corrected_sensor2deg"])
    w.writerows(rows)

R = np.array([r[5:] for r in rows], float)   # dev, pitch, rom_true, e_none, e_fix, e_noisy
print(f"recordings with an exercised knee: {n_rec}   knee-recordings: {len(rows)//(len(AZ)*len(PITCH))}")
for label, sel in (("ALL KNEES", np.ones(len(R), bool)), ("LARGE BEND (true ROM >= 60)", R[:, 2] >= 60)):
    S = R[sel]
    print(f"\n### {label}: median |ROM error| (deg), rows = deviation from best view, cols = pitch")
    for col, name in ((3, "uncorrected"), (4, "corrected, exact tilt"), (5, "corrected, tilt off by 2 deg")):
        print(f"\n  -- {name}")
        print("  dev\\pitch " + "".join(f"{p:>7}" for p in PITCH))
        for d in sorted(set(S[:, 0].astype(int))):
            line = f"  {d:>8} "
            for p in PITCH:
                m = (S[:, 0] == d) & (S[:, 1] == p)
                line += f"{np.median(S[m, col]):>7.1f}"
            print(line)
    print("\n  share of views within 5 deg, by pitch (side-on views only: deviation <= 10):")
    side = S[S[:, 0] <= 10]
    for col, name in ((3, "uncorrected"), (4, "corrected"), (5, "corrected, +-2 deg sensor")):
        print(f"  {name:>26}: " + "".join(f"{100*(side[side[:,1]==p, col] <= 5).mean():>6.0f}%" for p in PITCH))
