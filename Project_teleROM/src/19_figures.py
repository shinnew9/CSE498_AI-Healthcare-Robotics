#!/usr/bin/env python
"""Regenerate every figure in results_full/ that was previously made ad hoc.

Each figure in the report now has a named function here, so `docs/REPORT-DRAFT.md`
no longer carries a "these figures have no generating script" gap.

    python src/19_figures.py                 # all of them
    python src/19_figures.py uiprmd_looks_like pilot_reps_after_cut
    python src/19_figures.py --list

Needs the psyinsight interpreter (numpy, scipy, matplotlib, PIL):

    python src/19_figures.py

Figures that read the *original* .MOV files (pilot_gt_frames, and
pilot_framing_failure via video_deid/) are skipped with a message if those
files are absent, so the script still runs on a checkout that only has the
shareable crops.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results_full"      # inputs: always here
OUT = ROOT / "results_full"          # outputs: follows --out
PILOT = ROOT / "data/raw/pilot_t0"

# ----------------------------------------------------------------------------
# shared helpers
# ----------------------------------------------------------------------------

def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _font(size: int):
    from PIL import ImageFont
    try:
        return ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _duration(path: Path) -> float:
    """ffprobe is not installed here; parse ffmpeg's own banner instead."""
    p = subprocess.run(["ffmpeg", "-i", str(path)], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.?\d*)", p.stderr)
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def _size(path: Path) -> tuple[int, int]:
    """Displayed size. The `\\d{3,5}` guard keeps the codec tag (0x31637661)
    from matching as a resolution."""
    p = subprocess.run(["ffmpeg", "-i", str(path)], capture_output=True, text=True)
    vid = re.search(r"Video:.*", p.stderr).group(0)
    m = re.search(r",\s(\d{3,5})x(\d{3,5})[\s,]", vid)
    return int(m.group(1)), int(m.group(2))


def _need(paths, what: str) -> bool:
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        print(f"  SKIP — {what} needs files that are not here:")
        for p in missing:
            print(f"         {p}")
        return False
    return True


def _wrap(draw, text, font, maxw):
    out, cur = [], ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if draw.textlength(trial, font=font) <= maxw or not cur:
            cur = trial
        else:
            out.append(cur)
            cur = word
    if cur:
        out.append(cur)
    return out


# ----------------------------------------------------------------------------
# 1. what_dataset_looks_like — IntelliRehabDS is coordinates, not video
# ----------------------------------------------------------------------------

def fig_what_dataset_looks_like():
    """Answers 'what does the public dataset actually look like?' — it is 25
    joint coordinates per frame and contains no image anywhere."""
    D = ROOT / "data/raw/IntelliRehabDS/Simplified"
    if not _need([D], "what_dataset_looks_like"):
        return
    cands = sorted(D.glob("*_stand.txt"), key=lambda p: -p.stat().st_size)
    f = cands[0]
    a = np.array([[float(v) for v in L.split(",")]
                  for L in f.read_text().strip().splitlines()]).reshape(-1, 25, 3)
    print(f"  {f.name}: {a.shape[0]} frames x 25 joints x 3 coords")

    EDGES = [(0, 1), (1, 20), (20, 2), (2, 3), (20, 4), (4, 5), (5, 6), (6, 7),
             (20, 8), (8, 9), (9, 10), (10, 11), (0, 12), (12, 13), (13, 14),
             (14, 15), (0, 16), (16, 17), (17, 18), (18, 19)]
    LEG = {(12, 13), (13, 14), (14, 15), (16, 17), (17, 18), (18, 19)}

    idx = np.linspace(0, len(a) - 1, 4).astype(int)
    fig, axes = plt.subplots(1, 4, figsize=(12, 4.8))
    for ax, i in zip(axes, idx):
        p = a[i]
        for e in EDGES:
            leg = e in LEG
            ax.plot([p[e[0], 0], p[e[1], 0]], [p[e[0], 1], p[e[1], 1]],
                    color="#d62728" if leg else "#1f77b4",
                    lw=3.2 if leg else 1.8, zorder=2)
        ax.plot(p[:, 0], p[:, 1], "o", ms=4.5, color="#222", zorder=3)
        ax.set_aspect("equal")
        ax.set_title(f"frame {i}", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(
        "IntelliRehabDS — this is the ENTIRE content of one file.\n"
        "25 joint coordinates per frame. There is no image anywhere in the "
        "dataset.  (red = legs)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "what_dataset_looks_like.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 2. uiprmd_looks_like — same idea, but the knee actually bends
# ----------------------------------------------------------------------------

def _uiprmd_load(m: int, s: int):
    K = ROOT / "data/raw/UI-PRMD/Movements/Kinect"
    p = np.loadtxt(K / "Positions" / f"m{m:02d}_s{s:02d}_positions.txt").reshape(-1, 22, 3)
    a = np.radians(np.loadtxt(K / "Angles" / f"m{m:02d}_s{s:02d}_angles.txt").reshape(-1, 22, 3))
    return p, a


def fig_uiprmd_looks_like():
    """UI-PRMD is also coordinates only. Shown to make the point that its knee
    range is the clinical one, which IntelliRehabDS's is not."""
    K = ROOT / "data/raw/UI-PRMD/Movements/Kinect"
    if not _need([K], "uiprmd_looks_like"):
        return
    uc = _load_module(ROOT / "src/uiprmd_common.py", "uiprmd_common")
    PAR = uc.PAR
    LEG = {(14, 15), (15, 16), (16, 17), (18, 19), (19, 20), (20, 21)}

    def knee_flex(P):
        u, v = P[:, 14] - P[:, 15], P[:, 16] - P[:, 15]
        c = (u * v).sum(-1) / np.maximum(
            np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-9)
        return 180 - np.degrees(np.arccos(np.clip(c, -1, 1)))

    SHOW = [(1, "m01 — deep squat"), (5, "m05 — sit to stand"),
            (7, "m07 — standing shoulder abduction")]
    fig, axes = plt.subplots(len(SHOW), 5, figsize=(13, 4.0 * len(SHOW)))
    for r, (m, title) in enumerate(SHOW):
        p, a = _uiprmd_load(m, 1)
        P = uc.fk(p, a)
        fl = knee_flex(P)
        idx = np.linspace(0, len(P) - 1, 5).astype(int)
        print(f"  {title:38s} {len(P):5d} frames   knee flexion "
              f"{fl.min():5.1f} - {fl.max():5.1f} deg")
        for c, i in enumerate(idx):
            ax = axes[r, c]
            q = P[i]
            for j in range(1, 22):
                e = (PAR[j], j)
                leg = e in LEG
                ax.plot([q[e[0], 0], q[e[1], 0]], [q[e[0], 1], q[e[1], 1]],
                        color="#d62728" if leg else "#1f77b4",
                        lw=3.2 if leg else 1.8)
            ax.plot(q[:, 0], q[:, 1], "o", ms=4, color="#222")
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"knee {fl[i]:.0f}°", fontsize=10)
            if c == 0:
                ax.set_ylabel(title, fontsize=10)
    fig.suptitle(
        "UI-PRMD — also coordinates only, no images.  Same 'stick figure' idea, "
        "but the knee actually bends.", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "uiprmd_looks_like.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 3. uiprmd_vs_intellirehab — why the proposal's headline numbers were optimistic
# ----------------------------------------------------------------------------

def fig_uiprmd_vs_intellirehab():
    """The same method on the same joint gives different answers because the
    error scales with the arc being measured."""
    fu = RESULTS / "uiprmd_error_vs_viewpoint.csv"
    fi = RESULTS / "error_vs_viewpoint.csv"
    if not _need([fu, fi], "uiprmd_vs_intellirehab"):
        print("         run src/13_uiprmd_error_vs_viewpoint.py and "
              "src/02_error_vs_viewpoint.py first")
        return
    U = [r for r in csv.DictReader(fu.open()) if r["joint"].startswith("knee")]
    I = [r for r in csv.DictReader(fi.open()) if r["joint"].startswith("knee")]

    def arr(rows):
        return (np.array([float(r["dev_from_best"]) for r in rows]),
                np.array([abs(float(r["rom_abs_err"])) for r in rows]),
                np.array([float(r["rom_true"]) for r in rows]))

    du, eu, ru = arr(U)
    di, ei, ri = arr(I)

    d = np.concatenate([du, di]); e = np.concatenate([eu, ei])
    r = np.concatenate([ru, ri]); m20 = (d >= 15) & (d <= 25)
    BINS = [(20, 40), (40, 60), (60, 80), (80, 100), (100, 140)]
    print("  error at ~20° off, by the size of the arc being measured")
    print(f"  {'true ROM':>14s} {'n':>6s} {'median err':>11s} {'<=5deg':>8s}")
    for lo, hi in BINS:
        s = m20 & (r >= lo) & (r < hi)
        if s.sum() > 20:
            print(f"  {lo:4d}-{hi:3d}° {s.sum():10d} {np.median(e[s]):10.1f}° "
                  f"{100 * (e[s] <= 5).mean():7.0f}%")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    ax = axes[0]
    for dd, ee, lab, c in ((di, ei, "IntelliRehabDS  (median arc 28°)", "#1f77b4"),
                           (du, eu, "UI-PRMD  (median arc 94°)", "#d62728")):
        xs = sorted(set(dd)); ys = [np.median(ee[dd == x]) for x in xs]
        ax.plot(xs, ys, "o-", color=c, label=lab, lw=2)
    ax.axhline(5, ls=":", color="k", lw=1)
    ax.text(2, 5.6, "5° clinical tolerance", fontsize=8)
    ax.set_xlabel("camera deviation from best view (°)")
    ax.set_ylabel("median |ROM error| (°)")
    ax.set_title("Same method, same joint, different range", fontsize=11)
    ax.legend(fontsize=8); ax.grid(alpha=.3)

    ax = axes[1]
    for dd, ee, lab, c in ((di, ei, "IntelliRehabDS", "#1f77b4"),
                           (du, eu, "UI-PRMD", "#d62728")):
        xs = sorted(set(dd)); ys = [100 * (ee[dd == x] <= 5).mean() for x in xs]
        ax.plot(xs, ys, "o-", color=c, label=lab, lw=2)
    ax.set_xlabel("camera deviation from best view (°)")
    ax.set_ylabel("share within 5° (%)")
    ax.set_title("Clinically usable fraction", fontsize=11)
    ax.legend(fontsize=8); ax.grid(alpha=.3); ax.set_ylim(0, 105)

    ax = axes[2]
    cent, med, n = [], [], []
    for lo, hi in BINS:
        s = m20 & (r >= lo) & (r < hi)
        if s.sum() > 20:
            cent.append((lo + hi) / 2); med.append(np.median(e[s])); n.append(s.sum())
    ax.plot(cent, med, "o-", color="#2ca02c", lw=2)
    for x, y, k in zip(cent, med, n):
        ax.annotate(f"n={k}", (x, y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=7)
    ax.axhline(5, ls=":", color="k", lw=1)
    ax.axvspan(20, 40, color="#1f77b4", alpha=.10)
    ax.text(30, ax.get_ylim()[1] * 0.92, "IntelliRehabDS\nlives here",
            ha="center", fontsize=8, color="#1f77b4")
    ax.axvspan(90, 140, color="#d62728", alpha=.10)
    ax.text(115, ax.get_ylim()[1] * 0.92, "post-surgery\nrehab range",
            ha="center", fontsize=8, color="#d62728")
    ax.set_xlabel("true knee ROM being measured (°)")
    ax.set_ylabel("median |ROM error| at 20° off (°)")
    ax.set_title("Why the numbers differ: error scales with the arc", fontsize=11)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / "uiprmd_vs_intellirehab.png", dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 4. deid_verify — the masked band, sampled across each clip
# ----------------------------------------------------------------------------

def fig_deid_verify():
    """Contact sheet of the top band of every de-identified clip, six moments
    each. The evidence that nothing leaks through the mask."""
    from PIL import Image, ImageDraw
    D = PILOT / "video_deid"
    FRAC = {"LeftVertical": 0.30, "RightVertical": 0.30,
            "LeftHorizontal": 0.42, "RightHorizontal": 0.44}
    clips = [(n, D / f"{n}_deid.mp4") for n in FRAC]
    if not _need([p for _, p in clips], "deid_verify"):
        print("         run src/08_deidentify.py --apply first")
        return
    tmp = OUT / "_deid_tmp"
    tmp.mkdir(exist_ok=True)
    rows = []
    for name, f in clips:
        dur = _duration(f)
        strips = []
        for i in range(6):
            t = dur * (i + 0.5) / 6
            png = tmp / f"v_{i}.png"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.2f}",
                            "-i", str(f), "-frames:v", "1", "-f", "image2", str(png)],
                           capture_output=True)
            im = Image.open(png).convert("RGB")
            W, H = im.size
            strips.append(im.crop((0, 0, W, int(H * FRAC[name]))))
        rows.append((name, strips))

    tw = 320
    bands = []
    for name, strips in rows:
        th = int(round(tw * strips[0].height / strips[0].width))
        band = Image.new("RGB", (6 * (tw + 4) + 4, th + 22), (20, 20, 20))
        d = ImageDraw.Draw(band)
        for i, im in enumerate(strips):
            band.paste(im.resize((tw, th), Image.LANCZOS), (4 + i * (tw + 4), 18))
        d.text((5, 3), name + "_deid.mp4", fill=(255, 220, 0))
        bands.append(band)
    Wd = max(b.width for b in bands)
    Ht = sum(b.height + 4 for b in bands)
    sh = Image.new("RGB", (Wd, Ht), (20, 20, 20))
    y = 0
    for b in bands:
        sh.paste(b, (0, y)); y += b.height + 4
    sh.save(OUT / "deid_verify.png")
    for p in tmp.glob("v_*.png"):
        p.unlink()
    tmp.rmdir()
    print(f"  {sh.size[0]}x{sh.size[1]}")


# ----------------------------------------------------------------------------
# 5. pilot_framing_failure — the joint the angle needs is outside the frame
# ----------------------------------------------------------------------------

def fig_pilot_framing_failure():
    """Two frames, each with the frame boundary drawn in red, at the end of the
    range where the needed joint has left it."""
    from PIL import Image, ImageDraw
    D = PILOT / "video_deid"
    SHOTS = [("LeftVertical_deid.mp4", 16.1 - 7.5, "side view — knee extended",
              "knee and foot are beyond the LEFT edge"),
             ("LeftHorizontal_deid.mp4", 12.2 - 3.0, "front view — knee flexed",
              "ankle is below the BOTTOM edge")]
    if not _need([D / n for n, *_ in SHOTS], "pilot_framing_failure"):
        print("         run src/08_deidentify.py --apply first")
        return
    p9 = _load_module(ROOT / "src/09_pose_pilot.py", "pose_pilot")

    panels = []
    for name, t, title, why in SHOTS:
        clip = D / name
        w, h, fps, dur, hdr = p9.probe(clip)
        i, img = next(p9.frames(clip, w, h, hdr, (t, t + 0.2)))
        im = Image.fromarray(img.copy())
        d = ImageDraw.Draw(im)
        d.rectangle([3, 3, w - 4, h - 4], outline=(255, 0, 0), width=12)
        panels.append((im, title, why))

    TH, GAP = 600, 18
    scaled = [(im.resize((int(TH * im.width / im.height), TH), Image.LANCZOS), a, b)
              for im, a, b in panels]
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    f_t, f_w, f_n = _font(22), _font(20), _font(17)
    capH = max(len(_wrap(probe, b, f_w, im.width)) for im, a, b in scaled) * 26 + 34
    Wtot = sum(s[0].width for s in scaled) + GAP * 3
    sh = Image.new("RGB", (Wtot, 58 + TH + capH + 34), (18, 18, 18))
    d = ImageDraw.Draw(sh)
    d.text((GAP, 16), "Pilot 2026-11-15 — why no knee angle could be extracted",
           fill=(255, 230, 80), font=_font(27))
    ox = GAP
    for im, title, why in scaled:
        sh.paste(im, (ox, 56))
        y = 56 + TH + 8
        d.text((ox, y), title, fill=(255, 255, 255), font=f_t); y += 28
        for ln in _wrap(d, why, f_w, im.width):
            d.text((ox, y), ln, fill=(255, 120, 110), font=f_w); y += 25
        ox += im.width + GAP
    d.text((GAP, sh.height - 26),
           "Red = frame boundary.  The joint the angle needs is outside it at "
           "the end of the range that matters.",
           fill=(170, 170, 170), font=f_n)
    sh.save(OUT / "pilot_framing_failure.png")
    print(f"  {sh.size[0]}x{sh.size[1]}")


# ----------------------------------------------------------------------------
# 6. pilot_reps_after_cut — five reps per leg, counted from the silhouette
# ----------------------------------------------------------------------------

def fig_pilot_reps_after_cut():
    """Counts reps in the two side clips from a silhouette signal (leftmost dark
    pixel in a horizontal band at leg height) to confirm the trim left five."""
    from scipy.signal import find_peaks, medfilt
    D = PILOT / "video_crop"
    clips = sorted(D.glob("*Vertical_crop.mp4"))
    if not _need(clips or [D / "LeftVertical_crop.mp4"], "pilot_reps_after_cut"):
        print("         run src/08_deidentify.py --apply (crop mode) first")
        return

    SW = 240
    CUT = 0.16   # the side clips had 16% taken off the top
    # the leg band was 0.42-0.62 of the ORIGINAL height; map into cropped coords
    B0, B1 = (0.42 - CUT) / (1 - CUT), (0.62 - CUT) / (1 - CUT)
    print(f"  leg band in cropped frame: {B0:.3f} - {B1:.3f} of height")

    res = []
    for f in clips:
        dur = _duration(f)
        W, H = _size(f)
        sh = int(round(SW * H / W)); sh -= sh % 2
        q = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-vf",
                            f"scale={SW}:{sh},format=gray", "-f", "rawvideo", "-"],
                           capture_output=True)
        a = np.frombuffer(q.stdout, np.uint8)
        n = len(a) // (SW * sh)
        a = a[:n * SW * sh].reshape(n, sh, SW)
        t = np.arange(n) * dur / n
        dark = a < 70
        cols = dark[:, int(sh * B0):int(sh * B1), :].any(1)
        x = np.array([np.argmax(c) if c.any() else SW for c in cols], float)
        s = medfilt(-x, 5)
        z = (s - np.median(s)) / (s.std() + 1e-9)
        pk, _ = find_peaks(z, prominence=0.7, distance=int(n / dur * 0.9))
        res.append((f.stem, dur, t[pk], z, t, W, H))

    fig, axes = plt.subplots(len(res), 1, figsize=(11, 2.5 * len(res)))
    axes = np.atleast_1d(axes)
    for ax, (k, dur, tp, z, t, W, H) in zip(axes, res):
        ax.plot(t, z, lw=1.3)
        ax.plot(tp, np.interp(tp, t, z), "v", ms=12, color="#d62728")
        for i, x_ in enumerate(tp):
            ax.text(x_, np.interp(x_, t, z) + .3, str(i + 1),
                    ha="center", fontsize=11, weight="bold")
        ax.set_title(f"{k}   {W}x{H}   {dur:.1f}s   —  {len(tp)} reps", fontsize=11)
        ax.grid(alpha=.3)
        print(f"  {k:24s} {dur:5.1f}s  reps={len(tp)}  at {np.round(tp, 2).tolist()}")
    axes[-1].set_xlabel("time in cropped clip (s)")
    fig.tight_layout()
    fig.savefig(OUT / "pilot_reps_after_cut.png", dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 7. pilot_viewpoint_real — what the frontal view loses, on real cameras
# ----------------------------------------------------------------------------

def fig_pilot_viewpoint_real():
    """The viewpoint effect measured on two real phones filming the same reps,
    rather than on a virtual camera."""
    G = PILOT / "ground_truth"
    # The clock offset between the two phones is not a constant we chose: it is
    # the cross-correlation peak that src/11_pilot_ground_truth.py found, read
    # back from its own output so the figure cannot drift away from it.
    PAIRS = [("RightVertical", "RightHorizontal", "Right leg", 5.10),
             ("LeftVertical", "LeftHorizontal", "Left leg", -6.00)]
    pv = RESULTS / "pilot_paired_views.csv"
    if pv.exists():
        off = {r["side_clip"]: float(r["sync_offset_s"])
               for r in csv.DictReader(pv.open())}
        PAIRS = [(a, b, c, off.get(a, d)) for a, b, c, d in PAIRS]
        print(f"  clock offsets from {pv.name}: "
              + ", ".join(f"{a} {d:+.2f}s" for a, b, c, d in PAIRS))
    need = [G / f"{n}_gt.csv" for p in PAIRS for n in p[:2]]
    if not _need(need, "pilot_viewpoint_real"):
        print("         run src/11_pilot_ground_truth.py first")
        return

    def load(n):
        """Only valid rows carry a flexion value; the rest are blank with a
        reason. Returns the valid rows only."""
        r = [x for x in csv.DictReader((G / f"{n}_gt.csv").open())
             if x["valid"] == "1" and x["flexion_deg"] != ""]
        return (np.array([float(x["t_s"]) for x in r]),
                np.array([float(x["flexion_deg"]) for x in r]),
                np.ones(len(r), bool))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4),
                             gridspec_kw={"width_ratios": [1.25, 1.25, 1]})
    for ax, (side, front, lab, off) in zip(axes[:2], PAIRS):
        ts, fs, vs = load(side)
        tf, ff, vf = load(front)
        # n is on the label on purpose: the lateral view survives the validity
        # check in only ~4% of frames, and the arc rests on those few points.
        ax.plot(ts[vs], fs[vs], "o", ms=5, color="#1f77b4",
                label=f"side view (0° offset)   arc {np.ptp(fs[vs]):.1f}°  "
                      f"(n={len(fs)})")
        ax.plot(tf[vf] - off, ff[vf], "s", ms=5, color="#d62728",
                label=f"front view (90° offset)  arc {np.ptp(ff[vf]):.1f}°  "
                      f"(n={len(ff)})")
        ax.set_title(f"{lab} — same reps, two real cameras", fontsize=11)
        ax.set_xlabel(f"time (s, front shifted {off:+.2f}s to match clocks)")
        ax.set_ylabel("measured knee flexion (°)")
        ax.set_ylim(-5, 105); ax.grid(alpha=.25)
        ax.legend(fontsize=8, loc="upper right")

    ax = axes[2]
    names, sa, fa = [], [], []
    for side, front, lab, off in PAIRS:
        _, fs, vs = load(side)
        _, ff, vf = load(front)
        names.append(lab); sa.append(np.ptp(fs[vs])); fa.append(np.ptp(ff[vf]))
    x = np.arange(len(names)); w = .36
    ax.bar(x - w / 2, sa, w, color="#1f77b4", label="side (0°)")
    ax.bar(x + w / 2, fa, w, color="#d62728", label="front (90°)")
    for i, (s_, f_) in enumerate(zip(sa, fa)):
        ax.text(i - w / 2, s_ + 1.5, f"{s_:.0f}°", ha="center",
                fontsize=10, weight="bold")
        ax.text(i + w / 2, f_ + 1.5, f"{f_:.0f}°", ha="center",
                fontsize=10, weight="bold")
        # The "front keeps N% of the arc" annotation that used to sit here was
        # removed: it reads as a viewpoint result and the comparison is
        # confounded by the clamped frontal ankle (see the caption).
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel("measured ROM arc (°)")
    ax.set_ylim(0, max(sa) * 1.45)
    ax.set_title("Frontal arc vs lateral arc\n(confounded — see caption)", fontsize=11)
    ax.legend(fontsize=8); ax.grid(alpha=.25, axis="y")
    fig.suptitle("Pilot 2026-11-15 — knee flexion measured from two real "
                 "cameras, valid frames only", fontsize=12, y=1.02)
    # The frontal ankle is pinned to the bottom border in 48-66% of frames, so
    # the small frontal arc measures the framing failure, not foreshortening.
    # The figure is kept as evidence of that failure, labelled so it cannot be
    # read as a viewpoint result.
    fig.text(0.5, -0.06,
             "The frontal ankle sits within 30 px of the bottom edge in 48% "
             "(Left) and 66% (Right) of frames: the small frontal arc is a "
             "joint that could not move,\nnot foreshortening. This is evidence "
             "of a framing failure, not a measurement of what the frontal "
             "viewpoint costs. Lateral n = 14 and 19.",
             ha="center", fontsize=8.5, color="#8b0000")
    fig.tight_layout()
    fig.savefig(OUT / "pilot_viewpoint_real.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    for side, front, lab, off in PAIRS:
        _, fs, vs = load(side)
        _, ff, vf = load(front)
        print(f"  {lab}: side arc {np.ptp(fs[vs]):5.1f}°  front arc "
              f"{np.ptp(ff[vf]):5.1f}°  front keeps "
              f"{100 * np.ptp(ff[vf]) / np.ptp(fs[vs]):4.0f}%  "
              f"(valid frames {vs.sum()} / {vf.sum()})")


# ----------------------------------------------------------------------------
# 8. pilot_gt_frames — eyes on every surviving lateral frame
# ----------------------------------------------------------------------------

def fig_pilot_gt_frames(clip: str = "RightVertical", limit: int = 12):
    """Montage of the frames that passed the validity check, with the chain the
    angle was taken from drawn in green. Reads the ORIGINAL .MOV, which holds
    the face — the output is a leg crop, but the input is not shareable."""
    from PIL import Image, ImageDraw
    gt_f = PILOT / f"ground_truth/{clip}_gt.csv"
    kp_f = PILOT / f"keypoints/stride1/{clip}_kpts.csv"
    mov = PILOT / f"video/{clip}.MOV"
    if not _need([gt_f, kp_f, mov], f"pilot_gt_frames ({clip})"):
        print("         the original .MOV is deliberately not shareable")
        return
    p9 = _load_module(ROOT / "src/09_pose_pilot.py", "pose_pilot")

    gt = list(csv.DictReader(gt_f.open()))
    kp = list(csv.DictReader(kp_f.open()))
    val = [i for i, g in enumerate(gt) if g["valid"] == "1"]
    print(f"  {clip}: {len(val)} valid frames")
    if not val:
        print("  nothing valid to show")
        return
    w, h, fps, dur, hdr = p9.probe(mov)

    def chain(r, s):
        return {k: (float(r[f"{k}_{s}_x"]), float(r[f"{k}_{s}_y"]))
                for k in ("hip", "knee", "ankle")}

    def ang(p):
        a, b, c = (np.array(p["hip"]), np.array(p["knee"]), np.array(p["ankle"]))
        ba, bc = a - b, c - b
        return 180 - np.degrees(np.arccos(np.clip(
            ba @ bc / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9), -1, 1)))

    panels = []
    for i in val[:limit]:
        r = kp[i]
        t = float(gt[i]["t_s"])
        tgt = float(gt[i]["flexion_deg"])
        _, img = next(p9.frames(mov, w, h, hdr, (t, t + 0.2)))
        im = Image.fromarray(img.copy())
        d = ImageDraw.Draw(im)
        for s in "LR":
            p = chain(r, s)
            used = abs(ang(p) - tgt) < 0.6
            col = (0, 235, 0) if used else (150, 150, 150)
            wd = 12 if used else 5
            d.line([p["hip"], p["knee"]], fill=col, width=wd)
            d.line([p["knee"], p["ankle"]], fill=col, width=wd)
            for k, q in p.items():
                rr = 18 if used else 9
                d.ellipse([q[0] - rr, q[1] - rr, q[0] + rr, q[1] + rr],
                          fill=col, outline=(255, 255, 255), width=4)
        d.text((18, int(h * 0.11)), f"{t:.2f}s  {tgt:.0f} deg",
               fill=(255, 255, 0), font=_font(50),
               stroke_width=6, stroke_fill=(0, 0, 0))
        # crop away the head: the montage keeps only the torso-down band
        panels.append(im.crop((0, int(h * 0.10), w, int(h * 0.72))))

    W, cols, pad = 250, 4, 5
    rows = (len(panels) + cols - 1) // cols
    sc = [p.resize((W, int(W * p.height / p.width)), Image.LANCZOS) for p in panels]
    sheet = Image.new("RGB", (cols * (W + pad) + pad,
                              rows * (sc[0].height + pad) + pad), (20, 20, 20))
    for i, p in enumerate(sc):
        sheet.paste(p, (pad + (i % cols) * (W + pad),
                        pad + (i // cols) * (sc[0].height + pad)))
    out = OUT / f"pilot_gt_frames_{clip}.png"
    sheet.save(out)
    print(f"  {out.name}  {sheet.size[0]}x{sheet.size[1]}")


# ----------------------------------------------------------------------------

FIGURES = {
    "what_dataset_looks_like": fig_what_dataset_looks_like,
    "uiprmd_looks_like": fig_uiprmd_looks_like,
    "uiprmd_vs_intellirehab": fig_uiprmd_vs_intellirehab,
    "deid_verify": fig_deid_verify,
    "pilot_framing_failure": fig_pilot_framing_failure,
    "pilot_reps_after_cut": fig_pilot_reps_after_cut,
    "pilot_viewpoint_real": fig_pilot_viewpoint_real,
    "pilot_gt_frames": fig_pilot_gt_frames,
}


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("figures", nargs="*", help="names to build (default: all)")
    ap.add_argument("--list", action="store_true", help="list the names and exit")
    ap.add_argument("--clip", default="RightVertical",
                    help="clip for pilot_gt_frames (default RightVertical)")
    ap.add_argument("--out", type=Path, default=OUT, help="output directory")
    a = ap.parse_args()

    if a.list:
        for k, fn in FIGURES.items():
            first = (fn.__doc__ or "").strip().splitlines()[0]
            print(f"  {k:26s} {first}")
        return

    OUT = a.out
    OUT.mkdir(parents=True, exist_ok=True)

    names = a.figures or list(FIGURES)
    bad = [n for n in names if n not in FIGURES]
    if bad:
        sys.exit(f"unknown figure(s): {', '.join(bad)}  (try --list)")

    for n in names:
        print(f"\n=== {n}")
        if n == "pilot_gt_frames":
            FIGURES[n](a.clip)
        else:
            FIGURES[n]()
    print(f"\ndone -> {OUT}")


if __name__ == "__main__":
    main()
