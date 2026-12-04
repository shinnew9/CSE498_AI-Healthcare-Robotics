#!/usr/bin/env python
"""Make the eight pilot_t1 clips safe to publish: the face covered in every frame, the
sound and the phone's metadata gone, and small enough to sit in a git repository.

Two detectors look for the head in every frame, because each misses what the other sees:

* BlazeFace, MediaPipe's face detector (near and far models together, as in src/32),
  finds a face that is turned toward the camera.
* MediaPipe Pose places the head points (nose, eyes, ears, mouth) even when the face is
  side-on or turned away, which is most of a side-view clip.

Both can be fooled by these clips, and the knee is what the project measures, so neither
may cover it by mistake. When the head is out of shot, Pose sometimes fits a whole small
skeleton onto the legs and puts the "head" on a knee; its shoulders then sit level with its
hips. A pose counts only if the nose is above the shoulders and the shoulders are clearly
above the hips. BlazeFace fires on the two knees seen from the front, which it takes for a
pair of eyes, so one of its boxes is used only if it sits above the shoulder line of the
nearest believable pose (within SHOULDER_REACH frames); with no such pose near, it is used.

Every box is grown well past the face, and each frame is covered with the boxes of its
neighbours too (HOLD frames either side), so a frame where both detectors blink is still
covered. A box that comes within EDGE of its own size of the frame edge is stretched to
the edge, because a face half out of shot is found smaller than it is and its chin or
nose can show past the box. The cover is solid grey, not a blur, so nothing can be
recovered from it.

Neither detector recognises a head bent down, as when the person leans over to pick up
the angle card, and looking at the masked clips frame by frame found the face in two of
the landscape (front view) clips that way. In those four clips the head is always in the
top TOP_BAND of the frame when it is in shot, and the knees are below it, so that band is
covered in every frame as well. In the four portrait (side view) clips the knee is too
high in the frame for a band, so every third frame of them was looked at and the two
times the face showed are covered by hand (MANUAL).

Then the output is checked: BlazeFace is run again on every frame of every masked clip,
at a lower threshold than was used to find the faces. A hit counts as a face by the same
shoulder rule. A face it finds there is added to the boxes and the clip is written and
checked again (up to ROUNDS times); one still found after that stops the script. The hits below the shoulders are counted
in the report; look at those frames by eye before publishing.

    rom/bin/python src/39_mask_pilot_videos.py
    rom/bin/python src/39_mask_pilot_videos.py --sheet   # also a contact sheet per clip

Writes data/raw/pilot_t1/video_masked/<clip>.mp4 (H.264, short side 720 px, no audio).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/raw/pilot_t1/video"
OUT = ROOT / "data/raw/pilot_t1/video_masked"
SHORT = 720          # output short side, px
HOLD = 10            # frames either side whose boxes also cover this one (~0.33 s)
FIND_CONF = 0.3      # BlazeFace threshold when looking for faces to cover
CHECK_CONF = 0.2     # ... and when checking the result: stricter on purpose
GREY = (90, 90, 90)
EDGE = 0.35          # see the docstring
TOP_BAND = 0.40      # landscape clips: share of the frame height covered in every frame
# (first frame, last frame, x0, y0, x1, y1 as shares of the frame), found by eye
MANUAL = {
    "FrameIn_RightVertical": [(222, 298, 0.0, 0.0, 0.80, 0.35)],   # leans down for the card
    "FrameOut_LeftVertical": [(552, 585, 0.0, 0.0, 0.80, 0.35)],   # leans forward to stand
}
ROUNDS = 3           # write, check, cover what the check found, write again
SHOULDER_REACH = 15  # frames to look for a believable pose when this one has none
TORSO_MIN = 0.12     # shoulders must be this far above the hips, as a share of frame height
HEAD = list(range(11))          # MediaPipe Pose: nose, eyes, ears, mouth
SH, HP = (11, 12), (23, 24)     # shoulders, hips


def load_p9():
    spec = importlib.util.spec_from_file_location("p9", ROOT / "src/09_pose_pilot.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


p9 = load_p9()


def out_size(W, H):
    if W >= H:
        return int(round(W * SHORT / H / 2) * 2), SHORT
    return SHORT, int(round(H * SHORT / W / 2) * 2)


def read(path, w, h, hdr):
    """Frames at the output size, upright, tone-mapped to ordinary video colours."""
    vf = (p9.TONEMAP + "," if hdr else "") + f"scale={w}:{h}:flags=area,format=rgb24"
    cmd = [p9.FFMPEG, "-v", "error", "-i", str(path), "-vf", vf,
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    n = w * h * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=n * 2)
    try:
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        proc.stdout.close()
        proc.wait()


def face_boxes(dets, w, h):
    out = []
    for d in dets or []:
        b = d.location_data.relative_bounding_box
        cx, cy = (b.xmin + b.width / 2) * w, (b.ymin + b.height / 2) * h
        s = max(b.width * w, b.height * h) * 2.6          # forehead, hair, chin, ears
        out.append((cx - s / 2, cy - s * 0.6, cx + s / 2, cy + s * 0.45, cy))
    return out


def believable(lm):
    """False for no pose, and for a skeleton folded onto the legs (see the docstring)."""
    if lm is None:
        return False
    L = lm.landmark
    sh = (L[SH[0]].y + L[SH[1]].y) / 2
    hip = (L[HP[0]].y + L[HP[1]].y) / 2
    return L[0].y < sh and hip - sh > TORSO_MIN


def nearest(vals, i, reach=SHOULDER_REACH):
    for d in range(reach + 1):
        for j in (i - d, i + d):
            if 0 <= j < len(vals) and vals[j] is not None:
                return vals[j]
    return None


def head_box(lm, w, h):
    if not believable(lm):
        return []
    p = np.array([(l.x * w, l.y * h) for l in lm.landmark])
    head = p[HEAD]
    torso = np.linalg.norm(p[list(SH)].mean(0) - p[list(HP)].mean(0))
    spread = np.ptp(head, axis=0).max()
    s = max(0.8 * torso, 3.0 * spread, 0.08 * max(w, h))
    cx, cy = head.mean(0)
    return [(cx - s / 2, cy - s * 0.6, cx + s / 2, cy + s * 0.5, cy)]


def find(path, w, h, hdr):
    import mediapipe as mp
    fd, mpose = mp.solutions.face_detection, mp.solutions.pose
    faces, heads, shoulder_y, n_face, n_pose = [], [], [], 0, 0
    with fd.FaceDetection(model_selection=0, min_detection_confidence=FIND_CONF) as near, \
            fd.FaceDetection(model_selection=1, min_detection_confidence=FIND_CONF) as far, \
            mpose.Pose(model_complexity=1, min_detection_confidence=0.3,
                       min_tracking_confidence=0.3) as pose:
        for img in read(path, w, h, hdr):
            img = np.ascontiguousarray(img)
            f = face_boxes(near.process(img).detections, w, h) + \
                face_boxes(far.process(img).detections, w, h)
            lm = pose.process(img).pose_landmarks
            hb = head_box(lm, w, h)
            shoulder_y.append(max(lm.landmark[k].y for k in SH) * h if believable(lm) else None)
            faces.append(f)
            heads.append(hb)
    sy = [nearest(shoulder_y, i) for i in range(len(faces))]
    boxes = []
    for i, (f, hb) in enumerate(zip(faces, heads)):
        f = [b for b in f if sy[i] is None or b[4] < sy[i]]
        n_face += bool(f)
        n_pose += bool(hb)
        boxes.append([b[:4] for b in f + hb])
    return boxes, sy, n_face, n_pose


def cover(img, boxes, w, h):
    img = img.copy()
    for x0, y0, x1, y1 in boxes:
        m = EDGE * max(x1 - x0, y1 - y0)
        x0, y0 = (0 if x0 < m else x0), (0 if y0 < m else y0)
        x1, y1 = (w if x1 > w - m else x1), (h if y1 > h - m else y1)
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(w, int(np.ceil(x1))), min(h, int(np.ceil(y1)))
        if x1 > x0 and y1 > y0:
            img[y0:y1, x0:x1] = GREY
    return img


def write(path, dst, w, h, hdr, fps, boxes):
    cmd = [p9.FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-",
           "-c:v", "libx264", "-preset", "slow", "-crf", "26", "-pix_fmt", "yuv420p",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-an", "-map_metadata", "-1", "-movflags", "+faststart", str(dst)]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = len(boxes)
    for i, img in enumerate(read(path, w, h, hdr)):
        near = [b for j in range(max(0, i - HOLD), min(n, i + HOLD + 1)) for b in boxes[j]]
        out = cover(img, near, w, h)
        if w > h:                     # drawn here, not in cover(), so it is not stretched
            out[:int(np.ceil(TOP_BAND * h))] = GREY
        for f0, f1, x0, y0, x1, y1 in MANUAL.get(path.stem, []):
            if f0 <= i <= f1:
                out[int(y0 * h):int(np.ceil(y1 * h)), int(x0 * w):int(np.ceil(x1 * w))] = GREY
        enc.stdin.write(out.tobytes())
    enc.stdin.close()
    if enc.wait():
        raise SystemExit(f"ffmpeg failed on {dst.name}")


def check(dst, w, h, shoulder_y):
    """Every frame of the published file, through BlazeFace again.
    Returns (frames with any hit, {frame: boxes of the hits above the shoulders})."""
    import mediapipe as mp
    fd = mp.solutions.face_detection
    hits, faces = [], {}
    with fd.FaceDetection(model_selection=0, min_detection_confidence=CHECK_CONF) as near, \
            fd.FaceDetection(model_selection=1, min_detection_confidence=CHECK_CONF) as far:
        for i, img in enumerate(read(dst, w, h, False)):
            img = np.ascontiguousarray(img)
            ds = list(near.process(img).detections or []) + list(far.process(img).detections or [])
            if not ds:
                continue
            hits.append(i)
            sy = shoulder_y[i] if i < len(shoulder_y) else None   # already the nearest
            for fb in face_boxes(ds, w, h):
                if sy is None or fb[4] < sy:
                    faces.setdefault(i, []).append(fb[:4])
    return hits, faces


def sheet(dst, w, h, path_png, n=12):
    from PIL import Image
    frames = list(read(dst, w, h, False))
    pick = np.linspace(0, len(frames) - 1, n).astype(int)
    tw = 320
    th = int(round(h * tw / w))
    S = Image.new("RGB", (tw * 4, th * ((n + 3) // 4)), "white")
    for k, i in enumerate(pick):
        S.paste(Image.fromarray(frames[i]).resize((tw, th)), ((k % 4) * tw, (k // 4) * th))
    S.save(path_png, quality=80)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="*", help="clip names to redo (default: all eight)")
    ap.add_argument("--sheet", action="store_true", help="write a contact sheet per clip")
    ap.add_argument("--sheet-dir", default=str(ROOT / "results_full/face_frames"))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    per_clip = OUT / "report"
    per_clip.mkdir(exist_ok=True)
    failed = []
    for src in sorted(SRC.glob("*.MOV")):
        if a.clips and src.stem not in {Path(c).stem for c in a.clips}:
            continue
        W, H, fps, dur, hdr = p9.probe(src)
        w, h = out_size(W, H)
        boxes, shoulder_y, n_face, n_pose = find(src, w, h, hdr)
        dst = OUT / (src.stem + ".mp4")
        added = 0
        for rnd in range(ROUNDS):
            write(src, dst, w, h, hdr, fps, boxes)
            hits, faces = check(dst, w, h, shoulder_y)
            if not faces or rnd == ROUNDS - 1:
                break
            for i, fb in faces.items():
                boxes[i] = boxes[i] + fb
                added += 1
        r = {"clip": dst.name, "size": f"{w}x{h}", "frames": len(boxes),
             "frames_face_detector": n_face, "frames_pose_head": n_pose,
             "frames_left_uncovered": sum(1 for b in boxes if not b),
             "check_hits_below_shoulders": len(hits) - len(faces),
             "frames_covered_after_check": added,
             "check_faces_above_shoulders": sorted(faces), "mb": round(dst.stat().st_size / 1e6, 1)}
        (per_clip / f"{src.stem}.json").write_text(json.dumps(r, indent=1))
        print(f"{dst.name:<30} {w}x{h} {len(boxes):4d} fr  face {n_face:4d}  pose-head {n_pose:4d}"
              f"  hits {len(hits)} (faces above shoulders {len(faces)}, added {added})"
              f"  {r['mb']} MB", flush=True)
        if faces:
            failed.append(dst.name)
        if a.sheet:
            Path(a.sheet_dir).mkdir(parents=True, exist_ok=True)
            sheet(dst, w, h, Path(a.sheet_dir) / f"{src.stem}_masked.jpg")
    report = [json.loads(f.read_text()) for f in sorted(per_clip.glob("*.json"))]
    (OUT / "masking_report.json").write_text(json.dumps(report, indent=1))
    if failed:
        raise SystemExit("A FACE WAS STILL FOUND in: " + ", ".join(failed) + " (do not publish)")


if __name__ == "__main__":
    main()
