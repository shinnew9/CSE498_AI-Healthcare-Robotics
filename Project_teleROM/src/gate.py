"""F1 — the capture-validity gate.

It answers two questions, with different evidence behind each, and the distinction matters when
reporting.

**Question 1, framing.** Deterministic checks on the keypoints: is every joint the angle needs
inside the frame, are the limb segments anatomically plausible, is the estimator tracking two
distinct legs, is the confidence above floor. These caught every failure in the 2026-11-15 pilot.

They cannot be evaluated on UI-PRMD or IntelliRehabDS, because both are synthetic projections of
3D skeletons with the camera aimed perfectly — a joint never leaves the frame, so the checks never
fire. They *can* be evaluated on REHAB24-6, which is real video from two real cameras with an
OptiTrack reference (src/24_rehab_measure.py), and that is where their evidence beyond the four
pilot clips comes from.

**Question 2, viewpoint.** A learned estimate of the error this view will produce, plus the
camera's offset from side-on so the refusal can carry an instruction. Evaluated subject-disjoint
on UI-PRMD.

A clip passes only if both pass. The two are not interchangeable: on REHAB24-6 the framing checks
accept frontal views that are tens of degrees wrong, because nothing is off-frame or merged in
them — they are simply the wrong angle, which is question 2's job.
"""
import numpy as np

MARGIN      = 20     # px from the frame border; nearer than this is a clamp, not a measurement
MIN_KP      = 2.0    # Keypoint R-CNN scores are logits; a tracked joint sits near 10
MIN_KP_PROB = 0.5    # YOLOv8-Pose returns 0-1 probabilities; a tracked joint sits near 0.98.
                     # Passing MIN_KP against those would mark every frame unreliable and the
                     # gate would refuse all 736 clips, so the caller states the scale.
SEG_RATIO   = (0.55, 1.75)
SEG_MIN     = 0.55
MERGE_FRAC  = 0.25
FLEX_RANGE  = (-12.0, 150.0)


def framing_report(pos, W, H, conf=None, other=None, min_kp=MIN_KP):
    """Question 1. `pos` is (frames, 3, 2) for hip/knee/ankle. Returns a list of (code, detail)."""
    out = []
    inside = ((pos[..., 0] > MARGIN) & (pos[..., 0] < W - MARGIN)
              & (pos[..., 1] > MARGIN) & (pos[..., 1] < H - MARGIN)).all(1)
    if inside.mean() < 0.90:
        worst = ["hip", "knee", "ankle"][int(np.argmin([
            ((pos[:, j, 0] > MARGIN) & (pos[:, j, 0] < W - MARGIN) &
             (pos[:, j, 1] > MARGIN) & (pos[:, j, 1] < H - MARGIN)).mean() for j in range(3)]))]
        # name the joint that leaves most often
        out.append(("joint_off_frame",
                    f"the {worst} is outside the frame in {100*(1-inside.mean()):.0f}% of frames"))
    thigh = np.linalg.norm(pos[:, 0] - pos[:, 1], axis=-1)
    shank = np.linalg.norm(pos[:, 2] - pos[:, 1], axis=-1)
    ref = np.median(thigh)
    ratio = shank / np.maximum(thigh, 1e-9)
    sane = ((thigh > SEG_MIN*ref) & (shank > SEG_MIN*ref)
            & (ratio > SEG_RATIO[0]) & (ratio < SEG_RATIO[1]))
    if sane.mean() < 0.80:
        out.append(("implausible_limb",
                    f"hip-knee-ankle is not a plausible leg in {100*(1-sane.mean()):.0f}% of frames"))
    if other is not None:
        d = np.linalg.norm(pos[:, 1:] - other[:, 1:], axis=-1).mean(-1)
        merged = d < MERGE_FRAC * ref
        if merged.mean() > 0.50:
            out.append(("legs_merged",
                        f"the two legs are not told apart in {100*merged.mean():.0f}% of frames"))
    if conf is not None:
        low = conf.min(-1) < min_kp
        if low.mean() > 0.30:
            out.append(("low_confidence",
                        f"the leg keypoints are unreliable in {100*low.mean():.0f}% of frames"))
    return out


def viewpoint_report(pred_err, pred_offset, err_budget):
    """Question 2. Returns (code, detail) or None. `err_budget` is the degrees the caller accepts."""
    if pred_err <= err_budget:
        return None
    side = "left" if pred_offset > 0 else "right"
    move = "right" if pred_offset > 0 else "left"
    return ("bad_viewpoint",
            f"this view is expected to be about {pred_err:.0f}deg wrong; the camera looks "
            f"{abs(pred_offset):.0f}deg too far to the {side} -- move it {move}")


def verdict(framing, viewpoint):
    """Combine into something a patient can act on."""
    reasons = list(framing) + ([viewpoint] if viewpoint else [])
    if not reasons:
        return "measure", []
    return "refilm", reasons


def render(name, decision, reasons):
    lines = [f"{name}", f"  VERDICT: {'measure' if decision=='measure' else 'cannot measure'}"]
    for code, detail in reasons:
        lines.append(f"  - [{code}] {detail}")
    return "\n".join(lines)
