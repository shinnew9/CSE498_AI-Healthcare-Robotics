# Re-edited copies of the 2026-11-15 clips

Trimmed and renamed versions go here. **`../video/` is not to be overwritten.**

Those four originals are the evidence behind two findings in the deck: that the frontal
view produced no knee angle at all because the frame cut the leg at mid-shin, and that
the estimator put both leg keypoint chains on the one leg it could still see. Re-cutting
the files in place would delete the thing those slides are about, and the finding could
not be reproduced if anyone asked.

Name by view, not by phone orientation — see `../../pilot_t1/README.md` for why:

    t0_right_side.MOV     was RightVertical.MOV
    t0_right_front.MOV    was RightHorizontal.MOV
    t0_left_side.MOV      was LeftVertical.MOV
    t0_left_front.MOV     was LeftHorizontal.MOV

A recut that is just the original trimmed tighter can be checked the same way:

    rom/bin/python src/28_framing_check.py data/raw/pilot_t0/video_recut
