# pilot_t1 — second shoot, 2026-11-29

Put the clips in `video/`. Nothing else here is hand-made; the rest is generated.

## Naming

The 2026-11-15 names (`RightVertical`, `LeftHorizontal`) recorded *phone orientation*,
not camera position, so `Vertical` meant the side view and `Horizontal` meant the front
view — the opposite of what the words suggest. Name the view instead:

    01_side.MOV        camera square to the plane the knee swings in
    02_offset45.MOV    about 45 degrees off
    03_front.MOV       looking down the leg

Add `_left` / `_right` if both legs were filmed: `01_side_right.MOV`.
Numeric prefixes keep the three takes in order when a directory is listed.

## As soon as the files land, before the chair is moved

    rom/bin/python src/28_framing_check.py data/raw/pilot_t1/video

That samples ~48 frames per take and answers four of the five checks in
`docs/SHOOT-2026-11-29.md` — chain in frame, edges, legs told apart, frame spent on the
leg — plus whether the knee moved at all. Anything it marks `BAD` is worth reshooting
while the setup still exists. It is a go/no-go check, not the measurement.

## Then the measurement

    rom/bin/python src/26_pose_yolo.py pilot data/raw/pilot_t1/video/01_side.MOV --trim START,END
    rom/bin/python src/10_pilot_knee_angle.py ...
    rom/bin/python src/17_gate_eval.py

Write what was shot into `session_log.md` here, same shape as `pilot_t0/session_log.md`:
phone model per take, start time, duration, and whether the angle board was in frame.
