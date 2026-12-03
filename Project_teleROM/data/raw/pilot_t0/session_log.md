# Pilot session log

## 2026-11-15, first shoot (pre-protocol)

Shot before the Tier 0 protocol was followed — two views only, no angle sweep, no board holds.
Recorded here because what it reveals about framing changes the protocol.

### Clips

| file | phone | view | start (local) | duration | stored | display |
|---|---|---|---|---|---|---|
| `RightHorizontal.MOV` | iPhone 16  | front | 15:33:46 | 23.05 s | 1920x1080 | 1920x1080 (rot 180) |
| `RightVertical.MOV`   | iPhone 16e | side  | 15:33:53 | 21.45 s | 1920x1080 | 1080x1920 (rot -90) |
| `LeftVertical.MOV`    | iPhone 16e | side  | 15:34:28 | 30.89 s | 1920x1080 | 1080x1920 (rot -90) |
| `LeftHorizontal.MOV`  | iPhone 16  | front | 15:34:31 | 24.42 s | 1920x1080 | 1920x1080 (rot 180) |

All four: HEVC Main 10, HLG / BT.2020, 29.98 fps, with GPS, device model and creation date in the
container. Task: seated knee extension to full straight, about 5 reps, right leg then left leg.

### What the clips show

**Side view is usable.** Hip, knee, ankle and foot stay in frame through the whole rep. Extension and
flexion are both clearly resolved. Dark leggings against a pale wall and a mid-tone carpet give a clean
limb silhouette.

**Front view is not usable for a knee angle.** The bottom of the frame cuts the leg at mid-shin. The foot
enters the frame only near full extension and is gone for the rest of the rep, so there is no
hip-knee-ankle chain to measure across the arc. The clip cannot produce a ROM, let alone a wrong one.
This holds for both the Left and the Right session.

**Side view wastes about 40% of the frame** on empty carpet below the foot. The leg is therefore smaller
in pixels than it needed to be.

**Two different phones.** Front on an iPhone 16, side on an iPhone 16e. Different intrinsics, so the two
views are not interchangeable as a calibration pair without per-phone calibration.

**No sync event.** Alignment between the two views rests on the phones' clocks (3 s apart for the Left
pair, 7 s for the Right). Fine for comparing arcs, not enough for comparing a given instant.

**Setup and teardown are in the clips** at both ends — walking in, moving the chair, picking up a sticky
note. The head wanders during those frames, which is what forced the masked copies to be trimmed.

### De-identified copies

`video_deid/`, produced by `src/08_deidentify.py`. Face masked, audio dropped, metadata dropped, HLG
tonemapped to BT.709, trimmed to the seated window.

| clip | trim (s) | box (x,y,w,h as fractions) |
|---|---|---|
| LeftVertical    | 7.5–24.5  | 0.38, 0.00, 0.62, 0.105 |
| LeftHorizontal  | 3.0–22.0  | 0.30, 0.00, 0.40, 0.20 |
| RightVertical   | 3.0–14.5  | 0.20, 0.00, 0.80, 0.13 |
| RightHorizontal | 10.5–21.0 | 0.28, 0.00, 0.44, 0.22 |

Each box was checked on a 9-frame contact sheet spanning the trimmed window before it was burned in.

### Result: no knee angle could be extracted from any of the four clips

Pose run with `src/09_pose_pilot.py` (torchvision Keypoint R-CNN, COCO 17 keypoints) on the originals,
trimmed to the seated window, stride 2 (15 fps effective). A person was detected in 100% of frames in all
four clips, and `src/10_pilot_knee_angle.py` refuses to quote an arc for every one of them.

| clip | frames | person found | verdict |
|---|---|---|---|
| LeftVertical    | 255 | 255 | not measurable |
| RightVertical   | 173 | 173 | not measurable |
| LeftHorizontal  | 285 | 285 | not measurable |
| RightHorizontal | 158 | 158 | not measurable |

**Side clips — the exercised leg is outside the frame at extension.** When the knee straightens, the shin
and foot cross the left edge, and at full extension the knee goes with them. With nothing to anchor the
swinging limb to, the estimator collapses both the left and the right keypoint chains onto the one leg it
can still see: the stationary support leg with its foot on the floor. Mean separation between the left and
right ankle keypoints is 65 px (LeftVertical) and 86 px (RightVertical) against a thigh length of 463 and
416 px — the two "legs" are the same leg. The flat 80–95° trace that comes out is the support leg sitting
still; it is not a rep, and the five extensions appear nowhere in it.

**Front clips — the ankle is below the frame at flexion.** The ankle keypoint sits pinned to the bottom
border in 11% (Left) and 16% (Right) of frames, which are the flexed ones.

Both failures are the same failure at opposite ends of the range, and both are framing, not estimation.
The pose estimator did its job: it found a confident person in every frame. A confident person is not a
confident knee.

**What was nearly reported instead.** Before the guards existed, the pipeline happily printed
"LeftVertical arc 14.8° (p5 80.1 → p95 95.0)" and "RightVertical arc 14.5°". Both numbers are real
measurements of the wrong leg. `src/10_pilot_knee_angle.py` now checks, before quoting anything, that the
two leg chains are actually distinct and that no knee or ankle keypoint is pinned to the frame border, and
prints NOT MEASURABLE with the reason when they are not. Evidence figure:
`results_full/pilot_framing_failure.png`.

### What to change on the re-shoot

1. Run the framing check in `docs/TIER0-PILOT.md` §5 from **each** phone: one slow rep, and confirm hip,
   knee and ankle are inside the frame with margin at **both** the most flexed and the most extended
   position. The side view fails on the left edge, the front view on the bottom edge.
2. Back the side phone off, or rotate the chair so the leg extends across the frame rather than out of it.
   About 40% of the side frame was empty carpet below the foot while the leg left the frame sideways;
   the frame was aimed at the wrong place, not merely too small.
3. Keep the support foot and the exercised leg visibly separated, so the estimator cannot merge them.

---

## Revision: the clips ARE usable, over a censored range

The "not measurable" verdict above was too strong, and the correction matters more than the original
claim. Two things were wrong with it.

**The keypoints are not off-frame.** Hip, knee and ankle are inside the frame with margin in 95-99% of
frames in the side clips. The limit there is not framing, it is that the estimator merges the two leg
chains while the swinging limb is hard to see: they are distinct in only 17% (Left) and 28% (Right) of
frames.

**The moving leg must be chosen by range of motion, not by confidence.** The most confidently tracked leg
in a side view is the stationary support leg. `src/10_pilot_knee_angle.py` picked it and produced a smooth,
confident, flat 80-95° trace of a leg that did not move. `src/11_pilot_ground_truth.py` picks the leg with
the largest spread over its own valid frames, and lands on the exercised one. Checked by overlaying the
chosen chain on the valid frames: at 4.40 s of RightVertical the chain traces the extended leg and reads
18°, at 8.54 s it traces the planted leg and reads 85°.

### Ground truth, per frame, with validity flags

`data/raw/pilot_t0/ground_truth/<clip>_gt.csv` — `t_s, leg, flexion_deg, valid, reason`. Invalid frames are
kept with `valid=0` and a reason (`legs_merged`, `joint_off_frame`, `low_confidence`) so the censoring is
visible to anything that consumes this.

| clip | view | valid frames | covered range | arc |
|---|---|---|---|---|
| RightVertical   | side  | 19/173 (11%) | 18.5 – 88.8° | 70.3° |
| LeftVertical    | side  | 30/255 (12%) | 43.3 – 86.2° | 42.8° |
| RightHorizontal | front | 51/158 (32%) |  7.9 – 21.4° | 13.4° |
| LeftHorizontal  | front |  7/285 ( 2%) | 17.5 – 23.2° |  5.7° |

These arcs are **lower bounds**. Coverage is sparse, so each view's true arc is at least what is listed.

### The viewpoint result

Both phones recorded the same reps at the same time (container creation times 7 s and 3 s apart), so the
two views can be compared. The comparison that matters needs no clock sync at all, because it compares
arcs over the same task rather than instants:

| leg | side view (0° offset) | front view (90° offset) | front keeps |
|---|---|---|---|
| Right | 70.3° | 13.4° | **19%** |
| Left  | 42.8° |  5.7° | **13%** |

A frontal camera recovers about a sixth of the knee arc a lateral camera recovers, on the same motion,
with the same estimator. Figure: `results_full/pilot_viewpoint_real.png`.

Matching the two clips in time (offsets refined to +5.10 s and -6.00 s by correlating the valid signals)
gives a median front-minus-side difference of -67.8° over 15 paired frames (Right) and -27.6° over 22
(Left), with 0% of frames inside the 5° clinical tolerance. The time-paired numbers depend on phone clocks
and the sync correlations are only +0.63 and +0.38, so treat the arc comparison as the result and the
paired comparison as corroboration. `results_full/pilot_paired_views.csv`.

### Against the simulation

`02_error_vs_viewpoint.py`, knee joints only, at 70-95° deviation from each recording's own best view:
median absolute ROM error 10.8°, 22% of cases within 5°, on arcs whose median true value is 27.8°. So the
simulation expects a frontal view to lose roughly 40% of the arc.

This pilot's frontal view loses 81% and 87%. **The simulation is optimistic about real frontal cameras**,
which is unsurprising: it projected clean 3D joint centres, while a real frontal camera also loses the
ankle below the frame in 33-45% of frames and cannot separate the two legs reliably. The gap between the
two is itself a result worth reporting.

### Caveats to carry

One subject, one session, no clinical reference instrument. Coverage is 11-32% of frames, so every arc is
a lower bound. The side view's own extension end is partly censored, so the true lateral arc exceeds 70°
and the 19%/13% retention figures are, if anything, generous to the frontal view.

---

## Coverage: every available lever, measured

| lever | result |
|---|---|
| native-resolution inference (1080x1920 instead of 750x1333) | **worse** — min keypoint score 97.7% → 25.4% above threshold, impossible 151° knees appear. Keypoint R-CNN is trained at short side 800 and breaks off that scale. |
| mirror test-time augmentation | 25.9% → 27.6% leg separation. **+1.7 points, not worth the doubled compute.** |
| stride 1 instead of 2 (30 fps) | **2× the absolute frames**, same percentage. Side clips 7→14 and 9→19 usable frames. |
| tracking by flexion angle | **100% "coverage" — rejected.** The track hopped between the two legs 39 times in 173 frames. Smooth, plausible, and belongs to no single knee. |
| tracking by joint position (`src/12_track_knee.py`) | honest. Side **4%**, front 43–60%. |
| dropping the hip from the merge test | no change: the chains really are co-located. |
| requiring only the exercised chain to be anatomically valid | side unchanged, front 19% → 43%. |

**The wall: the estimator places both leg chains in the same position in 85–93% of lateral frames.**
In a true lateral view the two legs overlap, and Keypoint R-CNN cannot tell them apart. This is not a
post-processing problem and nothing available here moves it. `pip install` is blocked in this environment,
so a stronger estimator (YOLOv8-Pose, RTMPose, MediaPipe) could not be tried.

| clip | view | frames | valid | merged | range |
|---|---|---|---|---|---|
| RightVertical   | side  | 345 | 14 (4%)   | 85% |  7.1 – 82.3° |
| LeftVertical    | side  | 510 | 19 (4%)   | 93% | 34.9 – 88.8° |
| RightHorizontal | front | 315 | 190 (60%) |  0% |  0.0 – 23.5° |
| LeftHorizontal  | front | 570 | 246 (43%) |  0% |  0.0 – 15.8° |

The frontal view has plenty of coverage and no reference value; the lateral view has the reference and
almost no coverage. Visual check of the 14 surviving lateral frames
(`results_full/pilot_gt_frames_RightVertical.png`): most trace one plausible limb, but 5.00 s (31°) and
5.04 s (40°) are 40 ms apart on *different* legs. Even the survivors need an eye on them.

### What actually raises coverage — all of it is in the shoot

1. **Make the two legs distinguishable.** A bright sock, or a strip of tape around the exercised shin.
   Costs nothing and attacks the one thing that is actually binding.
2. **Take the resting foot out of the silhouette** — tucked back under the chair, not beside the
   exercised leg where it overlaps in projection.
3. **Film about 20° off true lateral rather than dead-on.** The legs separate in projection while the
   sagittal plane stays nearly true: cos 20° = 0.94, so a few degrees of foreshortening bought against a
   large gain in separability.
4. Frame the whole swing of the shin, both ends (§5 framing check).

### Alternative that does not need a re-shoot

14 and 19 frames are few enough to verify, or annotate, **by hand**. A hand-checked set of 30-odd frames
spanning 7–89° is a legitimate ground truth for a pilot, and more defensible than any number this
pipeline produces unsupervised.
