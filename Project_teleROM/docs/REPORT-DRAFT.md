# Knowing When the Measurement Is Wrong

### Checking whether a knee angle measured from a patient's home video can be trusted

Yoojin Shin · CSE 498, AI/Healthcare/Robotics (Prof. Chuah) · **draft, 16 Nov 2026**

> Draft status. F1 and F3 are measured rather than argued (§4.6, §4.7). The vision-language component,
> which an earlier draft proposed dropping, was run after all — and it overturned a conclusion this
> report had already drawn (§4.8). F1 is evaluated but not packaged as a demo. Every number and every
> figure below is reproducible from `src/` — see §8.

---

## 1. Summary

The project asks whether a joint angle measured from a patient's own video can be trusted well enough
for a clinical decision, and proposes to answer it by predicting the measurement's own error and
declining when that error is likely to be large.

The headline finding is that **the original error budget was computed over an angular range the project
does not operate in**, and correcting that changes the conclusions substantially:

| | as proposed (IntelliRehabDS, knee) | re-measured (UI-PRMD, knee) |
|---|---|---|
| true knee ROM, median | 27.8° | **93.8°** |
| error at the best camera view | 0.26° (100% within 5°) | 2.00° (**78%**) |
| error 10° off the best view | 1.91° (82%) | 7.39° (**39%**) |
| error 20° off the best view | 4.04° (60%) | 14.22° (**23%**) |

The clinical 5° tolerance is breached by about **10°** of camera misalignment, not 20–30°. The cause is
identified and is not a modelling failure: error scales with the arc being measured, and a 5° absolute
bar is 17.9% of a 28° arc but only 5.3% of a 94° one.

Three secondary results follow. Error remains **predictable** from 2D keypoints alone (correlation 0.76),
so the assumption the plan rests on survives. **Abstention buys much less** than it did — discarding 90%
of clips reaches 48% within tolerance, against 72% on the original data. **Correction halves the mean
error** (25.4° → 12.8°) but does not cross the 5° bar, and beats abstention only when most clips must be
kept.

Two features that the proposal could only argue for are now measured, and both come back negative with a
number attached rather than a shrug:

- **F1, the capture-validity gate, works as a detector and fails as a certificate.** It rejects all four
  self-filmed pilot clips with reasons a patient can act on, and it can now say which way to move the
  camera (median azimuth error 5.1°, direction correct 98% of the time). But its precision ceiling is
  **54% within 5°**, reached by accepting only 5% of clips, and tightening further makes it *worse*.
- **F3, longitudinal change, is out of reach by a factor of about 1.4.** The minimum detectable change is
  **21°** at best, against a clinically meaningful 5–15°. Its honest output on this evidence is permanent
  silence — which is the designed behaviour, not a bug.

Then a third dataset was added — REHAB24-6, real video from two real cameras with an OptiTrack
reference — and it changed two of the conclusions above:

- **A well-framed lateral view is accurate.** Measured against an instrument rather than against
  another projection, the side camera gives a median ROM error of **4.1°**, with **59% inside the 5°
  tolerance and 86% inside 10°**, on 185 repetitions with a median true arc near 90°. The pessimism of
  §4.1–4.3 is a property of *bad* views, and the earlier work had no good real view to compare against.
- **The capture-validity gate, as built, was worse than no gate at all.** It accepted 90% of frontal
  views, which are 44° wrong, and rejected half of the lateral views, which are 4° right. Its precision
  was **18.1% against a base rate of 22.8%**. One rule caused it, and §4.8 traces exactly how.

The practical conclusion is therefore narrower and more useful than the one this report first reached:
**the measurement is good enough when the camera is in the right place, so the whole problem is knowing
whether it is — and a hand-built geometric gate, validated on four clips, got that backwards.**

---

## 2. Problem

Recovery from knee surgery is judged every few weeks on one number — range of motion in degrees — and
that number is a decision threshold: a 15° error can change whether a surgeon intervenes. Published work
reports close agreement between video and in-person measurement (0.82–0.99), but in every one of those
studies a trained clinician held the camera. Nobody has measured the patient filming alone.

So the problem is not measurement but **trust**, and it has to be settled while the patient is still
recording.

Four features were proposed: a capture-validity gate that rejects an unmeasurable view and says why (F1);
ROM reported with an uncertainty bound, with abstention (F2); longitudinal change validated against that
uncertainty (F3); and a learned correction for a tilted camera, benchmarked against abstention (F4).

---

## 3. Method

**Virtual camera.** Both datasets provide 3D joint coordinates, so the true angle is known. A virtual
camera is swept in azimuth, 0–170° in 10° steps, about the subject's vertical axis; the skeleton is
projected through a pinhole model (f = 700 px) and ROM is measured in the image as the 5th–95th
percentile span of the joint angle. Error is defined against **each recording's own best view**, not
against the sensor's frontal view, and the deviation is folded to 0–90°.

**Datasets.** Three, and the third is the one that matters most.

*IntelliRehabDS* (2,589 recordings, 30 subjects, Kinect, clinician correct/incorrect labels) and
*UI-PRMD* (100 recordings, 10 subjects, Kinect, with simultaneous Vicon capture on 99 of them). Neither
contains RGB video.

*REHAB24-6* (Zenodo 13305826, CC-BY-NC-4.0): 10 subjects performing six rehabilitation exercises, filmed
by **two real cameras at right angles** — Camera17 landscape 1920×1080, Camera18 portrait 1080×1920 —
with 3D joint positions from a 16-camera OptiTrack rig as reference, and every repetition labelled with
the subject's orientation to each camera. Only the two knee exercises are used: leg lunge and squats,
**368 repetitions across 9 subjects**, true knee arc median 87.7° and 46% of repetitions at or above 90°.
Each repetition is seen simultaneously as a good view and a bad one, which is what makes a viewpoint
claim testable on real pixels rather than on a projection. This is the project's first reference that is
an *instrument* rather than another pose estimate. UI-PRMD stores parent-relative offsets plus per-joint Euler angles, so forward
kinematics is required before any measurement; the convention is YXZ, and the widely-copied visualiser
that applies ZYX produces an impossible ~165° knee. The standing shoulder movements are the check — the
knee must read ~0° there, and does (0.2–7.0°).

**Evaluation.** No new rubric. 5° is the conventional clinical goniometry tolerance; AAOS and the AO
Neutral-0 method fix what to measure. All splits are subject-disjoint.

---

## 4. Results

### 4.1 The error budget depends on the arc being measured

The proposal's table — 3.4° / 78%, 6.1° / 60%, 9.6° / 37%, 13.6° / 21% at 0/10/20/30° — is computed over
**all joints**, of which the knee is 8.2% (356 of 4,342 joint-recordings). Isolated, the knee is *better*
than the average joint. But IntelliRehabDS knees barely bend: median true ROM 27.8°, maximum 75.8°.
Nothing in it approaches the post-operative rehabilitation range the problem statement is about.

Re-running the identical pipeline on UI-PRMD, where the knee reaches 93.8° median and 132.5° maximum,
gives the right-hand column of the summary table in §1.

Pooling both datasets and holding the camera 20° off the best view isolates the cause:

| true knee ROM | n | median \|error\| | within 5° |
|---|---|---|---|
| 20–40° | 596 | 3.6° | 65% |
| 40–60° | 158 | 5.4° | 43% |
| 60–80° | 30 | 9.9° | 13% |
| 80–100° | 50 | 22.7° | 4% |
| 100–140° | 80 | 19.8° | 14% |

IntelliRehabDS sits entirely in the first row. Its low error figures are a property of measuring a 28°
arc, not of the method or of the knee. In relative terms the two datasets nearly agree — 12.8% vs 17.2%
of the arc at 20° deviation — so **the method is not degrading; the target is proportionally four times
smaller.**

Per movement, two cases matter for the design. **Hurdle step is already 9.1° wrong at its best view**,
because the knee leaves the sagittal plane and no azimuth captures it. **Sit-to-stand has a heavy tail** —
median 3.1° at the best view but p95 48.4°. Some clips cannot be measured from any angle, which is an
argument for F1 and F2 rather than against them.

### 4.2 F2 — the error is predictable, but abstention buys less

A gradient-boosted model sees only 2D features (segment lengths, their variation over time, body-width
ratios, the ROM measured in the image) and predicts the error. Subject-disjoint 5-fold CV, knee only:
**MAE 11.02° against a predict-the-mean baseline of 17.91°, R² 0.555, correlation 0.759.** The assumption
the plan rests on holds in the clinical range.

What it buys, however, is smaller:

| coverage kept | IntelliRehabDS (all joints) | UI-PRMD knee | UI-PRMD knee, camera ≤30° off |
|---|---|---|---|
| 100% | 24% | 18% | 33% |
| 50% | 43% | 33% | 51% |
| 20% | 62% | 47% | 64% |
| 10% | **72%** | **48%** | **66%** |

Discarding 90% of clips reached 72% usable on the original data; in the knee's clinical range it reaches
48%, or 66% if the patient at least roughly followed a "film from the side" instruction. **F2 alone does
not deliver a clinically reliable measurement here — it ranks clips.**

One caveat to report plainly: permutation importance is dominated by `rom_measured_2d` (17.9° of MAE
increase when shuffled; next is 4.4°). Dropping it leaves MAE 15.2° and correlation 0.47. The geometric
cues carry real signal, but the predictor leans mostly on the measurement it is judging, which is a weaker
claim than leaning on view geometry.

### 4.3 F4 — correction halves the error but does not cross the clinical bar

The same features predict the **signed** error; the corrected measurement subtracts it. The abstention
model is trained on out-of-fold corrected errors (inner GroupKFold inside each training split), without
which the curve flatters itself.

| | MAE | within 5° | within 10% of arc |
|---|---|---|---|
| raw measurement | 25.39° | 18% | 23% |
| always correct | 13.01° | 26% | 38% |
| correct only when predicted error > 8° | **12.82°** | **28%** | **39%** |

The raw 2D measurement **systematically overstates** the knee arc, mean signed error **+20.7°**, and the
model removes most of it. But halving a 25° error leaves 13°, and the bar is 5°.

The proposal predicted "fewer refilms for the same error level". Measured, that is false at the operating
point that matters: to reach 40% within 5°, abstention alone keeps 30% of clips and correction keeps 25%.
The curves cross at about 60% coverage:

| coverage kept | F2 (decline) | F4 (correct, then decline) |
|---|---|---|
| 100% | 18% | **28%** |
| 80% | 23% | **29%** |
| 60% | 30% | 30% |
| 20% | **48%** | 42% |

**Correction wins when most clips must be kept; abstention wins once most can be discarded.** That is a
clinical question, not a modelling one — and the situation the problem statement describes, a patient who
has already put the phone away, is the regime where correction is ahead.

Plain correction also *damages* good views: at 0° deviation it drops the usable share from 78% to 39%,
because it subtracts a typical +20.7° bias from clips that never had it. Gating on predicted error
recovers part of this but not all, since the gate depends on the same imperfect uncertainty estimate.

### 4.4 The self-filmed pilot — what it can and cannot answer

The proposal's risk table called for a self-filmed pilot to check "that the synthetic projection study
transfers to real pixels". Four clips were recorded — one subject, two legs, a lateral and a frontal
phone filming the same reps simultaneously — then de-identified (face masked, audio and GPS stripped,
cropped to the torso and legs) and run through a pose estimator.

**The pilot cannot measure what the frontal view loses, and the attempt to make it do so is reported here
as a negative result.** Taken at face value, the frontal clips recover 23.5° and 15.8° of arc against
lateral arcs of 75.2° and 53.9° — about **30%**. But that comparison is confounded: in the frontal clips
the ankle keypoint spans only 58 and 92 px of a 1080 px frame and sits within 30 px of the bottom edge in 48%
and 66% of frames. The ankle is pinned to the frame border, so the frontal "arc" is mostly the absence of
a joint that could not move, not the foreshortening the simulation models. The honest statement is that
the frontal clips are unmeasurable, which is also exactly what the gate says about them.

Two structural gaps between the simulation and real pixels are nevertheless clear, and both run in the
direction of the simulation being optimistic:

1. **A simulated joint can never leave the frame.** The virtual camera projects clean 3D joint centres,
   so the arc is always fully observed. In the pilot the ankle left the frame at the flexed end of the
   frontal view and the knee left it at the extended end of the lateral view.
2. **A simulated skeleton can never confuse its two legs.** In a true lateral view the legs overlap, and
   the estimator placed both leg chains in the same position in **85–93%** of lateral frames, producing a
   smooth and entirely wrong trace of the stationary support leg. Only **4%** of lateral frames survive
   the validity check — 14 and 19 frames.

The simulation's own error at a comparable 80–91° deviation is a median of 28.9°, about 35% of a 93.8°
arc, and it usually *overstates* the arc (mean signed error +20.7°, §4.3). Whatever the pilot shows, it
is not a milder version of that; it is a different failure the simulation has no way to express.

So the pilot's value is not to F2 or F4 but to F1, where it is direct evidence: see §4.6.

### 4.5 Estimating where the camera is — the instruction F1 promised

F1 promises to tell the patient *why* a clip failed. "Film from the side" is only actionable if the system
knows which way the camera currently points, so a separate model predicts the camera's azimuth from the
same 2D features. Because foreshortening is mirror-symmetric, symmetric features alone cannot tell left
from right; six asymmetric features (near/far thigh and shank length ratios, the left-right ordering of
the shoulders and hips, the shoulder-hip offset) break the tie.

| features | median azimuth error | within 10° | direction correct |
|---|---|---|---|
| symmetric only | 13.3° | 41% | 75% |
| symmetric + asymmetric | **5.1°** | **71%** | **98%** |

Two cautions. First, the target had to be changed to make the problem well posed: regressing "deviation
from this recording's own best view" failed completely (MAE 21.8°, direction 57% against 50% chance),
because the best view is not stable — the argmin lands on all 18 azimuths across recordings. The absolute
azimuth is learnable; the best view is not.

Second, **knowing where the camera is makes a worse gate than predicting the error directly** — at 20%
coverage, 22% within 5° versus 48%. Error against azimuth is not monotonic: it dips at 90° as expected and
again near 170°, because a perspective camera is not an orthographic one and front and back are not mirror
images. The estimator's value is therefore the instruction, not the decision:

> "the camera is about 35° too far to the right — move it left"

which is what F1 promised and nothing else in the pipeline can produce.

### 4.6 F1 — two questions, both measured

**Question 1 — does it catch real failures?** Yes. Run on the four pilot clips, the gate returns
`refilm` for all four, with reasons:

| clip | view | decision | reasons |
|---|---|---|---|
| LeftVertical | side | refilm | `legs_merged` |
| RightVertical | side | refilm | `legs_merged` |
| LeftHorizontal | front | refilm | `joint_off_frame`, `implausible_limb` |
| RightHorizontal | front | refilm | `joint_off_frame`, `implausible_limb`, `low_confidence` |

These are real refilm reasons, derived from 2D keypoint geometry alone with no model trained for the
purpose, on video a person shot of themselves. The proposal's example sentence was *"This clip cannot be
measured — the knee leaves frame."* The pilot produced that failure unprompted and the gate named it.

**Question 2 — can it certify what it accepts?** No. Ranking UI-PRMD knee recordings by predicted
error and accepting only the best:

| accept | n | within 5° | within 10° | within 10% of arc |
|---|---|---|---|---|
| 100% | 1818 | 18% | 32% | 23% |
| 60% | 1090 | 30% | 51% | 35% |
| 40% | 727 | 37% | 62% | 37% |
| 20% | 363 | 48% | 75% | 40% |
| 10% | 181 | **54%** | 82% | 40% |
| 5% | 90 | **54%** | **83%** | 41% |
| 3% | 54 | 46% | 81% | 33% |
| 2% | 36 | 36% | 75% | 28% |
| 1% | 18 | 33% | 72% | 22% |

| target | result |
|---|---|
| 60% of accepted clips within 5° | **unreachable at any operating point** |
| 80% within 10° | accept 10% — i.e. **refilm 90% of the time** |
| 90% within 10° | unreachable |

Two findings to carry. **The 5° bar is unreachable**: the best precision achieved is 54%, so no abstention
policy on this evidence yields a measurement a clinician could act on under the conventional tolerance.
And **precision stops improving below about 5% acceptance and then falls** — 54% at 5%, 46% at 3%, 36% at
2%, 33% at 1%. The ranking is unreliable in its own extreme tail, so any operating point quoted in a
report should sit at 5–20% acceptance, not lower. That non-monotonicity is itself a result: it bounds how far the
refuse-more lever can be pulled.

### 4.7 F3 — bounded rather than measured

No dataset available here contains the same person on two occasions, so F3 could not be evaluated
directly. Two things were computed instead, and together they answer the design question.

**How large a change would have to be before it could be believed.** Using the standard clinical quantity
MDC95 = 1.96 × √2 × SEM, with the √2 because a change is a difference of two measurements:

| gate accepts | n | SEM | MDC95 |
|---|---|---|---|
| 100% | 1818 | 26.5° | **73.5°** |
| 40% | 727 | 12.7° | 35.3° |
| 20% | 363 | 9.7° | 27.0° |
| 10% | 181 | 7.9° | 22.0° |
| 5% | 90 | 7.6° | **21.0°** |

A clinically meaningful knee change in rehabilitation is roughly 5–15°. The best attainable bound is 21°,
so **F3 is out of reach by a factor of about 1.4** — a more useful answer than "impossible", because a
measurement roughly 40% tighter brings it into range, and that is a concrete target for a better pose
estimator or a calibrated camera.

**The failure mode F3 exists to prevent, simulated exactly.** A patient films the next visit from a
different angle. Pairing the same recording across two camera azimuths gives 15,453 pairs in which the
true change is zero by construction, so every reported change is a false alarm. On those pairs the
reported change has median 12.5°, mean 20.4°, p95 66.1° and maximum 141.2°.

| decision rule | false alarms, all pairs | both clips gate-accepted |
|---|---|---|
| report change if > 5° | 74% | 35% |
| report change if > 10° | 56% | 12% |
| report change if > 15° | **44%** | **4%** |
| report change if > MDC95 (21°) | 35% | **0%** |

The right-hand column is the gate at 10% acceptance, and it leaves **651 of the 15,453 pairs** — both
visits would have to be among the best-ranked tenth of recordings. The 4% is therefore a statement about
a small, heavily selected set, not a rate the system would achieve in use.

The dose-response is clean, which is the point: the false alarm is caused by the camera, not by noise.

| camera moved between visits | n | median reported change | false alarm at a 15° rule |
|---|---|---|---|
| 0–10° | 1818 | 4.0° | 11% |
| 10–30° | 3636 | 9.1° | 34% |
| 30–50° | 3636 | 14.4° | 49% |
| 50–70° | 3636 | 17.7° | 56% |
| 70–91° | 2727 | 19.5° | 59% |

The gate is what makes F3 tolerable at all: without it, 44% of genuinely unchanged pairs are reported as
improvement or decline merely because the patient moved the phone. With it, 4%, and at the MDC rule 0%.
But since MDC95 exceeds the clinically meaningful range, a correctly implemented F3 on this evidence
**never speaks**. That is the designed behaviour working as specified, and it is a result worth reporting
rather than hiding.

### 4.8 Real video, an instrument, and a vision-language baseline

Everything above §4.4 rests on a virtual camera sweeping a 3D skeleton. REHAB24-6 replaces that with two
real cameras and an OptiTrack reference. The pipeline is the project's own: the same pose estimator, the
same ROM definition, the same gate. 368 repetitions × 2 cameras = **736 clip-views**.

#### The measurement is better than this report had concluded

| view | n | median \|error\| | within 5° | within 10° |
|---|---|---|---|---|
| **side** | 185 | **4.1°** | **59%** | **86%** |
| half-profile | 366 | 14.8° | 16% | 32% |
| front | 185 | 43.9° | 0% | 1% |

A lateral view of a 90° knee arc, filmed on an ordinary camera with no calibration, lands inside the
clinical tolerance most of the time. §4.1–4.3 never saw this because the virtual camera's "best view"
is an average over recordings rather than a genuinely well-chosen one, and because no real good view
existed in the project until now.

Two things also flip sign. The 2D measurement **understates** the real arc by a mean of −20.2°, where the
virtual camera **overstates** it by +20.7° (§4.3). A correction fitted on the simulation would push real
measurements the wrong way, so F4's gain does not transfer and should not be claimed to.

#### The gate was inverted

| system | accepts | precision at 5° | median error kept |
|---|---|---|---|
| no gate at all (base rate) | 100% | **22.8%** | 15.3° |
| the geometric gate as built | 78.7% | **18.1%** | 17.8° |
| the gate with one rule removed | 90.8% | 24.6% | — |
| **VLM, zero-shot** | 56.2% | **29.5%** | **11.3°** |
| VLM cut at the gate's accept rate | 78.7% | 26.4% | 12.6° |

**The gate scored below the base rate**: a clinician following it would have been better off ignoring it.
It kept 90.3% of frontal views and 51.9% of lateral ones — precisely backwards.

The cause is a single rule, and it is worth stating in full because it is the clearest methodological
lesson here. `legs_merged` refuses a clip when the estimator places both leg chains in the same place.
It fired on **89 of 185 lateral views and on nothing else** — and those 89 are the best clips in the
dataset, median error **3.7°**, 66% within 5°.

| clips where `legs_merged` fired | n | median error | within 5° |
|---|---|---|---|
| fired | 89 | **3.7°** | 66% |
| did not fire | 647 | 19.0° | 17% |

The rule had become a near-perfect detector of the best possible view, used as a reason to reject it.

It cannot be fixed by tuning. Overlap fraction in REHAB24-6's lateral views runs to 1.00 (41% above
0.80), and the pilot clips it was built from sit at 0.88 and 0.93 — the same statistic, no separating
threshold. What separates them is not geometry but *what the exercise is*:

| movement | legs overlap? | consequence |
|---|---|---|
| squat, seen laterally | yes, 89 of 98 | harmless — both legs do the same thing, so either chain measures it |
| lunge, seen laterally | never, 0 of 87 | n/a — the legs are apart by construction |
| the pilot's seated single-leg extension | yes, 0.88–0.93 | **catastrophic** — the estimator lost the moving leg and measured the stationary one, 13.6° against a true ~75° |

The merge statistic is identical in the first and third rows and the consequence is opposite. Telling
them apart needs to know whether the two legs are *supposed* to be doing the same thing — which is
knowledge about the exercise, not about the image. That is why the rule generalised wrongly from four
clips, and it is a general warning about hand-built gates validated on an anecdote.

#### What the VLM contributed, and what it cannot do

The VLM is zero-shot — nothing is fine-tuned, since 9 subjects would be memorised rather than learned —
and it is shown six frames per clip and asked only whether a knee angle could be measured, never for an
angle. It answered in the requested format for **100%** of 736 clips.

It beats the gate on every comparison in the table above, including at matched acceptance rate, and it
keeps **93% of the 89 clips the gate wrongly rejects**. It is also not a model that simply says no:
it accepts 56% of clips, where always-refusing would have been "right" 77% of the time and useless.

It is still a weak instrument, and the ways it is weak are specific:

- **Its view ordering is partly wrong.** It keeps 85.9% of lateral views, which is correct, but 51.4% of
  frontal views against 43.7% of half-profile ones — rating the 44°-wrong view above the 15°-wrong one.
- **It has one reason for everything.** Given four reason codes, it used `joint_off_frame` for all 322
  refusals and never once said `bad_viewpoint`, `legs_merged` or `low_confidence`. It can tell that a
  clip is bad; it cannot say why in a way a patient could act on.
- **Its confidence is not a ranking.** Across 736 clips it emitted four distinct values — 20, 30, 90, 95
  — so the matched-rate row above cuts inside a tie and should be read as approximate.

The honest summary is that a general-purpose model with no training knows something real about
measurability that the hand-built rules got backwards, while the hand-built rules produce the actionable
reason the model cannot. **Neither is sufficient and they fail in different directions**, which is a more
useful finding than either would have been alone — and it only exists because the comparison was run
instead of being argued away.

---

## 5. What changed from the proposal

| proposal claim | status |
|---|---|
| error budget 3.4/6.1/9.6/13.6° at 0/10/20/30° | **holds, but is joint-general and small-arc.** In the knee's clinical range: 2.0/7.4/14.2/19.2° |
| "a camera 20° off halves the share of usable measurements" | **too generous.** 78% → 23%, roughly a third |
| "even the ideal angle reaches only 78%" | **holds**, and independently reproduces at 78% on the new data |
| "the error is predictable from 2D alone" | **holds** (r = 0.76) |
| F4: "fewer refilms for the same error level" | **false** at a 40% target (−5 points); true above ~60% coverage |
| F1: capture-validity gate | **both questions measured, and one answer is negative.** It catches all four pilot clips with reasons and can say which way to move the camera (azimuth median 5.1°, direction 98%). But on real video it scored 18.1% precision against a 22.8% base rate — worse than no gate — because one rule rejected the best views (§4.8) |
| "the virtual camera study transfers to real pixels" (risk table) | **partly false, in both directions.** A real lateral view is *better* than the simulation predicts (4.1° median, 59% within 5°); a real frontal view is far worse (43.9°); and the sign of the bias is reversed (−20.2° real against +20.7° simulated) |
| VLM component, "if time" | **run, and it earned its place.** Zero-shot, it beat the geometric gate on every comparison (29.5% vs 18.1% precision) and kept 93% of the clips the gate wrongly refused. It cannot give an actionable reason: one reason code for all 322 refusals, and four distinct confidence values across 736 clips |
| F3: longitudinal change validation | **bounded instead of measured.** No dataset has the same person twice, so the minimum detectable change was computed: **MDC95 = 21°** at best, against a clinically meaningful 5–15°. F3 is implementable and its honest output is permanent silence |

A dataset was added, not substituted. IntelliRehabDS remains for subject count (30 vs 10) and clinician
correctness labels; UI-PRMD supplies the clinical knee range and, in its Vicon track, the project's first
independent reference instrument.

---

## 6. Limitations

1. **Both datasets are rehabilitation movements performed by non-patients**, not post-operative
   orthopaedic subjects. The method is dataset-agnostic; clinical validation in the target population is
   future work.
2. **Kinect skeletons are themselves noisy.** The 78% ideal-view floor is the noise ceiling and bounds
   every claim above it.
3. **UI-PRMD has 10 subjects.** GroupKFold(5) leaves 2 per test fold; per-fold MAE ranged 8.7–12.8°.
4. **The Vicon reference is present but unverified.** Kinect/Vicon frame-count ratios vary 2.6–4.5 across
   recordings, consistent with simultaneous capture at 30 and 100 Hz with dropped frames, but time
   alignment must be confirmed before Vicon is used per-frame.
5. **The pilot is one subject, one session, no reference instrument**, with 4% usable lateral coverage —
   14 and 19 frames. It is evidence for F1 and for nothing else; §4.4 says why its viewpoint comparison
   is confounded.
6. **F3 is bounded, not measured.** No dataset available here contains the same person on two occasions,
   so the zero-change pairs are the same recording seen twice, not the same person seen twice. They
   isolate camera movement and nothing else — real repeat visits would add a change of clothing, a
   different room, and genuine physiological change, all of which can only make the bound worse.
7. **The azimuth estimator is trained and tested on virtual cameras.** Its 5.1° median is a property of
   projected Kinect skeletons; no real camera of known angle has tested it. REHAB24-6 could test it and
   has not been used for that yet.
8. **The answer to question 2 is measured on UI-PRMD alone**, where a test fold holds 2 subjects. The
   non-monotonicity below 5% acceptance rests on 18–54 recordings and should be treated as a warning
   about the tail, not a precisely located turning point.
9. **REHAB24-6 has three orientation labels, not a continuous angle.** "side", "half-profile" and
   "front" are the dataset's own categories; the error-versus-deviation curve of §4.1 cannot be
   reproduced on it at finer resolution.
10. **The VLM comparison is one model, one prompt, zero-shot.** Qwen3-VL-4B at a capped image
    resolution, six frames per clip, greedy decoding. A larger model, more frames or a different prompt
    could move every number in §4.8, and nothing here establishes a ceiling for vision-language models
    on this task — only that this one, untrained, outperformed the hand-built gate.
11. **The 736 clip-views are 368 repetitions counted twice**, once per camera. The two views of one
    repetition are not independent, so a confidence interval computed as though they were would be too
    narrow.

---

## 7. Conclusion

The project set out to ask whether a knee angle from a patient's home video can be trusted. Measured in
the range the clinical question actually occupies, the answer is a sharper no than the proposal expected:
at the best camera angle 78% of measurements fall inside the 5° tolerance, at 10° off 39%, at 20° off 23%.
The error is predictable, which is what makes the system possible at all; but neither abstention nor
correction lifts the usable share past about two-thirds, and only by discarding most of the recording.

That is not a failure of the approach. It is the quantified version of the argument the proposal opened
with — that the hard part is not measuring but knowing when the measurement is wrong — and it relocates
the project's value from F2 and F4, which act after the fact, to F1, which acts while the patient is still
holding the phone.

F1 now has the measurement that relocation deserves, and it cuts both ways. The gate catches real capture
failures on real self-filmed video, names them, and can tell the patient which way to turn the camera. It
cannot certify what it accepts: 54% precision at the 5° tolerance is a ceiling, not an operating point,
and the ranking degrades in its own tail. F3 inherits that ceiling and converts it into a bound — a change
smaller than 21° cannot be distinguished from the patient having moved the phone, so a correctly built F3
stays silent on every clinically interesting change.

Real video revises that. Measured against an instrument rather than against another projection, a
well-framed lateral view of a 90° knee arc is right to within 4.1° and lands inside the clinical
tolerance 59% of the time. **The measurement is not the bottleneck when the camera is in the right
place**, so the problem really is the one the proposal named — knowing whether it is — and that problem
turns out to be harder than the measurement.

The clearest evidence is that this project's own gate got it backwards. Built from four self-filmed
clips and never tested on real video with a reference, it rejected half the lateral views and kept 90% of
the frontal ones, scoring below the base rate. A general-purpose vision-language model with no training
at all did better, while being unable to say *why* it refused. Neither is usable alone.

The project's honest claim is therefore narrower than the proposal's and better supported: **a system
that refuses is buildable today and a system that measures to 5° on an arbitrary home video is not; the
remaining distance is a factor of about 1.4 in precision for F3, and for F1 it is a gate that has to be
rebuilt against real recordings rather than against four of them.**

---

## 8. Reproducing this

| § | script | output |
|---|---|---|
| 4.1 | `src/13_uiprmd_error_vs_viewpoint.py` | `results_full/uiprmd_error_vs_viewpoint.csv` |
| 4.2 | `src/14_uiprmd_predict_error.py` | `results_full/uiprmd_coverage_risk.{png,json}` |
| 4.3 | `src/15_uiprmd_correction.py` (+ `src/uiprmd_common.py`) | `results_full/uiprmd_correction.{png,json}` |
| 4.4 | `src/08`–`12` | `data/raw/pilot_t0/`, `results_full/pilot_*` |
| 4.5 | `src/16_estimate_deviation.py` | `results_full/uiprmd_deviation.json` |
| 4.6 | `src/gate.py`, `src/17_gate_eval.py` | `results_full/gate_eval.json` |
| 4.7 | `src/18_change_detection.py` | `results_full/change_detection.json` |
| 4.8 | `src/21_rehab_ground_truth.py` | `results_full/rehab_knee_gt.csv` |
| 4.8 | `src/22_rehab_frames.py` | `results_full/rehab_clips.jsonl`, `data/raw/REHAB24-6/clips/` |
| 4.8 | `src/23_rehab_pose.py` | `data/raw/REHAB24-6/keypoints/` |
| 4.8 | `src/24_rehab_measure.py` | `results_full/rehab_measure.csv` |
| 4.8 | `src/20_vlm_judge.py` | `results_full/rehab_vlm.jsonl` |
| 4.8 | `src/25_rehab_headtohead.py` | `results_full/rehab_headtohead.json` |
| figures | `src/19_figures.py` | every `.png` in `results_full/` |
| prior | `src/02`, `src/03` | `results_full/error_vs_viewpoint.csv`, `coverage_risk.*` |

Supporting detail, including per-movement breakdowns and the full method notes, is in
`docs/STATUS-2026-11-15.md`.

**Figures.** Every figure in this report is regenerated by `src/19_figures.py`, which takes the figure
names as arguments and rebuilds all of them when given none:

```
python src/19_figures.py --list
python src/19_figures.py
```

The eight that had previously been made by hand — `uiprmd_vs_intellirehab`, `pilot_viewpoint_real`,
`pilot_framing_failure`, `what_dataset_looks_like`, `uiprmd_looks_like`, `pilot_gt_frames`,
`deid_verify`, `pilot_reps_after_cut` — now have named functions there. Five reproduce byte for byte;
`deid_verify` and `pilot_framing_failure` differ only in PNG encoding (a different interpreter's Pillow),
and `pilot_viewpoint_real` changed on purpose, because it had been drawn from a ground truth that
`src/12_track_knee.py` has since replaced (see below).

Two figures read files that must not leave this machine: `pilot_gt_frames` opens the original `.MOV`,
and `pilot_framing_failure` and `deid_verify` read `video_deid/`. Each checks for its inputs and prints
what is missing instead of failing, so the script still runs on a copy that holds only the shareable
crops. Inputs are always read from `results_full/`; `--out` moves only the outputs.

**One figure's numbers moved, and the claim built on them was withdrawn.** `pilot_viewpoint_real` had
been drawn before `src/12_track_knee.py` existed, so its lateral arcs — 13.6° and 10.2° — were the
stationary support leg. Regenerated against the current ground truth it reports **75.2°** (Right, n=14)
and **53.9°** (Left, n=19) against frontal arcs of 23.5° and 15.8°. An earlier draft of §4.4 quoted the
old figures as evidence that the frontal view loses 81–87% of the arc; §4.4 now withdraws that claim
entirely, because the frontal ankle is pinned to the bottom of the frame and the comparison measures the
framing failure rather than the viewpoint. The sample counts are printed on the figure itself, since an
arc resting on fourteen frames should not look like one resting on hundreds.

---

## 9. What is left

**The gate has to be rebuilt.** §4.8 shows it scoring below the base rate, and the diagnosis is specific
enough to act on: `legs_merged` encodes an assumption — that two co-located leg chains mean the estimator
lost one — which holds for a seated single-leg extension and fails for any bilateral movement seen from
the side. Removing that one rule lifts precision from 18.1% to 24.6%, barely above the 22.8% base rate,
so removal is not a fix either. The rule needs to be replaced by something that can distinguish the two
cases, and the honest version of that is probably not a rule at all.

**The VLM should be combined with the gate rather than compared to it.** They fail in different
directions: the model ranks measurability better and cannot name a cause, the rules name causes and rank
backwards. The obvious next experiment is to use the model's verdict as a feature alongside the geometric
ones in the learned error predictor of §4.2, which would test whether the two sources of evidence are
complementary or redundant. Nothing in this report answers that.

**A passing example on the project's own footage is still missing.** Every clip from the pilot is a
rejection. REHAB24-6 now supplies passing examples for the evaluation, but a demonstration filmed on the
same phones as the pilot would close the loop — filmed about 20° off true lateral, with the framing
checked at both ends of the range from each phone.

**The azimuth estimator has never seen a real camera.** REHAB24-6 labels each repetition's orientation,
so it can now be tested on real video instead of on projections, at least at the three-category
resolution the dataset provides.

**Two checks are outstanding.** The Vicon track in UI-PRMD would be the project's first independent
reference instrument, but Kinect/Vicon frame-count ratios vary 2.6–4.5 across recordings and the time
alignment must be confirmed before it is used per frame. And the pilot's 14 and 19 surviving lateral
frames are few enough to annotate by hand, which would give the pilot a reference that does not come from
the estimator being judged.
