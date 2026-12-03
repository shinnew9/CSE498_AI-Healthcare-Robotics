# Knowing When the Measurement Is Wrong
### A capture-validity layer for video-based joint range-of-motion assessment in orthopedic telemedicine

**CSE 498 — AI, Healthcare and Robotics · Prof. Chuah · Individual project**
Proposal, 13 October 2026 · Class ends 5 December 2026 (7 weeks 4 days)

---

## 1. Problem

Post-operative orthopedic follow-up is dominated by one number: **joint range of motion (ROM)**. It is a
decision threshold, not a descriptive statistic. After total knee arthroplasty, failure to regain flexion by
the expected point can trigger intervention. A measurement error of 15° can flip that decision.

Remote measurement of ROM already works — in the lab:

| Study | Joint | Agreement |
|---|---|---|
| Teleconference goniometry | ankle, great toe | ICC 0.82–0.93 |
| Zoom + smartphone app | shoulder flexion | ICC 0.91–0.99 |
| Virtual vs in-person goniometry | upper extremity | ICC ≥ 0.78 (wrist only 0.60–0.65) |

**Every one of those results assumes a trained measurer and a controlled recording.** In the ankle study the
measurer had been trained by a licensed occupational therapist. When the patient films themselves at home,
nobody has characterised what happens. A systematic review of remote ROM methods concludes that *"there is a
lack of evidence for the use of observational goniometry or visual estimation alone when precise measurements
are required"*, and that most remote techniques *"required the use of photographs … and the identification of
landmarks (post-examination) to maximize accuracy."* Surveys of clinicians working in telehealth name
**camera angle, limited field of view and movement tracking** as their primary obstacles.

So the clinical bottleneck is not measurement. It is **trust**: given a number extracted from a home video,
the clinician has no way to know whether it reflects the patient's joint or the patient's camera position.

> **This project does not try to measure ROM better. It tries to know when the measurement is invalid,
> and to tell the patient how to fix it.**

### What this is, and is not

| | |
|---|---|
| ✅ A measuring instrument that reports its own validity | "Flexion 105° ± 8°, low confidence — refilm from the side" |
| ✅ Capture guidance | "Your knee is cut off; step back and film from your left" |
| ❌ Not a therapy coach | It never says *how to exercise* |
| ❌ Not a diagnostic or counselling agent | It never says *whether this is normal* |

Clinical judgment stays with the clinician. The system's only claim is about its own numbers.

---

## 2. Why the camera angle is the core difficulty

A 3D joint angle projected onto a 2D image is foreshortened. If the plane of motion is tilted by φ from the
image plane, the measured angle is wrong by an amount that grows with φ. With a single camera there is no
depth, so φ is unknown — and for a limb pointing directly at the camera the true angle is
**information-theoretically unrecoverable**. No amount of modelling fixes that case; the correct response is
to refuse to answer.

There are, however, several software levers between "ignore it" and "give up":

| | Strategy | Cost |
|---|---|---|
| 0 | Use the 2D angle as-is (current practice) | none |
| 1 | Estimate φ and correct geometrically | low |
| 2 | Monocular 3D pose, compute the angle in 3D | medium |
| 3 | Exploit parallax from the patient's own movement, or two recordings | low (protocol) |
| 4 | Fit a constrained body model (fixed bone lengths, joint DOF limits) | high |
| 5 | Learn the correction from (oblique view → true angle) pairs | medium |
| 6 | Abstain | none |

**Where each lever stops working, and where 6 becomes the right answer, has not been published.**
Mapping that boundary is the contribution.

---

## 3. Preliminary results (already obtained, 13 Oct)

Using **IntelliRehabDS** (Zenodo 4610859, CC-BY-4.0): 2,589 recordings, 30 subjects, 9 rehabilitation
gestures, Kinect v2 25-joint 3D skeletons, subjects standing / seated / in wheelchairs, with
clinician-assigned correct/incorrect labels.

Because the dataset provides **3D** joint positions, the true joint angle is computed directly, and a virtual
camera can be rotated to any azimuth and the skeleton re-projected. This generates
**(oblique 2D view → true 3D angle) training pairs at zero marginal cost** — work that would otherwise
require a motion-capture laboratory.

### 3.1 How fast does the measurement degrade off-axis?

All 2,582 usable recordings, 4,342 joint-recordings, 78,156 view-pairs. Error is measured relative to each recording's own
best camera view; ROM is a robust 5th–95th percentile span.

| Deviation from best view | mean error | median | p95 | **within clinical 5°** |
|---:|---:|---:|---:|---:|
| 0° | 3.4° | 1.2° | 14.8° | **78 %** |
| 10° | 6.1° | 3.8° | 19.3° | **60 %** |
| 20° | 9.6° | 6.7° | 26.9° | **37 %** |
| 30° | 13.6° | 9.8° | 38.0° | **21 %** |
| 60° | 26.9° | 21.7° | 76.3° | 10 % |

> **20° of camera misalignment halves the fraction of clinically usable measurements (78 % → 37 %).**
> Even at the ideal view only 78 % fall within 5°, a floor set by skeleton noise and projection loss.

A secondary finding: for these predominantly sagittal-plane movements the optimal camera sits **70–110° from
the frontal view** — the frontal view used for the original recordings is close to the worst possible one.
This is itself an argument that capture guidance matters more than measurement technique.

### 3.2 Can the system detect a bad view from the 2D keypoints alone?

A regressor is given **only** features computable from the projected 2D keypoints — what a pose estimator
would output from the patient's single video — and asked to predict the ROM error it is about to make.
Ground truth is used for training and evaluation only. All 2,589 recordings, all 30 subjects,
**78,156 view-pairs**, subject-disjoint 5-fold grouping.

```
baseline (predict the mean error)   MAE 15.46°
model                               MAE  7.75°   R² 0.718   corr 0.848
without the strongest feature       MAE  9.69°   R² 0.558   corr 0.748
```

Most informative features after the measured ROM itself: the **ratio of minimum to maximum projected segment
length** (direct evidence of foreshortening) and the **temporal coefficient of variation of segment length**.
In 3D a bone length is constant; any variation in its projection is out-of-plane motion. The physics is
visible in the features — and the model survives removal of its strongest single predictor.

### 3.3 Does abstention buy clinical usability?

| coverage kept | mean error | median | within 5° |
|---:|---:|---:|---:|
| 100 % | 20.2° | 13.4° | 24 % |
| 50 % | 7.9° | 6.1° | 43 % |
| 20 % | 5.0° | 3.5° | **62 %** |
| 10 % | 3.9° | 2.6° | **72 %** |

Discarding the clips the model expects to be wrong raises the clinically usable fraction from 24 % to 62 %
at 20 % coverage, and to 72 % at 10 %. Without the strongest feature the same operating point still reaches
53 %. In deployment a discarded clip is not lost — it becomes a **refilm instruction**, so coverage is
recovered on the second attempt rather than abandoned.

*(Figures and logs in `results_full/`. Both §3.1 and §3.2 are computed on the full dataset.)*

---

## 4. Proposed features

| | Feature | What the user sees | Source lab |
|---|---|---|---|
| **F1** | **Capture-validity gate** | "This clip cannot be measured — the knee leaves frame. Film from your left side, two steps back." | Lab 1 (frame/landmark checks) |
| **F2** | **ROM with an uncertainty bound, and abstention** | "Flexion 105° ± 8°" / "not measurable" | Lab 2 |
| **F3** | **Longitudinal change validation** | "Week 6 vs week 2: the 14° gain exceeds measurement uncertainty — real improvement" | Lab 3b |
| **F4** | **Learned geometric correction, benchmarked against abstention** | fewer refilms for the same error level | Lab 2 |

F3 matters because between-session reliability is the weakest link in the literature (one hip study reports
within-session agreement near perfect but between-session ICC ≈ 0.6), and post-operative decisions are made
on the **trend**, not a single number.

---

## 5. Evaluation

**No new rubric is invented.** All criteria are external:

| Quantity | External standard |
|---|---|
| What to measure, how to document | **AO Neutral-0 method** (Ryf & Weymann); AAOS *Joint Motion: Method of Measuring and Recording* |
| Acceptable measurement error | **5°**, the conventional clinical goniometry threshold |
| Movement correctness | IntelliRehabDS clinician-assigned correct/incorrect labels |

**Metrics**, each reported on its own:

1. **Error budget** — ROM error as a function of camera deviation, framing and frame rate.
2. **Calibration** — correlation and MAE between predicted and actual error; reliability diagram.
3. **Coverage–risk** — residual error and clinically-usable fraction as a function of abstention rate.
4. **Correction gain** — reduction in refilm rate at a fixed error level (F4 vs F2 alone).
5. **Change detection** — true/false positive rate for "real improvement" across simulated visits (F3).

Subject-disjoint splits throughout; no subject appears in both train and test.

---

## 6. Timeline

| Week | | Deliverable |
|---|---|---|
| W1 | 10/13–10/19 | ✅ **done** — dataset, angle extraction, error budget, first calibration result |
| W2 | 10/20–10/26 | Camera-deviation estimation from 2D keypoints; full 30-subject run |
| W3 | 10/27–11/02 | Capture-validity gate (F1) with refilm reasons |
| W4 | 11/03–11/09 | Abstention + coverage–risk (F2) — **core result complete** |
| W5 | 11/10–11/16 | Learned correction (F4); correction vs abstention |
| W6 | 11/17–11/23 | Longitudinal change validation (F3); VLM arm if time |
| W7 | 11/24–11/30 | *Thanksgiving — buffer* |
| W8 | 12/01–12/05 | Report and presentation |

**W1–W5 require no RGB video, no pose estimator and no large model.** The core result is already de-risked.

---

## 7. Risks

| Risk | Mitigation |
|---|---|
| **No RGB video in either public dataset.** IntelliRehabDS ships depth only; KIMORE's RGB is gated behind an email request to the authors. | The core study needs only skeletons. A half-day self-filmed pilot (2 subjects, 5 camera angles, goniometer reference) checks that the synthetic projection study transfers to real pixels. Request to KIMORE authors sent in parallel. |
| Kinect skeleton is itself noisy, so "ground truth" is approximate | Report the ideal-view floor (78 % within 5°) explicitly as the noise ceiling; it bounds every claim |
| Dataset is rehabilitation gestures, not post-operative orthopedics | Stated as a limitation; the method is dataset-agnostic and clinical validation in the target population is future work |
| VLM component fails to estimate angles | Expected. The VLM is given only the *usability judgment*, never the angle. A negative result there is still a reportable comparison |
| Subsample could weaken generalisation | Resolved — the calibration result is on all 30 subjects, 78,156 view-pairs, subject-disjoint |

---

## 8. Relation to the course

Stated honestly:

| | Contribution |
|---|---|
| **Lab 2** (ReVA VQA) | **Central.** The evaluation discipline is lifted directly — the Lab 2 scorer had to *"report completion separately from accuracy"*, and the coverage–risk analysis here is that same separation with one change: an abstention is no longer automatically counted as wrong. LoRA fine-tuning and the 11 GB-GPU workflow carry over to the optional VLM arm. |
| **Lab 3b** (counselling trainer) | **F3 only.** What transfers is the cross-session state design — the persisted object changes from a patient persona to a measurement history. |
| **Lab 1** (object detection) | **Weak without RGB.** Frame-coverage checks apply; open-vocabulary detection of support objects (strap, chair, assisting hand — distinguishing active from active-assisted ROM) is a genuine use but requires the self-filmed pilot. |
| **New skills** | Pose estimation and projective geometry are not from the course and are budgeted as learning time in W2–W3. |

The assigned reading connects directly. DRAGON, GuideNav and Guide-LLM all concern AI compensating for what
a body cannot do, and all three share the failure this project targets: **Guide-LLM raises a false hazard
alarm in one case out of three and never computes its own precision; DRAGON's VQA answers "far" or "close"
with no depth and never abstains.** *More than Decision Support* (CHI '26) documents the patient side of the
longitudinal clinic-to-home gap; this project addresses the clinician side of the same gap.

---

## 9. Deliverables

- Reproducible pipeline (`src/`), subject-disjoint evaluation, pinned environment
- Error-budget table and coverage–risk curves on all 30 subjects
- Report in the course format, and a presentation
- The (oblique view → true angle) pair set released as a derived artifact, licence permitting

---

## References

1. Capecci M. et al. The KIMORE Dataset. *IEEE TNSRE* 27(7):1436–1448, 2019.
2. IntelliRehabDS — A dataset of physical rehabilitation movements. Zenodo 4610859, CC-BY-4.0.
3. Ryf C., Weymann A. *Range of Motion — AO Neutral-0 Method.* Thieme, 1999.
4. AAOS. *Joint Motion: Method of Measuring and Recording.* 1965.
5. Considerations surrounding remote medicolegal assessments: a systematic search and narrative synthesis of the range of motion literature. PMC9291801.
6. Agreement and concurrent validity between telehealth and in-person diagnosis of musculoskeletal conditions: a systematic review. PMC11177434.
7. Validity and Reliability of Teleconference-Based Goniometry for Ankle and Great Toe ROM. PMC12064147.
8. Reliability Analysis of In-person and Virtual Goniometric Measurements of the Upper Extremity. PMC10399114.
9. Technologies to Support Assessment of Movement During Video Consultations. *Exploratory Study.*
10. Liu S. et al. DRAGON: A Dialogue-Based Robot for Assistive Navigation with Visual Language Grounding. *IEEE RA-L*, 2024.
11. Hwang H. et al. GuideNav: User-Informed Development of a Vision-Only Robotic Navigation Assistant for Blind Travelers. *HRI*, 2026.
12. Song S. et al. Guide-LLM: An Embodied LLM Agent and Text-Based Topological Map. arXiv:2410.20666.
13. Cao Y. et al. More than Decision Support. *CHI*, 2026.
