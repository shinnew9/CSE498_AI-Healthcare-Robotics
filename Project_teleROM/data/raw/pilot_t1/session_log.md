# Pilot session log — second shoot

## 2026-11-29

Eight clips, filmed by the subject, cropped by hand before upload. No angle board and no
goniometer, so **nothing here is an accuracy result**. Shot as four matched pairs, which
is what makes the set worth having: the same exercise, filmed once so the exercised leg
stays inside the frame and once so it leaves.

| prefix | meaning |
|---|---|
| `FrameIn_` | the exercised leg is kept inside the frame |
| `FrameOut_` | the exercised leg is allowed to leave the frame |
| `Left` / `Right` | which leg is being exercised (confirmed from ankle travel, not from the name) |
| `Vertical` | **side view** — phone held upright. The word records the phone, not the camera. |
| `Horizontal` | **front view** — phone held on its side, looking down the leg |

Task: seated knee extension on a chair, about ten slow reps per take.

### Clips

| file | displayed | duration |
|---|---|---|
| `FrameIn_LeftVertical.MOV` | 1080x1796 | 25.61 s |
| `FrameIn_RightVertical.MOV` | 1080x1760 | 28.44 s |
| `FrameIn_LeftHorizontal.MOV` | 1918x954 | 28.75 s |
| `FrameIn_RightHorizontal.MOV` | 1918x944 | 26.38 s |
| `FrameOut_LeftVertical.MOV` | 1080x1804 | 24.40 s |
| `FrameOut_RightVertical.MOV` | 1080x1772 | 18.22 s |
| `FrameOut_LeftHorizontal.MOV` | 1918x856 | 19.90 s |
| `FrameOut_RightHorizontal.MOV` | 1918x854 | 13.08 s |

All eight: HLG / BT.2020, ~30 fps, container metadata stripped by the editing pass, so
there is no capture time or device model and the two views of a session cannot be
frame-synced. Arcs can still be compared between views; single instants cannot.

Every take includes walking to and from the chair at the ends. `src/29` finds the seated
window automatically (longest run with a near-stationary knee) and drops the rest; without
that step the walking frames read as an enormous knee arc and give the standing leg a
perfect-looking thigh.

### Faces

*Settled on 2026-11-30 by looking at the frames. Three automated attempts disagreed with
each other and all three were wrong, so none of their numbers is repeated here.*

The crop removes the head for the whole of the seated exercise in every clip. It does not
remove it when the subject **leans forward** between takes, to place or pick up the sticky
notes. Frames checked by eye, with a face or the side of the head plainly in shot:

| clip | seen at |
|---|---|
| `FrameIn_LeftHorizontal` | ~22.9 s, ~23.2 s |
| `FrameIn_RightHorizontal` | ~8.6 s, ~9.2 s |
| `FrameIn_RightVertical` | ~8.7 s |

Those moments are outside the seated window `src/29` measures, so no measurement in this
project touches them, and the two frames published in the deck contain no face. But the
**raw files do**, and anything cut from them for sharing has to avoid those seconds or be
masked with `src/08_deidentify.py`.

**Why the automated answers are not in this table.** Asking a pose model (`src/26`,
`src/31`) where the head is gives a number for every frame whether or not the head is in
shot: YOLO scored the head low and under-reported, MediaPipe emits all 33 landmarks with
an optimistic `visibility` and over-reported. Switching to a real face detector
(`src/32`, BlazeFace) made it worse in a new way: of 31 regions it flagged across the
eight clips, **every one was a false positive** -- the sticky note on a knee, a hand, a
blurred sleeve -- and it missed the real face at 8.7 s in `FrameIn_RightVertical`
entirely. A pale wall, dark clothing and a small bright rectangle are apparently a face.
The scan is still worth running as a place to start looking, but its output is a list of
frames to check, never an answer.

### What the clips show

Pose run with `src/26_pose_yolo.py pilot --weights yolov8x-pose.pt`, scored by
`src/29_pilot_t1_report.py`. **No clip in the set yields a trustworthy knee ROM**, and the
three reasons are the three failures the report argues about:

**1. The front views foreshorten the thigh.** Looking down the leg, the thigh projects to
between a third and a quarter of the shank — a shape no leg has. The angle measured through
that projection says the knee moves 13° and 7°, when the side view of the same session says
59°.

**2. When the leg leaves the frame, both leg chains collapse onto the leg that stayed.**
Both `FrameOut_*Vertical` takes: mean ankle separation under a tenth of a thigh, neither
ankle travelling more than 0.7 thigh-lengths. The arc that comes out, 26° and 23°, belongs
to the support leg. These two takes have the *best* limb geometry in the set — shank over
thigh 0.91 and 1.06, near-perfect — and the steadiest hip. **The clip that looks most
trustworthy is the one measuring the wrong leg.**

**3. Framing tight on the leg costs the hip.** Both `FrameIn_*Vertical` takes cut the torso,
and with no torso in shot YOLOv8x drags the hip down the thigh, roughly halfway to the knee,
and scores it near 0.2. The knee and ankle score 0.93. It is visible to the naked eye once
the keypoints are drawn on the frame, and the measurement confirms it: thigh 264 px against
shank 583 px on `FrameIn_RightVertical`, where a person's two segments are close in length.
**Not one frame of 361 puts the leg in a possible shape**, and `FrameIn_LeftVertical` manages
one frame of 324. Both `FrameOut_*Vertical` takes, which keep the torso, land within a fifth
of 1.00 in most frames. The angle is built from hip, knee and ankle, so a hip in the wrong
place makes the whole angle wrong — not noisy, wrong.

### The one measurement that survived

`FrameIn_RightVertical`, with the hip pinned to its median position over the frames where
the model is sure — legitimate only because the exercise is seated and the hip does not
move. That takes it from 11% of frames usable to 100%.

Ten clean reps. The bent end repeats to about 3°, the straight end to about 3° once a single
outlier rep is set aside. **That is a precision result and nothing more.** The hip it was
pinned to is the median of the model's own hip estimates, and those are the misplaced ones
described above — so the pin is steady but in the wrong place. The angles it gives, a
straight end near 31° and a bent end near 88°, are consistent with each other and should not
be quoted as the knee's actual range.

*Corrected 2026-11-30.* This section first read the limb ratio of 2.9 as the camera not being
square to the plane the shin swings in. It is not: the ratio is that far from 1 because the
hip keypoint is halfway down the thigh, which the drawn keypoints show plainly. The camera
angle may be off as well, but it is not what this number measures.

### Can a different estimator just place the hip properly?

Asked on 2026-11-30 and tested, because it is the first thing anyone will say. Three
runs on the same clips, scored by `src/30_hip_compare.py`. The column that settles it is
the share of frames in which the estimator will commit to a hip position at all:

| clip | estimator | hip scored | shank/thigh | thigh direction swings |
|---|---|---|---|---|
| `FrameIn_RightVertical` | YOLOv8x @1280 | 1% | 2.06 | 81° |
| | YOLOv8x @1920 | 0% | 4.96 | 166° |
| | Keypoint R-CNN | 7% | 1.27 | 504° |
| `FrameIn_LeftVertical` | YOLOv8x @1280 | 10% | 1.56 | 25° |
| | Keypoint R-CNN | 30% | 1.22 | 187° |
| `FrameOut_RightVertical` | YOLOv8x @1280 | **76%** | 0.95 | 36° |
| `FrameOut_LeftVertical` | YOLOv8x @1280 | **91%** | 0.89 | 41° |

*Numbers superseded 2026-11-30 (afternoon).* `src/30` was reporting whichever leg had
more confident frames, which on these clips is the leg that did not move. Re-run it for
the current figures: the YOLOv8x row for `FrameIn_RightVertical` becomes 11%, on the
right leg, not 1% on the left. The conclusion below is unchanged. See the correction at
the end of this file.

**No.** A different architecture does not fix it, and more pixels make it worse. The same
two estimators commit to a hip in three quarters to nine tenths of the frames on the takes
that keep the torso, and in a tenth or less on the takes that crop it away. Two
architectures failing in the same place on the same frames, and succeeding in the same
place on the other frames, is what a missing-information problem looks like rather than a
model-quality one: the hip is inside the body, no camera sees it directly, and every
estimator infers it from the pelvis and torso outline. Crop those out and there is nothing
left to infer from.

Worth noting for the write-up: R-CNN puts the hip at a far more believable *distance*
(shank/thigh 1.27 against YOLO's 2.06) while being much worse at holding a *direction*
(504° against 81°). The knee angle uses only the direction, so R-CNN is the worse of the
two here despite drawing the better-looking leg. A still frame would have said the
opposite.

### For a third shoot, if there ever is one

No single take in this set has all three of: hip in frame, foot in frame at full extension,
and the two legs visibly apart. The side view needs all three at once.

---

## Correction, 2026-11-30 (afternoon): the confidence floor was wrong for MediaPipe

Found while porting the measurement into `app/` and checking the port against the
figures in the deck. `src/29_pilot_t1_report.py` and `src/30_hip_compare.py` were both
applying a 0.5 confidence floor to MediaPipe output. That floor was written for
YOLOv8-Pose, whose keypoint score is a probability meaning "I am this sure where the
joint is". MediaPipe's `visibility` is not that number. It means "this joint is not
occluded".

On a seated side view the exercised leg is the FAR leg, behind the near one, so it
scores near zero exactly when it is the leg being measured:

| `FrameOut_RightVertical` | hip > 0.5 | knee > 0.5 | ankle > 0.5 | median knee | median ankle |
|---|---|---|---|---|---|
| left leg (still) | 90% | 68% | 77% | 0.64 | 0.76 |
| **right leg (exercised)** | 90% | **1%** | **2%** | **0.06** | **0.13** |

The positions on that right leg are correct and were checked by eye at both ends of the
swing. Only the self-reported confidence collapses.

**What this did.** With the 0.5 floor, `ankle_travel["R"]` came out `nan`, the exercised
leg was discarded, and the analysis fell through to the still left leg. The stored
report, `results_full/pilot_t1_report_keypoints_mediapipe.json`, therefore claimed a
13.9 degree arc on the left leg of a clip that swings about fifty degrees on the right,
and marked all four side views `measurable`. It contradicted the deck and nobody noticed,
because the failure produced a plausible-looking number rather than an error.

**The fix.** The floor is now per-estimator in both scripts, as it already was in
`src/30`'s `DIRS`, and MediaPipe's is 0: nothing is gated on `visibility` and the
geometry does the judging. `src/29` prints the floor it used at the top of every run.
In `src/30` two further things had to follow:

* the leg reported is now the one whose ankle travelled furthest, i.e. the exercised
  one. Ranking by "which leg has more confident frames" picks the still leg whenever the
  worked leg is the far one, and ties outright once the gate is 0.
* the seated window is now found explicitly, as `src/29` does. It used to happen by
  accident: the confidence gate dropped the walking-to-the-chair frames as a side effect.
  Without the gate those frames came back in, and a knee carried across a room travels
  further than any hip, which inverts the whole point of the table.

**What the corrected run says.** `FrameOut_RightVertical` is now read on the **right**
leg, shank/thigh **1.02**, hip located in 100% of frames, most bent **72.7 degrees** —
matching the deck's 1.02 and 72.8. The straight end moves from 21.5 to **15.0 degrees**
and the arc from 51.3 to **57.8**, in the direction the deck predicted out loud: the
frames at full stretch, where the foot reaches the frame edge and `visibility` collapses,
are no longer thrown away. In `src/30` that clip's MediaPipe row is now the tightest in
the table — hip travelling 85 px against the knee's 91, thigh direction holding to 12.8
degrees — which is the row the whole argument rests on.

**Two figures in the submitted deck move.** Slide 16 says YOLOv8x "found the hip in 1
frame in 100". That 1% was the left leg, the one that did not move; the exercised right
leg is 11%. The R-CNN figure of 7 in 100 is unchanged. The conclusion — that the general
detectors will not commit to a hip on these takes while MediaPipe does in every frame —
is unaffected, but the paper should quote 11%, not 1%, and should say which leg.

**Still open.** None of this separates the three clips the deck calls failures. All four
side views come back `measurable` under every corrected run, with shank/thigh between
0.94 and 1.19. That is the deck's own finding restated: a misplaced hip still comes out a
plausible length, so the length check passes. The only signal that does separate them is
repetition-to-repetition spread — 24.5 degrees at the bent end on `FrameIn_LeftVertical`
against 6.9 on the clip that worked — and four clips is not enough to set a threshold on.

**Housekeeping.** `results_full/pilot_t1_report.json` and `.png` were orphans from before
the output filename carried the estimator name — no current script wrote them, and nothing
in them said which estimator they came from. They were the YOLOv8x run, byte-identical to
`pilot_t1_report_keypoints_yolov8x.{json,png}`, and were deleted on 2026-11-30. Every file
in `results_full/` named `pilot_t1_report_*` now carries the estimator it came from.

## Correction, 2026-11-30 (evening): which leg is the exercised one

Found while preparing the demo clip for the app, which picked the left leg on
`FrameOut_RightVertical`.

`src/29` identified the worked leg as the one whose **ankle travels furthest**. That is
how far the foot moves across the picture, and it is confounded by two things that have
nothing to do with the exercise: the whole body shifting on the chair, and the planted
foot sliding. Checked against the clip filenames, it picks the right leg on two of the
five side-view takes.

`src/28` already had the better definition — the leg whose **knee angle** moves — and
that one is right on four of five.

Switching outright made three rows worse, all on the YOLO and R-CNN runs, and all where
the two legs' arcs were within a couple of degrees of each other. The reason is
structural: the knee angle is hinged on the hip, and the hip is exactly what those
estimators get wrong on these clips. Both legs then come out with a similar meaningless
arc and the choice flips at random. Ankle travel uses no hip at all, so it is the more
robust answer precisely when the hip is untrustworthy.

So the rule now in both `src/29` and `app/index.html`:

> The knee arc decides the leg when the winning limb is leg-shaped (`PLAUSIBLE`) **and**
> its arc is at least a quarter larger than the other leg's. Otherwise ankle travel
> decides.

The quarter is a judgement call, not a measured constant, and it only chooses which of
the two rules is applied — never the measurement itself.

**What moved.** Of sixteen stored clip-rows across the four estimators, **one**:
`keypoints_mediapipe / FrameIn_RightVertical` now reads the **right** leg instead of the
left, arc 29.6° → 52.0°. The clip is named `Right`. Everything else is byte-identical,
including every figure the deck quotes.

A related finding, from building the demo clip and worth a line in the write-up:
**downscaling the video to 720 px wide costs nineteen degrees of range of motion** — the
same fourteen seconds read 47.3° at the native 1080 px and 28.1° at 720 px — and passes
every geometric check while doing it. Same failure as a misplaced hip, reached by a
different route. Details in `app/README.md`.

## Correction, 2026-12-02 (small hours): there IS a face in the demo clip

The note above says the raw files contain a face and anything cut from them has to avoid
those seconds or be masked. The clip cut for the app's **Use the example clip** button,
`app/sample/clip.mp4`, did neither, and `app/.gitignore` and `app/DEMO.md` both claimed it
had no face in it.

That claim came from eyeballing a 24-frame contact sheet — 24 of the clip's 420 frames.
The head comes down into shot when the subject leans forward at the bent end of a
repetition, which is exactly the moment a sparse sample steps over. It is plainly there in
the *most bent* frame the app's own result screen puts on screen.

Both files are corrected. The clip stays gitignored, so nothing was published.

**Masking it is not a one-liner, for a reason worth writing down.** A static box, which is
all `src/08_deidentify.py` offers, cannot work here: the face reaches 0.38 of the frame
height while the hip rises to 0.11, so any band wide enough to cover the face also covers
the hip the knee angle is built from. And the mask cannot be placed by face detection
either — the detector returns nothing at all on the two frames the result screen shows,
because the head is tilted down in profile. `results_full/demo_backup_slide.png` works
around this by placing the mask from BlazePose's eleven head landmarks, which stay tracked
throughout. Doing that frame by frame to the video, and then re-verifying that the
measurement survives the blur, is after-the-talk work.

**What this says about the project, beyond the clip.** De-identification was being
verified by looking at a handful of frames, and the one quantity that would have caught
this — how often the head enters the frame — is the quantity the project had already
established neither the pose models nor the face detector can be trusted to report. That
gap is still open. The deck's own published frames were checked again tonight and are
clean: `results_full/pilot_gt_frames_RightVertical.png` is cropped at the shoulders in all
twelve tiles.

## Bug, 2026-12-02 (05:00): the live skeleton was drawn in the wrong place

Found by running the app in a real browser for the first time, on a clip whose shape is
not 3:4. The overlay canvas carries landmark coordinates in the video's own pixels, and
its CSS stretched it over the whole `.frame` box, while the video inside that box is
`object-fit: contain` and therefore letterboxed. So on any clip that is not 3:4 the
skeleton was scaled across the black bars and drawn off the body.

Worst where it matters most: a 1280x720 laptop webcam in a 760px column was out by about
290 px vertically — the live framing view, which is the first thing the demo shows.

Fixed with `fitOverlay()`, which positions and sizes the canvas onto the video's displayed
rectangle and runs on every draw and on resize.

Two things worth keeping from this:

* **The saved end-of-swing frames were never affected.** `grab()` composites the overlay
  onto a canvas at the video's own pixel size, so both are in the same coordinate system.
  That is why `results_full/demo_backup_slide.png`, rendered independently in python, and
  the result screen's two frames both looked right while the live view was wrong.
* **No amount of reading the code would have found this.** It is a bug in the relationship
  between a CSS box and a canvas, and it only appears on screen. The app had been checked
  by transcribing its arithmetic back into python and agreeing to within a couple of
  degrees; the arithmetic was never the problem.

## Bug, 2026-12-02 (13:00): measure() could never return, and the warnings never fired

Two faults in `app/index.html`, both found the same way -- by someone opening the
page in a browser and trying to use it, which is the only method that has worked
all project.

**1. `const rec`, then `rec = whole`.** `measure()` narrows the frame list twice:
once to the seated window, once to the frames with every joint in shot. The
second narrowing assigned to a `const`. A `<script type="module">` is always
strict mode, so that is a `TypeError: Assignment to constant variable` at
runtime, not a parse error -- the page loaded, the skeleton drew, the clip played
to the end, and then nothing happened at all. `video.onended` called
`show(measure(...))` with no `try`, so the throw went to the console and the
result screen never appeared. **Every take with the leg in shot hit this line.**
The python mirror (`app/verify_port.py`) does not have the fault and cannot: it
is python, where rebinding a name is always allowed. Verifying a port against a
mirror checks the arithmetic and says nothing about whether the thing runs.
Fixed; `measure()` is otherwise byte-identical to the version the pilot numbers
were taken from, so 52 deg / 47 deg stand. `finish()` now catches and reports.

**2. The framing warnings were only drawn when not recording.** The live loop
updated the instruction line inside an `else` branch of `if(recording)`. So the
warnings ran during the preview and went silent the moment Record was pressed --
and during a clip read from a file, where `recording` is true from the first
frame, they never ran at all. A joint leaves the frame precisely when the person
is moving, which is precisely when the old build stopped speaking. Anyone
testing with a file, as we did all week, saw no warning ever. This is F1's whole
claim and it was not reachable.

Rebuilt around it: the warning is a coloured band across the top of the picture
rather than a grey line below it; four per-joint chips (hip, knee, ankle, toe)
mark out/edge/in on every frame; and warnings are logged with timestamps and
shown on the result screen, so a clip that cannot be refilmed still says what
went wrong and when. The toe uses `foot_index` 31/32 and is **warned about only**
-- the angle is hip-knee-ankle, and nothing was added to the measurement.

**3. Added: `Connect your doctor`.** A direct WebRTC call, no server, no account
-- the two sides paste one session description each. The pose is computed on the
patient's device with the same `checkFrame()`; the video and six joint positions
per frame cross the link, about twelve times a second. The clinician sees the
patient's own number, their framing warnings, and a `measurable: yes/no` tile
that is the same refusal worded for someone being handed a number. Across the
open internet this needs a relay, which the page does not have on purpose; on one
machine or one wifi it connects with the cable out.

The previous page is kept at `app/index.html.bak-1252`.

## Bug, 2026-12-02 (evening): the same clip measured once and then never again

Reported from the browser, not from a test: pick *Use the example clip*, watch it
measure, go back to the home screen, pick the same clip again — and the app says
**"No one in shot"** for the whole 12 seconds. Same file, same machine, one minute
apart.

The pose landmarker runs in VIDEO mode. In that mode it keeps a clock, and every
timestamp handed to `detectForVideo` has to be later than the last one it saw —
for the lifetime of the landmarker, not per clip. One landmarker is built and
reused for everything here, so there is one clock. The code had **two** cursors,
one for filming and one for the call, and set both back to zero at the start of
every run. The first run was fine. The second handed the tracker a time from the
past, so every frame threw, the throw was caught and discarded as "a dropped
frame is fine", and the page reported the only thing it could see: no landmarks,
therefore nobody in shot.

Two faults, not one, and the second is the worse of them:

1. The cursor was reset. Now there is a single cursor that never goes backwards;
   starting a run pushes a *base* forward past it, which keeps the real spacing
   between frames.
2. A dropped frame and a thrown frame were handled identically. They are told
   apart now. The first exception message is kept, and a take that produced no
   pose at all while the tracker was throwing says the tracker failed instead of
   blaming the framing.

The second one is the lesson. An empty `catch` turned a fault in the app into a
confident, wrong statement about the patient's recording — which is the one kind
of error this project exists to argue against.

### Found alongside it

- **Checks asserted things they had never tested.** When `measure()` returns
  early (too short, or nobody in shot), most of its fields are never set, and the
  result screen rendered them straight from `undefined`: a green tick on "The leg
  stayed in shot — NaN% of frames", a flat claim that "the two ankles sat on top
  of each other the whole time" about two ankles that were never found, and a
  count of repetitions "on the right leg" when no leg had been chosen. There is a
  third state now — *not checked* — and it is used wherever the measurement did
  not get that far.
- **The bar title was set and never put back.** After one call, the result screen
  was still headed "Patient — live measurement". The screen names the bar now.

### Home screen, rebuilt again

It had been asking two different questions at the same level: *where is the video
coming from* (camera, a file, the example) and *who am I doing this with* (alone,
or with a clinician). The numbering gave it away — 1, 2, ·, 3, with the example
clip wearing a dot because it never fitted. Home is now the second question only,
two cards: **On your own** and **With your clinician**. The three sources sit one
level down, on their own screen, which is also where the demo path now starts.

## Navigation and F3, 2026-12-02 (late): the home screen was doing the tab bar's job

Noticed from the screenshots, not from the code: tapping **With your clinician** on
the home screen landed in exactly the same place as the **Call** tab at the bottom.
Two cards, two tabs, the same two destinations — and both screens had their bottom
half empty, which is the tell. A top level offered twice is a top level that has
not been decided.

The tab bar wins: it is on screen at all times and costs no taps. So the home
screen is gone, folded into the Measure tab, which now carries what home was
actually for — the claim, the privacy line — above the only question it has left
to ask (camera, a file, the example clip).

### The fourth tab is F3

That freed a slot, and asking "what should go in it" is the wrong question; asking
"what is actually missing" gave one answer. The app measured a knee and threw the
answer away. There was no store of any kind — no `localStorage`, nothing. And the
result screen ends with:

> Treat it as a figure to watch over weeks, not one to act on today.

Printed by an app that could not remember last week. That is **F3**
(`docs/PROPOSAL.md` line 148), and it was the only one of the four features with
nowhere in the app to live.

**History** now keeps every take on the device — measured and refused alike. The
refused ones stay because a history that quietly drops everything the app would
not measure flatters the app, and for a clinician the pattern in the refusals
(always the ankle, always at full stretch) is the useful half.

The comparison it makes is the F3 sentence, and it is hedged deliberately. The
change between the two most recent measured takes is judged against **how much the
repetitions inside those takes disagreed with one another** — the only uncertainty
this app has actually measured. A change that clears it is reported as *not simply
the spread*, never as *a real improvement*, and every reading carries the line that
nothing was checked against a goniometer.

`STATUS-2026-11-15.md` still stands: F3 has **no data path** in the research arm,
because all 30 IntelliRehabDS subjects have one session each. The app demonstrates
the mechanism; the dataset cannot validate it. Both halves go in the deck.

A side effect worth having: running the example clip twice gives the same angle
twice, so the change comes out near zero and the screen says it cannot be told
apart from the measurement's own spread. That is the demo. It shows the test
working by refusing to find something.

## 2026-12-02 (night): the refusal was right and its advice was wrong

Own clips, filmed standing and framed on the leg alone, were all refused. The
refusal was correct — the angle is hip–knee–ankle and the hip was above the top
edge of the picture, so there was nothing to measure. The live log said as much
at 0.8s: *"Your hip is out of shot."*

Two things were wrong anyway.

**It blamed the wrong joint.** The headline read "The leg was out of shot for most
of the recording" and the instruction underneath was *"Step back so the foot stays
in view even at full stretch"* — hardcoded, and the foot was in view the whole
time. It now counts which of hip, knee and ankle was outside the picture most
often and names that one, with the instruction that matches it. For the hip that
instruction is the project's own argument: film from further back with the upper
body in shot, because with the torso cut off the tracker puts the hip somewhere on
the thigh and the angle comes out believable and wrong.

Being refused is fine. Being refused and sent to fix the other end of the leg is
not.

**A page headed NO ANGLE was printing two angles.** The two end frames carried
"Straightest the knee got — 0°" and "Most bent — 174°" under a refusal. Those
figures come from the same tracker the take was refused over; they are exactly
what the screen is declining to report. The pictures stay, because seeing where
the hip dot landed explains the refusal faster than any check on the page, but
the degrees are gone and the caption now says what to look at.

0° and 174° on a standing leg are worth keeping in mind. That is BlazePose
extrapolating a hip it cannot see, on our own footage, producing numbers that
would have looked ordinary in a table. It is the thesis, demonstrated by accident.

Also: a picked file now shows its own name — on the capture screen, on the result,
and in each History row. A screen about a recording should say which recording.

## 2026-12-02 (night, cont.): the clips were the out-of-frame set

Correction to the entry above. Every clip tried from the local folder was from the
**out-of-frame** set — the ones filmed deliberately badly. So the app refused all
of them because all of them should be refused. The in-frame set has not been run
through the browser yet.

That makes the refusals a result rather than a fault, and the fix that came out of
it still stands: a refusal now names the joint that actually left the picture,
which on an out-of-frame set is precisely the label worth having.

### A framing guide, drawn on the picture

The thing those clips show is that a sentence arriving mid-take is too late. By
the time you have read "step back", you have moved. So the target is drawn on the
camera now: corner marks at the zone the app itself counts as safely inside the
frame — its own threshold, not a decorative inset — and two dashed lines labelled
SHOULDER and FOOT, because "shoulder to foot" is the instruction people get wrong.
The corners turn green the moment the framing passes, so the picture agrees with
the band above it.

It is on a canvas of its own rather than the skeleton overlay. `grab()` composites
the video and the overlay into the two end frames the result screen hands back,
and a guide baked into those would draw lines across the one picture whose entire
job is to let you see where the hip dot landed.

It stays on for a file as well as the camera. You cannot move a recording that
already exists, but the hip sitting outside the corner marks is the clearest
single image of why a take was refused — which is exactly what the out-of-frame
set is for.

Short words on the canvas (SHOULDER, FOOT), the explanation in HTML underneath:
text rendered into a canvas cannot be read aloud, selected or reflowed.

## 2026-12-02 (night, cont.): the guide points at the wrong three things

The in-frame set measures. The guide drawn for it did not survive contact.

**The two fixed lines are gone.** SHOULDER at a fifth of the way down and FOOT at
nineteen twentieths were a guess about sitting height dressed up as a threshold —
sitting heights differ by more than the margin those lines were claiming. Worse,
"shoulder above this line" reads as an instruction to crop your own head, which
the method has never required: the torso check only fires when the limb already
looks the wrong shape, and a shoulder in frame is not a face in frame.

**The three joints are named on the body instead.** HIP, KNEE and ANKLE are
labelled where the tracker put them, each coloured on its own — green inside the
safe zone, amber on the edge, red outside, with " OUT" appended when it is out.
The chips under the picture always carried the same verdict, but a chip cannot
tell you *which dot on the screen is the hip*, and a hip marked halfway down the
thigh is the failure this whole project is about. You have to see which dot is
which to catch it. The clinician's view gets the same labels; the verdict was
already crossing the link.

**The live knee angle is on the picture now**, beside where the progress figure
sits, because during a take they answer the same kind of question. It is not
shown on a frame the checks would refuse — it reads "no angle" instead. A number
taken from a bad frame is the one thing this project exists not to report, and
that has to hold for a live readout as much as for a result.

**A joint leaving the frame during a FILE now says the right thing.** It used to
say "step back, or tilt the camera up" over a recording that already exists —
the same mistake as the refusal that blamed the foot: told the truth, then handed
an instruction you cannot take. It now says the take has to be filmed again.

**The toe chip is amber, never red.** A red chip beside a green "framing is good"
band is a contradiction the picture should not be able to show, and the angle
never uses the toe: losing it is a heads-up, not a reason to re-shoot.

## 2026-12-02 (night, cont.): a portrait clip put the skeleton beside the body

A portrait take of the same exercise — `framein_leftvertical.mov` — tracked
nothing usable. The chips all read green, the band only complained that the ankle
was near an edge, and the drawn skeleton lay in pieces across the chair and the
carpet instead of down the leg. The landscape takes of the same exercise had been
tracking correctly the whole time.

That difference is the whole diagnosis. A `.MOV` off a phone carries a rotation
flag rather than rotated pixels. The browser applies it when it *displays* the
video, so `videoWidth`/`videoHeight` come back already swapped and the
letterboxing and the overlay lay out correctly — but the decoded texture handed to
a GPU reader can still be in the recorded orientation. The landmarks then arrive
in a frame turned a quarter circle from the one on screen, and multiplying them by
this W and H scatters them.

Fix: the tracker is handed a **canvas**, never the `<video>` element. Painting the
frame into a canvas first forces the browser's own rotation to be applied, so the
pixels the tracker sees are the pixels on the screen. One `drawImage` per frame on
a reused canvas, which does not register next to the pose estimate itself. Both
the filming path and the call path go through it.

Not verified in a browser from here — there is no browser on this machine. The
reasoning fits the symptom exactly (landscape fine, portrait scrambled, geometry
otherwise correct), but it is a hypothesis until a portrait clip is run again.

Also: the result screen now prints the take's pixel size beside its file name.
Two takes that tracked differently often differ by nothing else, and portrait
versus landscape is the first thing to check when a skeleton lands off the body.

## 2026-12-02 (night, cont.): the in-frame takes are filmed from the front

The orientation fix held: portrait clips now track down the leg. With that out of
the way the in-frame set shows what it was always showing.

`FrameIn_RightHorizontal.MOV` is refused with **shank 3.86 times the thigh**. A
hip merely guessed from a cut-off torso lands somewhere on the thigh and gives a
ratio nearer two. Four times means the thigh has almost no length in the picture
at all — which is what happens when the leg points at the lens. The live log says
the same thing by itself: *"Turn so the leg points across the camera, not at it"*
held for 7.5s and then 14.4s of a 25s take. The camera is in front of the
exercise, not beside it.

So: the warnings were right, the refusal was right, and **the result screen's
advice was wrong again.** It said *"Film again from further back, with your upper
body in shot"* for every implausible limb, hardcoded — and the upper body was in
shot. Third time this pattern has turned up: true diagnosis, impossible
instruction.

An implausible limb has two causes needing opposite instructions:

- **torso out of frame** → the tracker guesses the hip → step back
- **leg pointing at the lens** → the hip is found correctly and the thigh is
  foreshortened to nothing → turn side-on

It is decided from the take now, by how often the shoulder was actually outside
the picture, and the side-on wording says explicitly that the upper body was in
shot so the person does not go and re-shoot the wrong thing.

The "fewer than two repetitions" hint also said only "bend and straighten slowly,
five times over", which does not explain what a repetition is when the app has
just counted one. It now does.

### Still outstanding

**No take of our own has produced a number yet.** Every one shown so far is a
refusal, and the example clip remains the only clean measurement. The History
screen therefore has nothing measured in it, so the F3 change panel has never
appeared. For the deck that needs one in-frame take, filmed side-on, to measure.

### 2026-12-02 — the five checks renamed, and the end frames gated

The professor's objection to the wording was not about one phrase. "The leg looks
like a leg" was the example; the register was the problem. The five check titles
on the result screen were written to be friendly and ended up sounding unserious
in front of an audience that measures knees for a living. Renamed:

| was | now |
|---|---|
| Can you trust it | What was checked |
| The leg looks like a leg | The leg is in proportion |
| The two legs were told apart | The two legs stayed separate |
| The knee actually moved | The knee moved enough to measure |
| There were repetitions to compare | There was more than one repetition |
| The leg stayed in shot | Hip, knee and ankle stayed in frame |

The F3 verdict line lost "cannot be told apart from the measurement itself" for
"is no larger than the measurement's own spread", which says the same thing and
says it in the language of a measurement rather than of a conversation.

Nothing about what is tested changed. Only the names.

**And a real fault found in the same screenshots.** A take whose range came out
5° to 66° printed "Most bent — 173°" under the end-frame thumbnail. `maybeSnap`
fired on any frame with a leg in it, refused frames included, so the two end
frames could be chosen from a moment the gate had thrown away — a frame where the
legs overlapped and the angle was nonsense. The live angle badge was already
gated on `check.state !== "stop"`; the snapshots were not. They are now. This is
the fourth instance of the same class: the app asserting something from material
it had itself refused.

**[Corrected later the same day — see "App screens captured on the server" below: these two do NOT measure cleanly.]** FrameIn_LeftVertical and FrameIn_RightVertical both measure cleanly — 62° over
two repetitions on the left take, all five checks passing, the warning log
showing the walk to and from the chair being correctly discarded. Portrait
framing is no longer a problem now that the frames go through a canvas. The
outstanding gap is unchanged: every FrameIn take of their own that measures is a
vertical one, and the horizontal ones are still filmed front-on.

### 2026-12-02 — the remaining headings, same register

The rest of the result screen and one History heading followed the checks:

| was | now |
|---|---|
| What went wrong, and when | Warnings during the take |
| Look at the two ends yourself | The two end frames |
| The knee through the recording | Knee angle through the take |
| Has it actually changed? | Change since the previous take |
| Straightest the knee got — N° | Straightest — N° |

The note under the end frames lost "Your eyes can" for "Looking at the picture
can". Same claim: none of the five checks can detect a hip marker in the wrong
place, and the picture can. Service worker cache is at v12.

### 2026-12-02 — the deck revised for resubmission

The deck is a Slides artifact, not a file on this server; an earlier search for a .pptx
came back empty and was wrongly read as "the deck is elsewhere". Revised in place, 20
slides to 23:

- **slide 5 rewritten** — re-projection in five steps, replacing "eighteen simulated
  viewpoints". Answers "is this Unity?".
- **slide 11 rewritten** — what re-projection cannot show, replacing the black
  "the camera was simulated" divider.
- **slide 13 new** — why the test set includes a front view: it is the recording the
  app has to refuse. Answers "why film from the front at all?".
- **slides 18 and 19 new** — the app while filming (F1) and its result screen (F2).
  Five image slots, left empty: the screenshots have to come from the laptop.
- **slide 23** — "buildable today" became "works today"; comparing the app's angle with
  a goniometer is now the first item under Next.
- **wording pass on fifteen other slides** — give-or-take, the bar, wobble, gloom, buys,
  big bend, "not X but Y" sentences.

Not done: no browser on this server, so the new layouts were checked by arithmetic and
by rendering their drawings, not by looking at the finished slides. SCRIPT.md was not
touched; its slide numbers are now three behind from slide 13 on.


## 2026-12-02 — App screens captured on the server; the close-up takes are not stable

The app was run on this server in a headless Chromium (Playwright), on VP9 copies of the
recordings, with the pose model on the CPU and playback slowed to a tenth so that every
frame is processed. `src/34_app_result_screens.py` is the script. At normal playback speed
the CPU model keeps only a few frames a second and the numbers below change, so slow
playback is part of the method, not a convenience.

What each recording gives when every frame is processed:

| recording | result |
|---|---|
| `app/sample/clip.mp4` (side-on, stepped back, upper body in shot) | 44°, 45°, 46° on three runs; 35°→80°; 8–9 repetitions; all five checks pass |
| FrameOut_RightVertical | 44°, 36°→80°, 7 repetitions, all checks pass |
| FrameOut_LeftVertical | 79°, 12°→91°, 13 repetitions; "joints in frame" is a warning |
| FrameIn_LeftHorizontal, FrameIn_RightHorizontal (front-on) | No angle — leg out of proportion (lower leg 2.27× the thigh) |
| FrameOut_LeftHorizontal, FrameOut_RightHorizontal | No angle — ankle outside the picture for most of the take |
| FrameIn_LeftVertical | **No angle (fewer than two repetitions)** here; 62° in the phone browser; 67° and 47° on two runs that dropped frames |
| FrameIn_RightVertical | **101°** here; 24° on a run that dropped frames |

So the earlier entry was wrong. The two FrameIn vertical takes pass all five checks and
still give a different number every time the frames are sampled differently. The drawn
hip, knee and ankle are often not on the exercising leg while the band reads "Framing is
good". This is the close-up failure already written down in `app/SCRIPT.md`: the app does
not catch it. The stepped-back takes give the same number on every run.

Changed in the app: the refusal that read "The leg in the picture is not the shape of a
leg" now reads "The thigh and lower leg are out of proportion on screen", its explanation
was rewritten without "shank" and "so that is not it", and the failed-check line no longer
says the hip marker is misplaced (in a front view the hip is found correctly; the thigh is
foreshortened). Cache is `telerom-v13`.

Changed in the deck (Version 59): slides 18 and 19 now carry seven real captures, kept in
`docs/figures/app-screens/`. Slide 19 shows the stepped-back side take (45°) beside the
front-on refusal. Slide 23 no longer says the app "measures my side-on video and refuses
the others"; it says front-on videos are refused and side-on is measured, and lists
refusing close-up videos under Next. No capture shows a face.

Known and not fixed: the warning total on the result page ("The framing was wrong for
about N seconds") joins two spells of the same warning into one even when good frames lie
between them, so it can overstate. The sample clip reports about 12 seconds of a 13-second
take; whether this is the reason was not checked.


## 2026-12-02 — Close-up takes are now refused (sixth check: upper body in the picture)

Asked for after the entry above. In a close-up the upper body is cut off, and the tracker
still has to put a shoulder somewhere: it puts it beside the hip, inside the picture. So
the line from hip to shoulder, which is near upright on a person sitting in a chair, lies
almost flat. Measured on the landmarks the app itself saw (`src/35_app_landmark_dump.py`
writes them to `data/derived/pilot_t1_app_landmarks/`; `src/36_torso_tilt.py` reads them):

| | lean of hip→shoulder from upright, median |
|---|---|
| FrameIn_LeftVertical, FrameIn_RightVertical, framein_demo (close-ups) | 120°, 73°, 76° |
| every other recording | 10°–19° |

`TORSO_TILT = 60` in `app/index.html`, in the gap. It is used twice:

- **live** — a frame leaning past 60° shows the amber "Step back — your upper body has to
  be in shot." instead of "Framing is good";
- **for the take** — if the median lean of the measured frames is past 60°, no angle:
  "Your upper body was not in the picture." It is the first of six checks on the result
  page ("The upper body was in the picture").

All ten recordings re-run after the change, every frame processed:

| recording | before | after |
|---|---|---|
| FrameIn_LeftVertical | an angle (82° this run) | **No angle — upper body** |
| FrameIn_RightVertical | an angle (43° this run) | **No angle — upper body** |
| framein_demo.mp4 | 48° | **No angle — upper body** |
| FrameOut_LeftHorizontal | No angle — repetitions | No angle — upper body (the trace is on the chair and wall; still refused) |
| clip.mp4 | 45° | 44° |
| FrameOut_LeftVertical | 67° | 74° |
| FrameOut_RightVertical | 39° | 42° |
| the two front-on, FrameOut_RightHorizontal | No angle | No angle, same reasons |

What this does not show. The threshold was chosen by looking at these same ten
recordings, so this table is not a test of it: one person, one room, one chair, one
exercise. A person leaning far back, or lying down, would be refused for the wrong
reason. Testing on other people is now on the deck's "Next" list. Cache `telerom-v14`.

Deck Version 61: slide 18 has a fourth screen (the close-up warning), slide 19 shows the
six checks and both refusals (front-on and close-up), slide 23 moves close-ups to
"Settled" and adds "Test the close-up rule on other people".

## 2026-12-03 — The same clip does not always give the same answer

Found while capturing the History screen for the deck. The example clip, measured at 44–47°
on every run the day before, came back refused ("Your upper body was not in the picture").

The app measures a file by **playing** it and taking whatever frames the pose model has time
for. A slower or busier machine gets fewer frames. The example clip through the same headless
browser, the only difference being how fast it played:

| playback | frames measured | result |
|---|---|---|
| 0.1× (time for nearly every frame) | 368, 374 | 47°, 45° |
| 0.4× | 88, 137 | **refused**, 48° |
| 1× on CPU | 52, 57 | 42°, **31°** |

Two things go wrong with fewer frames. The ends of each repetition get skipped, so the range
shrinks (47° became 31°). And the rule that picks the exercised leg can pick the **far** leg:
the refused run chose the left leg by ankle travel, the left shoulder and hip are hidden behind
the body, and the upper-body check judged the tracker's guess at them (72° lean, against 14°
on the right). The refusal the day the History screen was first captured was the server under
load from other users.

So far the 44–47° quoted for this clip holds only when nearly every frame is measured. On a
slow phone the answer can change from one try to the next. Not yet fixed. The fix proposed:
step through an uploaded file frame by frame instead of playing it, and on the live camera
refuse a take when too few frames were measured for its length.

The History screen on slide 3 was captured with each take in a fresh browser at 0.08×, all
three takes giving their expected verdict at the first attempt.

Two wording faults on the History screen, fixed the same day: "45° on today 11:37" now reads
"From 45° (today 11:37)", and the closing sentence "this says the two takes differ by more
than the takes wobble" was shown even under the verdict that they do **not**. It is now shown
only when the change clears the spread. Cache `telerom-v15`.

## 2026-12-05 — A filmed video is read frame by frame; a take is five bends

Two reports from the author's own run of the app. `FrameIn_LeftVertical.MOV` came back
"Your upper body was cut off", and so did **the example clip**, whose end frames put the
hip dot on the trunk. The example clip is the one recording that has always measured.

**The example clip** was the 2026-12-03 problem, still open: the app *played* a file and
measured whatever frames the tracker had time for. On the author's machine it got few, the
leg picker chose the far leg, and the upper-body check judged that side's hidden shoulder.
Fixed in three parts:

- A file is now stopped on each frame in turn, 15 frames to each second of video, and every
  one goes to the tracker. A slow device takes longer and gives the same answer. Stopping on
  each frame also gives the file reader a **Pause** button.
- The trunk lean is taken from whichever side stands straighter, not from the measured leg.
  The far shoulder and hip are hidden in a side-on take.
- Only the first five bends are measured; the cut is the straightening after the fifth. Bends
  are counted on turning points in time order, a wobble within one bend counted once. The
  result says how many there were when there were more. The Guide now says one knee per video,
  five bends, then stop.

**`FrameIn_LeftVertical`** is refused, and is meant to be. It is framed from the hip down, so
the trunk is outside the picture, and the tracker has nothing to place the hip from: the lean
of its hip-to-shoulder line is 138° from upright. Reading every frame does not change that. It
is the close-up finding of 2026-12-02, and the reason the app asks for the upper body in shot.

All eight pilot recordings re-run in the headless browser, every frame read:

| recording | result |
|---|---|
| FrameOut_LeftVertical | 55°, first 5 of 9 bends (74° over the whole take before) |
| FrameOut_RightVertical (the example clip's source) | 41°, 5 bends |
| FrameIn_LeftVertical, FrameIn_RightVertical | No angle — upper body cut off |
| FrameIn_LeftHorizontal, FrameIn_RightHorizontal | No angle — leg pointing at the camera |
| FrameOut_LeftHorizontal | No angle — ankle out of the picture |
| FrameOut_RightHorizontal | No angle — upper body (front-on; refused before as well) |

The example card is now two: **left knee** and **right knee**, `sample/left_knee.mp4` and
`sample/right_knee.mp4`, cut from the original FrameOut_LeftVertical (first 10 s) and
FrameOut_RightVertical (first 13.5 s). Cut from the face-masked copies first, both were
refused: the grey box reaches the shoulders, the trunk lean came out 66° and 70°, and the
leg picker took the far leg in both. The head is outside the picture in these takes (the
author framed them that way), so there was no face to cover: the masking script placed its
box where the pose model *guessed* the head was, and in a take cut off at the neck that guess
lands on the shoulders. Checked by eye on the top of the frame, every two-thirds of a second,
in both example cuts: no face. They stay in `sample/` for now, which the public copy leaves
out. Cache `telerom-v18`.

Counting the five. A first rule counted bent peaks, and on the example take it put the fifth at
6 s of 12. What is counted now is the movement **away from rest** (seated, the knee rests bent,
so each repetition is a straightening and back), with turning points taken in time order and a
wobble inside one movement counted once; the threshold for a turning point went from a quarter
of the swing to 0.35 of it. The repetitions shown on the result are the same count, so "five
bends" never sits over "4 repetitions". Tuned on one person's takes.

Example cuts through the app: left knee 49°, right knee 41°, five movements each, the right leg
picked for the right knee and the left for the left. FrameOut_RightVertical in full: 41°, the
same as its example cut.

## 2026-12-05 (late) — Logo, opening screen, accounts

New mark, drawn from the author's sketch: a person on a chair straightening the knee, the arm
left out, the head out of frame, the swept range shaded green (`src/40_logo.py`, which also
writes the four app icons). The app opens on it while it checks for a server and a login.

Then sign-up. With the server: patient or clinician, name and password; the server keeps a
salted scrypt hash, and a token per login. A patient account owns its code and only it and a
clinician can read its records; a clinician account reads any code. A patient's History comes
back from the server on a new phone. Without a server the same screen keeps a name and role on
the phone. Tested in a headless browser against a throwaway database: sign-up, wrong password,
log out, log in (History refilled), reload (straight to Home), a clinician opening the patient's
records, a patient refused another code, and the no-server profile. Cache `telerom-v20`.

Then the email code, at the author's request: sign-up now asks for an email address, mails a
six-digit code, and makes the account only when the code comes back (ten minutes, five tries,
one new code a minute). Lehigh's mail server takes mail for @lehigh.edu without a login and
refuses to relay elsewhere, so other domains need a mail account in `server/mail.env`. With no
mail settings the code is printed on the server console; that is how it was tested here.

The first real account (a patient) opened with four measurements already in History: takes made
on that browser before signing up, which came along because sign-up kept the phone's old patient
code. Now a new account always gets a fresh code that no account and no earlier record uses, and
signing in empties the phone's History before filling it from the account. The four takes stay
on the server under the old code. Password field gained a show / hide eye. Cache `telerom-v22`.

## 2026-12-06 — The patient calls the clinician

Prof Chuah's point: does the video call connect when the app opens, or only once the patient
calls the clinician? The second, and the app now works that way.

- No role picker on the call screen: the account already says patient or clinician.
- Each clinician account has a clinic code. A patient types it once and is linked.
- A clinician who opens the call screen is waiting (one WebSocket, no camera, no video), and
  sees their clinic code and their linked patients with each one's latest angle.
- The patient turns on the camera, sees the framing checks, and presses *Call Dr ...*. Only
  then does the server open a room and ring that one clinician, who answers or declines; the
  patient can cancel. If the clinician's screen is not open, the call rings until it is.
- After *Answer* the two phones set up the video between themselves, as before; the server
  carries joint positions and verdicts and saves the call as a record.
- No call code is typed any more, and the server no longer opens a call room without a patient
  login. Before, anyone could open a room and file a call under any patient code.

Tested headless with two browsers and a fake camera against a throwaway database: wrong clinic
code refused, link, Call refused before the camera is on, ring, decline, cancel, answer, video
connected, the patient's frames reaching the clinician (no person in the fake picture, so the
angle was correctly withheld), and the call saved on hang-up as "not measurable". The no-server
copy still opens by role and connects by pasted codes. Cache `telerom-v23`.

## 2026-12-06 — The clinician's side

Built from the plan agreed with the author: the clinician app is "my patients", the other end
of the call (F3) and History (F4), with no new feature.

- A clinician account's Home is *Your patients*: an **Available for calls** switch, each linked
  patient with their latest angle and one F4 line (the change since the take before, and
  whether it is more than the takes' own spread), newest activity first, and the clinic code.
  No History tab for a clinician.
- The switch is what makes a clinician reachable: on, one WebSocket (no camera, no video); off,
  nothing connected, and the patient's call screen says "Not available right now". It starts
  off each time the app opens. A ring now shows over whatever screen is open, not only the
  call screen; during a call a second ring waits with *Answer* disabled.
- A patient page: *Ask for a call*, the change box (the same function as the patient's History
  now uses), the measured takes drawn over time, and every record with the leg replayed from
  its joint positions.
- *Ask for a call* never connects anything. It shows "Dr ... asked you to call" on the
  patient's Home and call screen until the patient calls (the server clears it) or dismisses it.
- When a call ends the clinician lands on that patient's page, where the call is the newest
  record; before, the page reloaded to Home.
- A clinician now reads only the records of patients linked to them (before: any code), and
  the "look up by code" screen is gone.

Tested headless with two browsers against a throwaway database seeded with five takes over
three weeks: another clinician refused a patient's records; the clinician lands on *Your
patients* with the change line; switch off/on seen on the patient's side; patient page with
change box, trend and records; request shown, dismissed, sent again, answered by *Call now*;
the ring over the Guide screen; the call connected; after hang-up the clinician on the patient
page with one more record and still available; switched off, the patient sees "Not available".
The no-server copy still opens by role. Cache `telerom-v24`.

## 2026-12-06 — Full screen capture; stale call request fixed
Every screen of the app was captured headless on a throwaway server (saved in `screens-2026-12-06/`, private).
That run found one bug: after a call, the clinician's patient page still said "Asked … until they call",
because it painted from the patient list loaded before the call. `openPatient` now asks the server again.
Checked by re-running the call: the note is gone and the button reads "Ask for a call". Cache `telerom-v25`.
History is now merged from the server every time the app opens, not only at sign-in. Before, a phone already
logged in never received takes saved elsewhere (another phone, or a call kept by the server). Cache `telerom-v26`.
The F1/F2/F4 deck pictures were re-shot on this version with the same clips as before; the clip with a
joint leaving the frame now reads "Your hip is out of the picture" (it used to be the ankle).

## 2026-12-06 · phone tilt added to the Stage 1 simulation (src/41_phone_tilt.py)
- UI-PRMD knees, same method as 13 plus camera pitch -30..+30 (step 10), pure rotation about the camera centre, camera at floor height as in 13.
- Output: results_full/phone_tilt.csv.
- Side-on (best view), median knee ROM error: about 2.4 deg at pitch -10..+30, 4.3 at -20, 7.7 at -30 (large bends, true ROM >= 60). At -30 the body reaches the edge of a portrait frame, where perspective stretch is largest.
- Undoing the tilt with the known pitch brings every pitch back to the pitch-0 error; a 2 deg sensor error adds about 0.3 deg.
- Turning around the person (azimuth) is unchanged by the correction and stays the dominant error: 10 deg off side-on already gives about 12 deg on large bends.
- Not tested: a phone that is also raised or lowered (translation), real phone sensor noise.

## 2026-12-06 · app v27: result card, call range, weekly History
- Result card (F2): lists the far end of each repetition ("Straightest in each repetition: 40°, 43°, …" for a seated extension, "Most bent …" when resting straight), one value per counted repetition, then how much they vary (a standard deviation, so "about"; the old "disagree by up to" was wrong). The "a week of recovery moves a knee 5–15°" sentences are gone everywhere (Prof Chuah said they can go).
- Call (F3): "Range this call 76°" is now "Bend range so far 34–110°", on both patient and clinician screens.
- History (F4): takes are grouped into weeks from the first measured take; each week is its middle take (median). A change is "not simply the variation" when it is larger than 2·sqrt(s1²/n1 + s2²/n2), s = take-to-take spread within the week (a one-take week uses that take's repetition spread). New "Week by week" chart on the patient's History; the clinician's chart is the same function.
- Server: /api/my-patients now sends up to 500 measured takes per patient (was 2) so the clinician list can run the weekly check. A running server must be restarted to pick this up.
- ?example=history fills History with four labelled, made-up weeks for screenshots; nothing is saved or sent.
- Checked headless on the test server (8768): example and real History, clinician list and patient page, both sample clips' result cards, and the call boxes. Not checked in a live call.
- Backups: app/index.html.bak-preweekly, server/server.py.bak-preweekly. sw.js cache telerom-v27.
- Re-shot for slide 4 on v27 (test server 8768, headless): screens-2026-12-06/v27/ — f2_result_card (app sample clip, 5 repetitions), f3_call_clinician (live call, "Bend range so far 21–90°", Measurable yes), f4_week_change, f4_week_chart, f4_example_with_label (History in ?example=history, label included). Checked by eye: no faces. Not yet put into either deck.

## 2026-12-06 — v27 pictures into both decks
- Deck "3" (V170) and deck "mine" (v12): features, paths, appresult, history now use the v27 captures (screens-2026-12-06/v27).
- History slide rebuilt around the weekly view: week-to-week change card + week-by-week chart, both labelled as example data. The old take-list picture was dropped from this slide (the record list still appears on the paths slide).
- Not re-captured: the six-checks list on appresult (says "It swung 42°" from the older clip run) and the record list on paths.

## 2026-12-06 — app v28: History by week
- History: the flat take list became one card per week, newest on top; tapping a card opens that week's takes (refused ones included). The newest week opens by itself.
- Week by week chart: a Last 4 weeks / Last 8 weeks / All choice (shown only when there are more than 4 weeks); it also limits the week cards. The change card still compares the last two weeks.
- Weeks now count from the first take of any kind, using calendar days (a week across a clock change no longer overlaps the next).
- Example mode: eight made-up weeks and one refused take. Chart labels shorten to numbers past five weeks.
- Clinician's patient page unchanged (same chart, no period choice yet).
- Decks 3 (V174) and mine (v16): slide 4 F4 picture and the History slide rebuilt from cap28 shots.

## 2026-12-06 — decks: features + structure merged, server slide
- Decks 3 (V179, 17 slides) and mine (v21, 19 slides): the features slide and the arch slide are one slide 4 (sign-up and Step 1 screens, the five-step stack, No angle, the four feature pictures with step numbers 3/4/5 on F1/F2/F4). New slide 5: patient, server and clinician ("Numbers go through the server. Video goes phone to phone."). Contents slide numbers updated.
- Decided with the user: keep the call as it is (numbers through the server, video and voice phone to phone), not coordinates only.

## 2026-12-06 — app v29: the call no longer waits for the video
- Found: the patient only started sending numbers once the phone-to-phone video had connected, so if the video could not cross the two networks (no relay server), the whole call failed even though the numbers go through the server.
- Now the call is on as soon as the clinician answers: joint positions, angle and verdict go through the server from then on. The video connects alongside; if it has not connected after 15 s (or drops), the clinician sees "No video: …" under the picture and the patient sees that the call goes on. The joints are still drawn on the clinician's screen with no picture under them.
- Checked headless on the test server (8768) with the direct link forced to fail, and with it working: numbers arrive within a second either way, status stays "connected", no page errors, the call is saved as one server record.
- Not checked on real phones on two different networks. Not fixed: across strict networks the video itself still fails (that needs a relay server).
- Backup: app/index.html.bak-novideo. sw.js cache telerom-v29.

## 2026-12-06 · Decks: diagrams rebuilt as editable shapes
- Asked for: every word editable in the downloaded PowerPoint; nothing saved as a picture except the app screenshots.
- Replaced every drawing (svg) with plain shapes the PowerPoint export keeps editable: arrows as thin rectangles plus a two-stroke head, dots as ellipses, dashed lines as dashed lines or short strokes, the server icon as three small boxes.
- Slides changed: purpose, arch, server, paths, sidefront, onerule (both decks); method and tilt (mine only). Number badges on arch and the server bullets no longer use tricks the export drops (inline badges, hanging indent).
- Look kept the same; one visible change: the grey camera-view cones are outlined instead of filled (no triangle shape exists).
- Left as a picture: the teleROM logo on the cover. Deck 3 is V181, mine is v23. The real PowerPoint export was not checked from the server.

## 2026-12-07 — app v30: no Change button during a call; deck wording pass
- App: the patient's "Change" (switch clinician) button is hidden while a call is ringing or connected, and comes back when it ends. It never worked mid-call, but it showed. sw.js cache telerom-v30. Backup of v29 index.html in the session scratchpad.
- Checked headless on a throwaway server: Change shown before the call, hidden in every frame of the call, back after hang-up.
- Deck (both): slide 6 now shows the whole Home screens down to the bottom menu; slides 7, 13, 14, 15 rewritten in plainer English; slide 15 uses the new v30 call capture.

## 2026-12-07 — app v31: the patient names the knee (feedback #1)
- Why: the roommate pointed out that after knee surgery only one knee is followed, so the app must track that leg's hip, knee and ankle, especially when the legs overlap. Until v30 the app chose the leg itself (live: the leg nearer a believable shape; result: the knee that moved more, else the ankle that travelled further).
- Now: the measure screen asks "Which knee are you measuring? Left knee / Right knee" before Film it now / Use a video I filmed can be pressed. The answer is kept on the phone (`telerom.knee`), forgotten on log in/out. The note under it says to sit side-on with that leg nearer the phone. The call screen shows the same choice above the patient's picture. The example clips use their own knee.
- The live check and the result use only that leg. The old vote is kept as a cross-check: if the other ankle travelled more than 1.5 times as far, the result says "Check which knee you chose" (a warning, never a refusal).
- Checked first: MediaPipe's left/right labels follow the person's own legs. On every pilot take the leg in the file name had the larger ankle travel (except FrameIn_LeftVertical, where tracking breaks down).
- Headless test, same clips on v30 and v31 (throwaway servers, `scratchpad/fixA/`):
  - FrameOut_LeftVertical: v30 measured the RIGHT leg; v31 measures the left. The range came out almost the same (55° vs 54°), by chance.
  - FrameOut_RightVertical, FrameIn_RightVertical, both example clips: same leg and same result as before.
  - FrameIn_LeftVertical and FrameIn_LeftHorizontal: still no angle, as before.
  - Wrong knee chosen on purpose (two clips): the warning appeared both times.
  - No page errors.
- Not fixed by this: a leg that is behind the other is still tracked badly. The example right-knee clip was filmed with the right leg away from the camera. The instruction only helps new recordings. The live "good position" on the cut-off close-up (FrameIn_LeftVertical) is also unchanged.
- sw.js cache telerom-v31. Backup of v30 index.html in the session scratchpad (`index_v30_preA.html`).

## 2026-12-07 — app v32: Back on the result screen, and the phone's Back stays in the app
- Asked for by the user. The result screen had only "Start over" at the bottom of a long page. It now also has "← Back" at the top, like every other screen; both go to the measure screen.
- Found while answering: screens are swapped inside one page and no browser history was kept. So the phone's own Back (gesture, key or browser arrow) left the app entirely, from a result or from a call.
- Now Back does what the on-screen Back of that screen does. Measure screen, History, Guide and the call screen go Home. Filming or reading a video goes to the measure screen. A result goes to the measure screen. During a call it asks "End the call?" first. On Home it leaves the app as before.
- Nothing is lost: a take is saved to History the moment its result appears, so going Back from a result keeps it (checked: 10 takes before, 11 after, and the new one listed in History). Going Back while filming or reading stops that take, as the on-screen Back always did.
- Checked headless on a throwaway server: every case above except the call confirmation (not tested in a live call). No page errors.
- sw.js cache telerom-v32. Backup of v31 index.html in the session scratchpad (`index_v31_preback.html`).

## 2026-12-07 — app v33: the 7th check, side-on or facing the camera (from E3)
- Why: E3 (src/43) ran the app's own checks on REHAB24-6 with MediaPipe. They let two in three front views through, and those were measured far off (about 40° on a typical clip) while looking normal. Half-profile views got through almost all. Of the clips more than 5° off, few were refused.
- Found while looking: the gap between the two hips, as a share of a thigh, separates the views. From the side one hip hides behind the other (lab: under about a sixth of a thigh; home videos: under a quarter). From the front they sit apart (over half, in both). Half-profile sits between.
- Now: if the hips are more than 0.30 of a thigh apart, the live check says "Please turn sideways to the camera" and the result refuses with "You were facing the camera, not side-on". The result screen has a 7th row, "You were side-on to the camera".
- E3 with the new check: front views all refused, half-profile mostly refused (the ones left are the most side-on), side views unchanged. Before, most angles the app gave were more than 5° off; now most are within 5°.
- Not proven: the cut-off was set on the same lab clips. Side squats with both legs in one place are still refused by the legs check (good clips, as with R-CNN).
- Home videos on v33 (headless, `scratchpad/fixA/results33.jsonl`): the two well-framed side clips and both example clips measured as before (42°, 54°, 44°, 47°). Front clips refused, by the earlier checks. While filming side-on, "turn sideways" flickers up in about 1 in 10 to 1 in 5 frames; the result is not affected.
- Problem found: FrameIn_RightVertical (side-on close-up, hip cut off) was refused as "facing the camera". Fixed in v34.
- sw.js cache telerom-v33. Backup of v32 index.html in the session scratchpad (`index_v32_prefacing.html`).

## 2026-12-07 — app v34: a guessed hip is not "facing the camera"
- Found on v33: FrameIn_RightVertical, a side-on close-up with the upper body cut off, was refused as "You were facing the camera". The refusal was right (v30–v32 had given 81° over two repetitions with the hip a guess), the reason was not: it told a person sitting sideways to turn sideways.
- Why: with the upper body cut off, the tracker guesses both hips and the guesses can sit apart. The upper-body check is judged only on the stretch of the take kept for measuring, and on this clip that stretch was short and had the shoulder guessed upright. Over the whole recording the upper body was cut off in most frames (python mirror: 87%).
- Now: if the hips are far apart but the upper body was cut off in at least half of all frames, the app refuses with "Your upper body was cut off" and the step-back advice. The side-on row shows "Not judged", because the hip gap says nothing when the hips are guesses.
- Checked: FrameIn_RightVertical now refused as upper body cut off. FrameIn_LeftHorizontal (front) still refused as leg pointing at the camera. src/43 on REHAB24-6 with the same rule: no lab clip affected, E3 numbers unchanged.
- Also found: the old example clip (`sample/clip.mp4`) is a right-knee take. Chosen as the left knee it gives 31° with the "Check which knee you chose" warning, as it should. Deck captures now use the right knee for it and for the call's camera, which is from the same session.
- sw.js cache telerom-v34. Backup of v33 index.html in the session scratchpad (`index_v33_precut.html`).
