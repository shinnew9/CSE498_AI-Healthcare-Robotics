# The app

One static page. Film one leg from the side; it says whether the recording can be
measured, and only then gives an angle.

It is the capture-validity layer from `docs/PROPOSAL.md` §1, made usable:

> ✅ A measuring instrument that reports its own validity
> ✅ Capture guidance — *"Your knee is cut off; step back and film from your left"*

Nothing leaves the device. The pose model runs in the browser.

## The screens

It opens on **Home** (2026-12-05), built on the app's structure: two ways to be measured, and
one history they both feed. Both run on the same engine (MediaPipe, then F1, then F2), which the
Guide explains; Home does not draw it. Three tabs -- Home, Guide,
History. *Measure* and *Call* used to be tabs; they are now the two cards on Home, so the first
screen says what the app is for instead of opening on a sub-step.

| screen | what it is |
|---|---|
| **Opening** | the teleROM mark (a person on a chair straightening the knee, `src/40_logo.py`) while the app checks for a server and a stored login |
| **Sign up / Log in** | before the app, with no tab bar. With the server: *Patient* or *Clinician*, a name and a password (at least 6 characters). Without one: a role and a name, kept on this phone |
| **Home** | the two ways in, *Measure my knee* (on your own) and *Clinician call* (F3), and a *History* card (F4) with the latest entry. No feature numbers on screen; they are the deck's labels |
| **Self-measure** | the one question left: camera, a file you filmed, or the example clip |
| **Clinician call (F3)** | opens on the account's own side; there is no role to pick. A patient sees *Your clinician* (linked once by a clinic code) and, after turning on the camera, *Call Dr ...*. For a clinician it is only the call itself, reached by answering. When the patient ends the call, the call's range is saved to History |
| **Your patients** (clinician) | a clinician account's Home, in place of the patient's: an *Available for calls* switch, every linked patient with their latest angle and the F4 line (changed by more than the spread, or not), and the clinic code to give out. No *History* tab: a clinician has none of their own |
| **Patient** (clinician) | one patient: *Ask for a call*, the change since the take before (the same F4 check as the patient's History), the measured takes over time, and every record, each replayable from its joint positions |
| **History (F4)** | every take and every call kept on this device, each marked *On your own* or *With clinician*, grouped into weeks, each week summed up by its middle take, a week-by-week chart with a *Last 4 weeks / Last 8 weeks / All* choice, one card per week (newest on top, tap to open its takes, refused ones included), and whether the change from one week to the next is more than the takes vary. Week 1 starts on the day of the first take. `?example=history` fills it with eight labelled made-up weeks |
| **Guide** | the warnings, what this is and is not, how to film it |

**History is the one that was missing.** The result screen ends by telling you to treat the angle
as a figure to watch over weeks, and it was saying that inside an app with no store of any kind:
every take was measured and thrown away. Takes the app refused are kept alongside the measured
ones, because a history that drops them flatters the app, and the pattern in the refusals is the
useful half for a clinician. It is `localStorage`, so it is this browser on this device and
nowhere else -- not the clinician's screen, not a server.

The change it reports compares two weeks, each summed up by its middle take (the median), and is
judged against how much the takes *within a week* vary: the change must be larger than
2·sqrt(s1²/n1 + s2²/n2), so more takes a week make smaller changes visible. A week with one take
falls back on that take's spread between repetitions. This is the app's own variation, not a
validated error bar, and the wording never claims it is: a change that clears it is "not simply
the variation", never "a real improvement". `?example=history` shows History filled with four
labelled, made-up weeks, for screenshots; nothing is saved or sent.

A result never asserts a check it did not reach. When a take is refused early -- too short, or
nobody in shot -- the checks that were never tested say *not checked* rather than passing or
failing from an unset field.

## Accounts

Since 2026-12-05 the server has accounts. Signing up takes a name, an email address and a
password; the server mails a six-digit code, and the account is made only when the code is typed
back (ten minutes, five tries, a new code at most once a minute). After that you log in with the
name or the email and the password. Mail settings are in `server/mail.env`, which stays private;
with none, the code is printed on the server's console instead. `mail.lehigh.edu` takes codes for
@lehigh.edu addresses without a login; other domains need a mail account set there.

A **patient** account owns one patient code, and the
takes and calls filed under it. A new account always gets a fresh code and an empty History:
what the phone measured before signing up stays with the phone's old code, and logging in
replaces the phone's History with the account's own records. A **clinician** account can read any patient's
records of the patients linked to them; a patient can read and add to their own only. The password is stored as
a salted scrypt hash, and each login is a random token the app sends as
`Authorization: Bearer ...`. Logging out removes this phone's copy of History; logging in again,
on any phone, fills it back from the server.

**Calls.** Opening the app connects nothing. Each clinician account has a *clinic code*; a
patient types it once, on the call screen, and is linked to that clinician. A clinician who turns
on *Available for calls* holds one WebSocket to the server, no camera, no video; the switch starts
off each time the app opens, and a ring appears over whatever screen is open. When the patient
turns on the camera, checks the framing, and presses *Call*, the server opens a room and rings
only the linked clinician, who answers or declines (the patient can also cancel). Only after
*Answer* do the two phones set up the video between themselves; the server then carries the
joint positions and verdicts and keeps the call as a record. If the clinician is not available,
the call keeps ringing until they are, or until the patient cancels. A clinician cannot start a
call, only *Ask for a call*: the request shows on the patient's Home and call screen until the
patient calls or dismisses it. After a call the clinician lands on that patient's page, with the
call among the records. Nobody types a call code
any more, and a call cannot be opened without a patient account.

Prototype limits: no password reset, no limit on login attempts (only on code tries), and the server is meant to
run on the lab machine, not on the open internet.

## Run it

Needs a web server, because the camera only works in a secure context and ES modules
do not load from `file://`. `localhost` counts as secure, so this is enough on a laptop:

```bash
rom/bin/python server/server.py
```

That is the middle server (`server/server.py`, port 8000): it serves this page, keeps the
records, and connects calls. Then open `http://localhost:8000`. Served by a plain file server
instead (`cd app && python3 -m http.server 8000`, or GitHub Pages), the app runs without it:
History stays on the device and a call is connected by pasting codes.

On a phone it needs real https. GitHub Pages serves this folder as-is with no build step.
Without https the camera fails and the app says so; **Use a video I filmed** still works
everywhere, including from `localhost`.

## It installs as an app

`manifest.webmanifest` and `sw.js` make it a PWA. Chrome and Edge offer **Install** in the
address bar; Safari offers **Add to Home Screen**. Installed, it opens in its own window with
no address bar, and the worker keeps the shell and the 9 MB model, so it opens again with the
network off. The layout is an app shell -- a bar, one scrolling region, three tabs (Home, Guide, History) -- and it
holds itself to phone width on a wide screen, so a screenshot taken on a laptop is a
screenshot of the same app. `SCREENSHOTS.md` is the runbook for capturing those for a deck.

The worker is network-first for the page and cache-first for everything else, so an edit to
`index.html` shows up on reload while the model is never fetched twice.

`DEMO.md` has the runbook for presenting it and the steps for publishing it.

## It needs no network

`vendor/` holds the pose library, the WASM and the 9 MB model. The page loads them from
there if they are present and from the CDN if they are not, so a checkout with `vendor/`
works with the cable pulled out. Nothing is uploaded in either case — the video never
leaves the device.

`sample/left_knee.mp4` and `sample/right_knee.mp4` are optional. Each is a pilot take
(FrameOut_LeftVertical, FrameOut_RightVertical) cut to its first five bends, from the
original recordings. The head is outside the picture in these takes; the face-masked copies
put their box where the head was guessed to be, which covers the shoulders, and the tracker
then refuses both. When a file is there the page offers **Example: left knee** or
**Example: right knee**; when it is not, that button never appears. The folder is left out
of the public copy, because it is footage of a person and a public repo publishes it
permanently.

A video you pick is read frame by frame, 15 frames to each second of video, and can be
paused. Only the first five bends are measured; the result says so when there were more.

## What it checks

Live, while you film **and while you record**, and while a clip you already filmed plays
through — one instruction at a time, because a person can only act on one. The warning is a
coloured band across the top of the picture, with a chip per joint (hip, knee, ankle, toe)
marking in / on-the-edge / out, and every warning is logged with a timestamp and shown again
on the result screen:

| | |
|---|---|
| no pose at all | *No one in shot.* |
| hip→shoulder line leaning more than 60° from upright | *Step back — your upper body has to be in shot.* |
| hip, knee or ankle over the edge | *Your ankle is out of shot.* |
| lower leg / thigh outside 0.55–1.75 | *Step back* (torso cut off) or *turn side-on* (leg pointing at the lens) |
| ankles on top of each other | *Your two legs are on top of each other.* |
| any joint within 3% of an edge | *You are right on the edge of the frame.* |

Record unlocks only after the framing has held good for a second, so you cannot start a
take the app already knows it cannot measure.

After filming — the measurement, then six checks, then the two end frames with the
skeleton drawn on them.

## Where the numbers come from

Every threshold is carried over from the python, so the app and the report cannot drift:

| | | |
|---|---|---|
| `MARGIN_PX` 20, `TIGHT_FRAC` 0.03 | frame edges | `src/28_framing_check.py` |
| `MERGE_FRAC` 0.30 | ankles closer than this share of a thigh = one leg tracked | `src/29_pilot_t1_report.py` |
| `PLAUSIBLE` 0.55–1.75 | shank/thigh in the image, for a real leg | `src/29` |
| `MIN_ARC` 15° | below this the knee did not do a repetition | `src/28` |
| `TORSO_TILT` 60° | hip→shoulder line further than this from upright = upper body not in shot | `src/36_torso_tilt.py` |
| median filter 5, prominence `max(8, 0.25·arc)` | repetition finding | `src/29` |

Three places where the app deliberately departs from `src/29`, each for a reason the
project established:

1. **No confidence gate.** MediaPipe scored the knee 0.05 and the ankle 0.12 on
   self-filmed video while the positions were right. Gating on that throws away good
   measurements and keeps bad ones, so the checks here are geometric only.
2. **`MOVER` (1.2 thigh-lengths of ankle travel) is not a gate.** It picks which leg
   moved, which is what `src/29` uses it for. As a measurability gate it implies an arc
   of about 74°, which would reject the entire clinically interesting range. The arc is
   gated directly instead.
3. **Legs-told-apart is judged at the 95th percentile, not the mean.** In a seated
   extension both ankles genuinely meet under the chair at the bent end of every
   repetition. A mean condemns the exercise for doing what it is meant to do.
Those three are departures. A fourth change was made in both places at once, so the app
and `src/29` still agree:

4. **The exercised leg is picked by knee angle where that is trustworthy, and by ankle
   travel where it is not.** `src/28` defines the worked leg as the one whose knee angle
   moves; `src/29` used how far the ankle travels. Ankle travel is confounded by the body
   shifting on the chair and by the planted foot sliding, and against the clip filenames
   it is right on two of five side-view takes where the knee-angle rule is right on four.
   But the knee angle hinges on the hip, which is the broken part on the YOLO and R-CNN
   runs: there both legs produce a similar meaningless arc and a degree or two flips the
   choice. So the arc decides only when the winning limb is leg-shaped and its arc is at
   least a quarter larger than the other leg's; otherwise ankle travel, which uses no hip
   at all, decides. `src/29` was changed to match on 2026-11-30 and one stored result
   moved — see the session log.

## Is the port right

`verify_port.py` transcribes the JavaScript back into python and runs it over the
MediaPipe keypoints the deck's one successful measurement came from.

```bash
rom/bin/python app/verify_port.py
```

On `FrameOut_RightVertical` it gives **5 repetitions, 25.5° to 75.3°, arc 49.8°,
shank/thigh 1.04**, against the deck's 5 repetitions, 21.5° to 72.8°, arc 51.3°,
shank/thigh 1.02. Same leg, same repetition count, within a couple of degrees. The gap
is the confidence gate and the in-shot filter, both listed above.

## What it cannot do yet

**Close-ups are now caught; the general problem is not.** The deck's failures were close-up
takes with the upper body cut off. The length check could not see them, because a misplaced
hip still comes out a plausible length. What does give them away is the line from hip to
shoulder: with no upper body in the picture the tracker puts the shoulder beside the hip, so
that line lies nearly flat instead of upright. The sixth check refuses a take when it leans
more than 60° from upright. On the ten pilot recordings it refuses all three close-ups, and
no other recording switches between measured and refused.

That threshold was chosen by looking at the same ten recordings, so it is not yet tested:
one person, one room, one chair. Someone leaning far back, or lying down, would be refused
for the wrong reason. And a hip can be misplaced in other ways that this check will not see.

So the app still does the one thing that needs no threshold: it shows you the
straightest and the most bent frame with the tracked hip, knee and ankle drawn on them,
and tells you that if the hip dot is not on your hip, the number is wrong whatever the
checks said.

The one place the numbers do separate the clips is repetition-to-repetition spread —
26.2° at the bent end on `FrameIn_LeftVertical` against 7.4° on the clip that worked. The
app reports that spread next to the angle and says what it means, but does not gate on
it: four clips is not enough to set a threshold on, and setting one here would be exactly
the overfitting the deck argues against.

Nothing on this page has been checked against a goniometer. It reports that repetitions
agree with each other, never that the angle is the true angle.

## Resolution matters more than expected

Found while building the demo clip. The same fourteen seconds, through the same code,
twice:

| | leg | shank/thigh | in shot | range of motion |
|---|---|---|---|---|
| 1080 px wide (native) | right | 1.02 | 100% | **47.3°** |
| 720 px wide | right | 0.96 | 100% | **28.1°** |

Downscaling to 720 px costs nineteen degrees and passes every check while doing it. The
geometry still looks like a leg and the repetitions still look consistent; the arc is
simply wrong. Worth knowing before anyone compresses video to save bandwidth, and worth
a line in the write-up — it is the same failure mode as the misplaced hip, arriving by a
different route.

## A discrepancy, found here and fixed upstream

Building this app turned up a bug in the python it was ported from.
`results_full/pilot_t1_report_keypoints_mediapipe.json` was marking **all four**
side-view clips `measurable` and giving `FrameOut_RightVertical` an arc of 13.9° on the
**left** leg — nothing like the deck's 51.3° on the right. The cause was `src/29`'s
`CONF = 0.5`, a floor written for YOLO probabilities: applied to MediaPipe's
`visibility` it rejected the exercised leg outright and the analysis fell through to the
still one.

Fixed on 2026-11-30: the floor is per-estimator in `src/29` and `src/30`, MediaPipe's is
0, and `src/30` now picks the leg that moved and finds the seated window explicitly.
`data/raw/pilot_t1/session_log.md` has the full note, including the one figure on the
submitted deck that moves as a result (slide 16's "1 frame in 100" was the leg that did
not move; the exercised leg is 11 in 100).

This app never had the bug — it does not gate on confidence at all, for the reason above.
