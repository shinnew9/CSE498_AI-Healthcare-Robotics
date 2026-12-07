# Feedback on teleROM, for the final report

At least three are required. Record each one when it arrives, in the giver's own words
where possible, with what was changed because of it.

## 1. Ankit (roommate), 2026-12-07

- The idea is good, but the system needs improvement.
- He asked in detail how the app measures its error.
- An error range of 5° to 15° is too large to be useful; think about how to make it smaller.
- The angle on self-filmed home videos has no ground truth, so nobody can tell it is right
  without measuring with a goniometer.
- On some videos the app cannot even find the hip, knee and ankle.

What it led to (2026-12-07):
- The report now defines the error exactly (|video range - motion-capture range|) and says why 5° is the bar.
- MediaPipe, the app's own model, run on REHAB24-6 against motion capture for the first
  time (src/42). Until now only the comparison model had been tested there.
- Every home video checked for frames where the hip, knee or ankle is missed.
- The roommate also said: after knee surgery only one knee matters, so the app must follow that
  leg's hip, knee and ankle, especially when the legs overlap. App v31: the patient now picks
  left or right knee first. The app measures only that leg, tells the patient to sit with it
  nearer the phone, and warns if the other leg moved more. On one pilot take the old app had
  measured the wrong leg.

## 2. Chaeyoung (friend), 2026-12-07

- Whether someone holds the phone or the patient films alone, the phone can end up tilted.
  How does the app correct for that?
- Home should tell a first-time user more clearly what to do.
- A patient with a painful knee cannot keep getting up to check the camera, so the app should
  speak its guidance ("move the camera back", "your position looks good", "recording in three
  seconds") and start recording after a countdown.
- When a video is refused, do not say "measurement failed" or "invalid recording": the patient may
  think they did the exercise wrong. Say what to fix instead.
- (Passed on through a ChatGPT summary that made up a name and scores; only her points are kept.)

What it led to (2026-12-07):
- Nothing in the app yet. src/41 (phone tilt, lab data, done 2026-12-06, before this feedback)
  already answers part of it: a phone turned within its own screen leaves the knee angle
  unchanged; a phone tilted up or down adds little error unless the tilt is large, and
  undoing it with the phone's own tilt sensor works in the simulation; a phone that does not
  see the leg from the side cannot be corrected by any sensor, so the app refuses it instead.
- Refusals already give no number and name the cause and fix; the technical-error text "The
  measurement failed" is still in the app (index.html, the fail() calls).
- Spoken guidance, a countdown, a first-use guide on Home and reading the tilt sensor are not
  in the app; listed as next steps (report, Limitations, F1).
- The tilt test itself is now in the report, Testing, "Extra check: the phone tilted up or down".

## 3. Sanghyun (friend; software developer and coding instructor in Korea), 2026-12-07

(Passed on through a ChatGPT summary that renamed him and added mock-up screens with made-up
names and numbers; only his points are kept. He read the GitHub repository.)

- Most projects show how often the AI is right; this one decides when the AI should not trust
  its own answer. That is an important research question in medical AI.
- Passing every check does not mean the angle is accurate. The project's own notes
  (app/README.md, "Resolution matters more than expected") show the same 14-second clip at
  720 px instead of 1080 px losing about 19° of range while passing every check. Dig into this.
- Keep three things apart: capture validity (the checks pass), repeatability (repeated takes
  agree), clinical accuracy (matches the true angle). Do not claim the third without a goniometer.
- F3 is more than a video call. Show the clinician the repetition count, each repetition's most
  and least bent angle, when a video was refused and whether the joints are tracked, and keep a
  session record. He suggested adding this to the call.
- F4 may become the most-used feature. Let people compare self-measured takes with call takes,
  and keep left and right knees apart.

What it led to (2026-12-07):
- Nothing in the app yet. The app and report already separate the first two and never claim the
  third ("Measurable", the spread, "not checked against a goniometer").
- Report, Limitations: resolution test and refusing small video (F2); repetition count and
  per-repetition angles in the call (F3); History filters and left/right (F4).
