# Feedback on teleROM, for the final report

At least three are required. Record each one when it arrives, in the giver's own words
where possible, with what was changed because of it.

## 1. Roommate, 2026-12-07

- The idea is good, but the system needs improvement.
- An error range of 5° to 15° is too large to be useful.
- The angle on self-filmed home videos has no ground truth, so nobody can tell it is right
  without measuring with a goniometer.
- On some videos the app cannot even find the hip, knee and ankle.

What it led to (2026-12-07):
- MediaPipe, the app's own model, run on REHAB24-6 against motion capture for the first
  time (src/42). Until now only the comparison model had been tested there.
- Every home video checked for frames where the hip, knee or ankle is missed.
- The roommate also said: after knee surgery only one knee matters, so the app must follow that
  leg's hip, knee and ankle, especially when the legs overlap. App v31: the patient now picks
  left or right knee first. The app measures only that leg, tells the patient to sit with it
  nearer the phone, and warns if the other leg moved more. On one pilot take the old app had
  measured the wrong leg.
