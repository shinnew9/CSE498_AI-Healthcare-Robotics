# Demo and deployment

Two separate things. The demo should not depend on the deployment, and does not.

---

# 1. Demoing it on Wednesday

## The rule

**Run it off the laptop that is already plugged into the projector, from `localhost`.**
Not off the phone. A phone screen needs mirroring to be seen, mirroring needs the room's
network, and the room's network is the one thing you cannot test beforehand.

Everything the page needs is in `app/vendor/` — the pose library, the WASM, and the 9 MB
model. **The demo needs no internet at all.** Pull the ethernet out and it still works.

The one thing still fetched from outside is the two webfonts, and the page no longer
waits for them: the font stylesheet is loaded non-blocking, so a dead network or a
captive portal cannot hold up the first paint. Offline you get the same page in the
system typeface. Nothing about the measurement changes.

## First: the files are not on the laptop

They are on the lab server, reached over SSH. That machine has no webcam and
the laptop cannot serve a folder it does not have. **Copy `app/` to the laptop the night
before.** `teleROM-app-demo.tar.gz` in the repo root is the whole thing, 20 MB, model
and example clip included.

From the laptop:

```bash
scp <you>@<lab-server>:<project-folder>/teleROM-app-demo.tar.gz ~/Desktop/ && cd ~/Desktop && tar -xzf teleROM-app-demo.tar.gz
```

Or download it through VS Code: right-click the file in the explorer, Download.

## Commands

On the laptop, from inside the extracted `app/`:

```bash
cd ~/Desktop/app && python3 -m http.server 8000
```

Then open `http://localhost:8000` in Chrome. `localhost` counts as a secure context, so
the camera works there without https.

Run it from inside `app/`, not from the folder above it, or `./vendor/` and `./sample/`
will not resolve and the page will silently fall back to downloading from the CDN.

No python on the laptop? `npx serve -l 8000` does the same job, and needs the network
once to fetch itself — so do that the night before too, not in the room.

## If you must run it off the server instead

VS Code Remote-SSH forwards a port it sees listening, so running the command in a VS Code
terminal on the server does put the page on the laptop's `http://localhost:8000`, camera
and all — the browser is on the laptop, so it uses the laptop's webcam.

**It is the fallback, not the plan.** It needs the room's network to reach the server for
the whole demo, including the 19 MB of model and WASM on every page load, and that is
exactly the dependency the laptop copy exists to remove.

## The three minutes

**1. The camera, about thirty seconds.** This is the part people remember, and it does
not depend on the measurement being any good.

Click **Turn on camera**. Stand side-on to the laptop so your leg is in shot. Then walk
towards the camera until your upper body leaves the frame — the line turns amber and
says *Step back — your upper body has to be in shot*. Step back and it turns green:
*Framing is good*, and the Record button unlocks after a second.

Say while it happens: *the app will not let me start a recording it already knows it
cannot measure.*

**2. The clip.** Click **Use the example clip**. It plays through in fourteen seconds and
lands on the result screen. (You can talk over it — the progress line counts frames.)

**3. The result screen.** Three things to point at, in this order:

- the angle, and the line under it about how far the repetitions disagree
- the six checks, especially *The leg is in proportion*
- **the two end frames with the skeleton drawn on them** — this is the point. Say: *every
  check above can pass on a wrong measurement. A hip marked halfway down the thigh still
  produces a believable angle. The only thing that has ever caught that is looking at the
  picture, so the app shows you the picture.*

## What will come up on screen

Measured here, on the exact file in `app/sample/`, through the same code the browser runs:

| | |
|---|---|
| leg | right |
| range of motion | about **47°** |
| from / to | about 35° straightest, 83° most bent |
| repetitions | 8 |
| repetitions disagree by | about 14° at the bent end |
| thigh / shank shape | 1.02 — a real leg |
| joints in shot | 100% |

Three of those are worth getting ahead of rather than being asked about:

- **47° here against 49.8° in the report.** The sample is the first fourteen seconds of
  the clip, re-encoded; the report used the whole thing. Same leg, same shape, two and a
  half degrees apart.
- **The 14° disagreement between repetitions.** The app says, in the hero, that a week of
  recovery moves a knee about 5–15°, so readings this spread out cannot show a week's
  progress yet. That is the app refusing to oversell itself, which is the thesis. Say it
  before anyone else does.
- **The two pictures say 33° and 107°, and the headline says 47°.** Someone will
  subtract. The pictures are the single most extreme frames of the take; the quoted range
  trims the outermost 5% at each end so one unlucky frame cannot set the number. The page
  now says this under the pictures. If asked: *the number is deliberately the robust
  range, and the pictures are deliberately the worst frames — you are meant to be able to
  check the tracking on the hardest frames, not the easy ones.*

## The night before

- **Copy `app/` onto the laptop and extract it.** Nothing else on this list works until
  that is done, and it is the step that needs a network you can trust.
- Run the whole thing once on the actual laptop, in the actual browser.
- **Screenshot the result screen and put it in the deck as a backup slide.** If the demo
  dies you still show the picture and keep talking. `results_full/demo_backup_slide.png`
  is already that slide, rendered from the same clip, model and measurement — use it if
  you cannot get a screenshot.
- Check the room: a projector at 1024×768 will show the page at phone width, which is
  fine — it stacks to one column — but look at it once so it is not a surprise.

## If something goes wrong

| | |
|---|---|
| camera refused | skip to **Use the example clip**; say the browser blocks cameras on insecure pages, which is correct of it |
| nothing happens on **Turn on camera** | another app has the webcam. Close Zoom / Teams. |
| the skeleton is drawn on the wrong leg | say so out loud and move on — it is the failure the talk is about, and pretending otherwise is worse |
| the page is blank | you are serving from the wrong directory. `cd app` first. |
| `python3: command not found` | `python` instead, or `npx serve -l 8000` |
| 404 on everything | the server is running one folder too high — it must be inside `app/` |

## If you must use the phone

You need the deployed URL (below) and mobile data, and the audience needs to see the
phone, which means screen mirroring. Treat this as a bonus after the laptop demo has
already worked, not as the demo.

---

# 2. Putting it on GitHub Pages

## Decide about the video first

`app/sample/clip.mp4` is fourteen seconds of you, **and your face is in it.**

An earlier version of this file said there was not. That was wrong, and wrong for a
careless reason: the check was a 24-frame contact sheet looked at by eye, out of 420
frames. The head comes down into shot when you lean forward at the bent end of a
repetition — precisely the moment a sparse sample skips. It is plainly visible in the
"most bent" frame the result screen itself displays.

Do not go quoting a percentage for this. The session log already records that the face
detector in `src/32` both invents faces (sticky notes, hands, sleeves) and misses real
ones — it misses this one too, because the head is tilted down in profile. What settles it
is looking at the frame.

**A public GitHub repo publishes that to anyone with the URL, permanently, including to
search engines.**

So `app/.gitignore` excludes `sample/` by default, and that line should stay. The deployed
page simply does not show the **Use the example clip** button when the file is not there;
nothing breaks.

Masking it is not a quick fix either. A static box cannot work: the face dips to 0.38 of
the frame height while the hip rises to 0.11, so any band wide enough to cover the face
also covers the hip the measurement is built from. Nor can the mask be placed by face
detection — the detector finds nothing in the two frames the result screen actually shows,
because the head is tilted down in profile, which is the case it misses. The backup slide
works around this by placing the mask from the pose model's head landmarks, which stay
tracked the whole way through. Doing that to the video, frame by frame, and then
re-verifying that the measurement survives it, is a job for after the talk.

## Publish

This folder is the published copy. It is made from the project's working folder by a
script that leaves out the example clip (footage with a face), old backups and the talk
script, and takes server names and folder paths out of these notes. GitHub Pages serves
it over https, so the camera works on a phone:

https://shinnew9.github.io/CSE498_AI-Healthcare-Robotics/Project_teleROM/app/

## Size

About 18 MB, nearly all of it `vendor/`. Well inside Pages' limits, and the whole point
of it being there — a visitor on a phone downloads the model once from GitHub instead of
from Google, and the page works the same way it does on your laptop.

If you would rather keep the repo small, delete `vendor/` and the page falls back to the
CDN on its own. Do not do that before Wednesday.
