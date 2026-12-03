# "Simulated camera" — what it actually is

Written because the question came up in the 2026-12-02 presentation: *is this Unity?
A virtual space with a camera placed in it?*

No. And the question is a fair one, because **"simulation environment" and "virtual
camera" are the wrong words for what was done.** The method is right; the label
invites exactly the reading it got. The fix is the label.

---

## What it is not

There is no virtual space. No 3D room, no rendered person, no game engine, no
synthetic image of any kind. **Not a single pixel is ever produced.**

Nothing was invented. Every joint position used in that study was measured on a
real person by a real depth camera.

---

## What it is

A **re-projection of real 3D joint positions to a new viewing angle.** Five steps,
and the whole of it is in `src/02_error_vs_viewpoint.py`:

1. **Start with real measurements.** The dataset gives twenty-five joint positions
   per frame, in three dimensions, in metres, recorded from real people doing real
   rehabilitation movements. The depth camera measured where each joint was.

2. **Compute the true angle.** With three joints in 3D, the knee angle is simple
   geometry and needs no estimation at all. This is the reference the rest is
   compared against — the thing a single phone can never have.

3. **Turn the skeleton.** Rotate every joint about a vertical axis through the base
   of the spine, by ten degrees, twenty, and so on around the circle. This is the
   only place the word "camera" earns itself: turning the body is the same as
   walking the camera around it.

   ```python
   def rot_y(P, deg, c):                       # P: (frames, 25 joints, xyz)
       t = np.radians(deg); s, co = np.sin(t), np.cos(t)
       R = np.array([[co, 0, s], [0, 1, 0], [-s, 0, co]])
       return (P - c) @ R.T + c                # rotate about the spine base
   ```

4. **Flatten it, the way a lens does.** A camera turns three dimensions into two by
   dividing by distance — things further away land closer to the middle of the
   picture. That is two divisions:

   ```python
   def proj(P, f=700.0):                       # f: focal length, in pixels
       z = np.maximum(P[..., 2:3], 0.3)
       return np.concatenate([f * P[..., 0:1] / z, f * P[..., 1:2] / z], -1)
   ```

   That is the entire camera. Two lines. No image, no rendering, no scene.

5. **Measure the angle again, from the flattened points**, and compare it with the
   true one from step 2. The difference is the cost of having filmed from that
   angle rather than from the best one.

Repeat for every angle around the circle, for every recording. That is where the
error-against-viewpoint curve comes from.

---

## What to call it instead

| don't say | say |
|---|---|
| a simulation environment | real motion-capture recordings, re-projected |
| a virtual camera | a viewing angle |
| simulated cameras | views computed from the same recording |
| I built a simulation | I took real 3D joint data and worked out what it would look like from eighteen directions |

**The one-sentence version, for the slide and for the question if it comes again:**

> I did not simulate a person. I took joint positions that were really measured in
> three dimensions, and worked out what those same joints would look like to a camera
> standing somewhere else. The movement is real; only the viewing angle is chosen.

**The one-sentence version if you only get a few words:**

> Real recordings, looked at from a different side.

---

## Why the distinction carries the argument

This is the part worth putting on a slide, because it is not a correction — it is the
hinge the whole project turns on.

Because no image is ever made, **there is no pose estimator in that study.** The joint
positions are handed over, already correct. So the only thing it can measure is the
geometric cost of a bad viewing angle: a thigh pointing towards the lens looks shorter
than it is, and the angle built on it bends.

Three things it therefore cannot see, all of which happen on the first real video:

- **A projected joint can never leave the picture.** On real footage the ankle leaves
  the frame at the bent end and the knee leaves it at the straight end.
- **A projected skeleton can never mix up the legs.** On a true side-on view the legs
  overlap, and the estimator puts both of them in the same place for most of the take.
- **A projected joint is never in the wrong place.** On real footage, with the torso
  cut off, the hip marker lands somewhere on the thigh and the angle is built on that.

So the re-projection study is **optimistic by construction**, and every one of these
runs in the same direction. That is not a weakness to apologise for. It is the reason
the self-filmed pilot exists, and it is the strongest argument for the capture gate:
**the gate matters more in reality than the re-projection study suggested.**

The honest shape of the claim:

> The viewpoint study says a modest misalignment — less than turning your chair — is
> already enough to cut the share of clinically usable measurements roughly in half.
> That study assumes the joints are found perfectly. On real video they are not. So
> that number is a floor, not an estimate, and the app's job is to refuse the
> recordings that sit under it rather than to report them.

---

## Where it is in the repository

| | |
|---|---|
| the re-projection itself | `src/02_error_vs_viewpoint.py` (`rot_y`, `proj`) |
| the same thing on the second dataset | `src/13_uiprmd_error_vs_viewpoint.py` |
| what the real-video pilot found instead | `docs/STATUS-2026-11-15.md`, the "optimistic" passage |
| the two structural gaps, written up | `docs/REPORT-DRAFT.md` |
| the presentation wording that caused the question | the talk script (not published), slides 5 and 11 |

the talk script (not published) slide 5 currently opens with *"I first created a controlled simulation
environment"* and then, two sentences later, describes the method correctly. The
correct sentence should come **first**, and the word *environment* should not appear
at all — it is what puts a room in the listener's head.

---

## The two slides

Drawn 2026-12-02 so the answer does not have to be improvised a second time.

| | |
|---|---|
| the slides | `docs/simulated-camera-slides.pptx` — 16:9, two slides, speaker notes on both |
| the figures | `docs/figures/reprojection-what-it-is.{svg,png}`, `docs/figures/reprojection-blind-spots.{svg,png}` |
| how they are drawn | `src/33_reprojection_figures.py` (`rom/bin/python src/33_reprojection_figures.py`) |

Slide one names the misreading once — a room in a game engine, a model of a
person, a camera object — crosses it out, and then walks the five real steps
left to right: real measurements, the true angle, turn the skeleton, divide by
distance, measure and compare. Slide two is the part that carries the argument:
the three faults re-projection cannot express, each against what really happens
on video, and the conclusion that the study is optimistic by construction.

Each slide is a single full-bleed picture, so they can be copied straight into
the real deck. The SVGs are there to be edited if a wording changes; the PNGs are
rendered from them at 3200×1800.

### Where they ended up

The standalone file above was a stopgap. The real deck is a Slides artifact, and both
figures were redrawn inside it in the deck's own black-and-white style, with editable text:

- **slide 5** — *Real 3D recordings, viewed from eighteen directions.* The five steps. It
  replaces the old "The app uses one camera. This study uses eighteen." slide.
- **slide 11** — *What re-projection cannot show.* The three blind spots. It replaces the
  black "Up to here, the camera was simulated." divider, which was the sentence that put a
  virtual room in the listener's head.

The words *simulated*, *simulation* and *virtual camera* no longer appear on any slide.
