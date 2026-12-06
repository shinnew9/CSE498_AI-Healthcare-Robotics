# Getting app screenshots for the deck

The page is now an installable app (a PWA). Installed, it opens in its own window
with **no address bar, no tabs, no bookmarks** — which is what makes a screenshot
look like an app instead of a website. Nothing about the measurement changes; the
chrome around it does.

Everything below works offline, on the laptop, with no phone involved.

---

## First: why `localhost:8000` said "연결을 거부했습니다"

The files are on a lab server. Your browser is on your laptop. They
do not share a `localhost`.

When this worked before, it was VS Code doing it: Remote-SSH notices a port
listening on the server and forwards it to the same port on your laptop. No
VS Code connection, no tunnel, and `localhost:8000` is nothing at all.

So the server has to be started **from a terminal inside VS Code**, with VS Code
connected to the server:

```bash
cd <project-folder> && rom/bin/python server/server.py
```

(That is the middle server; it serves the app on 8000 too. `python3 -m http.server 8000` from
`app/` still works, without records or call codes.)

Watch for the **Ports** tab at the bottom of VS Code to show `8000 → 8000`. That
line is the thing that makes the next step work. If it does not appear, open the
Ports tab and add `8000` by hand.

Then open `http://localhost:8000`.

> Without VS Code, the equivalent from your laptop's own terminal is
> `ssh -N -L 8000:localhost:8000 <the host you use in VS Code>` — leave it
> running and open the same URL.

---

## Install it

In Chrome or Edge, at `http://localhost:8000`:

- an **install icon** appears at the right of the address bar — a monitor with a
  down arrow. Click it, then **Install**.
- or **⋮ → Cast, save and share → Install page as app**.

It opens in its own window: title bar, app icon, and nothing else. Every
screenshot from that window is an app screenshot.

`localhost` counts as a secure context, so the camera works and the service
worker installs. Once it has been opened once, it opens again with the network
off — the pose library, the WASM and the 9 MB model are kept.

---

## Phone-shaped screenshots, which is what a slide wants

The app holds itself to phone width (452 px) even on a wide screen, so the
installed window already looks right. For a true phone frame and a clean capture
with no window chrome at all:

1. At `http://localhost:8000`, press **F12**, then **Ctrl+Shift+M** (the device
   toolbar).
2. Pick **iPhone 14 Pro** or **Pixel 7** from the device list.
3. **⋮ (in DevTools) → Run command → `Capture screenshot`.**

That writes a PNG of the viewport only — no address bar, no DevTools, no
desktop. It is the cleanest image you can get, and it drops straight into a
slide.

`Capture full size screenshot` gives the whole scrolling page instead, which is
useful for the result screen, where the interesting part runs past one screen.

---

## Before you shoot

Four things, in order. Each one is a slide that goes wrong otherwise.

1. **Cover the face.** The example clip and any take you film yourself are footage of a
   person. Crop above the shoulders, or blur, before anything goes in the deck. The app
   does not do this for you.
2. **Measure twice first.** History is empty until something is in it, and its change panel
   needs **two** measured takes. Run the example clip twice before you capture that tab,
   or you will photograph an empty state.
3. **Check what is in the frame behind the app.** Device mode captures the viewport only,
   so a stray tab title or a filename in the picker will not appear — but the video itself
   will show the room it was filmed in.
4. **Shoot the refusal as well as the measurement.** A deck with only the 47° screen argues
   for an app that measures knees. A deck with the refusal beside it argues for an app that
   knows when it cannot. That is the submission.

---

## The six screens worth capturing

In this order they tell the story the deck tells.

| | screen | how to get there | what it shows |
|---|---|---|---|
| 1 | **Home** | opens there | the two ways in (measure my knee, clinician call) and the History card |
| 2 | **A warning firing** | *Measure my knee* → *Film it now* → camera on → step so your ankle leaves the frame | the red band and `ankle out`. **This is F1.** Get this one. |
| 3 | **No angle** | *Measure my knee* → *Use a video I filmed* → a frontal clip | the refusal, with the reason, and no number |
| 4 | **A measurement** | *Measure my knee* → *Use the example clip* | 47°, the six checks, the two end frames |
| 5 | **History** | run the example clip **twice**, then the History tab | the change between two takes, and whether it clears their own spread. **This is F4.** |
| 6 | **The call** | Home → *Clinician call* → *I am the clinician* | the live angle and `measurable: no` on the clinician's side. **This is F3.** |

For 5, the example clip gives the same angle every time, so the change comes out
near zero and the screen says the change is **no larger than the measurement's own
spread**. That is not a weak demo — it is the honest one, and it shows the test
working. Say it out loud rather than hiding it.

For 6 you need two windows: open a second Chrome window (or a private one) at the
same URL, make one **patient** and one **clinician**, and paste the two codes
across. Both are on the same machine, so it connects with the network off.

For 2, the honest capture is the one where **the picture and the warning
disagree with the number** — a plausible-looking skeleton with `hip` marked on
the shin. That is the slide the whole project is about.

---

## Putting it on an actual phone

The install works the same, but a phone cannot reach your laptop's `localhost`,
and a service worker and `getUserMedia` both need **https** — plain `http://` to
an IP address on the wifi will load the page and then refuse the camera.

Three ways, cheapest first:

1. **Don't.** The installed window on the laptop is the same app, and nothing in
   the deck depends on the screenshot having been taken on a phone.
2. **GitHub Pages.** This folder is served as-is, no build step, and it is https.
   It needs a repository, which this checkout is not yet — and note that
   `sample/clip.mp4` is gitignored because it is footage of a person.
3. **A tunnel** (`cloudflared tunnel --url http://localhost:8000` or similar)
   gives a temporary https address the phone can open. It sends the page through
   somebody else's server, which is worth saying out loud given what this project
   claims about nothing being uploaded. The video still never leaves the phone —
   only the app's own files travel — but say it rather than let someone ask.
