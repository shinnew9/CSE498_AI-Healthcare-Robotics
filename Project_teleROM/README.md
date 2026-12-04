# teleROM

After knee surgery, a patient's recovery is tracked by how far the knee bends and straightens,
which is called its range of motion. A clinic measures it with a protractor-like tool. teleROM
asks whether a phone video the patient films at home can stand in for that visit, and
answers with an app that measures the knee from the video **and refuses to give a number when
the recording cannot support one**.

CSE 498, AI, Healthcare and Robotics (Prof. Chuah), fall 2026. It is also the basis of a Lee
Family AI Challenge entry.

## Try the app

**https://shinnew9.github.io/CSE498_AI-Healthcare-Robotics/Project_teleROM/app/**

It opens on a phone or a laptop. Sit side-on to the camera and bend and straighten one knee a
few times. The pose model runs inside the browser, so the video never leaves the device. The
code is in [`app/`](app/), and [`app/README.md`](app/README.md) explains every check it makes.

## What the project found

1. **The camera angle matters more than people expect.** Real 3D recordings of people doing
   rehabilitation exercises were viewed again from eighteen directions around them, and the
   knee angle was measured each time. Turning the camera by less than you would turn a chair
   is already enough to push many measurements outside what a clinician would accept.
   [`docs/SIMULATED-CAMERA.md`](docs/SIMULATED-CAMERA.md) explains how this was done. It uses
   real measured joints only, with no virtual scene and no rendered images.
2. **Real video fails in ways that study cannot show.** On self-filmed phone video the ankle
   leaves the picture, the two legs get mixed up when they overlap, and with the upper body cut
   off the tracker puts the hip on the thigh. Each of these gives a wrong angle that still looks
   believable, so the viewing-angle study is a best case.
3. **The pose model's own confidence score does not say when it is wrong.** It gave low scores
   to correct joints and high scores to misplaced ones. So the app judges a recording by its
   geometry: whether the joints stayed in the picture, whether the leg has the shape of a leg,
   whether the upper body is in shot, and whether the knee actually moved.

Not yet done: no measurement has been compared with a clinician's protractor, and the
self-filmed pilot is one person in one room. The app reports when repetitions agree with each
other, never that its angle is the true angle.

## What is in here

| | |
|---|---|
| [`app/`](app/) | the app: one web page, with the pose model in `app/vendor/` |
| [`src/`](src/) | the analysis, numbered in the order it was done (see below) |
| [`docs/`](docs/) | the proposal, the report draft, status notes and figures |
| [`results/`](results/), [`results_full/`](results_full/) | outputs: a small test run, then the full run |
| [`data/raw/pilot_t0/`](data/raw/pilot_t0/), [`data/raw/pilot_t1/`](data/raw/pilot_t1/) | the two self-filmed pilots: session logs, hand-marked angles and tracked joint positions |
| [`data/raw/pilot_t1/video_masked/`](data/raw/pilot_t1/video_masked/) | the eight short pilot videos, face covered, sound and phone metadata removed |
| [`data/derived/`](data/derived/) | joint positions the app itself saw on the pilot recordings |

The scripts in `src/`, roughly:

| | |
|---|---|
| 01–05, 13–18 | the viewing-angle study on public 3D datasets: error against camera angle, predicting the error, refusing the worst recordings |
| 06, 08–12, 28–32 | the self-filmed pilots: printable angle board, face blurring, tracking, framing checks, comparing pose models, face scan |
| 21–27 | the same measurement on a public rehabilitation video dataset, and pose models compared head to head |
| 19, 33 | figures |
| 20 | asking a vision-language model to judge recordings |
| 34–36 | screenshots of the app, and the upper-body check |
| 37–39 | making the public copy of this folder in the class repository, and covering the face in the pilot videos |

## What is not in here

| | why | where to get it |
|---|---|---|
| the original pilot videos | they show the author's face | only the masked copies above are shared |
| IntelliRehabDS | public dataset, CC-BY-4.0 | Zenodo record 4610859 |
| UI-PRMD | public dataset | from its authors at the University of Idaho |
| REHAB24-6 | public dataset, CC-BY-NC-4.0 | Zenodo record 13305826 |
| YOLOv8 pose weights | model files | Ultralytics downloads them on first use |
| MediaPipe pose landmarker (heavy) | model file | Google's MediaPipe model page; put it in `models/` |

Put the datasets under `data/raw/` with the folder names above.

## Run

```bash
python3 -m venv rom && rom/bin/pip install -r requirements.txt
```

```bash
rom/bin/python src/02_error_vs_viewpoint.py data/raw/IntelliRehabDS results/error_vs_viewpoint.csv
```

To run the app locally, serve the folder and open `http://localhost:8000`:

```bash
cd app && python3 -m http.server 8000
```
