"""Build the public copy of this project as Project_teleROM/ in the class repository,
shinnew9/CSE498_AI-Healthcare-Robotics.

The working folder is never pushed as it is. It holds a virtualenv, the raw videos (the
author, face included; only src/39's masked copies go out), three public datasets under their own licences, model weights,
backups and the talk script, and the notes are full of the server's folder paths.

What goes in is listed below, not what stays out, so a new file is private until someone
decides otherwise. The app goes in as Project_teleROM/app/ through src/37's copy_app().
Project_teleROM/index.html is a small page that forwards to app/, because the app used to
sit at Project_teleROM/ itself and that link was already handed out.

In every text file the project's own folder is rewritten to a relative path, a Python inside
a virtualenv becomes plain `python`, and the home folder becomes `~`. Then every file is
searched for the server name, the account and the home folder (read from this machine, so
nothing private is written here), and the script stops if any of them is left.

    rom/bin/python src/38_publish_repo.py <clone of shinnew9/CSE498_AI-Healthcare-Robotics>

Project_teleROM/ is emptied and rebuilt on every run; nothing else in the clone is touched
except .nojekyll at its root. Review with `git status`, then commit and push from the clone.
"""
import importlib.util, re, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("publish_app", ROOT / "src" / "37_publish_app.py")
pa = importlib.util.module_from_spec(spec); spec.loader.exec_module(pa)

TEXT = {".py", ".md", ".txt", ".csv", ".json", ".jsonl", ".log", ".tex", ".svg", ".html",
        ".js", ".webmanifest", ".gitignore", ""}
NOTES = {".md", ".csv", ".json", ".txt"}   # the only kinds of file taken from the pilot folders

# (path, rule). rule: "file", "tree" (everything below), "notes" (only NOTES below)
INCLUDE = [
    ("README.md", "file"), ("requirements.txt", "file"), (".gitignore", "file"),
    ("src", "tree"), ("docs", "tree"), ("results", "tree"), ("results_full", "tree"),
    ("data/derived", "tree"),
    ("data/raw/pilot_t0/session_log.md", "file"),
    ("data/raw/pilot_t0/ground_truth", "notes"), ("data/raw/pilot_t0/holds", "notes"),
    ("data/raw/pilot_t0/keypoints", "notes"), ("data/raw/pilot_t0/video_recut", "notes"),
    ("data/raw/pilot_t1/README.md", "file"), ("data/raw/pilot_t1/session_log.md", "file"),
    ("data/raw/pilot_t1/keypoints_mediapipe", "notes"), ("data/raw/pilot_t1/keypoints_rcnn", "notes"),
    ("data/raw/pilot_t1/keypoints_yolo_hires", "notes"), ("data/raw/pilot_t1/keypoints_yolov8x", "notes"),
    # the eight clips with the face covered by src/39, which checks its own output
    ("data/raw/pilot_t1/video_masked", "tree"),
    # the middle server's code only; its records (server/data/) never go out
    ("server/server.py", "file"),
]
# inside the trees above
SKIP_NAMES = {"__pycache__", "face_frames", ".DS_Store"}
SKIP_FILES = {
    "results_full/demo_backup_slide.png",   # the face is blurred, but only partly
}

HOME = re.escape(pa.HOME)
REWRITES = [
    (re.compile(re.escape(str(ROOT)) + "/"), ""),           # /…/teleROM/data/x -> data/x
    (re.compile(re.escape(str(ROOT)) + r"\b"), "."),
    (re.compile(HOME + r"/venvs/[^/\s]+/bin/python3?"), "python"),
    (re.compile(HOME), "~"),
]
REDIRECT = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>teleROM</title>
<meta http-equiv="refresh" content="0; url=app/">
<link rel="canonical" href="app/">
<script>
// The app used to live here and installed a service worker for this folder.
// That worker is gone now; drop it so it cannot keep serving the old copy.
if ("serviceWorker" in navigator) {
  navigator.serviceWorker.getRegistrations().then(rs => rs.forEach(r => {
    if (new URL(r.scope).pathname === location.pathname.replace(/index\\.html$/, "")) r.unregister();
  })).finally(() => location.replace("app/"));
} else { location.replace("app/"); }
</script>
</head><body style="font-family:system-ui,sans-serif;padding:24px">
<p>The teleROM app has moved to <a href="app/">app/</a>.</p>
<p>The research behind it is described in this folder's README on GitHub.</p>
</body></html>
"""

# a missing file is named as such rather than linked
DOC_EDITS = [(re.compile(r"`SCRIPT\.md`"), "the talk script (not published)")]


def wanted(rel):
    return not (set(rel.parts) & SKIP_NAMES) and rel.as_posix() not in SKIP_FILES


def copy_one(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    repo = Path(sys.argv[1]).resolve()
    if not (repo / ".git").exists():
        sys.exit(f"{repo} is not a git clone")
    dest = repo / pa.FOLDER
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir()

    for path, rule in INCLUDE:
        src = ROOT / path
        if rule == "file":
            copy_one(src, dest / path)
            continue
        for f in sorted(src.rglob("*")):
            rel = f.relative_to(ROOT)
            if not f.is_file() or not wanted(rel):
                continue
            if rule == "notes" and f.suffix not in NOTES:
                continue
            copy_one(f, dest / rel)

    pa.copy_app(dest / "app")
    (dest / "index.html").write_text(REDIRECT)
    # GitHub Pages would otherwise run every file through Jekyll first
    (repo / ".nojekyll").touch()

    changed = 0
    for f in dest.rglob("*"):
        if not f.is_file() or f.suffix not in TEXT:
            continue
        s = f.read_text(errors="surrogateescape")
        t = s
        for pat, new in REWRITES:
            t = pat.sub(new, t)
        if f.suffix == ".md":
            for pat, new in DOC_EDITS:
                t = pat.sub(new, t)
        if t != s:
            f.write_text(t, errors="surrogateescape"); changed += 1

    bad = pa.leaks(dest)
    big = [f"{f.relative_to(dest)} is {f.stat().st_size / 1e6:.0f} MB" for f in dest.rglob("*")
           if f.is_file() and f.stat().st_size > 50e6]
    if bad or big:
        sys.exit("NOT SAFE TO COMMIT:\n  " + "\n  ".join(bad + big))
    files = [f for f in dest.rglob("*") if f.is_file()]
    print(f"{len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.1f} MB, "
          f"paths rewritten in {changed}  ->  {dest}")
    print(f"once pushed, the app is at {pa.URL}")


if __name__ == "__main__":
    main()
