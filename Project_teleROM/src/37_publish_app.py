"""The app's half of the public copy: copy_app() and leaks(), used by src/38_publish_repo.py.

The project is published as Project_teleROM/ in shinnew9/CSE498_AI-Healthcare-Robotics, with
the app one level down in Project_teleROM/app/. Run src/38, not this file.

The working folder app/ holds things that must not go public, so it is never pushed as it is:

  sample/          the example clip -- footage of the author, face included
  *.bak-*          old copies of index.html kept while editing
  SCRIPT.md        the talk script
  __pycache__/     scratch from verify_port.py

and DEMO.md and SCREENSHOTS.md name the lab server, the account on it and the folder
paths. Those are rewritten in the copy only; the working copies keep the real commands,
because they are runbooks.

Nothing private is written in this file. The server name, the account and the home folder
are read from the machine it runs on, so the script itself can be published.
"""
import getpass, re, shutil, socket, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "app"
FOLDER = "Project_teleROM"
URL = f"https://shinnew9.github.io/CSE498_AI-Healthcare-Robotics/{FOLDER}/app/"
SKIP = shutil.ignore_patterns("sample", "*.bak-*", "SCRIPT.md", "__pycache__")

HOST = socket.gethostname()               # the lab server
USER = getpass.getuser()                  # the account on it
LOGIN = USER.split("-")[-1]               # the ssh login, which is the account without its prefix
HOME = str(Path.home())
WORKSPACE = ROOT.parent.name              # the folder all the course work sits in
# none of these may appear anywhere in a public copy
HOMES = str(Path.home().parent)          # the folder every account's home sits in
FORBIDDEN = [HOST, USER, LOGIN, HOME, HOMES, WORKSPACE]

PUBLISH = f"""## Publish

This folder is the published copy. It is made from the project's working folder by a
script that leaves out the example clip (footage with a face), old backups and the talk
script, and takes server names and folder paths out of these notes. GitHub Pages serves
it over https, so the camera works on a phone:

{URL}

"""

H = re.escape(HOST)
EDITS = {
    "DEMO.md": [
        (re.compile(rf"They are on `{H}`, the lab server, reached over SSH\."),
         "They are on the lab server, reached over SSH."),
        (re.compile(r"^scp \S+@\S+?:\S*/teleROM-app-demo\.tar\.gz", re.M),
         "scp <you>@<lab-server>:<project-folder>/teleROM-app-demo.tar.gz"),
        (re.compile(rf"terminal on `{H}` does put"), "terminal on the server does put"),
        (re.compile(rf"reach `{H}` for"), "reach the server for"),
        (re.compile(r"^## Publish\n.*?(?=^## )", re.M | re.S), PUBLISH),
    ],
    "SCREENSHOTS.md": [
        (re.compile(rf"The files are on \*\*{H}\*\*, a lab server\."), "The files are on a lab server."),
        (re.compile(rf"connected to {H}:"), "connected to the server:"),
        (re.compile(r"cd /\S*/teleROM/app &&"), "cd <project-folder>/app &&"),
    ],
}


def copy_app(dest):
    """Copy app/ to dest, leaving out the private files and rewriting the two runbooks."""
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(SRC, dest, ignore=SKIP)
    for name, edits in EDITS.items():
        p = dest / name
        s = p.read_text()
        for pat, new in edits:
            s, n = pat.subn(new.replace("\\", "\\\\"), s)
            if n == 0:
                sys.exit(f"{name}: expected text not found, the source changed: {pat.pattern!r:.70}")
        p.write_text(s)


MASKED = "data/raw/pilot_t1/video_masked"   # the only videos allowed out, see src/39


def masked_ok(dest):
    """Clip names src/39 masked and checked with no face left, read from its report."""
    import json
    rep = Path(dest) / MASKED / "masking_report.json"
    if not rep.exists():
        return set()
    return {r["clip"] for r in json.loads(rep.read_text())
            if not r.get("check_faces_above_shoulders")}


def leaks(dest):
    """Everything in dest that should not be public. An empty list means safe to commit."""
    dest = Path(dest)
    bad = []
    ok_clips = masked_ok(dest)
    for p in dest.rglob("*"):
        if ".git" in p.parts:
            continue
        rel = p.relative_to(dest)
        if p.is_dir() and p.name in ("sample", "__pycache__", "rom", "face_frames"):
            bad.append(f"{rel}/ was copied")
        if p.is_file():
            video = p.suffix.lower() in (".mp4", ".mov", ".webm", ".avi")
            masked = (video and rel.parent.as_posix() == MASKED and p.suffix == ".mp4"
                      and p.name in ok_clips)
            if ".bak-" in p.name or p.name == "SCRIPT.md" or p.suffix == ".pt" or (video and not masked):
                bad.append(f"{rel} was copied")
            data = p.read_bytes()
            bad += [f"{rel} still says {w!r}" for w in FORBIDDEN if w.encode() in data]
    return bad


def main():
    sys.exit("Run src/38_publish_repo.py instead: it builds the whole of Project_teleROM/, "
             "with this app inside it as app/.")


if __name__ == "__main__":
    main()
