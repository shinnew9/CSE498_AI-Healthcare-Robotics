"""teleROM middle server -- patient and clinician are both clients; this sits between them.

What passes through here is joint coordinates, knee angles and framing verdicts. Never video:
the live picture still goes phone to phone (WebRTC), and this server only introduces the two
phones to each other. That keeps the server small, and it keeps the one thing a patient would
not want stored -- what their room and their body look like -- off it entirely.

  /                         the app itself (teleROM/app), so app and API share one origin
  GET  /api/health          the app checks this to know a server is there
  POST /api/signup/start    {role, name, email, password[, code]} -> a 6-digit code is emailed
  POST /api/signup/verify   {email, otp}                   -> the account is made; a session token
  POST /api/login           {name (or email), password}    -> a session token
  POST /api/logout          ends the session in the Authorization header
  GET  /api/me              who the token belongs to
  POST /api/records         a self-measured take: summary + coordinate track    (patient, own code)
  GET  /api/patients/{code}/records   the list for one patient (no tracks)     (clinician, or that patient)
  GET  /api/records/{id}?patient=...  one record with its coordinate track      (clinician, or that patient)
  POST /api/link            {clinic}  a patient links their account to their clinician  (patient)
  DELETE /api/link          unlinks, so another clinic code can be typed               (patient)
  GET  /api/my-patients     the patients linked to this clinician: latest record, the two latest
                            measured takes (for the week-to-week check), and any open call request (clinician)
  POST /api/patients/{code}/ask   ask that linked patient to call                       (clinician)
  DELETE /api/ask           the patient dismisses their clinician's request            (patient)
  WS   /ws?role=clinician&token=T     a clinician available for calls: rings arrive here
  WS   /ws?role=patient&token=T       a patient calls their own clinician; opens a call room
  WS   /ws?role=doctor&room=R&token=T the clinician answers that call

In a call the server relays everything between the two sides (connection set-up, and the
patient's frames), keeps the frames, and when the call ends writes them to the patient's
records as one "call" record. The range it saves is worked out here from the same frames
the clinician saw, with the app's own rule: more than 30 measurable frames, or no angle.

Accounts: a patient or a clinician signs up with a name, an email address and a password, and
the account is made only once the six-digit code sent to that address is typed back (ten
minutes, five tries). The password is kept
only as a salted scrypt hash. A patient account owns one patient code, and their records are
filed under it; a clinician account can read the records of the patients linked to it. A
patient can read and add to their own records only. Requests carry "Authorization: Bearer <token>".

Calls: nothing connects when the app opens. A clinician account has a clinic code, which the
patient types once to link to that clinician. A clinician who switches on "Available for
calls" holds one WebSocket here (no video). When the patient presses Call, the server opens a
room and rings only the clinician the patient is linked to; that clinician answers or declines.
Only then do the two phones set up the video between themselves. A clinician cannot start a
call, only ask for one: the request waits on the server until the patient calls or dismisses it. Prototype: no password reset, no rate limiting, and the
server runs on the lab machine behind its own login.

Run:  rom/bin/python server/server.py --port 8000     (then open http://localhost:8000/)
"""
import argparse, asyncio, hashlib, hmac, json, os, random, re, secrets, smtplib, sqlite3, time
from email.message import EmailMessage
from aiohttp import web, WSMsgType

HERE = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.environ.get("TELEROM_APP_DIR") or os.path.join(os.path.dirname(HERE), "app")   # override only for testing
DB_PATH = os.environ.get("TELEROM_DB") or os.path.join(HERE, "data", "telerom.db")   # override only for testing
CODE_RE = re.compile(r"^[A-Z0-9]{6}$")
NAME_RE = re.compile(r"^[^\x00-\x1f]{2,40}$")
CODE_ABC = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"     # the app's own alphabet: no 0/O, 1/I
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]+\.[^@\s]{2,}$")
OTP_LIFE, OTP_TRIES, OTP_GAP = 600, 5, 60           # seconds a code lives, tries per code, seconds between sends


# ---------- mail ----------
# Read from the environment, or from server/mail.env (KEY=VALUE lines; kept out of the public
# copy, since it names the sender). With no TELEROM_SMTP_HOST the code is printed on the
# server's console instead of mailed: for testing, and for running without a mail server.
def mail_conf():
    conf = {}
    path = os.path.join(HERE, "mail.env")
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                conf[k.strip()] = v.strip()
    conf.update({k: v for k, v in os.environ.items() if k.startswith("TELEROM_SMTP_") or k == "TELEROM_MAIL_FROM"})
    return conf


def send_code(to, otp):
    c = mail_conf()
    host = c.get("TELEROM_SMTP_HOST")
    if not host:
        print(f"[teleROM] sign-up code for {to}: {otp}  (no TELEROM_SMTP_HOST set, so printed, not mailed)", flush=True)
        return
    msg = EmailMessage()
    msg["Subject"] = f"teleROM sign-up code: {otp}"
    msg["From"] = c.get("TELEROM_MAIL_FROM", "teleROM")
    msg["To"] = to
    msg.set_content(f"Your teleROM sign-up code is {otp}.\n\n"
                    f"Type it into the app within ten minutes to finish making your account.\n"
                    f"If you did not ask for this, ignore this email; no account is made without the code.\n")
    with smtplib.SMTP(host, int(c.get("TELEROM_SMTP_PORT", "25")), timeout=15) as s:
        s.ehlo()
        if c.get("TELEROM_SMTP_STARTTLS", "1") == "1":
            s.starttls(); s.ehlo()
        if c.get("TELEROM_SMTP_USER"):
            s.login(c["TELEROM_SMTP_USER"], c.get("TELEROM_SMTP_PASS", ""))
        s.send_message(msg)
MAX_FRAMES = 12 * 60 * 15          # a quarter of an hour at the app's twelve frames a second


def db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS records(
        id INTEGER PRIMARY KEY AUTOINCREMENT, patient TEXT NOT NULL, at INTEGER NOT NULL,
        src TEXT NOT NULL, ok INTEGER NOT NULL, arc REAL, summary TEXT NOT NULL, frames TEXT NOT NULL)""")
    con.execute("CREATE INDEX IF NOT EXISTS rec_patient ON records(patient, at)")
    con.execute("""CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY AUTOINCREMENT, role TEXT NOT NULL, name TEXT NOT NULL UNIQUE COLLATE NOCASE,
        salt TEXT NOT NULL, pw TEXT NOT NULL, code TEXT UNIQUE, created INTEGER NOT NULL)""")
    con.execute("""CREATE TABLE IF NOT EXISTS sessions(
        token TEXT PRIMARY KEY, user INTEGER NOT NULL, created INTEGER NOT NULL)""")
    if "email" not in [r[1] for r in con.execute("PRAGMA table_info(users)")]:
        con.execute("ALTER TABLE users ADD COLUMN email TEXT")
    con.execute("CREATE UNIQUE INDEX IF NOT EXISTS users_email ON users(email COLLATE NOCASE)")
    cols = [r[1] for r in con.execute("PRAGMA table_info(users)")]
    if "clinic" not in cols:        # a clinician's code to hand to patients
        con.execute("ALTER TABLE users ADD COLUMN clinic TEXT")
    if "clinician" not in cols:     # a patient's linked clinician (users.id)
        con.execute("ALTER TABLE users ADD COLUMN clinician INTEGER")
    con.execute("CREATE UNIQUE INDEX IF NOT EXISTS users_clinic ON users(clinic)")
    for (uid,) in con.execute("SELECT id FROM users WHERE role = 'clinician' AND clinic IS NULL").fetchall():
        con.execute("UPDATE users SET clinic = ? WHERE id = ?", (new_clinic_code(con), uid))
    con.execute("""CREATE TABLE IF NOT EXISTS asks(
        patient INTEGER PRIMARY KEY, clinician INTEGER NOT NULL, at INTEGER NOT NULL)""")
    con.execute("""CREATE TABLE IF NOT EXISTS pending(
        email TEXT PRIMARY KEY COLLATE NOCASE, otp TEXT NOT NULL, role TEXT NOT NULL, name TEXT NOT NULL,
        salt TEXT NOT NULL, pw TEXT NOT NULL, code TEXT, expires INTEGER NOT NULL, tries INTEGER NOT NULL,
        sent INTEGER NOT NULL)""")
    return con


# ---------- accounts ----------
def pw_hash(password, salt):
    return hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=2**14, r=8, p=1, dklen=32).hex()


def new_clinic_code(con):
    while True:
        c = "".join(secrets.choice(CODE_ABC) for _ in range(6))
        if not con.execute("SELECT 1 FROM users WHERE clinic = ? OR code = ?", (c, c)).fetchone():
            return c


def profile(con, uid):
    """What the app needs to know about an account: who it is, and who it calls or is called by."""
    role, name, code, clinic, linked = con.execute(
        "SELECT role, name, code, clinic, clinician FROM users WHERE id = ?", (uid,)).fetchone()
    out = {"role": role, "name": name, "code": code}
    if role == "clinician":
        out["clinic"] = clinic
    elif linked:
        row = con.execute("SELECT name FROM users WHERE id = ? AND role = 'clinician'", (linked,)).fetchone()
        out["clinician"] = {"name": row[0], "online": bool(ONLINE.get(linked))} if row else None
        ask = con.execute("SELECT at FROM asks WHERE patient = ? AND clinician = ?", (uid, linked)).fetchone()
        out["asked"] = ask[0] if ask and row else None
    else:
        out["clinician"] = None
        out["asked"] = None
    return out


def new_session(con, uid):
    token = secrets.token_urlsafe(32)
    con.execute("INSERT INTO sessions(token, user, created) VALUES (?,?,?)", (token, uid, int(time.time())))
    return token


def who(req):
    """(id, role, name, code) for the request's token, or None."""
    h = req.headers.get("Authorization", "")
    if not h.startswith("Bearer "):
        return None
    with db() as con:
        return con.execute("SELECT u.id, u.role, u.name, u.code FROM sessions s JOIN users u ON u.id = s.user "
                           "WHERE s.token = ?", (h[7:].strip(),)).fetchone()


def may_read(user, code):
    """A patient reads their own code; a clinician reads only the patients linked to them."""
    if user is None:
        return False
    if user[1] == "patient":
        return user[3] == code
    with db() as con:
        return con.execute("SELECT 1 FROM users WHERE code = ? AND role = 'patient' AND clinician = ?",
                           (code, user[0])).fetchone() is not None


def deny(user):
    return web.json_response({"error": "log in first" if user is None else "not your records"},
                             status=401 if user is None else 403)


def otp_hash(otp, salt):
    return hashlib.sha256((salt + otp).encode()).hexdigest()


async def signup_start(req):
    try:
        body = await req.json()
    except ValueError:
        return web.json_response({"error": "bad request"}, status=400)
    role, name = body.get("role"), str(body.get("name", "")).strip()
    email = str(body.get("email", "")).strip().lower()
    password, code = str(body.get("password", "")), str(body.get("code") or "")
    if role not in ("patient", "clinician"):
        return web.json_response({"error": "Choose patient or clinician."}, status=400)
    if not NAME_RE.match(name) or "@" in name:
        return web.json_response({"error": "A name is 2 to 40 characters, without @."}, status=400)
    if not EMAIL_RE.match(email):
        return web.json_response({"error": "That does not look like an email address."}, status=400)
    if len(password) < 6:
        return web.json_response({"error": "A password is at least 6 characters."}, status=400)
    now = int(time.time())
    with db() as con:
        if con.execute("SELECT 1 FROM users WHERE name = ?", (name,)).fetchone():
            return web.json_response({"error": "That name is taken. Add something to it, like a number."}, status=409)
        if con.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
            return web.json_response({"error": "That email already has an account. Log in instead."}, status=409)
        prev = con.execute("SELECT sent FROM pending WHERE email = ?", (email,)).fetchone()
        if prev and now - prev[0] < OTP_GAP:
            return web.json_response({"error": f"A code was just sent. Wait {OTP_GAP - (now - prev[0])} seconds to ask again."}, status=429)
        otp = f"{secrets.randbelow(10**6):06d}"
        salt = secrets.token_hex(16)
        con.execute("INSERT OR REPLACE INTO pending(email, otp, role, name, salt, pw, code, expires, tries, sent) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (email, otp_hash(otp, salt), role, name, salt, pw_hash(password, salt),
                     code if CODE_RE.match(code) else None, now + OTP_LIFE, 0, now))
    try:
        await asyncio.get_running_loop().run_in_executor(None, send_code, email, otp)
    except Exception as e:
        with db() as con:
            con.execute("DELETE FROM pending WHERE email = ?", (email,))
        print(f"[teleROM] could not mail {email}: {e}", flush=True)
        return web.json_response({"error": "The code could not be sent to that address. "
                                  "This server may only reach some email domains."}, status=502)
    return web.json_response({"ok": True, "minutes": OTP_LIFE // 60})


async def signup_verify(req):
    try:
        body = await req.json()
    except ValueError:
        return web.json_response({"error": "bad request"}, status=400)
    email, otp = str(body.get("email", "")).strip().lower(), str(body.get("otp", "")).strip()
    now = int(time.time())
    with db() as con:
        row = con.execute("SELECT otp, role, name, salt, pw, code, expires, tries FROM pending WHERE email = ?",
                          (email,)).fetchone()
        if not row:
            return web.json_response({"error": "No code is waiting for that email. Ask for a new one."}, status=404)
        h, role, name, salt, pw, code, expires, tries = row
        if now > expires or tries >= OTP_TRIES:
            con.execute("DELETE FROM pending WHERE email = ?", (email,))
            return web.json_response({"error": "That code has run out. Ask for a new one."}, status=410)
        if not hmac.compare_digest(otp_hash(otp, salt), h):
            con.execute("UPDATE pending SET tries = tries + 1 WHERE email = ?", (email,))
            left = OTP_TRIES - tries - 1
            return web.json_response({"error": f"That code is not right. {left} {'try' if left == 1 else 'tries'} left."}, status=401)
        if con.execute("SELECT 1 FROM users WHERE name = ? OR email = ?", (name, email)).fetchone():
            con.execute("DELETE FROM pending WHERE email = ?", (email,))
            return web.json_response({"error": "That name or email was taken meanwhile. Start again."}, status=409)
        if role == "patient":
            # A new account starts with an empty History: always a fresh code, one
            # that no account and no earlier record uses. Takes made on this phone
            # before signing up stay with the phone's old code, not with the account.
            while True:
                code = "".join(secrets.choice(CODE_ABC) for _ in range(6))
                if not con.execute("SELECT 1 FROM users WHERE code = ? UNION SELECT 1 FROM records WHERE patient = ?",
                                   (code, code)).fetchone():
                    break
        else:
            code = None
        clinic = new_clinic_code(con) if role == "clinician" else None
        cur = con.execute("INSERT INTO users(role, name, salt, pw, code, created, email, clinic) "
                          "VALUES (?,?,?,?,?,?,?,?)", (role, name, salt, pw, code, now, email, clinic))
        con.execute("DELETE FROM pending WHERE email = ?", (email,))
        token = new_session(con, cur.lastrowid)
        user = profile(con, cur.lastrowid)
    return web.json_response({"token": token, "user": user})


async def login(req):
    try:
        body = await req.json()
    except ValueError:
        return web.json_response({"error": "bad request"}, status=400)
    name, password = str(body.get("name", "")).strip(), str(body.get("password", ""))
    with db() as con:
        row = con.execute("SELECT id, role, name, code, salt, pw FROM users WHERE name = ? OR email = ?",
                          (name, name.lower())).fetchone()
        if not row or not hmac.compare_digest(pw_hash(password, row[4]), row[5]):
            return web.json_response({"error": "That name and password do not match."}, status=401)
        token = new_session(con, row[0])
        user = profile(con, row[0])
    return web.json_response({"token": token, "user": user})


async def logout(req):
    h = req.headers.get("Authorization", "")
    if h.startswith("Bearer "):
        with db() as con:
            con.execute("DELETE FROM sessions WHERE token = ?", (h[7:].strip(),))
    return web.json_response({"ok": True})


async def me(req):
    user = who(req)
    if user is None:
        return deny(None)
    with db() as con:
        return web.json_response({"user": profile(con, user[0])})


async def link(req):
    """A patient types their clinician's clinic code once; calls then go to that clinician."""
    user = who(req)
    if user is None or user[1] != "patient":
        return deny(user)
    with db() as con:
        if req.method == "DELETE":
            con.execute("UPDATE users SET clinician = NULL WHERE id = ?", (user[0],))
            con.execute("DELETE FROM asks WHERE patient = ?", (user[0],))
            return web.json_response({"user": profile(con, user[0])})
        try:
            clinic = str((await req.json()).get("clinic", "")).strip().upper().replace(" ", "")
        except ValueError:
            return web.json_response({"error": "bad request"}, status=400)
        row = con.execute("SELECT id FROM users WHERE clinic = ? AND role = 'clinician'", (clinic,)).fetchone()
        if not row:
            return web.json_response({"error": "No clinician has that code. Check it with your clinic."},
                                     status=404)
        con.execute("UPDATE users SET clinician = ? WHERE id = ?", (row[0], user[0]))
        con.execute("DELETE FROM asks WHERE patient = ? AND clinician != ?", (user[0], row[0]))
        return web.json_response({"user": profile(con, user[0])})


async def my_patients(req):
    user = who(req)
    if user is None or user[1] != "clinician":
        return deny(user)
    keep = ("at", "src", "ok", "arc", "p5", "p95", "spread")
    with db() as con:
        rows = con.execute("SELECT u.id, u.name, u.code, a.at FROM users u LEFT JOIN asks a "
                           "ON a.patient = u.id AND a.clinician = u.clinician "
                           "WHERE u.clinician = ? AND u.role = 'patient'", (user[0],)).fetchall()
        out = []
        for uid, name, code, asked in rows:
            last = con.execute("SELECT summary FROM records WHERE patient = ? ORDER BY at DESC LIMIT 1",
                               (code,)).fetchone()
            # Enough measured takes for the week-to-week check (the app groups them by week).
            ok2 = con.execute("SELECT summary FROM records WHERE patient = ? AND ok = 1 AND arc IS NOT NULL "
                              "ORDER BY at DESC LIMIT 500", (code,)).fetchall()
            pick = lambda r: {k: r.get(k) for k in keep}
            out.append({"name": name, "code": code, "asked": asked,
                        "last": pick(json.loads(last[0])) if last else None,
                        "measured": [pick(json.loads(r[0])) for r in reversed(ok2)]})
    # newest activity first; patients with nothing saved go last
    out.sort(key=lambda p: -(p["last"]["at"] if p["last"] else 0))
    return web.json_response(out)


async def ask_call(req):
    """The clinician asks a linked patient to call. It waits until the patient calls or dismisses it."""
    user = who(req)
    code = req.match_info["code"]
    if user is None or user[1] != "clinician" or not may_read(user, code):
        return deny(user)
    with db() as con:
        (pid,) = con.execute("SELECT id FROM users WHERE code = ?", (code,)).fetchone()
        at = int(time.time() * 1000)
        con.execute("INSERT OR REPLACE INTO asks(patient, clinician, at) VALUES (?,?,?)", (pid, user[0], at))
    return web.json_response({"asked": at})


async def dismiss_ask(req):
    user = who(req)
    if user is None or user[1] != "patient":
        return deny(user)
    with db() as con:
        con.execute("DELETE FROM asks WHERE patient = ?", (user[0],))
    return web.json_response({"ok": True})


def save_record(patient, rec, frames):
    with db() as con:
        cur = con.execute(
            "INSERT INTO records(patient, at, src, ok, arc, summary, frames) VALUES (?,?,?,?,?,?,?)",
            (patient, int(rec.get("at") or time.time() * 1000), str(rec.get("src") or "video"),
             1 if rec.get("ok") else 0, rec.get("arc"), json.dumps(rec), json.dumps(frames)))
        return cur.lastrowid


def pct(xs, q):
    s = sorted(xs)
    i = (len(s) - 1) * q / 100
    lo = int(i)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def call_summary(frames, started, warn_frames):
    fx = [f["fx"] for f in frames if f.get("fx") is not None]
    ok = len(fx) > 30
    dur = (frames[-1]["t"] - frames[0]["t"]) if len(frames) > 1 else 0
    rate = len(frames) / dur if dur > 0 else 12
    rec = {"at": started, "src": "call", "ok": ok, "reps": None, "side": None, "spread": None,
           "durSec": round(dur), "warnSec": round(warn_frames / rate, 1) if rate else 0}
    if ok:
        p5, p95 = pct(fx, 5), pct(fx, 95)
        rec.update(arc=round(p95 - p5, 1), p5=round(p5, 1), p95=round(p95, 1), fail=None)
    else:
        rec.update(arc=None, p5=None, p95=None,
                   fail="The leg was measurable for too few moments during the call.")
    return rec


# ---------- records over HTTP ----------
async def health(_):
    return web.json_response({"ok": True})


async def post_record(req):
    body = await req.json()
    patient = str(body.get("patient", ""))
    rec = body.get("record") or {}
    frames = rec.pop("frames", []) or []
    if not CODE_RE.match(patient):
        return web.json_response({"error": "bad patient code"}, status=400)
    user = who(req)
    if user is None or user[1] != "patient" or user[3] != patient:
        return deny(user)
    if not isinstance(frames, list) or len(frames) > MAX_FRAMES:
        return web.json_response({"error": "bad frames"}, status=400)
    rid = save_record(patient, rec, frames)
    return web.json_response({"id": rid})


async def list_records(req):
    patient = req.match_info["code"]
    if not CODE_RE.match(patient):
        return web.json_response({"error": "bad patient code"}, status=400)
    user = who(req)
    if not may_read(user, patient):
        return deny(user)
    with db() as con:
        name = con.execute("SELECT name FROM users WHERE code = ?", (patient,)).fetchone()
        rows = con.execute("SELECT id, summary, length(frames) FROM records WHERE patient=? ORDER BY at",
                           (patient,)).fetchall()
    out = [{"id": i, **json.loads(s), "hasTrack": n > 2} for i, s, n in rows]
    if req.query.get("with") == "name":
        return web.json_response({"name": name[0] if name else None, "records": out})
    return web.json_response(out)


async def get_record(req):
    rid, patient = req.match_info["id"], req.query.get("patient", "")
    user = who(req)
    if not may_read(user, patient):
        return deny(user)
    with db() as con:
        row = con.execute("SELECT summary, frames FROM records WHERE id=? AND patient=?",
                          (rid, patient)).fetchone()
    if not row:
        return web.json_response({"error": "not found"}, status=404)
    return web.json_response({"id": int(rid), **json.loads(row[0]), "frames": json.loads(row[1])})


# ---------- live calls over WebSocket ----------
ROOMS = {}   # code -> {"patient": ws, "doctor": ws, "frames": [], "warn": 0, "started": ms, "saved": bool,
             #          "pcode": str, "clinician": users.id, "pname": str}
ONLINE = {}  # clinician users.id -> set of waiting WebSockets (one per open call screen)


def token_user(token):
    with db() as con:
        return con.execute("SELECT u.id, u.role, u.name, u.code, u.clinician FROM sessions s "
                           "JOIN users u ON u.id = s.user WHERE s.token = ?", (token or "",)).fetchone()


async def to_clinician(cid, msg, skip=None):
    for w in list(ONLINE.get(cid, ())):
        if w is not skip:
            await send(w, msg)


def ringing_for(cid):
    return [{"room": c, "name": r["pname"], "code": r["pcode"]} for c, r in ROOMS.items()
            if r.get("clinician") == cid and r["doctor"] is None and r["patient"] is not None]


def new_room_code():
    while True:
        c = f"{random.randint(0, 999999):06d}"
        if c not in ROOMS:
            return c


def finish_call(code):
    room = ROOMS.get(code)
    if not room or room["saved"] or not room["frames"] or not room.get("pcode"):
        return None
    room["saved"] = True
    rec = call_summary(room["frames"], room["started"], room["warn"])
    return save_record(room["pcode"], rec, room["frames"])


async def send(ws, msg):
    if ws is not None and not ws.closed:
        await ws.send_str(json.dumps(msg))


async def ws_handler(req):
    ws = web.WebSocketResponse(heartbeat=20, max_msg_size=4 * 1024 * 1024)
    await ws.prepare(req)
    role = req.query.get("role")
    user = token_user(req.query.get("token"))

    async def refuse(why):
        await send(ws, {"k": "error", "why": why})
        await ws.close()
        return ws

    if role == "clinician":
        # Available for calls. No video and no room: just the line rings come down.
        if user is None or user[1] != "clinician":
            return await refuse("Log in as a clinician first.")
        cid = user[0]
        ONLINE.setdefault(cid, set()).add(ws)
        await send(ws, {"k": "ready", "waiting": ringing_for(cid)})
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    m = json.loads(msg.data)
                except ValueError:
                    continue
                room = ROOMS.get(str(m.get("room", "")))
                if m.get("k") == "decline" and room and room.get("clinician") == cid and room["doctor"] is None:
                    room["declined"] = True
                    await send(room["patient"], {"k": "declined"})
                    await to_clinician(cid, {"k": "cancel", "room": m.get("room")})
        finally:
            ONLINE.get(cid, set()).discard(ws)
            if not ONLINE.get(cid):
                ONLINE.pop(cid, None)
        return ws
    if role == "patient":
        # The patient calls their own clinician; the room exists only from this moment.
        if user is None or user[1] != "patient":
            return await refuse("Log in as a patient first.")
        if not user[4]:
            return await refuse("Link your clinician first: type the clinic code they gave you.")
        with db() as con:
            con.execute("DELETE FROM asks WHERE patient = ?", (user[0],))   # calling answers the request
        code = new_room_code()
        ROOMS[code] = {"patient": ws, "doctor": None, "frames": [], "warn": 0, "started": 0,
                       "saved": False, "pcode": user[3], "clinician": user[4], "pname": user[2]}
        await send(ws, {"k": "room", "code": code, "online": bool(ONLINE.get(user[4]))})
        await to_clinician(user[4], {"k": "ring", "room": code, "name": user[2], "code": user[3]})
    elif role == "doctor":
        code = req.query.get("room", "")
        room = ROOMS.get(code)
        if not room or room["doctor"] is not None:
            return await refuse("That call is no longer waiting.")
        if user is None or user[0] != room.get("clinician"):
            return await refuse("This call is for another clinician.")
        room["doctor"] = ws
        await send(room["patient"], {"k": "peer"})
        await send(ws, {"k": "joined", "name": room["pname"], "code": room["pcode"]})
        await to_clinician(room["clinician"], {"k": "cancel", "room": code})   # stop ringing elsewhere
    else:
        await ws.close()
        return ws

    other = "doctor" if role == "patient" else "patient"
    try:
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            try:
                m = json.loads(msg.data)
            except ValueError:
                continue
            room = ROOMS.get(code)
            if not room:
                break
            if role == "patient" and m.get("k") == "f":
                if not room["started"]:
                    room["started"] = int(time.time() * 1000)
                if len(room["frames"]) < MAX_FRAMES:
                    room["frames"].append({k: m.get(k) for k in ("t", "w", "h", "st", "fx", "side", "lm")})
                    if m.get("st") != "ok":
                        room["warn"] += 1
            if role == "patient" and m.get("k") == "end":
                rid = finish_call(code)
                await send(ws, {"k": "saved", "id": rid})
                continue
            await send(room[other], m)      # everything else is relayed as is
    finally:
        room = ROOMS.get(code)
        if room:
            if role == "patient":
                finish_call(code)
                if room["doctor"] is None and not room.get("declined"):   # hung up while still ringing
                    await to_clinician(room["clinician"], {"k": "cancel", "room": code})
            room[role] = None
            await send(room[other], {"k": "left", "role": role})
            if room["patient"] is None and room["doctor"] is None:
                ROOMS.pop(code, None)
            elif role == "patient":
                ROOMS.pop(code, None)     # the call belongs to the patient; it ends with them
    return ws


async def index(_):
    return web.FileResponse(os.path.join(APP_DIR, "index.html"))


def make_app():
    app = web.Application(client_max_size=8 * 1024 * 1024)
    app.add_routes([
        web.get("/api/health", health),
        web.post("/api/signup/start", signup_start),
        web.post("/api/signup/verify", signup_verify),
        web.post("/api/login", login),
        web.post("/api/logout", logout),
        web.get("/api/me", me),
        web.post("/api/link", link),
        web.delete("/api/link", link),
        web.get("/api/my-patients", my_patients),
        web.post("/api/patients/{code}/ask", ask_call),
        web.delete("/api/ask", dismiss_ask),
        web.post("/api/records", post_record),
        web.get("/api/patients/{code}/records", list_records),
        web.get("/api/records/{id}", get_record),
        web.get("/ws", ws_handler),
        web.get("/", index),
        web.static("/", APP_DIR),
    ])
    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    db().close()
    web.run_app(make_app(), host=a.host, port=a.port)
