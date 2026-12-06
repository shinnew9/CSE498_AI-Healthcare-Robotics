"""teleROM middle server -- patient and clinician are both clients; this sits between them.

What passes through here is joint coordinates, knee angles and framing verdicts. Never video:
the live picture still goes phone to phone (WebRTC), and this server only introduces the two
phones to each other. That keeps the server small, and it keeps the one thing a patient would
not want stored -- what their room and their body look like -- off it entirely.

  /                         the app itself (teleROM/app), so app and API share one origin
  GET  /api/health          the app checks this to know a server is there
  POST /api/records         a self-measured take: summary + coordinate track
  GET  /api/patients/{code}/records   the clinician's list for one patient (no tracks)
  GET  /api/records/{id}?patient=...  one record with its coordinate track, for replay
  WS   /ws?role=patient               opens a call room; the server answers with its code
  WS   /ws?role=doctor&room=123456    joins that room

In a call the server relays everything between the two sides (connection set-up, and the
patient's frames), keeps the frames, and when the call ends writes them to the patient's
records as one "call" record. The range it saves is worked out here from the same frames
the clinician saw, with the app's own rule: more than 30 measurable frames, or no angle.

Prototype: there are no accounts. A patient code is the key to that patient's records.

Run:  rom/bin/python server/server.py --port 8000     (then open http://localhost:8000/)
"""
import argparse, asyncio, json, os, random, re, sqlite3, time
from aiohttp import web, WSMsgType

HERE = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.environ.get("TELEROM_APP_DIR") or os.path.join(os.path.dirname(HERE), "app")   # override only for testing
DB_PATH = os.path.join(HERE, "data", "telerom.db")
CODE_RE = re.compile(r"^[A-Z0-9]{6}$")
MAX_FRAMES = 12 * 60 * 15          # a quarter of an hour at the app's twelve frames a second


def db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS records(
        id INTEGER PRIMARY KEY AUTOINCREMENT, patient TEXT NOT NULL, at INTEGER NOT NULL,
        src TEXT NOT NULL, ok INTEGER NOT NULL, arc REAL, summary TEXT NOT NULL, frames TEXT NOT NULL)""")
    con.execute("CREATE INDEX IF NOT EXISTS rec_patient ON records(patient, at)")
    return con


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
    if not isinstance(frames, list) or len(frames) > MAX_FRAMES:
        return web.json_response({"error": "bad frames"}, status=400)
    rid = save_record(patient, rec, frames)
    return web.json_response({"id": rid})


async def list_records(req):
    patient = req.match_info["code"]
    if not CODE_RE.match(patient):
        return web.json_response({"error": "bad patient code"}, status=400)
    with db() as con:
        rows = con.execute("SELECT id, summary, length(frames) FROM records WHERE patient=? ORDER BY at",
                           (patient,)).fetchall()
    return web.json_response([{"id": i, **json.loads(s), "hasTrack": n > 2} for i, s, n in rows])


async def get_record(req):
    rid, patient = req.match_info["id"], req.query.get("patient", "")
    with db() as con:
        row = con.execute("SELECT summary, frames FROM records WHERE id=? AND patient=?",
                          (rid, patient)).fetchone()
    if not row:
        return web.json_response({"error": "not found"}, status=404)
    return web.json_response({"id": int(rid), **json.loads(row[0]), "frames": json.loads(row[1])})


# ---------- live calls over WebSocket ----------
ROOMS = {}   # code -> {"patient": ws, "doctor": ws, "frames": [], "warn": 0, "started": ms, "saved": bool, "pcode": str}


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
    if role == "patient":
        code = new_room_code()
        pcode = req.query.get("patient", "")
        ROOMS[code] = {"patient": ws, "doctor": None, "frames": [], "warn": 0, "started": 0,
                       "saved": False, "pcode": pcode if CODE_RE.match(pcode) else None}
        await send(ws, {"k": "room", "code": code})
    elif role == "doctor":
        code = req.query.get("room", "")
        room = ROOMS.get(code)
        if not room or room["doctor"] is not None:
            await send(ws, {"k": "error", "why": "No call with that code is waiting."})
            await ws.close()
            return ws
        room["doctor"] = ws
        await send(room["patient"], {"k": "peer"})
        await send(ws, {"k": "joined"})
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
