"""Slow-played run of one clip through the real app; saves every frame's landmarks and the app's verdict."""
import sys, time, os, json
from playwright.sync_api import sync_playwright
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, os.environ.get("OUT","dump")); os.makedirs(OUT, exist_ok=True)
CHROME = os.path.expanduser("~/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome")
RATE = 0.1
INIT = """(() => { const R = %s; const p = HTMLMediaElement.prototype.play; HTMLMediaElement.prototype.play = function(){ this.defaultPlaybackRate = R; this.playbackRate = R; return p.apply(this, arguments); }; })()""" % RATE
A = 'frames.push({ t: mediaTime, L: leg(lms,"L",W,H), R: leg(lms,"R",W,H) });'
B = 'try { r = measure(frames, dims.W, dims.H); }'
clip, name = sys.argv[1], sys.argv[2]; tag = os.path.splitext(os.path.basename(clip))[0]
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=CHROME, headless=True, args=["--use-gl=angle","--use-angle=swiftshader","--enable-unsafe-swiftshader","--ignore-gpu-blocklist","--autoplay-policy=no-user-gesture-required"])
    ctx = b.new_context(viewport={"width":400,"height":860}, device_scale_factor=1, service_workers="block")
    pg = ctx.new_page(); pg.add_init_script(INIT)
    def cpu(route):
        r = route.fetch(); t = r.text()
        assert t.count('delegate: "GPU"') == 1 and t.count(A) == 1 and t.count(B) == 1
        t = t.replace('delegate: "GPU"','delegate: "CPU"')
        t = t.replace(A, A + ' (window.__raw = window.__raw || []).push({t: mediaTime, W, H, lm: lms.map(q => [q.x, q.y, q.visibility])});')
        t = t.replace(B, 'try { r = measure(frames, dims.W, dims.H); window.__r = r; }')
        route.fulfill(response=r, body=t)
    pg.route("http://localhost:8000/", cpu)
    pg.goto("http://localhost:8000/", wait_until="load"); pg.wait_for_timeout(1200)
    pg.set_input_files("#fileInput", {"name": name, "mimeType":"video/webm", "buffer": open(clip,"rb").read()})
    t0 = time.time()
    while time.time()-t0 < 900:
        if pg.evaluate("(() => { const e = document.getElementById('result'); return !!e && !e.hidden && e.offsetParent !== null; })()"): break
        pg.wait_for_timeout(500)
    pg.wait_for_timeout(1000)
    raw = pg.evaluate("window.__raw || []")
    r = pg.evaluate("(() => { const r = window.__r || {}; const o = {}; for (const k in r) if (typeof r[k] !== 'object') o[k] = r[k]; return o; })()")
    hero = pg.inner_text("#heroLabel") + " | " + pg.inner_text("#heroFigure") + " | " + pg.inner_text("#heroRange").replace("\n"," ")[:200]
    json.dump({"tag": tag, "hero": hero, "r": r, "raw": raw}, open(f"{OUT}/{tag}.json","w"))
    print(tag, "|", hero, "| frames", len(raw))
    b.close()
