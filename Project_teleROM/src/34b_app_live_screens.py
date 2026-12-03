"""Slow-played run; freezes the video on frames where the band shows a wanted line and photographs the screen."""
import sys, time, os
from playwright.sync_api import sync_playwright
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "final"); os.makedirs(OUT, exist_ok=True)
CHROME = os.path.expanduser("~/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome")
RATE = 0.1
INIT = """(() => { const R = %s; const p = HTMLMediaElement.prototype.play; HTMLMediaElement.prototype.play = function(){ this.defaultPlaybackRate = R; this.playbackRate = R; return p.apply(this, arguments); }; })()""" % RATE
clip, name, tag, want = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
times = [float(x) for x in sys.argv[5].split(",")]
STATE = "(() => { const v = document.getElementById('video'); return { line: document.getElementById('alertLine').textContent, t: v ? v.currentTime : -1, ended: v ? v.ended : true, res: (() => { const e = document.getElementById('result'); return !!e && !e.hidden && e.offsetParent !== null; })() }; })()"
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=CHROME, headless=True, args=["--use-gl=angle","--use-angle=swiftshader","--enable-unsafe-swiftshader","--ignore-gpu-blocklist","--autoplay-policy=no-user-gesture-required"])
    ctx = b.new_context(viewport={"width":452,"height":940}, device_scale_factor=2, service_workers="block")
    pg = ctx.new_page(); pg.add_init_script(INIT)
    def cpu(route):
        r = route.fetch(); t = r.text(); assert t.count('delegate: "GPU"') == 1
        route.fulfill(response=r, body=t.replace('delegate: "GPU"','delegate: "CPU"'))
    pg.route("http://localhost:8000/", cpu)
    pg.goto("http://localhost:8000/", wait_until="load"); pg.wait_for_timeout(1200)
    pg.set_input_files("#fileInput", {"name": name, "mimeType":"video/webm", "buffer": open(clip,"rb").read()})
    t0 = time.time(); k = 0
    while time.time()-t0 < 600 and k < len(times):
        s = pg.evaluate(STATE)
        if s["res"] or s["ended"]: break
        if s["t"] >= times[k] and s["line"].startswith(want):
            pg.evaluate("document.getElementById('video').pause()"); pg.wait_for_timeout(700)
            s2 = pg.evaluate(STATE)
            if s2["line"].startswith(want):
                pg.screenshot(path=f"{OUT}/{tag}_{k}.png"); print(tag, k, round(s2["t"],2), s2["line"]); k += 1
            pg.evaluate("document.getElementById('video').play()")
        pg.wait_for_timeout(120)
    b.close()
