"""Slow-played run of one clip; element screenshots of the result page at a 400px-wide phone."""
import sys, time, os
from playwright.sync_api import sync_playwright
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "final"); os.makedirs(OUT, exist_ok=True)
CHROME = os.path.expanduser("~/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome")
RATE = 0.1
INIT = """(() => { const R = %s; const p = HTMLMediaElement.prototype.play; HTMLMediaElement.prototype.play = function(){ this.defaultPlaybackRate = R; this.playbackRate = R; return p.apply(this, arguments); }; })()""" % RATE
clip, name, tag = sys.argv[1], sys.argv[2], sys.argv[3]
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=CHROME, headless=True, args=["--use-gl=angle","--use-angle=swiftshader","--enable-unsafe-swiftshader","--ignore-gpu-blocklist","--autoplay-policy=no-user-gesture-required"])
    ctx = b.new_context(viewport={"width":400,"height":860}, device_scale_factor=3, service_workers="block")
    pg = ctx.new_page(); pg.add_init_script(INIT)
    def cpu(route):
        r = route.fetch(); t = r.text(); assert t.count('delegate: "GPU"') == 1
        route.fulfill(response=r, body=t.replace('delegate: "GPU"','delegate: "CPU"'))
    pg.route("http://localhost:8000/", cpu)
    pg.goto("http://localhost:8000/", wait_until="load"); pg.wait_for_timeout(1200)
    pg.set_input_files("#fileInput", {"name": name, "mimeType":"video/webm", "buffer": open(clip,"rb").read()})
    t0 = time.time()
    while time.time()-t0 < 900:
        if pg.evaluate("(() => { const e = document.getElementById('result'); return !!e && !e.hidden && e.offsetParent !== null; })()"): break
        pg.wait_for_timeout(500)
    pg.wait_for_timeout(1500)
    print(tag, "|", pg.inner_text("#heroLabel"), "|", pg.inner_text("#heroFigure"), "|", pg.inner_text("#heroRange").replace("\n"," ")[:260])
    pg.locator("#heroBox").screenshot(path=f"{OUT}/{tag}_hero.png")
    pg.locator("#checks").screenshot(path=f"{OUT}/{tag}_checks.png")
    pg.set_viewport_size({"width":400,"height":4200}); pg.wait_for_timeout(400)
    pg.screenshot(path=f"{OUT}/{tag}_full.png")
    b.close()
