"""teleROM logo and app icons (2026-12-05).

A person on a chair straightening the knee: thigh along the seat, the knee (green) at the
front edge, the shank swung forward from hanging straight down, and the shaded wedge is the
range the knee moves through. No arm, and the head out of frame, the way the pilot recordings
were filmed. The app draws the same mark inline (the #logoMark symbol in app/index.html),
with the theme's colours instead of these fixed ones.

  rom/bin/python src/40_logo.py        rewrites app/icon-192.png, icon-512.png,
                                       icon-maskable-512.png and apple-touch-icon.png
"""
import os
from playwright.sync_api import sync_playwright
import math
def mark(bg=True, rounded=22, scale=1.0, ink="#f2f1ec", chair="#6f6e69", accent="#2fbd79", bgc="#111110"):
    kx, ky = 38, 44            # knee
    hx = 80                    # hip, on the seat
    L = 38                     # shank
    ext = 30                   # how far the shank has swung forward from hanging straight down
    a = math.radians(90 + ext) # 90 = straight down in screen coordinates
    ax, ay = kx + L*math.cos(a), ky + L*math.sin(a)
    tx, ty = ax - 13, ay - 5   # toe
    R = 30
    wx, wy = kx + R*math.cos(a), ky + R*math.sin(a)
    g = f'''<g transform="translate(50 50) scale({scale}) translate(-50 -50) translate(1 -3)">
  <path d="M{kx} {ky} L{kx} {ky+R} A{R} {R} 0 0 1 {wx:.2f} {wy:.2f} Z" fill="{accent}" fill-opacity=".30"/>
  <line x1="{kx+11}" y1="{ky+6}" x2="{hx+8}" y2="{ky+6}" stroke="{chair}" stroke-width="4" stroke-linecap="round"/>
  <line x1="{kx+14}" y1="{ky+6}" x2="{kx+14}" y2="{ky+48}" stroke="{chair}" stroke-width="4" stroke-linecap="round"/>
  <line x1="{kx}" y1="{ky+12}" x2="{kx}" y2="{ky+L+4}" stroke="{chair}" stroke-width="3" stroke-dasharray="5 4" stroke-linecap="round"/>
  <line x1="{hx}" y1="{ky}" x2="{hx+5}" y2="{ky-36}" stroke="{ink}" stroke-width="7" stroke-linecap="round"/>
  <line x1="{kx}" y1="{ky}" x2="{hx}" y2="{ky}" stroke="{ink}" stroke-width="7" stroke-linecap="round"/>
  <polyline points="{kx},{ky} {ax:.2f},{ay:.2f} {tx:.2f},{ty:.2f}" fill="none" stroke="{ink}" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="{kx}" cy="{ky}" r="8.5" fill="{accent}"/>
</g>'''
    back = f'<rect width="100" height="100" rx="{rounded}" fill="{bgc}"/>' if bg else ""
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">{back}{g}</svg>'
HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(os.path.dirname(HERE), "app")
CHROME = os.path.expanduser("~/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome")
ICONS = [("icon-192.png", 192, dict(scale=0.86, rounded=22)),
         ("icon-512.png", 512, dict(scale=0.86, rounded=22)),
         ("icon-maskable-512.png", 512, dict(scale=0.68, rounded=0)),   # inside the maskable safe zone
         ("apple-touch-icon.png", 180, dict(scale=0.86, rounded=0))]    # iOS rounds the corners itself

if __name__ == "__main__":
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=CHROME, headless=True)
        for name, size, kw in ICONS:
            pg = b.new_page(viewport={"width": size, "height": size})
            svg = mark(**kw).replace("<svg ", '<svg width="%d" height="%d" ' % (size, size), 1)
            pg.set_content('<html><body style="margin:0;background:transparent">' + svg + "</body></html>")
            pg.screenshot(path=os.path.join(APP, name), omit_background=True)
            pg.close()
            print("wrote", name)
        b.close()
