#!/usr/bin/env python
"""Two slide figures explaining what the viewpoint study actually did.

Written after the 2026-12-02 presentation, where the phrase "simulated camera"
was read as a game engine: a virtual room with a camera placed in it. The method
is fine; the name is not. These two figures replace the name with the thing.

  figure 1 -- the five steps, left to right, with the misreading named and
              dismissed in one line at the top.
  figure 2 -- the three faults the method cannot express, each against what
              really happens on video, and why that argues FOR the capture gate.

Every line of text is wrapped against the real font metrics (PIL reads the same
DejaVu files cairosvg renders with), because SVG does no wrapping of its own and
a line that runs past the edge of a card is the sort of thing that gets noticed
on a projector and nowhere else.

Output: SVG (editable, vector) and PNG (droppable into a slide) in docs/figures/.
Usage:  rom/bin/python src/33_reprojection_figures.py
"""
import math
import os
import subprocess

from PIL import ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "docs", "figures")
os.makedirs(OUT, exist_ok=True)

W, H = 1600, 900
INK, MUTE, LINE = "#111110", "#6c6c66", "#d8d8d2"
PAPER, PANEL = "#ffffff", "#f6f6f4"
OK, BAD, WARN = "#0d6b40", "#8f1d1d", "#8a5500"
SANS = "'DejaVu Sans',Verdana,Helvetica,sans-serif"
MONO = "'DejaVu Sans Mono',monospace"
FONTS = "/usr/share/fonts/truetype/dejavu"
_cache = {}


def _font(size, weight, family):
    f = ("DejaVuSansMono.ttf" if family == MONO else
         "DejaVuSans-Bold.ttf" if weight == "700" else "DejaVuSans.ttf")
    key = (f, round(size))
    if key not in _cache:
        _cache[key] = ImageFont.truetype(os.path.join(FONTS, f), round(size))
    return _cache[key]


def width_of(s, size, weight="400", family=SANS):
    return _font(size, weight, family).getlength(s)


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=15, fill=MUTE, weight="400", family=SANS, anchor="start"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{esc(s)}</text>')


def wrap(s, max_px, size, weight="400", family=SANS):
    """Greedy wrap against real glyph widths. Never returns an overlong line
    unless a single word is itself too wide, which would be a wording problem."""
    out, cur = [], ""
    for word in s.split():
        trial = (cur + " " + word).strip()
        if cur and width_of(trial, size, weight, family) > max_px:
            out.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        out.append(cur)
    return out


def block(x, y, s, max_px, size=15, fill=MUTE, lh=None, weight="400",
          family=SANS, anchor="start"):
    lh = lh or size * 1.45
    rows = wrap(s, max_px, size, weight, family)
    return "\n".join(text(x, y + i * lh, r, size=size, fill=fill, weight=weight,
                          family=family, anchor=anchor)
                     for i, r in enumerate(rows))


def card(x, y, w, h, fill=PAPER, stroke=LINE, rx=12, sw=1.4):
    return (f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{h}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')


def head(title, sub):
    return (text(60, 78, title, size=38, fill=INK, weight="700") + "\n" +
            block(60, 116, sub, W - 140, size=19, fill=MUTE))


def svg(body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
            f'width="{W}" height="{H}">' + "\n".join(body) + "</svg>")


# --------------------------------------------------------------- glyphs
def g_person(cx, cy):
    """A seated figure with its joints marked, and a depth camera looking at it."""
    j = [(cx - 34, cy - 44), (cx - 28, cy - 4), (cx + 14, cy + 4), (cx + 20, cy + 44)]
    p = " ".join(f"{a},{b}" for a, b in j)
    s = [f'<polyline points="{p}" fill="none" stroke="{INK}" stroke-width="3.4" '
         f'stroke-linecap="round" stroke-linejoin="round"/>']
    s += [f'<circle cx="{a}" cy="{b}" r="5.4" fill="{OK}"/>' for a, b in j]
    s += [f'<circle cx="{cx - 40}" cy="{cy - 66}" r="11" fill="none" stroke="{INK}" '
          f'stroke-width="2.8"/>']
    s += [f'<rect x="{cx + 52}" y="{cy - 22}" width="42" height="30" rx="5" fill="none" '
          f'stroke="{MUTE}" stroke-width="2.4"/>',
          f'<circle cx="{cx + 73}" cy="{cy - 7}" r="7.5" fill="none" stroke="{MUTE}" '
          f'stroke-width="2.4"/>',
          f'<path d="M{cx + 50} {cy - 7} L{cx + 28} {cy - 7}" stroke="{MUTE}" stroke-width="2" '
          f'stroke-dasharray="4 4"/>']
    return "\n".join(s)


def g_angle(cx, cy, label="θ", col=OK):
    """Hip, knee, ankle, with the angle marked at the knee."""
    hip, knee, ank = (cx - 40, cy - 40), (cx - 6, cy + 8), (cx + 42, cy + 24)
    s = [f'<polyline points="{hip[0]},{hip[1]} {knee[0]},{knee[1]} {ank[0]},{ank[1]}" '
         f'fill="none" stroke="{INK}" stroke-width="3.4" stroke-linecap="round" '
         f'stroke-linejoin="round"/>',
         f'<path d="M{knee[0] - 20} {knee[1] - 28} A 34 34 0 0 1 {knee[0] + 26} {knee[1] - 15}" '
         f'fill="none" stroke="{col}" stroke-width="2.6"/>']
    s += [f'<circle cx="{a}" cy="{b}" r="5.6" fill="{col}"/>' for a, b in (hip, knee, ank)]
    s += [text(knee[0] + 3, knee[1] - 36, label, size=18, fill=col, weight="700", anchor="middle")]
    return "\n".join(s)


def g_turn(cx, cy):
    """Looking down from above: the body at the centre, the views around it."""
    s = [f'<circle cx="{cx}" cy="{cy}" r="50" fill="none" stroke="{LINE}" stroke-width="1.6" '
         f'stroke-dasharray="3 5"/>',
         f'<circle cx="{cx}" cy="{cy}" r="8" fill="{INK}"/>']
    for k in range(18):
        a = math.radians(k * 20 - 90)
        x1, y1 = cx + 43 * math.cos(a), cy + 43 * math.sin(a)
        x2, y2 = cx + 55 * math.cos(a), cy + 55 * math.sin(a)
        col = OK if k == 0 else MUTE
        s.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                 f'stroke="{col}" stroke-width="{3.2 if k == 0 else 1.6}" stroke-linecap="round"/>')
    s.append(f'<path d="M{cx + 62} {cy - 24} A 66 66 0 0 1 {cx + 62} {cy + 26}" fill="none" '
             f'stroke="{INK}" stroke-width="2.4"/>')
    s.append(f'<path d="M{cx + 57} {cy + 18} L{cx + 63} {cy + 29} L{cx + 51} {cy + 29} Z" '
             f'fill="{INK}"/>')
    return "\n".join(s)


def g_pinhole(cx, cy):
    """A pinhole: two joints at different depths, through one point, onto a plane."""
    eye = (cx + 52, cy)
    plane = cx - 26
    s = [f'<line x1="{plane}" y1="{cy - 54}" x2="{plane}" y2="{cy + 54}" '
         f'stroke="{INK}" stroke-width="2.8"/>',
         f'<circle cx="{eye[0]}" cy="{eye[1]}" r="5" fill="{INK}"/>']
    for (px, py), col in (((cx - 84, cy - 46), OK), ((cx - 84, cy + 46), MUTE)):
        t = (eye[0] - plane) / (eye[0] - px)
        iy = eye[1] + (py - eye[1]) * t
        s += [f'<line x1="{px}" y1="{py}" x2="{eye[0]}" y2="{eye[1]}" stroke="{col}" '
              f'stroke-width="1.8" stroke-dasharray="4 4"/>',
              f'<circle cx="{px}" cy="{py}" r="5.4" fill="{col}"/>',
              f'<circle cx="{plane}" cy="{iy:.1f}" r="4.6" fill="{col}"/>']
    s.append(text(cx - 4, cy + 78, "x / z", size=17, fill=INK, weight="700",
                  family=MONO, anchor="middle"))
    return "\n".join(s)


def g_compare(cx, cy):
    """One knee, two shanks: the true angle and the one the flat view gives."""
    hip, knee = (cx - 44, cy - 44), (cx - 8, cy + 4)
    true_a, seen_a = (cx + 44, cy + 20), (cx + 38, cy - 20)
    return "\n".join([
        f'<line x1="{hip[0]}" y1="{hip[1]}" x2="{knee[0]}" y2="{knee[1]}" stroke="{INK}" '
        f'stroke-width="3.4" stroke-linecap="round"/>',
        f'<line x1="{knee[0]}" y1="{knee[1]}" x2="{true_a[0]}" y2="{true_a[1]}" stroke="{OK}" '
        f'stroke-width="3.4" stroke-linecap="round"/>',
        f'<line x1="{knee[0]}" y1="{knee[1]}" x2="{seen_a[0]}" y2="{seen_a[1]}" stroke="{WARN}" '
        f'stroke-width="3.4" stroke-linecap="round" stroke-dasharray="7 4"/>',
        f'<path d="M{true_a[0] - 4} {true_a[1] - 4} A 48 48 0 0 0 {seen_a[0] - 2} {seen_a[1] + 5}" '
        f'fill="none" stroke="{BAD}" stroke-width="2.2"/>',
        f'<circle cx="{hip[0]}" cy="{hip[1]}" r="5.4" fill="{INK}"/>',
        f'<circle cx="{knee[0]}" cy="{knee[1]}" r="5.4" fill="{INK}"/>',
        text(cx + 54, cy + 40, "true", size=14, fill=OK, weight="700", family=MONO),
        text(cx + 46, cy - 28, "seen", size=14, fill=WARN, weight="700", family=MONO)])


# --------------------------------------------------------------- figure 1
def figure_one():
    steps = [
        (g_person, "Real measurements",
         "Twenty-five joint positions per frame, in three dimensions, in metres, "
         "measured on a real person by a depth camera."),
        (g_angle, "The true angle",
         "Three points in three dimensions is plain geometry. Nothing is estimated. "
         "This is the reference everything else is compared with."),
        (g_turn, "Turn the skeleton",
         "Rotate every joint about a vertical axis through the spine. Turning the body "
         "is the same as walking the camera around it."),
        (g_pinhole, "Divide by distance",
         "Further away lands nearer the middle of the picture. Two divisions, and that "
         "is the whole camera. No image is drawn."),
        (g_compare, "Measure and compare",
         "Take the angle again from the flattened points. How far it sits from the true "
         "one is the cost of filming from that side."),
    ]
    x0, gap = 50, 16
    cw = (W - 2 * x0 - 4 * gap) / 5
    cy, ch, pad = 268, 420, 22
    s = [f'<rect width="{W}" height="{H}" fill="{PAPER}"/>',
         head("“Simulated camera” is the wrong name for this",
              "There is no virtual space, no model of a person, and no rendered picture. "
              "Not one pixel is ever made.")]

    # the misreading, named once and dismissed
    s += [card(60, 158, W - 120, 86, fill=PANEL, stroke=LINE),
          f'<circle cx="104" cy="201" r="17" fill="none" stroke="{BAD}" stroke-width="2.6"/>',
          f'<path d="M96 193 L112 209 M112 193 L96 209" stroke="{BAD}" stroke-width="2.6" '
          f'stroke-linecap="round"/>',
          text(138, 192, "What the name sounds like", size=16, fill=BAD, weight="700"),
          text(138, 219, "a three-dimensional room built in a game engine, a model of a person "
                         "standing in it, a camera object, frames rendered out.",
               size=16, fill=MUTE)]

    for i, (glyph, title, body) in enumerate(steps):
        x = x0 + i * (cw + gap)
        s.append(card(x, cy, cw, ch))
        s.append(f'<circle cx="{x + 28:.1f}" cy="{cy + 30}" r="13" fill="{INK}"/>')
        s.append(text(x + 28, cy + 35, str(i + 1), size=14, fill=PAPER, weight="700",
                      family=MONO, anchor="middle"))
        s.append(glyph(x + cw / 2, cy + 142))
        s.append(block(x + pad, cy + 252, title, cw - 2 * pad, size=19, fill=INK, weight="700"))
        s.append(block(x + pad, cy + 292, body, cw - 2 * pad, size=14.5, fill=MUTE, lh=21))
        if i < 4:
            ax = x + cw + gap / 2
            s.append(f'<path d="M{ax - 6:.1f} {cy + 142} L{ax + 6:.1f} {cy + 142}" '
                     f'stroke="{MUTE}" stroke-width="2"/>')
            s.append(f'<path d="M{ax + 1:.1f} {cy + 137} L{ax + 7:.1f} {cy + 142} '
                     f'L{ax + 1:.1f} {cy + 147} Z" fill="{MUTE}"/>')

    s += [f'<line x1="60" y1="752" x2="60" y2="852" stroke="{OK}" stroke-width="4"/>',
          block(80, 788, "I did not simulate a person. I took joint positions that were really "
                         "measured in three dimensions, and worked out what those same joints "
                         "would look like to a camera standing somewhere else.",
                W - 160, size=21, fill=INK, weight="700", lh=30),
          text(80, 846, "The movement is real. Only the side it is seen from was chosen.",
               size=18, fill=MUTE)]
    return svg(s)


# --------------------------------------------------------------- figure 2 glyphs
def g_offedge(cx, cy):
    """A joint sitting outside the picture."""
    x, y, w, h = cx - 86, cy - 58, 172, 116
    return "\n".join([
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="none" '
        f'stroke="{INK}" stroke-width="2.6"/>',
        f'<polyline points="{cx - 40},{cy - 34} {cx - 6},{cy + 14} {cx + 42},{cy + 70}" '
        f'fill="none" stroke="{INK}" stroke-width="3.4" stroke-linecap="round" '
        f'stroke-linejoin="round"/>',
        f'<circle cx="{cx - 40}" cy="{cy - 34}" r="5.6" fill="{OK}"/>',
        f'<circle cx="{cx - 6}" cy="{cy + 14}" r="5.6" fill="{OK}"/>',
        f'<circle cx="{cx + 42}" cy="{cy + 70}" r="7" fill="{BAD}"/>',
        text(cx + 56, cy + 75, "ankle", size=14, fill=BAD, weight="700", family=MONO)])


def g_merged(cx, cy):
    """Both leg traces landing on the one leg that can be seen."""
    return "\n".join([
        f'<polyline points="{cx - 34},{cy - 46} {cx - 6},{cy + 4} {cx + 40},{cy + 30}" '
        f'fill="none" stroke="{LINE}" stroke-width="16" stroke-linecap="round" '
        f'stroke-linejoin="round"/>',
        f'<polyline points="{cx - 37},{cy - 48} {cx - 9},{cy + 2} {cx + 37},{cy + 28}" '
        f'fill="none" stroke="{OK}" stroke-width="2.8" stroke-linecap="round" '
        f'stroke-linejoin="round"/>',
        f'<polyline points="{cx - 31},{cy - 44} {cx - 3},{cy + 6} {cx + 43},{cy + 32}" '
        f'fill="none" stroke="{BAD}" stroke-width="2.8" stroke-linecap="round" '
        f'stroke-linejoin="round"/>',
        text(cx + 54, cy + 24, "left", size=14, fill=OK, weight="700", family=MONO),
        text(cx + 54, cy + 44, "right", size=14, fill=BAD, weight="700", family=MONO)])


def g_badhip(cx, cy):
    """The hip marker sitting on the thigh, with the torso cut off."""
    return "\n".join([
        f'<line x1="{cx - 88}" y1="{cy - 50}" x2="{cx + 88}" y2="{cy - 50}" stroke="{BAD}" '
        f'stroke-width="2.6" stroke-dasharray="7 5"/>',
        text(cx + 88, cy - 60, "top of frame", size=13, fill=BAD, family=MONO, anchor="end"),
        f'<polyline points="{cx - 26},{cy - 82} {cx - 14},{cy - 18} {cx + 6},{cy + 20} '
        f'{cx + 36},{cy + 62}" fill="none" stroke="{LINE}" stroke-width="3.4" '
        f'stroke-linecap="round" stroke-linejoin="round"/>',
        f'<circle cx="{cx - 14}" cy="{cy - 18}" r="7" fill="{BAD}"/>',
        text(cx + 2, cy - 20, "hip?", size=14, fill=BAD, weight="700", family=MONO),
        f'<circle cx="{cx + 6}" cy="{cy + 20}" r="5.6" fill="{OK}"/>',
        f'<circle cx="{cx + 36}" cy="{cy + 62}" r="5.6" fill="{OK}"/>'])


def figure_two():
    cols = [
        (g_offedge, "A joint can never leave the picture",
         "Every joint is handed over, so the whole swing is always visible.",
         "On video the ankle leaves the frame at the bent end and the knee leaves it at "
         "the straight end. The arc goes with them."),
        (g_merged, "The two legs can never be mixed up",
         "Left and right are labelled in the data. They cannot be confused.",
         "Filmed from the side the legs overlap, and the estimator puts both of them in "
         "the same place for most of a take."),
        (g_badhip, "A joint is never in the wrong place",
         "The positions are measurements, not guesses. There is nothing to get wrong.",
         "With the torso out of shot the hip marker lands somewhere on the thigh, and the "
         "angle is built on top of that."),
    ]
    x0, gap = 60, 20
    cw = (W - 2 * x0 - 2 * gap) / 3
    cy, ch, pad = 180, 480, 26
    s = [f'<rect width="{W}" height="{H}" fill="{PAPER}"/>',
         head("What re-projection cannot see",
              "Because no picture is ever made, the joints arrive already correct — so the "
              "only thing the study can measure is the geometry of a bad angle.")]
    for i, (glyph, title, cannot, really) in enumerate(cols):
        x = x0 + i * (cw + gap)
        s.append(card(x, cy, cw, ch))
        s.append(glyph(x + cw / 2, cy + 112))
        s.append(block(x + pad, cy + 224, title, cw - 2 * pad, size=21, fill=INK, weight="700"))
        s.append(text(x + pad, cy + 268, "IN THE STUDY", size=12.5, fill=MUTE, weight="700",
                      family=MONO))
        s.append(block(x + pad, cy + 296, cannot, cw - 2 * pad, size=15, fill=MUTE, lh=22))
        s.append(f'<line x1="{x + pad:.1f}" y1="{cy + 352}" x2="{x + cw - pad:.1f}" '
                 f'y2="{cy + 352}" stroke="{LINE}" stroke-width="1.4"/>')
        s.append(text(x + pad, cy + 384, "ON REAL VIDEO", size=12.5, fill=BAD, weight="700",
                      family=MONO))
        s.append(block(x + pad, cy + 412, really, cw - 2 * pad, size=15, fill=INK, lh=22))

    s += [f'<line x1="60" y1="712" x2="60" y2="852" stroke="{OK}" stroke-width="4"/>',
          text(80, 748, "All three run the same way, so the study is optimistic by construction.",
               size=22, fill=INK, weight="700"),
          block(80, 788, "Its error against viewing angle is a floor, not an estimate: it is what "
                         "you would get if the joints were found perfectly.",
                W - 160, size=18, fill=MUTE, lh=26),
          block(80, 834, "That is the argument for refusing a recording rather than reporting it "
                         "— the capture check matters more in reality than the study could "
                         "show.", W - 160, size=18, fill=MUTE, lh=26)]
    return svg(s)


if __name__ == "__main__":
    for name, body in (("reprojection-what-it-is", figure_one()),
                       ("reprojection-blind-spots", figure_two())):
        p = os.path.join(OUT, name + ".svg")
        with open(p, "w", encoding="utf-8") as f:
            f.write(body)
        png = os.path.join(OUT, name + ".png")
        subprocess.run(["cairosvg", p, "-o", png, "--output-width", "3200",
                        "--output-height", "1800"], check=True)
        print(name, os.path.getsize(p), "svg |", os.path.getsize(png), "png")
