"""06 - printable angle template for the Tier 0 pilot (docs/TIER0-PILOT.md).

Prints the six flexion lines radiating from the knee centre on one A4 landscape sheet.
Angles are defined at the vertex, so they survive being extended: tape the sheet to the board
with the vertex on the marked knee centre, then run a straightedge along each printed line out
to the board edge.

The 10 cm scale bar is there to catch printer scaling - check it with a ruler before use.
A scaled print does not change the angles, but it does move the vertex, so re-mark the centre
from the printed vertex rather than measuring from the page edge.

Usage: ./rom/bin/python src/06_angle_board.py docs/angle-board-a4.pdf
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc

OUT = sys.argv[1] if len(sys.argv) > 1 else "docs/angle-board-a4.pdf"
ANGLES = [0, 30, 60, 90, 105, 120]        # degrees of knee flexion
VERTEX = (13.0, 1.8)                       # cm from the lower-left corner of an A4 landscape sheet
L = 13.5                                   # cm, printed line length

fig = plt.figure(figsize=(11.69, 8.27))    # A4 landscape, inches
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 29.7); ax.set_ylim(0, 21.0); ax.set_aspect('equal'); ax.axis('off')

vx, vy = VERTEX

# thigh reference: from the knee towards the hip
ax.plot([vx, vx - 10.0], [vy, vy], lw=2.0, color='0.35', ls=(0, (6, 3)), zorder=2)
ax.text(vx - 10.2, vy + 0.45, 'THIGH  → towards the hip', ha='left', va='bottom',
        fontsize=10, color='0.35')

for a in ANGLES:
    t = np.radians(a)
    x, y = vx + L*np.cos(t), vy + L*np.sin(t)
    ax.plot([vx, x], [vy, y], lw=1.6, color='black', zorder=3)
    # label just beyond the end of the line
    lx, ly = vx + (L + 1.05)*np.cos(t), vy + (L + 1.05)*np.sin(t)
    ax.text(lx, ly, f'{a}°', ha='center', va='center', fontsize=20, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='black', lw=1.1), zorder=4)

# faint 15-degree ticks for alignment, not for use as targets
for a in range(0, 121, 15):
    if a in ANGLES:
        continue
    t = np.radians(a)
    ax.plot([vx + 3.1*np.cos(t), vx + 3.9*np.cos(t)],
            [vy + 3.1*np.sin(t), vy + 3.9*np.sin(t)], lw=0.8, color='0.6', zorder=1)

ax.add_patch(Arc((vx, vy), 7.0, 7.0, theta1=0, theta2=120, lw=0.8, color='0.6', zorder=1))
ax.plot([vx], [vy], marker='o', ms=9, mfc='white', mec='black', mew=2.0, zorder=5)
ax.text(vx + 0.55, vy - 0.75, 'KNEE CENTRE\nlateral femoral epicondyle',
        ha='left', va='top', fontsize=9.5, fontweight='bold')

# scale bar
sx, sy = 1.2, 16.9
ax.plot([sx, sx + 10.0], [sy, sy], lw=2.2, color='black')
for d in (0, 5, 10):
    ax.plot([sx + d, sx + d], [sy - 0.32, sy + 0.32], lw=2.2, color='black')
ax.text(sx + 5.0, sy + 0.55, 'check this measures exactly 10 cm', ha='center', va='bottom', fontsize=9.5)

ax.text(1.2, 20.4,
        'teleROM Tier 0 - knee flexion angle template\n'
        '0° = shank in line with thigh (full extension)\n'
        'Tape the vertex on the marked knee centre, in the sagittal plane,\n'
        'then extend each line to the board edge with a straightedge.',
        ha='left', va='top', fontsize=11, linespacing=1.7)

fig.savefig(OUT, format='pdf')
print(f"wrote {OUT}  (A4 landscape; vertex at {VERTEX[0]} cm, {VERTEX[1]} cm from the lower-left corner)")
