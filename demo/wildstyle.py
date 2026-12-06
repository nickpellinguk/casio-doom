"""A New York wild style piece, built the way a writer paints one:
sketch the outline stroke by stroke, fill with a fade, add the 3D,
then highlights and sparkles.  Letters are angular strokes with arrow
terminals, tilted and overlapping so they lock together.  Original letterforms.
"""
import math
import numpy as np
from PIL import Image, ImageDraw

SS = 4
# Strokes in letter units (about 15 wide, 24 tall): (points, width, arrow at start, arrow at end)
LETTERS = {
    "H": [([(3, 25), (2, 14), (4, 2)], 4.5, False, True),
          ([(12, 25), (11, 12), (13, -1)], 4.5, False, True),
          ([(-1, 15), (8, 12), (17, 9)], 3.5, False, True)],
    "A": [([(0, 25), (5, 9), (8, -1)], 4.5, False, False),
          ([(8, -1), (12, 12), (14, 25)], 4.5, False, True),
          ([(-3, 18), (6, 15), (12, 13)], 3, True, False)],
    "C": [([(15, 4), (8, 0), (2, 7), (1, 16), (6, 23), (16, 20)], 4.5, True, True)],
    "K": [([(2, 25), (3, 12), (2, 0)], 4.5, False, False),
          ([(15, -2), (4, 13), (16, 25)], 4, True, True)],
}
WORD = "HACK"
PLACE = [(0, 3, -0.10), (16, 0, 0.08), (33, 4, -0.06), (48, 1, 0.10)]   # x, y, shear per letter
PW, PH = 72, 40                                                         # piece box (pixels)


def pts(letter_i, p):
    x0, y0, sh = PLACE[letter_i]
    x, y = p
    return (x0 + 2 + x + sh * (12 - y)) * SS, (y0 + 6 + y) * SS


def stroke_length(points):
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def arrow(d, a, b, w):
    """Arrowhead pointing from a to b, at b."""
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    L, half = 2.6 * w * SS, 1.5 * w * SS
    tip = (b[0] + L * 0.7 * math.cos(ang), b[1] + L * 0.7 * math.sin(ang))
    back = (b[0] - L * 0.3 * math.cos(ang), b[1] - L * 0.3 * math.sin(ang))
    n = (-math.sin(ang), math.cos(ang))
    d.polygon([tip, (back[0] + n[0] * half, back[1] + n[1] * half), (back[0] - n[0] * half, back[1] - n[1] * half)], fill=1)


def letter_mask(i, progress=1.0):
    """Mask of letter i, drawn up to progress (0..1 of its total stroke length).
    Returns (mask, tip) where tip is where the can is (pixels)."""
    im = Image.new("1", (PW * SS, PH * SS), 0); d = ImageDraw.Draw(im)
    strokes = LETTERS[WORD[i]]
    total = sum(stroke_length(s[0]) for s in strokes)
    left = progress * total; tip = None
    for points, w, a0, a1 in strokes:
        P = [pts(i, p) for p in points]
        L = stroke_length(points)
        if left <= 0: break
        frac = min(1.0, left / L); left -= L
        # walk along the polyline to frac
        want = frac * L; drawn = [P[0]]
        for a, b, (pa, pb) in zip(P, P[1:], zip(points, points[1:])):
            seg = math.dist(pa, pb)
            if want >= seg: drawn.append(b); want -= seg
            else:
                t = want / seg; drawn.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)); want = 0; break
        r = w * SS / 2
        for a, b in zip(drawn, drawn[1:]):
            d.line([a, b], fill=1, width=int(w * SS))
        for p in drawn[1:-1]:
            d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=1)     # round the elbows
        # angular cut ends: a square cap, sheared like the letter
        for p in (drawn[0], drawn[-1]):
            d.rectangle([p[0] - r * 0.9, p[1] - r * 0.9, p[0] + r * 0.9, p[1] + r * 0.9], fill=1)
        if frac >= 1:
            if a1: arrow(d, P[-2], P[-1], w * 0.75)
            if a0: arrow(d, P[1], P[0], w * 0.75)
        tip = (drawn[-1][0] / SS, drawn[-1][1] / SS)
    m = np.array(im.convert("L").resize((PW, PH), Image.BOX)) > 100
    return m, tip


def shift(m, dx, dy):
    out = np.zeros_like(m)
    H, W = m.shape
    out[max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = m[max(-dy, 0):H - max(dy, 0), max(-dx, 0):W - max(dx, 0)]
    return out


def dilate(m, r=1):
    out = m.copy()
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            if abs(dx) + abs(dy) <= r + (r > 1): out |= shift(m, dx, dy)
    return out


BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16


def piece(t, f=0, sparkles=True):
    """Render the piece at stage t (beats into the painting).  Returns (ink, paint, tip):
    paint marks every pixel the piece covers, ink is black within it.
      0-12 sketch, 12-16 fill fades in from the top, 16-20 3D grows, 20+ highlights and sparkles."""
    yy, xx = np.mgrid[0:PH, 0:PW]
    ink = np.zeros((PH, PW), bool); paint = np.zeros((PH, PW), bool); tip = None
    sketch = min(1.0, t / 12) * len(WORD)
    fill = np.clip((t - 12) / 4, 0, 1)
    depth = int(np.clip((t - 16) / 4 * 4, 0, 4))
    shine = t >= 20
    for i in range(len(WORD)):
        prog = min(1.0, max(0.0, sketch - i))
        if prog <= 0: break
        m, tp = letter_mask(i, prog)
        if prog < 1 or tip is None: tip = tp if prog < 1 else tip
        ext = np.zeros_like(m)
        for k in range(1, depth + 1): ext |= shift(m, k, k)
        ext &= ~m
        body = m | ext
        halo = dilate(body, 2)
        # letter i covers what is beneath it: white halo, black outline
        paint |= halo
        ink[halo] = False
        ink[dilate(body, 1) & ~body] = True
        # 3D: black with white hatching
        ink[ext] = True
        # face: outline of the stroke, inside fades from light (top) to dark (bottom) as it fills
        edge = m & ~(shift(m, 1, 0) & shift(m, -1, 0) & shift(m, 0, 1) & shift(m, 0, -1))
        level = np.where(abs(yy - 22) < 2, 0.0, np.clip((yy - 6) / (PH - 10), 0, 1) * 0.6)   # fade with a white band
        filled = (yy < fill * PH + 1) & m
        face = np.where(filled, level > BAYER[yy % 4, xx % 4], False)
        ink[m] = face[m] | edge[m]
        if shine:                                                      # highlight: white nick top-left of every stroke
            hl = m & ~shift(m, 1, 1) & shift(m, -1, -1)
            ink[hl & (yy < PH * 0.6)] = False
    if shine and sparkles:                                             # sparkles on the corners, twinkling
        rng = np.random.default_rng(7)
        for j in range(5):
            cx, cy = rng.integers(4, PW - 4), rng.integers(2, PH - 6)
            if (f // 3 + j) % 3: continue
            for k in range(-3, 4):
                for (x, y) in ((cx + k, cy), (cx, cy + k)):
                    if 0 <= x < PW and 0 <= y < PH:
                        paint[y, x] = True; ink[y, x] = abs(k) < 3
            for (x, y) in ((cx - 1, cy - 1), (cx + 1, cy + 1), (cx - 1, cy + 1), (cx + 1, cy - 1)):
                paint[y, x] = True; ink[y, x] = False
    return ink, paint, tip


if __name__ == "__main__":
    ims = []
    for t in (4, 9, 13, 15, 18, 24):
        ink, paint, _ = piece(t)
        a = np.where(paint, ~ink, True).astype(np.uint8) * 255
        ims.append(Image.fromarray(a, "L").resize((PW * 4, PH * 4), Image.NEAREST))
    s = Image.new("L", ((PW * 4 + 8) * len(ims), PH * 4), 128)
    for i, im in enumerate(ims): s.paste(im, (i * (PW * 4 + 8), 0))
    s.save("/tmp/claude-0/piece.png")
