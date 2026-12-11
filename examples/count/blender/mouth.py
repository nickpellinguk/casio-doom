"""Mouth as a sprite: the rendered face keeps its jaw, cheeks and chin, but the mouth zone is cleared to
smooth dithered skin and the mouth is drawn on top as pixel art, one clear shape per viseme.

A shape is (width, open height, curve, roundness, teeth, lip):
  width   in pixels, corner to corner
  height  rows of black opening below the lip line (0: a closed line)
  curve   corner lift in pixels (+ smile, - frown)
  round   profile exponent of the opening (1 lens-like, <1 rounder/fuller)
  teeth   draw the four front upper teeth along the top of the opening
  lip     closed-line thickness (2 = lips pressed together)
"""
import numpy as np

ANCHOR = (49, 47.5)        # lip line row, midline x (from the neutral render: see find_anchor)
BAYER = np.array([[0, 2], [3, 1]])

SHAPES = {
    "neutral": dict(w=18, h=0, curve=0, round=1.0, teeth=False, lip=1),
    "mm":      dict(w=16, h=0, curve=0, round=1.0, teeth=False, lip=2),
    "f":       dict(w=18, h=2, curve=0, round=1.0, teeth=True, lip=1),
    "ee":      dict(w=24, h=3, curve=1, round=1.0, teeth=True, lip=1),
    "eh":      dict(w=20, h=5, curve=0, round=0.8, teeth=True, lip=1),
    "ah":      dict(w=18, h=8, curve=0, round=0.6, teeth=True, lip=1),
    "oo":      dict(w=8,  h=5, curve=0, round=0.5, teeth=False, lip=1),
    "smile":   dict(w=20, h=0, curve=1.5, round=1.0, teeth=False, lip=1),     # subtle: closed, corners up
    # Meta (Oculus Lipsync) viseme set: one sprite per published viseme
    "sil":     dict(w=18, h=0, curve=0, round=1.0, teeth=False, lip=1),     # silence
    "PP":      dict(w=16, h=0, curve=0, round=1.0, teeth=False, lip=2),     # p b m: lips pressed
    "FF":      dict(w=18, h=2, curve=0, round=1.0, teeth=True, lip=1),      # f v: upper teeth on lower lip
    "TH":      dict(w=18, h=4, curve=0, round=0.8, teeth=True, lip=1, tongue="front"),  # tongue between teeth
    "DD":      dict(w=18, h=3, curve=0, round=0.8, teeth=True, lip=1, tongue="up"),     # t d: tongue up
    "kk":      dict(w=18, h=5, curve=0, round=0.8, teeth=True, lip=1),      # k g: jaw part-open, tongue back
    "CH":      dict(w=13, h=4, curve=0, round=0.3, teeth=True, lip=1),      # ch j sh: lips flared, square
    "SS":      dict(w=22, h=2, curve=0, round=1.0, teeth=True, lip=1),      # s z: teeth together, spread
    "nn":      dict(w=18, h=3, curve=0, round=0.8, teeth=True, lip=1, tongue="up"),     # n l
    "RR":      dict(w=10, h=4, curve=0, round=0.3, teeth=False, lip=1),     # r: corners in, small rounded square
    "aa":      dict(w=18, h=8, curve=0, round=0.6, teeth=True, lip=1),      # car
    "E":       dict(w=20, h=5, curve=0, round=0.8, teeth=True, lip=1),      # bed
    "ih":      dict(w=22, h=3, curve=1, round=1.0, teeth=True, lip=1),      # tip
    "oh":      dict(w=12, h=8, curve=0, round=0.5, teeth=False, lip=1),     # toe
    "ou":      dict(w=8,  h=5, curve=0, round=0.5, teeth=False, lip=1),     # book
    "sad":     dict(w=18, h=0, curve=-3, round=1.0, teeth=False, lip=1),
}


def find_anchor(g):
    """Lip line row and midline from a neutral grey frame (96 x 64)."""
    sub = g[36:62, 36:60]; row = 36 + int(np.argmin(sub.mean(1)))
    return row, 47.5


def sprite(shape, anchor=ANCHOR, size=(64, 96)):
    """(black, white) masks for one mouth shape."""
    s = SHAPES[shape]; y0, cx = anchor; H, W = size
    black = np.zeros(size, bool); white = np.zeros(size, bool)
    half = s["w"] / 2; tops = {}
    for x in range(W):
        u = (x + 0.5 - cx) / half
        if abs(u) > 1: continue
        top = int(round(y0 - s["curve"] * u * u))     # corners rise for a smile
        tops[x] = top
        if s["h"] == 0:
            black[top:top + s["lip"], x] = True; continue
        n = max(1, int(round(s["h"] * (1 - u * u) ** s["round"])))
        if s["teeth"]: n = max(n, 3 if abs(u) < 0.5 else n)   # room for lip line, teeth, lower edge
        black[top:top + n, x] = True
    for x in tops:                                     # join steep curves so the line never breaks
        if x - 1 in tops and abs(tops[x] - tops[x - 1]) > 1:
            lo, hi = sorted((tops[x], tops[x - 1])); black[lo:hi, x] = True
    if s["h"] >= 3:                                    # lower lip: a short dash under the opening
        yl = int(y0 + s["h"] + 1)
        for x in tops:
            if abs((x + 0.5 - cx) / half) < 0.4: black[yl, x] = True
    if s["teeth"]:                                     # four front teeth, one row below the upper lip line
        c = int(np.floor(cx - 0.5))                    # the gap between the two central incisors
        for x in range(c - 5, c + 6):
            if (x - c) % 3 == 0 or x not in tops: continue
            y = tops[x] + 1
            if black[y, x] and black[y + 1, x]: white[y, x] = True
    t = s.get("tongue")                                # tongue: a checker patch under the teeth
    if t and s["h"] >= 3:
        c = int(np.floor(cx - 0.5)); wd = 3 if t == "front" else 2
        for x in range(c - wd, c + wd + 1):
            if x not in tops: continue
            y = tops[x] + (2 if t == "front" else 2)
            for yy in range(y, y + (2 if t == "front" else 1)):
                if black[yy, x] and (x + yy) % 2 == 0: white[yy, x] = True
    return black, white


def zone(anchor=ANCHOR, size=(64, 96), rx=17, up=4, down=14):
    """The patch cleared to plain skin: an oval around the mouth, deeper below for the open jaw."""
    y0, cx = anchor; yy, xx = np.indices(size)
    dy = np.where(yy < y0, (yy - y0) / up, (yy - y0) / down)
    return ((xx + 0.5 - cx) / rx) ** 2 + dy ** 2 <= 1


def apply(out, tone, shape, anchor=ANCHOR, levels=5):
    """Clear the zone to smooth dithered tone (0..1, light = 1) and draw the mouth sprite."""
    z = zone(anchor, out.shape)
    q = np.round(np.round(tone * (levels - 1)) / (levels - 1) * 4)
    dith = ~(np.tile(BAYER, (out.shape[0] // 2, out.shape[1] // 2)) < q)
    out[z] = dith[z]
    b, w = sprite(shape, anchor, out.shape)
    out[b] = True; out[w] = False
    return out
