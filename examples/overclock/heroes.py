#!/usr/bin/env python3
"""OVERCLOCK: a hero-shooter parody's hero select (the float model; original characters, mood only).

Four heroes, white silhouettes on black, each a maths joke:
  SIN  damage   WAVE DASH    a lithe ninja, headband tails trailing as a sine wave
  COS  support  PHASE SHIFT  Sin's mirror twin, a quarter beat late, its scarf a cosine
  TAN  damage   ASYMPTOTE    tall and spiky; the spikes shoot off the top of the screen, TO INFINITY
  LOG  tank     SLOW GROWTH  chunky, a log for a shield; it grows logarithmically, so it takes ages
"""
import math, os, sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "space"))
from station import FONT
FONT = dict(FONT, M="101111111101101", V="101101101101010", J="001001001101010", **{"!": "010010010000010", "-": "000000111000000", ".": "000000000000010"})

W, H, K = 96, 64, 4                               # drawn at 4x, then down to 96x64
PI = math.pi


def smooth(t): t = min(max(t, 0.0), 1.0); return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- the heroes (unit: a 22 x 44 box, feet at y = 44)

def wave(d, pts, w, fill=1):
    d.line([(x * K, y * K) for x, y in pts], fill=fill, width=int(w * K), joint="curve")


def sin_hero(d, ox, oy, t, s=1.0, mirror=False, cos=False):
    """A lithe ninja, katana up; headband tails a travelling (co)sine wave behind the head."""
    m = -1 if mirror else 1
    X = lambda x: ox + (11 + m * (x - 11)) * s
    Y = lambda y: oy + y * s
    ph = t * 0.9 + (PI / 2 if cos else 0)
    tail = [(X(8 - k * 1.1), Y(6 + 2.2 * math.sin(k * 0.55 - ph))) for k in range(15)]
    wave(d, tail, 1.6 * s)
    d.ellipse([X(11) * K - 4 * s * K, Y(6) * K - 4 * s * K, X(11) * K + 4 * s * K, Y(6) * K + 4 * s * K], fill=1)
    d.polygon([(X(x) * K, Y(y) * K) for x, y in ((7.5, 10), (14.5, 10), (15, 23), (8, 23))], fill=1)
    wave(d, [(X(14), Y(12)), (X(18), Y(17)), (X(20), Y(14))], 2.4 * s)                    # arm up to the hilt
    if cos: wave(d, [(X(20), Y(43)), (X(20), Y(1))], 1.3 * s)                             # a staff
    else: wave(d, [(X(19.5), Y(15)), (X(23), Y(-2))], 1.3 * s)                            # a katana
    wave(d, [(X(8), Y(12)), (X(5), Y(19)), (X(7), Y(24))], 2.4 * s)
    wave(d, [(X(9), Y(22)), (X(5), Y(32)), (X(2), Y(43))], 3.2 * s)                       # a running stance
    wave(d, [(X(13), Y(22)), (X(16), Y(32)), (X(14), Y(43))], 3.2 * s)


def tan_hero(d, ox, oy, t, spike=0.0, s=1.0):
    """Tall in a flared long coat, pistols out; hair spikes reaching for infinity."""
    X = lambda x: ox + x * s; Y = lambda y: oy + y * s
    for k, (x0, lean) in enumerate(((8, -1.5), (10, -0.5), (12, 0.5), (14, 1.5))):
        top = 2 - 2.5 * (k % 2) - spike * (1.0 + 0.25 * (k % 3))
        d.polygon([(X(x0 - 1.4) * K, Y(5) * K), (X(x0 + 1.4) * K, Y(5) * K), (X(x0 + lean) * K, Y(top) * K)], fill=1)
    d.ellipse([X(7.5) * K, Y(4) * K, X(14.5) * K, Y(11) * K], fill=1)
    d.polygon([(X(x) * K, Y(y) * K) for x, y in ((7, 12), (15, 12), (19, 41), (12.5, 37), (11, 41), (9.5, 37), (3, 41))], fill=1)
    wave(d, [(X(8), Y(14)), (X(2), Y(20)), (X(-2), Y(19))], 2.2 * s)
    wave(d, [(X(14), Y(14)), (X(20), Y(20)), (X(24), Y(19))], 2.2 * s)
    wave(d, [(X(-2), Y(19)), (X(-5), Y(19))], 2.6 * s); wave(d, [(X(24), Y(19)), (X(27), Y(19))], 2.6 * s)
    wave(d, [(X(9), Y(38)), (X(8.5), Y(44))], 2.8 * s); wave(d, [(X(13), Y(38)), (X(13.5), Y(44))], 2.8 * s)


def log_hero(d, ox, oy, t, s=1.0):
    """Chunky: a small head sunk between huge shoulders, short thick legs, a log for a shield."""
    X = lambda x: ox + x * s; Y = lambda y: oy + y * s
    d.ellipse([X(8.5) * K, Y(7) * K, X(13.5) * K, Y(13) * K], fill=1)
    d.polygon([(X(x) * K, Y(y) * K) for x, y in ((-1, 12), (23, 12), (21, 32), (1, 32))], fill=1)
    d.rectangle([X(2) * K, Y(31) * K, X(9) * K, Y(44) * K], fill=1)
    d.rectangle([X(13) * K, Y(31) * K, X(20) * K, Y(44) * K], fill=1)
    d.rounded_rectangle([X(-6) * K, Y(14) * K, X(6) * K, Y(40) * K], radius=5 * s * K, fill=1)   # the log
    for r in (4.5, 3, 1.5):                                                                      # its end grain
        d.ellipse([X(0 - r * 0.9) * K, Y(19 - r) * K, X(0 + r * 0.9) * K, Y(19 + r) * K], outline=0, width=int(0.8 * K))
    for y in (26, 30, 34): d.line([(X(-4.5) * K, Y(y) * K), (X(4.5) * K, Y(y + 1) * K)], fill=0, width=int(0.7 * K))
    d.rectangle([X(7) * K, Y(16) * K, X(15) * K, Y(18) * K], fill=0)                             # a visor slit in the chest plate


HEROES = [("SIN", "DAMAGE", "WAVE DASH"), ("COS", "SUPPORT", "PHASE SHIFT"),
          ("TAN", "DAMAGE", "ASYMPTOTE"), ("LOG", "TANK", "SLOW GROWTH")]


def draw_hero(d, k, ox, oy, t, **kw):
    if k == 0: sin_hero(d, ox, oy, t, **kw)
    elif k == 1: sin_hero(d, ox, oy, t, mirror=True, cos=True, **kw)
    elif k == 2: tan_hero(d, ox, oy, t, **kw)
    else: log_hero(d, ox, oy, t, **kw)


# ---------------------------------------------------------------- text

def text(img, s, x, y, scale=1, val=True):
    for k, ch in enumerate(s):
        g = FONT[ch]
        for r in range(5):
            for c in range(3):
                if g[3 * r + c] == "1":
                    y0, x0 = y + r * scale, x + (4 * k + c) * scale
                    img[max(y0, 0):max(y0 + scale, 0), max(x0, 0):max(x0 + scale, 0)] = val


def centred(img, s, y, scale=1, val=True): text(img, s, (W - (4 * len(s) - 1) * scale) // 2, y, scale, val)


# ---------------------------------------------------------------- the sequence

TITLE, SELECT, INTRO, LINEUP = 0, 14, 26, 26 + 4 * 20
END = LINEUP + 40


def frame(f):
    big = Image.new("1", (W * K, H * K), 0); d = ImageDraw.Draw(big)
    texts = []                                                  # (string, x or None, y, scale, value)
    if f < SELECT:                                              # OVERCLOCK slams in
        s = max(2, round(3 - 1 * smooth(f / 6)))
        texts.append(("OVERCLOCK", None, 32 - 5 * s // 2, s, True))
        if f in (6, 7): d.rectangle([0, 0, W * K, H * K], fill=1); texts[-1] = (texts[-1][0], None, 27, 2, False)
    elif f < INTRO:
        texts.append(("SELECT", None, 18, 2, True)); texts.append(("YOUR HERO", None, 34, 2, True))
    elif f < LINEUP:
        k, g = divmod(f - INTRO, 20)
        name, role, abil = HEROES[k]
        t = g / 20
        if k == 1: t = max(0.0, (g - 5) / 15)                    # COS: a quarter beat late
        x = 96 - 30 * smooth(t / 0.4)                             # slides in from the right
        kw = {}
        if k == 2: kw["spike"] = 0 if g < 9 else (g - 9) ** 1.7 * 0.6
        if k == 3:                                               # LOG: logarithmic growth, so it takes ages
            sc = 0.25 + 0.75 * math.log1p(9 * g / 19) / math.log(10)
            kw["s"] = sc; x = 74 + 11 * (1 - sc); oy = 16 + 44 * (1 - sc)
        else: oy = 16
        draw_hero(d, k, x - 6, oy, f, **kw)
        if g >= 3:
            texts.append((name, 2, 4, 3, True))
            texts.append((role, 2, 24, 1, True))
            if g >= 7: texts.append((abil, 2, 32, 1, True))
            if k == 2 and g >= 12: texts.append(("TO INFINITY", 2, 40, 1, True))
            if k == 1 and g < 5: texts[-1 if g < 7 else -2] = ("...", 2, 4, 3, True)
    else:                                                       # the lineup, a highlight stepping along
        g = f - LINEUP
        for k in range(4):
            draw_hero(d, k, 3 + 23 * k + (3 if k == 3 else 0), 9 if k != 3 else 14, f, **({"s": 0.78} if k == 3 else {}))
        sel = (g // 8) % 4
        texts.append(("PICK", None, 0, 1, True)) if g < 0 else None
        for k, (name, _, _) in enumerate(HEROES):
            texts.append((name, 3 + 23 * k + 5, 57, 1, True))
        texts.append(("SEL", 3 + 23 * sel, -100, 1, True))
    img = np.asarray(big.resize((W, H), Image.BOX).convert("L")) > 127 if False else \
        (np.asarray(big, dtype=np.uint8).reshape(H, K, W, K).mean((1, 3)) > 0.45)
    img = img.copy()
    for s_, x, y, sc, val in texts:
        if y < -50: continue
        if x is None: centred(img, s_, y, sc, val)
        else: text(img, s_, x, y, sc, val)
    if f >= LINEUP:                                             # the selected hero's frame
        g = f - LINEUP; sel = (g // 8) % 4; x0 = 1 + 23 * sel
        img[55, x0:x0 + 22] = True; img[63, x0:x0 + 22] = True
        img[55:64, x0] = True; img[55:64, x0 + 21] = True
        nm = HEROES[sel][0]; img[56:63, x0 + 1:x0 + 21] = True; text(img, nm, x0 + 5, 57, 1, False)
    return img


def xor_cost(img):
    b = np.packbits(img.reshape(8, 8, W).transpose(0, 2, 1), axis=2)[..., 0]
    e = b ^ np.concatenate([np.zeros((8, 1), np.uint8), b[:, :-1]], 1)
    return int((e != 0).sum())


if __name__ == "__main__":
    frs = [frame(f) for f in range(END)]
    cost = [xor_cost(f) for f in frs]
    print(END, "frames; edge bytes per frame: mean", round(sum(cost) / len(cost)), "max", max(cost), "total", sum(cost))
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "heroes-model.gif")
    ims = [Image.fromarray(np.where(f, 255, 0).astype(np.uint8)).resize((288, 192), Image.NEAREST) for f in frs]
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=100, loop=0)
    cols = 10; sel = frs[::max(1, len(frs) // 40)][:40]; rows = (len(sel) + cols - 1) // cols
    sheet = Image.new("L", (cols * 100, rows * 68), 128)
    for i, f in enumerate(sel):
        sheet.paste(Image.fromarray(np.where(f, 255, 0).astype(np.uint8)), ((i % cols) * 100 + 2, (i // cols) * 68 + 2))
    sheet.resize((cols * 200, rows * 136), Image.NEAREST).save(out.replace(".gif", ".png"))
