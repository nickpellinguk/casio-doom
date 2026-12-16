#!/usr/bin/env python3
"""OVERCALC: the battle (the float model). First person, down a corridor:

  WAVE 1    abacus footsoldiers march up on little legs, beads clacking, and fire digits at you;
            your gun is a calculator: it fires + signs, its muzzle flash an =; shot, they burst into beads
  BOSS      a giant slide rule: its slide shunts in and out, the cursor's hairline sweeps, and it fires
            doubling volleys (1 2 4 8: multiplying is what it does) until it snaps in two
  CALCULATED.

HUD: a battery for health, a seven-digit score, AMMO 9.99E99.
"""
import math, os, sys
import numpy as np
from PIL import Image, ImageDraw
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from heroes import FONT, smooth, xor_cost

W, H, K = 96, 64, 4
HOR, VX = 24, 48                                  # horizon row, vanishing column
PI = math.pi


class Canvas:
    def __init__(self):
        self.big = Image.new("1", (W * K, H * K), 0); self.d = ImageDraw.Draw(self.big); self.ov = []

    def line(self, pts, w=1, c=1): self.d.line([(x * K, y * K) for x, y in pts], fill=c, width=max(1, int(w * K)))
    def rect(self, x0, y0, x1, y1, c=1, w=None):
        if w: self.d.rectangle([x0 * K, y0 * K, x1 * K, y1 * K], outline=c, width=int(w * K))
        else: self.d.rectangle([x0 * K, y0 * K, x1 * K, y1 * K], fill=c)
    def disc(self, x, y, r, c=1): self.d.ellipse([(x - r) * K, (y - r) * K, (x + r) * K, (y + r) * K], fill=c)
    def glyph(self, ch, x, y, s, c=1):               # a FONT letter, s pixels a cell, top-left x, y
        g = FONT[ch]
        for r in range(5):
            for q in range(3):
                if g[3 * r + q] == "1": self.rect(x + q * s, y + r * s, x + (q + 1) * s - 1 / K, y + (r + 1) * s - 1 / K, c)
    def text(self, s, x, y, sc=1, c=True): self.ov.append((s, x, y, sc, c))

    def image(self):
        img = np.asarray(self.big, dtype=np.uint8).reshape(H, K, W, K).mean((1, 3)) > 0.45
        img = img.copy()
        for s, x, y, sc, c in self.ov:
            if x is None: x = (W - (4 * len(s) - 1) * sc) // 2
            for k, ch in enumerate(s):
                g = FONT[ch]
                for r in range(5):
                    for q in range(3):
                        if g[3 * r + q] == "1":
                            y0, x0 = y + r * sc, x + (4 * k + q) * sc
                            if 0 <= y0 < H and 0 <= x0 < W: img[y0:y0 + sc, x0:x0 + sc] = c
        return img


def ground(z):                                    # screen row of the floor at depth z (eye 10 up)
    return HOR + 40 / z


def corridor(cv, f):
    """Two floor edges to the vanishing point, the wall tops, and three floor bars scrolling past."""
    for x in (-40, 136): cv.line([(VX, HOR), (x, H + 20)])
    cv.line([(0, HOR - 12), (VX - 22, HOR - 1)]); cv.line([(W, HOR - 12), (VX + 22, HOR - 1)])
    for k in range(3):
        z = 1.6 * 2.2 ** (k + 1 - ((f * 0.05) % 1))
        y = ground(z)
        if y < H: cv.line([(VX - 110 / z, y), (VX + 110 / z, y)], w=0.5)


# ---------------------------------------------------------------- the enemies

def abacus(cv, x, y, s, t, burst=None):
    """An abacus footsoldier, feet at (x, y), s pixels a unit (it is 10 x 15 units); beads clack."""
    if burst is not None:                                   # shot: the beads fly apart
        rng = np.random.default_rng(int(x * 7) + 3)
        for k in range(14):
            a, v = rng.uniform(0, 2 * PI), rng.uniform(0.6, 1.4)
            bx, by = x + math.cos(a) * v * burst * 3 * s, y - 9 * s + math.sin(a) * v * burst * 3 * s + burst ** 2 * s * 0.8
            cv.disc(bx, by, max(0.5, 0.7 * s))
        return
    top = y - 15 * s
    cv.rect(x - 5 * s, top, x + 5 * s, top + 9 * s, w=max(0.5, 0.9 * s / 1.2))     # the frame
    for r in range(3):
        ry = top + (2.2 + 2.3 * r) * s
        cv.line([(x - 5 * s, ry), (x + 5 * s, ry)], w=max(0.25, 0.25 * s))
        shift = (math.sin(t * 0.9 + r * 1.7) > 0) * 2.2
        for b in range(3):
            cv.disc(x + (-3.4 + b * 1.4 + shift) * s, ry, 0.75 * s)
    step = math.sin(t * 0.8) * 1.8                          # little legs, marching
    cv.line([(x - 2 * s, top + 9 * s), (x - 2 * s + step * s, y)], w=max(0.5, 0.8 * s))
    cv.line([(x + 2 * s, top + 9 * s), (x + 2 * s - step * s, y)], w=max(0.5, 0.8 * s))


def slide_rule(cv, cx, cy, s, t, snap=None, hit=False):
    """The boss: two white stocks with the slide between (shunting), black log-scale ticks, a cursor
    with its hairline; hit, it flashes black; snapped, two halves tumble away."""
    L, h = 15 * s, 2.2 * s
    def piece(ox, oy, ang, x0, x1, slide):
        ca, sa = math.cos(ang), math.sin(ang)
        R = lambda px, py: ((cx + ox + px * ca - py * sa) * K, (cy + oy + px * sa + py * ca) * K)
        for (a_, b_, c_) in ((-1.5 * h, -0.55 * h, 0), (0.55 * h, 1.5 * h, 0), (-0.45 * h, 0.45 * h, slide)):
            lo, hi = max(x0, -L + c_), min(x1, L + c_)
            if lo >= hi: continue
            cv.d.polygon([R(lo, a_), R(hi, a_), R(hi, b_), R(lo, b_)], fill=0 if hit else 1)
            for n in range(1, 11):                                   # a log scale: 1 .. 10
                px = -L + c_ + 2 * L * math.log10(n) * 0.92 + 0.04 * L
                if lo < px < hi:
                    yy = b_ if a_ < 0 else a_
                    cv.d.line([R(px, yy), R(px, yy - 0.45 * h if a_ < 0 else yy + 0.45 * h)], fill=1 if hit else 0, width=max(1, int(0.5 * s * K)))
    slide = 6 * s * math.sin(t * 0.35)
    if snap is None:
        piece(0, 0, 0, -L, L + 6 * s, slide)
        cx_ = 9 * s * math.sin(t * 0.22)                             # the cursor and its hairline
        cv.rect(cx + cx_ - 2.5 * s, cy - 1.9 * h, cx + cx_ + 2.5 * s, cy + 1.9 * h, w=max(0.5, 0.45 * s))
        cv.line([(cx + cx_, cy - 1.9 * h), (cx + cx_, cy + 1.9 * h)], w=max(0.3, 0.25 * s), c=0)
    else:
        piece(-snap * 10, snap ** 2 * 6, -snap * 0.9, -L, -0.5 * s, 0)
        piece(snap * 10, snap ** 2 * 7, snap * 1.1, 0.5 * s, L, 0)


# ---------------------------------------------------------------- the player

def gun(cv, f, fire):
    """The calculator gun, bottom right: a slab with a screen and a keypad; firing, it kicks."""
    kick = 2 if fire else 0
    x0, y0 = 60 + kick, 44 + kick
    cv.d.polygon([(x * K, y * K) for x, y in ((x0, y0), (x0 + 22, y0 - 6), (x0 + 36, H + 2), (x0 + 6, H + 2))], fill=1)
    cv.d.polygon([(x * K, y * K) for x, y in ((x0 + 3, y0 + 1), (x0 + 19, y0 - 3.5), (x0 + 21, y0 + 2), (x0 + 5, y0 + 6))], fill=0)
    for r in range(3):
        for c in range(3):
            cv.rect(x0 + 8 + c * 4 + r * 1.2, y0 + 9 + r * 3.5, x0 + 10 + c * 4 + r * 1.2, y0 + 10.5 + r * 3.5, c=0)
    if fire: cv.glyph("=", x0 + 6, y0 - 12, 2) if "=" in FONT else None


def hud(cv, f, hp, score, boss=None):
    cv.rect(1, 1, 15, 6, w=0.5); cv.rect(15, 2.5, 16.5, 4.5)              # the battery
    for k in range(hp): cv.rect(2.5 + k * 4.3, 2.5, 5.5 + k * 4.3, 4.5)
    cv.text(f"{score:07d}", 67, 1)
    cv.text("AMMO 9.99E99", 1, 58)
    if boss is not None:
        cv.rect(22, 2, 62, 5, w=0.5); cv.rect(23, 3, 23 + 38 * boss, 4)


FONT["="] = "000111000111000"
FONT["+"] = "000010111010000"
FONT["."] = "000000000000010"


def shot(cv, f, f0, tx, ty):
    """A + sign from the gun to (tx, ty), over 4 frames, shrinking."""
    g = f - f0
    if 0 <= g < 4:
        t = g / 4
        x, y = 70 + (tx - 70) * t, 46 + (ty - 46) * t
        s = 2.5 * (1 - t) + 0.6
        cv.glyph("+", x - 1.5 * s, y - 2.5 * s, s)


def incoming(cv, f, f0, ch, sx, sy, dur=9):
    """A digit fired at you from (sx, sy): it grows as it comes."""
    g = f - f0
    if 0 <= g < dur:
        t = (g / dur) ** 1.6
        x, y = sx + (40 - sx) * t, sy + (30 - sy) * t
        s = 0.5 + 6.5 * t
        cv.glyph(ch, x - 1.5 * s, y - 2.5 * s, s)
        return g == dur - 1
    return False


# ---------------------------------------------------------------- the script

WAVE, BOSS, SNAP, WIN, END = 0, 96, 168, 184, 214
SOLDIERS = [  # (x lane, arrival frame, shot at, fires: [(frame, digit)])
    (-14, 6, 40, [(24, "7")]),
    (16, 14, 58, [(34, "3"), (46, "9")]),
    (2, 30, 84, [(60, "4"), (72, "1")]),
]
HITS = {33: 3, 55: 2, 81: 1, 157: 1}               # frames a digit lands: the battery level after
BOSS_SHOTS = [(116 + 9 * k, k) for k in range(4)] + [(146 + 6 * k, k) for k in range(4)]
VOLLEY = "1248"
FIRE_AT_BOSS = list(range(122, 166, 5))


def frame(f):
    cv = Canvas()
    corridor(cv, f)
    hp = 4
    for fh, lv in HITS.items():
        if f >= fh: hp = lv
    score = 0
    fire = False
    if f < BOSS:
        for lane, f0, fk, shots in SOLDIERS:
            if f < f0: continue
            z = max(1.35, 7.0 - 0.11 * (f - f0))
            x, y, s = VX + lane * 7 / z, ground(z), 7.0 / z
            if f < fk: abacus(cv, x, y, s, f)
            elif f < fk + 8: abacus(cv, x, y, s, f, burst=(f - fk) / 2)
            if fk - 4 <= f < fk: shot(cv, f, fk - 4, x, y - 9 * s); fire = f == fk - 4
            if f >= fk: score += 1000
            if f >= fk and f < fk + 6: cv.text("+1000", int(x) - 9, int(y - 20 * s) - (f - fk), 1)
            for f1, ch in shots:
                incoming(cv, f, f1, ch, x, y - 9 * s)
        if f < 10: cv.text("WAVE 1", None, 12, 2)
        elif f < 18: cv.text("ABACI APPROACH", None, 14, 1)
        if 86 <= f < BOSS: cv.text("WAVE CLEAR", None, 12, 1)
    else:
        score = 3000
        z = max(2.2, 12 - 0.35 * (f - BOSS))
        cx, cy, s = VX, HOR - 2, 5.0 / max(z, 2.6)
        hits = sum(1 for fa in FIRE_AT_BOSS if f >= fa + 4)
        if f < SNAP:
            slide_rule(cv, cx, cy, s, f, hit=any(fa + 4 == f for fa in FIRE_AT_BOSS))
            for f1, k in BOSS_SHOTS:
                incoming(cv, f, f1, VOLLEY[k], cx + (k - 1.5) * 8, cy, dur=8)
            for fa in FIRE_AT_BOSS:
                shot(cv, f, fa, cx + ((fa * 7) % 20 - 10), cy)
                if f == fa: fire = True
        elif f < WIN:
            slide_rule(cv, cx, cy, s, f, snap=(f - SNAP) / 6)
        score += 500 * hits + (10000 if f >= SNAP else 0)
        bl = max(0.0, 1 - hits / len(FIRE_AT_BOSS))
        if f < BOSS + 14:
            if (f // 2) % 2 == 0: cv.text("WARNING", None, 8, 2)
            cv.rect(10, 27, 86, 35, c=0); cv.text("BOSS  SLIDE RULE", None, 29, 1)
        if f >= WIN:
            cv = Canvas()
            cv.text("CALCULATED.", None, 22, 2)
            if f >= WIN + 8: cv.text(f"SCORE {score:07d}", None, 40, 1)
            return cv.image()
    # a digit lands: the screen flashes
    if f in HITS:
        img = None
        cv.rect(0, 0, W, H, c=1); cv.text("OUCH", None, 28, 2, False)
    gun(cv, f, fire)
    hud(cv, f, hp, score, boss=(max(0.0, 1 - sum(1 for fa in FIRE_AT_BOSS if f >= fa + 4) / len(FIRE_AT_BOSS)) if BOSS <= f < WIN else None))
    return cv.image()


if __name__ == "__main__":
    frs = [frame(f) for f in range(END)]
    cost = [xor_cost(x) for x in frs]
    print(END, "frames; edge bytes per frame: mean", round(sum(cost) / len(cost)), "max", max(cost), "total", sum(cost))
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "battle-model.gif")
    ims = [Image.fromarray(np.where(x, 255, 0).astype(np.uint8)).resize((288, 192), Image.NEAREST) for x in frs]
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=100, loop=0)
    cols = 10; sel = frs[::max(1, len(frs) // 40)][:40]; rows = (len(sel) + cols - 1) // cols
    sheet = Image.new("L", (cols * 100, rows * 68), 128)
    for i, x in enumerate(sel):
        sheet.paste(Image.fromarray(np.where(x, 255, 0).astype(np.uint8)), ((i % cols) * 100 + 2, (i // cols) * 68 + 2))
    sheet.resize((cols * 200, rows * 136), Image.NEAREST).save(out.replace(".gif", ".png"))
