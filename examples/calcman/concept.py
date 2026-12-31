#!/usr/bin/env python3
"""Concept render for the calculator platformer: a Casio with stubby legs hops along platforms numbered in
sequence (seven-segment digits on their tops), then jumps through a numbered portal and spins down... into
whatever comes next. 96 x 64, 1-bit, no dither: white tops, black sides, black digits.

    python3 examples/calcman/concept.py        -> examples/calcman/concept.gif and concept.png (a contact sheet)
"""
import os, math
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 96, 64
F = 58.0                                   # focal length, pixels
FPS = 12

# seven segments in a unit cell (x right 0..1, y forward 0..1.6 = the digit's top edge far away)
SEG = {"a": ((0.15, 1.6), (0.85, 1.6), (0.85, 1.42), (0.15, 1.42)),
       "b": ((0.85, 1.6), (1.0, 1.6), (1.0, 0.85), (0.85, 0.85)),
       "c": ((0.85, 0.75), (1.0, 0.75), (1.0, 0.0), (0.85, 0.0)),
       "d": ((0.15, 0.18), (0.85, 0.18), (0.85, 0.0), (0.15, 0.0)),
       "e": ((0.0, 0.75), (0.15, 0.75), (0.15, 0.0), (0.0, 0.0)),
       "f": ((0.0, 1.6), (0.15, 1.6), (0.15, 0.85), (0.0, 0.85)),
       "g": ((0.15, 0.89), (0.85, 0.89), (0.85, 0.71), (0.15, 0.71))}
DIGITS = {0: "abcdef", 1: "bc", 2: "abdeg", 3: "abcdg", 4: "bcfg", 5: "acdfg", 6: "acdefg", 7: "abc", 8: "abcdefg", 9: "abcdfg"}

# platforms: centre (x, top y, z), half sizes; numbered 1.. in order; the portal after the last
PLATS = [(3.4 * k, 0.55 * k + 0.4 * math.sin(1.7 * k), 1.2 * math.sin(1.1 * k)) for k in range(7)]
HALF = 1.0
THICK = 0.5
PORTAL = (3.4 * 7 + 0.4, 0.55 * 7 + 1.6, 0.0)                  # the ring's centre
PORTAL_R = 1.3
HOP = 9                                    # frames a hop


def project(p, cam):
    x, y, z = p[0] - cam[0], p[1] - cam[1], p[2] - cam[2]
    # the camera pitches down by PITCH
    c, s = math.cos(PITCH), math.sin(PITCH)
    y, z = c * y + s * z, -s * y + c * z
    z = max(z, 0.05)
    return (W / 2 + F * x / z, H / 2 - F * y / z), z


PITCH = math.radians(34)


def poly(d, pts, cam, fill, outline=None):
    pp = [project(p, cam)[0] for p in pts]
    d.polygon(pp, fill=fill, outline=outline)


def platform(d, k, cam, at=None, n=None):
    (x, y, z) = at or PLATS[k]
    a, b = HALF, HALF
    top = [(x - a, y, z - b), (x + a, y, z - b), (x + a, y, z + b), (x - a, y, z + b)]
    front = [(x - a, y, z - b), (x + a, y, z - b), (x + a, y - THICK, z - b), (x - a, y - THICK, z - b)]
    poly(d, front, cam, 0)                                     # black side
    sx = -1 if cam[0] > x + a else (1 if cam[0] < x - a else 0)
    if sx:                                                     # the side facing the camera
        xs = x + a if sx < 0 else x - a
        poly(d, [(xs, y, z - b), (xs, y, z + b), (xs, y - THICK, z + b), (xs, y - THICK, z - b)], cam, 0)
    poly(d, top, cam, 1, 0)                                    # white top, black edge
    n = k + 1 if n is None else n                              # its number, seven segments on the top
    sc = 1.05
    for sname in DIGITS[n % 10]:
        q = [(x - 0.5 * sc + u * sc, y + 0.001, z - 0.75 * sc + v * sc * 0.95) for u, v in SEG[sname]]
        poly(d, q, cam, 0)


def portal(d, cam, t):
    """An upright ring with its number (8) in the middle, segments flickering on in turn."""
    cx, cy, cz = PORTAL
    outer = [(cx + (PORTAL_R + 0.25) * math.cos(a), cy + (PORTAL_R + 0.25) * math.sin(a), cz) for a in np.linspace(0, 2 * math.pi, 40)]
    inner = [(cx + PORTAL_R * math.cos(a), cy + PORTAL_R * math.sin(a), cz) for a in np.linspace(0, 2 * math.pi, 40)]
    poly(d, outer, cam, 0)
    poly(d, inner, cam, 1)
    n = len(PLATS) + 1
    segs = DIGITS[n % 10]
    lit = segs[: 1 + (t // 2) % len(segs)] if t >= 0 else segs
    sc = 0.9
    for sname in lit:
        q = [(cx - 0.5 * sc + u * sc, cy - 0.8 * sc + v * sc, cz) for u, v in SEG[sname]]
        poly(d, q, cam, 0)


def hero(d, p, cam, phase, airborne, spin=0.0, scale_px=None):
    """The calculator: a white body with a black outline, an LCD window, a keypad of dots, stubby legs."""
    if scale_px and p is not None: sx, sy = p; s = scale_px
    elif scale_px: sx, sy, s = W / 2, H / 2 + 0.8 * scale_px, scale_px
    else: (sx, sy), z = project(p, cam); s = 1.5 * F / z                                      # pixels per world unit
    w, h = 0.75 * s, 1.1 * s
    c, si = math.cos(spin), math.sin(spin)
    def R(u, v): return (sx + c * u - si * v, sy - (si * u + c * v))
    # legs (below the body's bottom at v = 0.25 s)
    leg = 0.3 * s
    for side, ph in ((-1, phase), (1, phase + math.pi)):
        lift = 0.0 if airborne else max(0.0, math.sin(ph)) * 0.15 * s
        top = (side * 0.2 * w, 0.25 * s)
        foot = (side * 0.2 * w, 0.25 * s - leg + lift + (0.12 * s if airborne else 0))
        d.line([R(*top), R(*foot)], fill=0, width=max(1, int(0.12 * s)))
        d.line([R(foot[0] - 0.08 * s * side * -1, foot[1]), R(foot[0] + 0.12 * s * side, foot[1])], fill=0, width=1)
    body = [(-w / 2, 0.25 * s), (w / 2, 0.25 * s), (w / 2, 0.25 * s + h), (-w / 2, 0.25 * s + h)]
    d.polygon([R(*q) for q in body], fill=1, outline=0)
    # LCD window
    lcd = [(-w / 2 + 0.12 * s, 0.25 * s + h - 0.12 * s), (w / 2 - 0.12 * s, 0.25 * s + h - 0.12 * s),
           (w / 2 - 0.12 * s, 0.25 * s + h - 0.42 * s), (-w / 2 + 0.12 * s, 0.25 * s + h - 0.42 * s)]
    d.polygon([R(*q) for q in lcd], fill=0)
    # keys: a grid of dots
    for i in range(3):
        for j in range(3):
            u = -w / 2 + (0.2 + 0.3 * i) * w * 1.15 - 0.03 * s
            v = 0.25 * s + 0.15 * s + j * 0.2 * s
            x, y = R(u, v)
            d.point((x, y), fill=0)


def lerp(a, b, t): return tuple(p + (q - p) * t for p, q in zip(a, b))


def frames():
    out = []
    stand = [(x, y, z) for x, y, z in PLATS]
    cam = None
    # walk-in on platform 1, hops along, a hop up into the portal, then the spin down
    path = []
    for k in range(6): path.append(("walk", stand[0], stand[0], k / 6))
    for k in range(len(PLATS) - 1):
        for t in range(HOP): path.append(("hop", stand[k], stand[k + 1], t / HOP))
        for t in range(3): path.append(("walk", stand[k + 1], stand[k + 1], t / 3))
    for t in range(HOP + 3): path.append(("hop", stand[-1], PORTAL[:1] + (PORTAL[1] - 0.6,) + PORTAL[2:], t / (HOP + 3)))
    for i, (kind, a, b, t) in enumerate(path):
        if kind == "walk": p = a; air = False
        else:
            p = lerp(a, b, t); p = (p[0], p[1] + 1.6 * 4 * t * (1 - t), p[2]); air = True
        target = (p[0] + 1.6, p[1] + 3.6, -5.2)
        cam = target if cam is None else lerp(cam, target, 0.35)
        im = Image.new("1", (W, H), 1); d = ImageDraw.Draw(im)
        far = sorted(range(len(PLATS)), key=lambda k: (-PLATS[k][2], abs(PLATS[k][0] - cam[0])))
        portal(d, cam, i)
        for k in far:
            if PLATS[k][2] > p[2] - 0.5 or True: platform(d, k, cam)
        hero(d, p, cam, i * 1.3, air)
        out.append(np.array(im))
    # the spin down: rings rushing past, rotating, the hero spinning in the middle, growing smaller
    for t in range(30):
        im = Image.new("1", (W, H), 1); d = ImageDraw.Draw(im)
        rot = t * 0.35
        for k in range(8, 0, -1):
            r = ((k - (t * 0.25) % 1.0) ** 1.8) * 2.2
            pts = [(W / 2 + r * math.cos(rot + j * math.pi / 2 + k * 0.3), H / 2 + r * math.sin(rot + j * math.pi / 2 + k * 0.3)) for j in range(4)]
            d.polygon(pts, fill=k % 2)
        # the number of the portal, whirling round as segments
        hero(d, None, None, t, True, spin=t * 0.6, scale_px=16 * (1 - t / 40))
        out.append(np.array(im))
    out = title() + out + surf() + land()
    return out


def surf():
    """Out of the tunnel into a graph. A sine wave rolls right to left, and the calculator "surfs" it: it stays in one
    column and just bobs up and down as the crests go by (it isn't real surfing). Two good waves; then the third kicks, the whole graph
    drops away off the bottom, and the calculator pops up a little, tumbling, and falls (on into land(): platform 0)."""
    out = []
    oy = 40                                         # the x axis on screen
    k = 2 * math.pi / 56; om = 0.22; v = om / k     # the wave's speed, pixels a frame, leftward
    XS = 54                                         # the surfer's screen column: it just bobs up and down there
    TK = 65                                         # the kick: the third crest reaches XS then
    hy = hvy = None; spin = 0.0; dy = 0.0; dvy = 0.0
    for t in range(TK + 24):
        im = Image.new("1", (W, H), 1); d = ImageDraw.Draw(im)
        sx = 0.0                                    # the graph stays put; the wave rolls through it
        u = t - TK
        if u > 0: dvy += 0.9; dy += dvy             # kicked: the whole graph falls away
        def Y(y): return y + dy
        ox = 8 - sx                                 # the y axis, scrolling right
        g0 = (-sx) % 8
        for x in np.arange(g0, W, 8):
            for y in range(4, H, 8): d.point((x, Y(y)), fill=0)
        d.line([(0, Y(oy)), (W - 1, Y(oy))], fill=0)
        for x in np.arange(g0, W, 8): d.line([(x, Y(oy - 1)), (x, Y(oy + 1))], fill=0)
        if 0 <= ox < W:
            d.line([(ox, Y(0) - 64), (ox, Y(H - 1))], fill=0)
        d.polygon([(W - 1, Y(oy)), (W - 4, Y(oy - 2)), (W - 4, Y(oy + 2))], fill=0)
        A = 12 * min(1.0, t / 14) * (1 + (2.2 if -6 < u <= 0 else 0) * (1 - abs(u + 3) / 3) * (u > -6))
        def f(x):                                   # screen column -> height
            return A * math.sin(k * x + om * t)
        d.line([(x, Y(oy - f(x))) for x in range(W)], fill=0, width=2)
        # the board stays at a fixed phase on the front (left) face: the screen column stays XS
        xs = XS
        ys = oy - f(xs); sl = (f(xs - 1) - f(xs + 1)) / 2; ang = math.atan(sl)
        c, si = math.cos(ang), math.sin(ang)
        d.polygon([(xs + c * a_ - si * b_, Y(ys) + si * a_ + c * b_) for a_, b_ in ((-9, -1), (9, -1), (8, -3), (-8, -3))], fill=0)
        if u <= 0:
            hx, hy = xs - si * 2, ys - 2
            hero(d, (hx, hy), None, t, False, spin=-ang, scale_px=12)
            hvy = -3.2; spin = -ang
        else:
            hy += hvy; hvy += 0.35; spin += 0.5
            hero(d, (hx, hy), None, t * 3, True, spin=spin, scale_px=12)
        out.append(np.array(im))
    return out


def land():
    """Level 2: the calculator drops out of the sky onto a new platform, "0", squashes, picks itself up, and the
    next platforms (1, 2, ...) rise into place ahead."""
    out = []
    P0 = [(3.4 * k, 0.55 * k + 0.4 * math.sin(1.3 * k + 2), 1.2 * math.sin(0.9 * k + 1)) for k in range(4)]
    cam = (P0[0][0] + 1.6, P0[0][1] + 3.6, -5.2)
    for t in range(54):
        im = Image.new("1", (W, H), 1); d = ImageDraw.Draw(im)
        for kk in range(3, -1, -1):
            rise = 0.0 if kk == 0 else max(0.0, 1 - max(0, t - 20 - 6 * kk) / 8)      # 1, 2, 3 rise up in turn
            x, y, z = P0[kk]
            if kk and rise >= 1: continue
            platform(d, kk, cam, at=(x, y - 4 * rise ** 2, z), n=kk)
        if t < 14:
            y = P0[0][1] + 0.08 * (14 - t) ** 2; air = True       # falling, tumbling
            sp = (14 - t) * 0.5
        else:
            y = P0[0][1]; air = False; sp = 0.0
        p = (P0[0][0], y, P0[0][2])
        if 14 <= t < 18:                                              # the squash on landing: drawn flatter
            (px, py), z = project(p, cam); s_ = 1.5 * F / z
            d.rectangle([px - 0.5 * s_, py - 0.45 * s_, px + 0.5 * s_, py], fill=1, outline=0)
            d.rectangle([px - 0.35 * s_, py - 0.4 * s_, px + 0.35 * s_, py - 0.25 * s_], fill=0)
        else:
            hero(d, p, cam, t if t > 30 else 0, air, spin=sp)
        if t >= 36:                                                   # LEVEL 2, in seven segments at the top
            seven(d, "LEVEL 2", 6, 2, 5, 4)
        out.append(np.array(im))
    return out


L7 = {"S": "afgcd", "U": "bcdef", "P": "abefg", "E": "adefg", "R": "eg", "C": "adef", "A": "abcefg", "V": "bcdef",
      "I": "ef", "O": "abcdef", "L": "def", "N": "ceg", "D": "bcdeg", "2": "abdeg", " ": ""}
SEGL = {"a": ((0, 0), (1, 0)), "b": ((1, 0), (1, 1)), "c": ((1, 1), (1, 2)), "d": ((0, 2), (1, 2)),
        "e": ((0, 1), (0, 2)), "f": ((0, 0), (0, 1)), "g": ((0, 1), (1, 1))}


def seven(d, w, x0, y0, sw, sh, width=1):
    for i, ch in enumerate(w):
        x = x0 + i * (sw + 4)
        for sg in L7[ch]:
            (u0, v0), (u1, v1) = SEGL[sg]
            d.line([(x + u0 * sw, y0 + v0 * sh), (x + u1 * sw, y0 + v1 * sh)], fill=0, width=width)


def title():
    """SUPER CASIO LAND, in seven-segment letters, with a little calculator under it."""
    L = {"S": "afgcd", "U": "bcdef", "P": "abefg", "E": "adefg", "R": "eg", "C": "adef", "A": "abcefg",
         "I": "ef", "O": "abcdef", "L": "def", "N": "ceg", "D": "bcdeg"}
    def word(d, w, x0, y0, sw, sh):
        for i, ch in enumerate(w):
            x = x0 + i * (sw + 4)
            for sg in L[ch]:
                (u0, v0), (u1, v1) = {"a": ((0, 0), (1, 0)), "b": ((1, 0), (1, 1)), "c": ((1, 1), (1, 2)), "d": ((0, 2), (1, 2)),
                                      "e": ((0, 1), (0, 2)), "f": ((0, 0), (0, 1)), "g": ((0, 1), (1, 1))}[sg]
                d.line([(x + u0 * sw, y0 + v0 * sh), (x + u1 * sw, y0 + v1 * sh)], fill=0, width=2)
    out = []
    for t in range(30):
        im = Image.new("1", (W, H), 1); d = ImageDraw.Draw(im)
        word(d, "SUPER", 20, 4, 8, 6)
        word(d, "CASIO", 20, 22, 8, 6)
        word(d, "LAND", 26, 40, 8, 6)
        out.append(np.array(im))
    return out


def save_gif(fr, path):
    ims = [Image.fromarray(np.where(f, 200, 40).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST) for f in fr]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 / FPS), loop=0)


if __name__ == "__main__":
    fr = frames()
    save_gif(fr, os.path.join(HERE, "concept.gif"))
    pick = [fr[i] for i in np.linspace(0, len(fr) - 1, 16).astype(int)]
    sheet = np.vstack([np.hstack([np.pad(f, 1, constant_values=False) for f in pick[r * 4:(r + 1) * 4]]) for r in range(4)])
    Image.fromarray(np.where(sheet, 200, 40).astype(np.uint8)).resize((sheet.shape[1] * 3, sheet.shape[0] * 3), Image.NEAREST).save(os.path.join(HERE, "concept.png"))
    print(len(fr), "frames")
