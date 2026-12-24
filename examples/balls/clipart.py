"""Flat clip-art pictures for Bauble Blast's backdrops (snowman, wreath, crackers, present, candle), painted at
high resolution in colour with dark outlines, then put through the CLD converter like the Santa and the tree.

    python3 examples/balls/clipart.py [sheet.png]      writes art/<name>.png (and a sheet of colour and 1-bit)
"""
import math, os, sys
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
S = 16                                    # pixels a Casio pixel, painting; the converter gets S/2
CW, CH = 96 * S, 52 * S                   # the backdrop's area, rows 8-59
OUT = (40, 22, 18)
LW = 3 * S // 4                           # outline width


def new():
    im = Image.new("RGB", (CW, CH), (255, 255, 255)); return im, ImageDraw.Draw(im)


def P(x, y): return (x * S, y * S)       # coordinates in Casio pixels


def ell(d, cx, cy, rx, ry, fill, w=LW):
    d.ellipse([(cx - rx) * S, (cy - ry) * S, (cx + rx) * S, (cy + ry) * S], fill=fill, outline=OUT, width=w)


def poly(d, pts, fill, w=LW):
    d.polygon([P(*p) for p in pts], fill=fill, outline=OUT, width=w)


def line(d, pts, w=LW, fill=OUT):
    d.line([P(*p) for p in pts], fill=fill, width=w, joint="curve")


def leaf(d, cx, cy, ang, L=6.0, Wd=2.4, fill=(40, 120, 50)):
    ca, sa = math.cos(ang), math.sin(ang)
    pts = []
    for k in range(17):
        t = k / 16 * 2 * math.pi
        u, v = L / 2 * math.cos(t), Wd / 2 * math.sin(t) * (1 + 0.25 * math.sin(3 * t))
        pts.append((cx + u * ca - v * sa, cy + u * sa + v * ca))
    poly(d, pts, fill, w=LW * 2 // 3)
    line(d, [(cx - L / 2 * ca * 0.8, cy - L / 2 * sa * 0.8), (cx + L / 2 * ca * 0.8, cy + L / 2 * sa * 0.8)], w=S // 3, fill=(20, 70, 30))


def snowman():
    im, d = new(); cx = 48
    sh = (205, 222, 240)
    ell(d, cx, 41, 15, 10.5, (250, 252, 255)); ell(d, cx + 4, 43, 9, 6, sh, w=0)       # bottom ball, shaded
    ell(d, cx, 41, 15, 10.5, None)
    ell(d, cx, 25.5, 10, 8, (250, 252, 255)); ell(d, cx + 3, 27, 6, 4.5, sh, w=0); ell(d, cx, 25.5, 10, 8, None)
    ell(d, cx, 12.5, 7.5, 6.5, (250, 252, 255)); ell(d, cx + 2, 14, 4, 3, sh, w=0); ell(d, cx, 12.5, 7.5, 6.5, None)
    poly(d, [(cx - 10, 7), (cx + 10, 7), (cx + 10, 8.6), (cx - 10, 8.6)], (30, 30, 35))          # hat
    poly(d, [(cx - 6, 7), (cx - 5.5, 0.6), (cx + 5.5, 0.6), (cx + 6, 7)], (30, 30, 35))
    poly(d, [(cx - 5.8, 4.4), (cx + 5.8, 4.4), (cx + 5.9, 6.2), (cx - 5.9, 6.2)], (190, 30, 40))
    for ex in (cx - 2.8, cx + 2.8): ell(d, ex, 11, 1, 1, (20, 20, 20), w=0)                   # eyes
    poly(d, [(cx - 0.5, 13), (cx + 8, 14.6), (cx - 0.5, 15.2)], (240, 130, 30))               # carrot
    for k in range(5): ell(d, cx - 4 + 2 * k, 17 - 0.6 * math.sin(k / 4 * math.pi) * -1.5, 0.6, 0.6, (20, 20, 20), w=0)
    poly(d, [(cx - 9.5, 18), (cx + 9.5, 18), (cx + 9, 21.5), (cx - 9, 21.5)], (200, 35, 45))  # scarf
    poly(d, [(cx + 3, 20), (cx + 7.5, 20), (cx + 8.5, 32), (cx + 4, 32)], (200, 35, 45))
    for y in (24, 28): line(d, [(cx + 3.6, y), (cx + 8, y)], w=S // 2, fill=(250, 240, 240))
    for y in (24, 28.5, 33): ell(d, cx, y, 1.2, 1.2, (25, 25, 25), w=0)                        # coal buttons
    line(d, [(cx - 9.5, 24), (cx - 21, 15), (cx - 24, 13)], w=S); line(d, [(cx - 21, 15), (cx - 23, 18)], w=S * 2 // 3)
    line(d, [(cx + 9.5, 24), (cx + 21, 16), (cx + 24, 13)], w=S); line(d, [(cx + 21, 16), (cx + 24, 18.5)], w=S * 2 // 3)
    d.rectangle([0, 49 * S, CW, CH], fill=(225, 235, 248)); line(d, [(10, 49), (86, 49)], w=S // 2)  # snow
    return im


def wreath():
    im, d = new(); cx, cy, R = 48, 25, 17
    ell(d, cx, cy, R + 5, R + 5, (45, 120, 55)); ell(d, cx, cy, R - 6, R - 6, (255, 255, 255))
    for k in range(28):
        a = k / 28 * 2 * math.pi; r = R + (1.8 if k % 2 else -1.5)
        leaf(d, cx + r * math.cos(a), cy + r * math.sin(a), a + math.pi / 2 + (0.6 if k % 2 else -0.5),
             fill=(30, 105, 45) if k % 3 else (70, 150, 70))
    for k in range(9):                                                                          # berries
        a = (k / 9 + 0.03) * 2 * math.pi
        for j, (dx, dy) in enumerate(((0, 0), (1.6, 0.9), (-0.4, 1.7))):
            ell(d, cx + R * math.cos(a) + dx, cy + R * math.sin(a) + dy, 1.0, 1.0, (210, 30, 40), w=LW // 2)
    by = cy + R + 1                                                                             # the bow
    poly(d, [(cx, by), (cx - 11, by - 6), (cx - 12, by + 4)], (205, 30, 40))
    poly(d, [(cx, by), (cx + 11, by - 6), (cx + 12, by + 4)], (205, 30, 40))
    poly(d, [(cx - 1, by + 1), (cx - 6, by + 11), (cx - 3, by + 10.5), (cx - 2, by + 12)], (185, 25, 35))
    poly(d, [(cx + 1, by + 1), (cx + 6, by + 11), (cx + 3, by + 10.5), (cx + 2, by + 12)], (185, 25, 35))
    ell(d, cx, by, 2.6, 2.4, (225, 45, 55))
    return im


def cracker(d, cx, cy, ang, body, band, L=40, Rr=4.5):
    ca, sa = math.cos(ang), math.sin(ang)
    T = lambda u, v: (cx + u * ca - v * sa, cy + u * sa + v * ca)
    h = L / 2; m = h * 0.55
    poly(d, [T(-m, -Rr), T(m, -Rr), T(m, Rr), T(-m, Rr)], body)                               # the tube
    for s in (-1, 1):
        poly(d, [T(s * m, -Rr), T(s * (m + 3), -1.6), T(s * (m + 3), 1.6), T(s * m, Rr)], body)   # the pinch
        poly(d, [T(s * (m + 3), -1.6), T(s * h, -Rr - 1), T(s * h, Rr + 1), T(s * (m + 3), 1.6)], body)   # the end
        for k in (-0.5, 0.5): line(d, [T(s * (m + 4), k * 2.4), T(s * (h - 0.5), k * (Rr + 0.6) * 2)], w=S // 3)
        poly(d, [T(s * (m - 2.5), -Rr), T(s * m, -Rr), T(s * m, Rr), T(s * (m - 2.5), Rr)], band)
    poly(d, [T(-1.5, -Rr), T(1.5, -Rr), T(1.5, Rr), T(-1.5, Rr)], band, w=0)                     # a middle band
    poly(d, [T(-m, -Rr), T(m, -Rr), T(m, Rr), T(-m, Rr)], None)
    line(d, [T(-m, -Rr * 0.45), T(m, -Rr * 0.45)], w=S // 2, fill=(255, 245, 230))


def crackers():
    im, d = new()
    cracker(d, 46, 15, -0.12, (200, 35, 45), (235, 190, 60), L=56, Rr=5.5)
    cracker(d, 50, 36, 0.10, (40, 120, 70), (235, 190, 60), L=56, Rr=5.5)
    for x, y in ((8, 26), (88, 25), (48, 48)):                                  # stars
        pts = [(x + (2.6 if k % 2 == 0 else 1.1) * math.cos(k * math.pi / 5 - math.pi / 2),
                y + (2.6 if k % 2 == 0 else 1.1) * math.sin(k * math.pi / 5 - math.pi / 2)) for k in range(10)]
        poly(d, pts, (240, 200, 60), w=LW // 2)
    return im


def present():
    im, d = new(); cx = 48
    poly(d, [(cx - 17, 22), (cx + 17, 22), (cx + 17, 50), (cx - 17, 50)], (45, 110, 175))       # box
    poly(d, [(cx + 6, 22), (cx + 17, 22), (cx + 17, 50), (cx + 6, 50)], (35, 90, 150), w=0)     # its shaded side
    for x, y in ((cx - 12, 30), (cx - 9, 42), (cx + 10, 35), (cx + 12, 46), (cx - 13, 47)):
        ell(d, x, y, 1.4, 1.4, (240, 245, 255), w=0)
    poly(d, [(cx - 19, 16), (cx + 19, 16), (cx + 19, 23), (cx - 19, 23)], (55, 125, 190))       # lid
    poly(d, [(cx - 17, 22), (cx + 17, 22), (cx + 17, 50), (cx - 17, 50)], None)
    poly(d, [(cx - 3, 16), (cx + 3, 16), (cx + 3, 50), (cx - 3, 50)], (215, 40, 50))            # ribbon
    poly(d, [(cx - 19, 18), (cx + 19, 18), (cx + 19, 21), (cx - 19, 21)], (215, 40, 50))
    poly(d, [(cx, 16), (cx - 13, 6), (cx - 15, 13), (cx - 6, 16)], (225, 50, 60))               # bow loops
    poly(d, [(cx, 16), (cx + 13, 6), (cx + 15, 13), (cx + 6, 16)], (225, 50, 60))
    line(d, [(cx - 2, 15), (cx - 10, 9)], w=S // 3); line(d, [(cx + 2, 15), (cx + 10, 9)], w=S // 3)
    ell(d, cx, 15.5, 3, 2.5, (235, 60, 70))
    poly(d, [(cx + 20, 40), (cx + 34, 40), (cx + 34, 50), (cx + 20, 50)], (240, 190, 60))      # a little one
    poly(d, [(cx + 26, 40), (cx + 28, 40), (cx + 28, 50), (cx + 26, 50)], (40, 130, 70))
    poly(d, [(cx + 27, 40), (cx + 22, 36), (cx + 22, 40)], (40, 130, 70)); poly(d, [(cx + 27, 40), (cx + 32, 36), (cx + 32, 40)], (40, 130, 70))
    line(d, [(4, 50), (92, 50)], w=S // 2)
    return im


def candle():
    im, d = new(); cx = 48
    ell(d, cx, 9, 7, 8.5, (255, 236, 160), w=0)                                                 # the glow
    poly(d, [(cx, 1), (cx + 4, 7), (cx + 3.4, 11), (cx, 13.5), (cx - 3.4, 11), (cx - 4, 7)], (250, 170, 40))   # flame
    poly(d, [(cx, 4), (cx + 2, 8.5), (cx, 12), (cx - 2, 8.5)], (255, 235, 120), w=0)
    line(d, [(cx, 12.5), (cx, 16)], w=S // 2)                                                    # wick
    poly(d, [(cx - 9, 16), (cx + 9, 16), (cx + 9, 46), (cx - 9, 46)], (215, 40, 50))            # the candle
    poly(d, [(cx + 3, 16), (cx + 9, 16), (cx + 9, 46), (cx + 3, 46)], (180, 30, 40), w=0)
    poly(d, [(cx - 9, 16), (cx + 9, 16), (cx + 9, 46), (cx - 9, 46)], None)
    poly(d, [(cx - 9, 15.5), (cx + 9, 15.5), (cx + 9, 18), (cx + 5, 18), (cx + 4, 24), (cx + 2.5, 18), (cx - 3, 18),
             (cx - 4, 21.5), (cx - 5.5, 18), (cx - 9, 18)], (240, 90, 95))                       # drips
    ell(d, cx, 49, 17, 3.5, (225, 190, 70))                                                      # the holder
    for k, (x, a) in enumerate(((cx - 14, -0.3), (cx - 10, 0.5), (cx + 11, -0.5), (cx + 15, 0.3))):  # holly
        leaf(d, x, 45.5, a, L=8, Wd=3.4)
    for x in (cx - 12, cx + 12.5):
        for dx, dy in ((0, 0), (1.6, -0.8), (-1.4, -1)): ell(d, x + dx, 44 + dy, 1.1, 1.1, (210, 30, 40), w=LW // 2)
    return im


PICS = {"snowman": snowman, "wreath": wreath, "crackers": crackers, "present": present, "candle": candle}


def to_casio(im):
    sys.path.insert(0, os.path.join(HERE, os.pardir, "onebit"))
    import cld_reduce as R
    k = 8
    can = Image.new("RGB", (96 * k, 64 * k), (255, 255, 255))
    can.paste(im.resize((96 * k, 52 * k), Image.LANCZOS), (0, 8 * k))
    out = R.convert(np.array(can.crop((0, 0, 95 * k, 63 * k))))
    f = np.zeros((64, 96), bool); f[:63, :95] = out; f[:8] = False; f[60:] = False
    return f


if __name__ == "__main__":
    rows = []
    for name, fn in PICS.items():
        im = fn(); f = to_casio(im)
        Image.fromarray(np.where(f, 0, 255).astype(np.uint8)).convert("1").save(os.path.join(HERE, "art", name + ".png"))
        col = np.array(im.resize((288, 156), Image.LANCZOS))
        bw = np.repeat(np.repeat(np.where(f[8:60], 30, 220).astype(np.uint8), 3, 0), 3, 1)
        rows.append(np.hstack([col, np.stack([bw] * 3, -1)]))
    if len(sys.argv) > 1: Image.fromarray(np.vstack(rows)).save(sys.argv[1])
