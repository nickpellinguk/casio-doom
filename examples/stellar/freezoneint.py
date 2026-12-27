#!/usr/bin/env python3
"""Free-vertex zones, the run-time opening walk: the exact integer model (what native code must match).

Data: freezone.build_format()'s vertices (whole level units), heights (whole units), side records
(SIDE_BYTES each) and freezone.zone_bytes()'s per-zone side lists.

Integers throughout:
  - the camera: px, py in 1/16 unit; a in 1/1024 of a turn (0 along +y, clockwise); the eye E in 1/16 unit;
  - SIN: 1024 entries, 14 bits;
  - a vertex, once a frame where needed: dx = 16 vx - px, dy = 16 vy - py;
      c = (dx cos - dy sin) >> 14 (lateral, right +), z = (dx sin + dy cos) >> 14 (depth), in 1/16 unit;
  - a side faces the eye when the eye is on its inner side: (qx - px)(Py - py) - (qy - py)(Px - px) >= 0
    in 1/16 units (P the eye);
  - an end nearer than NEAR moves to z = NEAR along the side: c and every height by
    (NEAR - z0) / (z1 - z0), floored;
  - screen x, 1/16 pixel: X = 768 + (960 c + z / 2) // z; a height h's screen y: Y = 512 + (960 (E - 16 h) + z / 2) // z;
  - the side's columns: those whose centre 16 k + 8 lies in [Xa, Xb) (ends ordered left to right);
    a line's y there: Ya + ((Yb - Ya)(16 k + 8 - Xa) + (Xb - Xa) / 2) // (Xb - Xa);
  - windows per column (top, bottom) in 1/16 pixel; a run of rows [a, b) is filled from (a + 8) >> 4
    to (b + 8) >> 4; a dot at a y goes in row (y + 8) >> 4.
The order of drawing doesn't change the picture (pixels are owned once). Creases flip every other pixel of
an edge's row, after drawing, where like meets like: a floor stepping down and a ceiling stepping up always;
a step's top edge when the eye is at or below it, a lintel's edge when at or above it (y against row 32); and an opening's fold bits (1 or 2), a floor or ceiling
bending with no step.
Corner lines are freezone.py's, only in the rows where both columns' walls were drawn.
"""
import math
import numpy as np
import freezone as FZ

W, H = FZ.W, FZ.H
NA = 1024
SIN = [round(16384 * math.sin(2 * math.pi * k / NA)) for k in range(NA)]
NEAR = 16
FOC = 960                         # 60 pixels, in 1/16 pixel


def render(fmt, zb, offs, z0, px, py, a, E, stats=None, outside=frozenset()):
    """px, py, E: 1/16 unit; a: 1/1024 turn. True: a white pixel.
    outside: set of zone indices with inverted colours (white floor/ceiling, black walls)."""
    sb, verts, hts = fmt["sb"], fmt["verts"], fmt["hts"]
    sn, cs = SIN[a % NA], SIN[(a + NA // 4) % NA]
    img = np.zeros((H, W), bool); lastrun = [None] * W; span = [(0, 0)] * W; CR = []
    vcache = {}
    if stats is not None: stats.update(zones=0, sides=0, columns=0, vertices=0, clips=0, divides=0)

    def vert(k):
        if k not in vcache:
            vx, vy = verts[k]; dx, dy = 16 * vx - px, 16 * vy - py
            vcache[k] = ((dx * cs - dy * sn) >> 14, (dx * sn + dy * cs) >> 14)
            if stats is not None: stats["vertices"] += 1
        return vcache[k]

    def side(g):
        b = sb[FZ.SIDE_BYTES * g:FZ.SIDE_BYTES * (g + 1)]
        return (int.from_bytes(b[0:2], "little"), int.from_bytes(b[2:4], "little"), b[4],
                int.from_bytes(b[5:7], "little"), [hts[i] for i in b[7:15]])

    def project(g):
        """The side's columns and its four lines' y per column (own floor, own ceiling, far floor, far
        ceiling), or None: facing away, behind the eye, or between column centres."""
        k0, k1, far, run, h = side(g)
        (vx0, vy0), (vx1, vy1) = verts[k0], verts[k1]
        if (16 * (vx1 - vx0)) * (py - 16 * vy0) - (16 * (vy1 - vy0)) * (px - 16 * vx0) < 0: return None
        (c0, z0_), (c1, z1) = vert(k0), vert(k1)
        h0, h1 = h[0:4], h[4:8]
        if z0_ < NEAR and z1 < NEAR: return None
        if z0_ < NEAR or z1 < NEAR:
            if stats is not None: stats["clips"] += 1; stats["divides"] += 1
            if z0_ < NEAR:
                n, d = NEAR - z0_, z1 - z0_
                c0 = c0 + (c1 - c0) * n // d; h0 = [16 * u + (16 * v - 16 * u) * n // d for u, v in zip(h0, h1)]; z0_ = NEAR
                h1 = [16 * v for v in h1]
            else:
                n, d = NEAR - z1, z0_ - z1
                c1 = c1 + (c0 - c1) * n // d; h1 = [16 * v + (16 * u - 16 * v) * n // d for u, v in zip(h0, h1)]; z1 = NEAR
                h0 = [16 * u for u in h0]
        else:
            h0 = [16 * u for u in h0]; h1 = [16 * v for v in h1]
        X0, X1 = 768 + (FOC * c0 + (z0_ >> 1)) // z0_, 768 + (FOC * c1 + (z1 >> 1)) // z1   # (rounded: + half the divisor)
        Y0 = [512 + (FOC * (E - u) + (z0_ >> 1)) // z0_ for u in h0]; Y1 = [512 + (FOC * (E - v) + (z1 >> 1)) // z1 for v in h1]
        if stats is not None: stats["divides"] += 2 + 8
        if X0 > X1: X0, X1, Y0, Y1 = X1, X0, Y1, Y0
        k_lo = max(0, (X0 - 8 + 15) // 16); k_hi = min(W - 1, (X1 - 8 - 1) // 16)
        if X1 <= X0 or k_hi < k_lo: return None
        dX = X1 - X0
        cols = {}
        for k in range(k_lo, k_hi + 1):
            t = 16 * k + 8 - X0
            cols[k] = [Y0[i] + ((Y1[i] - Y0[i]) * t + (dX >> 1)) // dX for i in range(4)]
        return far, run, cols

    def walk(zi, win):
        if stats is not None: stats["zones"] += 1; stats["columns"] += len(win)
        inv = zi in outside
        o = offs[zi]; n = zb[o]
        for i in range(n):
            g = int.from_bytes(zb[o + 1 + 2 * i:o + 3 + 2 * i], "little")
            pr = project(g)
            if pr is None: continue
            far, run, cols = pr
            cw = [k for k in cols if k in win]
            if not cw: continue
            if stats is not None: stats["sides"] += 1
            nw = {}
            for k in cw:
                top, bot = win[k]; yf, yc, ybf, ybc = cols[k]           # (y grows down: a higher height, a smaller y)
                if inv:                                                  # outside zone: white floor/ceiling, black walls
                    a_, b_ = top, min(bot, yc)                           # ceiling space
                    if b_ > a_: img[(a_ + 8) >> 4:(b_ + 8) >> 4, k] = True
                    a_, b_ = max(top, yf), bot                           # floor space
                    if b_ > a_: img[(a_ + 8) >> 4:(b_ + 8) >> 4, k] = True
                    if far == 0xFF:
                        lastrun[k] = run; span[k] = ((max(top, yc) + 8) >> 4, (min(bot, yf) + 8) >> 4); continue
                    tp, bt = max(top, max(yc, ybc)), min(bot, min(yf, ybf))
                    if bt > tp: nw[k] = (tp, bt)
                    continue
                if far == 0xFF:
                    a_, b_ = max(top, yc), min(bot, yf)
                    if b_ > a_: img[(a_ + 8) >> 4:(b_ + 8) >> 4, k] = True
                    lastrun[k] = run; span[k] = ((a_ + 8) >> 4, (b_ + 8) >> 4); continue
                if ybc > yc:                                            # the far ceiling lower: a lintel face
                    a_, b_ = max(top, yc), min(bot, min(ybc, yf))
                    if b_ > a_: img[(a_ + 8) >> 4:(b_ + 8) >> 4, k] = True
                    if top <= ybc < bot and k % 2 == 0 and ybc < yf and ybc >= 512: CR.append((ybc, k))   # (seen from above)
                if ybf < yf:                                            # the far floor higher: a step face
                    a_, b_ = max(top, max(ybf, yc)), min(bot, yf)
                    if b_ > a_: img[(a_ + 8) >> 4:(b_ + 8) >> 4, k] = True
                elif ybf > yf:                                          # a step down: its edge
                    if top <= yf < bot and k % 2 == 0: CR.append((yf, k))
                if ybf < yf and ybf > yc and ybf <= 512:                # a step's top edge, seen from below: white on white
                    if top <= ybf < bot and k % 2 == 0: CR.append((ybf, k))
                if ybc < yc:                                            # the ceiling steps up: black on black
                    if top <= yc < bot and k % 2 == 0: CR.append((yc, k))
                for bit, y_ in ((1, yf), (2, yc)):                      # a bend, no step (fold bits): black on black
                    if run & bit and top <= y_ < bot and k % 2 == 0: CR.append((y_, k))
                tp, bt = max(top, max(yc, ybc)), min(bot, min(yf, ybf))
                if bt > tp: nw[k] = (tp, bt)
            if far != 0xFF and nw: walk(far, nw)

    walk(z0, {k: (0, 16 * H) for k in range(W)})
    for y_, k in CR: img[min(H - 1, (y_ + 8) >> 4), k] ^= True        # creases: flip the edge's row
    for k in range(1, W):
        if lastrun[k] not in (None, 0xFFFF) and lastrun[k - 1] not in (None, 0xFFFF) and lastrun[k] != lastrun[k - 1]:
            r0, r1 = max(span[k][0], span[k - 1][0]), min(span[k][1], span[k - 1][1])   # (only where both walls are)
            col = img[r0:r1, k] & img[r0:r1, k - 1]; img[r0:r1, k][col] = False
    return img
