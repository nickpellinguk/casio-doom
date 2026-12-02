#!/usr/bin/env python3
"""Shrink-table floor (Python model of the game-terms design).

Offline, per canonical direction (0 / 30 deg) and 32 forward phases: the floor slice across the
view as run lengths over one lattice period, at a fixed reference scale (64 units a period).
Each slice is sampled over one fixed depth band, so shallow edges become lit runs and steep ones
single dots. Per row, a shrink table turns a reference length into half pixels.
Per frame and row: slice = row's depth phase; start = shrink(sideways phase); walk the runs.
"""
import math, os, sys
from PIL import Image
import hexlines as X, floorrl as F, zfloor as FZ, zfix as M, zones as Z, runstrips as R

W, H, HOR, K = 95, 63, 31, 46
PLANE = math.tan(math.radians(66) / 2)
SIZE = F.SIZE; PH = 32; REF = 64; FINE = 256
BAND = 0.06                                    # depth band of every slice (cells)
Y0 = 39


def build():
    S = {}
    for cd, (Lf, Ll) in F.DIRS.items():
        fwd, rgt = F.axes(cd); phases = []
        for p in range(PH):
            dc = (p + 0.5) / PH * Lf
            def cell(d, u): return X.hexcell(fwd[0] * d + rgt[0] * u * Ll, fwd[1] * d + rgt[1] * u * Ll, SIZE)
            lit = []
            for i in range(FINE):
                u0, u1 = i / FINE, (i + 1) / FINE
                a = cell(dc - BAND / 2, (u0 + u1) / 2) != cell(dc + BAND / 2, (u0 + u1) / 2)
                b = cell(dc, u0) != cell(dc, u1)
                lit.append(a or b)
            # runs in reference units: [(gap, litlen)], litlen 0 = a single dot
            runs, i = [], 0
            while i < FINE and not lit[i]: i += 1
            first = i; pos = 0
            q = lambda v: round(v * REF / FINE)
            cur = first
            while cur < FINE:
                j = cur
                while j < FINE and lit[j]: j += 1
                gap = q(cur) - pos; ln = q(j) - q(cur); runs.append((gap, max(0, ln - 1)))
                pos = q(cur) + max(0, ln - 1)
                k = j
                while k < FINE and not lit[k]: k += 1
                cur = k
            phases.append(runs)
        S[cd] = phases
    return S


SL = None


def shrink(y, cd):
    Lf, Ll = F.DIRS[cd]; d = K / (2 * (y - HOR)); S2 = Ll * W / (2 * d * PLANE) * 2   # half pixels / period
    return [round(L * S2 / REF) for L in range(REF + 1)], round(S2)


def floor(img, cols, px, py, k, st):
    global SL
    if SL is None: SL = build()
    cd = k % 2; Lf, Ll = F.DIRS[cd]; th = math.radians(30 * k)
    pf = (px * math.cos(th) + py * math.sin(th)) / Lf
    pr = (-px * math.sin(th) + py * math.cos(th)) / Ll
    wb = [FZ.wall_bottom(c) for c in cols]
    def plot(x, y):
        if 0 <= x < W and y >= wb[x]: img[y][x] = 0; st["px"] += 1
    for y in range(HOR + 1, Y0):
        for x in range(W):
            if y >= wb[x]: img[y][x] = FZ.GREYROW[y % 4][x % 4]
    s0 = (1 / W - 1) * PLANE
    for y in range(Y0, H):
        d = K / (2 * (y - HOR)); sh, per = shrink(y, cd)
        ph = int(((pf + d / Lf) % 1) * PH) % PH
        u0 = pr + d * s0 / Ll; f0 = int((u0 % 1) * REF)
        runs = SL[cd][ph]; st["rows"] += 1
        if not runs: continue
        start = -sh[f0]                                   # half pixels: the period's start left of column 0
        while start < 2 * W:
            x2 = start
            for gap, ln in runs:
                x2 += sh[gap]; st["runs"] += 1
                xa, xb = x2 // 2, (x2 + sh[ln]) // 2
                for xx in range(xa, xb + 1): plot(xx, y)
                x2 += sh[ln]
            start += per
    return img


def frame(px, py, k, E):
    cols = M.frame_simple(round(px * 256), round(py * 256), FZ.AK[k], E)
    img = M.to_image(cols); st = dict(px=0, runs=0, rows=0)
    floor(img, cols, px, py, k, st)
    return img, st


def cost(st): return st["rows"] * 1300 + st["runs"] * 200 + st["px"] * 150


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    lists = [Z.build_zone(z) for z in Z.ZONES]
    stt = [{f for f in l if Z.straddles(z, f)} for z, l in zip(Z.ZONES, lists)]
    E = M.face_list_entries(lists, stt)
    Z.STRADDLE[:] = stt
    views = [(2.0, 3.5, 0), (3.5, 1.6, 1), (8.5, 2.5, 0), (4.5, 6.5, 9), (5.0, 7.5, 0), (13.5, 3.5, 6)]
    s, g = 3, 8
    sheet = Image.new("L", (2 * W * s + g, len(views) * (H * s + g)), 255)
    for i, (x, y, k) in enumerate(views):
        img, st = frame(x, y, k, E)
        ref = M.to_image(M.frame_simple(round(x * 256), round(y * 256), FZ.AK[k], E))
        FZ.floor(ref, M.frame_simple(round(x * 256), round(y * 256), FZ.AK[k], E), round(x * 256), round(y * 256), k)
        print(f"view {i} ({30 * k} deg): ~{cost(st)} cycles {st}")
        for c, im_ in enumerate((ref, img)):
            im = Image.new("L", (W, H)); im.putdata([0 if p else 200 for row in im_ for p in row])
            sheet.paste(im.resize((W * s, H * s), Image.NEAREST), (c * (W * s + g), i * (H * s + g)))
    sheet.save(os.path.join(out, "floorsh.png"))
    # walking GIF: forward down the corridor, then a strafe, at 0 and 30 degrees
    frames = []
    path = [(1.6 + 0.1 * t, 3.5, 0) for t in range(30)] + [(4.6, 3.5 - 0.05 * t, 0) for t in range(20)] + \
           [(4.6 + 0.08 * t * math.cos(math.radians(30)), 2.5 + 0.08 * t * math.sin(math.radians(30)), 1) for t in range(20)]
    for (x, y, k) in path:
        img, _ = frame(x, y, k, E)
        im = Image.new("L", (W, H)); im.putdata([0 if p else 200 for row in img for p in row])
        frames.append(im.resize((W * 3, H * 3), Image.NEAREST))
    frames[0].save(os.path.join(out, "floorsh_walk.gif"), save_all=True, append_images=frames[1:], duration=110, loop=0)
    n = sum(len(r) for cd in SL.values() for r in cd)
    print(f"slices: {n} runs over 2 x {PH} phases (~{2 * n} bytes); shrink tables 24 rows x {REF + 1} = {24 * (REF + 1)} bytes")


# ---------------------------------------------------------------- integer version (what the Casio runs)
IREF = 32                                       # reference units per period


def int_tables():
    """Slices (gap, len) in IREF units per (cd, phase); per (cd, row): DR, U0, PER, shrink[0..IREF]."""
    global SL
    if SL is None: SL = build()
    T = {}
    for cd, (Lf, Ll) in F.DIRS.items():
        sl = []
        for runs in SL[cd]:
            sl.append([(min(IREF - 1, round(g * IREF / REF)), min(IREF - 1, round(l * IREF / REF))) for g, l in runs])
        rows = {}
        s0 = (1 / W - 1) * PLANE
        for y in range(Y0, H):
            d = K / (2 * (y - HOR)); S2 = Ll * W / (2 * d * PLANE) * 2
            rows[y] = dict(DR=round(d / Lf * 256) & 0xFFFF, U0=round(d * s0 / Ll * 256) & 0xFFFF, PER=round(S2),
                           SH=[min(255, round(L * S2 / 2 / IREF)) for L in range(IREF + 1)])   # whole pixels
        T[cd] = dict(sl=sl, rows=rows)
    return T


IT = None


def floor_int(img, cols, px, py, k, st=None):
    """px, py in 1/256 cell. Mirrors the native routine exactly."""
    global IT
    if IT is None: IT = int_tables()
    cd, (ca, cb, cr, cs) = FZ.view_consts(k); T = IT[cd]
    pf = ((px * ca + py * cb) >> 12) & 0xFFFF
    pr = ((px * cr + py * cs) >> 12) & 0xFFFF
    wb = [FZ.wall_bottom(c) for c in cols]
    for y in range(HOR + 1, Y0):
        for x in range(W):
            if y >= wb[x]: img[y][x] = FZ.GREYROW[y % 4][x % 4]
    for y in range(Y0, H):
        rt = T["rows"][y]; sh = rt["SH"]
        ph = ((pf + rt["DR"]) & 0xFF) >> 3
        f0 = ((pr + rt["U0"]) & 0xFF) >> 3
        runs = T["sl"][ph]
        if not runs: continue
        start = -2 * sh[f0]                              # period start, half pixels
        done = False
        while start < 2 * W and not done:
            x = (start >> 1) + 64                        # runs: one byte, whole pixels, biased by 64
            for gap, ln in runs:
                x += sh[gap]
                if x >= 64 + W: done = True; break
                n = sh[ln]
                for xx in range(max(x, 64), min(x + n, 64 + W - 1) + 1):
                    if y >= wb[xx - 64]: img[y][xx - 64] = 0
                x += n
            start += rt["PER"]
    return img


def frame_int(px, py, k, E):
    cols = M.frame_simple(px, py, FZ.AK[k], E)
    img = M.to_image(cols); floor_int(img, cols, px, py, k)
    return img
