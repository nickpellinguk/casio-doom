#!/usr/bin/env python3
"""Ceiling lights: a black ceiling with a circular light at the centre of every map cell, drawn as
sprites. Only the lights within DMAX cells are drawn (no small distant ones).

Per frame: the camera's fraction within its cell, rotated into the view (4 MUL): -Pd, -Pl. Per
view, a list of the cell offsets (i, j) whose light can be in view, each with its centre rotated
(A = depth, B = lateral, x 127 x 256, 24-bit). Per light: d = A - Pd, l = B - Pl (>> 8: cells x 127),
skipped if d is out of range (lights over wall cells are always behind a wall face). The sprite by log d (1/16 octave buckets:
the light's row and size depend only on d), the centre column 47 +- EXP(log|l| - log d + log 146) / 2.
Sprites hold the ceiling bands' bytes column by column (bit = light) and clear bitmap bits where
the sprite is set and the row is above the column's wall: rows < 63 - wb (WBA, the render's).
Lights over walls and behind them fall below the wall tops and are masked.

spec() is the exact integer model of the native code.
"""
import math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native as N, zfix as M, oct as O
from mac import L
from asm import _byte1_reg1, _byte2_reg2

DIAM = 0.144                                          # light diameter, cells
GS, GH = 128, 64                                      # light spacing (half a cell) and half, 1/256 cell
DMIN, DMAX = 76, 381                                  # depth range, cells x 127 (0.6 .. 3.0)
STEP = 16                                             # bucket: 1/16 octave of d
LDMIN = M.ilog(DMIN)
NB = (M.ilog(DMAX) - LDMIN) // STEP + 1
LOG146 = M.ilog(146)
LOG73 = M.ilog(73)                                  # 2 x 73.2 columns per unit of l / d
K, W = O.K, 95


def cs(k):
    a = 2 * math.pi * k / N.VIEWS
    return round(127 * math.cos(a)), round(127 * math.sin(a))


def lexp(e):
    """native EXP on a 16-bit 8.8 log (signed)."""
    e = e - 0x10000 if e & 0x8000 else e
    return 0 if e < 0 else 0xFFFF if e >= 4096 else M.iexp(e)


def llog(v): return M.ilog(v) if v else 0


def lights(k):
    """[(A, B)]: the grid offsets whose light can be in range and in view from anywhere in the camera's
    grid square: the centre's depth and lateral x 127 x 256 (24-bit). The quarter turns share them."""
    c, s = cs(k); out = []
    for j in range(-6, 7):
        for i in range(-6, 7):
            A = GH * ((2 * i + 1) * c + (2 * j + 1) * s); B = GH * (-(2 * i + 1) * s + (2 * j + 1) * c)
            ok = any(DMIN * 0.98 <= (A - fx * c - fy * s) / 256 <= DMAX * 1.01 and          # (a sprite: <= 7 columns
                     abs(B + fx * s - fy * c) / 256 <= (A - fx * c - fy * s) / 256 * 0.76 + 2   #  beyond the edge)
                     for fx in range(0, GS + 1, 8) for fy in range(0, GS + 1, 8))   # (other quarter turns: koff)
            if ok: out.append((A, B))
    return out


def grid_frac(p):
    """The position within its light-grid square."""
    return p & (GS - 1)


def sprite(idx):
    """(b0, nb, w, bytes column-major): the light at the bucket's middle depth, on the centre column."""
    d = 2 ** ((LDMIN + STEP * idx + STEP / 2) / 256) / 127
    lit = set()
    for y in range(32):
        D = K / (2 * (31.5 - y))
        for u in range(-30, 31):
            if 0 <= 47 + u < W and (D - d) ** 2 + (D * O.C[47 + u]) ** 2 <= (DIAM / 2) ** 2: lit.add((u, y))
    if not lit: return 0, 0, 0, b""
    w = max(abs(u) for u, _ in lit); bands = sorted({y // 8 for _, y in lit}); b0, nb = bands[0], bands[-1] - bands[0] + 1
    data = bytearray()
    for u in range(-w, w + 1):
        for b in range(b0, b0 + nb):
            data.append(M.lcd_bits(sum(1 << (y - 8 * b) for y in range(8 * b, 8 * b + 8) if (u, y) in lit)))
    return b0, nb, w, bytes(data)


_i0 = next(i for i in range(NB) if sprite(i)[1])                  # (nearer: above the screen)
LDMIN += STEP * _i0; NB -= _i0
NB = next((i for i in range(NB) if not sprite(i)[1]), NB)       # (beyond: under a pixel; not drawn)
DMIN, DMAX = 2 ** (LDMIN / 256), 2 ** ((LDMIN + STEP * NB) / 256)   # (the lists: only these depths)
DLO = next(d for d in range(1, 1 << 15) if llog(d) >= LDMIN)                    # d in [DLO, DHI): a bucket
DHI = next(d for d in range(DLO, 1 << 15) if (llog(d) - LDMIN) >> 4 >= NB)


def mask(wb, b): return M.lcd_bits(sum(1 << (y - 8 * b) for y in range(8 * b, 8 * b + 8) if y < 63 - wb))


def koff(k):
    """The view's (NPD, NPL) offset: a quarter turn q rotates the grid fraction out of [0, GS); a whole
    grid step back (the grid is unchanged) puts it in, so the lists only cover fractions in [0, GS]."""
    ex, ey = ((0, 0), (0, 1), (1, 1), (1, 0))[k >> 2]; c3, s3 = cs(k & 3)
    return -GS * (ex * c3 + ey * s3), GS * (ex * s3 - ey * c3)


def rows(k):
    """Even views (k = 0, 2): [(A, B0, P, CP)]: the rows of lights at one depth that can be in range; B0 the
    least lateral >= 0 in the row, P the spacing, CP = LOG(73 P) (the column step's log, 8.8)."""
    c, s = cs(k); by = {}
    for j in range(-8, 9):
        for i in range(-8, 9):
            A = GH * ((2 * i + 1) * c + (2 * j + 1) * s); B = GH * (-(2 * i + 1) * s + (2 * j + 1) * c)
            by.setdefault(A, []).append(B)
    out = []
    for A, Bs in sorted(by.items()):
        if not any(DMIN * 0.98 <= (A - fx * c - fy * s) / 256 <= DMAX * 1.01 for fx in range(0, GS + 1, 8) for fy in range(0, GS + 1, 8)):
            continue
        Bs = sorted(Bs); P = Bs[1] - Bs[0]; B0 = min(b for b in Bs if b >= 0)
        out.append((A, B0, P, M.ilog(73 * P >> 8) + 2048 - LDMIN))
    return out


from fractions import Fraction


def line_class(k):
    """Odd views (k = 1, 3): (dA, dB, r = dB / dA, lines [(A0, Q0, N)], alpha (8.8, + 64 columns))."""
    c, s = cs(k)
    at = lambda i, j: (GH * ((2 * i + 1) * c + (2 * j + 1) * s), GH * (-(2 * i + 1) * s + (2 * j + 1) * c))
    if c >= s: dA, dB, pt = 2 * GH * c, -2 * GH * s, lambda m, n: at(n, m)
    else: dA, dB, pt = 2 * GH * s, 2 * GH * c, lambda m, n: at(m, n)
    r = Fraction(dB, dA); lines = []
    for m in range(-10, 11):
        ns = [n for n in range(-10, 11) if any(DMIN * 0.98 <= (pt(m, n)[0] - fx * c - fy * s) / 256 <= DMAX * 1.01 and
              abs(pt(m, n)[1] + fx * s - fy * c) / 256 <= (pt(m, n)[0] - fx * c - fy * s) / 256 * 0.76 + 2
              for fx in range(0, GS + 1, 8) for fy in range(0, GS + 1, 8))]
        if ns:
            A0, B0 = pt(m, min(ns)); lines.append((A0, round((B0 - r * A0) / 2), max(ns) - min(ns) + 1))   # (Q / 2)
    return dA, dB, r, lines, round((47 + 73 * r) * 256) + 64 * 256


def dt(d):
    """(LOG d - LDMIN) / 2: one byte (the bucket: >> 3)."""
    v = (llog(d) - LDMIN) >> 1; assert 0 <= v < 256; return v


def rot_frac(fx, fy, k):
    """The grid fraction in the view's quarter-turn frame: (x, y) -> (y, GS - x), k >> 2 times."""
    for _ in range(k >> 2): fx, fy = fy, GS - fx
    return fx, fy


def ek(k):
    """(hx, hy): E / 2 = fx hx + fy hy = (Pl - r Pd) / 2 (k = 1, 3; the rotated fraction)."""
    c, s = cs(k); r = line_class(k)[2]
    return round((s + r * c) / 2), round((r * s - c) / 2)


def form(k):
    """The view's three linear forms (NPD, NPL, E): (-a, -b, K) each, 5 bytes (MUL: -(p k))."""
    c, s = cs(k); hx, hy = ek(k) if k & 1 else (0, 0)
    b = b""
    for fa, fb, kk in ((-c, -s, 0), (s, -c, 0), (hx, hy, 0)):
        b += bytes([(-fa) & 0xFF, (-fb) & 0xFF]) + (kk & 0xFFFFFF).to_bytes(3, "little")
    return b


def frame_lights(px, py, k):
    """The native code's lights: [(idx, xc)]."""
    c, s = cs(k & 3); fx, fy = rot_frac(grid_frac(px), grid_frac(py), k)
    npd = -(fx * c) - fy * s; npl = fx * s - fy * c; out = []
    if k % 2 == 0:
        for A, B0, P, CP in rows(k & 3):
            d = ((A + npd) & 0xFFFFFF) >> 8
            if not DLO <= d < DHI: continue
            t = dt(d); idx = t >> 3
            l = (B0 + npl) & 0xFFFFFF
            if l & 0x800000: l = (l + P) & 0xFFFFFF
            assert not l & 0x800000
            x0 = (lexp((llog(l >> 8) + LOG73 + 2048 - LDMIN - 2 * t) & 0xFFFF) + 111 * 256) & 0xFFFF
            dx = lexp((CP - 2 * t) & 0xFFFF)
            for st in (dx, -dx):
                x = x0 if st > 0 else (x0 - dx) & 0xFFFF
                while 56 <= x >> 8 < 168:
                    out.append((idx, ((x >> 8) + (x >> 7 & 1) - 64) & 0xFF)); x = (x + st) & 0xFFFF
        return out
    dA, dB, r, lines, alpha = line_class(k & 3); hx, hy = ek(k & 3)
    E = fx * hx + fy * hy
    for A0, Q0, n in lines:
        A = (A0 + npd) & 0xFFFFFF; Q = (Q0 + E) & 0xFFFFFF
        q = (Q >> 8) & 0xFFFF; neg = Q & 0x800000
        if neg: q = (-q) & 0xFFFF
        LQ = (llog(q) + LOG73 + 2048 + 256 - LDMIN) & 0xFFFF
        for _ in range(n):
            d = A >> 8; A = (A + dA) & 0xFFFFFF
            if not DLO <= d < DHI: continue
            t = dt(d); off = lexp((LQ - 2 * t) & 0xFFFF)
            if off >> 8 >= 100: continue
            x = (alpha - off if neg else alpha + off) & 0xFFFF
            if not 56 <= x >> 8 < 168: continue
            out.append((t >> 3, ((x >> 8) + (x >> 7 & 1) - 64) & 0xFF))
    return out
    for A, B in lights(k & 3):
        d = ((A + npd) & 0xFFFFFF) >> 8
        Ld = llog(d); t = Ld - LDMIN
        if t < 0 or (t >> 4) >= NB: continue
        idx = t >> 4
        l = ((B + npl) & 0xFFFFFF) >> 8; neg = l & 0x8000; la = (-l) & 0xFFFF if neg else l
        off2 = lexp((llog(la) - Ld + LOG146) & 0xFFFF)
        if off2 >= 160: continue
        off = (off2 + 1) >> 1
        out.append((idx, (47 - off) & 0xFF if neg else 47 + off))
    return out


def spec(px, py, k, wb, screen):
    """screen: {band: bytearray(97)} (column x at 1 + x; bit = black) -> updated in place."""
    for idx, xc in frame_lights(px, py, k):
        b0, nb, w, data = sprite(idx)
        for u in range(2 * w + 1):
            x = (xc - w + u) & 0xFF
            if x >= W: continue
            for j in range(nb):
                screen[b0 + j][1 + x] &= ~(data[u * nb + j] & mask(wb[x], b0 + j)) & 0xFF


# ---------------------------------------------------------------- tables
def tables():
    """{name: bytes}: CS (C8, S8, -S8 per view), the per-view light lists, the sprites, the masks."""
    T = {"FT": b"".join(form(k) for k in range(4)), "DT": bytes(dt(d) for d in range(DLO, DHI))}
    for k in (0, 2):
        r = rows(k); b = bytearray([len(r)])
        for A, B0, P, CP in r:
            for v, n in ((A, 3), (B0, 3), (P, 3), (CP, 2)): b += (v & ((1 << 8 * n) - 1)).to_bytes(n, "little")
        T["L", k] = bytes(b)
    for k in (1, 3):
        dA, dB, r, lines, alpha = line_class(k); b = bytearray([len(lines)])
        for A0, Q0, n in lines:
            for v, m in ((A0, 3), (Q0, 3), (n, 1), (dA, 3), (alpha, 2)): b += (v & ((1 << 8 * m) - 1)).to_bytes(m, "little")
        T["L", k] = bytes(b)
    for k in ():
        l = lights(k); b = bytearray([len(l)])
        for A, B in l: b += bytes([A & 0xFF, (A >> 8) & 0xFF, (A >> 16) & 0xFF, B & 0xFF, (B >> 8) & 0xFF, (B >> 16) & 0xFF])
        T["L", k] = bytes(b)
    for i in range(NB):
        b0, nb, w, data = sprite(i); assert nb, i; T["S", i] = bytes([b0, nb, w]) + bytes(~v & 0xFF for v in data)   # (inverted)
    T["MK"] = bytes(~mask(wb, b) & 0xFF for b in range(4) for wb in range(32, 64))   # (complemented: per band, by wb)
    return T


# ---------------------------------------------------------------- native
def st_ro(a, src1, off0, ireg): a.buf += bytes([0x80 | ireg, _byte1_reg1(off0, True), _byte2_reg2(src1)])


NPD, NPL = 0x20, 0x28                                # bank 0: -Pd, -Pl (24-bit)
X1, MI = 0x0E, 0x0F                                   # bank 0: x + 1, the mask index
AR, BR = 0x60, 0x68                                   # bank 1: the entry's A, B (24-bit)
FX, FY = 0x12, 0x13                                   # bank 0: the position within the grid square
LDS, CNT, IDX, SGN, PLO, PHI = 0x64, 0x66, 0x67, 0x6F, 0x6C, 0x6D
LQ, NN, SGN, OFF = 0x6E, 0x63, 0x6B, 0x12            # lines: bank 1 LQ, lights left, Q's sign; bank 0 d - DLO
POS, DX, CPR = 0x68, 0x6A, 0x6E                       # bank 1, rows: x (8.8, biased), its step, the row's CP
NC, WB0 = 0x4F, 0x0F                                  # bank 1: columns left; bank 0: wb


def emit_lights(a, where):
    """LIGHTS: after the column render (WBA written)."""
    a.label("LIGHTS")
    a.movrr0(0x1D, N.KVIEW); a.movrr(0x57, 0x1D); a.an(0x57, 3); a.movrr0(0x1D, 0x57)
    for _ in range(4): a.clc(); a.rou(0x57)
    a.subrr(0x57, 0x1D); a.movrr0(0x08, 0x57); a.ld0(0x09, 0)                  # 15 (k & 3): the forms
    a.ld(0x58, where["FT"] & 0xFF); a.ld(0x59, where["FT"] >> 8); a.addm(0x58, 0x08, 2)
    a.movrr0(0x39, 0x58); a.movrr0(0x1D, 0x59); a.movrr(0x79, 0x1D)
    for p, f in ((N.PX, FX), (N.PY, FY)):                                       # position within the grid square
        a.movrr(0x57, p); a.an(0x57, GS - 1); a.movrr0(f, 0x57)
    a.movrr0(0x1D, N.KVIEW); a.movrr(0x57, 0x1D); a.clc(); a.rod(0x57); a.clc(); a.rod(0x57)   # k >> 2 quarter turns
    rq = L("rq"); rd = L("rd")
    a.label(rq); a.an(0x57, 0xFF); a.jmp(rd, cc="NZ", neg=True)
    a.ld(0x56, GS); a.subrr(0x56, FX)                    # (x, y) -> (y, GS - x)
    a.movrr(0x58, FY); a.movrr0(FX, 0x58); a.movrr0(FY, 0x56); a.sb(0x57, 1); a.jmp(rq)
    a.label(rd)
    for dst in (NPD, NPL):
        a.cal("LFORM")
        for r in range(3): a.movrr0(dst + r, 0x50 + r)
    a.cal("LFORM")                                                              # E in $50..$52
    # the view's list
    a.movrr0(0x1D, N.KVIEW); a.movrr(0x57, 0x1D); a.an(0x57, 3); a.movrr0(0x10, 0x57)
    a.ldw(0, where["LLO"]); a.ld_ro(0x58, 0x10); a.ldw(0, where["LHI"]); a.ld_ro(0x59, 0x10)
    a.movrr0(0x39, 0x58); a.movrr0(0x1D, 0x59); a.movrr(0x79, 0x1D)
    a.ldm(CNT, CNT, ireg=1)
    a.movrr0(0x1D, N.KVIEW); a.movrr(0x57, 0x1D); a.an(0x57, 1); a.jmp("lr_go", cc="NZ", neg=True)   # even views: by rows
    for r in range(3): a.movrr0(NPL + r, 0x50 + r)                             # odd views: E replaces Pl
    emit_lines(a, where)
    emit_rows(a); emit_ldep(a, where)
    a.label("LFORM")                                                            # $50..$52 = fx a + fy b + K (I1: -a, -b, K)
    for n, f in enumerate((FX, FY)):
        a.ldm(0x58, 0x58, ireg=1); a.movrr0(N.KP, 0x58); a.ld0(N.T1 + 1, 0); a.movrr(0x57, f); a.movrr0(N.T1, 0x57); a.cal("MUL")
        if n: a.addm(0x50, 0x18, 3)
        for r in range(3): a.movrr0(0x18 + r, 0x50 + r)
    a.ldm(0x58, 0x5A, ireg=1)
    for r in range(3): a.movrr0(0x18 + r, 0x58 + r)
    a.addm(0x50, 0x18, 3); a.rtn()
    a.label("LSPR")                                                             # xc in $57, IDX: one sprite
    # the sprite
    a.movrr0(0x1C, 0x57)
    a.movrr0(0x10, IDX); a.ldw(0, where["SLO"]); a.ld_ro(0x58, 0x10); a.ldw(0, where["SHI"]); a.ld_ro(0x59, 0x10)
    a.movrr0(0x39, 0x58); a.movrr0(0x1D, 0x59); a.movrr(0x79, 0x1D)
    a.ldm(0x5A, 0x5C, ireg=1)                                                   # b0, nb, w
    a.movrr(0x57, 0x1C); a.movrr0(0x1D, 0x5C); a.subrr(0x57, 0x1D); a.movrr0(0x1C, 0x57)   # x0 = xc - w (-60..127)
    a.movrr(NC, 0x1D); a.addrr(NC, 0x1D); a.sb(NC, 0xFF)                        # n = 2w + 1
    ps = L("cp"); a.an(0x57, 0x80); a.jmp(ps, cc="NZ", neg=True)                 # x0 < 0: clip the left
    a.addrr(NC, 0x1C); a.movrr0(0x1D, NC); a.movrr(0x57, 0x1D); a.an(0x57, 0x80); a.jmp("lt_rt", cc="NZ")
    a.an(NC, 0xFF); a.jmp("lt_rt", cc="NZ", neg=True)
    a.movrr(0x56, 0x1C); a.xr(0x56, 0xFF); a.sb(0x56, 0xFF)                      # skip = -x0 columns: nb bytes each
    one = L("c1"); a.movrr0(0x1D, 0x5B); a.movrr(0x57, 0x1D); a.sb(0x57, 1); a.jmp(one, cc="NZ", neg=True)
    a.clc(); a.rou(0x56)
    a.label(one)
    a.movrr(0x58, 0x39); a.movrr0(0x1D, 0x79); a.movrr(0x59, 0x1D)
    a.movrr0(0x08, 0x56); a.ld0(0x09, 0); a.addm(0x58, 0x08, 2)
    a.movrr0(0x39, 0x58); a.movrr0(0x1D, 0x59); a.movrr(0x79, 0x1D)
    a.ld0(0x1C, 0)
    a.label(ps)
    a.movrr(0x57, 0x1C); a.sb(0x57, W); a.jmp("lt_rt", cc="C", neg=True)          # x0 >= 95: off the right
    a.movrr(0x56, 0x1C); a.movrr0(0x1D, NC); a.addrr(0x56, 0x1D); a.sb(0x56, W + 1); rc = L("cr")
    a.jmp(rc, cc="C"); a.ld(NC, W); a.subrr(NC, 0x1C)                           # x0 + n > 95: n = 95 - x0
    a.label(rc)
    a.movrr(0x57, 0x1C); a.sb(0x57, 0xFF); a.movrr0(X1, 0x57); a.ld0(0x3A, 0)
    # the bands: b0 at run time (I0 low byte, the bitmap pages); a loop each for nb = 1, 2
    mk = where["MK"] - 32
    a.movrr0(0x1D, 0x5A); a.movrr(0x57, 0x1D); a.sb(0x57, (256 - N.BM) & 0xFF); a.movrr0(0x24, 0x57)
    a.sb(0x57, 0xFF); a.movrr0(0x25, 0x57)                                      # bitmap pages (bank 0)
    a.movrr(0x57, 0x1D)
    for _ in range(5): a.clc(); a.rou(0x57)
    a.sb(0x57, (256 - (mk & 0xFF)) & 0xFF); a.movrr0(0x1D, 0x57); a.movrr(0x5D, 0x1D)
    a.sb(0x57, 256 - 32); a.movrr0(0x1D, 0x57); a.movrr(0x5E, 0x1D)            # mask bases (I0 low)
    a.ld0(0x1D, mk >> 8); a.movrr(0x78, 0x1D)
    v2 = L("p2"); a.movrr0(0x1D, 0x5B); a.movrr(0x57, 0x1D); a.sb(0x57, 1); a.jmp(v2, cc="NZ")
    for nb, lab in ((1, L("p1")), (2, v2)):
        a.label(lab)
        a.ld(0x7A, N.WBA >> 8); a.ld_ro(0x56, X1, 2); a.movrr0(WB0, 0x56)
        for b in range(nb):                                                     # bitmap &= ~sprite | ~mask
            a.movrr0(0x38, 0x5D + b); a.ld_ro(0x4D, WB0, 0); a.ldm(0x4C, 0x4C, ireg=1)
            a.movrr0(0x1D, 0x4D); a.orrr(0x4C, 0x1D)
            a.movrr(0x7A, 0x24 + b); a.ld_ro(0x4E, X1, 2); a.movrr0(0x1D, 0x4C); a.andrr(0x4E, 0x1D); st_ro(a, 0x4E, X1, 2)
        a.movrr(0x57, X1); a.sb(0x57, 0xFF); a.movrr0(X1, 0x57)
        a.sb(NC, 1); a.jmp(lab, cc="NZ"); a.jmp("lt_rt")
    a.label("lt_rt"); a.rtn()


def emit_lines(a, where):
    """Per line: A0, Q0, N, dA, alpha (12 bytes). Q = Q0 + E; LQ = LOG(|Q| >> 8) + LOG 73 + 8; per light
    (d = A >> 8 in [DLO, DHI), A += dA): LOG d and the bucket from tables, x = alpha +- EXP(LQ - LOG d)."""
    a.label("ll_lp")
    a.ldm(AR, AR + 2, ireg=1); a.ldm(BR, BR + 2, ireg=1); a.ldm(NN, NN, ireg=1); a.ldm(0x58, 0x5C, ireg=1)
    a.movrr(PLO, 0x39); a.movrr0(0x1D, 0x79); a.movrr(PHI, 0x1D)
    for r in range(3): a.movrr0(0x18 + r, 0x58 + r)                             # dA (bank 0)
    a.movrr0(0x14, 0x5B); a.movrr0(0x15, 0x5C)                                  # alpha (bank 0)
    a.addm(AR, NPD, 3); a.addm(BR, NPL, 3)
    a.movrr0(0x00, BR + 1); a.movrr0(0x01, BR + 2); a.ld(SGN, 0)
    a.movrr0(0x1D, BR + 2); a.movrr(0x57, 0x1D); a.an(0x57, 0x80); ps = L("qp"); a.jmp(ps, cc="NZ", neg=True)
    a.ld(SGN, 1); N.neg16(a, 0x00)
    a.label(ps)
    a.cal("LOG")
    c = (LOG73 + 2048 + 256 - LDMIN) & 0xFFFF                                   # (Q / 2)
    a.movrr(0x58, 0x02); a.movrr(0x59, 0x03); a.ld0(0x10, c & 0xFF); a.ld0(0x11, c >> 8); a.addm(0x58, 0x10, 2)
    for r in range(2): a.movrr0(0x1D, 0x58 + r); a.movrr(LQ + r, 0x1D)
    a.label("ll_l")
    emit_depth(a, "ll_nx")
    a.movrr0(0x10, LDS); a.ld0(0x11, 0)
    for r in range(2): a.movrr0(0x1D, LQ + r); a.movrr(0x58 + r, 0x1D)
    a.subm(0x58, 0x10, 2); a.subm(0x58, 0x10, 2); a.movrr0(0x02, 0x58); a.movrr0(0x03, 0x59); a.cal("EXP")   # off (8.8 columns)
    a.movrr0(0x1D, 0x59); a.movrr(0x57, 0x1D); a.sb(0x57, 100); a.jmp("ll_nx", cc="C", neg=True)
    a.movrr0(0x08, 0x58); a.movrr0(0x09, 0x59); a.movrr(0x58, 0x14); a.movrr(0x59, 0x15)
    ng = L("lg"); dn = L("ld"); a.an(SGN, 0xFF); a.jmp(ng, cc="NZ"); a.addm(0x58, 0x08, 2); a.jmp(dn)
    a.label(ng); a.subm(0x58, 0x08, 2)
    a.label(dn)
    a.movrr0(0x1D, 0x59); a.movrr(0x57, 0x1D); a.sb(0x57, 56); a.sb(0x57, 112); a.jmp("ll_nx", cc="C", neg=True)
    a.movrr0(0x1D, 0x59); a.movrr(0x57, 0x1D); a.an(0x58, 0x80); rn = L("ln"); a.jmp(rn, cc="NZ", neg=True); a.sb(0x57, 0xFF)
    a.label(rn); a.sb(0x57, 64)
    a.cal("LSPR")
    a.label("ll_nx")
    a.addm(AR, 0x18, 3); a.sb(NN, 1); a.jmp("ll_l", cc="NZ")
    a.movrr0(0x39, PLO); a.movrr0(0x1D, PHI); a.movrr(0x79, 0x1D)
    a.sb(CNT, 1); a.jmp("ll_lp", cc="NZ")
    a.rtn()


def emit_depth(a, rej):
    """d = AR >> 8 (24-bit): rejected unless DLO <= d < DHI; LOG d -> LDS, the bucket -> IDX (LDEP)."""
    a.cal("LDEP"); a.movrr0(0x1D, IDX); a.movrr(0x57, 0x1D); a.sb(0x57, NB); a.jmp(rej, cc="C", neg=True)


def emit_ldep(a, where):
    """LDEP: d = AR >> 8 in [DLO, DHI): t = (LOG d - LDMIN) / 2 (table) -> LDS, the bucket t >> 3 -> IDX;
    IDX = $FF if out of range."""
    a.label("LDEP"); rej = "dp_no"
    a.movrr0(0x1D, AR + 1); a.movrr(0x58, 0x1D); a.movrr0(0x1D, AR + 2); a.movrr(0x59, 0x1D)
    a.movrr0(0x1D, 0x59); a.movrr(0x57, 0x1D); a.an(0x57, 0x80); a.jmp(rej, cc="NZ")
    a.ld0(0x08, DLO & 0xFF); a.ld0(0x09, DLO >> 8); a.subm(0x58, 0x08, 2)
    a.an(0x59, 0xFF); a.jmp(rej, cc="NZ")
    a.movrr0(0x1D, 0x58); a.movrr(0x57, 0x1D); a.sb(0x57, DHI - DLO); a.jmp(rej, cc="C", neg=True)
    a.movrr0(OFF, 0x58); a.ldw(0, where["DT"]); a.ld_ro(LDS, OFF)
    a.movrr0(0x1D, LDS); a.movrr(IDX, 0x1D)
    for _ in range(3): a.clc(); a.rod(IDX)
    a.rtn()
    a.label(rej); a.ld(IDX, 0xFF); a.rtn()


def emit_rows(a):
    """The even views: rows of lights at one depth (A), one sprite, evenly spaced columns. Per row: the
    first light's lateral l = B0 - Pl (+ P if negative), then x = 47 + 73 l / d + n 73 P / d (8.8, biased
    by 64 columns), n = 0, 1, .. and -1, -2, .. while on screen."""
    a.label("lr_go")
    a.label("lr_lp")
    a.ldm(AR, AR + 2, ireg=1); a.ldm(BR, BR + 2, ireg=1); a.ldm(0x58, 0x5A, ireg=1); a.ldm(CPR, CPR + 1, ireg=1)
    a.movrr(PLO, 0x39); a.movrr0(0x1D, 0x79); a.movrr(PHI, 0x1D)
    for r in range(3): a.movrr0(0x08 + r, 0x58 + r)                             # P
    a.addm(AR, NPD, 3); a.addm(BR, NPL, 3)
    a.movrr0(0x1D, BR + 2); a.movrr(0x57, 0x1D); a.an(0x57, 0x80); ps = L("rp"); a.jmp(ps, cc="NZ", neg=True)
    a.addm(BR, 0x08, 3)
    a.label(ps)
    emit_depth(a, "lr_nx")
    # off = EXP(LOG(l >> 8) + LOG73 + 8 - LOG d); dx = EXP(CP - LOG d)  (8.8 columns)
    a.movrr0(0x00, BR + 1); a.movrr0(0x01, BR + 2); a.cal("LOG")
    c = (LOG73 + 2048 - LDMIN) & 0xFFFF
    a.movrr(0x58, 0x02); a.movrr(0x59, 0x03); a.ld0(0x10, c & 0xFF); a.ld0(0x11, c >> 8); a.addm(0x58, 0x10, 2)
    a.movrr0(0x10, LDS); a.ld0(0x11, 0); a.subm(0x58, 0x10, 2); a.subm(0x58, 0x10, 2)   # - LOG d (2 t + LDMIN)
    a.movrr0(0x02, 0x58); a.movrr0(0x03, 0x59); a.cal("EXP")
    a.movrr0(0x14, 0x58); a.movrr0(0x1D, 0x59); a.movrr(0x57, 0x1D); a.sb(0x57, 256 - 111); a.movrr0(0x15, 0x57)   # x0 (+ 111: biased)
    a.movrr0(0x16, LDS); a.ld0(0x17, 0); a.subm(CPR, 0x16, 2); a.subm(CPR, 0x16, 2)
    a.movrr0(0x02, CPR); a.movrr0(0x03, CPR + 1); a.cal("EXP")
    for r in range(2): a.movrr0(0x1D, 0x58 + r); a.movrr(DX + r, 0x1D)
    for sub, lab in ((False, "lr_r"), (True, "lr_l")):
        a.movrr(POS, 0x14); a.movrr(POS + 1, 0x15)
        if sub: a.movrr0(0x08, DX); a.movrr0(0x09, DX + 1); a.subm(POS, 0x08, 2)
        a.label(lab)
        a.movrr0(0x1D, POS + 1); a.movrr(0x57, 0x1D); a.sb(0x57, 56); a.sb(0x57, 112)
        a.jmp("lr_l0" if not sub else "lr_nx", cc="C", neg=True)               # off screen: this side done
        a.movrr0(0x1D, POS + 1); a.movrr(0x57, 0x1D); a.movrr0(0x1D, POS); a.movrr(0x56, 0x1D)
        rn = L("rn"); a.an(0x56, 0x80); a.jmp(rn, cc="NZ", neg=True); a.sb(0x57, 0xFF)
        a.label(rn); a.sb(0x57, 64)
        a.cal("LSPR")
        a.movrr0(0x08, DX); a.movrr0(0x09, DX + 1)
        (a.subm if sub else a.addm)(POS, 0x08, 2)
        a.jmp(lab)
        if not sub: a.label("lr_l0")
    a.label("lr_nx")
    a.movrr0(0x39, PLO); a.movrr0(0x1D, PHI); a.movrr(0x79, 0x1D)
    a.sb(CNT, 1); a.jmp("lr_lp", cc="NZ")
    a.rtn()
