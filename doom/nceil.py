#!/usr/bin/env python3
"""Ceiling lights: a black ceiling with a circular light at the centre of every map cell, drawn as
sprites. Only the lights within DMAX cells are drawn (no small distant ones).

Per frame: the camera's fraction within its cell, rotated into the view (4 MUL): -Pd, -Pl. Per
view, a list of the cell offsets (i, j) whose light can be in view, each with its centre rotated
(A = depth, B = lateral, x 127 x 256, 24-bit). Per light: d = A - Pd, l = B - Pl (>> 8: cells x 127),
skipped if its cell is a wall (WMP) or d is out of range. The sprite by log d (1/16 octave buckets:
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

DIAM = 0.24                                           # light diameter, cells
DMIN, DMAX = 152, 762                                 # depth range, cells x 254 (0.6 .. 3.0)
STEP = 16                                             # bucket: 1/16 octave of d
LDMIN = M.ilog(DMIN)
NB = (M.ilog(DMAX) - LDMIN) // STEP + 1
LOG146 = M.ilog(146)                                  # 2 x 73.2 columns per unit of l / d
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
    """[(i, j, A, B)]: the cell offsets whose light can be in range and in view from anywhere in the cell;
    A, B = the centre's depth and lateral x 127 x 256 / 128 (exact). Views k and k + 4 share them, the
    offsets turned a quarter."""
    c, s = cs(k); out = []
    for j in range(-4, 5):
        for i in range(-4, 5):
            ok = False
            for fx in range(0, 256, 32):
                for fy in range(0, 256, 32):
                    dx, dy = 256 * i + 128 - fx, 256 * j + 128 - fy
                    d, l = (dx * c + dy * s) / 128, (-dx * s + dy * c) / 128
                    if DMIN * 0.9 <= d <= DMAX * 1.05 and abs(l) <= d * O.PLANE * 1.5 + 20: ok = True
            if ok:
                A = (2 * i + 1) * c + (2 * j + 1) * s
                B = -(2 * i + 1) * s + (2 * j + 1) * c
                out.append((i, j, A, B))
    return out


def sprite(idx):
    """(b0, nb, w, bytes column-major): the light at the bucket's middle depth, on the centre column."""
    d = 2 ** ((LDMIN + STEP * idx + STEP / 2) / 256) / 254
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


NB = next((i for i in range(NB) if not sprite(i)[1]), NB)       # (beyond: under a pixel; not drawn)


def mask(wb, b): return M.lcd_bits(sum(1 << (y - 8 * b) for y in range(8 * b, 8 * b + 8) if y < 63 - wb))


def frame_lights(px, py, k, wmp):
    """The native code's lights: [(idx, xc)]."""
    c, s = cs(k); fx, fy = px & 255, py & 255; cell = ((py >> 8) * 16 + (px >> 8)) & 0xFF
    npd = 2 * (-(fx * c) - fy * s); npl = 2 * (fx * s - fy * c); out = []
    for i, j, A, B in lights(k & 3):
        for _ in range(k >> 2): i, j = -j, i
        if not wmp[(cell + 16 * j + i) & 0xFF]: continue
        A, B = A << 8, B << 8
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


def spec(px, py, k, wb, screen, wmp):
    """screen: {band: bytearray(97)} (column x at 1 + x; bit = black) -> updated in place."""
    for idx, xc in frame_lights(px, py, k, wmp):
        b0, nb, w, data = sprite(idx)
        for u in range(2 * w + 1):
            x = (xc - w + u) & 0xFF
            if x >= W: continue
            for j in range(nb):
                screen[b0 + j][1 + x] &= ~(data[u * nb + j] & mask(wb[x], b0 + j)) & 0xFF


# ---------------------------------------------------------------- tables
def tables():
    """{name: bytes}: CS (C8, S8, -S8 per view), the per-view light lists, the sprites, the masks."""
    T = {"CS": bytes(v & 0xFF for k in range(N.VIEWS) for v in (cs(k)[0], cs(k)[1], -cs(k)[1]))}
    for k in range(4):
        l = lights(k); b = bytearray([len(l)])
        for i, j, A, B in l: b += bytes([A & 0xFF, (A >> 8) & 0xFF, B & 0xFF, (B >> 8) & 0xFF, i & 0xFF, j & 0xFF])
        T["L", k] = bytes(b)
    for i in range(NB):
        b0, nb, w, data = sprite(i); assert nb, i; T["S", i] = bytes([b0, nb, w]) + data
    T["MK"] = bytes(mask(wb, b) for wb in range(32, 64) for b in range(4))
    return T


# ---------------------------------------------------------------- native
def st_ro(a, src1, off0, ireg): a.buf += bytes([0x80 | ireg, _byte1_reg1(off0, True), _byte2_reg2(src1)])


NPD, NPL = 0x20, 0x28                                # bank 0: -Pd, -Pl (24-bit)
X1, MI = 0x0E, 0x0F                                   # bank 0: x + 1, the mask index
AR, QQ, BR = 0x60, 0x63, 0x68                         # bank 1: the entry's A, B (x 256: 24-bit); the quarter turn
RI, RJ = 0x5D, 0x5E                                   # bank 1: the cell offset
LDS, CNT, IDX, SGN, CELLB, PLO, PHI = 0x64, 0x66, 0x67, 0x6F, 0x6E, 0x6C, 0x6D
PG, NBR, WC = 0x6B, 0x5D, 0x4F


def emit_lights(a, where):
    """LIGHTS: after the column render (WBA written)."""
    a.label("LIGHTS")
    cst = where["CS"]
    a.movrr0(0x1D, N.KVIEW); a.movrr(0x57, 0x1D); a.addrr(0x57, 0x1D); a.addrr(0x57, 0x1D)   # 3k
    a.movrr0(0x10, 0x57)                                                        # (the view's C8, S8, -S8)
    for n, (dst, src, kof) in enumerate(((NPD, N.PX, 0), (NPD, N.PY, 1), (NPL, N.PX, 2), (NPL, N.PY, 0))):
        a.ldw(0, cst + kof); a.ld_ro(0x58, 0x10); a.movrr0(N.KP, 0x58)
        a.ld0(N.T1 + 1, 0); a.movrr(0x57, src); a.movrr0(N.T1, 0x57); a.cal("MUL")
        if n in (0, 2):
            for r in range(3): a.movrr0(dst + r, 0x50 + r)
        else:
            a.addm(0x50, dst, 3); a.clc(); a.rou(0x50); a.rou(0x51); a.rou(0x52)   # x 2
            for r in range(3): a.movrr0(dst + r, 0x50 + r)
    a.movrr(0x57, N.PY + 1)
    for _ in range(4): a.clc(); a.rou(0x57)
    a.addrr(0x57, N.PX + 1); a.movrr0(0x1D, 0x57); a.movrr(CELLB, 0x1D)
    # the view's list
    a.movrr0(0x1D, N.KVIEW); a.movrr(QQ, 0x1D); a.movrr(0x57, 0x1D); a.an(0x57, 3); a.movrr0(0x10, 0x57)
    for _ in range(2): a.clc(); a.rod(QQ)
    a.ldw(0, where["LLO"]); a.ld_ro(0x58, 0x10); a.ldw(0, where["LHI"]); a.ld_ro(0x59, 0x10)
    a.movrr0(0x39, 0x58); a.movrr0(0x1D, 0x59); a.movrr(0x79, 0x1D)
    a.ldm(CNT, CNT, ireg=1)
    a.label("lt_lp")
    a.ld(AR, 0); a.ldm(AR + 1, AR + 2, ireg=1); a.ld(BR, 0); a.ldm(BR + 1, BR + 2, ireg=1); a.ldm(RI, RJ, ireg=1)
    a.movrr(PLO, 0x39); a.movrr0(0x1D, 0x79); a.movrr(PHI, 0x1D)
    h = L("rh"); a.movrr0(0x1D, QQ); a.movrr(0x57, 0x1D); a.an(0x57, 2); a.jmp(h, cc="NZ", neg=True)   # q & 2: (-i, -j)
    for r in (RI, RJ): a.xr(r, 0xFF); a.sb(r, 0xFF)
    a.label(h)
    h = L("rq"); a.movrr0(0x1D, QQ); a.movrr(0x57, 0x1D); a.an(0x57, 1); a.jmp(h, cc="NZ", neg=True)   # q & 1: (-j, i)
    a.movrr0(0x1C, RI); a.xr(RJ, 0xFF); a.sb(RJ, 0xFF); a.movrr0(0x1D, RJ); a.movrr(RI, 0x1D); a.movrr(RJ, 0x1C)
    a.label(h)
    a.movrr0(0x1D, RJ); a.movrr(0x57, 0x1D)
    for _ in range(4): a.clc(); a.rou(0x57)
    a.movrr0(0x1D, RI); a.addrr(0x57, 0x1D); a.movrr0(0x1D, CELLB); a.addrr(0x57, 0x1D)
    a.movrr0(0x38, 0x57); a.ld(0x78, where["WMP"] >> 8); a.ldm(0x57, 0x57, ireg=0)
    a.an(0x57, 0xFF); a.jmp("lt_nx", cc="NZ", neg=True)
    a.addm(AR, NPD, 3); a.addm(BR, NPL, 3)
    a.movrr0(0x00, AR + 1); a.movrr0(0x01, AR + 2); a.cal("LOG")
    a.movrr(0x58, 0x02); a.movrr(0x59, 0x03); a.movrr(LDS, 0x02); a.movrr(LDS + 1, 0x03)
    a.ld0(0x10, LDMIN & 0xFF); a.ld0(0x11, LDMIN >> 8); a.subm(0x58, 0x10, 2)
    a.movrr(0x57, 0x59); a.an(0x57, 0x80); a.jmp("lt_nx", cc="NZ")              # d below DMIN
    for _ in range(4): a.clc(); a.rod(0x59); a.rod(0x58)
    a.an(0x59, 0xFF); a.jmp("lt_nx", cc="NZ")
    a.movrr0(0x1D, 0x58); a.movrr(0x57, 0x1D); a.sb(0x57, NB); a.jmp("lt_nx", cc="C", neg=True)
    a.movrr(IDX, 0x1D)
    # l: sign, |l|, LOG
    a.movrr0(0x00, BR + 1); a.movrr0(0x01, BR + 2); a.ld(SGN, 0)
    a.movrr0(0x1D, BR + 2); a.movrr(0x57, 0x1D); a.an(0x57, 0x80); ps = L("lp"); a.jmp(ps, cc="NZ", neg=True)
    a.ld(SGN, 1); N.neg16(a, 0x00)
    a.label(ps)
    a.cal("LOG")
    a.movrr(0x58, 0x02); a.movrr(0x59, 0x03); a.movrr0(0x10, LDS); a.movrr0(0x11, LDS + 1); a.subm(0x58, 0x10, 2)
    a.ld0(0x10, LOG146 & 0xFF); a.ld0(0x11, LOG146 >> 8); a.addm(0x58, 0x10, 2)
    a.movrr0(0x02, 0x58); a.movrr0(0x03, 0x59); a.cal("EXP")                   # off2 in $58, $59
    a.an(0x59, 0xFF); a.jmp("lt_nx", cc="NZ")
    a.movrr0(0x1D, 0x58); a.movrr(0x57, 0x1D); a.sb(0x57, 160); a.jmp("lt_nx", cc="C", neg=True)
    a.sb(0x58, 0xFF); a.clc(); a.rod(0x58)                                      # off = (off2 + 1) >> 1
    a.ld(0x57, 47); a.movrr0(0x1D, 0x58); ng = L("lg"); dn = L("ld")
    a.an(SGN, 0xFF); a.jmp(ng, cc="NZ"); a.addrr(0x57, 0x1D); a.jmp(dn)
    a.label(ng); a.subrr(0x57, 0x1D)
    a.label(dn)                                                                 # xc in $57
    # the sprite
    a.movrr0(0x1C, 0x57)
    a.movrr0(0x10, IDX); a.ldw(0, where["SLO"]); a.ld_ro(0x58, 0x10); a.ldw(0, where["SHI"]); a.ld_ro(0x59, 0x10)
    a.movrr0(0x39, 0x58); a.movrr0(0x1D, 0x59); a.movrr(0x79, 0x1D)
    a.ldm(0x5A, 0x5C, ireg=1)                                                   # b0, nb, w
    a.movrr(0x57, 0x1C); a.movrr0(0x1D, 0x5C); a.subrr(0x57, 0x1D); a.sb(0x57, 0xFF); a.movrr0(X1, 0x57)   # x0 + 1
    a.movrr(WC, 0x1D); a.addrr(WC, 0x1D); a.sb(WC, 0xFF)                       # 2w + 1 columns
    a.ldw(0, where["MK"] - 128); a.ld0(0x3A, 0)
    a.label("lt_col")
    a.movrr0(0x1D, 0x5B); a.movrr(NBR, 0x1D)
    a.movrr(0x57, X1); a.sb(0x57, 1); a.sb(0x57, W); nv = L("lv"); a.jmp(nv, cc="C")   # x < 95: valid
    a.label("lt_sk"); a.ldm(0x4C, 0x4C, ireg=1); a.sb(NBR, 1); a.jmp("lt_sk", cc="NZ"); a.jmp("lt_cn")
    a.label(nv)
    a.ld(0x7A, N.WBA >> 8); a.ld_ro(0x56, X1, 2)
    a.clc(); a.rou(0x56); a.clc(); a.rou(0x56); a.movrr0(0x1D, 0x5A); a.addrr(0x56, 0x1D); a.movrr0(MI, 0x56)
    a.movrr0(0x1D, 0x5A); a.ld(PG, N.BM); a.addrr(PG, 0x1D)
    a.label("lt_b")
    a.ldm(0x4C, 0x4C, ireg=1); a.ld_ro(0x4D, MI, 0)
    a.movrr0(0x1D, 0x4D); a.andrr(0x4C, 0x1D); a.inv(0x4C)
    a.movrr0(0x1D, PG); a.movrr(0x7A, 0x1D); a.ld_ro(0x4E, X1, 2)
    a.movrr0(0x1D, 0x4C); a.andrr(0x4E, 0x1D); st_ro(a, 0x4E, X1, 2)
    a.movrr(0x57, MI); a.sb(0x57, 0xFF); a.movrr0(MI, 0x57); a.sb(PG, 0xFF)
    a.sb(NBR, 1); a.jmp("lt_b", cc="NZ")
    a.label("lt_cn")
    a.movrr(0x57, X1); a.sb(0x57, 0xFF); a.movrr0(X1, 0x57)
    a.sb(WC, 1); a.jmp("lt_col", cc="NZ")
    a.label("lt_nx")
    a.movrr0(0x39, PLO); a.movrr0(0x1D, PHI); a.movrr(0x79, 0x1D)
    a.sb(CNT, 1); a.jmp("lt_lp", cc="NZ")
    a.rtn()
