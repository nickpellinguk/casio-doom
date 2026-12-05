#!/usr/bin/env python3
"""Native walls by run projection, stage 1: visibility.

Per frame, for each run in the current cell's visible list (nruns.py) that faces the viewer:
la = LOG(D) (D: the distance to the run's line along its axis); the run's columns are those whose
along position p + sb * off(x), off = EXP(la + LS[x]), falls in [a0, a1 + 1) cells - found by binary
search (along is monotone across the columns whose rays head the run's way) with log compares,
LOG(|t|) once per end; each column takes the nearest run (smallest L = la + LD[x]). Output: per
column the face (axis | sign, la) as nspan.py's phase 2 reads it.

Column tables are field-major (one page per field, kc 0/1 and 2/3 sharing a page at offsets 0 and
128), so a column's field is one indexed load.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nspan as S, nruns as R, rcast as RCS, zfix as M

W, BIAS = S.W, S.BIAS
NEG = S.NW.NEG
RUNS, PVS = R.RUNS, R.PVS


def lgi(v): return NEG if v <= 0 else M.ilog(v)


def valid(T, axis, s):
    xs = [x for x in range(W) if (T[x][6] if axis == 0 else T[x][7]) == s]
    if not xs: return 0, 0
    assert xs == list(range(xs[0], xs[-1] + 1))
    return xs[0], xs[-1] + 1


def ge(T, x, axis, la, t):
    """along offset sb * off(x) >= t, in logs."""
    ls = T[x][2] if axis == 0 else T[x][3]
    sb = T[x][7] if axis == 0 else T[x][6]
    if sb > 0: return True if t <= 0 else la + ls >= lgi(t)
    return False if t > 0 else (la + ls <= lgi(-t) if t < 0 else False)


def first_flip(T, v0, v1, pred):
    """Binary search: the first x in [v0, v1) where pred differs from pred(v0) (v1 if none)."""
    p0 = pred(v0); lo, hi = v0 + 1, v1                    # answer in [lo, hi]
    while lo < hi:
        m = (lo + hi) // 2
        if pred(m) != p0: hi = m
        else: lo = m + 1
    return lo, p0


LOGS = []
IDS = []


def sflip(T, axis):
    """The first column whose ray's along sign differs from column 0's (95 if none)."""
    sb = [(T[x][7] if axis == 0 else T[x][6]) > 0 for x in range(W)]
    return next((x for x in range(W) if sb[x] != sb[0]), W)


def edge(T, v0, v1, axis, la, t):
    """(E, P0): ge(t) at v0 and its first flip in [v0, v1). The sign splits the range at xs: on one
    side ge is fixed, on the other a log compare searched alone (as the native code does)."""
    gx = sflip(T, axis); xs = gx if v0 < gx < v1 else v1
    pos = (T[v0][7] if axis == 0 else T[v0][6]) > 0
    if t == 0: return xs, pos
    c = t < 0                                             # the fixed side's value
    th = lgi(abs(t))
    cmp = (lambda x: la + (T[x][2] if axis == 0 else T[x][3]) >= th) if t > 0 else \
          (lambda x: la + (T[x][2] if axis == 0 else T[x][3]) <= th)
    if pos == c:                                          # [v0, xs) is the fixed side
        if xs == v1: return v1, c
        if cmp(xs) != c: return xs, c
        return first_flip(T, xs, v1, cmp)[0], c
    f, pn = first_flip(T, v0, xs, cmp)
    if f < xs or xs == v1: return f, pn
    return (xs if c != pn else v1), pn


def vis(px, py, k):
    T = RCS.log_tables(k)
    cell = (py >> 8) * 16 + (px >> 8)
    ZL, ZF = [None] * W, [None] * W; ZI = [0xFF] * W; LOGS.clear()
    for i in PVS[cell]:
        axis, s, line, a0, a1 = RUNS[i]
        p, q = (px, py) if axis == 0 else (py, px)
        D = (line * 256 - p) * s
        if D <= 0: continue
        v0, v1 = valid(T, axis, s)
        if v0 == v1: continue
        la = lgi(D)
        tlo, thi = a0 * 256 - q, (a1 + 1) * 256 - q
        elo, plo = edge(T, v0, v1, axis, la, tlo)
        ehi, phi = edge(T, v0, v1, axis, la, thi)
        # columns with ge(tlo) and not ge(thi)
        def inr(x):
            a = plo if x < elo else not plo
            b = phi if x < ehi else not phi
            return a and not b
        face = (axis, s, D)
        for x in range(v0, v1):
            if not inr(x): continue
            L = la + (T[x][0] if axis == 0 else T[x][1])
            if ZL[x] is None or L < ZL[x]: ZL[x], ZF[x], ZI[x] = L, face, i
    IDS[:] = ZI
    for x in range(W):                                    # (a column no run claimed: its left neighbour's)
        if ZF[x] is None: ZF[x] = ZF[x - 1] if x else next(f for f in ZF if f)
    return T, ZF


def spec(px, py, k):
    T, F = vis(px, py, k)
    return [S.column(F[x], px, py, T, x) for x in range(W)]


def compare(n=30, seed=5):
    import random
    rnd = random.Random(seed); opens = [c for c in range(144) if R.ZM[c] != 0xFF]
    bad = mono = cols = 0
    for _ in range(n):
        c = rnd.choice(opens); px, py = (c % 16) * 256 + rnd.randrange(40, 216), (c // 16) * 256 + rnd.randrange(40, 216)
        for k in range(16):
            T, F = vis(px, py, k)
            truth = [S.cast(px, py, T, x, R.ZM)[0] for x in range(W)]
            bad += sum(a != b for a, b in zip(F, truth)); cols += W
    print(f"{cols} columns: wrong face in {bad}")


if __name__ == "__main__":
    compare()


# ================================================================ native
import native as N
from asm import Asm, CMD, _byte1_reg1, _byte2_reg2
from mac import *
import nspan as S

NW = S.NW
LKB = S.LKB


def st_ro(a, src1, off0, ireg):                     # (I + off) <- src (StRegOffsReg, 12 cycles + fetch)
    a.buf += bytes([0x80 | ireg, _byte1_reg1(off0 & 0x3F, True), _byte2_reg2(src1)])


xorrr0 = S.xr0rr
# ---- ROM layout (test ROM)
FIELDS = ["LDAl", "LDAh", "LDBl", "LDBh", "LSAl", "LSAh", "LSBl", "LSBh", "BA", "BB"]
FPAGES = [0x93 + i for i in range(12)] + [0x31 + i for i in range(8)]   # 20 pages: field f, half h -> FPAGES[2 f + h]
RUNT, VRT, FPT = 0x8000, 0x8080, 0x8100 + 0x20     # runs (4 bytes), valid ranges (8 per k), field pages (2 x 16)
PVSL, PVSH = 0x8200, 0x8300                        # cell -> its list (lo, hi)
COLFREE = [[0xA0A0, 0xB120], [0xB140, 0xBA00], [0xBE00, 0xC000]]
# ---- RAM
ZID, ZLL, ZLH = 0x5700, 0x5800, 0x5900             # per column: nearest run, its L (biased)
RAXS, RLAL, RLAH = 0x5A00, 0x5A40, 0x5A80           # per run: axis | sign, la (biased)


COLEND = [0]


def field_tables():
    """kc -> 95 columns: fields as nspan's records (A, B: the base direction's x and y)."""
    out = {}
    for kc in range(4):
        T = RCS.log_tables(kc)
        for x, (ldx, ldy, lsx, lsy, bx, by, sx, sy) in enumerate(T):
            vals = [ldx & 0xFF, (ldx >> 8) & 0xFF, ldy & 0xFF, (ldy >> 8) & 0xFF, lsx & 0xFF, (lsx >> 8) & 0xFF,
                    lsy & 0xFF, (lsy >> 8) & 0xFF, bx | (0x80 if sx < 0 else 0), by | (0x80 if sy < 0 else 0)]
            for f, v in enumerate(vals): out[(f, kc >> 1, (kc & 1) * 128 + x)] = v
    return out


def data_blobs():
    blobs = []
    # the column types (nwalls.py's), placed in COLFREE
    free = [list(f) for f in COLFREE]
    for key, pg in NW.PAGES.items():
        ty, par = key if isinstance(key, tuple) else (key, 0)
        page = bytearray([0xFF] * 244)
        for i in range(116):
            adr = NW.alloc(free, 8)
            blobs.append((adr, bytes(NW.type_column(NW.TYPES[ty], M.hrep(i), par))))
            page[i], page[128 + i] = adr & 0xFF, adr >> 8
        blobs.append((pg << 8, bytes(page)))
    COLEND[0] = free[1][0]
    blobs += [(NW.TMAP + 0x100 * p, bytes(NW.TMAPS[p][(i & 7) * 32 + (i >> 3)] if (i & 7) < 6 else 0 for i in range(256))) for p in (0, 1)]
    blobs.append((S.HT, bytes(min(255, M.iexp(2 * i)) for i in range(1024))))
    blobs.append((S.NQ, bytes(0x80 if q in (1, 2) else 0 for q in range(4)) + bytes(0x80 if q in (2, 3) else 0 for q in range(4))))
    ft = field_tables()
    for f in range(10):
        for h in range(2):
            pg = bytearray([0] * 256)
            for o in range(256):
                if (f, h, o) in ft: pg[o] = ft[(f, h, o)]
            n = 223 if FPAGES[2 * f + h] == 0x9F else 256
            blobs.append((FPAGES[2 * f + h] << 8, bytes(pg[:n])))
    blobs.append((FPT, bytes(FPAGES[2 * f + h] for h in range(2) for f in list(range(10)) + [0] * 6)[:32]))
    xst = []
    for kc in range(4):
        for F in (0, 1):
            col = [ft[(9 if F == 0 else 8, kc >> 1, (kc & 1) * 128 + x)] & 0x80 for x in range(W)]
            xst.append(next((x for x in range(W) if col[x] != col[0]), W))
    blobs.append((XST, bytes(xst)))
    blobs.append((RUNT, bytes(b for ax, s, line, a0, a1 in RUNS for b in (ax | (0x80 if s < 0 else 0), line, a0, a1 + 1))))
    vr = bytearray()
    for k in range(16):
        T = RCS.log_tables(k)
        for axis in (0, 1):
            for s in (1, -1): vr += bytes(valid(T, axis, s))
    blobs.append((VRT, bytes(vr)))
    lists = bytearray(); lo = bytearray([0xFF] * 144); hi = bytearray([0xFF] * 144)
    LBASE = 0xB680
    for c in range(144):
        if c not in PVS: continue
        adr = LBASE + len(lists); lo[c], hi[c] = adr & 0xFF, adr >> 8
        lists += bytes([len(PVS[c])] + PVS[c])
    assert LBASE + len(lists) <= 0xBA00 and COLEND[0] <= LBASE, (hex(COLEND[0]), len(lists))
    blobs += [(LBASE, bytes(lists)), (PVSL, bytes(lo)), (PVSH, bytes(hi))]
    return blobs


# bank 0
LA0, TH0, MXB, MYB, PLDl, PLDh = 0x04, 0x06, 0x0C, 0x0D, 0x0A, 0x0B
PLSl, PLSh, PBO, MSK = 0x10, 0x11, 0x12, 0x13
X0, SLO, SHI, XK = 0x16, 0x17, 0x18, 0x19
PG = 0x20                                            # $20..$29: field pages
KO, V0, V1, ELO, EHI, XA, XB, KV8, PID, IDB = 0x2A, 0x2B, 0x2C, 0x2D, 0x2E, 0x2F, 0x35, 0x1A, 0x37, 0x1B
T = 0x34
# bank 1
RES, P0, PLO, PHI, MODE, SW, CNT = 0x56, 0x4E, 0x65, 0x60, 0x5E, 0x71, 0x70
RAX, RLN, RA0, RA1 = 0x61, 0x62, 0x63, 0x64
XP = S.XP


XS, XSG, SG, BLO, BHI, KC2, B0 = 0x0E, 0x0F, 0x1C, 0x1D, 0x08, 0x66, 0x5D
XST = 0x8140                                         # (k & 3, F) -> the column where the along sign flips


def emit_probe(a):
    """CMP: x (X0) -> carry = LS[x] < TH (16-bit, biased; I0 low = KO)."""
    a.label("CMP")
    a.movrr(0x78, PLSl); a.ld_ro(0x46, X0, 0); a.movrr(0x78, PLSh); a.ld_ro(0x47, X0, 0); a.xr(0x47, 0x80)
    a.tsbm(0x46, TH0, 2); a.rtn()
    a.label("BS")                                       # [BLO, BHI) -> SLO = the first flip of CMP, B0 = CMP(BLO)
    mov8(a, X0, BLO); a.cal("CMP"); a.ld(B0, 0); a.jmp("bs_1", cc="C", neg=True); a.ld(B0, 1)
    a.label("bs_1"); a.movrr(0x57, BLO); a.sb(0x57, 0xFF); a.movrr0(SLO, 0x57); mov8(a, SHI, BHI)
    a.label("bs_l")
    a.movrr(0x57, SLO); a.subrr(0x57, SHI); a.jmp("bs_r", cc="C", neg=True)
    a.movrr(0x57, SLO); a.addrr(0x57, SHI); a.clc(); a.rod(0x57); a.movrr0(X0, 0x57)
    a.cal("CMP"); a.jmp("bs_c", cc="C")
    a.an(B0, 0xFF); a.jmp("bs_h", cc="NZ"); a.jmp("bs_lo")
    a.label("bs_c"); a.an(B0, 0xFF); a.jmp("bs_h", cc="NZ", neg=True)
    a.label("bs_lo"); a.movrr(0x57, X0); a.sb(0x57, 0xFF); a.movrr0(SLO, 0x57); a.jmp("bs_l")
    a.label("bs_h"); mov8(a, SHI, X0); a.jmp("bs_l")
    a.label("bs_r"); a.rtn()


def emit_search(a):
    """SRCH: [V0, V1), MODE, TH -> SLO = the first flip of ge(t), P0 = ge(t) at V0 (nrv.edge)."""
    a.label("SRCH")
    mov8(a, 0x38, KO)
    mov8(a, XS, V1)
    a.movrr(0x57, XSG); a.subrr(0x57, V1); a.jmp("sr_x", cc="C", neg=True)
    a.movrr(0x57, V0); a.subrr(0x57, XSG); a.jmp("sr_x", cc="C", neg=True)
    mov8(a, XS, XSG)
    a.label("sr_x")
    a.movrr(0x78, PBO); a.ld_ro(0x57, V0, 0); a.xorrr(0x57, MSK); a.an(0x57, 0x80); a.movrr0(SG, 0x57)
    a.movrr0(T, MODE); a.movrr(0x57, T); a.an(0x57, 0xFF); a.jmp("sr_m0", cc="NZ", neg=True)
    a.sb(0x57, 1); a.jmp("sr_m1", cc="NZ", neg=True); a.jmp("sr_m2")
    a.label("sr_m0"); mov8(a, SLO, XS); a.ld(P0, 1)
    a.movrr(0x57, SG); a.an(0x57, 0xFF); a.jmp("sr_rt", cc="NZ", neg=True); a.ld(P0, 0)
    a.label("sr_rt"); a.rtn()
    for m in (1, 2):
        inv, c = (1, 0) if m == 1 else (0, 1)
        fx, nb = f"sr_f{m}", f"sr_nb{m}"
        a.label(f"sr_m{m}")
        a.movrr(0x57, SG); a.an(0x57, 0xFF)
        a.jmp(fx, cc="NZ") if m == 1 else a.jmp(fx, cc="NZ", neg=True)
        # [V0, XS) searched
        mov8(a, BLO, V0); mov8(a, BHI, XS); a.cal("BS")
        a.movrr0(T, B0); a.movrr(P0, T)
        if inv: a.xr(P0, 1)
        a.movrr(0x57, SLO); a.subrr(0x57, XS); a.jmp("sr_rt", cc="C")
        a.movrr(0x57, XS); a.xorrr(0x57, V1); a.an(0x57, 0xFF); a.jmp("sr_rt", cc="NZ", neg=True)
        a.an(P0, 0xFF)
        a.jmp("sr_rt", cc="NZ") if c == 0 else a.jmp("sr_rt", cc="NZ", neg=True)
        mov8(a, SLO, V1); a.rtn()
        # [V0, XS) fixed at c
        a.label(fx); a.ld(P0, c)
        mov8(a, SLO, V1); a.movrr(0x57, XS); a.xorrr(0x57, V1); a.an(0x57, 0xFF); a.jmp("sr_rt", cc="NZ", neg=True)
        mov8(a, SLO, XS); mov8(a, X0, XS); a.cal("CMP"); a.jmp("sr_rt", cc="C", neg=True)
        mov8(a, BLO, XS); mov8(a, BHI, V1); a.jmp("BS")


def emit_vis(a):
    a.label("VIS")
    # field pages for k & 3 (kc >> 1: the row), the kc & 1 offset, k * 8, masks, swap
    a.movrr0(T, 0x75); a.movrr(0x57, T); a.an(0x57, 2); a.jmp("vi_h1", cc="NZ")
    a.ldw(0, FPT); a.jmp("vi_h")
    a.label("vi_h1"); a.ldw(0, FPT + 16)
    a.label("vi_h"); a.ldm(PG, PG + 7, ireg=0, bank1=False); a.ldm(PG + 8, PG + 9, ireg=0, bank1=False)
    a.movrr(0x57, T); a.an(0x57, 1); a.ld0(KO, 0); a.jmp("vi_k", cc="NZ", neg=True); a.ld0(KO, 128)
    a.label("vi_k")
    a.movrr(KC2, T); a.an(KC2, 3); a.clc(); a.rou(KC2)
    a.movrr(0x57, T)
    for _ in range(3): a.clc(); a.rou(0x57)
    a.movrr0(KV8, 0x57)
    a.movrr(0x57, T); a.an(0x57, 0x0C)
    for _ in range(2): a.clc(); a.rod(0x57)
    a.movrr0(T, 0x57); a.ldw(0, S.NQ); a.ld_ro(S.MX, T); a.ldw(0, S.NQ + 4); a.ld_ro(S.MY, T)
    a.movrr0(MXB, S.MX); a.movrr0(MYB, S.MY)
    a.movrr(0x57, T); a.an(0x57, 1); a.movrr0(0x1F, 0x57); a.movrr(SW, 0x1F)
    # clear the nearest-run buffer
    for i in range(8): a.ld(0x40 + i, 0xFF)
    a.ldw(2, ZID - 1)
    for _ in range(12): a.stm(0x40, 0x47, ireg=2)
    # the cell's list
    a.movrr(0x57, N.PY + 1)
    for _ in range(4): a.clc(); a.rou(0x57)
    a.addrr(0x57, N.PX + 1); a.movrr0(T, 0x57)
    a.ldw(0, PVSL); a.ld_ro(0x56, T); a.ldw(0, PVSH); a.ld_ro(0x57, T)
    a.movrr0(0x39, 0x56); a.movrr0(0x1F, 0x57); a.movrr(0x79, 0x1F)
    a.ldm(CNT, CNT, ireg=1)
    a.label("vi_run")
    a.an(CNT, 0xFF); a.jmp("vi_end", cc="NZ", neg=True)
    a.sb(CNT, 1)
    a.ldm(0x57, 0x57, ireg=1); a.movrr0(IDB, 0x57)
    a.clc(); a.rou(0x57); a.clc(); a.rou(0x57); a.movrr0(0x38, 0x57); a.ld(0x78, RUNT >> 8)
    a.ldm(RAX, RA1, ireg=0)
    a.movrr0(T, RAX); a.movrr(0x57, T); a.an(0x57, 1); a.jmp("vi_y", cc="NZ")
    emit_run(a, 0); a.label("vi_y"); emit_run(a, 1)
    a.label("vi_end")
    # the first claimed run (column 0 may be unclaimed)
    a.ldw(2, ZID); a.ld0(X0, 0)
    a.label("vi_f"); a.ld_ro(0x57, X0, 2); a.movrr0(PID, 0x57); a.ad(X0, 1); a.xr(0x57, 0xFF); a.an(0x57, 0xFF)
    a.jmp("vi_f", cc="NZ", neg=True)
    a.rtn()


def emit_run(a, axis):
    """One run (RAX axis | sign, RLN line, RA0, RA1 the cells along) on axis `axis`."""
    p, q = (N.PX, N.PY) if axis == 0 else (N.PY, N.PX)
    sk = f"vr_sk{axis}"
    DP = 0x40 | (p & 7)                                                 # D (16-bit, bank 1)
    pos, dn = L("rp"), L("rd")
    a.movrr0(T, RAX); a.movrr(0x57, T); a.an(0x57, 0x80); a.jmp(pos, cc="NZ", neg=True)
    a.movrr(DP, p); a.movrr(DP + 1, p + 1); a.movrr0(T, RLN); a.subrr(DP + 1, T); a.jmp(dn)      # s < 0: p - line
    a.label(pos); a.ld(DP, 0); a.movrr0(T, RLN); a.movrr(DP + 1, T); a.subm(DP, p, 2)            # s > 0: line - p
    a.label(dn)
    a.movrr0(T, DP + 1); a.movrr(0x57, T); a.an(0x57, 0x80); a.jmp(sk, cc="NZ")                    # D < 0
    a.movrr0(0x00, DP); a.movrr0(0x01, DP + 1); a.movrr(0x57, DP); a.movrr0(0x1F, DP + 1); a.orrr(0x57, 0x1F)
    a.an(0x57, 0xFF); a.jmp(sk, cc="NZ", neg=True)                                                  # D = 0
    # the columns heading this way
    a.movrr(0x57, KV8); a.sb(0x57, (-(axis * 4)) & 0xFF)
    a.movrr0(T, RAX); a.movrr(0x56, T); a.an(0x56, 0x80); s2 = L("s2"); a.jmp(s2, cc="NZ", neg=True); a.sb(0x57, 0xFE)
    a.label(s2); a.movrr0(T, 0x57)
    a.ldw(0, VRT); a.ld_ro(0x57, T, 0); a.movrr0(V0, 0x57); a.ad(T, 1); a.ld_ro(0x57, T, 0); a.movrr0(V1, 0x57)
    a.movrr(0x57, V0); a.xorrr(0x57, V1); a.an(0x57, 0xFF); a.jmp(sk, cc="NZ", neg=True)
    a.cal("LOG"); a.movrr(0x40, 0x02); a.movrr(0x41, 0x03); a.movrr0(LA0, 0x40); a.movrr0(LA0 + 1, 0x41)
    a.xr(0x41, 0x80)                                                   # this run's face for phase 2
    a.ldw(2, RLAL); st_ro(a, 0x40, IDB, 2); a.ldw(2, RLAH); st_ro(a, 0x41, IDB, 2)
    a.ldw(2, RAXS); a.movrr0(T, RAX); a.movrr(0x57, T); a.an(0x57, 0x80); a.sb(0x57, (-axis) & 0xFF); st_ro(a, 0x57, IDB, 2)
    # its field pages: own field F = axis ^ swap; the other band; the other axis' mask
    s1, pgd = L("s1"), f"vr_pg{axis}"
    a.movrr0(T, SW); a.movrr(0x57, T); a.an(0x57, 1); a.jmp(s1, cc="NZ")
    for sw in (0, 1):
        if sw: a.label(s1)
        F = axis ^ sw
        ld_, ls_, bo = (0, 4, 9) if F == 0 else (2, 6, 8)
        for dst, f in ((PLDl, ld_), (PLDh, ld_ + 1), (PLSl, ls_), (PLSh, ls_ + 1), (PBO, bo)): mov8(a, dst, PG + f)
        a.movrr0(T, KC2)
        if F: a.ad(T, 1)
        a.ldw(0, XST); a.ld_ro(0x57, T); a.movrr0(XSG, 0x57)
        a.jmp(pgd)
    a.label(f"vr_pg{axis}")
    mov8(a, MSK, MYB if axis == 0 else MXB)
    # the two ends: t = edge * 256 - q
    TP = 0x48 | (q & 7)
    for edge, eo, pf in ((RA0, ELO, PLO), (RA1, EHI, PHI)):
        z, ng, go = L("tz"), L("tn"), L("tg")
        a.ld(TP, 0); a.movrr0(T, edge); a.movrr(TP + 1, T); a.subm(TP, q, 2)
        a.movrr0(0x00, TP); a.movrr0(0x01, TP + 1)
        a.movrr(0x57, TP); a.movrr0(0x1F, TP + 1); a.orrr(0x57, 0x1F); a.an(0x57, 0xFF); a.jmp(z, cc="NZ", neg=True)
        a.movrr0(T, TP + 1); a.movrr(0x57, T); a.an(0x57, 0x80); a.jmp(ng, cc="NZ")
        a.ld(MODE, 1); a.cal("LOG"); a.jmp(go)
        a.label(ng)
        a.ld(0x40, 0); a.ld(0x41, 0); a.subm(0x40, 0x00, 2); a.movrr0(0x00, 0x40); a.movrr0(0x01, 0x41)
        a.ld(MODE, 2); a.cal("LOG")
        a.ld(0x42, 1); a.ld(0x43, 0); a.movrr0(0x08, 0x42); a.movrr0(0x09, 0x43)
        a.movrr(0x40, 0x02); a.movrr(0x41, 0x03); a.addm(0x40, 0x08, 2); a.movrr0(0x02, 0x40); a.movrr0(0x03, 0x41)
        a.jmp(go)
        a.label(z); a.ld(MODE, 0); a.ld0(0x02, 0); a.ld0(0x03, 0)
        a.label(go)
        a.movrr(0x44, 0x02); a.movrr(0x45, 0x03); a.subm(0x44, LA0, 2); a.xr(0x45, 0x80)
        a.movrr0(TH0, 0x44); a.movrr0(TH0 + 1, 0x45)
        a.cal("SRCH"); mov8(a, eo, SLO); a.movrr0(T, P0); a.movrr(pf, T)
    # the run's columns: [XA, XB)
    mov8(a, XA, V0); mov8(a, XB, V1)
    for e, pf, flip in ((ELO, PLO, 0), (EHI, PHI, 1)):
        lo_, dn_ = L("cl"), L("cd")
        a.movrr0(T, pf); a.movrr(0x57, T); a.an(0x57, 0xFF)
        a.jmp(lo_, cc="NZ") if flip == 0 else a.jmp(lo_, cc="NZ", neg=True)
        # XA = max(XA, e)
        a.movrr(0x57, XA); a.subrr(0x57, e); a.jmp(dn_, cc="C", neg=True); mov8(a, XA, e); a.jmp(dn_)
        a.label(lo_)                                                   # XB = min(XB, e)
        a.movrr(0x57, e); a.subrr(0x57, XB); a.jmp(dn_, cc="C", neg=True); mov8(a, XB, e)
        a.label(dn_)
    if os.environ.get("DBG"):                                         # debug: per run V0 V1 ELO EHI PLO PHI XA XB
        a.ldw(2, 0x5B00); a.movrr(0x57, IDB); a.clc(); a.rou(0x57); a.clc(); a.rou(0x57); a.clc(); a.rou(0x57)
        a.movrr0(T, 0x57)
        for i, r in enumerate((V0, V1, ELO, EHI)): a.movrr(0x57, r); st_ro(a, 0x57, T, 2); a.ad(T, 1)
        for r in (PLO, PHI): st_ro(a, r, T, 2); a.ad(T, 1)
        for r in (XA, XB): a.movrr(0x57, r); st_ro(a, 0x57, T, 2); a.ad(T, 1)
    # z: L = la + LD[x]; the smaller wins
    zl, zn, zs = L("zl"), L("zn"), L("zs")
    mov8(a, X0, XA); a.movrr(0x57, KO); a.addrr(0x57, X0); a.movrr0(XK, 0x57); a.ld0(0x38, 0)
    a.label(zl)
    a.movrr(0x57, X0); a.subrr(0x57, XB); a.jmp(sk, cc="C", neg=True)
    a.movrr(0x78, PLDl); a.ld_ro(0x44, XK, 0); a.movrr(0x78, PLDh); a.ld_ro(0x45, XK, 0)
    a.addm(0x44, LA0, 2); a.xr(0x45, 0x80)
    a.ldw(2, ZID); a.ld_ro(0x57, X0, 2); a.xr(0x57, 0xFF); a.an(0x57, 0xFF); a.jmp(zs, cc="NZ", neg=True)
    a.ld(0x7A, ZLL >> 8); a.ld_ro(0x46, X0, 2); a.ld(0x7A, ZLH >> 8); a.ld_ro(0x47, X0, 2)
    a.movrr0(0x14, 0x46); a.movrr0(0x15, 0x47); a.tsbm(0x44, 0x14, 2); a.jmp(zn, cc="C", neg=True)
    a.label(zs)
    a.ld(0x7A, ZID >> 8); a.movrr(0x57, IDB); st_ro(a, 0x57, X0, 2)
    a.ld(0x7A, ZLL >> 8); st_ro(a, 0x44, X0, 2); a.ld(0x7A, ZLH >> 8); st_ro(a, 0x45, X0, 2)
    a.label(zn)
    a.ad(X0, 1); a.ad(XK, 1); a.jmp(zl)
    a.label(sk)
    a.jmp("vi_run")


def emit_phase2(a):
    """Every column from its nearest run (nspan.py's phase 2, the fields by indexed loads)."""
    from nspan import LDA, LDB, LSA, LSB, BA, BB, HB, HS, HP, HH, MX, MY
    a.label("P2")
    a.ldw(2, N.CV); a.ld0(XP, 0); mov8(a, XK, KO)
    a.label("p2c")
    a.ldw(0, ZID); a.ld_ro(0x57, XP, 0); a.movrr0(T, 0x57); a.xr(0x57, 0xFF); a.an(0x57, 0xFF)
    a.jmp("p2k", cc="NZ", neg=True); mov8(a, PID, T)
    a.label("p2k")
    a.ldw(0, RAXS); a.ld_ro(0x56, PID, 0)
    a.movrr0(T, SW); a.movrr(0x57, T); a.an(0x57, 1); a.jmp("p2s1", cc="NZ")
    for sw in (0, 1):
        if sw: a.label("p2s1")
        ya = f"p2y{sw}"
        a.an(0x56, 1); a.jmp(ya, cc="NZ")
        for axis in (0, 1):
            if axis: a.label(ya)
            F = axis ^ sw
            LD, LS, BF, BO = (LDA, LSA, BA, BB) if F == 0 else (LDB, LSB, BB, BA)
            fl = (0, 1, 4, 5, 8, 9) if F == 0 else (2, 3, 6, 7, 9, 8)
            LAD = 0x40 | (LS & 7); LAB = 0x18 | (LD & 7); EF = 0x40 | (LD & 7)
            a.ldw(0, RLAL); a.ld_ro(LAD, PID, 0); a.ldw(0, RLAH); a.ld_ro(LAD + 1, PID, 0)
            a.ld0(0x38, 0)
            for dst, f in zip((LD, LD + 1, LS, LS + 1, BF, BO), fl):
                a.movrr(0x78, PG + f); a.ld_ro(0x57, XK, 0); a.movrr0(dst, 0x57)
            a.movrr0(LAB, LAD); a.movrr0(LAB + 1, LAD + 1)
            a.ld(EF, LKB & 0xFF); a.ld(EF + 1, LKB >> 8); a.subm(EF, LD, 2); a.subm(EF, LAB, 2)
            rg, dn = L("hr"), L("hd")
            a.movrr0(T, EF + 1); a.movrr(0x57, T); a.an(0x57, 0xF8); a.jmp(rg, cc="NZ")
            a.clc(); a.rod(EF + 1); a.rod(EF); a.sb(EF + 1, (-(S.HT >> 8)) & 0xFF)
            a.movrr0(0x38, EF); a.movrr0(T, EF + 1); a.movrr(0x78, T); a.ldm(HH, HH, ireg=0); a.jmp(dn)
            a.label(rg); a.ld(HH, 255); a.movrr(0x57, T); a.an(0x57, 0x80); a.jmp(dn, cc="NZ", neg=True); a.ld(HH, 0)
            a.label(dn)
            a.xr(LAD + 1, 0x80); a.addm(LAD, LS, 2)
            a.movrr0(0x02, LAD); a.movrr0(0x03, LAD + 1); a.cal("EXP")
            a.movrr(0x57, BO); a.movrr0(T, 0x57); xorrr0(a, T, MY if axis == 0 else MX)
            a.movrr(HS, T); a.movrr(HB, BF); a.movrr(HP, N.PY if axis == 0 else N.PX)
            a.cal("TEX")
            a.ad(XP, 1); a.ad(XK, 1); a.movrr(0x57, XP); a.xr(0x57, W); a.an(0x57, 0xFF); a.jmp("p2c", cc="NZ")
            a.rtn()


def build_test(px, py, k, name="rom-runs16", stop=None):
    a = Asm(N.CODE)
    a.pst("IE", 0); a.pst("IF", 0x01); a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    ld16(a, N.PX, px); ld16(a, N.PY, py); a.ld(0x75, k)
    a.label("A"); a.cal("VIS")
    if stop != "vis": a.cal("P2")
    a.label("B0")
    N.emit_render(a, False); N.emit_copy(a)
    a.label("B"); a.jmp("B")
    N.emit_log(a); N.emit_exp(a); emit_vis(a); emit_probe(a); emit_search(a); emit_phase2(a); S.emit_tex(a)
    code = a.assemble(); assert N.CODE + len(code) <= 0x3400, len(code)
    ct = bytearray(); P = M.planes()
    for kk in range(256): ct += bytes(P[b][kk] if (kk < 244 or kk == 255) else 0xFF for b in range(8))
    blobs = N.tables() + [(N.GREYT, bytes(M.GREYB)), (N.MFROMT, bytes(M.MASKFROM)), (N.COLTAB, bytes(ct)),
                          (N.GTAB, N.grey_table(ct, False)), (N.HIDX, bytes(M.hidx(h) for h in range(256)))]
    blobs += data_blobs() + N.log_tables(a.labels) + N.exp_tables(a.labels) + [(N.CODE, code)]
    dst = N.make_rom(blobs, name)
    lab = dict(a.labels); full = dict(lab); lab["B"] = lab["B0"]
    return dst, lab, full, len(code)


def test(views):
    ok = True; cy = []
    for px, py, k in views:
        dst, lab, full, n = build_test(px, py, k)
        cyc, ram = N.run(dst, lab, ram=(N.CV + 1, 2 * W)); cy.append(cyc)
        want = spec(px, py, k)
        got = [(ram[2 * x], ram[2 * x + 1]) for x in range(W)] if ram else [None] * W
        bad = [x for x in range(W) if got[x] != want[x]]; ok &= not bad
        print(f"({px / 256:.2f}, {py / 256:.2f}, {22.5 * k:5.1f}): {cyc} cycles, {len(bad)} columns differ"
              + (f" e.g. x={bad[0]} got {got[bad[0]]} want {want[bad[0]]}" if bad else ""))
    print(f"code {n} bytes; all exact: {ok}; cycles mean {sum(cy) / len(cy):.0f} max {max(cy)}")
    return ok


def check_vis(px, py, k):
    """Stage 1 alone: the nearest-run buffer against the model."""
    dst, lab, full, n = build_test(px, py, k, stop="vis")
    cyc, ram = N.run(dst, lab, ram=(ZID, 0x400))
    T, F = vis(px, py, k)
    ids = [ram[x] for x in range(W)]
    bad = [x for x in range(W) if ids[x] != IDS[x]]
    print(cyc, "cycles; ids differ at", bad[:10], [(ids[x], IDS[x]) for x in bad[:5]])
    return ids, F


VIEWS = [(549, 1096, k) for k in range(16)] + [(2176, 640, 3), (1251, 1914, 10), (879, 854, 1), (811, 607, 2), (448, 469, 1)]
if __name__ == "__main__":
    if "check" in sys.argv: compare()
    test(VIEWS)
