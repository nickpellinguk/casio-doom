#!/usr/bin/env python3
"""Walls by spans: cast a ray at a few columns (every STEP-th, then halving where the face changes);
columns between two casts on the same straight run of wall are filled straight from tables:
L = log D + LD[x] (D: the distance to the wall line along its axis, once per span), the height
and texel as nwalls.py's hit. So a filled column gets exactly what casting it would give, as long as
nothing stands between the two cast rays in front of the run (checked: the cells in front of the
run are open; a pillar narrower than the gap can still hide - measured by check())."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nwalls as NW, rcast as RCS, zfix as M

STEP = 8
W, BIAS, LKH = NW.W, NW.BIAS, NW.LKH


def cast(px, py, T, x, ZM):
    """-> the face (axis, line, side sign) and the hit cell along: the DDA of nwalls.spec."""
    fx, fy = px & 255, py & 255
    ldx, ldy, lsx, lsy, bx, by, sx, sy = T[x]
    lg = lambda v: NW.lgi(v)
    ax = lambda n: (256 - fx if sx > 0 else fx) + 256 * n
    ay = lambda m: (256 - fy if sy > 0 else fy) + 256 * m
    cell = (py >> 8) * 16 + (px >> 8); n = m = 0; steps = 0
    while True:
        steps += 1
        Lx, Ly = (lg(ax(n)) + BIAS + ldx) & 0xFFFF, (lg(ay(m)) + BIAS + ldy) & 0xFFFF
        if Lx < Ly:
            cell = (cell + sx) & 0xFF
            if ZM[cell] == 0xFF: return (0, sx, ax(n)), cell, steps
            n += 1
        else:
            cell = (cell + 16 * sy) & 0xFF
            if ZM[cell] == 0xFF: return (1, sy, ay(m)), cell, steps
            m += 1


GPAGE = NW.TMAPS[0][0]
HFLAT = int(os.environ.get("HFLAT", M.GREY_BELOW))     # below: far, drawn in the band's commonest type (was 24, then 12)
FLAT = [[max(set(NW.TMAPS[p][b * 32:b * 32 + 32]), key=NW.TMAPS[p][b * 32:b * 32 + 32].count) for b in range(6)] for p in (0, 1)]


def column(face, px, py, T, x):
    """A column on a face (axis, sign, D): nwalls.spec's hit formulas."""
    axis, s, D = face
    ldx, ldy, lsx, lsy, bx, by, sx, sy = T[x]
    la = (NW.lgi(D) + BIAS) & 0xFFFF
    if axis == 0: L, ls, sb, p, band = (la + ldx) & 0xFFFF, lsx, sy, py, bx
    else: L, ls, sb, p, band = (la + ldy) & 0xFFFF, lsy, sx, px, by
    e = (LKH + BIAS - L) & 0xFFFF; e -= 0x10000 if e & 0x8000 else 0
    h = 0 if e < 0 else 255 if e >= 2048 else min(255, M.iexp(e & ~1))   # (a table by e >> 1)
    if h < HFLAT: return FLAT[x & 1][band], hcode(h)
    a = (la - BIAS + ls) & 0xFFFF; a -= 0x10000 if a & 0x8000 else 0
    al = ((p & 0xFF) + (M.iexp(a) if sb > 0 else -M.iexp(a))) & 0xFF
    u = al >> 3; t = u if sb > 0 else u ^ 31
    return NW.TMAPS[x & 1][band * 32 + t], hcode(h)


def hcode(h):
    """CV's second byte: the offset of the column's address in its page (lo, hi): 2h for the far
    heights (h < GREY_BELOW, drawn flat in the band's commonest type), 2 GREY_BELOW + 2 hidx(h) above."""
    return 2 * h if h < M.GREY_BELOW else 2 * M.GREY_BELOW + 2 * M.hidx(h)


def grey_page(x): return NW.PAGES[NW.KEYS[0]] + (x & 3)


EGREY, EFLAT = 2 * M.GREY_BELOW, 2 * M.GREY_BELOW + 2 * M.hidx(HFLAT)   # (hcode is monotonic: h < HFLAT <=> code < EFLAT)


def same_run(f0, c0, f1, c1, ZM):
    """Both hits on one wall line, facing the same way, every cell between a wall with open space in front."""
    if f0 != f1: return False                          # (one line: so one column or row of cells)
    axis, s, _ = f0
    st = 16 if axis == 0 else 1                        # along the line
    front = -s if axis == 0 else -16 * s
    lo, hi = sorted((c0, c1))
    return all(ZM[c] == 0xFF and ZM[(c + front) & 0xFF] != 0xFF for c in range(lo, hi + 1, st))


def spec(px, py, k, ZM, stats=None):
    T = RCS.log_tables(k); hits = {}
    def get(x):
        if x not in hits: hits[x] = cast(px, py, T, x, ZM)
        return hits[x]
    face = [None] * W
    def span(a, b):
        fa, ca, _ = get(a); fb, cb, _ = get(b)
        if b - a <= 1: return
        if same_run(fa, ca, fb, cb, ZM):
            for x in range(a + 1, b): face[x] = fa
            return
        mid = (a + b) // 2; span(a, mid); span(mid, b)
    xs = list(range(0, W - 1, STEP)) + [W - 1]
    for a, b in zip(xs, xs[1:]): span(a, b)
    for x in hits: face[x] = hits[x][0]
    if stats is not None: stats.append((len(hits), sum(h[2] for h in hits.values())))
    return [column(face[x], px, py, T, x) for x in range(W)]


def check(n=40, seed=3):
    import random
    _, ZM = NW.data_blobs(); NW.ZM = ZM
    rnd = random.Random(seed)
    opens = [c for c in range(144) if ZM[c] != 0xFF]
    bad = cols = 0; st = []
    for _ in range(n):
        c = rnd.choice(opens); px, py = (c % 16) * 256 + rnd.randrange(40, 216), (c // 16) * 256 + rnd.randrange(40, 216)
        for k in range(16):
            T = RCS.log_tables(k); got = spec(px, py, k, ZM, st)
            want = [column(cast(px, py, T, x, ZM)[0], px, py, T, x) for x in range(W)]
            bad += sum(g != w for g, w in zip(got, want)); cols += W
    print(f"{cols} columns, {bad} differ from casting every column; casts/frame {sum(s[0] for s in st) / len(st):.1f},"
          f" DDA steps/frame {sum(s[1] for s in st) / len(st):.1f} (max casts {max(s[0] for s in st)})")




# ================================================================ native
import native as N
from asm import Asm, CMD, _byte1_reg1, _byte2_reg2
from mac import *

FREE = [[0x9300, 0x9FD0], [0xA0A0, 0xB120], [0xB140, 0xBA00], [0xBE00, 0xC000], [0x8100, 0x8400]]   # ($8100: RBASE, NQ: 32 bytes)
WMP = 0x8E00                                       # cell -> 0 wall, 1 open
HT = 0x8F00                                        # 8 pages: e -> height
NQ = NW.RBASE + 8                                  # by q: the X sign mask, then (+4) the Y sign mask
FA, FL, FH, FC = 0x5700, 0x5800, 0x5900, 0x5A00     # per column x (at + x + 1): face axis | sign, la lo, la hi, hit cell
STK = 0x5B00
LKB = (LKH + BIAS) & 0xFFFF
NLX, NLY = 16, 9                                   # crossings: the map is 16 x 9


def addrr0(a, dst, src): a.buf += bytes([0x0A, _byte1_reg1(dst & 0x3F, False), _byte2_reg2(src)])   # bank0 += bank1
def xr0rr(a, dst, src): a.buf += bytes([0x0F, _byte1_reg1(dst & 0x3F, False), _byte2_reg2(src)])    # bank0 ^= bank1


def data_blobs():
    NW.FREE[:] = [list(f) for f in FREE]
    blobs, zm = NW.data_blobs()
    tm = {NW.TMAP, NW.TMAP + 0x100}
    blobs = [b for b in blobs if b[0] not in tm] + [(NW.TMAP + 0x100 * p, bytes(NW.TMAPS[p][(i & 7) * 32 + (i >> 3)] if (i & 7) < 6 else FLAT[p][i >> 3] if (i & 7) == 6 and i >> 3 < 6 else 0 for i in range(256))) for p in (0, 1)]
    blobs.append((WMP, bytes(0 if (c >= 144 or zm[c] == 0xFF) else 1 for c in range(256))))
    blobs.append((HT, bytes(hcode(min(255, M.iexp(i & ~1))) for i in range(2048))))
    pg = {p << 8 for p in NW.PAGES.values()}; far, extra = {}, []
    for i, (adr, b) in enumerate(blobs):                                  # type pages: (lo, hi) at 24 + 2k
        if adr in pg:
            new = bytearray(256)
            for k in range(M.NH): new[EGREY + 2 * k], new[EGREY + 2 * k + 1] = b[k], b[128 + k]
            key = NW.KEYS[(adr >> 8) - NW.PAGES[NW.KEYS[0]]]                # far heights: the type's own column
            ty, par = key if isinstance(key, tuple) else (key, 0)
            for h in range(M.GREY_BELOW):
                col = bytes(NW.type_column(NW.TYPES[ty], h, par))[:NW.COLBYTES]
                g = far.get(col)
                if g is None: g = far[col] = NW.alloc(NW.FREE, len(col)); extra.append((g, col))
                new[2 * h], new[2 * h + 1] = g & 0xFF, g >> 8
            blobs[i] = (adr, bytes(new))
    blobs += extra
    sm = []
    for k in range(16):
        T = RCS.log_tables(k); m = 0
        for i, (ax, sg) in enumerate(NW.LAP):
            m |= any((c[6] if ax == "x" else c[7]) == sg for c in T) << i
        sm.append(m)
    blobs.append((NQ + 8, bytes(sm)))
    blobs.append((NQ, bytes(0x80 if q in (1, 2) else 0 for q in range(4)) + bytes(0x80 if q in (2, 3) else 0 for q in range(4))))
    return blobs, zm


# bank 0: LDA $0C, LDB $0E, LSA $10, LSB $12, BA $14, BB $15 (the record); dcx $17, dcy $18, cell0 $19,
#   Ly copy $1C; T $34; RB (record base) $28; x (phase 2) $36; a, b, mid, c, cf $2A..$2E
# bank 1: Lx $4C, Ly $4E, cell $66, ptx $67, pty $68, MX $6D, MY $6F, CX $73 (the column to cast)
LDA, LDB, LSA, LSB, BA, BB = 0x0C, 0x0E, 0x10, 0x12, 0x14, 0x15
DCX, DCY, CELL0, LY0, T, RB, XP = 0x17, 0x18, 0x19, 0x1C, 0x34, 0x28, 0x36
RA, RBX, RM, RC, RF = 0x2A, 0x2B, 0x2C, 0x2D, 0x2E
LX1, LY1, CELL, PTX, PTY, MX, MY, CX = 0x4C, 0x4E, 0x66, 0x67, 0x68, 0x6D, 0x6F, 0x73
HB, HS, HP, HH = 0x50, 0x51, 0x52, 0x6C


def b2b(a, dst1, src1): a.movrr0(T, src1); a.movrr(dst1, T)          # bank1 -> bank1
def rd(a, dst1, page, off0, ireg=2): a.ldw(ireg, page + 1); a.ld_ro(dst1, off0, ireg)
def st_ro(a, src1, off0, ireg):                                     # (I + off) <- src
    from asm import _byte1_reg1, _byte2_reg2
    a.buf += bytes([0x80 | ireg, _byte1_reg1(off0, True), _byte2_reg2(src1)])


def wr(a, src1, page, x0):                                           # (page + x + 1) <- src
    a.movrr(0x57, x0); a.movrr0(0x3A, 0x57); a.ld(0x7A, page >> 8); a.st_inc(src1, 2)


def emit_frame(a, regions=None):
    a.label("CAST")
    a.movrr(0x57, N.PY + 1)
    a.shl(0x57, 4)
    a.addrr(0x57, N.PX + 1); a.movrr0(CELL0, 0x57)
    if regions: a.cal("LISTP")                                         # (regions: the cell's LA counts)
    else: a.movrr0(T, 0x75); a.ldw(0, NQ + 8); a.ld_ro(0x6E, T)        # which signs this view's rays take
    for i, ((ax, sg), base) in enumerate(NW.LAP.items()):
        f = N.PX if ax == "x" else N.PY
        skip = L("sk")
        if regions: a.movrr(0x6F, 0x2A + i); a.movrr0(T, 0x6F); a.movrr(0x57, T); a.an(0x57, 0xFF); a.jmp(skip, cc="NZ", neg=True)
        else: a.movrr0(T, 0x6E); a.movrr(0x57, T); a.an(0x57, 1 << i); a.jmp(skip, cc="NZ", neg=True)
        if sg > 0:
            s = L("v1"); neg8(a, 0x08, f); a.ld0(0x09, 0); test8(a, f); a.jmp(s, cc="NZ"); a.ld0(0x09, 1); a.label(s)
        else:
            mov8(a, 0x08, f); a.ld0(0x09, 0)
        a.ldw(2, base - 1)
        if not regions: a.ld(0x6F, NLX if ax == "x" else NLY)
        lp, z, st = L("la"), L("lz"), L("ls")
        a.label(lp)
        test8(a, 0x08); a.jmp(z, cc="NZ"); test8(a, 0x09); a.jmp(z, cc="NZ")
        a.ld(0x56, NW.NEG & 0xFF); a.st_inc(0x56, 2); a.ld(0x56, (NW.NEG >> 8) & 0xFF); a.jmp(st)
        a.label(z)
        mov8(a, 0x00, 0x08); mov8(a, 0x01, 0x09); a.cal("LOG")
        a.movrr(0x56, 0x02); a.st_inc(0x56, 2); a.movrr(0x56, 0x03)
        a.label(st)
        a.xr(0x56, 0x80); a.st_inc(0x56, 2)
        a.movrr(0x57, 0x09); a.sb(0x57, 0xFF); a.movrr0(0x09, 0x57)
        a.sb(0x6F, 1); a.jmp(lp, cc="NZ")
        a.label(skip)
    # k & 3 -> the record base; k >> 2 -> the sign masks, the swap
    a.movrr0(0x1F, 0x75); a.movrr(0x57, 0x1F); a.an(0x57, 3); a.movrr0(T, 0x57)
    a.ldw(0, NW.RBASE); a.ld_ro(0x58, T); a.movrr0(RB, 0x58); a.ldw(0, NW.RBASE + 4); a.ld_ro(0x58, T); a.movrr0(RB + 1, 0x58)
    a.movrr0(0x1F, 0x75); a.movrr(0x57, 0x1F); a.rod(0x57); a.rod(0x57); a.an(0x57, 3)
    a.movrr0(T, 0x57); a.ldw(0, NQ); a.ld_ro(MX, T); a.ldw(0, NQ + 4); a.ld_ro(MY, T)
    if os.environ.get('STOP0'): a.rtn()
    if regions: a.cal("REGIONS")
    else:
        # phase 1: faces
        a.ldw(1, STK); a.ld0(RA, 0); a.movrr(CX, RA); a.cal("CASTX")
        if os.environ.get("STOPC"): a.rtn()
        a.label("ns_p1")
        a.movrr(0x57, RA); a.sb(0x57, 0xF8); a.movrr0(RBX, 0x57)            # b = a + 8, at most 94
        a.sb(0x57, W - 1); a.jmp("ns_p1b", cc="C")                              # (b < 94: borrow)
        a.ld0(RBX, W - 1)
        a.label("ns_p1b")
        a.movrr(0x57, RBX); a.movrr0(0x27, 0x57); a.movrr(CX, RBX); a.cal("CASTX")
        if os.environ.get("STOPQ"): a.rtn()
        a.movrr(0x56, RA); a.st_inc(0x56, 1); a.movrr(0x56, RBX); a.st_inc(0x56, 1)
        if os.environ.get("STOPP"): a.rtn()
        a.cal("SPANS")
        if os.environ.get("STOPS"): a.rtn()
        a.movrr(0x57, 0x27); a.movrr0(RA, 0x57); a.xr(0x57, W - 1); a.an(0x57, 0xFF); a.jmp("ns_p1", cc="NZ")
    # phase 2: the columns
    if os.environ.get('STOP1'): a.rtn()
    a.movrr(0x57, RB); a.movrr0(0x39, 0x57); a.movrr(0x79, RB + 1)
    a.ldw(2, N.CV); a.ld0(XP, 0)
    if regions: a.ld0(RR, 0)
    a.movrr0(0x1F, 0x75); a.movrr(0x57, 0x1F); a.an(0x57, 4); a.jmp("P2B", cc="NZ")
    if regions: emit_phase2_runs(a, 0); emit_phase2_runs(a, 1); emit_wmax(a)
    else: emit_phase2(a, 0); emit_phase2(a, 1)
    if regions: regions(a, CELL0, FA, FL, FH)
    else: emit_spans(a); emit_castx(a)


def emit_spans(a):
    """Pop intervals (a, b) until the stack is empty: fill a run, or cast the middle and push both halves."""
    a.label("SPANS")
    a.label("ns_sp")
    a.movrr(0x57, 0x39); a.xr(0x57, STK & 0xFF); a.an(0x57, 0xFF); a.jmp("ns_sp_r", cc="NZ")
    a.rtn()
    a.label("ns_sp_r")
    a.ld_dec(0x56, 1); a.movrr0(RBX, 0x56); a.ld_dec(0x56, 1); a.movrr0(RA, 0x56)
    a.movrr(0x57, RBX); a.subrr(0x57, RA); a.sb(0x57, 2); a.jmp("ns_sp", cc="C")          # b - a < 2
    # same face?
    for pg in (FA, FL, FH):
        rd(a, 0x56, pg, RA); rd(a, 0x57, pg, RBX); a.movrr0(T, 0x56); a.xorrr(0x57, T); a.an(0x57, 0xFF); a.jmp("ns_sp_mid", cc="NZ")
    # cells from the lower to the higher: walls, open in front
    rd(a, 0x56, FC, RA); rd(a, 0x57, FC, RBX)
    a.movrr0(RC, 0x56); a.movrr0(T, 0x57); a.movrr(0x58, T); a.subrr(0x58, RC); a.jmp("ns_sp_o", cc="C", neg=True)
    a.movrr0(RC, 0x57); a.movrr0(T, 0x56)
    a.label("ns_sp_o")                                                    # RC = lo, T = hi
    a.movrr(0x57, T); a.movrr0(0x2F, 0x57)
    rd(a, 0x56, FA, RA)
    for axis in (0, 1):
        nx = L("ax")
        if axis == 0: a.movrr0(0x1F, 0x56); a.movrr(0x57, 0x1F); a.an(0x57, 1); a.jmp(nx, cc="NZ")
        st = 16 if axis == 0 else 1
        for sg in (1, -1):
            ns = L("sg")
            if sg == 1: a.movrr0(0x1F, 0x56); a.movrr(0x57, 0x1F); a.an(0x57, 0x80); a.jmp(ns, cc="NZ")
            front = (-sg if axis == 0 else -16 * sg) & 0xFF
            a.movrr(0x57, RC); a.sb(0x57, (-front) & 0xFF); a.movrr0(RF, 0x57)
            lp = L("rl")
            a.ldw(0, WMP); a.label(lp)
            a.ld_ro(0x57, RC); a.an(0x57, 0xFF); a.jmp("ns_sp_mid", cc="NZ")
            a.ld_ro(0x57, RF); a.an(0x57, 0xFF); a.jmp("ns_sp_mid", cc="NZ", neg=True)
            a.movrr(0x57, RC); a.xorrr(0x57, 0x2F); a.an(0x57, 0xFF); a.jmp("ns_sp_fill", cc="NZ", neg=True)
            a.ad(RC, st); a.ad(RF, st); a.jmp(lp)
            if sg == 1: a.label(ns)
        if axis == 0: a.label(nx)
    a.label("ns_sp_fill")                                                 # x = a + 1 .. b - 1 <- face (a)
    a.movrr(0x57, RA); a.sb(0x57, 0xFF); a.movrr0(RM, 0x57)               # RM = a + 1
    a.movrr(0x56, RBX); a.subrr(0x56, RA); a.sb(0x56, 2); a.jmp("ns_sp_bup", cc="NZ")   # b - a - 2 > 0: a block copy
    for pg in (FA, FL, FH):                                               # one column: copy (page + 1 + a) to the next
        a.ldw(2, pg + 1); a.ld_ro(0x56, RA, 2); st_ro(a, 0x56, RM, 2)
    a.jmp("ns_sp")
    a.label("ns_sp_bup")                                                  # BUP: (+IZ) <- (+IX) until IX = IY, per page:
    a.movrr(0x58, 0x39); a.movrr0(0x1E, 0x79)                             # spreads column a's byte over a + 1 .. b - 1
    a.movrr(0x56, RBX); a.sb(0x56, 1); a.movrr0(0x39, 0x56)               # IY = offset b - 1 (the last byte read)
    a.movrr(0x5A, RA)                                                     # IX lo = offset a (pre-increment: reads a + 1, column a)
    for pg in (FA, FL, FH):                                               # IZ lo = offset a + 1 (writes column a + 1 first)
        a.movrr0(0x38, 0x5A); a.movrr0(0x3A, 0x57); a.ld(0x78, pg >> 8); a.ld(0x79, pg >> 8); a.ld(0x7A, pg >> 8)
        a.bup()
    a.movrr0(0x39, 0x58); a.movrr(0x79, 0x1E)                             # (I1: the span stack)
    a.jmp("ns_sp")
    a.label("ns_sp_mid")
    a.movrr(0x57, RA); a.addrr(0x57, RBX); a.shr(0x57, 1); a.movrr0(RM, 0x57)
    a.movrr(CX, RM); a.cal("CASTX")
    for r in (RA, RM, RM, RBX): a.movrr(0x56, r); a.st_inc(0x56, 1)
    a.jmp("ns_sp")


def emit_castx(a):
    """CASTX: column CX -> its face (FA, FL, FH) and hit cell (FC)."""
    a.label("CASTX")
    a.movrr0(0x1F, CX); a.movrr(0x44, 0x1F); a.ld(0x45, 0)
    a.shl(0x44, 1); a.movrr0(0x04, 0x44); a.movrr0(0x05, 0x45)            # 2x < 256 (x < 96)
    a.shl16(0x44, 0x45, 2)
    a.addm(0x44, 0x04, 2)
    a.movrr0(0x24, 0x44); a.movrr0(0x25, 0x45)                                 # (10 x)
    a.movrr(0x40, 0x24); a.movrr(0x41, 0x25); a.addm(0x40, RB, 2)              # (RB = $28: low bits 0)
    a.movrr0(0x38, 0x40); a.movrr0(T, 0x41); a.movrr(0x78, T)
    a.ldm(LDA, LDB + 1, ireg=0, bank1=False); a.ldm(LSA, BB, ireg=0, bank1=False)
    sk = L("nsw")
    a.movrr0(0x1F, 0x75); a.movrr(0x57, 0x1F); a.an(0x57, 4); a.jmp(sk, cc="NZ", neg=True)
    for i in range(4): a.movrr(0x40 + i, LDA + i)
    for i in range(4): a.movrr0(LDA + i, 0x40 + (i ^ 2))
    a.movrr(0x40, BA); a.movrr(0x41, BB); a.movrr0(BA, 0x41); a.movrr0(BB, 0x40)
    a.label(sk)
    xr0rr(a, BA, MX); xr0rr(a, BB, MY)
    # the DDA (nwalls.py's): I0 = the LA page, I2 = the wall map; offsets and the cell in bank 0
    PX0, PY0, CB0, DX1, DY1 = 0x04, 0x06, 0x16, 0x5E, 0x5F
    a.ldw(0, 0x5600); a.ldw(2, WMP)
    a.movrr(0x57, CELL0); a.movrr0(CB0, 0x57)
    for b, ax, ptr, dreg, step in ((BA, "x", PX0, DX1, 1), (BB, "y", PY0, DY1, 16)):
        ng, dn = L("sn"), L("sd")
        test8(a, b, 0x80); a.jmp(ng, cc="NZ")
        a.ld0(ptr, NW.LAP[ax, 1] & 0xFF); a.ld(dreg, step); a.jmp(dn)
        a.label(ng); a.ld0(ptr, NW.LAP[ax, -1] & 0xFF); a.ld(dreg, (256 - step) & 0xFF)
        a.label(dn)
    def lx(): a.ldm_ro(LX1, PX0, 2, ireg=0); a.addm(LX1, LDA, 2)
    def ly():
        a.ldm_ro(LY1, PY0, 2, ireg=0); a.addm(LY1, LDB, 2)
        a.movrr0(LY0, LY1); a.movrr0(LY0 + 1, LY1 + 1)
    def wall(dc, hit):
        addrr0(a, CB0, dc); a.ld_ro(0x57, CB0, ireg=2); a.an(0x57, 0xFF); a.jmp(hit, cc="NZ", neg=True)
    lx(); ly()
    a.label("ns_dd")
    a.tsbm(LX1, LY0, 2); a.jmp("ns_dx", cc="C")
    wall(DY1, "ns_hy"); a.ad(PY0, 2); ly(); a.jmp("ns_dd")
    a.label("ns_dx")
    wall(DX1, "ns_hx"); a.ad(PX0, 2); lx(); a.jmp("ns_dd")
    for lab, ptr, b, axis, la in (("ns_hx", PX0, BA, 0, 0x44), ("ns_hy", PY0, BB, 1, 0x46)):
        a.label(lab)
        a.ldm_ro(la, ptr, 2, ireg=0)
        a.movrr(0x40, b); a.an(0x40, 0x80)
        if axis: a.sb(0x40, 0xFF)
        a.movrr(0x41, CB0)
        a.movrr0(0x1F, CX)
        for src, pg in ((0x40, FA), (la, FL), (la + 1, FH), (0x41, FC)): wr(a, src, pg, 0x1F)
        a.rtn()


def emit_phase2(a, sw):
    """Every column from its face: field F (own axis) = A or B by the face axis and the swap."""
    a.label(f"P2{'AB'[sw]}")
    a.label(f"c2{sw}")
    a.ldm(LDA, LDB + 1, ireg=1, bank1=False); a.ldm(LSA, BB, ireg=1, bank1=False)
    rd(a, 0x56, FA, XP, 0); a.an(0x56, 1); a.jmp(f"y2{sw}", cc="NZ")
    for axis in (0, 1):
        if axis: a.label(f"y2{sw}")
        F = axis ^ sw                                                   # 0: A, 1: B
        LD, LS, BF, BO = (LDA, LSA, BA, BB) if F == 0 else (LDB, LSB, BB, BA)
        LAD = 0x40 | (LD & 7); E = 0x18 | (LD & 7); P = 0x40 | (LS & 7)                    # E (bank 0): e = LKB - (LA + LD)
        rd(a, LAD, FL, XP, 0); rd(a, LAD + 1, FH, XP, 0)
        a.addm(LAD, LD, 2); a.ld0(E, LKB & 0xFF); a.ld0(E + 1, LKB >> 8); a.subm0(E, LAD, 2)
        rg, dn = L("hr"), L("hd")
        a.movrr(0x57, E + 1); a.an(0x57, 0xF8); a.jmp(rg, cc="NZ")
        a.movrr(0x78, E + 1); a.sb(0x78, (-(HT >> 8)) & 0xFF); a.ld0(0x38, 0); a.ld_ro(HH, E, 0); a.jmp(dn)   # HT[e]
        a.label(rg); a.ld(HH, hcode(255)); a.movrr(0x57, E + 1); a.an(0x57, 0x80); a.jmp(dn, cc="NZ", neg=True); a.ld(HH, 0)
        a.label(dn)
        a.movrr0(T, HH); a.movrr(0x57, T)
        fl = L("fl"); a.sb(0x57, EFLAT); a.jmp(fl, cc="C", neg=True)              # far: the band's commonest type
        a.movrr(HP, BF); a.shl(HP, 3, width=3)   # (BF & 7) << 3: swp, rod, an $38
        a.sb(HP, 0xFA); tex_tail(a); loop_tail(a, sw)
        a.label(fl)
        a.subm(LAD, LD, 2); a.movrr0(0x02, LAD); a.movrr0(0x03, LAD + 1)     # LA (bank 0), then to P (LS's alignment)
        a.movrr(P, 0x02); a.movrr(P + 1, 0x03); a.xr(P + 1, 0x80); a.addm(P, LS, 2)
        a.movrr0(0x02, P); a.movrr0(0x03, P + 1); a.cal("EXP")
        a.movrr(0x57, BO); a.movrr0(T, 0x57); xr0rr(a, T, MY if axis == 0 else MX)
        a.movrr(HS, T); a.movrr(HB, BF); a.movrr(HP, N.PY if axis == 0 else N.PX)
        tex_full(a, sw)


RUNS = FA                                          # regions: the face runs (ol, oh, FA, la lo, la hi), $FF ends
RR, RUN = 0x2F, 0x20                               # bank 0: the run list offset; the run ($20..$24)


def emit_phase2_runs(a, sw):
    """Phase 2 by face runs: per run the axis, la and the column range are known once."""
    assert N.CV & 0xFF == 0
    a.label(f"P2{'AB'[sw]}")
    a.label(f"r2{sw}")
    mov8(a, 0x38, RR); a.ld(0x78, RUNS >> 8); a.ldm(RUN, RUN + 4, ireg=0, bank1=False); a.ad(RR, 5)
    a.movrr(0x57, RUN); a.xr(0x57, 0xFF); a.an(0x57, 0xFF); a.jmp(f"r2x{sw}", cc="NZ")
    a.jmp("WMAXP")
    a.label(f"r2x{sw}")
    mov8(a, XP, RUN)
    a.movrr(0x5A, RUN); a.shl(0x5A, 1); a.ld(0x5B, 0)                     # 2 ol
    a.movrr0(0x3A, 0x5A); a.ld(0x7A, N.CV >> 8)                           # I2 = CV + 2 ol
    a.movrr0(0x2A, 0x5A); a.movrr0(0x2B, 0x5B); a.shl16(0x5A, 0x5B, 2); a.addm(0x5A, 0x2A, 2)   # 10 ol
    mov8(a, 0x1A, RB); mov8(a, 0x1B, RB + 1); a.addm(0x5A, 0x1A, 2)
    a.movrr0(0x39, 0x5A); a.movrr0(0x1F, 0x5B); a.movrr(0x79, 0x1F)       # I1 = RB + 10 ol
    test8(a, RUN + 2, 1); a.jmp(f"c2{sw}1", cc="NZ")
    for axis in (0, 1):
        a.label(f"c2{sw}{axis}")
        F = axis ^ sw
        LD, LS, BF, BO = (LDA, LSA, BA, BB) if F == 0 else (LDB, LSB, BB, BA)
        LAD = 0x40 | (LD & 7); E = 0x18 | (LD & 7); P = 0x40 | (LS & 7)
        a.ldm_io(LD, LD + 1, 1, LD - LDA)                                   # (the record at I1: only what's used)
        a.movrr(LAD, RUN + 3); a.movrr(LAD + 1, RUN + 4)
        a.addm(LAD, LD, 2); a.ld0(E, LKB & 0xFF); a.ld0(E + 1, LKB >> 8); a.subm0(E, LAD, 2)
        rg, dn = L("hr"), L("hd")
        a.movrr(0x57, E + 1); a.an(0x57, 0xF8); a.jmp(rg, cc="NZ")
        a.movrr(0x78, E + 1); a.sb(0x78, (-(HT >> 8)) & 0xFF); a.ld0(0x38, 0); a.ld_ro(HH, E, 0); a.jmp(dn)
        a.label(rg); a.ld(HH, hcode(255)); a.movrr(0x57, E + 1); a.an(0x57, 0x80); a.jmp(dn, cc="NZ", neg=True); a.ld(HH, 0)
        a.label(dn)
        a.movrr0(T, HH); a.movrr(0x57, T)
        tail = lambda: run_tail(a, sw, axis)
        fl = L("fl"); a.sb(0x57, EFLAT); a.jmp(fl, cc="C", neg=True)
        a.ldm_io(BF, BF, 1, BF - LDA); a.movrr(HP, BF); a.shl(HP, 3, width=3)
        a.sb(HP, 0xFA); tex_tail(a); tail()
        a.label(fl)
        a.ldm_io(LSA, BB, 1, LSA - LDA)
        a.subm(LAD, LD, 2); a.movrr0(0x02, LAD); a.movrr0(0x03, LAD + 1)
        a.movrr(P, 0x02); a.movrr(P + 1, 0x03); a.xr(P + 1, 0x80); a.addm(P, LS, 2)
        a.movrr0(0x02, P); a.movrr0(0x03, P + 1); a.cal("EXP")
        a.movrr(0x57, BO); a.movrr0(T, 0x57); xr0rr(a, T, MY if axis == 0 else MX)
        a.movrr(HS, T); a.movrr(HB, BF); a.movrr(HP, N.PY if axis == 0 else N.PX)
        tex_full(a, sw, tail)


def emit_wmax(a):
    """WMAX (the lowest wall bottom) from the runs' end columns: along a face the height is monotonic and the
    wall bottom rises with the code, so the tallest column of a run is one of its ends."""
    MC = 0x22
    a.label("WMAXP")
    a.ld0(RR, 0); a.ld0(MC, 0); a.ld(0x7A, N.CV >> 8)
    a.label("wm_l")
    mov8(a, 0x38, RR); a.ld(0x78, RUNS >> 8); a.ldm(RUN, RUN + 1, ireg=0, bank1=False); a.ad(RR, 5)
    a.movrr(0x57, RUN); a.xr(0x57, 0xFF); a.an(0x57, 0xFF); a.jmp("wm_x", cc="NZ", neg=True)
    for k, off in ((0, 2), (1, 0)):                                        # codes at CV + 2 ol + 2, CV + 2 (oh - 1) + 2
        s = f"wm_{k}"
        a.movrr(0x56, RUN + k); a.shl(0x56, 1); a.sb(0x56, (-off) & 0xFF); a.movrr0(0x3A, 0x56)
        a.ldm(0x56, 0x56, ireg=2); a.movrr0(0x1F, 0x56)
        a.movrr(0x57, MC); a.subrr(0x57, 0x1F); a.jmp(s, cc="C", neg=True); mov8(a, MC, 0x1F)
        a.label(s)
    a.jmp("wm_l")
    a.label("wm_x")
    mov8(a, 0x38, MC); a.ld(0x78, N.WBK >> 8); a.ldm(N.WMAX, N.WMAX, ireg=0); a.rtn()


def run_tail(a, sw, axis):
    a.adw(1, 10); a.ad(XP, 1); a.movrr(0x57, XP); a.subrr(0x57, RUN + 1); a.jmp(f"c2{sw}{axis}", cc="NZ"); a.jmp(f"r2{sw}")


def loop_tail(a, sw):
    """Next column (each path ends with its own copy: no jumps back to a shared tail)."""
    a.ad(XP, 1); a.movrr(0x57, XP); a.sb(0x57, W); a.jmp(f"c2{sw}", cc="NZ")
    a.rtn()


def tex_tail(a):
    """Texel map entry HP (x & 1 picks the map) -> CV: page, height (HH)."""
    a.movrr0(0x38, HP); a.movrr(0x78, XP); a.an(0x78, 1); a.sb(0x78, (-(NW.TMAP >> 8)) & 0xFF)
    a.ldm(0x56, 0x56, ireg=0); a.st_inc(0x56, 2); a.st_inc(HH, 2)


def tex_full(a, sw, tail=None):
    """Inline TEX: off ($58), along sign (HS bit 7), p (HP), band (HB & 7), x (XP) -> CV: page, height (HH).
    The texel maps are indexed (texel << 3) | band: (along & $F8) | band, no shifts. Ends with the loop tail."""
    a.label(L("TEX"))
    a.movrr0(T, 0x58)
    a.an(HB, 7)
    ng = L("an")
    a.an(HS, 0x80); a.jmp(ng, cc="NZ")
    tail = tail or (lambda: loop_tail(a, sw))
    a.addrr(HP, T); a.an(HP, 0xF8); a.movrr0(T, HB); a.orrr(HP, T); tex_tail(a); tail()
    a.label(ng); a.subrr(HP, T); a.an(HP, 0xF8); a.xr(HP, 0xF8); a.movrr0(T, HB); a.orrr(HP, T); tex_tail(a); tail()
    a.rtn()


def wbe_table():
    """The wall bottom row by CV code (for native.WBK's page)."""
    wbk = N.floor_tables()[N.WBK]
    return bytes(wbk[M.hidx(e >> 1)] if e < EGREY else wbk[(e - EGREY) >> 1] if e <= 254 else 0 for e in range(256))


G8 = {}                                                                  # column j of a block -> its register group:
_b0, _b1 = [0x00, 0x08, 0x10, 0x20], [0x40, 0x48, 0x60, 0x68]           # 4 groups a bank (16 of the 28 transpose pairs
for _j in range(8): G8[_j] = (_b1 if bin(_j).count("1") & 1 else _b0).pop(0)   # cross the banks: one XC each)


def transpose8(a, t1=0x5D, t0=0x1C):
    """Registers G8[j] + b (column j, band b) -> G8[b] + j. XCM only exchanges equal positions within groups,
    so it's 28 single XC (bank 1 <-> bank 0, any positions): 16 pairs cross the banks, 12 don't and go through a
    temporary of the other bank (3 XC). Band 7 (the panel) isn't kept, so its 7 pairs are one-way moves."""
    for j in range(8):
        for b in range(j + 1, 8):
            r, q = G8[j] + b, G8[b] + j
            if b == 7:                                                    # band 7 is not kept: only move column 7's byte
                if r >= 0x40 and q < 0x40: a.movrr(r, q)
                elif r < 0x40 and q >= 0x40: a.movrr0(r, q)
                elif r < 0x40: a.movrr(t1, q); a.movrr0(r, t1)
                else: a.movrr0(t0, q); a.movrr(r, t0)
            elif (r >= 0x40) != (q >= 0x40): a.xc(max(r, q), min(r, q))
            elif r < 0x40: a.xc(t1, r); a.xc(t1, q); a.xc(t1, r)
            else: a.xc(r, t0); a.xc(q, t0); a.xc(r, t0)


HATCH = os.environ.get("HATCH") == "1"                                     # far floor under walls: 0 = black (the game's), 1 = grey hatch
GMT = None                                                               # page: CV code -> far floor grey base (set by ngame)


def gm_table():
    """Per CV code: MASKFROM[wb - 32] for a column whose wall bottom wb < 39, else 0.
    The render's far floor grey is then band 4 &= ~(GM[code] & GREYW[x & 3]) with no tests."""
    wbk = wbe_table()
    return bytes(M.MASKFROM[wbk[c] - 32] if 32 <= wbk[c] < 39 else 0 for c in range(256))


def emit_render(a, floor=False, wmax=True):
    """CV -> bitmap, 8 columns a block. Per block: the 8 (page, code) pairs by two LDMs (into the groups of
    columns 4 and 7, whose images load last). Per column: the image's address, the wall bottom straight into
    the WBA run (bank 0 $28..), WMAX (kept in bank 0 $1E meanwhile), the far floor grey mask by one lookup
    (GM) and one NAND (x & 3 is fixed per slot), the image by LDM into its group. Then the transpose and an
    STM per band (11 blocks of 8, one of 7)."""
    X0 = 0x55                                                            # bank 1: the block's first x (STM pre-increments)
    WM = 0x1E                                                            # bank 0: WMAX during the render
    GW = N.floor_tables()[N.GREYWT] if floor else None
    if floor and wmax: a.ld0(WM, 0)
    a.ld0(0x39, (N.CV + 1) & 0xFF); a.ld(0x79, (N.CV + 1) >> 8)
    a.ld(X0, 0); a.ld(0x5E, (W + 7) // 8)

    def col(j):                                                          # column j of the block: I0 <- its image
        cv = (0x60 if j < 4 else 0x68) + 2 * (j & 3); P, C = cv, cv + 1
        a.movrr0(0x38, C); a.movrr0(0x1D, P); a.movrr(0x78, 0x1D); a.ldm(0x58, 0x59, ireg=0)
        a.movrr0(0x38, C); a.ld(0x78, N.WBK >> 8); a.ldm(0x28 + j, 0x28 + j, ireg=0, bank1=False)   # wall bottom
        if floor and wmax:
            mx = L("rmx")                                                # WMAX = max(WMAX, wb)
            a.movrr(0x57, WM); a.subrr(0x57, 0x28 + j); a.jmp(mx, cc="C", neg=True)
            a.movrr(0x57, 0x28 + j); a.movrr0(WM, 0x57)
            a.label(mx)
        if floor and HATCH:
            a.movrr0(0x38, C); a.ld(0x78, GMT >> 8)                      # far floor grey: ~(GM[code] & GREYW[x & 3])
            if G8[j] >= 0x40: a.ldm(0x1C, 0x1C, ireg=0, bank1=False); a._reg_imm(0x0D, 0x1C, GW[j & 3])
            else: a.ldm(0x54, 0x54, ireg=0); a._reg_imm(0x05, 0x54, GW[j & 3])
        a.movrr0(0x38, 0x58); a.movrr0(0x1D, 0x59); a.movrr(0x78, 0x1D)     # I0 <- the column image

    a.label("rn_lp")
    a.ldm(0x60, 0x67, ireg=1); a.ldm(0x68, 0x6F, ireg=1)                 # (page, code) x 8
    for j in range(8):
        if j == 7: a.movrr(0x57, 0x5E); a.sb(0x57, 1); a.jmp("rn_t", cc="NZ", neg=True)   # last block: 7 columns
        col(j); g = G8[j]
        a.ldm(g, g + 6, ireg=0, bank1=g >= 0x40)                         # bands 0..6 (7: the panel)
        if floor and HATCH:
            if g >= 0x40: a.andm(g + 4, 0x1C, 1)
            else: a.andm0(g + 4, 0x54, 1)
    a.label("rn_t")
    transpose8(a)
    a.movrr(0x57, 0x5E); a.sb(0x57, 1); a.jmp("rn_s7", cc="NZ", neg=True)
    for n, lab in ((8, None), (7, "rn_s7")):
        if lab: a.label(lab)
        a.movrr0(0x3A, X0); a.ld(0x7A, N.WBA >> 8); a.stm(0x28, 0x28 + n - 1, ireg=2, bank1=False)
        for b in range(7):                                                # (band 7 is the panel)
            g = G8[b]; a.movrr0(0x3A, X0); a.ld(0x7A, N.BM + b); a.stm(g, g + n - 1, ireg=2, bank1=g >= 0x40)
        if n == 8: a.sb(X0, 256 - 8); a.sb(0x5E, 1); a.jmp("rn_lp", cc="NZ"); a.jmp("rn_end")
    a.label("rn_end")
    if floor and wmax: a.movrr(WMAX_, WM)


WMAX_ = N.WMAX


def build_test(px, py, k, name="rom-span16"):
    a = Asm(N.CODE)
    a.pst("IE", 0); a.pst("IF", 0x01); a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    ld16(a, N.PX, px); ld16(a, N.PY, py); a.ld(0x75, k)
    a.label("A"); a.cal("CAST"); a.label("B0")
    emit_render(a, False); N.emit_copy(a)
    a.label("B"); a.jmp("B")
    N.emit_log(a); N.emit_exp(a); emit_frame(a)
    code = a.assemble(); assert N.CODE + len(code) <= 0x3400, len(code)
    ct = bytearray(); P = M.planes()
    for kk in range(256): ct += bytes(P[b][kk] if (kk < 2 * M.NH + M.GREY_BELOW or kk == 255) else 0xFF for b in range(8))
    blobs = N.tables() + [(N.GREYT, bytes(M.GREYB)), (N.MFROMT, bytes(M.MASKFROM)), (N.COLTAB, bytes(ct)),
                          (N.GTAB, N.grey_table(ct, False)), (N.WBK, wbe_table())]
    db, zm = data_blobs()
    blobs += db + N.log_tables(a.labels) + N.exp_tables(a.labels) + [(N.CODE, code)]
    dst = N.make_rom(blobs, name)
    lab = dict(a.labels); full = dict(lab); lab["B"] = lab["B0"]
    return dst, lab, full, len(code), zm


def test(views):
    ok = True; cy = []
    for px, py, k in views:
        dst, lab, full, n, zm = build_test(px, py, k)
        cyc, ram = N.run(dst, lab, ram=(N.CV + 1, 2 * W)); cy.append(cyc)
        want = spec(px, py, k, zm)
        got = [(ram[2 * x], ram[2 * x + 1]) for x in range(W)]
        bad = [x for x in range(W) if got[x] != want[x]]; ok &= not bad
        print(f"({px / 256:.2f}, {py / 256:.2f}, {22.5 * k:5.1f}): {cyc} cycles, {len(bad)} columns differ"
              + (f" e.g. x={bad[0]} got {got[bad[0]]} want {want[bad[0]]}" if bad else ""))
    print(f"code {n} bytes; all exact: {ok}; cycles mean {sum(cy) / len(cy):.0f} max {max(cy)}")
    return ok


if __name__ == "__main__":
    if "check" in sys.argv: check()
    test([(549, 1096, k) for k in range(16)] + [(2176, 640, 3), (1251, 1914, 10)])
