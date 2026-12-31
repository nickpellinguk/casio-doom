#!/usr/bin/env python3
"""The BSP walk spot check, NM-320 side: the BBC Micro DOOM engine's walk and far-child bbox test, ported.

trace.py (run in the BBC engine's checkout) records, for each pose, the engine's own Python walk with the 6502
clipper answering visibility, the 6502's cycles for the same walk, and the tables. This builds the same walk for
the NM-320 and runs it on the emulator, one ROM per pose:

  rc_node(id):  side = point_on_side(player, node)              axis nodes: one 16-bit compare
                                                                 general: |ndy dx| against |ndx dy| by LOG
                                                                 (exact 16 x 16 multiplies when within MARGIN)
                push id, side; descend(child[side])
                pop; if is_full(): return
                far = side ^ 1
                if ADESC(id, far): descend(child[far]); return
                ext = bbox_check_angle(box[id][far], player)      octant fold, the L8 / ATANEXP log-atan,
                if ext and has_gap(ext): descend(child[far])      the 3 x 3 cell table, viewangletox
  descend(c):   if is_full(): return; leaf: (the subsector); else rc_node(c)

The occlusion queries (is_full, has_gap) are the clipper's, which this doesn't port: their answers come from the
trace, in order, so the walk visits exactly the nodes the 6502 does. Each node and side, bbox extent and subsector
is logged to RAM and must match the trace entry for entry; then the cycles compare like with like.

    python3 bspwalk.py TRACE.json
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
for p in (HERE, os.path.join(ROOT, "tools"), os.path.join(ROOT, "frak"), os.path.join(ROOT, "doom")):
    sys.path.insert(0, p)
import native as N            # doom/native.py: make_rom, run, LOG
from asm import Asm
from mac import L
import zfix as M              # LOG's model (ilog)


_ORIG = {}


def _unstrict():
    for name, f in _ORIG.items(): setattr(Asm, name, f)


def _strict():
    """Bank checks on the register ops this file uses (the assembler encodes the wrong bank silently)."""
    def b0(r): assert 0 <= r < 0x40, hex(r)
    def b1(r): assert 0x40 <= r < 0x80, hex(r)
    rules = {"movrr": (b1, b0), "movrr0": (b0, b1), "addrr": (b1, b0), "subrr": (b1, b0), "xorrr": (b1, b0),
             "orrr": (b1, b0), "andrr": (b1, b0), "ld": (b1, None), "ld0": (b0, None), "ad": (b0, None),
             "sb": (b1, None), "an": (b1, None), "xr": (b1, None), "an0": (b0, None), "ld_io": (b0, None),
             "st_io": (b0, None), "st_inc": (b1, None), "tsbm": (b1, b0), "subm": (b1, b0), "addm": (b1, b0),
             "addm0": (b0, b1), "subm0": (b0, b1), "rod": (b1, None), "rou": (b1, None), "biu": (b1, None),
             "byu": (b1, None), "cmpm": (b1, b1), "bit_i": (b1, None)}
    for name, (c0, c1) in rules.items():
        f = _ORIG.setdefault(name, getattr(Asm, name))
        def w(self, x, y=None, *r, _f=f, _c0=c0, _c1=c1, **k):
            _c0(x)
            if _c1 and y is not None: _c1(y)
            return _f(self, x, *(() if y is None else (y,)), *r, **k)
        setattr(Asm, name, w)

CODE = 0x1800
ANS = 0x2800                  # the query answers (one byte each)
PAR = 0x2F00                  # the pose: WX, WY (raw, biased), PX, PY (prescaled, biased), AF (12-bit angle)
STK = 0x4100                  # RAM: the walk's stack: ids at depth, sides at depth + 64
LOG = 0x4400                  # RAM: the event log
MARGIN = 8                    # LOG compare: decided when the two logs differ by more (1/256 of a doubling)
OPT = os.environ.get("NMOPT") == "1"     # the peephole optimiser: off (it breaks 4 of the 10 logs; gains 3%)
B = 0x8000                    # bias: signed 16-bit coordinates stored offset (unsigned compares order them)

# ---- ROM pages (high window; clear of LOG's $BA/$BC pages and the kept firmware's $9F, $A0, $B1)
_pg = iter([p for p in range(0x80, 0xC0) if p not in (0x9F, 0xA0, 0xB1, 0xBA, 0xBC, 0xBD)])
def page(): return next(_pg) << 8
P_TYPE, P_C0, P_C1, P_N0, P_N1 = page(), page(), page(), page(), page()     # type; axis constant / nx (lo, hi); ny
P_SGN, P_LY0, P_LY1, P_LX0, P_LX1 = page(), page(), page(), page(), page()  # signs; ilog |ndy|, ilog |ndx|
P_AY0, P_AY1, P_AX0, P_AX1 = page(), page(), page(), page()                 # |ndy|, |ndx|
P_CH0, P_CH1, P_FLG = page(), page(), page()                                 # children; leaf and ADESC bits
P_BOX = [[page() for _ in range(8)] for _ in range(2)]                       # per far side: T, B, L, R (lo, hi)
P_L8 = page()
P_LJ = [page() for _ in range(4)]                                            # L(v), v >= 256, by v >> 2: lo (2), hi (2)
P_AT0, P_AT1 = page(), page()                                                # ATANEXP lo, hi
P_VLO = [page() for _ in range(4)]                                           # by r = (phi + 512) & 4095 < 1024:
P_VHI = [page() for _ in range(4)]                                           # max(0, col - 1), min(255, col + 1)


def Lv(T, v):
    if v < 256: return T["L8"][v]
    i = v >> 3
    if (v & 4) and i < 255: return ((T["L8"][i] + T["L8"][i + 1] + 1) >> 1) + 96
    return T["L8"][i] + 96


def tables(T):
    nodes = T["nodes"]
    pg = {k: bytearray(256) for k in [P_TYPE, P_C0, P_C1, P_N0, P_N1, P_SGN, P_LY0, P_LY1, P_LX0, P_LX1,
                                       P_AY0, P_AY1, P_AX0, P_AX1, P_CH0, P_CH1, P_FLG] + sum(P_BOX, [])}
    for i, n in enumerate(nodes):
        ndx, ndy = n["ndx"], n["ndy"]
        if ndx == 0: t, c = (0 if ndy > 0 else 1), n["nx"]          # x > nx  /  x < nx
        elif ndy == 0: t, c = (3 if ndx > 0 else 2), n["ny"]        # y < ny  /  y > ny
        else: t, c = 4, n["nx"]
        pg[P_TYPE][i] = t
        pg[P_C0][i], pg[P_C1][i] = (c + B) & 0xFF, (c + B) >> 8
        pg[P_N0][i], pg[P_N1][i] = (n["ny"] + B) & 0xFF, (n["ny"] + B) >> 8
        pg[P_SGN][i] = (ndy < 0) | (ndx < 0) << 1
        ly, lx = M.ilog(abs(ndy)), M.ilog(abs(ndx))
        pg[P_LY0][i], pg[P_LY1][i], pg[P_LX0][i], pg[P_LX1][i] = ly & 0xFF, ly >> 8, lx & 0xFF, lx >> 8
        pg[P_AY0][i], pg[P_AY1][i], pg[P_AX0][i], pg[P_AX1][i] = abs(ndy) & 0xFF, abs(ndy) >> 8, abs(ndx) & 0xFF, abs(ndx) >> 8
        for s in (0, 1):
            ch = n["ch"][s]
            (pg[P_CH0] if s == 0 else pg[P_CH1])[i] = ch & 0xFF
            if ch & 0x8000: pg[P_FLG][i] |= 1 << s                 # leaf
            if n["adesc"][s]: pg[P_FLG][i] |= 4 << s                # no bbox test for this far side
            for f, v in enumerate(n["box"][s]):
                pg[P_BOX[s][2 * f]][i], pg[P_BOX[s][2 * f + 1]][i] = (v + B) & 0xFF, (v + B) >> 8
    out = [(k, bytes(v)) for k, v in pg.items()]
    out.append((P_L8, bytes(T["L8"])))
    lj = [Lv(T, max(256, j << 2)) for j in range(512)]
    out += [(P_LJ[0], bytes(v & 0xFF for v in lj[:256])), (P_LJ[1], bytes(v & 0xFF for v in lj[256:])),
            (P_LJ[2], bytes(v >> 8 for v in lj[:256])), (P_LJ[3], bytes(v >> 8 for v in lj[256:]))]
    out += [(P_AT0, bytes(v & 0xFF for v in T["ATANEXP"])), (P_AT1, bytes(v >> 8 for v in T["ATANEXP"]))]
    vc = T["VCOL"]                                                   # _phi_col(phi) for phi in -1024..1024
    col = [vc[(r - 512) + 1024] for r in range(1024)]
    lo = bytes(max(0, c - 1) for c in col); hi = bytes(min(255, c + 1) for c in col)
    out += [(P_VLO[k], lo[256 * k:256 * k + 256]) for k in range(4)] + [(P_VHI[k], hi[256 * k:256 * k + 256]) for k in range(4)]
    return out


# ---- registers
# bank 0: $00-$03 LOG's ($1E, $38, $78, $58-$5C too); $04 id, $05 side, $06 depth, $07 leaf; $08 WX, $0A WY, $0C PX,
# $0E PY (biased); $10 AF; $12 flags/type, $13 signs; $14 r1, $16 r2; $18 T, $1A B, $1C L, $1E R; $20-$27 corners
# (and the products); $28 dx, $2A dy, $2C num, $2E den; $30 angle; $32,$33 codes/cells; $34,$35 lo, hi (and a
# temp); $36 signs; $37 a temp. bank 1: $60-$67 temps (the multiplicand), $68-$6F compare temps, $70 the answer,
# $71 the log byte, $72-$77 temps, $7E a temp.
ID, SIDE, DEP, LEAF = 0x04, 0x05, 0x06, 0x07
WX, WY, PX, PY, AF = 0x08, 0x0A, 0x0C, 0x0E, 0x10


def cp00(a, d, s): a.movrr(0x7E, s); a.movrr0(d, 0x7E)
def cp16(a, d, s): cp00(a, d, s); cp00(a, d + 1, s + 1)


def lt16(a, x, y):
    """carry = x < y (bank-0 pairs, unsigned)."""
    t = 0x68 | (y & 7); a.movrr(t, x); a.movrr(t + 1, x + 1); a.tsbm(t, y, 2)


def sub16(a, d, x, y):
    """bank-0 pair d = x - y."""
    t = 0x68 | (y & 7); a.movrr(t, x); a.movrr(t + 1, x + 1); a.subm(t, y, 2); a.movrr0(d, t); a.movrr0(d + 1, t + 1)


def neg16(a, r):
    a.movrr(0x6C, r); a.movrr(0x6D, r + 1); a.cmpm(0x6C, 0x6D); a.movrr0(r, 0x6C); a.movrr0(r + 1, 0x6D)


def jneg(a, r, lab):                  # jump if bank-0 pair r is negative
    a.movrr(0x6E, r + 1); a.bit_i(0x6E, 0x80); a.jmp(lab, cc="NZ", neg=True)


def nz16(a, r):                       # NZ if bank-0 pair r is non-zero
    a.movrr(0x6E, r + 1); a.orrr(0x6E, r)


def seti0(a, r):                      # I0's low byte = bank-0 r
    a.movrr(0x60, r); a.movrr0(0x38, 0x60)


def fld(a, dst, pg):                  # bank-0 dst = ROM byte pg[I0 low]
    a.ld(0x78, pg >> 8); a.ld_io(dst, 0, 0)


def logb(a, v): a.ld(0x71, v); a.st_inc(0x71, 2)
def logr(a, r): a.movrr(0x71, r); a.st_inc(0x71, 2)


def answer(a):                        # the next query answer: NZ = yes
    a.ldm(0x70, 0x70, ireg=1); a.an(0x70, 0xFF)


def child(a):
    """ID, LEAF = the child on side SIDE of node ID."""
    seti0(a, ID); fld(a, 0x12, P_FLG)
    c1, cd = L("c1"), L("cd")
    a.movrr(0x60, SIDE); a.an(0x60, 0xFF); a.jmp(c1, cc="NZ")
    fld(a, ID, P_CH0); a.movrr(0x60, 0x12); a.an(0x60, 1); a.jmp(cd)
    a.label(c1); fld(a, ID, P_CH1); a.movrr(0x60, 0x12); a.an(0x60, 2)
    a.label(cd); a.movrr0(LEAF, 0x60)


def emit(a):
    a.label("DESC")                                                  # child ID (LEAF set if a subsector)
    answer(a); a.jmp("ret", cc="NZ")                                 # is_full
    a.movrr(0x60, LEAF); a.an(0x60, 0xFF); a.jmp("RCNODE", cc="NZ", neg=True)
    logb(a, 4); logr(a, ID)
    a.label("ret"); a.rtn()

    a.label("RCNODE")
    seti0(a, ID); a.cal("SIDE")
    logb(a, 1); logr(a, ID); logr(a, SIDE)
    seti0(a, DEP); a.ld(0x78, STK >> 8); a.st_io(ID, 0, 0); a.st_io(SIDE, 0, 64); a.ad(DEP, 1)   # push
    child(a); a.cal("DESC")                                          # the near child
    a.ad(DEP, 0xFF); seti0(a, DEP); a.ld(0x78, STK >> 8); a.ld_io(ID, 0, 0); a.ld_io(SIDE, 0, 64)  # pop
    answer(a); a.jmp("ret", cc="NZ")                                 # is_full
    a.movrr(0x60, SIDE); a.xr(0x60, 1); a.movrr0(SIDE, 0x60)         # the far side
    seti0(a, ID); fld(a, 0x12, P_FLG)
    t1, go = L("t1"), L("go")
    a.movrr(0x60, SIDE); a.an(0x60, 0xFF); a.jmp(t1, cc="NZ")
    a.movrr(0x60, 0x12); a.an(0x60, 4); a.jmp(go, cc="NZ"); a.jmp("rc_test")
    a.label(t1); a.movrr(0x60, 0x12); a.an(0x60, 8); a.jmp(go, cc="NZ")   # ADESC: no test
    a.label("rc_test")
    a.cal("BBOX"); a.jmp("ret", cc="NZ", neg=True)                   # no extent
    answer(a); a.jmp("ret", cc="NZ", neg=True)                       # has_gap
    a.label(go)
    child(a); a.jmp("DESC")                                          # the far child (tail)
    emit_side(a); emit_bbox(a); emit_pta(a)


def emit_side(a):
    """SIDE: SIDE = point_on_side(WX, WY, node) (I0 low = ID): 0 iff ndy dx - ndx dy > 0."""
    a.label("SIDE")
    fld(a, 0x12, P_TYPE); fld(a, 0x14, P_C0); fld(a, 0x15, P_C1)    # type; C (biased)
    s0, s1 = L("s0"), L("s1")
    ts = [L("t1"), L("t2"), L("t3"), L("tg")]
    for t, (x, y) in enumerate([(0x14, WX), (WX, 0x14), (0x14, WY), (WY, 0x14)]):   # C < x, x < C, C < y, y < C
        a.movrr(0x60, 0x12); a.sb(0x60, t); a.jmp(ts[t], cc="NZ")
        lt16(a, x, y); a.jmp(s0, cc="C"); a.jmp(s1)
        a.label(ts[t])
    # general: dx, dy; codes s1 = sgn(ndy) sgn(dx), s2 = sgn(ndx) sgn(dy): 0 zero, 1 +, 2 -
    fld(a, 0x16, P_N0); fld(a, 0x17, P_N1); fld(a, 0x13, P_SGN)
    sub16(a, 0x28, WX, 0x14); sub16(a, 0x2A, WY, 0x16)
    for code, r, bit in ((0x32, 0x28, 1), (0x33, 0x2A, 2)):
        z, ng, dn = L("z"), L("n"), L("d")
        nz16(a, r); a.jmp(z, cc="NZ", neg=True)
        a.ld(0x62, 1); jneg(a, r, ng); a.jmp(dn)
        a.label(ng); a.ld(0x62, 2); neg16(a, r)                      # (and r = |r|)
        a.label(dn)
        k = L("k"); a.movrr(0x60, 0x13); a.an(0x60, bit); a.jmp(k, cc="NZ", neg=True); a.xr(0x62, 3)
        a.label(k); a.movrr0(code, 0x62); a.jmp(z + "x")
        a.label(z); a.ld0(code, 0)
        a.label(z + "x")
    same = L("same")
    a.movrr(0x60, 0x32); a.xorrr(0x60, 0x33); a.jmp(same, cc="NZ", neg=True)
    # different: D > 0 iff rank(s1) > rank(s2), rank - 0 < zero 1 < + 2 (code 2 -> 0, 0 -> 1, 1 -> 2)
    for code, rk in ((0x32, 0x62), (0x33, 0x63)):
        r0, r2, rd = L("r0"), L("r2"), L("rd")
        a.movrr(0x60, code); a.sb(0x60, 1); a.jmp(r0, cc="C"); a.jmp(r2, cc="NZ")
        a.ld(rk, 2); a.jmp(rd)
        a.label(r0); a.ld(rk, 1); a.jmp(rd)
        a.label(r2); a.ld(rk, 0)
        a.label(rd)
    a.movrr0(0x37, 0x62); a.subrr(0x63, 0x37); a.jmp(s0, cc="C"); a.jmp(s1)   # r2 - r1 < 0
    a.label(same)
    a.movrr(0x60, 0x32); a.an(0x60, 0xFF); a.jmp(s1, cc="NZ", neg=True)     # both zero: D = 0
    # |t1| = |ndy| |dx| against |t2| = |ndx| |dy|, by logs: la - lb
    cp16(a, 0x00, 0x28); a.cal("LOG"); a.movrr(0x74, 0x02); a.movrr(0x75, 0x03)
    seti0(a, ID); fld(a, 0x34, P_LY0); fld(a, 0x35, P_LY1); a.addm(0x74, 0x34, 2)          # la ($74)
    cp16(a, 0x00, 0x2A); a.cal("LOG"); a.movrr(0x76, 0x02); a.movrr(0x77, 0x03)
    seti0(a, ID); fld(a, 0x34, P_LX0); fld(a, 0x35, P_LX1)
    a.movrr0(0x36, 0x76); a.movrr0(0x37, 0x77); a.movrr(0x76, 0x34); a.movrr(0x77, 0x35)
    a.movrr0(0x34, 0x76); a.movrr0(0x35, 0x77); a.movrr(0x76, 0x36); a.movrr(0x77, 0x37)
    a.movrr0(0x36, 0x76); a.movrr0(0x37, 0x77)                       # log|dy| (bank 0 $36)
    # lb = log|ndx| ($34) + log|dy| ($36) -> bank 1 $76; d = la - lb -> bank 1 $74
    a.movrr(0x76, 0x34); a.movrr(0x77, 0x35); a.addm(0x76, 0x36, 2)
    a.movrr0(0x36, 0x76); a.movrr0(0x37, 0x77)
    a.movrr0(0x34, 0x76); a.movrr0(0x35, 0x77); a.subm(0x74, 0x34, 2)
    gt, lt, ex, dn = L("gt"), L("lt"), L("ex"), L("dn")
    a.movrr0(0x34, 0x74); a.movrr0(0x35, 0x75)                       # d (bank 0 $34)
    a.ld0(0x36, MARGIN); a.ld0(0x37, 0)
    jneg(a, 0x34, dn)
    lt16(a, 0x36, 0x34); a.jmp(gt, cc="C"); a.jmp(ex)               # MARGIN < d
    a.label(dn); neg16(a, 0x34); lt16(a, 0x36, 0x34); a.jmp(lt, cc="C")     # MARGIN < -d
    a.label(ex)                                                      # too close: exact products
    seti0(a, ID); fld(a, 0x2C, P_AY0); fld(a, 0x2D, P_AY1); mul(a, 0x2C, 0x28, 0x20, 0x60)   # |ndy||dx| -> $20..$23
    seti0(a, ID); fld(a, 0x2C, P_AX0); fld(a, 0x2D, P_AX1); mul(a, 0x2C, 0x2A, 0x24, 0x64)   # |ndx||dy| -> $24..$27
    for k in range(4): a.movrr(0x64 + k, 0x20 + k)
    a.tsbm(0x64, 0x24, 4); a.jmp(lt, cc="C")                         # p1 < p2
    for k in range(4): a.movrr(0x60 + k, 0x24 + k)
    a.tsbm(0x60, 0x20, 4); a.jmp(gt, cc="C")                         # p2 < p1
    a.jmp(s1)                                                        # equal: D = 0
    a.label(gt)                                                      # |t1| > |t2|: D > 0 iff the sign is +
    a.movrr(0x60, 0x32); a.sb(0x60, 1); a.jmp(s0, cc="NZ", neg=True); a.jmp(s1)
    a.label(lt)
    a.movrr(0x60, 0x32); a.sb(0x60, 1); a.jmp(s1, cc="NZ", neg=True); a.jmp(s0)
    a.label(s0); a.ld0(SIDE, 0); a.rtn()
    a.label(s1); a.ld0(SIDE, 1); a.rtn()


def mul(a, m, n, acc, mc):
    """bank-0 acc..acc+3 = bank-0 pair m x bank-0 pair n (unsigned), shift and add; mc: a bank-1 run aligned with acc."""
    a.ld0(acc, 0); a.ld0(acc + 1, 0); a.ld0(acc + 2, 0); a.ld0(acc + 3, 0)
    a.movrr(mc, m); a.movrr(mc + 1, m + 1); a.ld(mc + 2, 0); a.ld(mc + 3, 0)
    a.movrr(0x6C, n); a.movrr(0x6D, n + 1); a.ld(0x6B, 16)
    lp, sk = L("ml"), L("mk")
    a.label(lp)
    a.rod(0x6D); a.rod(0x6C); a.jmp(sk, cc="C", neg=True)
    a.addm0(acc, mc, 4)
    a.label(sk)
    a.biu(mc); a.rou(mc + 1); a.rou(mc + 2); a.rou(mc + 3)
    a.sb(0x6B, 1); a.jmp(lp, cc="NZ")


CC = [[3, 0, 2, 1], [3, 0, 2, 0], [3, 1, 2, 0], None, [2, 0, 2, 1], None, [3, 1, 3, 0], None,
      [2, 0, 3, 1], [2, 1, 3, 1], [2, 1, 3, 0]]


def emit_bbox(a):
    """BBOX: node ID, far side SIDE. Logs the extent; NZ = an extent (lo $34, hi $35), Z = none."""
    a.label("BBOX")
    seti0(a, ID)
    b1, bg = L("b1"), L("bg")
    a.movrr(0x60, SIDE); a.an(0x60, 0xFF); a.jmp(b1, cc="NZ")
    for f in range(8): fld(a, 0x18 + f, P_BOX[0][f])
    a.jmp(bg)
    a.label(b1)
    for f in range(8): fld(a, 0x18 + f, P_BOX[1][f])
    a.label(bg)
    T_, B_, L_, R_ = 0x18, 0x1A, 0x1C, 0x1E
    io = L("io")                                                     # L <= px <= R and B <= py <= T: full
    lt16(a, PX, L_); a.jmp(io, cc="C"); lt16(a, R_, PX); a.jmp(io, cc="C")
    lt16(a, PY, B_); a.jmp(io, cc="C"); lt16(a, T_, PY); a.jmp(io, cc="C")
    a.jmp("bb_full")
    a.label(io)
    x1, x2, xd = L("x1"), L("x2"), L("xd")                           # boxx -> bank 1 $62
    lt16(a, L_, PX); a.jmp(x1, cc="C"); a.ld(0x62, 0); a.jmp(xd)     # px <= L
    a.label(x1); lt16(a, PX, R_); a.jmp(x2, cc="C", neg=True); a.ld(0x62, 1); a.jmp(xd)
    a.label(x2); a.ld(0x62, 2)
    a.label(xd)
    y1, y2, yd = L("y1"), L("y2"), L("yd")                           # boxy -> bank 1 $63
    lt16(a, PY, T_); a.jmp(y1, cc="C"); a.ld(0x63, 0); a.jmp(yd)     # py >= T
    a.label(y1); lt16(a, B_, PY); a.jmp(y2, cc="C", neg=True); a.ld(0x63, 1); a.jmp(yd)
    a.label(y2); a.ld(0x63, 2)
    a.label(yd)
    a.biu(0x63); a.biu(0x63); a.movrr0(0x37, 0x62); a.addrr(0x63, 0x37)   # idx = 4 boxy + boxx
    FR = {0: T_, 1: B_, 2: L_, 3: R_}
    for idx, cc in enumerate(CC):
        if cc is None: continue
        n = L("cc")
        a.movrr0(0x37, 0x63); a.movrr(0x60, 0x37); a.sb(0x60, idx); a.jmp(n, cc="NZ")
        for k, f in enumerate(cc): cp16(a, 0x20 + 2 * k, FR[f])     # c1x, c1y, c2x, c2y
        a.jmp("bb_c")
        a.label(n)
    a.label("bb_full"); a.ld0(0x34, 0); a.ld0(0x35, 255); a.jmp("bb_out")
    a.label("bb_c")
    for k in (0, 1):
        sub16(a, 0x28, 0x20 + 4 * k, PX); sub16(a, 0x2A, 0x22 + 4 * k, PY)
        a.cal("PTA")                                                 # angle -> $30
        a.movrr(0x70, AF); a.movrr(0x71, AF + 1); a.subm(0x70, 0x30, 2)
        eps = EPS_[0] if k == 0 else (-EPS_[0]) & 0xFFFF
        a.ld0(0x28, eps & 0xFF); a.ld0(0x29, eps >> 8); a.subm(0x70, 0x28, 2)
        a.sb(0x71, 0xFE); a.an(0x71, 0x0F)                           # r = (phi -/+ EPS + 512) & 4095
        a.movrr0(0x14 + 2 * k, 0x70); a.movrr0(0x15 + 2 * k, 0x71)
        c0, c1, cd = L("c0"), L("c1"), L("cd")
        a.movrr0(0x37, 0x71); a.movrr(0x60, 0x37); a.sb(0x60, 4); a.jmp(c0, cc="C")
        a.movrr(0x60, 0x37); a.sb(0x60, 10); a.jmp(c1, cc="C")
        a.ld0(0x32 + k, 2); a.jmp(cd)
        a.label(c0); a.ld0(0x32 + k, 0); a.jmp(cd)
        a.label(c1); a.ld0(0x32 + k, 1)
        a.label(cd)
    ff, fx, rf = L("ff"), L("fx"), L("rf")
    a.movrr(0x60, 0x32); a.an(0x60, 0xFF); a.jmp(fx, cc="NZ")
    a.movrr(0x60, 0x33); a.an(0x60, 0xFF); a.jmp(ff, cc="NZ", neg=True)
    vt(a, 0x14, 0x34, P_VLO); a.ld0(0x35, 255); a.jmp("bb_out")      # (F, R/L)
    a.label(ff)
    vt(a, 0x14, 0x34, P_VLO); vt(a, 0x16, 0x35, P_VHI)               # (F, F)
    a.movrr(0x60, 0x35); a.subrr(0x60, 0x34); a.jmp("bb_none", cc="C")
    a.jmp("bb_out")
    a.label(fx)
    a.movrr(0x60, 0x33); a.an(0x60, 0xFF); a.jmp(rf, cc="NZ")
    a.ld0(0x34, 0); vt(a, 0x16, 0x35, P_VHI); a.jmp("bb_out")        # (R/L, F)
    a.label(rf)
    a.movrr(0x60, 0x32); a.sb(0x60, 2); a.jmp("bb_none", cc="NZ")
    a.movrr(0x60, 0x33); a.sb(0x60, 1); a.jmp("bb_none", cc="NZ")
    a.jmp("bb_full")                                                 # (L, R)
    a.label("bb_none"); logb(a, 3); a.ld(0x60, 0); a.an(0x60, 0xFF); a.rtn()
    a.label("bb_out"); logb(a, 2); logr(a, 0x34); logr(a, 0x35); a.ld(0x60, 1); a.an(0x60, 0xFF); a.rtn()


EPS_ = [12]
TA0_ = [0]


def vt(a, r, dst, pages):
    """bank-0 dst = pages[r >> 8][r & 255], r a bank-0 pair < 1024."""
    seti0(a, r); d = L("vd")
    for k in range(4):
        n = L("v")
        if k < 3: a.movrr(0x60, r + 1); a.sb(0x60, k); a.jmp(n, cc="NZ")
        fld(a, dst, pages[k]); a.jmp(d)
        if k < 3: a.label(n)
    a.label(d)


def lv(a, v, out1):
    """bank-1 pair out1 = L(v), v a bank-0 pair < 2048."""
    big, d, h1 = L("lb"), L("ld"), L("h1")
    a.movrr(0x60, v + 1); a.an(0x60, 0xFF); a.jmp(big, cc="NZ")
    seti0(a, v); fld(a, 0x37, P_L8); a.movrr(out1, 0x37); a.ld(out1 + 1, 0); a.jmp(d)
    a.label(big)                                                     # j = v >> 2
    a.movrr(0x6C, v); a.movrr(0x6D, v + 1)
    a.byu(0x6B); a.rod(0x6D); a.rod(0x6C); a.byu(0x6B); a.rod(0x6D); a.rod(0x6C)
    a.movrr0(0x38, 0x6C)
    a.an(0x6D, 0xFF); a.jmp(h1, cc="NZ")
    fld(a, 0x37, P_LJ[0]); a.movrr(out1, 0x37); fld(a, 0x37, P_LJ[2]); a.movrr(out1 + 1, 0x37); a.jmp(d)
    a.label(h1)
    fld(a, 0x37, P_LJ[1]); a.movrr(out1, 0x37); fld(a, 0x37, P_LJ[3]); a.movrr(out1 + 1, 0x37)
    a.label(d)


def emit_pta(a):
    """PTA: bank-0 $30,$31 = point_to_angle_f(dx $28, dy $2A) (signed; both are made magnitudes)."""
    a.label("PTA")
    a.ld(0x62, 0)
    for bit, r in ((1, 0x28), (2, 0x2A)):
        p = L("p"); n = L("n")
        jneg(a, r, n); a.jmp(p)
        a.label(n); neg16(a, r)
        a.sb(0x62, 256 - bit)
        a.label(p)
    a.movrr0(0x36, 0x62)                                             # signs: bit 0 dx < 0, bit 1 dy < 0
    z = L("z")
    nz16(a, 0x28); a.jmp(z, cc="NZ"); nz16(a, 0x2A); a.jmp(z, cc="NZ")
    a.ld0(0x30, 0); a.ld0(0x31, 0); a.rtn()                          # dx = dy = 0
    a.label(z)
    bA, tg = L("A"), L("tg")
    lt16(a, 0x28, 0x2A); a.jmp(bA, cc="C", neg=True)                 # adx < ady: B
    a.ld(0x63, 1); cp16(a, 0x2C, 0x28); cp16(a, 0x2E, 0x2A); a.jmp(tg)
    a.label(bA)
    a.ld(0x63, 0); cp16(a, 0x2C, 0x2A); cp16(a, 0x2E, 0x28)
    lt16(a, 0x2A, 0x28); a.jmp(tg, cc="C")                           # ady < adx (else equal: 45 degrees)
    a.ld(0x74, 0); a.ld(0x75, 2); a.jmp("pt_t")
    a.label(tg)
    nz = L("nz")
    nz16(a, 0x2C); a.jmp(nz, cc="NZ")
    a.ld(0x74, TA0_[0] & 0xFF); a.ld(0x75, TA0_[0] >> 8); a.jmp("pt_t")
    a.label(nz)
    lv(a, 0x2E, 0x74); lv(a, 0x2C, 0x76)                             # L(den), L(num)
    a.movrr0(0x34, 0x76); a.movrr0(0x35, 0x77); a.subm(0x74, 0x34, 2)   # k
    kn, kb, kk = L("kn"), L("kb"), L("kk")
    a.bit_i(0x75, 0x80); a.jmp(kn, cc="NZ", neg=True)
    a.an(0x75, 0xFF); a.jmp(kb, cc="NZ"); a.jmp(kk)
    a.label(kn); a.ld(0x74, 0); a.jmp(kk)
    a.label(kb); a.ld(0x74, 255)
    a.label(kk)
    a.movrr0(0x38, 0x74); fld(a, 0x34, P_AT0); fld(a, 0x35, P_AT1); a.movrr(0x74, 0x34); a.movrr(0x75, 0x35)
    a.label("pt_t")                                                  # t in bank 1 $74: angle = base +/- t
    TAB = {(0, 0): (0, 1), (2, 0): (4096, -1), (1, 0): (2048, -1), (3, 0): (2048, 1),
           (0, 1): (1024, -1), (2, 1): (3072, 1), (1, 1): (1024, 1), (3, 1): (3072, -1)}
    a.movrr0(0x37, 0x63)
    for (sg, br), (base, sn) in TAB.items():
        n = L("o")
        a.movrr(0x60, 0x36); a.sb(0x60, sg); a.jmp(n, cc="NZ")
        a.movrr(0x60, 0x37); a.sb(0x60, br); a.jmp(n, cc="NZ")
        if sn > 0:
            a.ld0(0x34, base & 0xFF); a.ld0(0x35, (base >> 8) & 0xFF); a.addm(0x74, 0x34, 2)
        else:
            a.movrr0(0x34, 0x74); a.movrr0(0x35, 0x75); a.ld(0x74, base & 0xFF); a.ld(0x75, (base >> 8) & 0xFF)
            a.subm(0x74, 0x34, 2)
        a.an(0x75, 0x0F); a.movrr0(0x30, 0x74); a.movrr0(0x31, 0x75); a.rtn()
        a.label(n)
    a.rtn()


def build(T, P):
    _strict()
    a = Asm(CODE); a.pst("IE", 0)
    a.ldw(1, PAR); a.ldm(WX, WX + 7, ireg=1, bank1=False); a.ldm(AF, AF + 1, ireg=1, bank1=False)
    a.ldw(1, ANS); a.ldw(2, LOG - 1); a.ld0(DEP, 0)
    a.label("A")
    a.ld0(ID, T["root"] & 0xFF); a.ld0(LEAF, 0)
    a.cal("DESC")
    a.label("B")
    logb(a, 0xFF)
    a.label("hang"); a.jmp("hang")
    emit(a)
    N.emit_log(a)
    _unstrict()
    if OPT:
        import nmopt
        nmopt.optimize([a], a.labels["A"], passes=nmopt.PASSES)
    code = a.assemble()
    wx, wy, ab = P["pose"]; px, py = P["pint"]
    par = b"".join(((v + B) & 0xFFFF).to_bytes(2, "little") for v in (int(wx), int(wy), px, py)) + ((ab * 16) & 4095).to_bytes(2, "little")
    return a, code, par


def expected(P):
    out = []
    ev = P["events"]                                 # (a point-in-subsector descent comes first: skip it)
    k = next(i for i in range(1, len(ev)) if ev[i][0] == "node" and ev[i][1] == ev[0][1])
    for e in ev[k:]:
        if e[0] == "node": out += [1, e[1], e[2]]
        elif e[0] == "bbox": out += [2, e[3][0], e[3][1]] if e[3] else [3]
        elif e[0] == "ss": out += [4, e[1] & 0xFF]
    return out + [0xFF]


if __name__ == "__main__":
    D = json.load(open(sys.argv[1])); T = D["tables"]
    EPS_[0] = T["EPS"]; TA0_[0] = T["TA0"]
    tb = tables(T)
    tot_n = tot_6 = 0
    for P in D["poses"]:
        if any(float(v) != int(v) for v in P["pose"][:2]): continue
        a, code, par = build(T, P)
        ans = bytes(P["answers"])
        dst = N.make_rom(tb + N.tables() + N.log_tables(a.labels) + [(CODE, code), (ANS, ans), (PAR, par)], "rom-bbcwalk")
        want = expected(P)
        cyc, ram = N.run(dst, a.labels, ram=(LOG, len(want) + 16))
        got = list(ram[:len(want)]) if ram else None
        ok = got == want
        w6 = P["c6502"]["walk"]
        print(f"{tuple(P['pose'])}: {'MATCH' if ok else 'DIFFER'}  NM-320 {cyc} cycles = {cyc / 0.91e6 * 1000:.1f} ms;"
              f"  6502 {w6} = {w6 / 2e6 * 1000:.1f} ms;  ratio {cyc / 0.91e6 / (w6 / 2e6):.1f}x")
        if not ok:
            i = next((k for k in range(min(len(got or []), len(want))) if got[k] != want[k]), None)
            print("   first difference at", i, "want", want[max(0, (i or 0) - 6):(i or 0) + 6], "got", (got or [])[max(0, (i or 0) - 6):(i or 0) + 6])
        tot_n += cyc; tot_6 += w6
    print(f"all poses: NM-320 {tot_n} cycles ({tot_n / 0.91e6 * 1000:.0f} ms), 6502 {tot_6} ({tot_6 / 2e6 * 1000:.0f} ms): "
          f"{tot_n / 0.91e6 / (tot_6 / 2e6):.2f}x the time")
