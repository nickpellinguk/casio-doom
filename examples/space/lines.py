#!/usr/bin/env python3
"""Lines for the NM-320 as walks through precompiled cells.

The frame buffer: band b (rows 8b .. 8b+7) is RAM page FB/256 + b, column c at offset c + 8.
Row k of a band is bit BIT[k], the LCD's own order (3, 2, 1, 0, 7, 6, 5, 4 from the top): each
cell's OR immediate carries its row's bit, so the order costs nothing and the bytes go to the
LCD as they are. A line touches it through an 8-byte block held in bank-0
registers $00-$07 (LDM in, STM out), so memory is touched once per block, not per pixel.

The pixels are a walk through a grid of cells, one cell per (j, k): register j of the block,
row k of the band. The code position is the pixel position, so a cell is three instructions:

    G(j, k):  OR  R_j, $80 >> k       the pixel
              SB  ERR, minor          Bresenham; a borrow means a minor step
              JMP C -> H(next after a minor step)
              (falls through to G(next))

The step's "ERR += major" is deferred into a second grid H, whose cells add (major - minor)
instead: a carry there means no step. So every pixel costs the same three instructions,
30 cycles, and a step costs nothing extra. G is laid out along the major axis and H along
the diagonal, so each grid's usual successor is its fall-through.

Four orientations, each with its own G and H grids:
  x-major, y down / y up    major +x (lines are drawn left to right)
  y-major, x right / x left major +y (top to bottom)

Entry is two table reads. An x-major G row k starts page XPAGES + k, cell j at 9 j, so the
entry is (page of y & 7, 9 j0); the y-major entry chains sit at fixed addresses, cell k at
9 k. Setup is one path per quadrant of (dx, dy) and major axis, with no run-time tests of
direction. The other chains and the stubs fill the rest of those pages.

Leaving the grid goes to a stub:
  x-major, past j = 7: store the block, load the next 8 columns. The first block is entered
      at j0 = (-columns) mod 8, so the line ends exactly at a block end: the stub's block
      count is the only end test.
  x-major, past a band edge: store, move both pointers a page, reload, carry on.
  y-major, past k = 7: store, re-centre the block on the line's column in the next band
      (in 8 rows a y-major line moves at most 7 columns, so the block never runs out within
      a band). The band count ends the line: the last band is walked to its bottom, then
      the rows past the end are masked off (orig | walked & rows <= end) before storing.

The model is the same Bresenham as ship.line, so pictures match pixel for pixel.
"""
import itertools

FB = 0x4000
BIT = [1 << (3 - k if k < 4 else 11 - k) for k in range(8)]   # row k's bit, in the LCD's own order

# registers
XA, YA, XB, YB = 0x18, 0x19, 0x1A, 0x1B          # bank 0: the end points (inputs)
DIFF, AX, AY, J0, OFF, T, T2 = 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17
ERR, CNT, DX, DY, S, T1 = 0x68, 0x69, 0x6A, 0x6B, 0x6C, 0x6D
LIMR, ORIG = 0x40, 0x48                          # bank 1 runs for the last band's mask

ORIENT = {"xd": (True, 1), "xu": (True, -1), "yr": (False, 1), "yl": (False, -1)}


def _or0(a, reg, imm): a._reg_imm(0x0E, reg, imm)   # OR reg(bank 0), imm8
def _or1(a, reg, imm): a._reg_imm(0x06, reg, imm)   # OR reg(bank 1), imm8


class Grid:
    """Orientation o's two grids as units: chains of cells (each ending in a JMP) and stubs."""

    def __init__(self, o):
        self.o = o
        self.xmaj, self.d = ORIENT[o]
        xmaj, d = self.xmaj, self.d
        self.adv = (lambda j, k: (j + 1, k)) if xmaj else (lambda j, k: (j, k + 1))
        self.stp = (lambda j, k: (j, k + d)) if xmaj else (lambda j, k: (j + d, k))
        self.succ = {"G": self.adv, "H": lambda j, k: self.stp(*self.adv(j, k))}
        self.stubs = set()
        cells = [(j, k) for j in range(8) for k in range(8)]
        self.chains = []
        for g in "GH":
            done = set()
            preds = {self.succ[g](*c) for c in cells}
            for c in [c for c in cells if c not in preds] + cells:
                chain = []
                while c not in done and self.inside(*c):
                    done.add(c); chain.append(c); c = self.succ[g](*c)
                if chain: self.chains.append((g, chain))
        scratch = __import__("asm").Asm(0)
        for g, chain in self.chains: self.emit_chain(scratch, g, chain)

    inside = staticmethod(lambda j, k: 0 <= j < 8 and 0 <= k < 8)

    def lab(self, g, j, k):
        return f"{self.o}{g}_{j}_{k}" if self.inside(j, k) else f"{self.o}{g}s_{j}_{k}"

    def target(self, g, jk):
        if not self.inside(*jk): self.stubs.add((g, *jk))
        return self.lab(g, *jk)

    def emit_chain(self, a, g, chain):
        minor = AY if self.xmaj else AX
        for j, k in chain:
            a.label(self.lab(g, j, k))
            _or0(a, j, BIT[k])
            if g == "G": a.subrr(ERR, minor); a.jmp(self.target("H", self.stp(*self.adv(j, k))), cc="C")
            else: a.addrr(ERR, DIFF); a.jmp(self.target("G", self.adv(j, k)), cc="C")
        a.jmp(self.target(g, self.succ[g](*chain[-1])))

    def emit_stub(self, a, g, j, k):
        store = lambda: a.stm(0, 7, ireg=2, bank1=False)
        load = lambda: a.ldm(0, 7, ireg=0, bank1=False)
        a.label(self.lab(g, j, k))
        if self.xmaj:
            if j == 8:                                       # next block, or the end
                store(); a.sb(CNT, 1); a.jmp("lret", cc="NZ", neg=True)
                load(); j = 0
            if not 0 <= k < 8:                               # next band
                store(); a.sbw(2, 8); a.sbw(0, 8)
                v = 0xFF if k == 8 else 1
                a.sb(0x78, v); a.sb(0x7A, v)
                load(); k = 0 if k == 8 else 7
            a.jmp(self.lab(g, j, k))
        else:
            if k != 8:                                       # cannot happen (see the docstring)
                a.jmp("trap"); return
            a.sb(CNT, 1); a.jmp("yfin", cc="NZ", neg=True)
            store()
            shift = j if self.d > 0 else j - 7               # the new block's first column
            if shift - 8: a.sbw(0, 8 - shift); a.sbw(2, 8 - shift)
            a.sb(0x78, 0xFF); a.sb(0x7A, 0xFF)
            load(); a.jmp(self.lab(g, 0 if self.d > 0 else 7, 0))

    def units(self):
        """(key, size, emit) for every chain and stub."""
        out = []
        for g, chain in self.chains:
            out.append(((g, chain[0]), 9 * len(chain) + 3, lambda a, g=g, c=chain: self.emit_chain(a, g, c)))
        for st in sorted(self.stubs):
            sc = __import__("asm").Asm(0); self.emit_stub(sc, *st)
            out.append((st, sc._here(), lambda a, st=st: self.emit_stub(a, *st)))
        return out


def layout(org, end, pinned, floating):
    """Place units: pinned [(addr, size, emit)] at their addresses, floating [(size, emit)]
    first-fit in the gaps, biggest first. Returns the code as one Asm."""
    from asm import Asm
    taken = sorted((ad, ad + n, e) for ad, n, e in pinned)
    gaps, lo = [], org
    for a0, a1, _ in taken:
        assert a0 >= lo, hex(a0)
        gaps.append([lo, a0]); lo = a1
    gaps.append([lo, end])
    placed = list(taken)
    for n, e in sorted(floating, key=lambda u: -u[0]):
        g = next(g for g in gaps if g[1] - g[0] >= n)
        placed.append((g[0], g[0] + n, e)); g[0] += n
    a = Asm(org)
    for a0, a1, e in sorted(placed, key=lambda t: t[0]):
        while a._here() < a0: a.raw(0xFF)
        e(a)
        assert a._here() == a1, (hex(a0), a._here() - a0, a1 - a0)
    return a


def emit_common(a):
    a.label("lret"); a.rtn()
    a.label("trap"); a.jmp("trap")
    a.label("yfin")                                          # orig | walked & rows <= end
    a.ldm(LIMR, LIMR + 7, ireg=1)
    a.andm0(0, LIMR, 8)
    a.sbw(0, 8); a.ldm(ORIG, ORIG + 7, ireg=0)
    a.orm(ORIG, 0, 8)
    a.stm(ORIG, ORIG + 7, ireg=2)
    a.rtn()


def emit_setup(a, T_ROWS, T_LIM, T_XT, T_GPAGE, T_YLO, Y_HI):
    """The line routine's entry: (XA, YA) - (XB, YB) in bank 0. One path per quadrant of
    (dx, dy) and major axis, so the start point, the orientation and the tables are all
    fixed in the code. T_ROWS: page of y, y & 7, 8 (y & 7) (64 each). T_XT: per |dx|, the
    block count, 8 - j0 and 9 j0 (96 each). T_GPAGE: per y, the page of an x-major G row
    k0 (down, up). T_YLO: per y, the y-major entry's low byte (right, left); Y_HI its page."""
    a.label("line")
    a.movrr(DX, XB); a.subrr(DX, XA); a.jmp("l_xn", cc="C")
    a.movrr(DY, YB); a.subrr(DY, YA); a.jmp("l_pn", cc="C"); a.jmp("l_pp")
    a.label("l_xn")
    a.movrr(DY, YB); a.subrr(DY, YA); a.jmp("l_nn", cc="C"); a.jmp("l_np")
    for sx in (1, -1):
        for sy in (1, -1):
            q = ("p" if sx > 0 else "n") + ("p" if sy > 0 else "n")
            a.label("l_" + q)
            a.movrr0(AX, DX)
            if sx < 0: a.cmp(AX)
            a.movrr0(AY, DY)
            if sy < 0: a.cmp(AY)
            a.movrr(T1, AX); a.subrr(T1, AY); a.jmp("l_y" + q, cc="C")
            # x-major, left to right
            xs, ys = (XA, YA) if sx > 0 else (XB, YB)
            down = sx == sy
            a.movrr0(DIFF, T1)
            a.movrr(ERR, AX); a.clc(); a.rod(ERR)
            a.ldw(1, T_XT); a.ld_ro(CNT, AX, ireg=1)
            a.adw(1, 96); a.ld_ro(T1, AX, ireg=1)                       # 8 - j0
            a.addrr(T1, xs); a.movrr0(0x38, T1); a.sb(T1, 1); a.movrr0(0x3A, T1)
            a.adw(1, 96); a.ld_ro(T1, AX, ireg=1); a.movrr0(T, T1)    # entry lo: 9 j0
            a.ldw(1, T_ROWS); a.ld_ro(0x78, ys, ireg=1); a.ld_ro(0x7A, ys, ireg=1)
            a.ldm(0, 7, ireg=0, bank1=False)
            a.ldw(1, T_GPAGE[0 if down else 1]); a.ld_ro(T1, ys, ireg=1)  # entry hi: row k0's page
            a.ijmp(T, T1)
            # y-major, top to bottom
            a.label("l_y" + q)
            xs, ys = (XA, YA) if sy > 0 else (XB, YB)
            right = sx == sy
            a.cmp(T1); a.movrr0(DIFF, T1)
            a.movrr(ERR, AY); a.clc(); a.rod(ERR)
            a.movrr(T1, ys); a.addrr(T1, AY); a.movrr0(T2, T1)         # the end row
            a.ldw(1, T_ROWS); a.ld_ro(CNT, T2, ireg=1); a.ld_ro(0x78, ys, ireg=1); a.ld_ro(0x7A, ys, ireg=1)
            a.movrr0(T, 0x78); a.subrr(CNT, T); a.sb(CNT, 0xFF)        # bands
            a.movrr(T1, xs); a.sb(T1, 0xF8 if right else 0xFF)         # col + 8, or col - 7 + 8
            a.movrr0(0x38, T1); a.sb(T1, 1); a.movrr0(0x3A, T1)
            a.ldm(0, 7, ireg=0, bank1=False)
            a.adw(1, 128); a.ld_ro(DY, T2, ireg=1)                     # 8 (end & 7)
            yo = 0 if right else 1
            a.ldw(1, T_YLO[yo]); a.ld_ro(T1, ys, ireg=1); a.movrr0(T, T1)   # entry: chain + 9 k0
            a.ld(T1, Y_HI[yo])
            a.ldw(1, T_LIM); a.movrr0(0x39, DY)
            a.ijmp(T, T1)


XPAGES = {"xd": 0x1900, "xu": 0x2100}             # x-major G row k at page + k
YCHAIN = {"yr": 0x2900, "yl": 0x2950}             # the y-major entry chains (G column 0 / 7)


def build(org, end, tabs):
    """All the line code, laid out in [org, end)."""
    from asm import Asm
    T_ROWS, T_LIM, T_XT, T_GPAGE, T_YLO = tabs
    pinned, floating = [], []
    setup = Asm(0); emit_setup(setup, T_ROWS, T_LIM, T_XT, T_GPAGE, T_YLO, (YCHAIN["yr"] >> 8, YCHAIN["yl"] >> 8))
    emit_common(setup)
    def setup_emit(a):
        emit_setup(a, T_ROWS, T_LIM, T_XT, T_GPAGE, T_YLO, (YCHAIN["yr"] >> 8, YCHAIN["yl"] >> 8)); emit_common(a)
    floating.append((setup._here(), setup_emit))
    for o in ORIENT:
        gr = Grid(o)
        for key, n, e in gr.units():
            chain = len(key) == 2 and key[0] == "G"
            if chain and gr.xmaj and key[1][0] == 0:
                pinned.append((XPAGES[o] + 256 * key[1][1], n, e))
            elif chain and not gr.xmaj and key[1] == (0 if gr.d > 0 else 7, 0):
                pinned.append((YCHAIN[o], n, e))
            else:
                floating.append((n, e))
    a = layout(org, end, pinned, floating)
    return a, a.assemble()


def tables(labels):
    """XT: per |dx| (96 each): blocks = |dx| // 8 + 1, 8 - j0, 9 j0. GPAGE: per y, the page of
    G row y & 7 (xd, then xu). YLO: per y, the entry's low byte (yr, then yl). LIM: rows <= r."""
    j0 = lambda x: (-x - 1) % 8
    xt = bytes(x // 8 + 1 for x in range(96)) + bytes(8 - j0(x) for x in range(96)) + bytes(9 * j0(x) for x in range(96))
    for o in ("xd", "xu"):
        for k in range(8): assert labels[f"{o}G_0_{k}"] == XPAGES[o] + 256 * k
        for j in range(8): assert labels[f"{o}G_{j}_0"] & 0xFF == 9 * j
    gpage = bytes((XPAGES[o] >> 8) + (y & 7) for o in ("xd", "xu") for y in range(64))
    for o, j in (("yr", 0), ("yl", 7)):
        for k in range(8): assert labels[f"{o}G_{j}_{k}"] == YCHAIN[o] + 9 * k
    ylo = bytes((YCHAIN[o] + 9 * (y & 7)) & 0xFF for o in ("yr", "yl") for y in range(64))
    lim = bytes(sum(BIT[:r + 1]) for r in range(8) for _ in range(8))
    return xt, gpage, ylo, lim
