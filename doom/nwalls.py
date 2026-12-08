#!/usr/bin/env python3
"""Native walls for 16 view directions: a per-column ray cast in the log domain (rcast.py's design),
with the deep recessed panels (recess.py) as pre-built columns. Writes native.CV (per column: the
column type's page, the height) for the existing column render.

Per frame: 4 small tables of log2(a + 256 n), a = the position's fraction to the first grid line
either way (LOG, 72 calls). Per column (code specialised per quarter turn q = k >> 2): one 10-byte
record from ROM (k & 3, column): log2(1/|dX|), log2|dY/dX| and the same for y, the two angle bands
and the signs. The DDA compares log distances (biased by $8000 so the compare is unsigned) and adds
nothing but table entries. At the hit: height = EXP(LKH - L), the along offset = EXP(log a_n + LS),
the texel from its low byte, the type from the band's texel map (two maps, by column parity, for
the checkered inner side wall).

spec() is the exact integer model; test() checks the CV bytes the native code writes against it.
"""
import math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import native as N
from asm import Asm, CMD
from mac import *
import zfix as M, rcast as RCS, recess as RC, zones as Z

W = M.W
NEG = -16384                                        # log 0
BIAS = 0x8000
LKH = RCS.LKH
LAP = {("x", 1): 0x5600, ("x", -1): 0x5630, ("y", 1): 0x5660, ("y", -1): 0x5690}   # 18 entries x 2
NLA = 18
FRAME, PLATE, SIDE, RECESS, EDGE = range(5)
TYPES = RCS.TYPES
KEYS = [FRAME, PLATE, (SIDE, 0), (SIDE, 1), RECESS, EDGE]   # the inner side wall twice, by column parity
# test ROM layout: 8 aligned pages (6 type pages, 2 texel maps), then columns and records anywhere free
PAGE0 = 0x86
PAGES = {key: PAGE0 + i for i, key in enumerate(KEYS)}
TMAP = (PAGE0 + 6) << 8                             # TMAP + $100 p: band * 32 + texel -> page, for x & 1 = p ^ 1
FREE = [[0x8E00, 0x9FD0], [0xA0A0, 0xB120], [0xB140, 0xBA00], [0xBE00, 0xC000], [0x8100, 0x8400]]
RBASE = 0x8100                                      # record addresses per k & 3 (lo x 4, hi x 4)


def page_of(ty, par): return PAGES[(SIDE, par)] if ty == SIDE else PAGES[ty]


def records():
    """Per kc: 95 x [LDA, LDB, LSA, LSB (signed 16-bit, lo first), BA, BB (band | sign << 7)]."""
    out = []
    for kc in range(4):
        b = bytearray()
        for ldx, ldy, lsx, lsy, bx, by, sx, sy in RCS.log_tables(kc):
            for v in (ldx, ldy, lsx, lsy): b += bytes([v & 0xFF, (v >> 8) & 0xFF])
            b += bytes([bx | (0x80 if sx < 0 else 0), by | (0x80 if sy < 0 else 0)])
        out.append(bytes(b))
    return out


TMAPS = [[page_of(RCS.TYPEMAP[band][t], par) for band in range(len(RCS.TYPEMAP)) for t in range(32)] for par in (0, 1)]


def texel_rows(h):
    return [math.floor(M.HOR + 0.5 + (t - 16) * h / 32 + 0.5) for t in range(33)]


CEIL_BLACK = True                                  # (the ceiling: black, lights drawn over it)


def type_column(levels, h, par):
    """8 LCD bytes (1 = black): the wall at height h, ceiling lines above, black below (for the floor)."""
    rows = texel_rows(h); px = [0] * 64
    for y in range(64):
        if y < rows[0]: px[y] = 1 if CEIL_BLACK else M.ceil_pixel(y)
        elif y >= rows[32]: px[y] = 1                                 # (black: the floor carves its white out of it)
        else:
            lev = levels[max(t for t in range(32) if rows[t] <= y)]
            px[y] = 1 if lev >= 16 else 0 if lev <= 0 else (y + par) & 1
    return [sum(M.lcd_bits(1 << r) for r in range(8) if px[8 * b + r]) for b in range(8)]


def alloc(free, n):
    for f in free:
        if f[0] + n <= f[1]: a = f[0]; f[0] += n; return a
    raise AssertionError("ROM full")


COLBYTES = 8                                                          # bytes stored per column image (game: 7, band 7 is the panel)


def data_blobs():
    free = [list(f) for f in FREE]; blobs = []
    alloc(free[4:], 8)                                                # (RBASE)
    seen = {}                                                          # (identical columns stored once)
    for key, pg in PAGES.items():
        ty, par = key if isinstance(key, tuple) else (key, 0)
        page = bytearray([0xFF] * (128 + M.NH))
        for i in range(M.NH):
            col = bytes(type_column(TYPES[ty], M.hrep(i), par))[:COLBYTES]
            if col not in seen:
                seen[col] = alloc(free, COLBYTES); blobs.append((seen[col], col))
            adr = seen[col]
            page[i], page[128 + i] = adr & 0xFF, adr >> 8
        blobs.append((pg << 8, bytes(page)))
    base = []
    for r in records():
        adr = alloc(free, len(r)); blobs.append((adr, r)); base.append(adr)
    blobs.append((RBASE, bytes(b & 0xFF for b in base) + bytes(b >> 8 for b in base)))
    blobs += [(TMAP, bytes(TMAPS[1])), (TMAP + 0x100, bytes(TMAPS[0]))]
    zm = bytearray([0xFF] * 144)
    for i, (x0, y0, x1, y1) in enumerate(Z.ZONES):
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1): zm[y * 16 + x] = i
    blobs.append((N.ZMAP, bytes(zm)))
    FREE[:] = free                                                    # (what is left, for callers that add more)
    return blobs, zm


# ---------------------------------------------------------------- exact model
def lgi(v): return NEG if v <= 0 else M.ilog(v)


def spec(px, py, k):
    """-> [(page, height)] per column, as the native code writes CV."""
    fx, fy = px & 255, py & 255
    LA = {("x", 1): [lgi(256 - fx + 256 * n) for n in range(NLA)], ("x", -1): [lgi(fx + 256 * n) for n in range(NLA)],
          ("y", 1): [lgi(256 - fy + 256 * n) for n in range(NLA)], ("y", -1): [lgi(fy + 256 * n) for n in range(NLA)]}
    LA = {key: [(v + BIAS) & 0xFFFF for v in vals] for key, vals in LA.items()}
    T = RCS.log_tables(k); out = []
    for x in range(W):
        ldx, ldy, lsx, lsy, bx, by, sx, sy = T[x]
        cell = (py >> 8) * 16 + (px >> 8); n = m = 0
        while True:
            Lx, Ly = (LA["x", sx][n] + ldx) & 0xFFFF, (LA["y", sy][m] + ldy) & 0xFFFF
            if Lx < Ly:
                cell = (cell + sx) & 0xFF
                if ZM[cell] == 0xFF: L, la, ls, sb, p, band = Lx, LA["x", sx][n], lsx, sy, py, bx; break
                n += 1
            else:
                cell = (cell + 16 * sy) & 0xFF
                if ZM[cell] == 0xFF: L, la, ls, sb, p, band = Ly, LA["y", sy][m], lsy, sx, px, by; break
                m += 1
        e = (LKH + BIAS - L) & 0xFFFF; e -= 0x10000 if e & 0x8000 else 0
        h = M.iexp(e); h = 255 if h >= 256 else h
        a = (la - BIAS + ls) & 0xFFFF; a -= 0x10000 if a & 0x8000 else 0
        al = ((p & 0xFF) + (M.iexp(a) if sb > 0 else -M.iexp(a))) & 0xFF
        u = al >> 3
        t = u if sb > 0 else u ^ 31
        out.append((TMAPS[x & 1][band * 32 + t], h))
    return out


ZM = None

# ---------------------------------------------------------------- native code
# bank 0: LDX $0C, LDY $0E, LSX $20, LSY $22, BX $24, BY $25 (band | sign), dcx $17, dcy $18, cell0 $19,
#         Ly $1C, temp $34. bank 1: Lx $4C, Ly $4E, la $60, cell $66, ptx $67, pty $68, x count $6E,
#         hit band $50, along sign $51, p $52, height $44.
LDX, LDY, LSX, LSY, BX, BY = 0x0C, 0x0E, 0x20, 0x22, 0x24, 0x25
DCX, DCY, CELL0, LY0, TMP = 0x17, 0x18, 0x19, 0x1C, 0x34
LX1, LY1, LA1, CELL, PTX, PTY, XC = 0x4C, 0x4E, 0x60, 0x66, 0x67, 0x68, 0x6E
HB, HS, HP, HH = 0x50, 0x51, 0x52, 0x44


def emit_cast(a):
    """CAST: PX, PY (bank 0), K (bank 1 $75: 0..15) -> CV."""
    a.label("CAST")
    a.movrr(0x57, N.PY + 1)
    for _ in range(4): a.clc(); a.rou(0x57)
    a.addrr(0x57, N.PX + 1); a.movrr0(CELL0, 0x57)
    for (ax, sg), base in LAP.items():                                  # the log distance tables
        f = N.PX if ax == "x" else N.PY
        if sg > 0:
            s = L("v1"); neg8(a, 0x08, f); a.ld0(0x09, 0); test8(a, f); a.jmp(s, cc="NZ"); a.ld0(0x09, 1); a.label(s)
        else:
            mov8(a, 0x08, f); a.ld0(0x09, 0)
        a.ldw(2, base - 1); a.ld(0x6F, NLA)
        lp, z, st = L("la"), L("lz"), L("ls")
        a.label(lp)
        test8(a, 0x08); a.jmp(z + "n", cc="NZ"); test8(a, 0x09); a.jmp(z + "n", cc="NZ")
        a.ld(0x56, NEG & 0xFF); a.st_inc(0x56, 2); a.ld(0x56, (NEG >> 8) & 0xFF); a.jmp(st)
        a.label(z + "n")
        mov8(a, 0x00, 0x08); mov8(a, 0x01, 0x09); a.cal("LOG")
        a.movrr(0x56, 0x02); a.st_inc(0x56, 2); a.movrr(0x56, 0x03)
        a.label(st)
        a.xr(0x56, 0x80); a.st_inc(0x56, 2)
        a.movrr(0x57, 0x09); a.sb(0x57, 0xFF); a.movrr0(0x09, 0x57)
        a.sb(0x6F, 1); a.jmp(lp, cc="NZ")
    # records for k & 3; the loop for k >> 2
    a.movrr0(0x1F, 0x75); a.movrr(0x57, 0x1F); a.an(0x57, 3); a.movrr0(TMP, 0x57)
    a.ldw(0, RBASE); a.ld_ro(0x58, TMP); a.ldw(0, RBASE + 4); a.ld_ro(0x59, TMP)
    a.movrr0(0x39, 0x58); a.movrr0(0x1F, 0x59); a.movrr(0x79, 0x1F)
    a.ldw(2, N.CV); a.ld(XC, W)
    for q in range(3):
        a.movrr0(0x1F, 0x75); a.movrr(0x57, 0x1F); a.an(0x57, 0x0C); a.xr(0x57, 4 * q); a.an(0x57, 0xFF)
        a.jmp(f"CQ{q}", cc="NZ", neg=True)
    for q in (3, 0, 1, 2): emit_columns(a, q)
    emit_dda(a)


def emit_columns(a, q):
    """Quarter turn q: X takes the record's A fields (q even) or B fields (q odd); signs as the turn says."""
    a.label(f"CQ{q}")
    a.ldm(LDX, LDX + 3, ireg=1, bank1=False); a.ldm(LSX, LSX + 5, ireg=1, bank1=False)
    if q & 1:
        for p in (LDX, LSX):
            for i in range(4): a.movrr(0x40 + i, p + i)
            for i in range(4): a.movrr0(p + i, 0x40 + (i ^ 2))
        a.movrr(0x40, BX); a.movrr(0x41, BY); a.movrr0(BX, 0x41); a.movrr0(BY, 0x40)
    for r, neg in ((BX, q in (1, 2)), (BY, q in (2, 3))):
        if neg: a.movrr(0x57, r); a.xr(0x57, 0x80); a.movrr0(r, 0x57)
    a.cal("DDA")
    a.sb(XC, 1); a.jmp(f"CQ{q}", cc="NZ")
    a.rtn()


def emit_dda(a):
    a.label("DDA")
    a.movrr(CELL, CELL0)
    for b, ax, ptr, dreg, step in ((BX, "x", PTX, DCX, 1), (BY, "y", PTY, DCY, 16)):
        ng, dn = L("sn"), L("sd")
        test8(a, b, 0x80); a.jmp(ng, cc="NZ")
        a.ld(ptr, LAP[ax, 1] & 0xFF); a.ld0(dreg, step); a.jmp(dn)
        a.label(ng); a.ld(ptr, LAP[ax, -1] & 0xFF); a.ld0(dreg, (256 - step) & 0xFF)
        a.label(dn)
    def lx():
        a.movrr0(0x38, PTX); a.ld(0x78, 0x56); a.ldm(LX1, LX1 + 1, ireg=0); a.addm(LX1, LDX, 2)
    def ly():
        a.movrr0(0x38, PTY); a.ld(0x78, 0x56); a.ldm(LY1, LY1 + 1, ireg=0); a.addm(LY1, LDY, 2)
        a.movrr0(LY0, LY1); a.movrr0(LY0 + 1, LY1 + 1)
    def wall(cell_step, hit):
        a.addrr(CELL, cell_step)
        a.movrr0(0x38, CELL); a.ld(0x78, N.ZMAP >> 8); a.ldm(0x57, 0x57, ireg=0)
        a.xr(0x57, 0xFF); a.an(0x57, 0xFF); a.jmp(hit, cc="NZ", neg=True)
    lx(); ly()
    a.label("dd")
    a.tsbm(LX1, LY0, 2); a.jmp("dx", cc="C")                          # Lx < Ly: an x line first
    wall(DCY, "hy"); a.sb(PTY, 0xFE); ly(); a.jmp("dd")
    a.label("dx")
    wall(DCX, "hx"); a.sb(PTX, 0xFE); lx(); a.jmp("dd")
    a.label("hx")
    a.movrr0(LY0, LX1); a.movrr0(LY0 + 1, LX1 + 1)
    a.movrr0(0x38, PTX); a.ld(0x78, 0x56); a.ldm(LA1, LA1 + 1, ireg=0)
    a.movrr(HB, BX); a.movrr(HS, BY); a.movrr(HP, N.PY); a.jmp("HIT")
    a.label("hy")
    a.movrr0(0x38, PTY); a.ld(0x78, 0x56); a.ldm(LA1, LA1 + 1, ireg=0)
    a.movrr(0x40, LSY); a.movrr(0x41, LSY + 1); a.movrr0(LSX, 0x40); a.movrr0(LSX + 1, 0x41)
    a.movrr(HB, BY); a.movrr(HS, BX); a.movrr(HP, N.PX)
    # HIT: L (bank 0 LY0), la (bank 1 LA1, biased), ls (LSX), band (HB & 7), along sign (HS bit 7), p (HP)
    a.label("HIT")
    a.addm(LA1, LSX, 2); a.xr(LA1 + 1, 0x80)
    a.movrr0(0x02, LA1); a.movrr0(0x03, LA1 + 1); a.cal("EXP")
    a.movrr0(TMP, 0x58)
    ng, dn = L("an"), L("ad")
    a.an(HS, 0x80); a.jmp(ng, cc="NZ")
    a.addrr(HP, TMP); a.jmp(dn)
    a.label(ng); a.subrr(HP, TMP)
    a.label(dn)
    for _ in range(3): a.clc(); a.rod(HP)
    a.an(HP, 0x1F)
    pz = L("tp"); a.an(HS, 0x80); a.jmp(pz, cc="NZ", neg=True); a.xr(HP, 0x1F)
    a.label(pz)
    a.an(HB, 7)
    for _ in range(5): a.clc(); a.rou(HB)
    a.movrr0(TMP, HP); a.addrr(HB, TMP); a.movrr0(0x38, HB)
    a.movrr0(TMP, XC); a.movrr(0x57, TMP); a.an(0x57, 1); a.sb(0x57, (-(TMAP >> 8)) & 0xFF); a.movrr0(TMP, 0x57); a.movrr(0x78, TMP)
    a.ldm(0x56, 0x56, ireg=0); a.st_inc(0x56, 2)                       # the type's page
    a.ld(HH, (LKH + BIAS) & 0xFF); a.ld(HH + 1, ((LKH + BIAS) >> 8) & 0xFF); a.subm(HH, LY0, 2)
    a.movrr0(0x02, HH); a.movrr0(0x03, HH + 1); a.cal("EXP")
    big = L("hb"); a.an(0x59, 0xFF); a.jmp(big, cc="NZ", neg=True); a.ld(0x58, 255)
    a.label(big); a.st_inc(0x58, 2)
    a.rtn()


def build_test(px, py, k, name="rom-walls16"):
    a = Asm(N.CODE)
    a.pst("IE", 0); a.pst("IF", 0x01); a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    ld16(a, N.PX, px); ld16(a, N.PY, py); a.ld(0x75, k)
    a.label("A"); a.cal("CAST"); a.label("B0")
    N.emit_render(a, False); N.emit_copy(a)
    a.label("B"); a.jmp("B")
    N.emit_log(a); N.emit_exp(a); emit_cast(a)
    code = a.assemble(); assert N.CODE + len(code) <= 0x3400, len(code)
    ct = bytearray()
    P = M.planes()
    for kk in range(256): ct += bytes(P[b][kk] if (kk < 2 * M.NH + M.GREY_BELOW or kk == 255) else 0xFF for b in range(8))
    blobs = N.tables() + [(N.GREYT, bytes(M.GREYB)), (N.MFROMT, bytes(M.MASKFROM)), (N.COLTAB, bytes(ct)),
                          (N.GTAB, N.grey_table(ct, False)), (N.HIDX, bytes(M.hidx(h) for h in range(256)))]
    global ZM
    db, ZM = data_blobs()
    blobs += db + N.log_tables(a.labels) + N.exp_tables(a.labels) + [(N.CODE, code)]
    dst = N.make_rom(blobs, name)
    lab = dict(a.labels); lab["B"] = lab["B0"]
    return dst, lab, len(code)


def test(views):
    allok = True
    for px, py, k in views:
        dst, lab, n = build_test(px, py, k)
        cyc, ram = N.run(dst, lab, ram=(N.CV + 1, 2 * W))
        want = spec(px, py, k)
        got = [(ram[2 * x], ram[2 * x + 1]) for x in range(W)]
        bad = [x for x in range(W) if got[x] != want[x]]
        allok &= not bad
        print(f"view ({px / 256:.2f}, {py / 256:.2f}, {22.5 * k:5.1f} deg): {cyc} cycles, columns differing {len(bad)}"
              + (f" e.g. x={bad[0]} got {got[bad[0]]} want {want[bad[0]]}" if bad else ""))
    print("code", n, "bytes; all exact:", allok)
    return allok


if __name__ == "__main__":
    test([(549, 1096, k) for k in range(16)] + [(2176, 640, 3), (1251, 1914, 10)])
