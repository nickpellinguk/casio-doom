#!/usr/bin/env python3
"""Native (NM-320) zone renderer for the fx-7000G: walls from the zone lists, mirroring zfix.py
exactly. Data at the bottom of rom1, code at $1800, run from the idle-loop hook (as Frak)."""
import os, sys, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools")); sys.path.insert(0, os.path.join(HERE, "..", "frak"))
sys.path.insert(0, HERE)
from asm import Asm, CMD, DAT
from mac import *
import zfix as M

ROOT = os.path.join(HERE, "..")
CODE = 0x1800
LOGM, EXPM, SINT = 0x0000, 0x0100, 0x0200          # tables (one page each)
COLTAB = 0x0300                                   # 256 entries x 8 bytes: pre-built columns
GTAB = 0x8400                                      # grey columns, finished: GTAB + 128 (x & 3) + 8 h
HIDX = 0x0B00                                     # height -> entry
SCR = 0x7000 - 0x4000                            # (unused)


LJLO, LLZ = 0xBA00, 0xBC00                         # LOG: per high byte b, jump to (lz(b) + 1) shifts; 15 - lz(b)


def in_page(a, n):                                  # (after a jump) pad so the next n bytes share a page
    h = a._here()
    if (h & 0xFF) + n > 0x100: a.raw(*([0xFF] * (0x100 - (h & 0xFF))))


def emit_log(a, l8=None):
    """LOG: bank0 $00,$01 (unsigned 16-bit, 0 counts as 1) -> $02 frac, $03 int (8.8 log2).
    Normalising: shift left until the leading 1 falls out (lz + 1 shifts), by a jump to that shift's own
    ending (all in one page: the jump's high byte is a constant). LLZ[b] = 15 - lz(b); LJLO[b] = the ending.
    l8: a page for log8_table: a value under 256 is two lookups there (the int from LLZ), no shifting."""
    a.label("LOG")
    a.ld0(0x38, 0); a.ld(0x78, LLZ >> 8)
    a.movrr(0x59, 0x01); test8(a, 0x01); a.jmp("lg_hi", cc="NZ")
    a.movrr(0x59, 0x00); test8(a, 0x00); a.jmp("lg_lo", cc="NZ")
    a.ld0(0x02, 0); a.ld0(0x03, 0); a.rtn()                            # 0 -> log 1 = 0
    a.label("lg_lo")
    if l8 is not None:
        assert l8 & 0xFF == 0
        a.ld_ro(0x5A, 0x00); a.sb(0x5A, 8)                             # int = 7 - lz
        a.ld(0x78, l8 >> 8); a.ld_ro(0x5B, 0x00)                       # frac
        a.movrr0(0x02, 0x5B); a.movrr0(0x03, 0x5A); a.rtn()
    else:
        a.ld(0x58, 0); a.ld_ro(0x5A, 0x00); a.sb(0x5A, 8)              # int = 7 - lz
        a.ld(0x78, LJLO >> 8); a.ld_ro(0x5B, 0x00); a.jmp("lg_go")
    a.label("lg_hi")
    a.movrr(0x58, 0x00); a.ld_ro(0x5A, 0x01)                           # int = 15 - lz
    a.ld(0x78, LJLO >> 8); a.ld_ro(0x5B, 0x01)
    a.label("lg_go")
    a.movrr0(0x1E, 0x5B); pg = len(a.buf); a.ld(0x5C, 0); a.ijmp(0x1E, 0x5C)
    t = Asm(0); _log_ends(t); t.assemble(); in_page(a, t.labels["lg_s7"] + 1)       # (only the entries need the page)
    a.label("lg_run"); a.buf[pg + 2] = a.labels["lg_run"] >> 8              # (the endings' page)
    _log_ends(a)


def _log_ends(a):
    """LOG's 8 endings, lg_s{8 - n} for n = lz + 1 shifts of $59:$58: each its own straight sequence
    (a nibble shift for 4 bits, BIU/ROU pairs for the rest, n = 8 just the low byte), then the
    mantissa's top byte -> LOGM -> $02."""
    for n in range(8, 0, -1):
        a.label(f"lg_s{8 - n}")
        if n == 8: a.movrr0(0x38, 0x58)
        else:
            k = n
            if k >= 4: a.dium(0x58, 0x59); k -= 4
            for _ in range(k): a.biu(0x58); a.rou(0x59)
            a.movrr0(0x38, 0x59)
        a.ld(0x78, LOGM >> 8); a.ldm(0x02, 0x02, ireg=0, bank1=False); a.movrr0(0x03, 0x5A); a.rtn()


def log8_table(l8):
    """LOG's fractions for 1..255 (8 - lz shifts of b's top byte → LOGM, as its endings)."""
    return (l8, bytes(M.LOGM[(b << (8 - b.bit_length() + 1)) & 0xFF] if b else 0 for b in range(256)))


def log_tables(labels):
    lz = [7 - b.bit_length() + 1 if b else 0 for b in range(256)]
    adr = [labels[f"lg_s{7 - lz[b]}"] for b in range(256)]
    assert len({x >> 8 for x in adr}) == 1
    return [(LJLO, bytes(x & 0xFF for x in adr)), (LLZ, bytes((15 - lz[b]) & 0xFF for b in range(256)))]


EJLO = 0xBD00                                       # EXP: per integer part i (0..15), its ending's address (low byte; one page)


def _exp_ends(a):
    """EXP's 16 endings, one per integer part i: M = $59:$58 = 256 + m shifted by i - 8, each its own
    straight sequence: a nibble shift (14 cycles) for 4 of the bits, then single-bit steps (8 a bit)."""
    for i in range(16):
        a.label(f"ex_i{i}")
        if i == 0: a.ld(0x58, 1); a.byu(0x59)                            # M >> 8 = 1 (byu: 0 in 4 cycles)
        elif i == 1: a.biu(0x58); a.rou(0x59); a.movrr0(0x00, 0x59); a.movrr(0x58, 0x00); a.ld(0x59, 0)   # right 7: left 1, the high byte down
        elif i < 8:                                                      # right n (the high byte ends 0)
            n = 8 - i
            if n >= 4: a.didm(0x59, 0x58); n -= 4
            for _ in range(n): a.rod(0x59); a.rod(0x58)                  # (a stale carry only reaches $59)
            a.byu(0x59)
        elif i > 8:                                                      # left n
            n = i - 8
            if n >= 4: a.dium(0x58, 0x59); n -= 4
            for _ in range(n): a.biu(0x58); a.rou(0x59)
        a.movrr0(0x00, 0x58); a.movrr0(0x01, 0x59); a.rtn()


def emit_exp_ends(a):
    """EXP's endings and exits, for a page start (ngame puts them first in the main code: no padding)."""
    a.label("ex_run"); _exp_ends(a)
    a.label("ex_zj"); a.jmp("ex_z"); a.label("ex_bj"); a.jmp("ex_big")   # (full: the saturated ones' entries, in the page)
    a.label("ex_z"); a.ld(0x58, 0); a.ld(0x59, 0); a.jmp("ex_o")      # (all paths: result in $58,$59 too)
    a.label("ex_big"); a.ld(0x58, 0xFF); a.ld(0x59, 0xFF)
    a.label("ex_o"); a.movrr0(0x00, 0x58); a.movrr0(0x01, 0x59); a.rtn()


def emit_exp(a, ends=True, full=False):
    """EXP: bank0 $02 frac, $03 int (signed) -> $00,$01 = 2^(L/256) (0 if L < 0, $FFFF if >= 16.0).
    256 + EXPM[frac] shifted by int - 8: a jump (by a table, one page) to that shift's own ending.
    ends=False: emit_exp_ends was emitted already. full: no range tests: the int byte (the exponent, all 256 values)
    picks the ending by the table alone, 16..127 the saturated one, 128..255 (negative) the zero one."""
    a.label("EXP")
    if full: a.label("ex_full")                                      # (the jump table covers every int byte)
    else:
        test8(a, 0x03, 0x80); a.jmp("ex_z", cc="NZ")
        a.movrr(0x57, 0x03); a.sb(0x57, 16); a.jmp("ex_big", cc="C", neg=True)
    a.ldw(0, EXPM); a.ld_ro(0x58, 0x02); a.ld(0x59, 1)
    a.ldw(0, EJLO); a.ld_ro(0x5B, 0x03)
    a.movrr0(0x1E, 0x5B); pg = len(a.buf); a.ld(0x5C, 0); a.ijmp(0x1E, 0x5C)
    if ends:
        t = Asm(0); emit_exp_ends(t); t.assemble(); in_page(a, (t.labels["ex_bj"] if full else t.labels["ex_i15"]) + 1)
        emit_exp_ends(a)
    a.buf[pg + 2] = a.labels["ex_run"] >> 8


def exp_tables(labels):
    adr = [labels[f"ex_i{i}"] for i in range(16)]
    if "ex_full" in labels: adr += [labels["ex_bj"]] * 112 + [labels["ex_zj"]] * 128
    assert len({x >> 8 for x in adr}) == 1
    return [(EJLO, bytes(x & 0xFF for x in adr))]


def tables():
    return [(LOGM, bytes(M.LOGM)), (EXPM, bytes(v - 256 for v in M.EXPM)),
            (SINT, bytes(v & 0xFF for v in M.SIN64))]


from extrom import KEEP, WIPE, rom_offset, wipe, place


def make_rom(blobs, name, hook=CODE):
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    wipe(rom1); place(rom1, blobs)
    rom1[0x7138:0x713B] = bytes([0x70, hook >> 8, hook & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst


def run(dst, labels, ram=None, script="wait 2500\npress AC\nwait 3000\n", shot=None):
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}")
    if ram: env["BENCH_RAM"] = f"{ram[0]:04X},{ram[1]:X}"
    if shot: script += f"scale 1\nshot {shot}\n"
    sc = os.path.join("/tmp/claude-0", "nat.txt"); open(sc, "w").write(script)
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True, env=env).stderr
    cyc = next((int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH ")), None)
    data = next(([int(t, 16) for t in l.split()[1:]] for l in out.splitlines() if l.startswith("RAM")), None)
    return cyc, data


def test_logexp():
    import random
    rng = random.Random(5)
    xs = [0, 1, 2, 3, 255, 256, 257, 1000, 65535] + [rng.randrange(65536) for _ in range(40)] + [rng.randrange(300) for _ in range(20)]
    Ls = [-5, 0, 255, 256, 2047, 2048, 2200, 4095, 4096, 3000] + [rng.randrange(-300, 4200) for _ in range(40)]
    IN = 0x0A00
    a = Asm(CODE); a.pst("IE", 0)
    a.label("A")
    a.ldw(1, IN); a.ldw(2, 0x5000 - 1); a.ld(0x6F, len(xs))
    a.label("t1"); a.ldm(0x00, 0x01, ireg=1, bank1=False); a.cal("LOG")
    a.movrr(0x56, 0x02); a.st_inc(0x56, 2); a.movrr(0x56, 0x03); a.st_inc(0x56, 2)
    a.sb(0x6F, 1); a.jmp("t1", cc="NZ")
    a.ld(0x6F, len(Ls))
    a.label("t2"); a.ldm(0x02, 0x03, ireg=1, bank1=False); a.cal("EXP")
    a.movrr(0x56, 0x00); a.st_inc(0x56, 2); a.movrr(0x56, 0x01); a.st_inc(0x56, 2)
    a.sb(0x6F, 1); a.jmp("t2", cc="NZ")
    a.label("B"); a.jmp("B")
    emit_log(a); emit_exp(a)
    code = a.assemble()
    inp = bytes(b for v in xs for b in (v & 0xFF, v >> 8)) + bytes(b for v in Ls for b in (v & 0xFF, (v >> 8) & 0xFF))
    dst = make_rom(tables() + log_tables(a.labels) + exp_tables(a.labels) + [(CODE, code), (IN, inp)], "rom-zt")
    cyc, d = run(dst, a.labels, ram=(0x5000, 2 * (len(xs) + len(Ls))))
    bad = 0
    for i, v in enumerate(xs):
        got = d[2 * i] | d[2 * i + 1] << 8
        if got != M.ilog(v): bad += 1; print("LOG", v, got, M.ilog(v))
    o = 2 * len(xs)
    for i, L in enumerate(Ls):
        got = d[o + 2 * i] | d[o + 2 * i + 1] << 8
        if got != M.iexp(L): bad += 1; print("EXP", L, got, M.iexp(L))
    print(f"LOG/EXP: {len(xs) + len(Ls) - bad}/{len(xs) + len(Ls)} exact; {cyc / (len(xs) + len(Ls)):.0f} cycles each on average")




# ================================================================== milestone 1: the frame
import zones as Z
BM = 0x48                                          # bitmap pages $48..$4F (as Frak)
TABS = 0x5000                                      # CX $5000, CY $5040, ZX $5080, ZY $50C0 (3 bytes each)
CV = 0x5100                                        # per column x: [2x+1] kind+1 (0 = uncovered), [2x+2] height
GREYT = 0x0CA0
WBA, WBK = 0x5400, 0x8000                      # wall bottom per column (RAM); per table entry (ROM)
MFROMT = 0x17F0                                # rows r..7 of a byte (LCD order)
PATM = ~M.lcd_bits((1 << 3) | (1 << 7)) & 0xFF  # ceiling lines: rows 3, 7 of each band white
ZMAP, ZPTR, FACES, LISTS = 0x0C00, 0x0CC0, 0x0D00, 0x8A00   # list entries: face record address, bit 15 = straddles
POSES = 0x8C20                                     # demo script: 6 bytes a frame (px, py, ang, view)
CCACHE = 0x5600                                    # corner cache: 16 bytes per corner id [stamp, c z lz mz, X h]
HIT0, HIT1 = 0x72, 0x73
# Wall strips: each has a ROM page with the address of its column at height index k (lo at k, hi at
# k + 128); a column record holds its strip's page. Seam and plain columns are the old COLTAB entries.
SPAGE = {M.SEAM: 0x9C, M.EDGE: 0x88, M.PLAIN: 0x9D, M.REV: 0x89}
SCHUNKS = [(0x0F40, 0x1100), (0x1760, 0x17F0), (0x8650, 0x8800), (0x9E00, 0x9FD0), (0x810C, 0x8200), (0x8D00, 0x8E00)]
STRIPS = 0x3980                                  # the strip-change routine (after the floor block)
RV = 0x5520                                      # the face's k3 and its strips r2, r3, r4
BL = 0x5510                                      # the face's strip list: (page, next change column) pairs
CK, DIRF = 0x6C, 0x6E                            # bank 1: current strip page (+ next column at CK + 1); Xa > Xb
NC = 0x2E                                        # bank 0: next change column
SPRA = 0x31C0                                      # the floor's piece routines (main code: $1800 up to here)
FLOOR = 0x3400                                     # floor block (main code: $1800 up to here)
GREYWT = 0x8108                                    # far floor grey pattern, x & 3 (rows 32..38, LCD bits)
WMAX = 0x7B                                        # bank 1: the lowest wall bottom of the frame (for the floor)
VIEWS = 16                                         # view directions, 22.5 degrees apart
AK = [256 * k // VIEWS for k in range(VIEWS)]     # view -> angle byte

# bank-0 registers. Each corner endpoint's values are laid out so a cache hit is two LDMs:
# [c z Lz mz] in one 8-register block, [X h] in another. Avoid $1C-$1E (scratch), $38-$3A (index),
# $3B-$3E and $3F (the stack pointer's low byte).
T1, T2, T3, KP = 0x04, 0x06, 0x14, 0x16
C0, Z0, LZ0, MZ0, XA, H0 = 0x08, 0x0A, 0x0C, 0x0E, 0x10, 0x12
C1, Z1, LZ1, MZ1, XB, H1 = 0x20, 0x22, 0x24, 0x26, 0x18, 0x1A
XR = 0x1F                                          # column / x loop
S0, S1 = 0x28, 0x2A
STEP, HC = S0, S1                                  # (the side values are dead by then)
XLO, XHI, SC, CLIPA = 0x2C, 0x2D, 0x2E, 0x2F
BAND = 0x2E
PX, PY, ANG, R0, R1, F0, F1 = 0x30, 0x32, 0x34, 0x35, 0x36, 0x37, 0x3B
EP0 = (C0, Z0, LZ0, MZ0, XA, H0); EP1 = (C1, Z1, LZ1, MZ1, XB, H1)
# bank-1
FA, FB, KIND = 0x53, 0x54, 0x55
MOD0, MOD1 = 0x70, 0x71
KVIEW = 0x75
CNT, MPL, CM = 0x74, 0x76, 0x77                    # face cull mask: bits left in CM, next RAM byte, current byte
CBLO, CBHI, MSK = 0x8E00, 0x8F00, 0x54F0           # per-cell mask block address (lo, hi pages); RAM copy of the mask
CULLR = [(0xAA40, 0xB100), (0xB140, 0xB97C), (0x8F90, 0x9C00)]   # mask blocks (5 VIEWS bytes each), in order


def cull_slots(n):
    """The first n mask block addresses, and where the last region's use ends."""
    m, out = 5 * VIEWS, []
    for lo, hi in CULLR:
        for a_ in range(lo, hi - m + 1, m):
            if len(out) < n: out.append(a_); end = a_ + m
    assert len(out) == n
    return out, end
LCNT, LPLO, LPHI, REM, FIDX, FRAMES, PPLO, PPHI = 0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67


def neg16(a, r):
    s = 0x40 | (r & 7); a.ld(s, 0); a.ld(s + 1, 0); a.subm(s, r, 2); a.movrr0(r, s); a.movrr0(r + 1, s + 1)


def isneg(a, r): test8(a, r + 1, 0x80)          # Z clear if negative


def logabs(a, src, flag):
    """$02,$03 = log|src|; bank-1 flag = 1 if src < 0."""
    a.ld(flag, 0); mov16(a, 0x00, src)
    p = L("la"); isneg(a, 0x00); a.jmp(p, cc="NZ", neg=True); a.ld(flag, 1); neg16(a, 0x00)
    a.label(p); a.cal("LOG")


def logpos(a, src): mov16(a, 0x00, src); a.cal("LOG")


def expsgn(a, flag, dst):
    """dst = +-EXP($02,$03) by the bank-1 flag."""
    a.cal("EXP"); p = L("es")
    a.an(flag, 0xFF); a.jmp(p, cc="NZ", neg=True); neg16(a, 0x00)
    a.label(p); mov16(a, dst, 0x00)


def shr4s(a, r):                                   # dst bank-0 16-bit <- arithmetic >> 4 (via bank 1)
    a.movrr(0x58, r); a.movrr(0x59, r + 1); a.movrr(0x5B, r + 1); a.an(0x5B, 0x80)
    a.didm(0x59, 0x58); p = L("s4")
    a.an(0x5B, 0xFF); a.jmp(p, cc="NZ", neg=True); a._reg_imm(0x06, 0x59, 0xF0)   # sign fill (OR)
    a.label(p)
    a.movrr0(r, 0x58); a.movrr0(r + 1, 0x59)


def emit_corner(a):
    """CORNER: bank-1 $5C = 3*ex, $5D = 3*ey -> c in T1 ($06), z in T3 ($26) (1/1024 cell)."""
    a.label("CORNER")
    for base_x, base_y, dst in ((TABS, TABS + 0x40, T1), (TABS + 0x80, TABS + 0xC0, T3)):
        a.movrr0(0x1D, 0x5C); a.movrr(0x57, 0x1D); a.sb(0x57, (256 - (base_x & 0xFF)) & 0xFF)
        a.movrr0(0x38, 0x57); a.ld(0x78, base_x >> 8); a.ldm(0x50, 0x52, ireg=0, bank1=True)
        a.movrr0(0x1D, 0x5D); a.movrr(0x57, 0x1D); a.sb(0x57, (256 - (base_y & 0xFF)) & 0xFF)
        a.movrr0(0x38, 0x57); a.ld(0x78, base_y >> 8); a.ldm(0x00, 0x02, ireg=0, bank1=False)
        a.addm(0x50, 0x00, 3)
        a.movrr0(0x1D, 0x52); a.movrr(0x5B, 0x1D); a.an(0x5B, 0x80)
        a.didm(0x52, 0x50); p = L("c4")
        a.an(0x5B, 0xFF); a.jmp(p, cc="NZ", neg=True); a._reg_imm(0x06, 0x52, 0xF0)   # sign fill (OR)
        a.label(p)
        a.movrr0(dst, 0x50); a.movrr0(dst + 1, 0x51)
    a.rtn()


def cv_ix(a, xreg):
    """IX = CV + 2x + 1 (x in bank-0 xreg)."""
    a.movrr(0x57, xreg); a.addrr(0x57, xreg); a.sb(0x57, 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, CV >> 8)


AKT, DIRT = 0x8600, 0x8610                         # view -> angle; view -> (dx, dy) step (16-bit each)
KPREV = 0x7D                                       # arrows held last frame
KLATCH = 0x7C                                      # arrows seen during the frame (bank 1)
STEPLEN, RADIUS = 56, 64                           # 7/32 cell a frame; keep the centre 1/4 cell from walls


def poll_keys(a):
    """Latch the keys held now: arrows (KO3: left $08, right $10, up $20, down $40) and 7, 9
    (KO7, bits $01, $04: forward + turn left / right)."""
    a.pst("KO", 0x44); a.gst_ki(0x45); a.an(0x45, 0x78); a.movrr0(0x1D, 0x45); a.orrr(KLATCH, 0x1D)
    a.pst("KO", 0x81); a.gst_ki(0x45); a.an(0x45, 0x05); a.movrr0(0x1D, 0x45); a.orrr(KLATCH, 0x1D)


def emit_input(a, demo=False):
    """LEFT/RIGHT turn 22.5 degrees a frame while held, UP/DOWN step forward/back, 7/9 turn and step
    forward every frame while held; sliding along walls. demo: the keys come from the DEMO table, one byte a frame."""
    if demo:                                                           # (the last byte repeats)
        a.movrr0(0x38, PPLO); a.movrr0(0x1D, PPHI); a.movrr(0x78, 0x1D); a.ldm(KLATCH, KLATCH, ireg=0, bank1=True)
        a.movrr0(0x1D, KLATCH); a.movrr(0x57, 0x1D); a.xr(0x57, 0xFF); de = L("de"); a.jmp(de, cc="NZ", neg=True)
        a.movrr(PPLO, 0x38); a.movrr0(0x1D, 0x78); a.movrr(PPHI, 0x1D); a.jmp(de + "x")
        a.label(de); a.ld(KLATCH, 0)
        a.label(de + "x")
    else: poll_keys(a)                                                 # now, or any time last frame
    a.movrr0(0x1D, KLATCH); a.movrr(0x6E, 0x1D); a.ld(KLATCH, 0)           # held
    a.movrr(0x6F, 0x1D); a.movrr(KPREV, 0x1D)
    a.an(0x6F, 0x1D)                                                     # turns: arrows and 7/9, every frame held
    def key(bit, no, reg=0x6E):
        a.movrr0(0x1D, reg); a.movrr(0x57, 0x1D); a.an(0x57, bit); a.jmp(no, cc="NZ", neg=True)
    nl, nr = L("kl"), L("kr")
    key(0x09, nl, 0x6F); a.sb(KVIEW, 1); a.jmp(nl, cc="C", neg=True); a.ld(KVIEW, VIEWS - 1)
    a.label(nl)
    key(0x14, nr, 0x6F); a.sb(KVIEW, 0xFF); a.movrr0(0x1D, KVIEW); a.movrr(0x57, 0x1D); a.xr(0x57, VIEWS)
    a.jmp(nr, cc="NZ"); a.ld(KVIEW, 0)
    a.label(nr)
    a.movrr0(0x1D, KVIEW); a.movrr(0x57, 0x1D); a.sb(0x57, (256 - (AKT & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57)
    a.ld(0x78, AKT >> 8); a.ldm(ANG, ANG, ireg=0, bank1=False)
    # step: direction d = view (UP) or view + VIEWS / 2 (DOWN)
    nu, nd, mv, dn = L("ku"), L("kd"), L("km"), L("kn")
    a.movrr0(0x1D, KVIEW); a.movrr(0x56, 0x1D)
    key(0x25, nu); a.jmp(mv)
    a.label(nu); key(0x40, dn); a.sb(0x56, 256 - VIEWS // 2); a.movrr0(0x1D, 0x56); a.movrr(0x57, 0x1D); a.sb(0x57, VIEWS)
    a.jmp(mv, cc="C"); a.movrr0(0x1D, 0x57); a.movrr(0x56, 0x1D)
    a.label(mv)
    a.movrr0(0x1D, 0x56); a.movrr(0x57, 0x1D)
    a.shl(0x57, 2)                                                     # 4d
    a.sb(0x57, (256 - (DIRT & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, DIRT >> 8)
    a.ldm(0x0C, 0x0F, ireg=0, bank1=False)                              # dx, dy
    ok = L("ko"); mov16(a, 0x00, PX); add16(a, 0x00, 0x0C); mov16(a, 0x02, PY); a.cal("CHK")
    a.an(0x56, 0xFF); a.jmp(ok, cc="NZ"); mov16(a, PX, 0x00)
    a.label(ok)
    mov16(a, 0x00, PX); mov16(a, 0x02, PY); add16(a, 0x02, 0x0E); a.cal("CHK")
    a.an(0x56, 0xFF); a.jmp(dn, cc="NZ"); mov16(a, PY, 0x02)
    a.label(dn)


def emit_chk(a):
    """CHK: bank-1 $56 = 0 if the square of half-side RADIUS round (x = $00,$01, y = $02,$03) is all open."""
    a.label("CHK")
    for dst, src, v in ((0x04, 0x00, -RADIUS), (0x06, 0x00, RADIUS), (0x08, 0x02, -RADIUS), (0x0A, 0x02, RADIUS)):
        mov16(a, dst, src); add16i(a, dst, v & 0xFFFF, k=0x0C)
    for yh in (0x09, 0x0B):
        for xh in (0x05, 0x07):
            a.movrr(0x57, yh)
            a.shl(0x57, 4)
            a.addrr(0x57, xh); a.movrr0(0x38, 0x57); a.ld(0x78, ZMAP >> 8); a.ldm(0x56, 0x56, ireg=0, bank1=True)
            a.xr(0x56, 0xFF); a.jmp("ck_b", cc="NZ", neg=True)            # $FF: not in a zone (a wall)
    a.ld(0x56, 0); a.rtn()
    a.label("ck_b"); a.ld(0x56, 1); a.rtn()


def game_tables():
    import math
    d = bytearray()
    for k in range(VIEWS):
        t = 2 * math.pi * AK[k] / 256
        for v in (round(STEPLEN * math.cos(t)), round(STEPLEN * math.sin(t))): d += bytes([v & 0xFF, (v >> 8) & 0xFF])
    assert DIRT >= 0x8800 or DIRT + len(d) <= SCHUNKS[2][0]
    return [(AKT, bytes(AK)), (DIRT, bytes(d))]


def cc_addr(a, idr, store):
    """Record CCACHE + 16 * id + 1 (id in bank-1 idr): IX = record (store=0), IZ = record - 1 (store=1)."""
    a.movrr0(0x1D, idr); a.movrr(0x58, 0x1D); a.ld(0x59, 0)
    a.dium(0x58, 0x59)
    if not store: a.sb(0x58, 0xFF)                                    # records start at +1 (no carry: low nibble 0)
    a.sb(0x59, (256 - (CCACHE >> 8)) & 0xFF)
    lo, hi = (0x3A, 0x7A) if store else (0x38, 0x78)
    a.movrr0(lo, 0x58); a.movrr0(0x1D, 0x59); a.movrr(hi, 0x1D)


def store_at(a, page, xreg, val):
    """RAM[page:x] <- bank-1 val (x in bank-0 xreg), via IZ (pre-increment)."""
    a.movrr(0x57, xreg); a.sb(0x57, 1); a.movrr0(0x3A, 0x57); a.ld(0x7A, page)
    nb = L("st"); a.movrr0(0x1D, 0x57); a.movrr(0x57, 0x1D); a.xr(0x57, 0xFF); a.jmp(nb, cc="NZ"); a.sb(0x7A, 1)
    a.label(nb); a.st_inc(val, 2)


def load_at(a, page, xreg, dst1):
    """bank-1 dst1 <- RAM/ROM[page:x]."""
    a.movrr(0x57, xreg); a.movrr0(0x38, 0x57); a.ld(0x78, page); a.ldm(dst1, dst1, ireg=0, bank1=True)


QSQ = None                                          # quarter squares: n*n//4 for n < 512, lo bytes (2 pages) then hi (2)


def emit_qsq_init(a):
    """At start: the quarter squares into RAM at QSQ (q(n + 1) = q(n) + d, d growing by 1 after each odd n)."""
    a.ld(0x50, 0); a.ld(0x51, 0); a.ld0(0x10, 0); a.ld0(0x11, 0); a.ld(0x58, 1); a.ld(0x59, 0)   # q, d, 1
    a.ld0(0x14, 0); a.ld(0x5D, 2); a.ldw(2, QSQ - 1); a.ldw(1, QSQ + 0x200 - 1)
    a.label("qs_l"); a.st_inc(0x50, 2); a.st_inc(0x51, 1)
    a.movrr(0x57, 0x14); a.an(0x57, 1); a.jmp("qs_e", cc="NZ", neg=True); a.addm0(0x10, 0x58, 2)
    a.label("qs_e"); a.addm(0x50, 0x10, 2); a.ad(0x14, 1)
    a.movrr(0x57, 0x14); a.an(0x57, 0xFF); a.jmp("qs_l", cc="NZ"); a.sb(0x5D, 1); a.jmp("qs_l", cc="NZ")


def qsq_table(): return bytes((n * n // 4) & 0xFF for n in range(512)) + bytes((n * n // 4) >> 8 for n in range(512))


def emit_mul(a):
    """MUL: bank-1 acc $50..$52 = -(p * k), p = T1 (unsigned 16-bit), k = KP (signed byte, |k| <= 64).
    With QSQ: two 8 x 8 products by quarter squares, a m = q(a + m) - q(|a - m|), q(n) = n n / 4
    (the high byte's product skipped when it is 0); else a 7-step shift-and-add loop."""
    a.label("MUL")
    a.ld(0x5D, 0); mov8(a, KP + 1, KP)
    p = L("mk")
    test8(a, KP, 0x80); a.jmp(p, cc="NZ", neg=True); a.ld(0x5D, 1); neg8(a, KP + 1, KP)
    a.label(p); a.movrr(0x5C, KP + 1)
    if QSQ is not None:
        QL, QH = QSQ >> 8, (QSQ >> 8) + 2
        def qs(src, slo, shi, s_b1, dlo, dhi, d_b1):     # q(a + m) -> slo, shi; q(|a - m|) -> dlo, dhi (m: bank 0 $00, $01 = 0)
            a.movrr(0x48, src); a.ld(0x49, QL); a.addm(0x48, 0x00, 2)       # a + m: (lo, page)
            a.movrr0(0x38, 0x48); a.movrr0(0x1D, 0x49); a.movrr(0x78, 0x1D); a.ldm(slo, slo, ireg=0, bank1=s_b1)
            a.movrr0(0x38, 0x48); a.movrr(0x78, 0x1D); a.sb(0x78, 0xFE); a.ldm(shi, shi, ireg=0, bank1=s_b1)
            ab = L("qa"); a.movrr(0x5E, src); a.subrr(0x5E, 0x00); a.jmp(ab, cc="C", neg=True); a.cmp(0x5E)
            a.label(ab)
            a.movrr0(0x38, 0x5E); a.ld(0x78, QL); a.ldm(dlo, dlo, ireg=0, bank1=d_b1)
            a.movrr0(0x38, 0x5E); a.ld(0x78, QH); a.ldm(dhi, dhi, ireg=0, bank1=d_b1)
        a.movrr0(0x00, 0x5C); a.ld0(0x01, 0)
        qs(T1, 0x50, 0x51, True, 0x00, 0x01, False)                    # p lo * m -> $50, $51
        a.subm(0x50, 0x00, 2); a.ld(0x52, 0)
        z = L("mz"); a.movrr(0x5E, T1 + 1); a.an(0x5E, 0xFF); a.jmp(z, cc="NZ", neg=True)
        a.movrr0(0x00, 0x5C); a.ld0(0x01, 0)
        qs(T1 + 1, 0x01, 0x02, False, 0x49, 0x4A, True)                # p hi * m -> bank 0 $01, $02
        a.subm0(0x01, 0x49, 2); a.ld0(0x00, 0); a.addm(0x50, 0x00, 3)
        a.label(z)
    else:
        mov16(a, 0x00, T1); a.ld0(0x02, 0)
        a.ld(0x50, 0); a.ld(0x51, 0); a.ld(0x52, 0); a.ld(0x5E, 7)
        a.label("mu_lp")
        nb = L("mb"); a.movrr0(0x1D, 0x5C); test8(a, 0x1D, 1); a.jmp(nb, cc="NZ", neg=True); a.addm(0x50, 0x00, 3)
        a.label(nb)
        for r in range(3): a.movrr(0x48 + r, r)                           # P += P (bank-1 copy, same low bits)
        a.addm(0x48, 0x00, 3)
        for r in range(3): a.movrr0(r, 0x48 + r)
        a.rod(0x5C)                                                        # stale carry reaches bit 0 only after 8
        a.sb(0x5E, 1); a.jmp("mu_lp", cc="NZ")
    q = L("mn"); a.an(0x5D, 0xFF); a.jmp(q, cc="NZ")                     # k < 0: -(p*k) = +p|k|
    for r in range(3): a.movrr0(r, 0x50 + r)
    a.ld(0x50, 0); a.ld(0x51, 0); a.ld(0x52, 0); a.subm(0x50, 0x00, 3)
    a.label(q); a.rtn()


def clip_code(a, ci, zi, cj, zj, lzi, near_mode, si=None, sj=None):
    """Move endpoint i towards j: to the near plane (near_mode) or to a side plane (si > 0 >= sj)."""
    mov16(a, T1, cj); sub16(a, T1, ci)                                 # dc
    logabs(a, T1, FA)
    mov16(a, T3, 0x02)                                                 # log|dc| (T3)
    if near_mode:
        ld16(a, 0x00, M.NEAR); sub16(a, 0x00, zi); a.cal("LOG"); add16(a, T3, 0x02)
        mov16(a, 0x00, zj); sub16(a, 0x00, zi); a.cal("LOG"); sub16(a, T3, 0x02)
        mov16(a, 0x02, T3); expsgn(a, FA, T1); add16(a, ci, T1)
        ld16(a, zi, M.NEAR)
    else:
        logpos(a, si)
        mov16(a, KP, 0x02)                                           # (scratch pair $3C: log s_i)
        mov16(a, 0x00, si); sub16(a, 0x00, sj); a.cal("LOG")
        sub16(a, KP, 0x02)                                           # Lt
        mov16(a, 0x02, T3); add16(a, 0x02, KP); expsgn(a, FA, T1); add16(a, ci, T1)
        mov16(a, T1, zj); sub16(a, T1, zi); logabs(a, T1, FA)
        add16(a, 0x02, KP); expsgn(a, FA, T1); add16(a, zi, T1)
    logpos(a, zi); mov16(a, lzi, 0x02)
    add16i(a, 0x02, M.LM, k=KP); a.cal("EXP"); mov16(a, MZ0, 0x00); a.ld(MOD0, 1)


def emit_frame(a, nframes, cull=False, game=None, demo=False):
    W = M.W
    a.label("START")
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ldw(2, CCACHE - 1); a.ld(0x56, 0); a.ld(0x5D, 5)               # clear the corner cache stamps
    a.label("cc_c0"); a.ld(0x5E, 0)
    a.label("cc_c1"); a.st_inc(0x56, 2); a.sb(0x5E, 1); a.jmp("cc_c1", cc="NZ"); a.sb(0x5D, 1); a.jmp("cc_c0", cc="NZ")
    if game:
        gx, gy, gk = game
        ld16(a, PX, gx); ld16(a, PY, gy); a.ld(KVIEW, gk); a.ld(FRAMES, 255); a.ld(KLATCH, 0); a.ld(KPREV, 0)
        if demo: a.ld(PPLO, POSES & 0xFF); a.ld(PPHI, POSES >> 8)                # (the key script)
    else:
        a.ld(PPLO, POSES & 0xFF); a.ld(PPHI, POSES >> 8); a.ld(FRAMES, nframes)
    a.label("A")
    a.label("FRAME")
    if game:
        emit_input(a, demo)
    else:
        # ---- pose, trig
        a.movrr0(0x39, PPLO); a.movrr0(0x1D, PPHI); a.movrr(0x79, 0x1D)
        a.ldm(0x30, 0x35, ireg=1, bank1=False); a.movrr(0x75, 0x35)           # (view 0..11 -> bank-1 $75)
        a.movrr(PPLO, 0x39); a.movrr0(0x1D, 0x79); a.movrr(PPHI, 0x1D)
    a.movrr(0x57, ANG); a.movrr0(0x38, 0x57); a.ld(0x78, SINT >> 8); a.ldm(F1, F1, ireg=0, bank1=False)   # S
    a.movrr(0x57, ANG); a.sb(0x57, 0xC0); a.movrr0(0x38, 0x57); a.ldm(R1, R1, ireg=0, bank1=False)        # C
    mov8(a, F0, R1); neg8(a, R0, F1)
    # ---- the four corner tables
    for base, p, k in ((TABS, PX, R0), (TABS + 0x40, PY, R1), (TABS + 0x80, PX, F0), (TABS + 0xC0, PY, F1)):
        mov16(a, T1, p); mov8(a, KP, k); a.cal("MUL")
        a.ld0(0x00, 0); mov8(a, 0x01, k); a.ld0(0x02, 0)
        sx = L("sx"); test8(a, k, 0x80); a.jmp(sx, cc="NZ", neg=True); a.ld0(0x02, 0xFF)
        a.label(sx)
        a.ldw(2, base - 1); a.ld(0x5E, 17)
        lp = L("tb"); a.label(lp)
        for r in range(3): a.st_inc(0x50 + r, 2)
        a.addm(0x50, 0x00, 3); a.sb(0x5E, 1); a.jmp(lp, cc="NZ")
    # ---- zone, list
    a.movrr(0x57, PY + 1)
    a.shl(0x57, 4)
    a.movrr0(0x1D, 0x57); a.movrr(0x57, PX + 1); a.addrr(0x57, 0x1D); a.movrr0(0x38, 0x57)
    a.movrr0(0x02, 0x57)                                               # (cell, kept for the cull mask)
    a.ld(0x78, ZMAP >> 8); a.ldm(0x1D, 0x1D, ireg=0, bank1=False)
    a.movrr(0x57, 0x1D); a.movrr0(0x1C, 0x57); a.movrr(0x56, 0x1D); a.movrr0(0x1E, 0x56)
    a.movrr(0x57, 0x1D); a.addrr(0x57, 0x1D); a.addrr(0x57, 0x1D)        # 3z
    a.sb(0x57, (256 - (ZPTR & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, ZPTR >> 8)
    a.ldm(LPLO, LPHI, ireg=0, bank1=True); a.ldm(LCNT, LCNT, ireg=0, bank1=True)
    if cull:                                                           # this cell and view's mask -> RAM
        a.movrr0(0x1D, KVIEW); a.movrr(0x57, 0x1D)
        for _ in range(4): a.addrr(0x57, 0x1D)                         # 5k
        a.movrr(0x56, 0x02); a.movrr0(0x38, 0x56); a.ld(0x78, CBLO >> 8); a.ldm(0x56, 0x56, ireg=0, bank1=True)
        a.ld(0x58, 0); a.movrr0(0x1D, 0x56); a.addrr(0x57, 0x1D)        # (blocks are packed: carry -> $58)
        nc_ = L("mc"); a.jmp(nc_, cc="C", neg=True); a.ld(0x58, 1)
        a.label(nc_)
        a.movrr(0x56, 0x02); a.movrr0(0x38, 0x56); a.ld(0x78, CBHI >> 8); a.ldm(0x56, 0x56, ireg=0, bank1=True)
        a.movrr0(0x1D, 0x58); a.addrr(0x56, 0x1D)
        a.movrr0(0x38, 0x57); a.movrr0(0x1D, 0x56); a.movrr(0x78, 0x1D)
        a.ldm(0x48, 0x4C, ireg=0, bank1=True)
        a.ldw(2, MSK - 1)
        for r in range(5): a.st_inc(0x48 + r, 2)
        a.ld(MPL, MSK & 0xFF); a.ld(CNT, 0)
    # ---- coverage
    a.ldw(2, CV); a.ld(0x56, 0); a.ld(0x5E, W)
    a.label("cv_clr"); a.st_inc(0x56, 2); a.st_inc(0x56, 2); a.sb(0x5E, 1); a.jmp("cv_clr", cc="NZ")
    a.ld(REM, W)
    # ================================================================ faces
    a.label("FL")
    a.an(LCNT, 0xFF); a.jmp("FL_done", cc="NZ", neg=True)
    a.an(REM, 0xFF); a.jmp("FL_done", cc="NZ", neg=True)
    a.movrr0(0x38, LPLO); a.movrr0(0x1D, LPHI); a.movrr(0x78, 0x1D)
    a.ldm(0x48, 0x49, ireg=0, bank1=True)                              # record lo, hi | straddle
    a.movrr(LPLO, 0x38); a.movrr0(0x1D, 0x78); a.movrr(LPHI, 0x1D)
    a.sb(LCNT, 1)
    if cull:                                                           # next mask bit: 0 = never visible here
        hv = L("hv"); a.an(CNT, 0xFF); a.jmp(hv, cc="NZ")
        a.movrr0(0x38, MPL); a.ld(0x78, MSK >> 8); a.ldm(CM, CM, ireg=0, bank1=True); a.sb(MPL, 0xFF); a.ld(CNT, 8)
        a.label(hv); a.sb(CNT, 1); a.rod(CM); a.jmp("FL", cc="C", neg=True)
    a.movrr0(0x1D, 0x49); a.movrr(FIDX, 0x1D); a.an(0x49, 0x7F)          # (FIDX bit 7: straddles)
    a.movrr0(0x38, 0x48); a.movrr0(0x1D, 0x49); a.movrr(0x78, 0x1D)
    a.ldm(0x68, 0x6F, ireg=0, bank1=True)                              # ax3 ay3 bx3 by3 kind coord aid bid
    # facing test (straddling faces only)
    fr = L("fr")
    a.movrr0(0x1D, FIDX); test8(a, 0x1D, 0x80); a.jmp(fr, cc="NZ", neg=True)
    a.movrr0(0x1D, 0x6C); a.movrr(0x57, 0x1D); a.an(0x57, 3); a.movrr0(0x1D, 0x57); a.movrr0(0x1C, 0x6D)   # kind, coord
    for kind, reg, less in ((0, PX + 1, True), (1, PX + 1, False), (2, PY + 1, True), (3, PY + 1, False)):
        nk = L("nk"); a.movrr(0x57, 0x1D); a.xr(0x57, kind); a.jmp(nk, cc="NZ")
        a.movrr(0x57, reg); a.subrr(0x57, 0x1C)                         # pos_hi - coord (C: pos_hi < coord)
        a.jmp(fr if less else "FL", cc="C"); a.jmp("FL" if less else fr)
        a.label(nk)
    a.label(fr)
    # corners
    a.ld(MOD0, 0); a.ld(MOD1, 0)
    for rx, ry, ep, idr, hit in ((0x68, 0x69, EP0, 0x6E, HIT0), (0x6A, 0x6B, EP1, 0x6F, HIT1)):
        cc_addr(a, idr, 0); a.ldm(0x5A, 0x5A, ireg=0, bank1=True)
        a.movrr0(0x1D, FRAMES); a.subrr(0x5A, 0x1D); a.an(0x5A, 0xFF)
        miss, done = L("cm"), L("cd"); a.jmp(miss, cc="NZ")
        a.ldm(ep[0], ep[0] + 7, ireg=0, bank1=False); a.ldm(ep[4], ep[4] + 3, ireg=0, bank1=False)
        a.ld(hit, 1); a.jmp(done)
        a.label(miss); a.ld(hit, 0)
        for src, dst in ((rx, 0x5C), (ry, 0x5D)): a.movrr0(0x1D, src); a.movrr(dst, 0x1D)
        a.cal("CORNER"); mov16(a, ep[0], T1); mov16(a, ep[1], T3)
        a.label(done)
    # quick reject: both corners in front and beyond 0.75 to one side (wider than the screen):
    # z >= 0 and sg*c - W > -1 with W = (z>>1) + (z>>2) + 3, the same 16-bit arithmetic as before
    def wz(z):                                    # bank-0 $00,$01 = W
        a.movrr(0x58, z); a.movrr(0x59, z + 1); a.shr16(0x58, 0x59, 1)
        a.movrr0(0x00, 0x58); a.movrr0(0x01, 0x59); a.shr16(0x58, 0x59, 1)
        a.addm(0x58, 0x00, 2); a.movrr0(0x00, 0x58); a.movrr0(0x01, 0x59); add16i(a, 0x00, 3, k=KP)
    def side(c, sg, no):                          # jump to no unless sg*c - W >= 0
        mov16(a, T2, c)
        if sg < 0: neg16(a, T2)
        sub16(a, T2, 0x00); isneg(a, T2); a.jmp(no, cc="NZ")
    qe, ql, qr = L("qe"), L("ql"), L("qr")
    isneg(a, Z0); a.jmp(qe, cc="NZ"); wz(Z0)
    side(C0, 1, ql); a.jmp(qr)
    a.label(ql); side(C0, -1, qe)
    isneg(a, Z1); a.jmp(qe, cc="NZ"); wz(Z1); side(C1, -1, qe); a.jmp("FL")
    a.label(qr)
    isneg(a, Z1); a.jmp(qe, cc="NZ"); wz(Z1); side(C1, 1, qe); a.jmp("FL")
    a.label(qe)
    # near plane
    assert 0 < M.NEAR < 256
    def below_near(z, yes):                       # jump to yes if z < NEAR (signed): hi < 0, or hi = 0 and lo < NEAR
        no, hz = L("bn"), L("bz")
        a.movrr(0x57, z + 1); a.an(0x57, 0xFF); a.jmp(hz, cc="NZ", neg=True)
        a.an(0x57, 0x80); a.jmp(yes, cc="NZ"); a.jmp(no)
        a.label(hz); a.movrr(0x57, z); a.sb(0x57, M.NEAR); a.jmp(yes, cc="C")
        a.label(no)
    a.ld0(CLIPA, 0)
    n0, n1, nd = L("n0"), L("n1"), L("nd")
    below_near(Z0, n0); below_near(Z1, n1); a.jmp(nd)
    a.label(n0); below_near(Z1, "FL")
    a.ld0(CLIPA, 1); a.cal("NCLIP0"); a.jmp("nc_done")
    a.label(n1); a.cal("SWAP"); a.cal("NCLIP0"); a.cal("SWAP")
    a.label(nd)
    a.label("nc_done")
    for mod, hit, name, idr, ep in ((MOD0, HIT0, "FILL0", 0x6E, EP0), (MOD1, HIT1, "FILL1", 0x6F, EP1)):
        sk_ = L("fl"); a.an(mod, 0xFF); a.jmp(sk_, cc="NZ"); a.an(hit, 0xFF); a.jmp(sk_, cc="NZ")
        a.cal(name)                                                   # log z, mz, X, h of unclipped ends
        cc_addr(a, idr, 1)                                            # ... and cache them (IZ = record - 1)
        a.movrr0(0x1D, FRAMES); a.movrr(0x56, 0x1D); a.st_inc(0x56, 2)
        for r in range(8): a.movrr(0x48 + r, ep[0] + r)
        for r in range(8): a.st_inc(0x48 + r, 2)
        for r in range(4): a.movrr(0x48 + r, ep[4] + r)
        for r in range(4): a.st_inc(0x48 + r, 2)
        a.label(sk_)
    # side planes
    for sg in (1, -1):
        def sval(dst, c, mz):
            mov16(a, dst, c)
            if sg < 0: neg16(a, dst)
            sub16(a, dst, mz)
        sval(S0, C0, MZ0); sval(S1, C1, MZ1)
        def pos(r, yes):                          # jump to yes if r > 0
            no = L("np"); isneg(a, r); a.jmp(no, cc="NZ")
            test8(a, r); a.jmp(yes, cc="NZ"); test8(a, r + 1); a.jmp(yes, cc="NZ")
            a.label(no)
        p0, p1, sd = L("p0"), L("p1"), L("sd")
        pos(S0, p0); pos(S1, p1); a.jmp(sd)
        a.label(p0); pos(S1, "FL")
        a.ld0(CLIPA, 1); a.cal("SCLIP0"); a.jmp(sd)
        a.label(p1); a.cal("SWAP"); a.cal("SCLIP0"); a.cal("SWAP")
        a.label(sd)
    # projection
    for mod, c, lz, X, Hh in ((MOD0, C0, LZ0, XA, H0), (MOD1, C1, LZ1, XB, H1)):   # (clipped ends only)
        sk_ = L("pj"); a.an(mod, 0xFF); a.jmp(sk_, cc="NZ", neg=True)
        mov16(a, 0x02, lz); a.movrr(0x42, 0x02); a.movrr(0x43, 0x03)
        a.ld(0x4A, M.LS & 0xFF); a.ld(0x4B, M.LS >> 8); a.subm(0x4A, 0x02, 2)                # $4A = LS - lz
        mov16(a, 0x00, c); a.cal("PROJ"); a.movrr0(X, 0x40); a.movrr0(X + 1, 0x41)
        a.ld0(0x02, M.LK & 0xFF); a.ld0(0x03, M.LK >> 8); a.subm0(0x02, 0x42, 2)
        a.cal("EXP"); a.movrr0(Hh, 0x58); a.movrr0(Hh + 1, 0x59)
        a.label(sk_)
    mov16(a, T1, XA); sub16(a, T1, XB)
    test8(a, T1); ne = L("ne"); a.jmp(ne, cc="NZ"); test8(a, T1 + 1); a.jmp("FL", cc="NZ", neg=True)
    a.label(ne)
    # order: X0 = XA, X1 = XB, with logs of z for the heights in LZ0, LZ1
    a.ld(DIRF, 0); ok = L("ok"); isneg(a, T1); a.jmp(ok, cc="NZ"); a.ld(DIRF, 1)
    for r0, r1 in ((XA, XB), (LZ0, LZ1), (H0, H1)):
        mov16(a, T2, r0); mov16(a, r0, r1); mov16(a, r1, T2)
    a.label(ok)
    # columns xa = max(0, (X0+15)>>4), xb = min(W, (X1+15)>>4)
    def colof(src, dst, lo, hi):
        mov16(a, T2, src); add16i(a, T2, 15, k=KP); shr4s(a, T2)
        ng, ov, dn = L("cn"), L("co"), L("cd")
        isneg(a, T2); a.jmp(ng, cc="NZ")
        test8(a, T2 + 1); a.jmp(ov, cc="NZ")
        a.movrr(0x57, T2); a.sb(0x57, hi + 1); a.jmp(ov, cc="C", neg=True)
        mov8(a, dst, T2); a.jmp(dn)
        a.label(ng); a.ld0(dst, lo); a.jmp(dn)
        a.label(ov); a.ld0(dst, hi)
        a.label(dn)
    colof(XA, XLO, 0, W); colof(XB, XHI, 0, W)
    a.movrr(0x57, XLO); a.subrr(0x57, XHI); a.jmp("FL", cc="C", neg=True)   # xa >= xb
    # any uncovered column?
    a.movrr(0x57, XHI); a.subrr(0x57, XLO); a.movrr0(0x1D, 0x57); a.movrr(0x5E, 0x1D)
    cv_ix(a, XLO)
    a.label("uc_lp"); a.ldm(0x55, 0x56, ireg=0, bank1=True); a.an(0x55, 0xFF); a.jmp("uc_yes", cc="NZ", neg=True)
    a.sb(0x5E, 1); a.jmp("uc_lp", cc="NZ"); a.jmp("FL")
    a.label("uc_yes")
    a.cal(STRIPS)                                                      # the face's strip changes -> BL
    # slope: STEP = +-EXP(log|dh| - log dX + STEP_FRAC); HC = h0 + +-EXP(log|dh| - log dX + log(16 xa - X0))
    a.ld(FB, 0); a.movrr(0x42, H1); a.movrr(0x43, H1 + 1); a.subm(0x42, H0, 2)
    pz = L("pz"); a.jmp(pz, cc="C", neg=True)
    a.ld(FB, 1); a.movrr(0x42, H0); a.movrr(0x43, H0 + 1); a.subm(0x42, H1, 2)
    a.label(pz); a.movrr0(0x00, 0x42); a.movrr0(0x01, 0x43)                 # |dh|
    nz = L("nz"); test8(a, 0x00); a.jmp(nz, cc="NZ"); test8(a, 0x01); a.jmp(nz, cc="NZ")
    ld16(a, STEP, 0); mov16(a, HC, H0); a.jmp("sl_done")
    a.label(nz)
    a.cal("LOG"); a.movrr(0x42, 0x02); a.movrr(0x43, 0x03)                   # log|dh|
    a.movrr(0x40, XB); a.movrr(0x41, XB + 1); a.subm(0x40, XA, 2); a.movrr0(0x00, 0x40); a.movrr0(0x01, 0x41)
    a.cal("LOG"); a.subm(0x42, 0x02, 2)                                     # $42 = Ld
    a.ld0(0x02, M.STEP_FRAC & 0xFF); a.ld0(0x03, M.STEP_FRAC >> 8); a.addm0(0x02, 0x42, 2); a.cal("EXP")
    sp, sd0 = L("sp"), L("sq")
    a.an(FB, 0xFF); a.jmp(sp, cc="NZ")
    a.movrr0(STEP, 0x58); a.movrr0(STEP + 1, 0x59); a.jmp(sd0)
    a.label(sp); a.ld(0x40, 0); a.ld(0x41, 0); a.subm(0x40, 0x00, 2); a.movrr0(STEP, 0x40); a.movrr0(STEP + 1, 0x41)
    a.label(sd0)
    mov16(a, HC, H0)
    a.movrr(0x58, XLO); a.ld(0x59, 0)
    a.dium(0x58, 0x59)                                                 # xa * 16
    a.subm(0x58, XA, 2); a.movrr0(0x00, 0x58); a.movrr0(0x01, 0x59)
    isneg(a, 0x00); a.jmp("sl_done", cc="NZ")                           # 16 xa - X0 < 0 (signed)
    sd_ = L("hs"); test8(a, 0x00); a.jmp(sd_, cc="NZ"); test8(a, 0x01); a.jmp("sl_done", cc="NZ", neg=True)
    a.label(sd_)
    a.cal("LOG"); a.addm0(0x02, 0x42, 2); a.cal("EXP")
    a.movrr(0x40, H0); a.movrr(0x41, H0 + 1); hn, hd = L("hn"), L("hd")
    a.an(FB, 0xFF); a.jmp(hn, cc="NZ"); a.addm(0x40, 0x00, 2); a.jmp(hd)
    a.label(hn); a.subm(0x40, 0x00, 2)
    a.label(hd); a.movrr0(HC, 0x40); a.movrr0(HC + 1, 0x41)
    a.label("sl_done")
    # columns
    a.movrr(0x57, XHI); a.subrr(0x57, XLO); a.movrr0(0x1D, 0x57); a.movrr(0x5E, 0x1D)
    mov8(a, XR, XLO); cv_ix(a, XLO)
    a.movrr(0x68, HC); a.movrr(0x69, HC + 1)                           # height in bank 1 ($68,$69): one addm a column
    a.ldw(1, BL); a.ldm(CK, CK + 1, ireg=1); a.movrr0(NC, CK + 1)       # strip (page), next change column
    a.jmp("cl_lp")
    a.label("cl_ch"); a.ldm(CK, CK + 1, ireg=1); a.movrr0(NC, CK + 1)
    a.label("cl_lp")
    a.movrr(0x57, XR); a.subrr(0x57, NC); a.jmp("cl_ch", cc="C", neg=True)   # x >= next change: the next strip
    a.ldm(0x55, 0x56, ireg=0, bank1=True); a.an(0x55, 0xFF); cn = L("cn"); a.jmp(cn, cc="NZ")
    a.movrr(0x57, XR); a.addrr(0x57, XR); a.movrr0(0x3A, 0x57); a.ld(0x7A, CV >> 8)   # IZ = CV + 2x
    a.st_inc(CK, 2); a.st_inc(0x69, 2)
    a.sb(REM, 1)
    a.label(cn)
    a.addm(0x68, STEP, 2); a.ad(XR, 1)
    a.sb(0x5E, 1); a.jmp("cl_lp", cc="NZ")
    a.jmp("FL")
    a.label("FL_done")


def emit_render(a, floor=False):
    """Columns -> bitmap bytes from the pre-built table. Bitmap column x is stored at offset x + 1.
    With the floor: also the far floor grey (rows 32..38 under a distant wall) and WMAX, the lowest wall bottom."""
    W = M.W
    if floor:
        GREYW = GREYWT
        a.ld(WMAX, 0)
    a.ld0(XR, 0); a.ld(0x5E, W)
    a.label("rc_lp")
    a.ld(0x58, 255); a.ld(0x6B, 0)                                      # (no wall: the all-black entry)
    cv_ix(a, XR); a.ldm(0x68, 0x69, ireg=0, bank1=True); a.an(0x68, 0xFF); a.jmp("rc_k", cc="NZ", neg=True)
    a.movrr0(0x38, 0x69); a.ld(0x78, HIDX >> 8); a.ldm(0x58, 0x58, ireg=0, bank1=True)
    a.movrr0(0x1D, 0x69); a.movrr(0x57, 0x1D); a.sb(0x57, M.GREY_BELOW); gy = L("gy"); a.jmp(gy, cc="C")
    a.jmp("rc_k")
    a.label(gy); a.ld(0x6B, 1)
    a.label("rc_k")                                                     # entry address COLTAB + 8k
    a.movrr0(0x38, 0x58); a.ld(0x78, WBK >> 8); a.ldm(0x56, 0x56, ireg=0, bank1=True)   # wall bottom row
    a.movrr(0x57, XR); a.movrr0(0x3A, 0x57); a.ld(0x7A, WBA >> 8); a.st_inc(0x56, 2)   # WBA + x + 1 (shared with the floor)
    if floor:
        a.movrr0(0x1D, 0x56); a.movrr(0x6D, 0x1D)                         # (wb kept in $6D)
        a.movrr0(0x1C, WMAX); a.movrr(0x57, 0x1C); a.subrr(0x57, 0x1D)   # WMAX = max(WMAX, wb)
        mx = L("mx"); a.jmp(mx, cc="C", neg=True); a.movrr(WMAX, 0x1D)
        a.label(mx)
    gn = L("gn"); a.an(0x6B, 0xFF); a.jmp(gn, cc="NZ", neg=True)        # grey: the finished bytes from GTAB
    a.movrr0(0x1D, 0x69); a.movrr(0x57, 0x1D)
    a.shl(0x57, 3)                                                     # 8h
    a.movrr(0x56, XR); a.rod(0x56); a.rod(0x56); a.an(0x56, 0x80)  # (x & 1) << 7
    a.movrr0(0x1D, 0x56); a.addrr(0x57, 0x1D); a.movrr0(0x38, 0x57)
    a.movrr(0x56, XR); a.rod(0x56); a.an(0x56, 1); a.sb(0x56, (256 - (GTAB >> 8)) & 0xFF)
    a.movrr0(0x1D, 0x56); a.movrr(0x78, 0x1D); a.ldm(0x48, 0x4F, ireg=0, bank1=True); a.jmp("rc_st")
    a.label(gn)                                                         # strip page: [lo of entry k] at k, [hi] at k + 128
    em = L("em"); a.an(0x68, 0xFF); a.jmp(em, cc="NZ", neg=True)
    a.movrr0(0x38, 0x58); a.movrr0(0x1D, 0x68); a.movrr(0x78, 0x1D); a.ldm(0x5A, 0x5A, ireg=0, bank1=True)
    a.ad(0x38, 127); a.ldm(0x5D, 0x5D, ireg=0, bank1=True); ld_ = L("ld"); a.jmp(ld_)
    a.label(em); a.ld(0x5A, (COLTAB + 8 * 255) & 0xFF); a.ld(0x5D, (COLTAB + 8 * 255) >> 8)
    a.label(ld_)
    a.movrr0(0x38, 0x5A); a.movrr0(0x1D, 0x5D); a.movrr(0x78, 0x1D)
    a.ldm(0x48, 0x4F, ireg=0, bank1=True)
    gr = L("gr"); a.jmp(gr)
    a.movrr(0x57, XR); a.an(0x57, 3); a.ld(0x56, GREYT & 0xFF); a.movrr0(0x1D, 0x57); a.addrr(0x56, 0x1D)
    a.movrr0(0x38, 0x56); a.ld(0x78, GREYT >> 8); a.ldm(0x56, 0x56, ireg=0, bank1=True); a.movrr0(0x1D, 0x56)
    for b in range(8): a.andrr(0x48 + b, 0x1D); a.inv(0x48 + b)
    for b in range(3): a.an(0x48 + b, PATM)                              # ceiling lines above a distant wall
    a.movrr0(0x1D, 0x69); a.movrr(0x57, 0x1D); a.sb(0x57, 0xFF); a.shr(0x57, 1)   # (h + 1) / 2
    a.movrr0(0x1D, 0x57); a.ld(0x56, 8); a.subrr(0x56, 0x1D); c3 = L("c3"); a.jmp(c3, cc="NZ", neg=True)  # top - 24
    a.movrr0(0x38, 0x56); a.ad(0x38, MFROMT & 0xFF); a.ld(0x78, MFROMT >> 8); a.ldm(0x56, 0x56, ireg=0, bank1=True)
    a.movrr0(0x1D, 0x56); a.ld(0x56, PATM); a.orrr(0x56, 0x1D); a.movrr0(0x1D, 0x56); a.andrr(0x4B, 0x1D); a.jmp(gr)
    a.label(c3); a.an(0x4B, PATM)
    a.label(gr)
    if floor:                                                           # far floor grey: band 4 &= ~(MFROM[wb-32] & GREYW[x&3])
        ng = L("ng")
        a.movrr0(0x1D, 0x6D); a.movrr(0x57, 0x1D); a.sb(0x57, 39); a.jmp(ng, cc="C", neg=True)
        a.sb(0x57, (256 - 7 - (MFROMT & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, MFROMT >> 8)
        a.ldm(0x5B, 0x5B, ireg=0, bank1=True)
        a.movrr(0x57, XR); a.an(0x57, 3); a.sb(0x57, (256 - (GREYW & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57)
        a.ld(0x78, GREYW >> 8); a.ldm(0x5C, 0x5C, ireg=0, bank1=True)
        a.movrr0(0x1D, 0x5C); a.andrr(0x5B, 0x1D); a.inv(0x5B); a.movrr0(0x1D, 0x5B); a.andrr(0x4C, 0x1D)
        a.label(ng)
    a.label("rc_st")
    a.movrr(0x57, XR); a.movrr0(0x3A, 0x57)
    for b in range(8):
        a.ld(0x7A, BM + b); a.st_inc(0x48 + b, 2)
        if b < 7: a.ad(0x3A, 0xFF)
    a.movrr(0x57, XR); a.sb(0x57, 0xFF); a.movrr0(XR, 0x57)
    a.sb(0x5E, 1); a.jmp("rc_lp", cc="NZ")


def emit_copy(a):
    import drawkernel as D
    a.ld(0x5C, 0)
    a.label("band")
    a.movrr0(0x1E, 0x5C); a.movrr(0x57, 0x1E); a.an(0x57, 0x03); a.jmp("nb_", cc="NZ")
    a.movrr0(0x1E, 0x5C); a.movrr(0x57, 0x1E); a.an(0x57, 0x04); a.jmp("b1", cc="NZ")
    D.gfx_cmd(a, 0); a.jmp("nb_")
    a.label("b1"); D.gfx_cmd(a, 1)
    a.label("nb_")
    a.ld0(0x39, 1); a.movrr0(0x1E, 0x5C); a.ld(0x79, BM); a.addrr(0x79, 0x1E)
    a.ld(0x47, 4)
    a.label("grp")
    for _ in range(3): a.ldm(0x48, 0x4F, ireg=1, bank1=True); a.stlem(0x48, 0x4F, DAT)
    a.sb(0x47, 1); a.jmp("grp", cc="NZ")
    a.sb(0x5C, 0xFF); a.movrr0(0x1E, 0x5C); a.movrr(0x57, 0x1E); a.xr(0x57, 7); a.jmp("band", cc="NZ")   # bands 0..6 (7: the panel)


def floor_tables():
    """{address: bytes}: the wall bottom row per column-table entry, and the far floor grey."""
    import zfloor as FZ
    return {WBK: bytes(FZ.wall_bottom(None) if k == 255 else
                       min(63, max(32, (2 * 32 + (k - 2 * M.NH if k >= 2 * M.NH else M.hrep(k % M.NH))) // 2)) for k in range(256)),
            GREYWT: bytes(M.lcd_bits(sum(1 << r for r in range(7) if FZ.GREYROW[(32 + r) % 4][x] == 0)) for x in range(4))}


def grey_table(ct, floor, lines=True):
    """The render's grey path done offline for each height h < GREY_BELOW and x & 3 (see emit_render)."""
    out = bytearray(512)
    if floor:
        T = floor_tables(); WBKT, GREYW = T[WBK], T[GREYWT]
    for x3 in range(4):
        for h in range(M.GREY_BELOW):
            k = M.hidx(h); e = ct[8 * k: 8 * k + 8]
            b = [~(v & M.GREYB[x3]) & 0xFF for v in e]
            if lines:                                 # (ceiling lines above the wall)
                for i in range(3): b[i] &= PATM
                t = 8 - ((h + 1) >> 1)
                if t == 8:                                # (h = 0: the native code reads the byte after MASKFROM, $17F8)
                    mf = open(os.path.join(ROOT, "rom", "rom1.bin"), "rb").read()[MFROMT + 8]
                else: mf = M.MASKFROM[t]
                b[3] &= (PATM | mf) if t != 0 else PATM
            if floor:
                wb = WBKT[k]
                if wb < 39: b[4] &= ~(M.MASKFROM[wb - 32] & GREYW[x3]) & 0xFF
            o = 128 * x3 + 8 * h; out[o: o + 8] = bytes(b)
    return bytes(out)


def build_data(entries, faces, poses, cull=False, floor=False):
    blobs = tables()
    blobs.append((GREYT, bytes(M.GREYB))); blobs.append((MFROMT, bytes(M.MASKFROM)))
    P = M.planes(); ct = bytearray()
    for k in range(256): ct += bytes(P[b][k] if (k < 2 * M.NH + M.GREY_BELOW or k == 255) else 0xFF for b in range(8))
    blobs.append((COLTAB, bytes(ct)))
    spare = [a_ for lo_, hi_ in SCHUNKS for a_ in range(lo_, hi_ - 7, 8)]
    for sid, pg in SPAGE.items():
        page = bytearray([0xFF] * (128 + M.NH))
        for i in range(M.NH):
            if sid in M.SIDBASE: adr = COLTAB + 8 * (M.SIDBASE[sid] + i)
            else: adr = spare.pop(0); blobs.append((adr, bytes(M.strip_column(sid, i))))
            page[i], page[128 + i] = adr & 0xFF, adr >> 8
        blobs.append((pg << 8, bytes(page)))
    blobs.append((GTAB, grey_table(ct, floor)))
    blobs.append((HIDX, bytes(M.hidx(h) for h in range(256))))
    zm = bytearray([0xFF] * 144)
    for i, (x0, y0, x1, y1) in enumerate(Z.ZONES):
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1): zm[y * 16 + x] = i
    blobs.append((ZMAP, bytes(zm)))
    fr = bytearray(); corners = sorted({c for f in faces for c in M.face_info(f)})
    assert len(corners) <= 128
    for f in faces:
        a_, b_ = M.face_info(f); (x0, y0), _ = Z.face_ends(f); k = f[2]
        kind = "WENS".index(k); coord = x0 if k in "WE" else y0
        mid = f[1] if k in "WE" else f[0]                             # the panel's cell along the face
        fr += bytes([3 * a_[0], 3 * a_[1], 3 * b_[0], 3 * b_[1], kind | mid << 2, coord, corners.index(a_), corners.index(b_)])
    blobs.append((FACES, bytes(fr)))
    zp, ls = bytearray(), bytearray()
    for e in entries:
        adr = LISTS + len(ls); zp += bytes([adr & 0xFF, adr >> 8, len(e)])
        for f, sd in e:
            r = FACES + 8 * faces.index(f); ls += bytes([r & 0xFF, (r >> 8) | (0x80 if sd else 0)])
    blobs += [(ZPTR, bytes(zp)), (LISTS, bytes(ls))]
    if cull:
        import cull as CU
        ms = CU.masks(entries)
        slots, _ = cull_slots(len(ms))
        lo, hi = bytearray(144), bytearray(144)
        for (cx, cy), vs in ms.items():
            adr = slots.pop(0); lo[cy * 16 + cx] = adr & 0xFF; hi[cy * 16 + cx] = adr >> 8
            blobs.append((adr, b"".join(vs)))
        blobs += [(CBLO, bytes(lo)), (CBHI, bytes(hi))]
    ps = bytearray()
    for pz in poses:
        px, py, ang = pz[:3]; k = pz[3] if len(pz) > 3 else 0
        ps += bytes([px & 0xFF, px >> 8, py & 0xFF, py >> 8, ang & 0xFF, k])
    blobs.append((POSES, bytes(ps)))
    return blobs


def build(poses, name="rom-zdoom", floor=False, game=None, demo=None):
    """game = (px, py, view): play from the keys instead of the pose list (endless). demo: key bytes,
    one a frame (as KLATCH; $FF ends), played instead of the keyboard."""
    if demo is not None: poses = []
    lists = [Z.build_zone(z) for z in Z.ZONES]
    straddle = [{f for f in l if Z.straddles(z, f)} for z, l in zip(Z.ZONES, lists)]
    entries = M.face_list_entries(lists, straddle)
    faces = sorted({f for l in lists for f in l})
    assert len(faces) <= 128 and len(poses) <= 255
    a = Asm(CODE)
    if floor:                                                          # (culling assumes the exact views AK)
        assert all(len(p) > 3 and p[2] == AK[p[3]] for p in poses)
    emit_frame(a, len(poses), cull=floor, game=game, demo=demo is not None)
    live = game and demo is None
    if live: poll_keys(a)
    emit_render(a, floor)
    if floor: a.cal(FLOOR)
    if live: poll_keys(a)
    emit_copy(a)
    a.sb(FRAMES, 1); a.jmp("FRAME", cc="NZ")
    if game:                                                           # (corner cache stamps wrap: clear and go on)
        a.ldw(2, CCACHE - 1); a.ld(0x56, 0); a.ld(0x5D, 5)
        a.label("gw0"); a.ld(0x5E, 0)
        a.label("gw1"); a.st_inc(0x56, 2); a.sb(0x5E, 1); a.jmp("gw1", cc="NZ"); a.sb(0x5D, 1); a.jmp("gw0", cc="NZ")
        a.ld(FRAMES, 255); a.jmp("FRAME")
        emit_chk(a)
    a.label("B"); a.jmp("B")
    emit_log(a); emit_exp(a); emit_corner(a); emit_mul(a); emit_subs(a)
    code = a.assemble()
    assert CODE + len(code) <= SPRA, len(code)
    scode = emit_strips(a.labels); assert STRIPS + len(scode) <= 0x4000, len(scode)
    extra = []
    if floor:
        import nfloor8
        fcode, fblobs, _ = nfloor8.floor_block()
        extra = fblobs + [(FLOOR, fcode)] + list(floor_tables().items())
    dst = make_rom(build_data(entries, faces, poses, cull=floor, floor=floor) + (game_tables() if game else []) + ([(POSES, bytes(demo) + b"\xff")] if demo is not None else []) + log_tables(a.labels) + exp_tables(a.labels) + [(CODE, code), (STRIPS, scode)] + extra, name)
    return dst, a.labels, entries, len(code)


def compare(views):
    import drawkernel as D
    allok = True
    for v in views:
        px, py = round(v[0] * 256), round(v[1] * 256)
        k, ang = 0, v[2]
        dst, labels, entries, n = build([(px, py, ang, k)])
        shot = "/tmp/claude-0/zd.pgm"
        cyc, _ = run(dst, labels, shot=shot)
        got = D.read_pgm(shot)
        cols = M.frame_simple(px, py, ang, entries)
        want = M.to_image(cols)
        diff = sum(got[y][x] != want[y][x] for y in range(M.H) for x in range(M.W))
        allok &= diff == 0
        print(f"view {v}: {cyc} cycles, pixel diffs {diff}")
    print("code", n, "bytes; all exact:", allok)
    return allok




def shr1(a, dst, src):                             # dst = src >> 1 (unsigned 16-bit, bank 0)
    a.movrr(0x58, src); a.movrr(0x59, src + 1); a.shr16(0x58, 0x59, 1)
    a.movrr0(dst, 0x58); a.movrr0(dst + 1, 0x59)


def emit_strips(labels):
    """STRIPS: the face's strip list at BL, (page, next change column) pairs ending in column 255, as
    zfix.strip_list. Grey faces: plain throughout. In: H0, H1, MOD0/1, C0..Z1, $68-$6D (record), DIRF."""
    a = Asm(STRIPS); LOG, EXP = labels["LOG"], labels["EXP"]
    a.labels.update({k: labels[k] for k in ("LOG", "EXP", "CORNER")})
    def bpage(sid): return SPAGE[sid]
    def put(vals):                                 # bank-1 registers or ('i', imm) -> BL...
        a.ldw(2, BL - 1)
        for v in vals:
            if isinstance(v, tuple): a.ld(0x56, v[1]); a.st_inc(0x56, 2)
            else: a.st_inc(v, 2)
    ng = L("ng")
    for h in (H0, H1):
        a.movrr(0x57, h + 1); a.sb(0x57, M.GREY_BELOW); a.jmp(ng, cc="C", neg=True)
    put([("i", bpage(M.PLAIN)), ("i", 255)]); a.rtn()
    a.label(ng)
    # unclipped corners back (a clipped end is recomputed)
    for mod, rx, ry, c, z in ((MOD0, 0x68, 0x69, C0, Z0), (MOD1, 0x6A, 0x6B, C1, Z1)):
        sk = L("uk"); a.an(mod, 0xFF); a.jmp(sk, cc="NZ", neg=True)
        for src, dst in ((rx, 0x5C), (ry, 0x5D)): a.movrr0(0x1D, src); a.movrr(dst, 0x1D)
        a.cal(labels["CORNER"]); mov16(a, c, T1); mov16(a, z, T3)
        a.label(sk)
    # reveal: across (T1) = |coord*256 - P|, along (T2) = (mid*256 + 128 - Q) * sign
    a.movrr0(0x1D, 0x6C); a.movrr(0x56, 0x1D); a.an(0x56, 3)           # kind
    ns, pd = L("ns"), L("pd")
    a.ld0(T1, 0); a.movrr0(T1 + 1, 0x6D)
    a.movrr0(0x1D, 0x6C); a.movrr(0x57, 0x1D); a.shr(0x57, 2); a.movrr0(T2 + 1, 0x57)
    a.ld0(T2, 128)
    a.movrr(0x57, 0x1D); a.an(0x57, 2); a.jmp(ns, cc="NZ")
    sub16(a, T1, PX); sub16(a, T2, PY); a.jmp(pd)
    a.label(ns); sub16(a, T1, PY); sub16(a, T2, PX)
    a.label(pd)
    p1 = L("pa"); isneg(a, T1); a.jmp(p1, cc="NZ", neg=True); neg16(a, T1)
    a.label(p1)
    ngl = L("gl")                                                      # E (1), N (2): along negated
    a.movrr0(0x1D, 0x56); a.movrr(0x57, 0x1D); a.xr(0x57, 1); a.jmp(ngl, cc="NZ", neg=True)
    a.movrr(0x57, 0x1D); a.xr(0x57, 2); nn_ = L("nn"); a.jmp(nn_, cc="NZ")
    a.label(ngl); neg16(a, T2)
    a.label(nn_)
    a.ld(0x6F, 1); pz, sd = L("pz"), L("sd")                           # side flag $6F: 1 = along <= 0
    isneg(a, T2); a.jmp(pz, cc="NZ"); test8(a, T2); a.jmp(sd, cc="NZ"); test8(a, T2 + 1); a.jmp(sd, cc="NZ")
    a.jmp(pd + "x")
    a.label(pz); neg16(a, T2); a.jmp(pd + "x")
    a.label(sd); a.ld(0x6F, 0)
    a.label(pd + "x")
    shr1(a, S1, T1); shr1(a, S0, S1)                                    # c >> 1, c >> 2
    a.ld(0x4F, 0)                                                       # n
    def count():
        nx = L("w"); cmp16(a, T2, MZ0); a.jmp(nx, cc="C"); a.sb(0x4F, 0xFF)
        a.label(nx)
    mov16(a, MZ0, S1); add16(a, MZ0, S0); count()
    mov16(a, MZ0, T1); add16(a, MZ0, S0); count()
    mov16(a, MZ0, T1); add16(a, MZ0, T1); sub16(a, MZ0, S0); count()
    # k2 ($4E); RV = [k3, r2, r3, r4]
    def rv(k3reg, pages):
        a.ldw(2, RV - 1)
        if k3reg: a.st_inc(0x4E, 2)
        else: a.ld(0x56, 13); a.st_inc(0x56, 2)
        for p in pages: a.ld(0x56, SPAGE[p]); a.st_inc(0x56, 2)
    rs, rd, ob = L("rs"), L("rd"), L("ob")
    a.an(0x4F, 0xFF); a.jmp(ob, cc="NZ")
    a.ld(0x4E, 5); rv(False, (M.REV, M.PLAIN, M.REV)); a.jmp(rd)              # straight on: both ends
    a.label(ob)
    a.an(0x6F, 0xFF); a.jmp(rs, cc="NZ", neg=True)
    a.movrr0(0x1D, 0x4F); a.ld(0x4E, 5); a.addrr(0x4E, 0x1D)               # far end left: k2 = 4 + w
    rv(True, (M.REV, M.PLAIN, M.PLAIN)); a.jmp(rd)
    a.label(rs)
    a.movrr0(0x1D, 0x4F); a.ld(0x4E, 13); a.subrr(0x4E, 0x1D)              # far end right: k2 = 14 - w
    rv(True, (M.PLAIN, M.PLAIN, M.REV))
    a.label(rd)
    # behind the near plane: column 0 if (za < NEAR) != DIRF, else 95 -> $6D
    bn, bd = L("bn"), L("bd")
    a.ld(0x56, 0)
    no, hz = L("bq"), L("bz")
    a.movrr(0x57, Z0 + 1); a.an(0x57, 0xFF); a.jmp(hz, cc="NZ", neg=True)
    a.an(0x57, 0x80); a.jmp(bn, cc="NZ"); a.jmp(no)
    a.label(hz); a.movrr(0x57, Z0); a.sb(0x57, M.NEAR); a.jmp(no, cc="C", neg=True)
    a.label(bn); a.ld(0x56, 1)
    a.label(no)
    a.movrr0(0x1D, DIRF); a.xorrr(0x56, 0x1D)
    a.ld(0x6D, 0); a.jmp(bd, cc="NZ"); a.ld(0x6D, 95)
    a.label(bd)
    # 24-bit accumulators (bank 1: c $48-$4A, z $50-$52) = (a << 8) + 16 k d: bytes 1-2 are
    # a + ((d k) >> 4), the edge at texel k. Steps 16d in bank 0 (c $20-$22, z $28-$2A).
    sub16(a, C1, C0); sub16(a, Z1, Z0)
    for src, dst in ((Z1, 0x28), (C1, 0x20)):                           # (z first: $22 is Z1's low byte)
        sx = L("sx"); a.movrr(0x58, src); a.movrr(0x59, src + 1); a.ld(0x5A, 0)
        test8(a, src + 1, 0x80); a.jmp(sx, cc="NZ", neg=True); a.ld(0x5A, 0xFF)
        a.label(sx)
        a.dium(0x58, 0x5A)
        for r in range(3): a.movrr0(dst + r, 0x58 + r)
    a.ld(0x48, 0); a.movrr(0x49, C0); a.movrr(0x4A, C0 + 1)
    a.ld(0x50, 0); a.movrr(0x51, Z0); a.movrr(0x52, Z0 + 1)
    def addd(): a.addm(0x48, 0x20, 3); a.addm(0x50, 0x28, 3)
    addd(); addd(); a.cal("BND"); a.movrr(0x4C, NC)
    addd(); addd(); a.cal("BND"); a.movrr(0x4D, NC)
    a.movrr0(0x1D, 0x4E); a.movrr(0x4F, 0x1D); a.sb(0x4F, 4)               # k2 - 4 steps
    lp = L("ad"); a.label(lp); addd(); a.sb(0x4F, 1); a.jmp(lp, cc="NZ")
    a.cal("BND"); a.movrr(0x6A, NC)
    a.ldw(0, RV); a.ldm(0x56, 0x56, ireg=0, bank1=True)                     # k3
    a.movrr0(0x1D, 0x4E); a.movrr0(0x1C, 0x56); a.movrr(0x4F, 0x1C); a.subrr(0x4F, 0x1D)   # k3 - k2 steps
    a.movrr(0x6B, NC); same = L("sm"); a.jmp(same, cc="NZ", neg=True)
    lp = L("ad"); a.label(lp); addd(); a.sb(0x4F, 1); a.jmp(lp, cc="NZ")
    a.cal("BND"); a.movrr(0x6B, NC)
    a.label(same)
    a.ld(0x4F, 14); a.subrr(0x4F, 0x1C)                                     # 14 - k3 steps
    lp = L("ad"); a.label(lp); addd(); a.sb(0x4F, 1); a.jmp(lp, cc="NZ")
    a.cal("BND"); a.movrr(0x6F, NC)
    # the list in screen order; r2, r3, r4 -> $50, $51, $52
    a.ldw(0, RV + 1); a.ldm(0x50, 0x52, ireg=0, bank1=True)
    S_, E_ = ("i", bpage(M.SEAM)), ("i", bpage(M.EDGE))
    lf = L("lf"); a.an(DIRF, 0xFF); a.jmp(lf, cc="NZ")
    put([S_, 0x4C, E_, 0x4D, 0x50, 0x6A, 0x51, 0x6B, 0x52, 0x6F, E_, ("i", 255)]); a.rtn()
    a.label(lf)
    put([E_, 0x6F, 0x52, 0x6B, 0x51, 0x6A, 0x50, 0x4D, E_, 0x4C, S_, ("i", 255)]); a.rtn()
    # BND: column of the boundary at acc -> NC (bank 0)
    a.label("BND")
    a.movrr0(0x00, 0x51); a.movrr0(0x01, 0x52)                           # z_k
    bh, ok_ = L("bh"), L("bo")
    a.movrr(0x57, 0x01); a.an(0x57, 0xFF); hz2 = L("bz"); a.jmp(hz2, cc="NZ", neg=True)
    a.an(0x57, 0x80); a.jmp(bh, cc="NZ"); a.jmp(ok_)
    a.label(hz2); a.movrr(0x57, 0x00); a.sb(0x57, M.NEAR); a.jmp(bh, cc="C")
    a.label(ok_)
    a.cal(LOG); a.ld(0x42, M.LS & 0xFF); a.ld(0x43, M.LS >> 8); a.subm(0x42, 0x02, 2)   # $42 = LS - log z
    a.movrr0(0x00, 0x49); a.movrr0(0x01, 0x4A); a.ld(FA, 0)              # c_k
    ps = L("ps"); isneg(a, 0x00); a.jmp(ps, cc="NZ", neg=True); a.ld(FA, 1); neg16(a, 0x00)
    a.label(ps); a.cal(LOG); a.addm(0x42, 0x02, 2)                      # L = log|c| - log z + LS
    a.movrr0(0x02, 0x42); a.movrr0(0x03, 0x43)
    # |X - 752| > 768 (L > 2454): the column is 0 or 95 by the sign, no EXP
    sm, cg = L("sm"), L("cg")
    test8(a, 0x03, 0x80); a.jmp(sm, cc="NZ")
    ld16(a, T1, 2455); cmp16(a, 0x02, T1); a.jmp(sm, cc="C")
    a.an(FA, 0xFF); a.jmp(cg, cc="NZ"); a.ld0(NC, 95); a.rtn()
    a.label(cg); a.ld0(NC, 0); a.rtn()
    a.label(sm); a.cal(EXP)                                             # v <= 768
    a.ld(0x58, 767 & 0xFF); a.ld(0x59, 767 >> 8); ng, sh = L("ng"), L("sh")
    a.an(FA, 0xFF); a.jmp(ng, cc="NZ")
    a.addm(0x58, 0x00, 2); a.jmp(sh)
    a.label(ng); a.subm(0x58, 0x00, 2); a.jmp(cg, cc="C")               # 767 - v < 0: column 0
    a.label(sh); a.didm(0x59, 0x58)                                    # (767 +- v) >> 4 (< 96)
    a.movrr0(NC, 0x58); a.rtn()
    a.label(bh); a.movrr0(NC, 0x6D); a.rtn()
    return a.assemble()


def emit_subs(a):
    a.label("NCLIP0"); clip_code(a, C0, Z0, C1, Z1, LZ0, True); a.rtn()
    a.label("SCLIP0"); clip_code(a, C0, Z0, C1, Z1, LZ0, False, S0, S1); a.rtn()
    a.label("SWAP")
    for r0, r1 in ((C0, C1), (Z0, Z1), (LZ0, LZ1), (S0, S1), (MZ0, MZ1), (XA, XB), (H0, H1)):
        mov16(a, T2, r0); mov16(a, r0, r1); mov16(a, r1, T2)
    a.movrr0(0x1C, MOD0); a.movrr0(0x1D, MOD1); a.movrr(MOD0, 0x1D); a.movrr(MOD1, 0x1C)
    a.rtn()
    emit_getc(a)
    a.label("PROJ")                                   # bank-1 $40 = 752 +- EXP(log|$00| + $4A), $4A = LS - lz
    a.ld(FA, 0); p = L("pp"); isneg(a, 0x00); a.jmp(p, cc="NZ", neg=True); a.ld(FA, 1); neg16(a, 0x00)
    a.label(p); a.cal("LOG"); a.addm0(0x02, 0x4A, 2); a.cal("EXP")
    a.ld(0x40, 752 & 0xFF); a.ld(0x41, 752 >> 8); n = L("pn"); a.an(FA, 0xFF); a.jmp(n, cc="NZ")
    a.addm(0x40, 0x00, 2); a.rtn()
    a.label(n); a.subm(0x40, 0x00, 2); a.rtn()


def emit_getc(a):
    for name, ep in (("FILL0", EP0), ("FILL1", EP1)):
        c, z, lz, mz, x, h = ep
        a.label(name)
        logpos(a, z)
        a.movrr(0x42, 0x02); a.movrr(0x43, 0x03); a.movrr0(lz, 0x42); a.movrr0(lz + 1, 0x43)   # lz (+ bank-1 copy)
        a.ld(0x4A, M.LS & 0xFF); a.ld(0x4B, M.LS >> 8); a.subm(0x4A, 0x02, 2)                # $4A = LS - lz
        a.ld0(0x02, M.LK & 0xFF); a.ld0(0x03, M.LK >> 8); a.subm0(0x02, 0x42, 2)
        a.cal("EXP"); a.movrr0(h, 0x58); a.movrr0(h + 1, 0x59)                               # h = EXP(LK - lz)
        a.movrr0(0x02, 0x42); a.movrr0(0x03, 0x43); a.ld(0x42, M.LM & 0xFF); a.ld(0x43, M.LM >> 8)
        a.addm0(0x02, 0x42, 2); a.cal("EXP"); a.movrr0(mz, 0x58); a.movrr0(mz + 1, 0x59)    # mz = EXP(lz + LM)
        mov16(a, 0x00, c); a.cal("PROJ"); a.movrr0(x, 0x40); a.movrr0(x + 1, 0x41)
        a.rtn()


if __name__ == "__main__" and len(sys.argv) == 1:
    test_logexp()
if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "frame":
    compare([(2.0, 3.5, 0), (3.5, 1.6, 14), (8.5, 2.5, 0), (4.5, 6.5, 192), (5.0, 7.5, 0), (13.5, 3.5, 128)])
