"""Teapot in the waves, natively: the layered player.

Per shown frame (pack.py): copy the wave frame's left half into the column-major frame buffer and
mirror it into the right half (inverting every byte in the second half of the wave loop); then for
each teapot record column, build the column's 64 rows (natural order, shifted down k rows, cut at
the waterline with its outline and halo), turn it and its row mask into LCD bytes by table, and
merge it into the buffer column; then stream the buffer to the LCD, band by band.

Registers. A natural column is bank-0 $00-$07 with band 0 (rows 0-7) in $07, so `rodm $07..$00`
moves it down a row. Its mask is bank-0 $08-$0F the same way.
"""
import os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(ROOT, "tools")]
import extrom
from asm import Asm, CMD, DAT
import pack as P

CODE = 0x8000
FB = 0x5000                              # 96 columns x 8 LCD bytes (band 0 first)
CB = 0x5310                              # column scratch: CB-8 .. CB+7
EP = 0x5330                              # the frame table pointer
NSHOW = None                             # set by build
TARGET = 113750                          # cycles a frame: 8 fps at 910k cycles/s
DINNER = 24                              # the delay loop's inner count
DELAYS = os.path.join(HERE, "delays.bin")  # per shown frame, from measure()
CODEMAX = 0xA00                          # room kept for the code at $8000


def rev_suf(y):
    """Rows >= y set, as 8 natural bytes, band 7 first (so ldm puts band 0 in the top register)."""
    col = [1 if r >= y else 0 for r in range(64)]
    nat = [sum(0x80 >> i for i in range(8) if col[8 * b + i]) for b in range(8)]
    return bytes(nat[::-1])


def turn_rec(b):
    """A teapot record laid out to be read downwards: columns last to first, each [data b0..b1, ytop, ybot]
    (data band b1 first) or [$FF], then [x0, ncols] (the record's address is its last byte)."""
    cols, i = [], 2
    for _ in range(b[1]):
        if b[i] == 0xFF: cols.append(b"\xff"); i += 1; continue
        yt, yb = b[i], b[i + 1]; n = (yb >> 3) - (yt >> 3) + 1
        cols.append(b[i + 2:i + 2 + n][::-1] + bytes([yt, yb])); i += 2 + n
    return b"".join(cols[::-1]) + b[:2]


def rev_rec(b):
    """A teapot record with each column's bytes stored bottom band first."""
    out = bytearray(b[:2]); i = 2
    for _ in range(b[1]):
        if b[i] == 0xFF: out.append(0xFF); i += 1; continue
        yt, yb = b[i], b[i + 1]; n = (yb >> 3) - (yt >> 3) + 1
        out += bytes([yt, yb]) + b[i + 2:i + 2 + n][::-1]; i += 2 + n
    assert i == len(b)
    return bytes(out)


def tables():
    t = bytearray(256)
    t2 = bytearray(256)
    for y in range(72):
        t[y] = 32 * (y & 7) + (y >> 3)       # window offset
        t[0x48 + y] = 8 - (y >> 3); t[0x90 + y] = (7 - (y >> 3)) & 0xFF
        t2[y] = y >> 3
    t = bytes(t); t2 = bytes(t2)
    suf = bytearray(256)                     # rows >= y (band 7 first) = the 8 bytes at suf + t[y]
    for r in range(8): suf[32 * r:32 * r + 16] = bytes([0xFF] * 7 + [0xFF >> r] + [0] * 8)
    suf = bytes(suf); nsuf = bytes(0xFF ^ x for x in suf)
    def win(fn):                             # a page with fn(y) (8 bytes) at t[y], for every y < 72
        p = [None] * 256
        for y in range(72):
            for i, v in enumerate(fn(y)):
                assert p[t[y] + i] in (None, v); p[t[y] + i] = v
        return bytes(v or 0 for v in p)
    S = lambda y: suf[t[min(y, 71)]:t[min(y, 71)] + 8]
    assert win(S) == suf
    suf = suf + win(lambda y: bytes(0xFF ^ v for v in S(y + 1))) + win(lambda y: S(y + 3)) + win(lambda y: S(y + 1))
    tn = t2                                  # pages: S, N(y+1), S(y+3), S(y+1)
    m8 = bytearray(256)
    for i in range(96): m8[i] = (8 * i) & 0xFF; m8[0x80 + i] = (8 * i) >> 8
    return t, tn, suf, nsuf, bytes(m8)


class Alloc:
    """Places blobs in the external ROM's free ranges."""
    def __init__(self):
        self.free = [(0x0000, 0x4000)] + [(max(s, CODE + CODEMAX), e) for s, e in extrom.high_free() if e > CODE + CODEMAX]
        self.blobs = []

    def put(self, data, align=1):
        for i, (s, e) in enumerate(self.free):
            a = (s + align - 1) // align * align
            if a + len(data) <= e:
                self.blobs.append((a, data))
                self.free[i:i + 1] = [r for r in ((s, a), (a + len(data), e)) if r[1] > r[0]]
                return a
        raise MemoryError(f"no room for {len(data)} bytes (free {sum(e - s for s, e in self.free)})")

    def left(self):
        return sum(e - s for s, e in self.free)


def ldm_ro_minus(a, dstl, off, offl, ireg):
    """LDM with a minus register offset: walks the registers down, dstl <- (I - off), dstl - 1 <- the byte
    below, ..., for the bank-0 run off down to offl (so the run's registers rise with the addresses)."""
    from asm import reg1, rl1, reg3
    for x1 in range(128):
        if reg1(x1) != off: continue
        for x2 in range(256):
            if not x2 & 0x10 and rl1(x1, x2) == offl and reg3(x1, x2) == dstl:
                a.buf += bytes([0xB4 | (ireg & 3), x1 | 0x80, x2]); return
    raise ValueError("no encoding")


def mov11(a, dst, src, tmp=0x1F):         # bank1 <- bank1
    a.movrr0(tmp, src); a.movrr(dst, tmp)


def i0_from(a, lo, hi):                  # I0 <- bank-1 pair
    a.movrr0(0x38, lo); mov11(a, 0x78, hi)


def emit(a, A, stop_after=None):
    """A: table addresses."""
    Z = 0x70                                                        # bank-1 $70-$77 = 0
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.label("restart")
    a.ld(0x40, A["FT"] & 0xFF); a.ld(0x41, A["FT"] >> 8); a.ldw(2, EP - 1); a.st_inc(0x40, 2); a.st_inc(0x41, 2)
    a.ld(0x42, NSHOW); a.ldw(2, EP + 2 - 1); a.st_inc(0x42, 2)

    a.label("A")
    for k in range(8): a.ld(Z + k, 0)
    # ---- the frame entry
    a.ldw(1, EP); a.ldm(0x60, 0x61, ireg=1); i0_from(a, 0x60, 0x61)
    a.ldm(0x40, 0x47, ireg=0); a.ldm(0x48, 0x4B, ireg=0)              # wlo whi inv rlo rhi k kb kr clo chi mode delay
    a.movrr(0x60, 0x38); a.movrr0(0x1E, 0x78); a.movrr(0x61, 0x1E)
    a.ldw(2, EP - 1); a.st_inc(0x60, 2); a.st_inc(0x61, 2)
    a.movrr0(0x23, 0x45); a.movrr0(0x20, 0x46); a.movrr0(0x21, 0x47)  # k, kb, kr (bank 0)
    mov11(a, 0x6A, 0x48); a.movrr0(0x2A, 0x49); a.movrr0(0x2B, 0x4A); a.movrr0(0x2D, 0x4B)                      # cut pointer: lo bank 1, hi bank 0
    a.movrr0(0x24, 0x43); a.movrr0(0x25, 0x44)                       # record pointer, kept in bank 0
    # ---- waves: left half as stored, right half mirrored, both xor inv
    for k in range(8): a.movrr0(0x08 + k, 0x42)
    i0_from(a, 0x40, 0x41)
    a.ldw(2, FB - 1); a.ldw(1, FB + 8 * 95 - 1); a.ld(0x67, 48)
    a.label("wv")
    a.ldm(0x48, 0x4F, ireg=0); a.xrm(0x48, 0x08, 8)
    a.stm(0x48, 0x4F, ireg=2); a.stm(0x48, 0x4F, ireg=1); a.sbw(1, 16)
    a.sb(0x67, 1); a.jmp("wv", cc="NZ")
    # ---- teapot record
    a.movrr(0x40, 0x24); a.movrr(0x41, 0x25); a.movrr0(0x39, 0x40); mov11(a, 0x79, 0x41)
    a.ldmd(0x61, 0x60, ireg=1)                                       # x0, ncols (records are read downwards)
    mov11(a, 0x69, 0x61)                                             # columns left
    a.movrr(0x6F, 0x2B)
    a.ldw(0, A["M8"]); a.movrr0(0x18, 0x60); a.ld_ro(0x62, 0x18); a.ad(0x18, 0x80); a.ld_ro(0x63, 0x18)
    a.movrr0(0x3A, 0x62); a.sb(0x63, (-(FB >> 8)) & 0xFF); mov11(a, 0x7A, 0x63)   # IZ = FB + 8 x0
    a.sb(0x6F, 0); a.jmp("rcol", cc="NZ", neg=True)                  # rise or sink
    a.jmp("tcol")

    # rise and sink frames: the first turn frame's record, k rows lower, cut at the waterline
    a.label("rcol")
    a.ldmd(0x11, 0x10, ireg=1, bank1=False)                          # ybot, ytop (downwards)
    a.bit_i(0x11, 0xFF); a.jmp("rff", cc="NZ", neg=True)
    a.movrr0(0x38, 0x6A); a.movrr(0x78, 0x2A); a.ldm(0x65, 0x65, ireg=0)   # the cut
    a.movrr(0x6A, 0x38); a.movrr0(0x2A, 0x78)
    a.ldw(0, A["T"]); a.ad(0x10, 0x48); a.ld_ro(0x62, 0x10); a.ad(0x11, 0x90); a.ld_ro(0x63, 0x11)   # 8 - b0, 7 - b1
    a.movrr(0x64, 0x39); a.movrr0(0x38, 0x64); mov11(a, 0x78, 0x79); a.adw(0, 8)
    mov11(a, 0x67, 0x62); a.subrr(0x67, 0x20); a.movrr0(0x1F, 0x67)
    ldm_ro_minus(a, 0x47, 0x1F, 0x18, 0)                             # bands 7..0, kb bands lower
    a.movrr0(0x1A, 0x63); a.subrr(0x62, 0x1A); a.movrr0(0x1A, 0x62)  # IY -= nb
    a.subrr(0x64, 0x1A); a.jmp("r1", cc="C", neg=True); a.sb(0x79, 1)
    a.label("r1"); a.movrr0(0x39, 0x64)
    a.bit_i(0x65, 0xFF); a.jmp("rnc", cc="NZ", neg=True)            # $FF: no cut
    a.bit_i(0x65, 0xFE); a.jmp("rnext", cc="NZ", neg=True)          # $FE: hidden
    a.label("rnc")
    a.bit_i(0x21, 4); a.jmp("rk4", cc="NZ"); a.didm(0x47, 0x40)     # kr more rows lower
    a.label("rk4"); a.bit_i(0x21, 2); a.jmp("rk2", cc="NZ")
    a.an(0x68, 0xFF); a.rodm(0x47, 0x40); a.an(0x68, 0xFF); a.rodm(0x47, 0x40)
    a.label("rk2"); a.bit_i(0x21, 1); a.jmp("rk1", cc="NZ"); a.an(0x68, 0xFF); a.rodm(0x47, 0x40)
    a.label("rk1")
    a.movrr(0x66, 0x10); a.addrr(0x66, 0x23); a.sb(0x66, 0x48); a.movrr0(0x10, 0x66)   # ytop + k
    a.ldw(0, A["T"])
    a.bit_i(0x65, 0xFF); a.jmp("rnocut", cc="NZ", neg=True)
    a.movrr0(0x1B, 0x65); a.ld_ro(0x6B, 0x1B); a.movrr0(0x38, 0x6B); a.ld(0x78, A["SUF"] >> 8)
    a.ldm(0x08, 0x0F, ireg=0, bank1=False); a.orm(0x40, 0x08, 8)    # rows from the cut c dark,
    a.adw(0, 0xF8); a.ldm(0x08, 0x0F, ireg=0, bank1=False); a.andm(0x40, 0x08, 8)   # from c + 1 light,
    a.adw(0, 0xF8); a.ldm(0x08, 0x0F, ireg=0, bank1=False); a.jmp("rmask")          # drawn to c + 2
    a.label("rnocut")
    a.movrr(0x66, 0x11); a.addrr(0x66, 0x23); a.sb(0x66, 0x90); a.movrr0(0x1B, 0x66)   # ybot + k
    a.ld_ro(0x6B, 0x1B); a.movrr0(0x38, 0x6B); a.ld(0x78, (A["SUF"] >> 8) + 3); a.ldm(0x08, 0x0F, ireg=0, bank1=False)
    a.label("rmask")
    a.ldw(0, A["T"]); a.ld_ro(0x6B, 0x10); a.movrr0(0x38, 0x6B); a.ld(0x78, A["NSUF"] >> 8); a.ldm(0x50, 0x57, ireg=0)
    a.orm(0x50, 0x08, 8)                                             # ~mask
    a.ldm_io(0x10, 0x17, 2, 0); a.xrm0(0x10, 0x40, 8); a.andm0(0x10, 0x50, 8); a.xrm0(0x10, 0x40, 8)
    a.stm_io(0x10, 0x17, 2, 0)
    a.jmp("rnext")
    a.label("rff"); a.adw(1, 1)
    a.movrr0(0x38, 0x6A); a.movrr(0x78, 0x2A); a.ldm(0x65, 0x65, ireg=0)   # (its cut byte)
    a.movrr(0x6A, 0x38); a.movrr0(0x2A, 0x78)
    a.label("rnext"); a.adw(2, 8); a.sb(0x69, 1); a.jmp("rcol", cc="NZ")
    a.jmp("lcd")
    # turn frames (no shift, no cuts)
    a.label("tcol")
    a.ldmd(0x11, 0x10, ireg=1, bank1=False)                          # ybot, ytop (downwards)
    a.bit_i(0x11, 0xFF); a.jmp("tff", cc="NZ", neg=True)
    a.ldw(0, A["T"]); a.ld_ro(0x60, 0x10); a.ld_ro(0x61, 0x11)       # window offsets
    a.ad(0x10, 0x48); a.ld_ro(0x62, 0x10); a.ad(0x11, 0x90); a.ld_ro(0x63, 0x11)   # 8 - b0, 7 - b1
    a.movrr(0x64, 0x39); a.movrr0(0x38, 0x64); mov11(a, 0x78, 0x79); a.adw(0, 8)
    a.movrr0(0x1F, 0x62); ldm_ro_minus(a, 0x47, 0x1F, 0x18, 0)      # bands 7..0 = the 8 bytes from IY + b0 - 7
    a.movrr0(0x1A, 0x63); a.subrr(0x62, 0x1A); a.movrr0(0x1A, 0x62)  # IY -= nb
    a.subrr(0x64, 0x1A); a.jmp("t1", cc="C", neg=True); a.sb(0x79, 1)
    a.label("t1"); a.movrr0(0x39, 0x64)
    a.movrr0(0x38, 0x60); a.ld(0x78, A["NSUF"] >> 8); a.ldm(0x50, 0x57, ireg=0)
    a.movrr0(0x38, 0x61); a.ld(0x78, (A["SUF"] >> 8) + 3); a.ldm(0x08, 0x0F, ireg=0, bank1=False)
    a.orm(0x50, 0x08, 8)                                             # ~mask
    a.ldm_io(0x10, 0x17, 2, 0); a.xrm0(0x10, 0x40, 8); a.andm0(0x10, 0x50, 8); a.xrm0(0x10, 0x40, 8)
    a.stm_io(0x10, 0x17, 2, 0)
    a.jmp("tnext")
    a.label("tff"); a.adw(1, 1)
    a.label("tnext"); a.adw(2, 8); a.sb(0x69, 1); a.jmp("tcol", cc="NZ")
    # ---- to the LCD
    a.label("lcd")
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        a.ld0(0x19, 4 * half)                                        # the band
        a.label(f"lb{half}")
        a.ldw(0, FB); a.ld(0x6F, 7); a.subrr(0x6F, 0x19); a.movrr0(0x18, 0x6F); a.ld(0x66, 3)
        a.label(f"lc{half}"); a.ld(0x67, 4)
        a.label(f"lg{half}")
        for i in range(8): a.ld_ro(0x48 + i, 0x18); a.ad(0x18, 8)
        for i in range(8): a.swp(0x48 + i)
        a.stlem(0x48, 0x4F, DAT); a.sb(0x67, 1); a.jmp(f"lg{half}", cc="NZ")
        a.sb(0x78, 0xFF); a.sb(0x66, 1); a.jmp(f"lc{half}", cc="NZ")     # the next 32 columns: a page on
        a.ad(0x19, 1); a.movrr(0x6F, 0x19); a.sb(0x6F, 4 * half + 4); a.jmp(f"lb{half}", cc="NZ")
    a.label("B")
    if stop_after is not None:
        a.ldw(1, EP + 2); a.ldm(0x42, 0x42, ireg=1); a.sb(0x42, 1); a.ldw(2, EP + 1); a.st_inc(0x42, 2)
        a.jmp("A", cc="NZ")
        a.label("halt"); a.jmp("halt")
    # pace the frame: its delay byte (from measuring it) x DUNIT cycles
    a.movrr(0x66, 0x2D); a.sb(0x66, 0); a.jmp("dl0", cc="NZ", neg=True)
    a.label("dl1"); a.ld(0x67, DINNER)
    a.label("dl2"); a.sb(0x67, 1); a.jmp("dl2", cc="NZ"); a.sb(0x66, 1); a.jmp("dl1", cc="NZ")
    a.label("dl0")
    a.ldw(1, EP + 2); a.ldm(0x42, 0x42, ireg=1); a.sb(0x42, 1); a.ldw(2, EP + 1); a.st_inc(0x42, 2)
    a.jmp("A", cc="NZ"); a.jmp("restart")


ENT = 12                                 # frame table entry


def build(name="rom-teawave", stop_after=None, delays=None):
    global NSHOW
    waves, rb, recs, shown = P.build()
    if delays is None:
        delays = open(DELAYS, "rb").read() if os.path.exists(DELAYS) and stop_after is None else bytes(len(shown))
    NSHOW = 1 if stop_after is not None else len(shown)
    t, tn, suf, nsuf, m8 = tables()
    al = Alloc()
    A = {}
    A["T"] = al.put(t, 256); A["T2"] = al.put(tn, 256); A["M8"] = al.put(m8, 256)
    A["SUF"] = al.put(suf, 256); A["NSUF"] = al.put(nsuf, 256)
    nat = lambda c: bytes(((v & 15) << 4) | (v >> 4) for v in c[::-1])                 # LCD -> natural, band 7 first
    trb = {f: turn_rec(b) for f, b in rb.items()}
    rb = {f: rev_rec(b) for f, b in rb.items()}
    wad = [al.put(b"".join(nat(w[8 * x:8 * x + 8]) for x in range(48))) for w in waves]
    tad = {f: al.put(b) + len(b) - 1 for f, b in trb.items()}
    ft = bytearray()
    for wt, inv, rf, k, cuts in shown:
        cad = al.put(cuts) if cuts else 0
        r = tad[rf]
        ft += bytes([wad[wt] & 0xFF, wad[wt] >> 8, 0xFF if inv else 0, r & 0xFF, r >> 8,
                     k, k >> 3, k & 7, cad & 0xFF, cad >> 8, 0 if cuts else 1, delays[len(ft) // ENT]])
    A["FT"] = al.put(bytes(ft))
    if stop_after is not None: A["FT"] += ENT * stop_after
    a = Asm(CODE); emit(a, A, stop_after); code = a.assemble()
    assert len(code) <= CODEMAX, len(code)
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for o in range(0x8000):
        if not any(k0 <= o < k1 for k0, k1 in extrom.KEEP): rom1[o] = 0xFF
    extrom.place(rom1, [(CODE, code)] + al.blobs)
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst, a.labels, len(code), al.left(), shown, waves, recs


def shoot(n):
    """Build a ROM that draws shown frame n once; its screen, and the model's."""
    from PIL import Image
    dst, labels, ncode, left, shown, waves, recs = build("rom-teawave-test", stop_after=n)
    shot = os.path.join(ROOT, "out", "teawave.pgm"); sc = os.path.join(ROOT, "out", "teawave.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait 1500\nscale 1\nshot {shot}\n")
    err = subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True, text=True,
                         env=dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}")).stderr
    cyc = next((int(l.split()[1]) for l in err.splitlines() if l.startswith("BENCH ")), None)
    img = (np.array(Image.open(shot)) >= 128).astype(np.uint8)[:64, :96]       # light = 1
    return img, P.draw(waves, recs, shown[n]), cyc, ncode, left


def periods(delays):
    """Build the looping ROM with these delays and measure each shown frame's period (cycles)."""
    dst, labels, ncode, left, shown, *_ = build("rom-teawave-test", delays=delays)
    sc = os.path.join(ROOT, "out", "teawave.txt"); open(sc, "w").write("wait 2500\npress AC\nwait 20000\n")
    err = subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True, text=True,
                         env=dict(os.environ, BENCH_A="8000", BENCH_B="8000", BENCH_M=f"{labels['A']:04X}")).stderr
    m = [int(l.split()[1]) for l in err.splitlines() if l.startswith("MARK")]
    d = [b - a for a, b in zip(m, m[1:])]
    assert len(d) > len(shown)
    return d[:len(shown)]


def measure():
    """Pace every frame to TARGET cycles where it can be: writes delays.bin."""
    n = len(P.build()[3])
    cost = periods(bytes(n)); unit = (periods(bytes([100] * n))[0] - cost[0]) / 100
    delays = bytes(max(0, min(255, round((TARGET - c) / unit))) for c in cost)
    got = periods(delays)
    open(DELAYS, "wb").write(delays)
    print(f"delay unit {unit:.1f} cycles; work per frame {min(cost)}..{max(cost)}; paced {min(got)}..{max(got)}; "
          f"{sum(g <= TARGET * 1.01 for g in got)} of {n} frames at 8 fps, slowest {910000 / max(got):.1f} fps")


if __name__ == "__main__" and sys.argv[1:2] == ["measure"]:
    measure()
elif __name__ == "__main__":
    for n in (int(v) for v in (sys.argv[1:] or ["30", "0", "10", "100"])):
        got, want, cyc, ncode, left = shoot(n)
        print(f"frame {n}: {int((got != want).sum())} pixels unlike the model, {cyc} cycles; code {ncode} B, ROM left {left} B")


def record_gif(path, ms=125):
    """Run the looping ROM in fxbench and keep one capture of each shown frame (in order)."""
    from PIL import Image
    dst, labels, ncode, left, shown, waves, recs = build("rom-teawave")
    rec = os.path.join(ROOT, "out", "teawave-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    sc = os.path.join(ROOT, "out", "teawave-rec.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nscale 3\nwait 300\nhold 40000\nrecord {rec} 10\npress UP\nrecord off\n")
    subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True,
                   env=dict(os.environ, BENCH_A="8000", BENCH_B="8000"))
    want = [P.draw(waves, recs, s).astype(np.uint8).tobytes() for s in shown]
    cap = {}
    for f in sorted(os.listdir(rec)):
        im = Image.open(os.path.join(rec, f)).convert("L")
        b = (np.array(im)[1::3, 1::3][:64, :96] >= 128).astype(np.uint8).tobytes()
        if b in want: cap.setdefault(b, im)
    fr = [cap[w] for w in want if w in cap]
    fr[0].save(path, save_all=True, append_images=fr[1:], duration=ms, loop=0)
    return len(fr), len(want)
