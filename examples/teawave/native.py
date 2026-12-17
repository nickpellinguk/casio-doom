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
DELAY = int(os.environ.get("DELAY", "0"))
CODEMAX = 0xA00                          # room kept for the code at $8000


def rev_suf(y):
    """Rows >= y set, as 8 natural bytes, band 7 first (so ldm puts band 0 in the top register)."""
    col = [1 if r >= y else 0 for r in range(64)]
    nat = [sum(0x80 >> i for i in range(8) if col[8 * b + i]) for b in range(8)]
    return bytes(nat[::-1])


def tables():
    t = bytes(sum(P.BIT[i] for i in range(8) if v & (0x80 >> i)) for v in range(256))   # natural -> LCD
    tn = bytes(0xFF ^ x for x in t)                                                       # natural mask -> ~LCD
    suf = b"".join(rev_suf(y) for y in range(72))
    nsuf = bytes(0xFF ^ x for x in suf)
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
    a.ldm(0x40, 0x47, ireg=0); a.ldm(0x48, 0x49, ireg=0)              # wlo whi inv rlo rhi k kb kr clo chi
    a.movrr(0x60, 0x38); a.movrr0(0x1E, 0x78); a.movrr(0x61, 0x1E)
    a.ldw(2, EP - 1); a.st_inc(0x60, 2); a.st_inc(0x61, 2)
    a.movrr0(0x23, 0x45); a.movrr0(0x20, 0x46); a.movrr0(0x21, 0x47)  # k, kb, kr (bank 0)
    mov11(a, 0x6A, 0x48); a.movrr0(0x2A, 0x49)                      # cut pointer: lo bank 1, hi bank 0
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
    a.ldm(0x60, 0x61, ireg=1)                                        # x0, ncols
    mov11(a, 0x69, 0x61)                                             # columns left
    a.ldw(0, A["M8"]); a.movrr0(0x18, 0x60); a.ld_ro(0x62, 0x18); a.ad(0x18, 0x80); a.ld_ro(0x63, 0x18)
    a.movrr0(0x3A, 0x62); a.sb(0x63, (-(FB >> 8)) & 0xFF); mov11(a, 0x7A, 0x63)   # IZ = FB + 8 x0

    a.label("col")
    a.ldm(0x60, 0x60, ireg=1)                                        # ytop
    a.movrr0(0x38, 0x6A); a.movrr(0x78, 0x2A); a.ldm(0x61, 0x61, ireg=0)   # cut
    a.movrr(0x6A, 0x38); a.movrr0(0x2A, 0x78)
    mov11(a, 0x6F, 0x60); a.sb(0x6F, 0xFF); a.jmp("cnext8", cc="NZ", neg=True)   # $FF: nothing here
    a.ldm(0x62, 0x62, ireg=1)                                        # ybot
    # nb = (ybot >> 3) - (ytop >> 3) + 1; b0 = ytop >> 3 (bank 0 $19)
    for src, dst in ((0x60, 0x63), (0x62, 0x64)):
        mov11(a, dst, src)
        for _ in range(3): a.an(dst, 0xFF); a.rodm(dst, dst)
    a.movrr0(0x19, 0x63); a.subrr(0x64, 0x19); a.sb(0x64, 0xFF)
    mov11(a, 0x6F, 0x61); a.sb(0x6F, 0xFE); a.jmp("chide", cc="NZ", neg=True)
    # the column's bytes into CB (band j at CB + 7 - j), then into $00-$07
    a.ldw(0, CB - 9); a.stm(Z, Z + 7, ireg=0); a.stm(Z, Z + 7, ireg=0)
    a.ld(0x65, (CB + 8) & 0xFF); a.subrr(0x65, 0x19); a.subrr(0x65, 0x20)
    a.movrr0(0x38, 0x65); a.ld(0x78, CB >> 8)
    a.label("ccp"); a.ldm(0x66, 0x66, ireg=1); a.stmd(0x66, 0x66, ireg=0); a.sb(0x64, 1); a.jmp("ccp", cc="NZ")
    a.ldw(0, CB); a.ldm(0x00, 0x07, ireg=0, bank1=False)
    a.movrr(0x67, 0x21); a.sb(0x67, 0); a.jmp("csh0", cc="NZ", neg=True)
    a.label("csh"); a.an(0x68, 0xFF); a.rodm(0x07, 0x00); a.sb(0x67, 1); a.jmp("csh", cc="NZ")
    a.label("csh0")
    a.addrr(0x60, 0x23)                                              # ytop += k

    def entry(idx, base, dst, bank1):
        a.ldw(0, A["M8"]); a.movrr0(0x18, idx); a.ld_ro(0x6B, 0x18); a.ad(0x18, 0x80); a.ld_ro(0x6C, 0x18)
        assert base & 0xFF == 0
        a.movrr0(0x38, 0x6B); a.sb(0x6C, (-(base >> 8)) & 0xFF); mov11(a, 0x78, 0x6C)
        a.ldm(dst, dst + 7, ireg=0, bank1=bank1)

    mov11(a, 0x6F, 0x61); a.sb(0x6F, 0xFF); a.jmp("cnocut", cc="NZ", neg=True)
    entry(0x61, A["NSUF"], 0x50, True); a.andm0(0x00, 0x50, 8)      # keep rows above the cut
    entry(0x61, A["SUF"], 0x50, True)
    mov11(a, 0x6E, 0x61); a.sb(0x6E, 0xFF)                           # cut + 1
    entry(0x6E, A["NSUF"], 0x08, False); a.andm(0x50, 0x08, 8); a.orm0(0x00, 0x50, 8)   # the cut row dark
    a.sb(0x6E, 0xFE); a.jmp("cmask")                                 # end = cut + 3
    a.label("cnocut")
    mov11(a, 0x6E, 0x62); a.addrr(0x6E, 0x23); a.sb(0x6E, 0xFF)      # end = ybot + k + 1
    a.label("cmask")
    entry(0x60, A["SUF"], 0x08, False); entry(0x6E, A["NSUF"], 0x50, True); a.andm0(0x08, 0x50, 8)
    a.ldw(0, A["T"])
    for j in range(8): a.ld_ro(0x48 + j, 0x07 - j)
    a.ldw(0, A["TN"])
    for j in range(8): a.ld_ro(0x58 + j, 0x0F - j)
    a.ldm(0x10, 0x17, ireg=2, bank1=False); a.andm0(0x10, 0x58, 8); a.orm0(0x10, 0x48, 8)
    a.sbw(2, 9); a.stm(0x10, 0x17, ireg=2, bank1=False); a.adw(2, 1)
    a.jmp("cnext")
    a.label("chide")                                                 # skip its bytes
    a.label("chl"); a.ldm(0x66, 0x66, ireg=1); a.sb(0x64, 1); a.jmp("chl", cc="NZ")
    a.label("cnext8"); a.adw(2, 8)
    a.label("cnext"); a.sb(0x69, 1); a.jmp("col", cc="NZ")
    # ---- to the LCD
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        a.ld0(0x19, 4 * half)                                        # the band
        a.label(f"lb{half}")
        a.ldw(0, FB); a.movrr(0x6F, 0x19); a.movrr0(0x18, 0x6F); a.ld(0x66, 3)
        a.label(f"lc{half}"); a.ld(0x67, 4)
        a.label(f"lg{half}")
        for i in range(8): a.ld_ro(0x48 + i, 0x18); a.ad(0x18, 8)
        a.stlem(0x48, 0x4F, DAT); a.sb(0x67, 1); a.jmp(f"lg{half}", cc="NZ")
        a.sb(0x78, 0xFF); a.sb(0x66, 1); a.jmp(f"lc{half}", cc="NZ")     # the next 32 columns: a page on
        a.ad(0x19, 1); a.movrr(0x6F, 0x19); a.sb(0x6F, 4 * half + 4); a.jmp(f"lb{half}", cc="NZ")
    a.label("B")
    if stop_after is not None:
        a.ldw(1, EP + 2); a.ldm(0x42, 0x42, ireg=1); a.sb(0x42, 1); a.ldw(2, EP + 1); a.st_inc(0x42, 2)
        a.jmp("A", cc="NZ")
        a.label("halt"); a.jmp("halt")
    if DELAY:
        a.ld(0x66, DELAY >> 8 or 1); a.label("dl1"); a.ld(0x67, DELAY & 0xFF or 1)
        a.label("dl2"); a.sb(0x67, 1); a.jmp("dl2", cc="NZ"); a.sb(0x66, 1); a.jmp("dl1", cc="NZ")
    a.ldw(1, EP + 2); a.ldm(0x42, 0x42, ireg=1); a.sb(0x42, 1); a.ldw(2, EP + 1); a.st_inc(0x42, 2)
    a.jmp("A", cc="NZ"); a.jmp("restart")


def build(name="rom-teawave", stop_after=None):
    global NSHOW
    waves, rb, recs, shown = P.build()
    NSHOW = 1 if stop_after is not None else len(shown)
    t, tn, suf, nsuf, m8 = tables()
    al = Alloc()
    A = {}
    A["T"] = al.put(t, 256); A["TN"] = al.put(tn, 256); A["M8"] = al.put(m8, 256)
    A["SUF"] = al.put(suf, 256); A["NSUF"] = al.put(nsuf, 256)
    wad = [al.put(w) for w in waves]
    rad = {f: al.put(b) for f, b in rb.items()}
    ff = al.put(bytes([0xFF]) * 128)
    ft = bytearray()
    for wt, inv, rf, k, cuts in shown:
        cad = al.put(cuts) if cuts else ff
        ft += bytes([wad[wt] & 0xFF, wad[wt] >> 8, 0xFF if inv else 0, rad[rf] & 0xFF, rad[rf] >> 8,
                     k, k >> 3, k & 7, cad & 0xFF, cad >> 8])
    A["FT"] = al.put(bytes(ft))
    if stop_after is not None: A["FT"] += 10 * stop_after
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


if __name__ == "__main__":
    for n in (int(v) for v in (sys.argv[1:] or ["30", "0", "10", "100"])):
        got, want, cyc, ncode, left = shoot(n)
        print(f"frame {n}: {int((got != want).sum())} pixels unlike the model, {cyc} cycles; code {ncode} B, ROM left {left} B")
