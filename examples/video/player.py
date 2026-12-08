#!/usr/bin/env python3
"""1-bit video player for the FX-8000G, in machine code from the external ROM.

The stream (codec.py) codes each frame as 95 columns of transition lists.  The
player keeps every column's list in RAM (two halves per column slot, flipped
when the column changes).  The two Huffman trees are compiled into code: each
node shifts one bit out and branches, and each leaf jumps to its symbol's
handler.  A changed column starts from its reference column's bytes and XORs a
"black from row y down" mask for each transition that moves, appears or goes.
Columns are kept twice, as 8 contiguous bytes and in the band-major frame
buffer that streams straight to the LCD.  A per-frame delay table pads every
frame to the same cycle count, so playback runs at a steady rate.

Transition rows are stored as 4y, so a mask address is SUF + 2*(4y).

    python3 examples/video/player.py VIDEO [--gif out.gif]    build out/rom-video
    python3 examples/video/check.py VIDEO [frames...]         check frames against the model
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, os.pardir, os.pardir, "tools"))
import numpy as np
from asm import Asm, CMD, DAT
import asm as ASM
import logkernel as Kn
import drawkernel as D
import codec as C

ROOT = Kn.ROOT
HOOK = 0x7138
SUF, DTAB = 0x0000, 0x0400
CODE = 0x8000                       # code must be at $1800+ (below is internal ROM)
import extrom as XR
LISTS, FB, CM = 0x4000, 0x4C00, 0x5000   # 96 column slots x 32 bytes; 8 bands x 96 bytes; 96 columns x 8 bytes
DELAY = int(os.environ.get("DELAY", "0"))


def lsym(s):
    return {'t': 65, 'a': 66}[s[0]]


def rou0(a, reg):                                # bank-0 rotate left through carry
    assert reg < 0x40
    a.buf += bytes([0xEE, ASM._byte1_for_reg(0xEE, reg) & 0x7F])


def code_tree(lengths):
    """Canonical code -> nested (child0, child1) tuples with symbols at the leaves."""
    root = [None, None]
    for sym, (c, l) in C.canonical(lengths).items():
        n = root
        for i in range(l):
            b = (c >> (l - 1 - i)) & 1
            if i == l - 1: n[b] = ('leaf', sym)
            else:
                if n[b] is None: n[b] = [None, None]
                n = n[b]
    return root


def emit_tree(a, lengths, leaf, tag):
    """The decode tree as code: per node, shift a bit out of BIT (refilling when the
    marker leaves it zero), branch on it; a leaf runs leaf(a, symbol)."""
    L = Kn.L
    def node(n):
        if n[0] == 'leaf': leaf(a, n[1]); return
        one = L(tag)
        a.biu(BIT)
        a.buf += bytes([0x6C, 0, 0]); a.fixups.append((len(a.buf) - 3, "refill"))   # CAL refill if Z
        a.jmp(one, cc="C")
        node(n[0])
        a.label(one)
        node(n[1])
    node(code_tree(lengths))


def lcdbyte(bits8):
    v = 0
    for w in range(8):
        if bits8[w]: v |= (0x8 >> (w % 4)) << (4 * (w // 4))
    return v


def suf_table():
    out = bytearray()
    for y in range(64):
        col = [1 if y <= r < C.H else 0 for r in range(64)]
        out += bytes(lcdbyte(col[8 * b:8 * b + 8]) for b in range(8))
    return bytes(out)


def model_screen(lists):
    img = np.zeros((64, 96), np.uint8)
    for x, tr in enumerate(lists):
        img[:C.H, x] = C.render(tr)
    return img


# bank 1
BIT, CNT, PLO, PHI, V, X, SLO, SHI = 0x50, 0x51, 0x52, 0x53, 0x54, 0x55, 0x56, 0x57
T1, T2, LAST, FLO, FHI, T4, NLO, NHI = 0x58, 0x59, 0x5A, 0x5B, 0x5C, 0x5D, 0x5E, 0x5F
T3, DLO, DHI, CLO, CHI = 0x51, 0x60, 0x61, 0x62, 0x63
K8 = 0x1A                                        # K8/K8+1 = 8, 0
# bank 0
O, W0, B0, B1, K32 = 0x00, 0x10, 0x11, 0x12, 0x16     # K32/K32+1 = 32, 0


def i_from(a, ireg, lo, hi):
    """I<ireg> <- bank-1 pair lo/hi."""
    a.movrr0(0x38 + ireg, lo); a.movrr0(B0, hi); a.movrr(0x78 + ireg, B0)


def i_to(a, ireg, lo, hi):
    a.movrr(lo, 0x38 + ireg); a.movrr0(B0, 0x78 + ireg); a.movrr(hi, B0)


def mov11(a, dst, src):                           # bank1 <- bank1
    a.movrr0(B0, src); a.movrr(dst, B0)


def emit(nfr, regions, lL, lD, stop_after=None, delays=None):
    a = Asm(CODE)
    L = Kn.L
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ld0(K32, 32); a.ld0(K32 + 1, 0); a.ld0(K8, 8); a.ld0(K8 + 1, 0)
    if stop_after is not None: a.ld(0x76, stop_after & 0xFF); a.ld(0x75, stop_after >> 8)
    a.label("restart")
    # lists: sentinel in both halves, which (+15) = 0; frame buffer = 0
    a.ldw(2, LISTS - 1); a.ld(T1, 96)
    a.label("clr")
    a.st_imm(2, 0xFF, "inc"); a.adw(2, 15); a.st_imm(2, 0, "w")
    a.st_imm(2, 0xFF, "inc"); a.adw(2, 15)
    a.sb(T1, 1); a.jmp("clr", cc="NZ")
    a.ldw(2, FB - 1); a.ld(T1, 0); a.ld(T2, 7)
    a.label("clf"); a.st_imm(2, 0, "inc"); a.sb(T1, 1); a.jmp("clf", cc="NZ")
    a.sb(T2, 1); a.jmp("clf", cc="NZ")
    s0 = regions[0][0]
    a.ld(PLO, s0 & 0xFF); a.ld(PHI, s0 >> 8); a.ld(BIT, 0)
    a.ld(FLO, nfr & 0xFF); a.ld(FHI, nfr >> 8)
    if delays: a.ld(DLO, DTAB & 0xFF); a.ld(DHI, DTAB >> 8)

    a.label("frame")
    a.label("A")
    a.ld(X, 0); a.ld(SLO, LISTS & 0xFF); a.ld(SHI, LISTS >> 8)
    a.ld(CLO, CM & 0xFF); a.ld(CHI, CM >> 8)

    def colio(op, xreg):
        """Column bytes $08-$0F <-> frame buffer column (I2 = FB + xreg)."""
        a.movrr0(0x3A, xreg); a.ld(0x7A, FB >> 8)
        for k in range(8):
            if k in (3, 6): a.adw(2, 144); a.adw(2, 144)
            op(0x08 + k, 2, [0, 96, 192][k % 3] if k < 6 else [0, 96][k - 6])

    a.label("col")
    def lleaf(a, s):
        if s[0] == 'T': a.ld(V, s[1]); a.jmp("trun")
        elif s[0] == 'A': a.ld(V, s[1]); a.jmp("arun")
        else: v = lsym(s); a.ld(V, v); a.ld(T1, v - 64); a.jmp("coded")
    emit_tree(a, lL, lleaf, "lt")
    # T run of V columns: x += V, slot += 32 V
    a.label("trun")
    a.movrr0(B0, V); a.addrr(X, B0)
    mov11(a, T1, V)
    a.label("tr")
    a.addm(SLO, K32, 2); a.addm(CLO, K8, 2)
    a.sb(T1, 1); a.jmp("tr", cc="NZ")
    a.jmp("next")

    a.label("arun")                                         # V columns, each a copy of its left
    i_from(a, 0, CLO, CHI); a.sbw(0, 8); a.ldm(0x08, 0x0F, ireg=0, bank1=False)
    i_from(a, 2, SLO, SHI); i_from(a, 1, SLO, SHI); a.sbw(1, 32)
    a.ld_io(B0, 2, 17, minus=True)                          # which(x-1)
    a.an0(B0, 0xFF); a.jmp("arl", cc="NZ", neg=True)
    a.adw(1, 16)
    a.label("arl")
    i_from(a, 2, SLO, SHI)
    a.ld_io(W0, 2, 15)
    a.ld(T2, 16); a.subrr(T2, W0); a.movrr0(B1, T2)
    a.st_io(B1, 2, 15)
    a.an0(B1, 0xFF); a.jmp("ar0", cc="NZ", neg=True)
    a.adw(2, 16)
    a.label("ar0")
    i_to(a, 2, NLO, NHI); a.sbw(2, 1)
    a.label("acp")
    a.ldm(0x68, 0x6F, ireg=1, bank1=True); a.ldm(0x70, 0x74, ireg=1, bank1=True)   # whole list, 13 bytes
    a.stm(0x68, 0x6F, ireg=2, bank1=True); a.stm(0x70, 0x74, ireg=2, bank1=True)
    i_from(a, 1, NLO, NHI)                                  # this list is the next one's left
    colio(a.st_io, X)
    i_from(a, 0, CLO, CHI); a.sbw(0, 1); a.stm(0x08, 0x0F, ireg=0, bank1=False)
    a.addm(SLO, K32, 2); a.addm(CLO, K8, 2)
    a.sb(X, 0xFF)
    a.sb(V, 1); a.jmp("arl", cc="NZ")
    a.jmp("next")

    a.label("coded")                                        # T1 = 1 't', 2 'a'
    i_from(a, 2, SLO, SHI)
    a.ld_io(W0, 2, 15)                                      # which half holds the old list
    a.ld(T2, 16); a.subrr(T2, W0); a.movrr0(B1, T2)        # B1 = new half
    a.st_io(B1, 2, 15)
    i_from(a, 1, SLO, SHI)                                  # reference list -> I1
    a.sb(T1, 1); a.jmp("rleft", cc="NZ")                    # 'a'
    a.an0(W0, 0xFF); a.jmp("rt", cc="NZ", neg=True)        # 't': slot + which
    a.adw(1, 16)
    a.label("rt")
    a.jmp("rdone")
    a.label("rleft")                                        # slot - 32 + which(x-1)
    a.ld_io(B0, 2, 17, minus=True)
    a.sbw(1, 32)
    a.an0(B0, 0xFF); a.jmp("rl1", cc="NZ", neg=True)
    a.adw(1, 16)
    a.label("rl1")
    a.label("rdone")
    # output -> I2 (pre-increment)
    a.an0(B1, 0xFF); a.jmp("o0", cc="NZ", neg=True)
    a.adw(2, 16)
    a.label("o0")
    a.sbw(2, 1)
    i_from(a, 0, CLO, CHI)                                  # start from the reference column's bytes
    mov11(a, T1, V); a.sb(T1, 65); a.jmp("cm", cc="NZ", neg=True)
    a.sbw(0, 8)
    a.label("cm")
    a.ldm(0x08, 0x0F, ireg=0, bank1=False)

    def xmask(r):
        """column bytes ^= mask of transition r (4y, bank 1; clobbered); keeps I1, I2."""
        hi, go = L("xh"), L("xg")
        a.biu(r); a.jmp(hi, cc="C")
        a.ld(0x78, SUF >> 8); a.jmp(go)
        a.label(hi); a.ld(0x78, (SUF >> 8) + 1)
        a.label(go); a.movrr0(0x38, r)
        a.ldm(0x48, 0x4F, ireg=0, bank1=True)
        a.xrm0(0x08, 0x48, 8)

    a.label("edit")
    a.ld(LAST, 0xFC)
    a.label("ed")
    def dleaf(a, s):
        if s[0] == 'end': a.jmp("dend")
        elif s[0] == 'skip': a.jmp("skip")
        elif s[0] == 'd' and s[1] == 0: a.jmp("d0")
        elif s[0] == 'd': a.ld(T2, (4 * s[1]) & 0xFF); a.jmp("dnz")
        else: a.ld(T2, 4 * s[1] + 4); a.jmp("isn")
    emit_tree(a, lD, dleaf, "dt")
    a.label("dend")
    a.ld(T1, 0xFF); a.st_inc(T1, 2)                        # end: the rest of the reference goes
    a.label("rest")
    a.ldm(T1, T1, ireg=1, bank1=True)
    a.bit_i(T1, 0xFF); a.jmp("store", cc="NZ", neg=True)
    xmask(T1); a.jmp("rest")
    a.label("skip")
    a.ldm(T1, T1, ireg=1, bank1=True); xmask(T1); a.jmp("ed")
    a.label("d0")                                           # same place: nothing to draw
    a.ldm(T1, T1, ireg=1, bank1=True)
    mov11(a, LAST, T1); a.st_inc(T1, 2); a.jmp("ed")
    a.label("dnz")                                          # moved by T2
    a.ldm(T1, T1, ireg=1, bank1=True)
    mov11(a, T3, T1); xmask(T3)
    a.movrr0(B0, T2); a.addrr(T1, B0)
    mov11(a, LAST, T1); a.st_inc(T1, 2)
    xmask(T1); a.jmp("ed")
    a.label("isn")                                          # new: LAST + T2
    mov11(a, T1, LAST)
    a.movrr0(B0, T2); a.addrr(T1, B0)
    mov11(a, LAST, T1); a.st_inc(T1, 2)
    xmask(T1); a.jmp("ed")

    a.label("store")
    colio(a.st_io, X)
    i_from(a, 0, CLO, CHI); a.sbw(0, 1); a.stm(0x08, 0x0F, ireg=0, bank1=False)
    a.addm(SLO, K32, 2); a.addm(CLO, K8, 2)
    a.sb(X, 0xFF)                                           # x += 1
    a.label("next")
    mov11(a, T1, X); a.sb(T1, C.W)
    a.jmp("col", cc="C")

    a.ldw(0, FB)                                            # frame buffer -> LCD
    for bank in (0, 1):
        D.gfx_cmd(a, bank)
        for _ in range(48):                                 # unrolled: ROM is plentiful, cycles are not
            a.ldm(0x48, 0x4F, ireg=0, bank1=True)
            a.stlem(0x48, 0x4F, DAT)
    a.label("B")
    if delays:                                              # this frame's padding: n x 256 + m loop turns
        i_from(a, 0, DLO, DHI); a.ldm(T1, T2, ireg=0, bank1=True); i_to(a, 0, DLO, DHI)
        a.label("dl"); a.sb(T2, 1); a.jmp("dl", cc="C", neg=True)
        a.sb(T1, 1); a.jmp("dl", cc="C", neg=True)
    if stop_after is not None:
        a.sb(0x76, 1); a.jmp("go", cc="C", neg=True); a.sb(0x75, 1); a.jmp("halt", cc="C")
        a.label("go")
    a.sb(FLO, 1); a.jmp("fz", cc="C", neg=True); a.sb(FHI, 1)
    a.label("fz")
    mov11(a, T1, FLO); a.movrr0(B0, FHI); a.orrr(T1, B0); a.an(T1, 0xFF)
    a.jmp("frame", cc="NZ")
    a.jmp("restart")
    a.label("halt"); a.jmp("halt")

    a.label("refill")                                       # next stream byte -> BIT
    i_from(a, 0, PLO, PHI)
    a.ldm(BIT, BIT, ireg=0, bank1=True)
    i_to(a, 0, PLO, PHI)
    for (e, s) in [(regions[i][1], regions[i + 1][0]) for i in range(len(regions) - 1)]:
        sk = L("hop")
        mov11(a, T4, PLO); a.sb(T4, e & 0xFF); a.jmp(sk, cc="NZ")
        mov11(a, T4, PHI); a.sb(T4, e >> 8); a.jmp(sk, cc="NZ")
        a.ld(PLO, s & 0xFF); a.ld(PHI, s >> 8)
        a.label(sk)
    a.stc(T4); a.rou(BIT)
    a.rtn()
    return a


def layout(code_len, nstream, start):
    """Stream regions (CPU addresses) in the blanked external ROM: everything below
    $4000 after the tables, then the high window after the code."""
    regs = [(start, 0x4000), (CODE + code_len, XR.high_free()[0][1])] + XR.high_free()[1:]
    out, left = [], nstream
    for s, e in regs:
        if left > 0: out.append((s, e)); left -= e - s
    assert left <= 0, f"stream {nstream} bytes does not fit"
    return out


def build(frames, tol=2, stop_after=None, enc=None, delays=None):
    """delays: per frame (hi, lo) padding loop counts, or None for none."""
    nfr = len(frames)
    syms, dec, lL, lD = enc or C.encode(frames, tol)
    assert max(len(c) for d in dec for c in d) <= 12, "a column list must fit 13 bytes with its end mark"
    bits = C.bitstream(syms, lL, lD)
    bits += [0] * (-len(bits) % 8)
    stream = bytes(int("".join(map(str, bits[i:i + 8])), 2) for i in range(0, len(bits), 8))
    dtab = bytes(v for d in delays for v in d) if delays else b""
    s0 = DTAB + len(dtab)
    n0 = 0
    while True:                                            # the code size and the stream's regions settle
        n1 = len(emit(nfr, layout(n0, len(stream), s0), lL, lD, stop_after, delays).assemble())
        if n1 == n0: break
        n0 = n1
    regions = layout(n0, len(stream), s0)
    a = emit(nfr, regions, lL, lD, stop_after, delays)
    code = a.assemble(); assert len(code) == n0
    dst = os.path.join(ROOT, "out", "rom-video"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    XR.wipe(rom1)
    blobs = [(SUF, suf_table()), (CODE, code)] + ([(DTAB, dtab)] if dtab else [])
    p = 0
    for s, e in regions:
        if p < len(stream): blobs.append((s, stream[p:p + e - s])); p += e - s
    XR.place(rom1, blobs)
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    total = (0x4000 - DTAB) + sum(e - s for s, e in XR.high_free()) - len(code)
    free = total - len(stream) - len(dtab)
    return a.labels, dst, len(code), len(stream), free, dec


def marks(frames, enc, n, delays):
    """Emulator cycle stamps at the start of frames 0..n (builds out/rom-video)."""
    import subprocess
    labels, dst, *_ = build(frames, stop_after=n, enc=enc, delays=delays)
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}",
               BENCH_M=f"{labels['A']:04X}")
    sc = os.path.join(ROOT, "out", "video.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait {1000 + n * 120}\n")
    err = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc],
                         capture_output=True, text=True, env=env).stderr
    return np.array([int(l.split()[1]) for l in err.splitlines() if l.startswith("MARK ")])


def pace(frames, enc, period):
    """Per-frame delay counts so that every frame starts on a multiple of period cycles
    (one pass to time the frames without padding; the loop is 20 cycles a count)."""
    nfr = len(frames)
    m = marks(frames, enc, nfr + 1, [(0, 0)] * nfr)          # through the restart
    dur = np.diff(m)[:nfr]
    late = 0.0                                             # overrun carried round the loop
    for _ in range(3):
        delays, t = [], late
        for k, d in enumerate(dur):
            pad = max(0, int(round(((k + 1) * period - (t + d)) / 20)))
            pad = min(pad, 255 * 257)
            hi, lo = divmod(pad, 257); lo = min(lo, 255)  # hi*5140 + lo*20 = (257 hi + lo) * 20
            delays.append((hi, lo)); t += d + 20 * (257 * hi + lo)
        late = max(0.0, t - nfr * period)
    return delays, dur


if __name__ == "__main__":
    import argparse, subprocess, glob
    from PIL import Image
    import badapple as BA
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video"); ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--seconds", type=float, default=30); ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--tol", type=int, default=2)
    ap.add_argument("--budget", type=int, default=86000, help="encoder cycle budget per frame")
    ap.add_argument("--gif", help="record the emulator's screen to this GIF")
    o = ap.parse_args()
    frames = BA.frames(o.video, o.fps, o.start, o.seconds)[:, :C.H, :C.W]
    period = 910000 / o.fps
    enc = C.encode(frames, o.tol, budget=o.budget)
    delays, dur = pace(frames, enc, period)
    labels, dst, cs, ss, free, dec = build(frames, enc=enc, delays=delays)
    print(f"{len(frames)} frames at {o.fps:g} fps: code {cs} bytes, stream {ss} bytes, "
          f"{free} bytes of ROM left; unpadded frames {dur.mean():.0f} cycles mean, {dur.max()} max")
    if o.gif:
        rec = os.path.join(ROOT, "out", "video-rec")
        os.makedirs(rec, exist_ok=True)
        for f in glob.glob(os.path.join(rec, "*.pgm")): os.remove(f)
        sc = os.path.join(ROOT, "out", "video-rec.txt")
        ms = int(1000 / o.fps)
        open(sc, "w").write(f"wait 2500\npress AC\nscale 1\nrecord {rec} {ms} {labels['B']:04X}\n"
                            f"wait {int(sum(np.maximum(dur, period)) / 910 + 2000)}\nrecord off\n")
        subprocess.run([os.path.join(ROOT, "build/fxrun"), "-d", dst, sc], check=True)
        ims = [Image.open(f).convert("L").point(lambda v: 40 if v < 128 else 200)
               .resize((3 * 96, 3 * 64), Image.NEAREST) for f in sorted(glob.glob(os.path.join(rec, "*.pgm")))]
        ims[0].save(o.gif, save_all=True, append_images=ims[1:], duration=ms, loop=0)
        print(f"recorded {len(ims)} frames -> {o.gif}")
