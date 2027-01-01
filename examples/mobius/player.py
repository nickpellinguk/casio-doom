#!/usr/bin/env python3
"""The Moebius strip and the Klein bottle on the calculator: a stored loop, played back.

Per frame the ROM holds only the bottle: its difference from the background frame under it (the strip's four-frame
cycle), as edge flags for an XOR fill along the rows, coded as runs (gap, count, count bytes; (255, 0) skips 255;
(0, 0) ends). The calculator unpacks the runs into a linear 768-byte buffer (8 bands of 96 columns, a byte per column,
the LCD's bit order), then sends the frame in one pass: per group of 8 columns, the running XOR along the rows,
XORed with the background's bytes, to the LCD; the buffer is cleared behind it. Paced to FPS.

    python3 examples/mobius/player.py         # build out/rom-mobius, check frames against the model, time them
    python3 examples/mobius/player.py gif     # ... and record mobius.gif on the emulator
"""
import math, os, sys, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../.."))
sys.path[:0] = [HERE, os.path.join(ROOT, "tools")]
import numpy as np
from asm import Asm, CMD, DAT
import extrom as XR
import model as M

CODE = 0x8000
HOOK = 0x7138
FPS = 12
BUF = 0x5000                      # RAM: the edge-flag buffer, 768 bytes
PTR = 0x5400                      # RAM: the write pointer (2), the frame number (1), frames left for a test stop (1)
NFR = M.NFR


def lcdbit(k): return 1 << (3 - k) if k < 4 else 1 << (11 - k)


def to_bytes(img):
    """96x64 booleans (True = black) -> 768 bytes, band by band, a byte per column in the LCD's bit order."""
    out = np.zeros((8, 96), np.uint8)
    for b in range(8):
        for k in range(8):
            out[b] |= img[8 * b + k].astype(np.uint8) * lcdbit(k)
    return out.flatten()


def flags(img):
    """Edge flags for an XOR fill along the rows: each byte XOR its left neighbour (0 left of column 0)."""
    b = to_bytes(img).reshape(8, 96)
    return (b ^ np.concatenate([np.zeros((8, 1), np.uint8), b[:, :-1]], 1)).flatten()


def runs(e):
    out = bytearray(); i = 0
    while True:
        j = i
        while j < len(e) and e[j] == 0: j += 1
        if j >= len(e): break
        k = j
        while k < len(e) and e[k] != 0 and k - j < 255: k += 1
        g = j - i
        while g > 255: out += bytes([255, 0]); g -= 255
        out += bytes([g, k - j]) + bytes(e[j:k]); i = k
    return bytes(out + b"\0\0")


def unruns(s):
    """The decoder, in Python: checks the coding."""
    e = np.zeros(768, np.uint8); p = 0; i = 0
    while True:
        g, n = s[i], s[i + 1]; i += 2
        if g == 0 and n == 0: return e
        p += g; e[p:p + n] = list(s[i:i + n]); i += n; p += n


def data():
    bgs = [M.despeckle(M.splat(*M.mobius(k), 3, M.BGZOOM)[0]) for k in range(M.BGN)]
    frs = [M.frame(f) for f in range(NFR)]
    st = []
    for f, fr in enumerate(frs):
        s = runs(flags(fr ^ bgs[f % M.BGN]))
        assert (unruns(s) == flags(fr ^ bgs[f % M.BGN])).all()
        st.append(s)
    return [bytes(to_bytes(b)) for b in bgs], st, frs


def emit(a, bgaddr, ftab, delay, halt):
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ldm_fill(0x70, 0x77, 0); a.ldw(2, BUF - 1); a.ld(0x47, 96)
    a.label("cl"); a.stm(0x70, 0x77, ireg=2); a.sb(0x47, 1); a.jmp("cl", cc="NZ")     # the buffer clear
    a.ld(0x40, 0); a.ld(0x41, halt or 0); a.ldw(2, PTR + 1); a.stm(0x40, 0x41, ireg=2)   # frame 0
    a.label("A")
    # the frame's runs: IY = FTAB[f]
    a.ldw(1, PTR + 2); a.ldm(0x44, 0x44, ireg=1); a.movrr0(0x16, 0x44); a.biu(0x16)
    a.ldw(1, ftab); a.ld_ro(0x4A, 0x16, ireg=1); a.ad(0x16, 1); a.ld_ro(0x4B, 0x16, ireg=1)
    a.movrr0(0x39, 0x4A); a.movrr0(0x1D, 0x4B); a.movrr(0x79, 0x1D)
    a.ld(0x60, (BUF - 1) & 0xFF); a.ld(0x61, (BUF - 1) >> 8)                       # P: the byte before the next
    a.label("r")
    a.ldm(0x40, 0x41, ireg=1)                                                     # gap, count
    a.movrr0(0x00, 0x40); a.ld0(0x01, 0); a.addm(0x60, 0x00, 2)                   # P += gap
    a.movrr0(0x1D, 0x41); a.movrr(0x42, 0x1D); a.an(0x42, 0xFF); a.jmp("r0", cc="NZ", neg=True)
    a.movrr0(0x3A, 0x60); a.movrr0(0x1D, 0x61); a.movrr(0x7A, 0x1D)              # IZ = P
    a.movrr0(0x00, 0x42); a.addm(0x60, 0x00, 2)                                   # P += count
    a.label("c"); a.ldm(0x50, 0x50, ireg=1); a.stm(0x50, 0x50, ireg=2); a.sb(0x42, 1); a.jmp("c", cc="NZ")
    a.jmp("r")
    a.label("r0")                                                                 # count 0: a skip, or the end
    a.an(0x40, 0xFF); a.jmp("r", cc="NZ")
    # show: IX the buffer, IY the background frame, IZ the clear, one behind IX
    a.ldw(1, PTR + 2); a.ldm(0x44, 0x44, ireg=1); a.movrr0(0x16, 0x44); a.an0(0x16, M.BGN - 1); a.biu(0x16)
    a.ldw(1, bgaddr); a.ld_ro(0x4A, 0x16, ireg=1); a.ad(0x16, 1); a.ld_ro(0x4B, 0x16, ireg=1)
    a.movrr0(0x39, 0x4A); a.movrr0(0x1D, 0x4B); a.movrr(0x79, 0x1D)
    a.ldw(0, BUF); a.ldw(2, BUF - 1); a.ldm_fill(0x70, 0x77, 0)
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        a.ld(0x46, 4)
        a.label(f"sb{half}"); a.ld(0x47, 12); a.ld0(0x30, 0)
        a.label(f"sg{half}")
        a.ldm(0x48, 0x4F, ireg=0)
        a.xorrr(0x48, 0x30)
        for k in range(7): a.movrr0(0x31, 0x48 + k); a.xorrr(0x49 + k, 0x31)
        a.movrr0(0x30, 0x4F)
        a.ldm(0x08, 0x0F, ireg=1, bank1=False); a.xrm(0x48, 0x08, 8)              # the background
        a.stlem(0x48, 0x4F, DAT); a.stm(0x70, 0x77, ireg=2)
        a.sb(0x47, 1); a.jmp(f"sg{half}", cc="NZ")
        a.sb(0x46, 1); a.jmp(f"sb{half}", cc="NZ")
    a.label("B")
    if delay:
        a.ld(0x50, delay); a.label("dl"); a.ld(0x51, 0); a.label("di"); a.sb(0x51, 1); a.jmp("di", cc="NZ")
        a.sb(0x50, 1); a.jmp("dl", cc="NZ")
    if halt:
        a.ldw(1, PTR + 3); a.ldm(0x48, 0x48, ireg=1); a.sb(0x48, 1); a.ldw(2, PTR + 2); a.stm(0x48, 0x48, ireg=2)
        a.label("H"); a.jmp("H", cc="NZ", neg=True)
    a.ldw(1, PTR + 2); a.ldm(0x44, 0x44, ireg=1); a.sb(0x44, 0xFF)               # next frame, round the loop
    a.movrr0(0x1D, 0x44); a.movrr(0x45, 0x1D); a.xr(0x45, NFR); a.jmp("nw", cc="NZ"); a.ld(0x44, 0)
    a.label("nw"); a.ldw(2, PTR + 1); a.stm(0x44, 0x44, ireg=2)
    a.jmp("A")


_DATA = None


def build(delay=0, start=0, halt=0, name="rom-mobius"):
    """start: the loop begins at that frame (for checks); halt: stop after showing that many frames."""
    global _DATA
    if _DATA is None: _DATA = data()
    bgs, st, _ = _DATA
    st = st[start:] + st[:start]
    bgs = [bgs[(k + start) % M.BGN] for k in range(M.BGN)]
    # placement: three backgrounds in low ROM, the rest first-fit in the free high ROM
    lows = [(0x3000 + 768 * k, bgs[k]) for k in range(3)]
    a0 = Asm(CODE); emit(a0, 0, 0, delay, halt); size = len(a0.assemble())
    free = [list(r) for r in XR.high_free()]
    free[0][0] = CODE + size + 16
    def alloc(n):
        for r in free:
            if r[1] - r[0] >= n: adr = r[0]; r[0] += n; return adr
        raise MemoryError(f"no room for {n} bytes")
    blobs = list(lows)
    bg3 = alloc(768); blobs.append((bg3, bgs[3]))
    bgaddr = alloc(8); ftab = alloc(2 * NFR)
    fa = []
    for s in st:
        adr = alloc(len(s)); fa.append(adr); blobs.append((adr, s))
    bga = [x for x, _ in lows] + [bg3]
    blobs.append((bgaddr, b"".join(bytes([x & 0xFF, x >> 8]) for x in bga)))
    blobs.append((ftab, b"".join(bytes([x & 0xFF, x >> 8]) for x in fa)))
    a = Asm(CODE); emit(a, bgaddr, ftab, delay, halt); code = a.assemble(); assert len(code) == size
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    r = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    XR.wipe(r); XR.place(r, [(CODE, code)] + blobs)
    r[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(r)
    left = sum(b - a_ for a_, b in free)
    return dst, a.labels, dict(code=size, frames=sum(map(len, st)), left=left)


def bench(dst, labels, script, mark=False):
    sc = os.path.join(ROOT, "out", "mobius.txt"); open(sc, "w").write(script)
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}")
    if mark: env["BENCH_M"] = f"{labels['A']:04X}"
    return subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True, env=env).stderr


def frame_cycles(delay=0):
    dst, labels, _ = build(delay, name="rom-mobius-test")
    out = bench(dst, labels, f"wait 2500\nwait {NFR * 150 + 500}\n".replace("wait 2500\n", "wait 2500\npress AC\n"), mark=True)
    m = [int(l.split()[1]) for l in out.splitlines() if l.startswith("MARK")]
    return [b - a for a, b in zip(m, m[1:])][:NFR]


def pace():
    d0 = frame_cycles(); d1 = frame_cycles(1)
    unit = (sum(d1) - sum(d0)) / len(d0)
    d = math.ceil((910000 / FPS - max(d0)) / unit)
    assert d > 0, (max(d0), "too slow for", FPS)
    return d, min(d0), max(d0)


def check():
    from PIL import Image
    _, _, frs = _DATA or data()
    shot = os.path.join(ROOT, "out", "mobius.pgm"); ok = True
    for f in (0, 1, 5, 17, 33, 50, 63):
        dst, labels, _ = build(start=(f - 3) % NFR, halt=4, name="rom-mobius-test")
        bench(dst, labels, f"wait 2500\npress AC\nwait 2000\nscale 1\nshot {shot}\n")
        got = np.array(Image.open(shot).convert("L")) < 128
        d = int((got != frs[f]).sum()); ok &= d == 0
        print(f"frame {f:2d}: pixel diffs {d}")
    return ok


def record_gif(delay):
    """The loop at the emulator's own speed: every frame, taken from a 20 ms recording where the screen shows it in
    full (matched against the model), each held for 1 / FPS (GIF times are in 10 ms steps: 80, 90, 80 .. for 12 fps)."""
    from PIL import Image
    _, _, frs = _DATA
    dst, labels, _ = build(delay)
    rec = os.path.join(ROOT, "out", "mobius-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    bench(dst, labels, f"wait 2500\npress AC\nscale 3\nwait 500\nrecord {rec} 20\nwait {round(NFR * 2.2 * 1000 / FPS)}\nrecord off\n")
    shots = [Image.open(os.path.join(rec, f)).convert("L") for f in sorted(os.listdir(rec))]
    bits = [np.asarray(im)[1::3, 1::3] < 128 for im in shots]
    k = next(i for i, b in enumerate(bits) if (b == frs[0]).all())
    out = []
    for n in range(NFR):                                  # the next shot showing frame n in full
        while not (bits[k] == frs[n]).all(): k += 1
        out.append(shots[k])
    ms = [round(1000 * (n + 1) / FPS, -1) - round(1000 * n / FPS, -1) for n in range(NFR)]
    out[0].save(os.path.join(HERE, "mobius.gif"), save_all=True, append_images=out[1:], duration=ms, loop=0)
    return len(out), sum(ms)


if __name__ == "__main__":
    dst, labels, info = build()
    print(f"code {info['code']} bytes; bottle frames {info['frames']} bytes; high ROM left {info['left']} bytes")
    print("all exact:", check())
    d, lo, hi = pace()
    print(f"frames {lo:,}..{hi:,} cycles unpaced; delay {d} for {FPS} fps")
    build(d)
    if "gif" in sys.argv[1:]: print("gif frames:", record_gif(d))
