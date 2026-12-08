#!/usr/bin/env python3
"""Moving glass ball: a glass sphere rolls round a loop on the checkerboard, native.

The empty checkerboard is stored once (768 LCD bytes). Each of the N ball frames
is stored as runs of LCD bytes that differ from it. Per frame the player copies
the board from ROM into a RAM frame buffer, writes that frame's runs over it and
streams the buffer to the LCD. RAM use is the 768-byte buffer at $4000.

    python3 examples/glass/anim.py [--gif out.gif]     build out/rom-glass, check frames
"""
import math, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, os.pardir, os.pardir, "tools"))
import numpy as np
from asm import Asm, CMD, DAT
import logkernel as Kn
import drawkernel as D
import extrom as XR
import glass as G

ROOT = Kn.ROOT
HOOK, CODE = 0x7138, 0x8000
BG, FTAB, DATA = 0x0000, 0x0300, 0x0340
FB = 0x4000
N = 20                                   # frames round the loop
GAP = 3                                  # unchanged bytes allowed inside a run
DELAY = int(os.environ.get("DELAY", "9"))   # padding per frame, x 5140 cycles

VIEW = dict(G.V['5 as 2, ball on the table'], CHECK=.45)
VIEW.pop('C')


def centre(k):
    a = 2 * math.pi * k / N
    return (0.3 + 1.6 * math.cos(a), 1.0, 1.2 + 0.9 * math.sin(a))


def picture(c):
    """64 x 96, 1 = black (the LCD's spare row and column stay white)."""
    img = np.zeros((64, 96), np.uint8)
    img[:63, :95] = np.array(G.render(**VIEW, C=c)) < 128
    return img


def pack(img):                           # 64x96 -> 768 LCD bytes (band-major)
    out = bytearray(768)
    for b in range(8):
        for x in range(96):
            v = 0
            for w in range(8):
                if img[8 * b + w, x]: v |= (0x8 >> (w % 4)) << (4 * (w // 4))
            out[b * 96 + x] = v
    return bytes(out)


def runs(bg, fr):
    """[(offset, bytes)] covering every byte of fr that differs from bg."""
    d = [i for i in range(768) if bg[i] != fr[i]]
    out = []
    for i in d:
        if out and i - out[-1][1] <= GAP + 1: out[-1][1] = i
        else: out.append([i, i])
    return [(s, fr[s:e + 1]) for s, e in out]


def encode(bg, frames):
    """Per frame: (n, dest hi, dest lo, n bytes)... 0. Dest is FB + offset - 1 (pre-increment)."""
    blobs = []
    for fr in frames:
        b = bytearray()
        for s, data in runs(bg, fr):
            for k in range(0, len(data), 255):
                part = data[k:k + 255]; d = FB + s + k - 1
                b += bytes([len(part), d >> 8, d & 0xFF]) + part
        blobs.append(bytes(b + b"\0"))
    return blobs


def emit(ptrs, stop_after=None):
    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    if stop_after is not None: a.ld(0x6E, stop_after & 0xFF); a.ld(0x6D, stop_after >> 8)
    a.label("cycle")
    a.ld(0x5C, FTAB & 0xFF); a.ld(0x5D, FTAB >> 8); a.ld(0x5E, len(ptrs))
    a.label("frame")
    a.label("A")
    a.ldw(0, BG); a.ldw(2, FB - 1); a.ld(0x57, 96)              # board -> frame buffer
    a.label("bg")
    a.ldm(0x48, 0x4F, ireg=0, bank1=True); a.stm(0x48, 0x4F, ireg=2, bank1=True)
    a.sb(0x57, 1); a.jmp("bg", cc="NZ")
    a.movrr0(0x38, 0x5C); a.movrr0(0x11, 0x5D); a.movrr(0x78, 0x11)   # I0 = table entry
    a.ldm(0x50, 0x51, ireg=0, bank1=True)
    a.movrr(0x5C, 0x38); a.movrr0(0x11, 0x78); a.movrr(0x5D, 0x11)
    a.movrr0(0x39, 0x50); a.movrr0(0x11, 0x51); a.movrr(0x79, 0x11)   # I1 = this frame's runs
    a.label("run")
    a.ldm(0x52, 0x54, ireg=1, bank1=True)                     # n, dest hi, dest lo
    a.an(0x52, 0xFF); a.jmp("send", cc="NZ", neg=True)
    a.movrr0(0x3A, 0x54); a.movrr0(0x11, 0x53); a.movrr(0x7A, 0x11)
    a.label("cp")
    a.ldm(0x55, 0x55, ireg=1, bank1=True); a.st_inc(0x55, 2)
    a.sb(0x52, 1); a.jmp("cp", cc="NZ")
    a.jmp("run")
    a.label("send")
    for bank in (0, 1):
        D.gfx_cmd(a, bank)
        a.ldw(0, FB + 384 * bank); a.ld(0x57, 48)
        lp = Kn.L("lcd"); a.label(lp)
        a.ldm(0x48, 0x4F, ireg=0, bank1=True); a.stlem(0x48, 0x4F, DAT)
        a.sb(0x57, 1); a.jmp(lp, cc="NZ")
    a.label("B")
    if DELAY:
        a.ld(0x58, DELAY); a.label("dl"); a.ld(0x59, 0); a.label("di")
        a.sb(0x59, 1); a.jmp("di", cc="NZ"); a.sb(0x58, 1); a.jmp("dl", cc="NZ")
    if stop_after is not None:
        a.sb(0x6E, 1); a.jmp("go", cc="C", neg=True); a.sb(0x6D, 1); a.jmp("halt", cc="C")
        a.label("go")
    a.sb(0x5E, 1); a.jmp("frame", cc="NZ"); a.jmp("cycle")
    a.label("halt"); a.jmp("halt")
    return a


_cache = {}
def pictures():
    if not _cache:
        _cache['bg'] = picture((0, -50, 0))
        _cache['fr'] = [picture(centre(k)) for k in range(N)]
    return _cache['bg'], _cache['fr']


def build(stop_after=None):
    bgimg, frimgs = pictures()
    bg = pack(bgimg); frames = [pack(f) for f in frimgs]
    blobs = encode(bg, frames)
    ptrs, p = [], DATA
    for b in blobs: ptrs.append(p); p += len(b)
    assert p <= 0x4000, "frame data does not fit below $4000"
    ftab = b"".join(bytes([q & 0xFF, q >> 8]) for q in ptrs)
    code = emit(ptrs, stop_after).assemble()
    a = emit(ptrs, stop_after)
    dst = os.path.join(ROOT, "out", "rom-glass"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    XR.wipe(rom1)
    XR.place(rom1, [(BG, bg), (FTAB, ftab), (CODE, code)] + list(zip(ptrs, blobs)))
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    a.assemble()
    return a.labels, dst, len(code), p - DATA, frimgs


def run_until(n, shot):
    labels, dst, cs, ds, frimgs = build(stop_after=n)
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}")
    sc = os.path.join(ROOT, "out", "glass.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait {500 + n * 150}\nscale 1\nshot {shot}\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc],
                         capture_output=True, text=True, env=env).stderr
    cyc = next((int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH ")), None)
    return cyc, cs, ds, frimgs


if __name__ == "__main__":
    import argparse, glob
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gif", help="record the emulator's screen to this GIF")
    o = ap.parse_args()
    ok = True
    for n in (0, 7, 19, 20, 33):
        shot = os.path.join(ROOT, "out", f"glass{n}.pgm")
        cyc, cs, ds, frimgs = run_until(n, shot)
        diff = int((np.array(D.read_pgm(shot)) != frimgs[n % N]).sum())
        ok &= diff == 0
        print(f"frame {n:2d}: pixel diffs {diff}   frame {cyc} cycles = {910000 / cyc:.1f} fps")
    print(f"code {cs} bytes, board 768 + frame data {ds} bytes; all exact: {ok}")
    if o.gif:
        from PIL import Image
        labels, dst, *_ = build()
        rec = os.path.join(ROOT, "out", "glass-rec"); os.makedirs(rec, exist_ok=True)
        for f in glob.glob(os.path.join(rec, "*.pgm")): os.remove(f)
        ms = int((cyc + DELAY * 5140) / 910)
        sc = os.path.join(ROOT, "out", "glass-rec.txt")
        open(sc, "w").write(f"wait 2500\npress AC\nscale 1\nrecord {rec} {ms} {labels['B']:04X}\n"
                            f"wait {3 * N * ms + 500}\nrecord off\n")
        subprocess.run([os.path.join(ROOT, "build/fxrun"), "-d", dst, sc], check=True)
        ims = [Image.open(f).convert("L").point(lambda v: 40 if v < 128 else 200)
               .resize((3 * 96, 3 * 64), Image.NEAREST) for f in sorted(glob.glob(os.path.join(rec, "*.pgm")))]
        ims[0].save(o.gif, save_all=True, append_images=ims[1:], duration=ms, loop=0)
        print(f"recorded {len(ims)} frames -> {o.gif}")
