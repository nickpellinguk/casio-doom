#!/usr/bin/env python3
"""Moving glass ball (MATERIAL=mirror: a mirror ball): a glass sphere rolls round a loop on the checkerboard, native.

The scene is mirror-symmetric about the screen's centre line (between columns 47
and 48; the hidden 96th LCD column is rendered too), and so is the ball's loop.
The empty checkerboard is stored once (768 LCD bytes). Only the frames with the
ball on the left half are stored, as runs of LCD bytes that differ from the
board; the right-half frames are the same frames sent to the LCD back to front. Per frame the player copies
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
BG, FTAB = 0x0000, 0x0300
CODEMAX = 0x200                          # room kept for the code at $8000
FB = 0x4000
N = 120                                  # frames round the loop
CHECKS = (0, 3, 7, 12, 19, 20, 33)            # frames compared with the model
GAP = 3                                  # unchanged bytes allowed inside a run
FPS = float(os.environ.get("FPS", "20"))
PERIOD = 910000 / FPS                    # cycles per frame; each frame's padding is in the frame table

VIEW = dict(G.V['5 as 2, ball on the table'], CHECK=.45, XOFF=.225, RAD=1.25)
VIEW.pop('C')
MATERIAL = os.environ.get("MATERIAL", "glass")
VIEW['MIRROR'] = MATERIAL == "mirror"
if VIEW['MIRROR']: VIEW['SKY'] = (.25, .55)          # horizon white, then dithered, black overhead
if VIEW['MIRROR']: VIEW.update(CHECK=1.2, XOFF=.6)     # big checks: the reflection squeezes them
L = (0.0, 1.0, 0.55); n = math.sqrt(sum(v * v for v in L))
VIEW['SHADOW'] = tuple(v / n for v in L)         # light above and behind: the shadow falls towards us
VIEW['DITHER'] = lambda i, j: (min(i, 95 - i) + j) % 2     # mirror-symmetric 50% dither


def centre(k):
    a = 2 * math.pi * k / N
    return (1.6 * math.cos(a), VIEW['RAD'], 1.2 + 0.9 * math.sin(a))


def picture(c):
    """64 x 96, 1 = black (the LCD's spare row and column stay white)."""
    img = np.zeros((64, 96), np.uint8)
    img[:63] = np.array(G.render(96, 63, **VIEW, C=c)) < 128
    return img


def source(k):
    """Frame k shows stored frame src, mirrored or not: frames N/4..3N/4 have the ball
    left of centre; frame k and frame N/2 - k are mirror images."""
    return (k, 0) if N // 4 <= k <= 3 * N // 4 else ((N // 2 - k) % N, 1)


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


def emit(ftab, stop_after=None, bench=False):
    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    if stop_after is not None: a.ld(0x6E, stop_after & 0xFF); a.ld(0x6D, stop_after >> 8)
    a.label("cycle")
    a.ld(0x5C, FTAB & 0xFF); a.ld(0x5D, FTAB >> 8); a.ld(0x5E, N)
    a.label("frame")
    a.label("A")
    a.ldw(0, BG); a.ldw(2, FB - 1); a.ld(0x57, 96)              # board -> frame buffer
    a.label("bg")
    a.ldm(0x48, 0x4F, ireg=0, bank1=True); a.stm(0x48, 0x4F, ireg=2, bank1=True)
    a.sb(0x57, 1); a.jmp("bg", cc="NZ")
    a.movrr0(0x38, 0x5C); a.movrr0(0x11, 0x5D); a.movrr(0x78, 0x11)   # I0 = table entry
    a.ldm(0x50, 0x56, ireg=0, bank1=True)                     # runs ptr, delay hi/lo, -, -, mirror flag (0x56)
    a.movrr0(0x11, 0x52); a.movrr(0x5A, 0x11); a.movrr0(0x11, 0x53); a.movrr(0x5B, 0x11)
    a.movrr(0x5C, 0x38); a.movrr0(0x11, 0x78); a.movrr(0x5D, 0x11)
    a.movrr0(0x38, 0x50); a.movrr0(0x11, 0x51); a.movrr(0x78, 0x11)   # I0 = this frame's runs
    a.ld0(0x19, 0)
    a.label("run")
    a.ldm(0x52, 0x54, ireg=0, bank1=True)                     # n, dest hi, dest lo
    a.an(0x52, 0xFF); a.jmp("send", cc="NZ", neg=True)
    a.movrr0(0x3A, 0x54); a.movrr0(0x11, 0x53); a.movrr(0x7A, 0x11)   # IZ = dest - 1
    a.sbw(0, 1)                                               # IX = first byte - 1
    a.movrr(0x50, 0x38); a.movrr0(0x11, 0x78); a.movrr(0x51, 0x11)
    a.movrr0(0x18, 0x52); a.addm(0x50, 0x18, 2)               # IY = last byte
    a.movrr0(0x39, 0x50); a.movrr0(0x11, 0x51); a.movrr(0x79, 0x11)
    a.bup()                                                   # (+IZ) <- (+IX) until IX = IY
    a.adw(0, 1); a.jmp("run")
    a.label("send")
    a.an(0x56, 0xFF); a.jmp("mirror", cc="NZ")
    for bank in (0, 1):
        D.gfx_cmd(a, bank)
        a.ldw(0, FB + 384 * bank); a.ld(0x57, 48)
        lp = Kn.L("lcd"); a.label(lp)
        a.ldm(0x48, 0x4F, ireg=0, bank1=True); a.stlem(0x48, 0x4F, DAT)
        a.sb(0x57, 1); a.jmp(lp, cc="NZ")
    a.jmp("B")
    a.label("mirror")                                       # each band read from its right end
    for bank in (0, 1):
        D.gfx_cmd(a, bank)
        a.ldw(0, FB + 384 * bank + 95); a.ld(0x58, 4)
        bl = Kn.L("mb"); a.label(bl); a.ld(0x57, 12)
        lp = Kn.L("lcm"); a.label(lp)
        for r in range(0x48, 0x50): a.ld_dec(r, 0)
        a.stlem(0x48, 0x4F, DAT)
        a.sb(0x57, 1); a.jmp(lp, cc="NZ")
        a.adw(0, 192); a.sb(0x58, 1); a.jmp(bl, cc="NZ")
    a.label("B")
    a.label("dl"); a.sb(0x5B, 1); a.jmp("dl", cc="C", neg=True)    # (257 hi + lo + 1) x 20 cycles
    a.sb(0x5A, 1); a.jmp("dl", cc="C", neg=True)
    if stop_after is not None:
        a.sb(0x6E, 1); a.jmp("go", cc="C", neg=True); a.sb(0x6D, 1); a.jmp("halt", cc="C")
        a.label("go")
    a.sb(0x5E, 1); a.jmp("frame", cc="NZ"); a.jmp("cycle")
    a.label("halt"); a.jmp("halt")
    return a


_cache = {}
def pictures():
    if not _cache:
        bg = picture((0, -50, 0)); bg[:, 48:] = bg[:, 47::-1]         # exactly symmetric
        fr = [None] * N
        for k in range(N):
            s, m = source(k)
            if not m: fr[k] = picture(centre(k))
        for k in range(N):
            s, m = source(k)
            if m: fr[k] = fr[s][:, ::-1].copy()
        _cache['bg'], _cache['fr'] = bg, fr
    return _cache['bg'], _cache['fr']


def build(stop_after=None, delays=None):
    bgimg, frimgs = pictures()
    bg = pack(bgimg)
    stored = sorted({source(k)[0] for k in range(N)})
    first = {}                                               # a frame showing each stored picture unmirrored
    for k in range(N): first.setdefault(source(k), k)
    blobs = encode(bg, [pack(frimgs[first[(s, 0)]]) for s in stored])
    regions = [[FTAB + 7 * N, 0x4000], [CODE + CODEMAX, XR.high_free()[0][1]]] + [list(r) for r in XR.high_free()[1:]]
    ptrs = []
    for b in blobs:                                          # first fit
        r = next((r for r in regions if r[1] - r[0] >= len(b)), None)
        assert r, "frame data does not fit in the ROM"
        ptrs.append(r[0]); r[0] += len(b)
    p = sum(map(len, blobs)); DATA = 0
    ftab = b""
    for k in range(N):
        s, m = source(k); q = ptrs[stored.index(s)]
        hi, lo = delays[k] if delays else (0, 0)
        ftab += bytes([q & 0xFF, q >> 8, hi, lo, 0, 0, m])
    code = emit(ftab, stop_after).assemble()
    assert len(code) <= CODEMAX
    a = emit(ftab, stop_after)
    dst = os.path.join(ROOT, "out", f"rom-{MATERIAL}"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    XR.wipe(rom1)
    XR.place(rom1, [(BG, bg), (FTAB, ftab), (CODE, code)] + list(zip(ptrs, blobs)))
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    a.assemble()
    return a.labels, dst, len(code), p - DATA, frimgs


def durations():
    """Unpadded cycles of each frame of the loop (emulator)."""
    labels, dst, *_ = build(stop_after=N + 1)
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}",
               BENCH_M=f"{labels['A']:04X}")
    sc = os.path.join(ROOT, "out", f"{MATERIAL}.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait {1000 + N * 100}\n")
    err = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc],
                         capture_output=True, text=True, env=env).stderr
    m = [int(l.split()[1]) for l in err.splitlines() if l.startswith("MARK ")]
    return np.diff(m)[:N]


_delays = []
def delays():
    """Per frame (hi, lo): pad each frame to PERIOD (frames already over it get none)."""
    if not _delays:
        for d in durations():
            n = max(0, round((PERIOD - d) / 20) - 1)
            hi, lo = divmod(n, 257); _delays.append((hi, min(lo, 255)))
    return _delays


def run_until(n, shot):
    labels, dst, cs, ds, frimgs = build(stop_after=n, delays=delays())
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}")
    sc = os.path.join(ROOT, "out", f"{MATERIAL}.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait {500 + n * 150}\nscale 1\nshot {shot}\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc],
                         capture_output=True, text=True, env=env).stderr
    cyc = next((int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH ")), None)
    return cyc, cs, ds, frimgs


def main():
    import argparse, glob
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gif", help="record the emulator's screen to this GIF")
    o = ap.parse_args()
    ok = True
    dur = durations()
    print(f"unpadded frames: {dur.min()}..{dur.max()} cycles; {(dur > PERIOD).sum()} of {N} over {PERIOD:.0f}")
    for n in CHECKS:
        shot = os.path.join(ROOT, "out", f"{MATERIAL}{n}.pgm")
        cyc, cs, ds, frimgs = run_until(n, shot)
        diff = int((np.array(D.read_pgm(shot)) != frimgs[n % N]).sum())
        ok &= diff == 0
        print(f"frame {n:2d}: pixel diffs {diff}   frame {cyc} cycles = {910000 / cyc:.1f} fps")
    print(f"code {cs} bytes, board 768 + {len({source(k)[0] for k in range(N)})} stored frames {ds} bytes; all exact: {ok}")
    if o.gif:
        from PIL import Image
        labels, dst, *_ = build(delays=delays())
        rec = os.path.join(ROOT, "out", f"{MATERIAL}-rec"); os.makedirs(rec, exist_ok=True)
        for f in glob.glob(os.path.join(rec, "*.pgm")): os.remove(f)
        ms = round(PERIOD / 910)
        sc = os.path.join(ROOT, "out", f"{MATERIAL}-rec.txt")
        open(sc, "w").write(f"wait 2500\npress AC\nscale 1\nrecord {rec} {ms} {labels['B']:04X}\n"
                            f"wait {3 * N * ms + 500}\nrecord off\n")
        subprocess.run([os.path.join(ROOT, "build/fxrun"), "-d", dst, sc], check=True)
        shots = [np.array(D.read_pgm(f)) for f in sorted(glob.glob(os.path.join(rec, "*.pgm")))]
        same = lambda x, k: (x != frimgs[k]).sum() == 0
        s0 = next(i for i, x in enumerate(shots) if same(x, 0) and i + N <= len(shots))
        loop = shots[s0:s0 + N]                              # exactly one lap, frame 0 first
        assert all(same(x, k) for k, x in enumerate(loop)), "recording missed or repeated a frame"
        ims = [Image.fromarray(np.where(x[:63, :95], 40, 200).astype(np.uint8))
               .resize((3 * 95, 3 * 63), Image.NEAREST) for x in loop]
        ims[0].save(o.gif, save_all=True, append_images=ims[1:], duration=ms, loop=0)
        print(f"recorded {len(ims)} frames -> {o.gif}")


if __name__ == "__main__":
    main()
