"""Whirlpool, natively: a 16-frame player.

All 16 model frames are stored in external ROM in the LCD's own byte order (768 bytes each, page
aligned): for each half of the screen (bands 0-3, then 4-7), a command, then each band's 96 column
bytes. The player streams a frame with stlem, 8 bytes at a time, then waits a fixed delay so the loop
runs at 8 fps, and goes on to the next frame. No work at run time beyond the copy.

    python3 examples/whirlpool/native.py           # build out/rom-whirlpool, check frames against the model
    python3 examples/whirlpool/native.py gif       # also record whirlpool-native.gif from the emulator
"""
import os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(ROOT, "tools")]
import extrom
from asm import Asm, CMD, DAT
import model as M

CODE = 0x8000
CODEMAX = 0x200
TARGET = 113750                          # cycles a frame: 8 fps at 910k cycles/s
DINNER = 24                              # the delay loop's inner count
BIT = [8 >> r if r < 4 else 0x80 >> (r - 4) for r in range(8)]     # row in band -> LCD bit (dark = 1)


def lcd_frame(img):
    """Model frame (1 = light) -> 768 LCD bytes in streaming order."""
    dark = 1 - img
    return bytes(sum(BIT[r] for r in range(8) if dark[8 * b + r, x]) for b in range(8) for x in range(96))


def free_ranges():
    return [(0x0000, 0x4000)] + [(max(s, CODE + CODEMAX), e) for s, e in extrom.high_free() if e > CODE + CODEMAX]


def emit(a, delay, first, stop):
    """I0 walks the frames (contiguous from $0000): hi byte bank-1 $78, lo byte bank-0 $38, which stays 0;
    the byte offset within the page is bank-0 $18."""
    a.pst("IE", 0); a.pst("IF", 0x01)                               # as teawave: no interrupts, LCD set up
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.label("restart"); a.ldw(0, first * 0x300); a.ld0(0x18, 0)
    a.label("A")
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        a.ld(0x67, 48)                                                  # 48 groups of 8 bytes: 4 bands
        a.label(f"g{half}")
        for i in range(8): a.ld_ro(0x48 + i, 0x18); a.ad(0x18, 1)
        a.jmp(f"n{half}", cc="NZ"); a.sb(0x78, 0xFF)                    # offset wrapped: next page
        a.label(f"n{half}")
        a.stlem(0x48, 0x4F, DAT); a.sb(0x67, 1); a.jmp(f"g{half}", cc="NZ")
    a.label("B")
    if stop:
        a.label("halt"); a.jmp("halt")
    if delay:
        a.ld(0x66, delay)
        a.label("dl1"); a.ld(0x67, DINNER)
        a.label("dl2"); a.sb(0x67, 1); a.jmp("dl2", cc="NZ"); a.sb(0x66, 1); a.jmp("dl1", cc="NZ")
    a.movrr0(0x1D, 0x78); a.movrr(0x6E, 0x1D); a.sb(0x6E, 3 * M.NF)    # past the last frame?
    a.jmp("A", cc="NZ"); a.ld(0x78, 0); a.jmp("A")


def build(name="rom-whirlpool", delay=None, first=0, stop=False):
    fr = [lcd_frame(M.frame(t)) for t in range(M.NF)]
    data = b"".join(fr)
    assert len(data) <= 0x4000
    if delay is None:
        delay = int(open(os.path.join(HERE, "delay.txt")).read()) if os.path.exists(os.path.join(HERE, "delay.txt")) else 0
    a = Asm(CODE); emit(a, delay, first, stop); code = a.assemble()
    assert len(code) <= CODEMAX, len(code)
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for o in range(0x8000):
        if not any(k0 <= o < k1 for k0, k1 in extrom.KEEP): rom1[o] = 0xFF
    extrom.place(rom1, [(CODE, code), (0x0000, data)])
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst, a.labels, len(code)


def bench(dst, script, env):
    sc = os.path.join(ROOT, "out", "whirlpool.txt"); open(sc, "w").write(script)
    return subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True, text=True,
                          env=dict(os.environ, **env)).stderr


def shoot(n):
    """Draw frame n once: the screen (1 = light), and the cycles it took."""
    from PIL import Image
    dst, labels, ncode = build("rom-whirlpool-test", first=n, stop=True)
    shot = os.path.join(ROOT, "out", "whirlpool.pgm")
    err = bench(dst, f"wait 2500\npress AC\nwait 1500\nscale 1\nshot {shot}\n",
                {"BENCH_A": f"{labels['A']:04X}", "BENCH_B": f"{labels['B']:04X}"})
    cyc = next((int(l.split()[1]) for l in err.splitlines() if l.startswith("BENCH ")), None)
    return (np.array(Image.open(shot)) >= 128).astype(np.uint8)[:64, :96], cyc, ncode


def periods(delay):
    dst, labels, _ = build("rom-whirlpool-test", delay=delay)
    err = bench(dst, "wait 2500\npress AC\nwait 6000\n", {"BENCH_A": "8000", "BENCH_B": "8000", "BENCH_M": f"{labels['A']:04X}"})
    m = [int(l.split()[1]) for l in err.splitlines() if l.startswith("MARK")]
    return [b - a for a, b in zip(m, m[1:])]


def record_gif(path, ms=125):
    from PIL import Image
    dst, labels, _ = build()
    rec = os.path.join(ROOT, "out", "whirlpool-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    bench(dst, f"wait 2500\npress AC\nscale 3\nwait 300\nhold 6000\nrecord {rec} 10\npress UP\nrecord off\n",
          {"BENCH_A": "8000", "BENCH_B": "8000"})
    want = [M.frame(t).tobytes() for t in range(M.NF)]
    cap = {}
    for f in sorted(os.listdir(rec)):
        im = Image.open(os.path.join(rec, f)).convert("L")
        b = (np.array(im)[1::3, 1::3][:64, :96] >= 128).astype(np.uint8).tobytes()
        if b in want: cap.setdefault(b, im)
    fr = [cap[w] for w in want if w in cap]
    fr[0].save(path, save_all=True, append_images=fr[1:], duration=ms, loop=0)
    return len(fr)


if __name__ == "__main__":
    bad = 0
    for n in range(M.NF):
        got, cyc, ncode = shoot(n)
        d = int((got != M.frame(n)).sum()); bad += d > 0
        print(f"frame {n}: {d} pixels unlike the model, {cyc} cycles")
    print(f"{M.NF - bad} of {M.NF} frames match; code {ncode} bytes")
    if sys.argv[1:2] == ["gif"]:
        print("recorded", record_gif(os.path.join(HERE, "whirlpool-native.gif")), "frames")
