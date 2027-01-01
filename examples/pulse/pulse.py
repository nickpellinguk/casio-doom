#!/usr/bin/env python3
"""Four static circles, diagonally paired: one pair goes from large to small while the other goes from small to large,
then back, in a loop. Each frame's circles are streamed from ROM (16 bytes a frame) and drawn by the ovals circle
code (outline, or XOR fill with `fill`), paced to a steady FPS; trail.py's player.

    python3 examples/pulse/pulse.py            # build out/rom-pulse, check frames against the model, time them
    python3 examples/pulse/pulse.py gif        # ... and record pulse.gif on the emulator
    python3 examples/pulse/pulse.py fill [gif] # the XOR-fill version (out/rom-pulse-fill, pulse-fill.gif)
"""
import math, os, sys, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../.."))
sys.path[:0] = [os.path.join(ROOT, "examples/ovals"), os.path.join(ROOT, "tools")]
import numpy as np
from asm import Asm, CMD
from extrom import wipe, place
import native as N
import model as M

NFR = 96                          # frames in the loop
CENTRES = ((24, 16), (72, 48), (72, 16), (24, 48))   # the pairs: top-left and bottom-right, top-right and bottom-left
RMIN, RMAX = 2, 30
FPS = 10
FRAMES = 0xA800                   # ROM: the frame stream
FP = 0x5904                       # RAM: the frame pointer


def radii(f):
    """One pair shrinks while the other grows, easing at the ends, then back: (ra, rb)."""
    u = (1 + math.cos(2*math.pi*f/NFR)) / 2
    ra = round(RMIN + (RMAX - RMIN)*u)
    return ra, RMIN + RMAX - ra


def frame(f):
    ra, rb = radii(f)
    return [(x, y, ra) for x, y in CENTRES[:2]] + [(x, y, rb) for x, y in CENTRES[2:]]


def model_frame(f, fill): return N.model_image(frame(f), fill)


def emit_main(a, fill, delay, halt=False):
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ldm_fill(0x70, 0x77, 0); a.ldw(2, ((N.FBP - 4) << 8) - 1)
    a.ld(0x46, 16); a.label("cl_p"); a.ld(0x47, 32); a.label("cl_b"); a.stm(0x70, 0x77, ireg=2)
    a.sb(0x47, 1); a.jmp("cl_b", cc="NZ"); a.sb(0x46, 1); a.jmp("cl_p", cc="NZ")
    a.ld(0x40, FRAMES & 0xFF); a.ld(0x41, FRAMES >> 8); a.ld(0x42, halt or 0); a.ldw(2, FP - 1); a.stm(0x40, 0x42, ireg=2)
    a.label("A")
    a.ldw(1, FP); a.ldm(0x40, 0x41, ireg=1); a.movrr0(0x39, 0x40); a.movrr0(0x1D, 0x41); a.movrr(0x79, 0x1D)
    a.label("m_l")
    a.ldm(N.CX, N.R, ireg=1)
    a.movrr0(0x1D, N.CX); a.movrr(0x56, 0x1D); a.xr(0x56, 0xFF); a.jmp("m_e", cc="NZ", neg=True)
    a.movrr(0x40, 0x39); a.movrr0(0x1D, 0x79); a.movrr(0x41, 0x1D)
    a.ldw(2, N.SCN - 1); a.stm(0x40, 0x41, ireg=2)
    a.cal("CFAST")
    a.ldw(2, N.SCN); a.ldm(0x40, 0x41, ireg=2); a.movrr0(0x39, 0x40); a.movrr0(0x1D, 0x41); a.movrr(0x79, 0x1D)
    a.jmp("m_l")
    a.label("m_e")
    a.cal("SHOWF" if fill else "SHOW")
    if delay:                                                     # pacing: delay x 256 turns of a 2-op loop
        a.ld(0x50, delay); a.label("dl"); a.ld(0x51, 0); a.label("di"); a.sb(0x51, 1); a.jmp("di", cc="NZ")
        a.sb(0x50, 1); a.jmp("dl", cc="NZ")
    a.label("B")
    if halt:                                                      # stop after showing `halt` frames
        a.ldw(1, FP + 2); a.ldm(0x48, 0x48, ireg=1); a.sb(0x48, 1); a.ldw(2, FP + 1); a.stm(0x48, 0x48, ireg=2)
        a.label("H"); a.jmp("H", cc="NZ", neg=True)
    # next frame: FP += 16, back to the start at the end
    E = FRAMES + 16*NFR
    a.ldw(1, FP); a.ldm(0x46, 0x47, ireg=1)
    a.movrr0(0x1D, 0x46); a.movrr(0x48, 0x1D); a.an(0x48, 0xF0); a.xr(0x48, 0xF0)   # low >= $F0: a carry
    a.jmp("nf1", cc="NZ"); a.sb(0x47, 0xFF); a.label("nf1")
    a.sb(0x46, 0xF0)                                                                  # low + 16
    a.movrr0(0x1D, 0x46); a.movrr(0x48, 0x1D); a.xr(0x48, E & 0xFF); a.jmp("nf2", cc="NZ")
    a.movrr0(0x1D, 0x47); a.movrr(0x48, 0x1D); a.xr(0x48, E >> 8); a.jmp("nf2", cc="NZ")
    a.ld(0x46, FRAMES & 0xFF); a.ld(0x47, FRAMES >> 8)
    a.label("nf2")
    a.ldw(2, FP - 1); a.stm(0x46, 0x47, ireg=2)
    a.jmp("A")


def build(fill, delay=0, start=0, halt=False, name=None):
    """start: the stream begins at that frame; halt: stop after showing that many frames."""
    name = name or ("rom-pulse-fill" if fill else "rom-pulse")
    blobs, labels, _ = N.assemble(fill, lambda a: emit_main(a, fill, delay, halt))
    st = b"".join((b"".join(bytes(c) for c in frame(start + f)) + b"\xff").ljust(16, b"\xff") for f in range(NFR))
    assert len(st) == 16*NFR, "a frame is at most five circles"
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    r = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    wipe(r)
    place(r, blobs + [(FRAMES, st)])
    r[N.HOOK:N.HOOK + 3] = bytes([0x70, N.CODE >> 8, N.CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(r)
    return dst, labels


def bench(dst, labels, script, mark=False):
    sc = os.path.join(ROOT, "out", "pulse.txt"); open(sc, "w").write(script)
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}")
    if mark: env["BENCH_M"] = f"{labels['A']:04X}"
    return subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True, env=env).stderr


def frame_cycles(fill, delay=0):
    dst, labels = build(fill, delay, name="rom-pulse-test")
    out = bench(dst, labels, f"wait 2500\npress AC\nwait {NFR*150 + 500}\n", mark=True)
    m = [int(l.split()[1]) for l in out.splitlines() if l.startswith("MARK")]
    return [b - a for a, b in zip(m, m[1:])][:NFR]


def pace(fill):
    """The delay that brings the slowest frame up to 1 / FPS (one delay unit: d1 - d0 cycles)."""
    d0 = frame_cycles(fill); d1 = frame_cycles(fill, 1)
    unit = (sum(d1) - sum(d0)) / len(d0)
    d = math.ceil((910000/FPS - max(d0)) / unit)
    assert d > 0, (max(d0), "too slow for", FPS)
    return d, min(d0), max(d0)


def check(fill):
    shot = os.path.join(ROOT, "out", "pulse.pgm"); bad = 0
    for f in (0, 10, 24, 40, 48, 70, 95):
        dst, labels = build(fill, start=f - 3, halt=4, name="rom-pulse-test")
        bench(dst, labels, f"wait 2500\npress AC\nwait 2000\nscale 1\nshot {shot}\n")
        from PIL import Image
        got = (np.array(Image.open(shot).convert("L")) < 128).astype(np.uint8)
        d = int((got != model_frame(f, fill)).sum()); bad += d
        print(f"frame {f:2d}: pixel diffs {d}")
    return bad == 0


def record_gif(fill, delay, ms=1000//FPS):
    from PIL import Image
    dst, labels = build(fill, delay)
    rec = os.path.join(ROOT, "out", "pulse-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    bench(dst, labels, f"wait 2500\npress AC\nscale 3\nwait 500\nrecord {rec} 20\nwait {round(NFR*2*1000/FPS)}\nrecord off\n")
    fr = [Image.open(os.path.join(rec, f)).convert("L") for f in sorted(os.listdir(rec))]
    w0 = model_frame(0, fill).astype(bool)
    k = next(i for i, f in enumerate(fr) if ((np.asarray(f)[1::3, 1::3] < 128) == w0).all())
    fr = fr[k::max(1, ms // 20)][:round(NFR*1000/FPS/ms)]
    path = os.path.join(HERE, "pulse-fill.gif" if fill else "pulse.gif")
    fr[0].save(path, save_all=True, append_images=fr[1:], duration=max(1, ms // 20)*20, loop=0)   # the sampling step
    return len(fr)


if __name__ == "__main__":
    fill = "fill" in sys.argv[1:]
    print("all exact:", check(fill))
    d, lo, hi = pace(fill)
    print(f"frames {lo:,}..{hi:,} cycles unpaced; delay {d} for {FPS} fps")
    build(fill, d)
    if "gif" in sys.argv[1:]: print("gif frames:", record_gif(fill, d))
