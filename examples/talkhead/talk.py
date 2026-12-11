#!/usr/bin/env python3
"""Talking-head test: pre-rendered 1-bit head poses played back natively from external ROM.

The head poses (head turn x jaw opening) are rendered off-line in Blender and reduced to 1-bit
(heads.npz: 54 x 63, True = black). Each pose is stored as the 8 LCD bands of a 64-column box at
screen columns 16..79, so a frame is, per band: 2 blank groups, 8 groups streamed from ROM, 2 blank
groups, all 8 bytes at a time with STLEM. A frame table lists the pose for each frame of a short
"speech": a slow turn of the head with the jaw moving in syllables. A delay loop paces it.

    python3 talk.py          build out/rom-talk, check frames against the model, record talk.gif
"""
import math, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, os.pardir, "tools"))
import numpy as np
from asm import Asm, CMD, DAT
import drawkernel as D

ROOT = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
HOOK, CODE, FTAB = 0x7138, 0x1800, 0x1B00
X0, Y0 = 16, 5                       # head box: columns 16..79, rows 5..58
YAWS, JAWS = (-20, -10, 0, 10, 20), (0, 15, 30)
FPS = float(os.environ.get("FPS", "12"))


def poses():
    z = np.load(os.path.join(HERE, "heads.npz"))
    return {(y, j): z[f"y{y}_j{j}"] for y in YAWS for j in JAWS}


def screen(pose):
    img = np.zeros((64, 96), bool)
    img[Y0:Y0 + pose.shape[0], X0:X0 + pose.shape[1]] = pose
    return img


def bandbytes(img, cols):
    """LCD bytes for the given columns, band by band (rows 0-3 low nibble, 4-7 high, msb first)."""
    out = bytearray()
    for b in range(8):
        for x in cols:
            v = 0
            for w in range(8):
                if img[8 * b + w, x]: v |= (0x8 >> (w % 4)) << (4 * (w // 4))
            out.append(v)
    return out


def speech(n=96):
    """(yaw, jaw) per frame: the head drifts left and right; the jaw moves in syllables with pauses."""
    syll = "0121 0 12210 21 0 0 1221 01210 0 21 12 0  0121 0221 0 1210 0   "
    seq = []
    for f in range(n):
        yaw = YAWS[min(4, max(0, round(2 + 2 * math.sin(2 * math.pi * f / n))))]
        c = syll[f % len(syll)]
        seq.append((yaw, JAWS[int(c)] if c != " " else 0))
    return seq


def build(stop_after=None, delay=None):
    P = poses(); seq = speech()
    used = sorted(set(seq))
    regions = [[0x0000, 0x1800], [0x1C00, 0x3000], [0x3900, 0x4000]]
    blobs, adr = [], {}
    for k in used:
        data = bandbytes(screen(P[k]), range(X0, X0 + 64))
        reg = next(r for r in regions if r[1] - r[0] >= len(data))
        adr[k] = reg[0]; blobs.append((reg[0], data)); reg[0] += len(data)
    ftab = b"".join(bytes([adr[k] & 0xFF, adr[k] >> 8]) for k in seq)
    if delay is None: delay = DELAY

    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    for r in range(0x50, 0x58): a.ld(r, 0)                    # a blank group
    if stop_after is not None: a.ld(0x6E, stop_after)
    a.label("cycle")
    a.ldw(1, FTAB); a.ld(0x6F, len(seq))
    a.label("frame")
    a.label("A")
    a.ldm(0x10, 0x11, ireg=1, bank1=False)                    # this frame's pose address
    a.movrr(0x57, 0x10); a.movrr0(0x38, 0x57); a.movrr(0x78, 0x11)   # -> I0
    a.ld(0x57, 0)
    for half in (0, 1):
        D.gfx_cmd(a, half)
        a.ld(0x46, 4)
        lp = f"band{half}"; a.label(lp)
        a.stlem(0x50, 0x57, DAT); a.stlem(0x50, 0x57, DAT)
        for g in range(8):
            a.ldm(0x48, 0x4F, ireg=0, bank1=True); a.stlem(0x48, 0x4F, DAT)
        a.stlem(0x50, 0x57, DAT); a.stlem(0x50, 0x57, DAT)
        a.sb(0x46, 1); a.jmp(lp, cc="NZ")
    a.label("B")
    if delay:
        a.ld(0x44, delay); a.label("dl"); a.ld(0x45, 0xFF); a.label("di")
        a.sb(0x45, 1); a.jmp("di", cc="NZ"); a.sb(0x44, 1); a.jmp("dl", cc="NZ")
    if stop_after is not None:
        a.sb(0x6E, 1); a.jmp("halt", cc="C")
    a.sb(0x6F, 1); a.jmp("frame", cc="NZ"); a.jmp("cycle")
    a.label("halt"); a.jmp("halt")
    code = a.assemble()
    assert CODE + len(code) <= FTAB and FTAB + len(ftab) <= 0x1C00

    dst = os.path.join(ROOT, "out", "rom-talk"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read()); orig = bytes(rom1)
    for p, blob in [(CODE, code), (FTAB, ftab)] + blobs:
        assert all(orig[i] == 0xFF for i in range(p, p + len(blob))), hex(p)
        rom1[p:p + len(blob)] = blob
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, len(code), sum(len(b) for _, b in blobs), seq, P


def bench(script, labels, dst):
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}")
    sc = os.path.join(ROOT, "out", "talk.txt"); open(sc, "w").write(script)
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc],
                         capture_output=True, text=True, env=env).stderr
    return next((int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH ")), None)


if __name__ == "__main__":
    # 1. draw cost of one frame, without the delay
    labels, dst, cs, ds, seq, P = build(stop_after=1, delay=0)
    draw = bench("wait 2500\npress AC\nwait 500\n", labels, dst)
    # delay loop: about 20 cycles an inner pass, 256 passes per outer step
    DELAY = max(1, min(255, round((910000 / FPS - draw) / (20 * 256))))
    print(f"draw {draw} cycles a frame; delay {DELAY} for {FPS} fps")
    # 2. check frames against the model
    ok = True
    for n in (1, 7, 30):
        labels, dst, cs, ds, seq, P = build(stop_after=n, delay=0)
        shot = os.path.join(ROOT, "out", f"talk{n}.pgm")
        bench(f"wait 2500\npress AC\nwait 1500\nscale 1\nshot {shot}\n", labels, dst)
        got = np.array(D.read_pgm(shot), bool); want = screen(P[seq[n]])               # stop_after=n halts after frame n (0-based)
        diff = int((got != want).sum()); ok &= diff == 0
        print(f"after {n:2d} frames: pixel diffs {diff}")
    # 3. the running demo, recorded
    labels, dst, cs, ds, seq, P = build()
    rec = os.path.join(ROOT, "out", "talk-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    ms = round(1000 / FPS)
    bench(f"wait 2500\npress AC\nwait 300\nrecord {rec} {ms}\nwait {int(len(seq) * 1000 / FPS)}\nrecord off\n", labels, dst)
    from PIL import Image
    fr = sorted(os.listdir(rec))
    ims = [Image.fromarray(np.where(np.array(D.read_pgm(os.path.join(rec, f)), bool), 40, 200).astype(np.uint8))
           .resize((96 * 4, 64 * 4), Image.NEAREST) for f in fr]
    gif = os.path.join(HERE, "talk.gif")
    ims[0].save(gif, save_all=True, append_images=ims[1:], duration=ms, loop=0)
    print(f"code {cs} bytes, pose data {ds} bytes ({len(set(seq))} poses), {len(seq)} frames; "
          f"all exact: {ok}; recorded {len(fr)} frames -> {gif}")
