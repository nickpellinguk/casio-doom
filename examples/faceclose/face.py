#!/usr/bin/env python3
"""Full-screen facial animation test: a close-up of eyes, nose and mouth, played natively.

Each expression is rendered off-line in Blender (see examples/talkhead/blender) as a full-screen
1-bit close-up (faces.npz: 64 x 96, True = black). A frame is a whole screen streamed from ROM to
the LCD 8 bytes at a time. The scene is a list of runs (pose, frames to hold it), stored as
(address lo, hi, count); a delay loop paces playback.

    python3 face.py          build out/rom-face, check frames against the model, record face.gif
"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, os.pardir, "tools"))
import numpy as np
from asm import Asm, CMD, DAT
import drawkernel as D

ROOT = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
HOOK, CODE, RUNS = 0x7138, 0x1800, 0x1B00
FPS = float(os.environ.get("FPS", "12"))
DELAY = 0

TALK = [("ah2", 1), ("ah", 2), ("ah2", 1), ("neutral", 1), ("ee", 2), ("neutral", 1), ("oo", 2),
        ("ah2", 1), ("ah", 1), ("ah2", 1), ("neutral", 2), ("ee", 1), ("ah2", 1), ("ah", 2),
        ("ah2", 1), ("neutral", 1), ("oo", 2), ("neutral", 3)]
BLINK = [("half", 1), ("blink", 1), ("half", 1)]
SCENE = ([("neutral", 10), ("look_l", 7), ("neutral", 2), ("look_r", 7), ("neutral", 4)] + BLINK +
         [("neutral", 4)] + TALK + [("smile2", 1), ("smile", 6), ("smile_w", 4), ("smile2", 1),
         ("neutral", 4)] + BLINK + TALK + [("frown2", 1), ("frown", 6), ("sad", 6), ("frown2", 1),
         ("neutral", 3), ("look_r", 5)] + BLINK + [("look_r", 3), ("neutral", 6)])


def faces():
    z = np.load(os.path.join(HERE, "faces.npz"))
    return {k: z[k] for k in z.files}


def pack(img):                                     # 64 x 96 -> 768 LCD bytes, band-major
    out = bytearray(768)
    for b in range(8):
        for x in range(96):
            v = 0
            for w in range(8):
                if img[8 * b + w, x]: v |= (0x8 >> (w % 4)) << (4 * (w // 4))
            out[b * 96 + x] = v
    return out


def frames():
    return [p for p, n in SCENE for _ in range(n)]


def build(stop_after=None, delay=None):
    F = faces(); used = sorted({p for p, _ in SCENE})
    regions = [[0x0000, 0x1800], [0x1C00, 0x3000], [0x3900, 0x4000]]
    blobs, adr = [], {}
    for k in used:
        data = pack(F[k])
        reg = next(r for r in regions if r[1] - r[0] >= len(data))
        adr[k] = reg[0]; blobs.append((reg[0], data)); reg[0] += len(data)
    runs = b"".join(bytes([adr[p] & 0xFF, adr[p] >> 8, n]) for p, n in SCENE)
    if delay is None: delay = DELAY

    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    if stop_after is not None: a.ld(0x6E, stop_after)
    a.label("cycle")
    a.ldw(1, RUNS); a.ld(0x6F, len(SCENE))
    a.label("run")
    a.ldm(0x10, 0x12, ireg=1, bank1=False)        # $10/$11 pose address, $12 frames to hold
    a.movrr(0x6D, 0x12)
    a.label("frame")
    a.label("A")
    a.movrr(0x57, 0x10); a.movrr0(0x38, 0x57); a.movrr(0x78, 0x11)   # I0 = pose
    for half in (0, 1):
        D.gfx_cmd(a, half)
        a.ld(0x46, 4)
        lp = f"band{half}"; a.label(lp)
        for g in range(12):
            a.ldm(0x48, 0x4F, ireg=0, bank1=True); a.stlem(0x48, 0x4F, DAT)
        a.sb(0x46, 1); a.jmp(lp, cc="NZ")
    a.label("B")
    if delay:
        a.ld(0x44, delay); a.label("dl"); a.ld(0x45, 0xFF); a.label("di")
        a.sb(0x45, 1); a.jmp("di", cc="NZ"); a.sb(0x44, 1); a.jmp("dl", cc="NZ")
    if stop_after is not None:
        a.sb(0x6E, 1); a.jmp("halt", cc="C")
    a.sb(0x6D, 1); a.jmp("frame", cc="NZ")
    a.sb(0x6F, 1); a.jmp("run", cc="NZ"); a.jmp("cycle")
    a.label("halt"); a.jmp("halt")
    code = a.assemble()
    assert CODE + len(code) <= RUNS and RUNS + len(runs) <= 0x1C00

    dst = os.path.join(ROOT, "out", "rom-face"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read()); orig = bytes(rom1)
    for p, blob in [(CODE, code), (RUNS, runs)] + blobs:
        assert all(orig[i] == 0xFF for i in range(p, p + len(blob))), hex(p)
        rom1[p:p + len(blob)] = blob
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, len(code), sum(len(b) for _, b in blobs), F


def bench(script, labels, dst):
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}")
    sc = os.path.join(ROOT, "out", "face.txt"); open(sc, "w").write(script)
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc],
                         capture_output=True, text=True, env=env).stderr
    return next((int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH ")), None)


if __name__ == "__main__":
    labels, dst, cs, ds, F = build(stop_after=1, delay=0)
    draw = bench("wait 2500\npress AC\nwait 500\n", labels, dst)
    DELAY = max(1, min(255, round((910000 / FPS - draw) / (20 * 256))))
    print(f"draw {draw} cycles a frame; delay {DELAY} for {FPS} fps")
    seq = frames(); ok = True
    for n in (0, 12, 40, 75):
        labels, dst, cs, ds, F = build(stop_after=n, delay=0)
        shot = os.path.join(ROOT, "out", f"face{n}.pgm")
        bench(f"wait 2500\npress AC\nwait 2000\nscale 1\nshot {shot}\n", labels, dst)
        got = np.array(D.read_pgm(shot), bool); diff = int((got != F[seq[n]]).sum()); ok &= diff == 0
        print(f"frame {n:3d} ({seq[n]}): pixel diffs {diff}")
    labels, dst, cs, ds, F = build()
    rec = os.path.join(ROOT, "out", "face-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    ms = round(1000 / FPS)
    bench(f"wait 2500\npress AC\nwait 300\nrecord {rec} {ms}\nwait {int(len(seq) * 1000 / FPS)}\nrecord off\n", labels, dst)
    from PIL import Image
    fr = sorted(os.listdir(rec))
    ims = [Image.fromarray(np.where(np.array(D.read_pgm(os.path.join(rec, f)), bool), 40, 200).astype(np.uint8))
           .resize((96 * 4, 64 * 4), Image.NEAREST) for f in fr]
    gif = os.path.join(HERE, "face.gif")
    ims[0].save(gif, save_all=True, append_images=ims[1:], duration=ms, loop=0)
    print(f"code {cs} bytes, {len({p for p, _ in SCENE})} poses = {ds} bytes, {len(SCENE)} runs, "
          f"{len(seq)} frames ({len(seq) / FPS:.1f} s); all exact: {ok}; recorded {len(fr)} -> {gif}")
