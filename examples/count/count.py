#!/usr/bin/env python3
"""A face counts from one to ten, played natively on the fx-7000G.

The head (a MakeHuman/MPFB2 model, CC0, rendered off-line in Blender, see blender/) is split at
row 32, which is exactly where the LCD's two controller halves meet. Eyes and brows live in the top
half, nose and mouth in the bottom, and each half animates on its own: a frame is any top half plus
any bottom half (halves.npz: 32 x 96 each, True = black).

The scene is a list of runs (top address, bottom address, frames to hold), 5 bytes each. Per frame
the player streams 384 bytes from the top half to controller half 0 and 384 from the bottom half to
controller half 1, 8 bytes at a time, then waits in a delay loop to hold 12 fps.

    python3 count.py         build out/rom-count, check frames against the model, record count.gif
"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, os.pardir, "tools"))
import numpy as np
from asm import Asm, CMD, DAT
import drawkernel as D

ROOT = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
HOOK, CODE, RUNS = 0x7138, 0x1800, 0x3900
FPS = float(os.environ.get("FPS", "12"))
DELAY = 0

# Mouth shapes for each number, one entry per frame at 12 fps.
WORDS = [
    ("one",   "oo oo ah ah eh ee ee"),
    ("two",   "ee oo oo oo oo oh"),
    ("three", "ee eh ee ee ee ee"),
    ("four",  "f f oh oh oh oh"),
    ("five",  "f ah ah ah ee f f"),
    ("six",   "ee ee eh ee ee ee"),
    ("seven", "ee eh eh f f eh ee ee"),
    ("eight", "eh eh ee ee ee"),
    ("nine",  "ee ah ah ah ee ee ee"),
    ("ten",   "ee eh eh eh ee ee mm"),
]
REST = 5                                           # closed-mouth frames between numbers


def timeline():
    bot = ["neutral"] * 12
    starts = []
    for i, (_, m) in enumerate(WORDS):
        starts.append(len(bot)); bot += m.split()
        bot += ["neutral"] * (REST if i < 9 else 4)
    bot += ["smile"] * 18 + ["neutral"] * 8
    top = ["neutral"] * len(bot)
    def put(at, seq):
        for j, p in enumerate(seq): top[at + j] = p
    blink = ["half", "blink", "half"]
    put(6, blink)                                  # settle in
    put(starts[0] - 2, ["raise"] * 9)              # "one!": brows up as he starts
    put(starts[3] + 7, blink)
    put(starts[6] + 9, blink)
    put(starts[9] - 1, ["raise"] * 10)             # "ten!"
    put(starts[9] + 12, ["glad"] * 16)           # pleased with himself, through the smile
    put(len(top) - 5, blink)
    return top, bot


def halves():
    z = np.load(os.path.join(HERE, "halves.npz"))
    return {k: z[k] for k in z.files}


def pack(img):                                     # 32 x 96 -> 384 LCD bytes, 4 bands
    out = bytearray(384)
    for b in range(4):
        for x in range(96):
            v = 0
            for w in range(8):
                if img[8 * b + w, x]: v |= (0x8 >> (w % 4)) << (4 * (w // 4))
            out[b * 96 + x] = v
    return out


def scene():
    top, bot = timeline(); runs = []
    for t, b in zip(top, bot):
        if runs and runs[-1][0] == t and runs[-1][1] == b and runs[-1][2] < 255: runs[-1][2] += 1
        else: runs.append([t, b, 1])
    return runs


def model(t, b):
    H = halves(); return np.vstack([H["top_" + t], H["bot_" + b]])


def build(stop_after=None, delay=None):
    H = halves(); runs = scene()
    used = sorted({"top_" + t for t, _, _ in runs} | {"bot_" + b for _, b, _ in runs})
    regions = [[0x0000, 0x1800], [0x1C00, 0x3000]]
    blobs, adr = [], {}
    for k in used:
        data = pack(H[k])
        reg = next(r for r in regions if r[1] - r[0] >= len(data))
        adr[k] = reg[0]; blobs.append((reg[0], data)); reg[0] += len(data)
    rb = b"".join(bytes([adr["top_" + t] & 0xFF, adr["top_" + t] >> 8,
                         adr["bot_" + b] & 0xFF, adr["bot_" + b] >> 8, n]) for t, b, n in runs)
    assert len(runs) <= 255 and RUNS + len(rb) <= 0x4000
    if delay is None: delay = DELAY

    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    if stop_after is not None: a.ld(0x6E, stop_after)
    a.label("cycle")
    a.ldw(1, RUNS); a.ld(0x6F, len(runs))
    a.label("run")
    a.ldm(0x10, 0x14, ireg=1, bank1=False)        # $10/$11 top, $12/$13 bottom, $14 frames to hold
    a.movrr(0x6D, 0x14)
    a.label("frame")
    a.label("A")
    for half, (lo, hi) in enumerate([(0x10, 0x11), (0x12, 0x13)]):
        a.movrr(0x57, lo); a.movrr0(0x38, 0x57); a.movrr(0x78, hi)   # I0 = this half's image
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
    assert CODE + len(code) <= 0x1C00

    dst = os.path.join(ROOT, "out", "rom-count"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read()); orig = bytes(rom1)
    for p, blob in [(CODE, code), (RUNS, rb)] + blobs:
        assert all(orig[i] == 0xFF for i in range(p, p + len(blob))), hex(p)
        rom1[p:p + len(blob)] = blob
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, len(code), sum(len(b) for _, b in blobs), len(used), runs


def bench(script, labels, dst):
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}")
    sc = os.path.join(ROOT, "out", "count.txt"); open(sc, "w").write(script)
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc],
                         capture_output=True, text=True, env=env).stderr
    return next((int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH ")), None)


if __name__ == "__main__":
    labels, dst, *_ = build(stop_after=1, delay=0)
    draw = bench("wait 2500\npress AC\nwait 500\n", labels, dst)
    DELAY = max(1, min(255, round((910000 / FPS - draw) / (20 * 256))))
    print(f"draw {draw} cycles a frame; delay {DELAY} for {FPS} fps")
    top, bot = timeline(); ok = True
    for n in (0, 7, 25, 60, 110):
        labels, dst, *_ = build(stop_after=n, delay=0)
        shot = os.path.join(ROOT, "out", f"count{n}.pgm")
        bench(f"wait 2500\npress AC\nwait 3000\nscale 1\nshot {shot}\n", labels, dst)
        got = np.array(D.read_pgm(shot), bool); diff = int((got != model(top[n], bot[n])).sum()); ok &= diff == 0
        print(f"frame {n:3d} ({top[n]}/{bot[n]}): pixel diffs {diff}")
    labels, dst, cs, ds, nh, runs = build()
    rec = os.path.join(ROOT, "out", "count-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    ms = round(1000 / FPS)
    bench(f"wait 2500\npress AC\nwait 300\nrecord {rec} {ms}\nwait {int(len(top) * 1000 / FPS)}\nrecord off\n", labels, dst)
    from PIL import Image
    fr = sorted(os.listdir(rec))
    ims = [Image.fromarray(np.where(np.array(D.read_pgm(os.path.join(rec, f)), bool), 40, 200).astype(np.uint8))
           .resize((96 * 4, 64 * 4), Image.NEAREST) for f in fr]
    gif = os.path.join(HERE, "count.gif")
    tc = [round(i * 100 / FPS) for i in range(len(ims) + 1)]   # GIF delays are centiseconds: round the running time, not each frame
    ims[0].save(gif, save_all=True, append_images=ims[1:], duration=[10 * (b - a) for a, b in zip(tc, tc[1:])], loop=0)
    print(f"code {cs} bytes, {nh} halves = {ds} bytes, {len(runs)} runs = {5 * len(runs)} bytes, "
          f"{len(top)} frames ({len(top) / FPS:.1f} s); all exact: {ok}; recorded {len(fr)} -> {gif}")
