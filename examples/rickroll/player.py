#!/usr/bin/env python3
"""A short looping clip played natively on the fx-7000G / FX-8000G from rick.py's dithered frames.

Each frame is 96 chunks of 8 LCD bytes (one band of 8 columns), in LCD order: controller half 0's
bands 0-3, then half 1's. Stored per frame: a 12-byte mask (bit set = chunk changed since the frame
before, most significant bit first), each byte followed by its changed chunks' 8 bytes. Frame 0 is coded
against the last frame, so the loop closes; the first pass starts from frame 0 stored whole.

Per frame the player walks the frame buffer in RAM (768 bytes) with two pointers in step, I0 reading
and IZ writing. For every chunk it loads 8 bytes from the buffer; if the chunk changed it loads them
from the stream instead (IY); it stores them back (so both pointers advance), and sends them to the LCD.
A delay loop, timed in the emulator, holds the frame rate.

    python3 examples/rickroll/player.py CLIP [--fps 20] [rick.py framing options]
    python3 examples/rickroll/player.py FRAMES.npz [--fps 20]      96x64 frames made elsewhere (toon.py)
builds out/rom-rick, checks frames against the model pixel for pixel and records out/rick-casio.gif.
"""
import argparse, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "tools"))
import numpy as np
from asm import Asm, CMD, DAT
import drawkernel as D, extrom as XR
import rick as R

HOOK, CODE, TABLE = 0x7138, 0x1800, 0x1A00
FB = 0x4000                                  # frame buffer in RAM, 768 bytes
REGIONS = [[0x0000, 0x1800], [0x1C00, 0x3000], [0x3000, 0x3900], [0x8000, 0xC000]]


def pack(p):
    """96 x 64 pixels (True = black) -> 768 LCD bytes: band-major, rows 0-3 in the low nibble and
    4-7 in the high nibble, most significant bit first (examples/count's layout)."""
    out = np.zeros((8, 96), np.uint8)
    for w in range(8):
        out |= (p[w::8][:8].astype(np.uint8) << ((3 - w % 4) + 4 * (w // 4)))
    return out.ravel()


def encode(fbs):
    """-> per-frame blobs (mask + changed chunks), each against the frame before (frame 0 against the last)."""
    blobs = []
    for i, cur in enumerate(fbs):
        prev = fbs[i - 1].reshape(96, 8); c = cur.reshape(96, 8)
        ch = (c != prev).any(1)
        out = bytearray()
        for m in range(12):                           # each mask byte, then its changed chunks
            out += np.packbits(ch[8 * m:8 * m + 8]).tobytes() + c[8 * m:8 * m + 8][ch[8 * m:8 * m + 8]].tobytes()
        blobs.append(bytes(out))
    return blobs


def build(fbs, delay=(1, 0), stop_after=None, name="rom-rick"):
    """Frames with identical blobs share one copy (a held picture costs its table entry). A table
    longer than the 256 frames that fit at TABLE goes in the free ROM with the blobs."""
    blobs = encode(fbs); n = len(blobs)
    regions = [list(r) for r in REGIONS]
    # skip the kept firmware in the high window
    regions = regions[:3] + [list(r) for r in XR.high_free()]
    tadr = TABLE
    if 2 * n > 0x1C00 - TABLE:
        r = next(r for r in regions if r[1] - r[0] >= 2 * n); tadr = r[0]; r[0] += 2 * n
    placed, adr, seen = [], [], {}
    for b in blobs:
        if b in seen: adr.append(seen[b]); continue
        r = next(r for r in regions if r[1] - r[0] >= len(b))
        seen[b] = r[0]; adr.append(r[0]); placed.append((r[0], b)); r[0] += len(b)
    first = bytes(fbs[0])
    r = next(r for r in regions if r[1] - r[0] >= 768); fadr = r[0]; placed.append((fadr, first)); r[0] += 768
    table = b"".join(bytes([x & 0xFF, x >> 8]) for x in adr)

    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    # copy the first frame into the buffer
    a.ldw(1, fadr); a.ldw(2, FB - 1); a.ld(0x46, 96)
    a.label("init"); a.ldm(0x48, 0x4F, ireg=1, bank1=True); a.stm(0x48, 0x4F, ireg=2, bank1=True)
    a.sb(0x46, 1); a.jmp("init", cc="NZ")
    if stop_after is not None:                       # 16-bit: $6E low, $6C high + 1
        m = stop_after + 1 + (1 if (stop_after + 1) & 0xFF == 0 else 0)
        assert m == stop_after + 1, "stop_after + 1 must not be a multiple of 256"
        a.ld(0x6E, m & 0xFF); a.ld(0x6C, (m >> 8) + 1)
    assert n & 0xFF, "frame count must not be a multiple of 256"
    a.label("loop"); a.ldw(0, tadr); a.ld(0x6F, n & 0xFF); a.ld(0x6D, (n >> 8) + 1)
    a.label("frame")
    a.label("A")
    a.ldm(0x10, 0x11, ireg=0, bank1=False)            # this frame's stream address
    a.movrr(0x57, 0x10); a.movrr0(0x39, 0x57); a.movrr(0x79, 0x11)   # IY = stream
    a.movrr(0x57, 0x38); a.movrr0(0x18, 0x57); a.movrr0(0x19, 0x78)  # save the table pointer in $18/$19
    a.ldw(0, FB); a.ldw(2, FB - 1)
    for half in (0, 1):
        D.gfx_cmd(a, half)
        a.ld(0x46, 6)                                  # 6 mask bytes, 8 chunks each
        a.label(f"mb{half}")
        a.ldm(0x47, 0x47, ireg=1, bank1=True)          # mask byte
        a.ld(0x45, 8)
        a.label(f"ck{half}")
        a.ldm(0x48, 0x4F, ireg=0, bank1=True)          # the buffer's chunk (advances I0)
        a.rou(0x47); a.jmp(f"keep{half}", cc="C", neg=True)
        a.ldm(0x48, 0x4F, ireg=1, bank1=True)          # changed: the stream's chunk
        a.label(f"keep{half}")
        a.stm(0x48, 0x4F, ireg=2, bank1=True)          # back to the buffer (advances IZ)
        a.stlem(0x48, 0x4F, DAT)
        a.sb(0x45, 1); a.jmp(f"ck{half}", cc="NZ")
        a.sb(0x46, 1); a.jmp(f"mb{half}", cc="NZ")
    a.movrr(0x57, 0x18); a.movrr0(0x38, 0x57); a.movrr(0x78, 0x19)   # table pointer back
    a.label("B")
    coarse, fine = delay
    if coarse:
        a.ld(0x44, coarse); a.label("dl"); a.ld(0x45, 0xFF); a.label("di")
        a.sb(0x45, 1); a.jmp("di", cc="NZ"); a.sb(0x44, 1); a.jmp("dl", cc="NZ")
    if fine:
        a.ld(0x45, fine); a.label("df"); a.sb(0x45, 1); a.jmp("df", cc="NZ")
    a.label("E")
    if stop_after is not None:
        a.sb(0x6E, 1); a.jmp("go", cc="NZ"); a.sb(0x6C, 1); a.jmp("halt", cc="NZ", neg=True)
        a.label("go")
    a.sb(0x6F, 1); a.jmp("frame", cc="NZ")
    if n > 255:
        a.sb(0x6D, 1); a.jmp("loop", cc="NZ", neg=True); a.jmp("frame")
    a.jmp("loop")
    a.label("halt"); a.jmp("halt")
    code = a.assemble()
    assert CODE + len(code) <= TABLE and (tadr != TABLE or TABLE + len(table) <= 0x1C00)

    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    XR.wipe(rom1)
    XR.place(rom1, [(CODE, code), (tadr, table)] + placed)
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, len(code), sum(len(b) for _, b in placed) + len(table)


def fxbench(script, labels, dst, a="A", b="B"):
    env = dict(os.environ, BENCH_A=f"{labels[a]:04X}", BENCH_B=f"{labels[b]:04X}")
    sc = os.path.join(ROOT, "out", "rick.txt"); open(sc, "w").write(script)
    err = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True, env=env).stderr
    return next((int(l.split()[1]) for l in err.splitlines() if l.startswith("BENCH ")), None)


def timing(fbs, fps):
    target = 910000 / fps
    def frame(d):
        labels, dst, *_ = build(fbs, d); return fxbench("wait 2500\npress AC\nwait 400\n", labels, dst, "A", "E")
    base = frame((1, 0)); per = frame((2, 0)) - base
    coarse = max(1, int((target - base) // per))
    while coarse > 1 and frame((coarse, 0)) > target: coarse -= 1
    while frame((coarse + 1, 0)) <= target: coarse += 1
    t0 = frame((coarse, 0)); step = (frame((coarse, 101)) - t0) / 100
    fine = max(0, min(255, round((target - t0) / step)))
    print(f"frame {t0 + fine * step:.0f} cycles (target {target:.0f}, work {base - per:.0f}): delay {coarse}+{fine}")
    return coarse, fine


def screen(p):
    return np.array(p[::p.shape[0] // 64, ::p.shape[1] // 96], bool)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("clip"); ap.add_argument("--fps", type=float, default=20)
    ap.add_argument("--x0", type=int, default=0); ap.add_argument("--cw", type=int)
    ap.add_argument("--y0", type=int, default=40); ap.add_argument("--white", type=float, default=75)
    ap.add_argument("--gamma", type=float, default=1.0); ap.add_argument("--hyst", type=float, default=0.25)
    a = ap.parse_args()
    if a.clip.endswith(".npz"): pix = np.load(a.clip)["frames"].astype(bool)        # e.g. toon.py --npz
    else: pix = R.dither(R.levels(R.grey(a.clip, a.fps, a.y0, a.x0, a.cw), a.white, a.gamma, a.hyst))
    fbs = [pack(p) for p in pix]; n = len(fbs)

    # pixel checks: stop after frame k (k = 0 is the first decoded frame), screenshot, compare
    ok = True
    for k in sorted({0, 1, n // 2, n - 1, n, n + 3}):
        labels, dst, cs, ds = build(fbs, (1, 0), stop_after=k)
        shot = os.path.join(ROOT, "out", "rick-check.pgm")
        fxbench(f"wait 2500\npress AC\nwait {300 + 60 * (k + 1)}\nscale 1\nshot {shot}\n", labels, dst)
        got = np.array(D.read_pgm(shot), bool); want = pix[k % n]
        d = int((got != want).sum()); ok &= d == 0
        print(f"after {k + 1} decoded frames: {d} pixels differ")
    coarse, fine = timing(fbs, a.fps)
    labels, dst, cs, ds = build(fbs, (coarse, fine))
    print(f"code {cs} bytes, data {ds} bytes ({n} frames at {a.fps:g} fps), {'all checks pass' if ok else 'MISMATCH'}")

    rec = os.path.join(ROOT, "out", "rick-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    ms = 1000 / a.fps
    fxbench(f"wait 2500\npress AC\nrecord {rec} 5\nwait {int(3 * n * ms) + 500}\nrecord off\n", labels, dst)
    fr = [screen(np.array(D.read_pgm(os.path.join(rec, f)), bool)) for f in sorted(os.listdir(rec))]
    hits = [next((i for i, p in enumerate(pix) if (p == f).all()), None) for f in fr]
    seq = [h for i, h in enumerate(hits) if h is not None and (i == 0 or h != hits[i - 1])]
    print(f"recording: {sum(h is not None for h in hits)}/{len(hits)} samples are exact model frames; "
          f"order {'ok' if all((b - a) % n == 1 for a, b in zip(seq, seq[1:])) else 'BROKEN'}")
    from PIL import Image
    start = next(i for i, h in enumerate(hits) if h == 0)
    ims = []
    for j in range(n):
        t = start * 5 + (j + 0.5) * ms; k = min(int(round(t / 5)), len(fr) - 1)
        ims.append(Image.fromarray(np.where(fr[k], 40, 200).astype(np.uint8)).resize((384, 256), Image.NEAREST))
    out = os.path.join(ROOT, "out", "rick-casio.gif")
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=int(round(ms)), loop=0)
    print("wrote", out)
