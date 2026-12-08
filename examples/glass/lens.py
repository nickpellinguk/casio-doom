#!/usr/bin/env python3
"""Magnifying glass over scrolling typewriter text, native, computed live.

Each frame: copy the static picture (paper, rim, handle) into a RAM frame
buffer; copy the text strip's two LCD bands from ROM at the scroll position;
then run generated straight-line code for every byte under the glass. For each
of its 8 pixels that shows text, that code loads the paper pixel it sees
(a byte, $80 = ink, at a fixed offset from a pointer that moves with the
scroll), shifts its top bit into carry and rotates it into the output byte;
fixed pixels (rim, paper above and below the text) rotate in a constant.
Then the buffer goes to the LCD.

    python3 examples/glass/lens.py [--gif out.gif]     build out/rom-lens, check frames
"""
import math, os, subprocess, sys, glob
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, os.pardir, os.pardir, "tools"))
import numpy as np
from asm import Asm, CMD, DAT
import asm as ASM
import logkernel as Kn
import drawkernel as D
import extrom as XR
import lens_model as M

ROOT = Kn.ROOT
HOOK, CODE = 0x7138, 0x1800
BG, P3 = 0x0000, 0x0300                  # static picture; text bands 3 and 4 (P4 follows P3)
TT = 0x8000                              # unpacked text: (column * TH + row) -> $80 ink / $00 paper
FB = 0x4000
STEP = 2                                 # scroll (columns) per frame
FPS = float(os.environ.get("FPS", "20"))
PERIOD = 910000 / FPS

OUT, LDR, B0 = 0x00, 0x01, 0x11
TBL, TBH, P3L, P3H, P4L, P4H, FCL, FCH = 0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67
K_T, K_P, K_P2 = 0x18, 0x1A, 0x1C          # bank-0 pairs: TH * STEP, STEP, STEP


def pack(img):
    out = bytearray(768)
    for b in range(8):
        for x in range(96):
            v = 0
            for w in range(8):
                if img[8 * b + w, x]: v |= (0x8 >> (w % 4)) << (4 * (w // 4))
            out[b * 96 + x] = v
    return bytes(out)


def rou0(a, reg):
    a.buf += bytes([0xEE, ASM._byte1_for_reg(0xEE, reg) & 0x7F])


def i_from(a, ireg, lo, hi):
    a.movrr0(0x38 + ireg, lo); a.movrr0(B0, hi); a.movrr(0x78 + ireg, B0)


def lens_bytes(tab, bg):
    """{band: {x: [(kind, value) for w in rotate order]}}; kind 'L' = load (offset), 'K' = constant bit."""
    look = {}
    for (x, y), st in tab.items():
        if x > 95 or y > 63: continue
        if st is not None and M.TY <= st[1] < M.TY + M.TH:
            look[(x, y)] = st[0] * M.TH + st[1] - M.TY
    out = {}
    for (x, y) in tab:                              # bytes showing magnified text, and every
        if x < 96 and ((x, y) in look or M.TY <= y < M.TY + M.TH):    # glass byte the text copy overwrote
            out.setdefault(y // 8, {}).setdefault(x, None)
    for b, cols in out.items():
        for x in cols:
            px = []
            for w in (4, 5, 6, 7, 0, 1, 2, 3):
                y = 8 * b + w
                if (x, y) in look: px.append(('L', look[(x, y)]))
                elif M.TY <= y < M.TY + M.TH and math.hypot(x - M.CX, y - M.CY) >= M.RR:
                    px.append(('L', y - M.TY))                     # plain text beside the glass
                else: px.append(('K', int(bg[y, x])))
            cols[x] = px
    return out


def emit(W, lens, stop_after=None, delay=(0, 0)):
    a = Asm(CODE); L = Kn.L
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ld0(K_T, M.TH * STEP); a.ld0(K_T + 1, 0)
    a.ld0(K_P, STEP); a.ld0(K_P + 1, 0); a.ld0(K_P2, STEP); a.ld0(K_P2 + 1, 0)
    if stop_after is not None: a.ld(0x6E, stop_after & 0xFF); a.ld(0x6D, stop_after >> 8)
    nfr = W // STEP
    p4 = P3 + W + 96
    a.label("cycle")
    for r, v in ((TBL, TT), (P3L, P3), (P4L, p4), (FCL, nfr)):
        a.ld(r, v & 0xFF); a.ld(r + 1, v >> 8)
    a.ldw(0, BG); a.ldw(2, FB - 1); a.ld(0x57, 96)                  # picture -> buffer, once: each frame
    a.label("bg")                                                     # rewrites the text bands and the glass
    a.ldm(0x48, 0x4F, ireg=0, bank1=True); a.stm(0x48, 0x4F, ireg=2, bank1=True)
    a.sb(0x57, 1); a.jmp("bg", cc="NZ")
    a.label("frame")
    a.label("A")
    for band, (lo, hi) in ((3, (P3L, P3H)), (4, (P4L, P4H))):         # the text's two bands
        i_from(a, 0, lo, hi); a.ldw(2, FB + 96 * band - 1); a.ld(0x57, 12)
        lp = L("tx"); a.label(lp)
        a.ldm(0x48, 0x4F, ireg=0, bank1=True); a.stm(0x48, 0x4F, ireg=2, bank1=True)
        a.sb(0x57, 1); a.jmp(lp, cc="NZ")
    for band in sorted(lens):                                         # under the glass
        cols = lens[band]
        i_from(a, 0, TBL, TBH); a.ldw(2, FB + 96 * band)
        at = 0
        for x in sorted(cols):
            step = (x - at) * M.TH
            while step: k = min(step, 255); a.adw(0, k); step -= k
            at = x
            for kind, v in cols[x]:
                if kind == 'L':
                    assert -255 <= v <= 255, v
                    a.ld_io(LDR, 0, abs(v), minus=v < 0); a.biu(LDR)
                    rou0(a, OUT)
                elif v: a.stc(0x5F); rou0(a, OUT)
                else: a.biu(OUT)                                  # paper: shift in a 0
            a.st_io(OUT, 2, x)
    for bank in (0, 1):                                               # buffer -> LCD
        D.gfx_cmd(a, bank)
        a.ldw(0, FB + 384 * bank); a.ld(0x57, 48)
        lp = L("lcd"); a.label(lp)
        a.ldm(0x48, 0x4F, ireg=0, bank1=True); a.stlem(0x48, 0x4F, DAT)
        a.sb(0x57, 1); a.jmp(lp, cc="NZ")
    a.label("B")
    a.ld(0x5A, delay[0]); a.ld(0x5B, delay[1])
    a.label("dl"); a.sb(0x5B, 1); a.jmp("dl", cc="C", neg=True)
    a.sb(0x5A, 1); a.jmp("dl", cc="C", neg=True)
    if stop_after is not None:
        a.sb(0x6E, 1); a.jmp("go", cc="C", neg=True); a.sb(0x6D, 1); a.jmp("halt", cc="C")
        a.label("go")
    a.addm(TBL, K_T, 2); a.addm(P3L, K_P, 2); a.addm(P4L, K_P2, 2)
    a.sb(FCL, 1); a.jmp("fz", cc="C", neg=True); a.sb(FCH, 1)
    a.label("fz")
    a.movrr0(B0, FCH); a.movrr(0x57, B0); a.movrr0(B0, FCL); a.orrr(0x57, B0); a.an(0x57, 0xFF)
    a.jmp("frame", cc="NZ"); a.jmp("cycle")
    a.label("halt"); a.jmp("halt")
    return a


def data():
    strip = M.text_strip(); W = strip.shape[1]
    W += W % STEP                                                    # whole number of frames
    strip = np.hstack([strip, np.zeros((M.TH, W - strip.shape[1]), np.uint8)])
    ext = np.hstack([strip, strip[:, :96]])                           # columns past the end wrap
    tt = bytes(0x80 if ext[v, u] else 0 for u in range(ext.shape[1]) for v in range(M.TH))
    p3 = bytes(sum(((0x8 >> (w % 4)) << (4 * (w // 4))) for w in range(8) if ext[w, u]) for u in range(W + 96))
    p4 = bytes(sum(((0x8 >> (w % 4)) << (4 * (w // 4))) for w in range(8) if ext[8 + w, u]) for u in range(W + 96))
    return strip, W, tt, p3, p4


def build(stop_after=None, delay=(0, 0)):
    strip, W, tt, p3, p4 = data()
    tab = M.table(); bg = M.background()
    lens = lens_bytes(tab, bg)
    code = emit(W, lens, stop_after, delay).assemble()
    a = emit(W, lens, stop_after, delay); a.assemble()
    assert CODE + len(code) <= 0x4000, f"code {len(code)} bytes"
    assert P3 + len(p3) + len(p4) <= CODE and TT + len(tt) <= XR.high_free()[0][1]
    dst = os.path.join(ROOT, "out", "rom-lens"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    XR.wipe(rom1)
    XR.place(rom1, [(BG, pack(bg)), (P3, p3), (P3 + len(p3), p4), (TT, tt), (CODE, code)])
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, len(code), len(tt) + len(p3) + len(p4) + 768, (strip, W, tab, bg)


def model(n, ctx):
    strip, W, tab, bg = ctx
    return M.frame((n * STEP) % W, strip, tab, bg)


def bench(labels, dst, n):
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}")
    sc = os.path.join(ROOT, "out", "lens.txt")
    shot = os.path.join(ROOT, "out", f"lens{n}.pgm")
    open(sc, "w").write(f"wait 2500\npress AC\nwait {800 + n * 120}\nscale 1\nshot {shot}\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc],
                         capture_output=True, text=True, env=env).stderr
    cyc = next((int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH ")), None)
    return cyc, np.array(D.read_pgm(shot))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gif", help="record the emulator's screen to this GIF")
    o = ap.parse_args()
    labels, dst, cs, ds, ctx = build(stop_after=0)
    cyc, _ = bench(labels, dst, 0)
    pad = max(0, round((PERIOD - cyc) / 20) - 1); delay = divmod(pad, 257); delay = (delay[0], min(delay[1], 255))
    print(f"frame {cyc} cycles unpadded = {910000 / cyc:.1f} fps; padded to {FPS:g} fps")
    ok = True
    for n in (0, 1, 7, 40, 150, ctx[1] // STEP + 3):
        labels, dst, cs, ds, ctx = build(stop_after=n, delay=delay)
        _, got = bench(labels, dst, n)
        diff = int((got != model(n, ctx)).sum()); ok &= diff == 0
        print(f"frame {n:3d}: pixel diffs {diff}")
    nfr = ctx[1] // STEP
    print(f"code {cs} bytes, data {ds} bytes, {nfr} frames per pass; all exact: {ok}")
    if o.gif:
        from PIL import Image
        labels, dst, *_ = build(delay=delay)
        rec = os.path.join(ROOT, "out", "lens-rec"); os.makedirs(rec, exist_ok=True)
        for f in glob.glob(os.path.join(rec, "*.pgm")): os.remove(f)
        ms = round(PERIOD / 910)
        sc = os.path.join(ROOT, "out", "lens-rec.txt")
        open(sc, "w").write(f"wait 2500\npress AC\nscale 1\nrecord {rec} {ms} {labels['B']:04X}\n"
                            f"wait {2 * nfr * ms + 1000}\nrecord off\n")
        subprocess.run([os.path.join(ROOT, "build/fxrun"), "-d", dst, sc], check=True)
        shots = [np.array(D.read_pgm(f)) for f in sorted(glob.glob(os.path.join(rec, "*.pgm")))]
        m0 = model(0, ctx)
        s0 = next(i for i, x in enumerate(shots) if (x != m0).sum() == 0 and i + nfr <= len(shots))
        loop = shots[s0:s0 + nfr]
        assert all((x != model(k, ctx)).sum() == 0 for k, x in enumerate(loop)), "recording missed or repeated a frame"
        ims = [Image.fromarray(np.where(x[:63, :95], 40, 200).astype(np.uint8))
               .resize((3 * 95, 3 * 63), Image.NEAREST) for x in loop]
        ims[0].save(o.gif, save_all=True, append_images=ims[1:], duration=ms, loop=0)
        print(f"recorded {len(ims)} frames -> {o.gif}")
