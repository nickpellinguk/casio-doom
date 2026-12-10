#!/usr/bin/env python3
"""Native playback of the stunt over the road loop, from external ROM.

Frame n shows background frame phase[n] (n % 4 while cruising, slowing to a stop after the crash) with car frame n's delta XORed in. Per band: copy the
background band (ROM) into a RAM buffer, XOR in this frame's runs for the band, stream to the LCD.

Delta stream, per frame, per band: a run count, then per run: start column (as the store
pointer's low byte, BUF + c), length, and that many XOR bytes.

    python3 player.py          build out/rom-outrun and check frames against the model
"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, os.pardir, os.pardir, "tools")]
import numpy as np
from asm import Asm, CMD, DAT
import logkernel as Kn, drawkernel as D, extrom as X
import road as R, car as C

ROOT = Kn.ROOT
HOOK, CODE = Kn.HOOK, 0x8000
BG = 0x0000                       # 4 frames x 8 bands x 96 bytes, packed
DELTA = [(0x0C00, 0x3000), (0x8400, 0x9FD0), (0xA0A0, 0xB120), (0xB140, 0xC000)]   # free ROM for the frames' deltas
FTL, FTH, BGL, BGH = 0x3000, 0x3100, 0x3200, 0x3300   # frame -> delta address; (f*8 + band) -> bg band address
BUF = 0x4100                      # RAM: the band being built, columns at +1..+96
TT = 0x3600                       # the title: mask and ink for bands 0-3 (768 bytes)
BGF = 0x3500                      # per-frame background frame x 8
DLY = 0x3400                      # per-frame delay counts
FPS = 12.5                        # steady playback rate at 910 kHz
TAIL = 12                         # frames held on the stopped road, the car at rest, before it loops


def bit(w): return (0x8 >> (w % 4)) << (4*(w // 4))


def bands(img):
    """96x64 0/1 -> 8 bands x 96 LCD bytes."""
    a = np.asarray(img)
    out = np.zeros((8, 96), np.uint8)
    for w in range(8):
        out |= (a[w::8][:8] if False else a.reshape(8, 8, 96)[:, w, :]).astype(np.uint8) * bit(w)
    return out


def frames():
    bgs = [np.array(R.frame(f)) for f in range(4)]
    S = C.states()
    ph = C.phases(S, TAIL)
    imgs = [C.composite(f, C.car_frame(s), bgs) for s, f in zip(S, ph)]
    imgs += [C.composite(f, C.car_frame(S[-1]), bgs) for f in ph[len(S):]]  # stopped: the car at rest, held
    return bgs, imgs, ph


def shown(imgs):
    """What the screen shows: the title laid over the opening frames (the player adds it natively)."""
    t = C.title_layer()
    return [np.where(t >= 0, t, im) if n < C.TITLE else np.asarray(im) for n, im in enumerate(imgs)]


def title_table():
    """Bands 0-3, per 8-column group: 8 mask bytes (keep the background) then 8 ink bytes."""
    t = C.title_layer()
    assert (t[32:] < 0).all()
    m, ink = bands((t >= 0).astype(int)), bands((t == 1).astype(int))
    out = bytearray()
    for b in range(4):
        for g in range(12):
            out += bytes(~m[b, 8*g:8*g + 8] & 0xFF) + bytes(ink[b, 8*g:8*g + 8])
    return bytes(out)


def tables():
    bgs, imgs, ph = frames()
    bg = bytearray(4*8*96)
    bgl, bgh = bytearray(32), bytearray(32)
    for f in range(4):
        B = bands(bgs[f])
        for b in range(8):
            adr = BG + (f*8 + b)*96                                      # packed: 96 bytes a band
            bg[adr - BG:adr - BG + 96] = bytes(B[b])
            bgl[f*8 + b], bgh[f*8 + b] = adr & 0xFF, adr >> 8
    chunks = []; ftl, fth = bytearray(), bytearray()
    for n, img in enumerate(imgs):
        stream = bytearray()
        d = bands(img) ^ bands(bgs[ph[n]])
        for b in range(8):
            runs, c = [], 0
            while c < 96:
                if d[b, c]:
                    e = c
                    while e < 96 and (d[b, e] or (e + 1 < 96 and d[b, e + 1] and e + 2 < 96 and d[b, e + 2])): e += 1
                    runs.append((c, d[b, c:e])); c = e
                else: c += 1
            assert len(runs) < 256
            stream.append(len(runs))
            for c, r in runs: stream += bytes([(BUF & 0xFF) + c, len(r)]) + bytes(r)
        chunks.append(bytes(stream))
    regions = [list(r) for r in DELTA]; placed = []                    # first fit, frame by frame
    for ch in chunks:
        r = next(r for r in regions if r[1] - r[0] >= len(ch))
        placed.append((r[0], ch)); ftl.append(r[0] & 0xFF); fth.append(r[0] >> 8); r[0] += len(ch)
    bgf = bytes(8*f for f in ph)
    return imgs, dict(tt=title_table(), bgf=bgf, bg=bytes(bg), bgl=bytes(bgl), bgh=bytes(bgh), deltas=placed, ftl=bytes(ftl), fth=bytes(fth))


def emit(a, nfr, stop_after=None, delays=None):
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)                     # display on
    a.ld0(0x10, 0)                                                  # n
    if stop_after is not None: a.ld(0x6E, stop_after & 0xFF); a.ld(0x6D, stop_after >> 8)
    a.label("frame"); a.label("A")
    a.ldw(1, FTL); a.ld_ro(0x50, 0x10, ireg=1); a.ldw(1, FTH); a.ld_ro(0x51, 0x10, ireg=1)
    a.movrr0(0x38, 0x50); a.movrr0(0x1E, 0x51); a.movrr(0x78, 0x1E)  # I0 = this frame's deltas
    a.ldw(1, BGF); a.ld_ro(0x57, 0x10, ireg=1); a.movrr0(0x11, 0x57)  # 8 * this frame's background
    a.ld(0x5C, TT & 0xFF); a.ld(0x5D, TT >> 8)                      # the title's mask and ink: next band's
    a.ld0(0x19, 0)
    a.label("band")
    nb, b1 = Kn.L("nb"), Kn.L("b1")
    a.movrr(0x57, 0x19); a.an(0x57, 0x03); a.jmp(nb, cc="NZ")
    a.movrr(0x57, 0x19); a.an(0x57, 0x04); a.jmp(b1, cc="NZ")
    D.gfx_cmd(a, 0); a.jmp(nb)
    a.label(b1); D.gfx_cmd(a, 1)
    a.label(nb)
    nt = Kn.L("nt")                                                 # $16 = 1: lay the title over this band
    a.ld0(0x16, 0)
    a.movrr(0x57, 0x10); a.sb(0x57, C.TITLE); a.jmp(nt, cc="C", neg=True)
    a.movrr(0x57, 0x19); a.an(0x57, 0x04); a.jmp(nt, cc="NZ")
    a.ld0(0x16, 1)
    a.label(nt)
    # background band -> BUF
    a.movrr(0x57, 0x11); a.addrr(0x57, 0x19); a.movrr0(0x14, 0x57)
    a.ldw(1, BGL); a.ld_ro(0x5A, 0x14, ireg=1); a.ldw(1, BGH); a.ld_ro(0x5B, 0x14, ireg=1)
    a.movrr0(0x39, 0x5A); a.movrr0(0x1E, 0x5B); a.movrr(0x79, 0x1E)
    a.ldw(2, BUF)
    a.ld(0x47, 12)
    a.label("cp"); a.ldm(0x48, 0x4F, ireg=1); a.stm(0x48, 0x4F, ireg=2); a.sb(0x47, 1); a.jmp("cp", cc="NZ")
    # runs
    a.ldm(0x46, 0x46, ireg=0); a.an(0x46, 0xFF); a.jmp("send", cc="NZ", neg=True)
    a.label("run")
    a.ldm(0x45, 0x45, ireg=0); a.ldm(0x44, 0x44, ireg=0)
    a.movrr0(0x3A, 0x45); a.movrr0(0x12, 0x45); a.ad(0x12, 1); a.movrr(0x57, 0x12); a.movrr0(0x39, 0x57)
    a.ld(0x79, BUF >> 8); a.ld(0x7A, BUF >> 8)
    a.label("xb")
    a.ldm(0x48, 0x48, ireg=0); a.ldm(0x49, 0x49, ireg=1)
    a.movrr0(0x20, 0x48); a.xorrr(0x49, 0x20); a.stm(0x49, 0x49, ireg=2)
    a.sb(0x44, 1); a.jmp("xb", cc="NZ")
    a.sb(0x46, 1); a.jmp("run", cc="NZ")
    # BUF -> LCD
    a.label("send")
    a.ldw(1, BUF + 1); a.ld(0x47, 12)
    a.movrr(0x57, 0x16); a.an(0x57, 1); a.jmp("sd", cc="NZ", neg=True)
    a.movrr0(0x3A, 0x5C); a.movrr0(0x1E, 0x5D); a.movrr(0x7A, 0x1E)  # I2 = title data
    a.label("st"); a.ldm(0x48, 0x4F, ireg=1); a.ldm(0x00, 0x07, ireg=2, bank1=False); a.ldm(0x08, 0x0F, ireg=2, bank1=False)
    a.andm(0x48, 0x00); a.orm(0x48, 0x08); a.stlem(0x48, 0x4F, DAT); a.sb(0x47, 1); a.jmp("st", cc="NZ")
    a.movrr(0x5C, 0x3A); a.movrr0(0x1E, 0x7A); a.movrr(0x5D, 0x1E)
    a.jmp("nxb")
    a.label("sd"); a.ldm(0x48, 0x4F, ireg=1); a.stlem(0x48, 0x4F, DAT); a.sb(0x47, 1); a.jmp("sd", cc="NZ")
    a.label("nxb")
    a.ad(0x19, 1); a.movrr(0x57, 0x19); a.an(0x57, 0x08); a.jmp("band", cc="NZ", neg=True)
    a.label("B")
    if stop_after is not None:
        a.sb(0x6E, 1); a.jmp("go", cc="C", neg=True); a.sb(0x6D, 1); a.jmp("halt", cc="C")
        a.label("go")
    if delays is not None:                                          # pad the frame: count x (16-step loop)
        a.ldw(1, DLY); a.ld_ro(0x50, 0x10, ireg=1); a.an(0x50, 0xFF); a.jmp("nod", cc="NZ", neg=True)
        a.label("dl"); a.ld(0x51, 16); a.label("di"); a.sb(0x51, 1); a.jmp("di", cc="NZ")
        a.sb(0x50, 1); a.jmp("dl", cc="NZ")
        a.label("nod")
    a.ad(0x10, 1); a.movrr(0x57, 0x10); a.sb(0x57, nfr); a.jmp("frame", cc="NZ")
    a.ld0(0x10, 0); a.jmp("frame")
    a.label("halt"); a.jmp("halt")


def build(stop_after=None, name="rom-outrun", delays=None):
    imgs, tb = tables()
    if delays is None: delays = pace(len(imgs))
    a = Asm(CODE)
    emit(a, len(imgs), stop_after, delays)
    code = a.assemble()
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    X.wipe(rom1)
    X.place(rom1, [(CODE, code), (BG, tb["bg"]), (FTL, tb["ftl"]), (FTH, tb["fth"]),
                   (BGL, tb["bgl"]), (BGH, tb["bgh"]), (DLY, bytes(delays)), (BGF, tb["bgf"]), (TT, tb["tt"])] + tb["deltas"])
    rom1[HOOK:HOOK+3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, imgs, len(code), sum(len(c) for _, c in tb["deltas"])


def marks(n, delays):
    """Cycles from each frame's start to the next, playing with the given delay table."""
    labels, dst, imgs, *_ = build(name="rom-outrun-test", delays=delays)
    sc = os.path.join(ROOT, "out", "outrun.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait {n*120 + 500}\n")
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}", BENCH_M=f"{labels['A']:04X}")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True, env=env).stderr
    m = [int(l.split()[1]) for l in out.splitlines() if l.startswith("MARK")]
    return [b - a for a, b in zip(m, m[1:])][:n]


def pace(n):
    """A delay table that pads every frame to 910000/FPS cycles, calibrated on the emulator."""
    p = os.path.join(HERE, "delays.bin")
    if os.path.exists(p) and len(open(p, "rb").read()) == n: return list(open(p, "rb").read())
    d0 = marks(n, [0]*n); d1 = marks(n, [100]*n)
    step = (sum(d1) - sum(d0))/(100*n)
    T = 910000/FPS
    dl = [max(0, min(255, round((T - c)/step))) for c in d0]
    open(p, "wb").write(bytes(dl))
    return dl


def run(nframes):
    """Play nframes frames and halt; returns (cycles of the last frame, image, imgs)."""
    labels, dst, imgs, cs, ns = build(stop_after=nframes, name="rom-outrun-test")
    shot = os.path.join(ROOT, "out", "outrun.pgm")
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}")
    sc = os.path.join(ROOT, "out", "outrun.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait 200\nwait {1000 + nframes*90}\nscale 1\nshot {shot}\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True, env=env).stderr
    cyc = [int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH ")]
    return cyc, D.read_pgm(shot), imgs, cs, ns


if __name__ == "__main__":
    ok = True
    for n in (0, 27, 28, 48, 60, 74, 88, 94, 100, 130, 156, 168):
        cyc, got, imgs, cs, ns = run(n)
        want = shown(imgs)[n % len(imgs)]
        diff = int((np.array(got) != np.asarray(want)).sum())
        ok &= diff == 0
        print(f"frame {n:3d}: pixel diffs {diff}   cycles {cyc[-1] if cyc else None}")
    print(f"code {cs} bytes, delta stream {ns} bytes, {len(imgs)} frames; all exact: {ok}")
    build()
    if "gif" in sys.argv[1:]: print("gif frames:", record_gif())


def record_gif(path=os.path.join(HERE, "outrun.gif"), ms=80, loops=1):
    """Record the ROM on the emulator in real time, one pass of the loop."""
    from PIL import Image
    labels, dst, imgs, *_ = build()
    rec = os.path.join(ROOT, "out", "outrun-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    sc = os.path.join(ROOT, "out", "outrun-rec.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nscale 3\nwait 200\nrecord {rec} 20\nwait {round(len(imgs)*(loops + 1)*1000/FPS)}\nrecord off\n")
    subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True,
                   env=dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}"))
    fr = [Image.open(os.path.join(rec, f)).convert("L") for f in sorted(os.listdir(rec))]
    want = np.asarray(shown(imgs)[0]).astype(bool)                       # start the loop on the stunt's first frame
    k = next(i for i, f in enumerate(fr) if ((np.asarray(f)[1::3, 1::3] < 128) == want).all())
    fr = fr[k::ms // 20][:round(len(imgs)*loops*1000/FPS/ms)]     # 20 ms samples -> one every ms
    fr[0].save(path, save_all=True, append_images=fr[1:], duration=ms, loop=0)
    return len(fr)
