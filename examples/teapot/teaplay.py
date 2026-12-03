#!/usr/bin/env python3
"""Pre-rendered spinning teapot: utah.py's ray-marched frames, stored as compressed XOR edge flags,
played back on the fx-7000G with a decoder that fills and writes to the LCD in one pass.

Offline: 85 frames of a tumbling loop (utahspin.py). Each frame becomes edge flags (a pixel
xor its left neighbour), in the LCD's byte layout (a byte is 8 rows of one column), coded per band:
  2 bytes: a 12-bit mask of the band's non-empty 8-column chunks, chunk 0 in the top bit;
  per non-empty chunk: a byte mask of its non-zero columns (column 0 in the top bit), then those bytes.
Native: per band, a running xor across its 96 columns (the fill), 8 columns at a time in bank-1
$48-$4F, streamed to the LCD with one stlem per chunk. Frames sit wherever the external ROM has
room; a table of frame addresses drives the loop.
"""
import os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(ROOT, "tools")]
import extrom
import utahspin as US
from asm import Asm, CMD, DAT

NF = 85                         # as many frames as the free ROM holds
BIT = [8 >> r if r < 4 else 0x80 >> (r - 4) for r in range(8)]
CODE = 0x8000
FTAB = 0x8400                   # frame addresses: low bytes, then high bytes a page later
SEQ = US.tumble_frames          # the sequence played: a tumbling loop (US.frames: the plain yaw turn)
DELAY = 7                       # extra wait per frame, in units of 256 short loops: about 12 fps


# ---------------------------------------------------------------- offline

def flags(img):
    f = np.zeros((64, 96), np.uint8); f[:63, :95] = img
    return f ^ np.pad(f, ((0, 0), (1, 0)))[:, :-1]


def lcd_bytes(f):
    return [sum(BIT[r] for r in range(8) if f[b*8 + r, x]) for b in range(8) for x in range(96)]


def encode(img):
    L, out = lcd_bytes(flags(img)), bytearray()
    for b in range(8):
        band = L[b*96:(b + 1)*96]
        cm = sum(1 << (15 - c) for c in range(12) if any(band[c*8:c*8 + 8]))
        out += bytes([cm & 0xFF, cm >> 8])
        for c in range(12):
            ch = band[c*8:c*8 + 8]
            if any(ch):
                out.append(sum(0x80 >> k for k in range(8) if ch[k]))
                out += bytes(v for v in ch if v)
    return bytes(out)


def decode(data):
    """The player's arithmetic: LCD bytes (8 x 96) after the fill."""
    p, out = 0, []
    for b in range(8):
        cm = data[p] | data[p + 1] << 8; p += 2
        acc = 0
        for c in range(12):
            if cm >> (15 - c) & 1:
                m = data[p]; p += 1
                for k in range(8):
                    if m & (0x80 >> k): acc ^= data[p]; p += 1
                    out.append(acc)
            else:
                out += [acc]*8
    return out


def image_of(lcd):
    img = np.zeros((64, 96), np.uint8)
    for b in range(8):
        for x in range(96):
            for r in range(8):
                if lcd[b*96 + x] & BIT[r]: img[b*8 + r, x] = 1
    return img


# ---------------------------------------------------------------- native

def build_code(first, loop=True, delay=DELAY):
    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)               # display on
    a.ld0(0x20, first)                                        # frame number
    a.label("A")
    a.ldw(0, FTAB); a.ld_ro(0x40, 0x20); a.ld(0x78, (FTAB >> 8) + 1); a.ld_ro(0x41, 0x20)
    a.movrr0(0x39, 0x40); a.movrr0(0x21, 0x41); a.movrr(0x79, 0x21)          # IY = frame
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        a.ld(0x56, 4)
        a.label(f"band{half}")
        a.ldm(0x54, 0x55, ireg=1)                             # chunk mask (bank 1: rotated)
        a.ld0(0x10, 0)                                        # running xor (bank 0)
        a.ld(0x57, 12)
        a.label(f"chunk{half}")
        a.rou(0x54); a.rou(0x55); a.jmp(f"full{half}", cc="C")
        for k in range(8): a.movrr(0x48 + k, 0x10)            # empty chunk: the running value
        a.jmp(f"send{half}")
        a.label(f"full{half}")
        a.ldm(0x53, 0x53, ireg=1)                             # column mask
        for k in range(8):
            a.rou(0x53); a.jmp(f"z{half}{k}", cc="C", neg=True)
            a.ldm(0x11, 0x11, ireg=1, bank1=False)
            a.movrr(0x48 + k, 0x10); a.xorrr(0x48 + k, 0x11); a.movrr0(0x10, 0x48 + k)
            a.jmp(f"n{half}{k}")
            a.label(f"z{half}{k}"); a.movrr(0x48 + k, 0x10)
            a.label(f"n{half}{k}")
        a.label(f"send{half}")
        a.stlem(0x48, 0x4F, DAT)
        a.sb(0x57, 1); a.jmp(f"chunk{half}", cc="NZ")
        a.sb(0x56, 1); a.jmp(f"band{half}", cc="NZ")
    a.label("B")
    if not loop:
        a.jmp("B")
    if delay:
        a.ld(0x58, delay); a.ld(0x59, 0)
        a.label("dl"); a.sb(0x59, 1); a.jmp("dl", cc="NZ"); a.sb(0x58, 1); a.jmp("dl", cc="NZ")
    a.ad(0x20, 1); a.movrr(0x5A, 0x20); a.sb(0x5A, NF); a.jmp("A", cc="NZ")   # wrap by compare
    a.ld0(0x20, 0); a.jmp("A")
    return a


def layout(code_len, blobs):
    """First-fit frames into the free ranges, after the code and the frame table."""
    free = [(0x0000, 0x4000)] + [(a, b) for a, b in extrom.high_free()]
    taken = [(CODE, CODE + code_len), (FTAB, FTAB + 0x200)]
    for t0, t1 in taken:
        nf = []
        for a, b in free:
            if t1 <= a or b <= t0: nf.append((a, b)); continue
            if a < t0: nf.append((a, t0))
            if t1 < b: nf.append((t1, b))
        free = nf
    adr = []
    for d in blobs:
        k = next(i for i, (a, b) in enumerate(free) if b - a >= len(d))
        a, b = free[k]; free[k] = (a + len(d), b); adr.append(a)
    return adr, sum(b - a for a, b in free)


def build(datas, first=0, loop=True, name="rom-teaplay", delay=DELAY):
    a = build_code(first, loop, delay); code = a.assemble()
    assert CODE + len(code) <= FTAB
    adr, spare = layout(len(code), datas)
    ftab = bytes([x & 0xFF for x in adr] + [0]*(256 - NF) + [x >> 8 for x in adr])
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for o in range(0x8000):                                   # blank everything but the kept firmware
        if not any(k0 <= o < k1 for k0, k1 in extrom.KEEP): rom1[o] = 0xFF
    extrom.place(rom1, [(CODE, code), (FTAB, ftab)] + list(zip(adr, datas)))
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst, a.labels, len(code), spare


def shoot(dst, labels, script="wait 2500\npress AC\nwait 3000\nscale 1\nshot {shot}\n"):
    shot = os.path.join(ROOT, "out", "teaplay.pgm")
    sc = os.path.join(ROOT, "out", "teaplay.txt"); open(sc, "w").write(script.format(shot=shot))
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}")
    err = subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True,
                         text=True, env=env).stderr
    cyc = next((int(l.split()[1]) for l in err.splitlines() if l.startswith("BENCH ")), None)
    from PIL import Image
    img = np.array(Image.open(shot))
    return cyc, (img < 128).astype(np.uint8)


if __name__ == "__main__":
    frames = SEQ(NF)
    datas = [encode(f) for f in frames]
    for f, d in zip(frames, datas):
        img = image_of(decode(d)); assert (img[:63, :95] == f).all() and not img[63].any() and not img[:, 95].any()
    print(f"{NF} frames: {sum(map(len, datas))} bytes, {sum(map(len, datas))/NF:.0f} per frame "
          f"(min {min(map(len, datas))}, max {max(map(len, datas))}); round trip exact")
    worst = 0
    for k in (0, 9, 23, 40, 57):
        dst, labels, ncode, spare = build(datas, first=k, loop=False)
        cyc, img = shoot(dst, labels)
        ok = (img[:63, :95] == frames[k]).all()
        worst = max(worst, cyc)
        print(f"frame {k:2d}: {cyc:,} cycles ({910000/cyc:.1f} fps), LCD matches: {ok}")
    print(f"code {ncode} B, ROM left {spare} B")


def record_gif(datas, delay, path, ms=20, seconds=6):
    """Play the loop in fxbench and save what the LCD shows as a GIF."""
    from PIL import Image
    dst, labels, _, _ = build(datas, delay=delay, name="rom-teaplay-gif")
    rec = os.path.join(ROOT, "out", "teaplay-rec")
    if os.path.isdir(rec):
        for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    os.makedirs(rec, exist_ok=True)
    sc = os.path.join(ROOT, "out", "teaplay-rec.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nscale 3\nwait 500\nrecord {rec} {ms}\nwait {seconds*1000}\nrecord off\n")
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}")
    subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True, env=env)
    # keep the shots that show a whole frame (others caught the LCD mid-update), once each
    frames = SEQ(NF)
    keep, last = [], None
    for f in sorted(os.listdir(rec)):
        im = Image.open(os.path.join(rec, f)).convert("L")
        a = np.array(im)[1::3, 1::3][:63, :95] < 128
        k = next((k for k, g in enumerate(frames) if (a == g).all()), None)
        if k is not None and k != last: keep.append(im); last = k
    period = round(seconds*1000/len(keep)); keep = keep[:NF]                # one whole turn: loops seamlessly
    keep[0].save(path, save_all=True, append_images=keep[1:], duration=period, loop=0)
    return len(keep), period
