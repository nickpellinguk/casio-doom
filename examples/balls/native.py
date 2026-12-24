"""Bouncing balls, natively: the model's 240-frame loop at 20 fps, drawn from pre-shifted sprites.

Per frame: bands 0-6 cleared, band 7 (the floor) copied in, then the frame's items from the frame table, each
[sprite lo, hi, dest lo, hi, bands]: a shadow (1 band) or a ball (3 bands), drawn as 2 blocks of 8 columns a
band: buffer byte = byte & keep | ink, 8 bytes at a time (multi-byte AND and OR). A ball's sprite comes in 8
copies, one per row offset within a band, so any position is a straight copy. Then the buffer to the LCD.

Data: S<i><s> ball i at row offset s: 3 bands x 2 blocks x (8 keep, 8 ink); W<w> the shadow w px either side;
FLOOR band 7 (96 bytes); FT the frame table, 10 items a frame.

    python3 examples/balls/native.py [check] [gif]
"""
import os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(ROOT, "tools")]
import extrom
from asm import Asm, CMD, DAT
import model as M

CODE, FB = 0x8000, 0x4000
BIT = [8, 4, 2, 1, 0x80, 0x40, 0x20, 0x10]
ADDR = {}
FRAME_CYC = 910_000 // M.FPS


def col_byte(img, b, x):
    return sum(BIT[k] for k in range(8) if img[8 * b + k, x])


def enc_blocks(ink, mask, nb):
    """nb bands x 2 blocks x (8 keep, 8 ink) for a 16-column, 8 nb-row canvas."""
    out = []
    for b in range(nb):
        keep = [255 ^ col_byte(mask, b, x) for x in range(16)]
        inkb = [col_byte(ink & mask, b, x) for x in range(16)]
        for k in (0, 8): out += keep[k:k + 8] + inkb[k:k + 8]
    return bytes(out)


def sprite_data(i, s):
    ink, m = M.SPRITES[i]; n = ink.shape[0]
    ci, cm = np.zeros((24, 16), bool), np.zeros((24, 16), bool)
    ci[s:s + n, :n] = ink; cm[s:s + n, :n] = m
    return enc_blocks(ci, cm, 3)


def shadow_data(w):
    ci = np.zeros((8, 16), bool); ci[M.FLOOR % 8, 0:2 * w + 1:2] = True
    return enc_blocks(ci, ci, 1)


def floor_band():
    img = M.frame_bg()
    return bytes(col_byte(img, 7, x) for x in range(96))


def items(t):
    out = []
    for i in range(len(M.BALLS)):
        x, y, h = M.place(i, t); w = M.shadow_w(h)
        out.append((f"W{w}", FB + 256 * 7 + 8 + x + M.R - w - 1, 1))
    for i in M.ORDER:
        x, y, _ = M.place(i, t)
        out.append((f"S{i}{y % 8}", FB + 256 * (y // 8) + 8 + x - 1, 3))
    return out


def data():
    blobs = {f"S{i}{s}": sprite_data(i, s) for i in range(len(M.BALLS)) for s in range(8)}
    blobs.update({f"W{w}": shadow_data(w) for w in range(2, M.R + 1)})
    blobs["FLOOR"] = floor_band()
    blobs["FT"] = bytes(5 * 10 * M.LOOP)
    return blobs


def fill_ft(blobs):
    blobs["FT"] = bytes(v for t in range(M.LOOP) for nm, d, nb in items(t)
                        for v in (ADDR[nm] & 255, ADDR[nm] >> 8, d & 255, d >> 8, nb))


def emit(a, stop, delay):
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.label("R")
    a.ldw(1, ADDR["FT"]); a.ld(0x56, stop or M.LOOP)
    a.label("F")
    a.ldm_fill(0x70, 0x77, 0)                       # bands 0-6 clear, band 7 the floor
    a.ldw(2, FB + 7); a.ld(0x46, 7)
    a.label("cl_b"); a.ld0(0x3A, 7); a.ld(0x47, 12)
    a.label("cl_c"); a.stm(0x70, 0x77, ireg=2); a.sb(0x47, 1); a.jmp("cl_c", cc="NZ")
    a.sb(0x7A, 0xFF); a.sb(0x46, 1); a.jmp("cl_b", cc="NZ")
    a.ld0(0x3A, 7); a.ldw(0, ADDR["FLOOR"]); a.ld(0x47, 12)
    a.label("fl"); a.ldm(0x48, 0x4F, ireg=0); a.stm(0x48, 0x4F, ireg=2); a.sb(0x47, 1); a.jmp("fl", cc="NZ")
    a.ld(0x5E, 10)
    a.label("it")                                   # [sprite lo, hi, dest lo, hi, bands]
    a.ldm(0x38, 0x38, ireg=1, bank1=False); a.ldm(0x78, 0x78, ireg=1)
    a.ldm(0x59, 0x59, ireg=1); a.ldm(0x7A, 0x7A, ireg=1); a.ldm(0x5D, 0x5D, ireg=1)
    a.label("bl"); a.movrr0(0x3A, 0x59)
    for _ in range(2):
        a.ldm(0x60, 0x67, ireg=0); a.ldm(0x68, 0x6F, ireg=0)          # keep, ink
        a.ldm_io(0x10, 0x17, 2, 1)                                      # the buffer's 8 bytes
        a.andm0(0x10, 0x60, 8); a.orm0(0x10, 0x68, 8); a.stm(0x10, 0x17, ireg=2, bank1=False)
    a.sb(0x7A, 0xFF); a.sb(0x5D, 1); a.jmp("bl", cc="NZ")
    a.sb(0x5E, 1); a.jmp("it", cc="NZ")
    a.ldw(0, FB + 8)                                # the buffer to the LCD
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        a.ld(0x46, 4)
        a.label(f"sh_b{half}"); a.ld0(0x38, 8); a.ld(0x47, 12)
        a.label(f"sh_c{half}"); a.ldm(0x48, 0x4F, ireg=0); a.stlem(0x48, 0x4F, DAT)
        a.sb(0x47, 1); a.jmp(f"sh_c{half}", cc="NZ")
        a.sb(0x78, 0xFF); a.sb(0x46, 1); a.jmp(f"sh_b{half}", cc="NZ")
    hi, lo = divmod(max(1, delay) - 1, 256)         # pad the frame to 1/20 s
    a.ld(0x5B, lo + 1); a.ld(0x5C, hi)
    a.label("dl"); a.sb(0x5B, 1); a.jmp("dl", cc="NZ"); a.sb(0x5C, 1); a.jmp("dl", cc="C", neg=True)
    a.sb(0x56, 1); a.jmp("F", cc="NZ")
    if stop:
        a.label("halt"); a.jmp("halt")
    a.jmp("R")


def free_ranges():
    return [list(r) for r in extrom.high_free()] + [[0x1000, 0x4000]]


def place(sizes, start):
    free = [[max(lo, start) if lo <= start < hi else lo, hi] for lo, hi in free_ranges() if hi > start or lo < 0x8000]
    out = {}
    for k in sorted(sizes, key=lambda k: -sizes[k]):
        r = next((r for r in free if r[1] - r[0] >= sizes[k]), None)
        assert r, f"no room for {k}"
        out[k] = r[0]; r[0] += sizes[k]
    return out


DELAY = 1


def build(name="rom-balls", stop=0, delay=None):
    delay = DELAY if delay is None else delay
    blobs = data()
    for k in blobs: ADDR.setdefault(k, 0)
    for it in range(2):
        a = Asm(CODE); emit(a, stop, delay); code = a.assemble()
        ADDR.update(place({k: len(v) for k, v in blobs.items()}, CODE + len(code)))
    fill_ft(blobs)
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    extrom.wipe(rom1)
    extrom.place(rom1, [(CODE, code)] + [(ADDR[k], v) for k, v in blobs.items()])
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst, a.labels, len(code), sum(len(v) for v in blobs.values())


def bench(dst, script, env=None):
    sc = os.path.join(ROOT, "out", "balls.txt"); open(sc, "w").write(script)
    return subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True, text=True,
                          env=dict(os.environ, BENCH_RAM2K="1", **(env or {"BENCH_A": "0000", "BENCH_B": "0000"}))).stderr


def shoot(n):
    from PIL import Image
    dst, *_ = build("rom-balls-test", stop=n)
    shot = os.path.join(ROOT, "out", "balls.pgm")
    bench(dst, f"wait 2500\npress AC\nwait {500 + 60 * n}\nscale 1\nshot {shot}\n")
    return np.array(Image.open(shot))[:64, :96] < 128


def period(delay):
    dst, labels, _, _ = build("rom-balls-test", delay=delay)
    err = bench(dst, "wait 2500\npress AC\nwait 3000\n", {"BENCH_A": "8000", "BENCH_B": "8000", "BENCH_M": f"{labels['F']:04X}"})
    m = [int(l.split()[1]) for l in err.splitlines() if l.startswith("MARK")]
    return [b - a for a, b in zip(m, m[1:])]


def record_gif(path, ms=50):
    from PIL import Image
    dst, *_ = build()
    rec = os.path.join(ROOT, "out", "balls-frames"); os.makedirs(rec, exist_ok=True)
    for fn in os.listdir(rec): os.remove(os.path.join(rec, fn))
    bench(dst, f"wait 2500\nscale 1\npress AC\nwait 300\nrecord {rec} {ms}\nwait {M.LOOP * 1000 // M.FPS}\nrecord off\n")
    files = sorted(fn for fn in os.listdir(rec) if fn.endswith(".pgm"))
    imgs = [Image.fromarray(np.where(np.array(Image.open(os.path.join(rec, fn)).convert("L"))[:64, :96] < 128, 35, 215)
                            .astype(np.uint8)).resize((384, 256), Image.NEAREST) for fn in files]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=ms, loop=0)
    for fn in files: os.remove(os.path.join(rec, fn))
    return len(imgs)


if __name__ == "__main__":
    p = period(1)
    work = max(p) - 20
    DELAY = max(1, (FRAME_CYC - int(np.median(p))) // 20)
    q = period(DELAY)
    print(f"frame work {min(p)}-{max(p)} cycles; padded to {min(q)}-{max(q)} (target {FRAME_CYC})")
    dst, labels, ncode, ndata = build()
    print(f"code {ncode} bytes, data {ndata} bytes")
    if "check" in sys.argv[1:]:
        for n in (1, 2, 37, 100, 199, 240):
            print(n, "pixel diffs", int((shoot(n) != M.frame(n - 1)).sum()), flush=True)
    if "gif" in sys.argv[1:]:
        print("frames", record_gif(os.path.join(ROOT, "out", "balls-native.gif")))
