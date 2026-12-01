#!/usr/bin/env python3
"""Cast + draw: the native log cast writes one byte per column (h | side<<6)
to RAM, then the drawer streams the LCD band by band.

LCD layout: each 8-row band is one byte per column (low nibble rows 0-3,
high nibble rows 4-7, MSB-first within a nibble), 96 columns per band,
bands 0-3 in bank 0 and 4-7 in bank 1. So a column's look in one band
depends only on (band, h, side): table COLT, one page per band, entry
side*64 + h. Per output byte: read hs (IY), use it as I0 low, LDM 1 byte.
x-walls 2-of-3 rows, z-walls alternate rows; solid top/bottom edges.
"""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asm import Asm, CMD, DAT
import logkernel as K, logcast as LC

COLT = 0x2000             # 8 pages
SW = 95


PANEL_H, SEAM = 3.0, 0.1                 # wall panel height (wall = 8 units), seam fraction


def span_rows(h, side):
    """Portal-POC look: white wall panels on a black grid, lined floor, lined ceiling.
    side 1 = seam column (solid black wall); rows below the wall are floor (black)."""
    top, bot = 32 - (h + 1)//2, 32 + h//2          # wall rows [top, bot)
    rows = set(y for y in range(bot, 64) if y % 2 == 0)   # floor: every other line
    rows |= set(y for y in range(0, top) if y % 4 == 0)   # ceiling: every fourth line
    for y in range(top, bot):
        wy = 4 - (y + 0.5 - 32)*8/h                  # world height on the wall
        f = (wy/PANEL_H) % 1
        if side == 1 or y == top or f < SEAM or f > 1 - SEAM:
            rows.add(y)
    return rows


def coltable():
    t = bytearray(8*256)
    for b in range(8):
        for side in (0, 1):
            for h in range(64):
                rows = span_rows(h, side); v = 0
                for w in range(8):
                    if b*8 + w in rows:
                        v |= (0x8 >> (w % 4)) << (4 * (w // 4))
                t[b*256 + side*64 + h] = v
    return t


def ref_image(cols):                                  # 96x64 0/1 from (h, side)
    img = [[0]*96 for _ in range(64)]
    for x, (h, s) in enumerate(cols):
        for y in span_rows(h, 0 if s == 'x' else 1): img[y][x] = 1
    return img


def gfx_cmd(a, bank):
    p1 = (0x4 << 1) | bank
    a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0)
    a.stlem(0x40, 0x42, CMD)


def emit_draw(a):
    for bank in (0, 1):
        gfx_cmd(a, bank)
        for band in range(4):
            b = bank*4 + band
            a.ldw(1, K.OUT); a.ld(0x78, (COLT >> 8) + b)
            a.ld(0x47, 12)
            lp = K.L("dr"); a.label(lp)
            for k in range(8):
                a.ldm(0x58, 0x58, ireg=1, bank1=True)    # hs
                a.movrr0(0x38, 0x58)                     # I0 lo
                a.ldm(0x48 + k, 0x48 + k, ireg=0, bank1=True)
            a.stlem(0x48, 0x4F, DAT)
            a.sb(0x47, 1); a.jmp(lp, cc="NZ")


def build(cx, cz, yaw):
    LD, ang, lct, exp = K.tables()
    a = Asm(K.KERNEL)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)       # display on
    a.ld(0x59, 0); a.ldw(2, K.OUT + SW - 1); a.st_inc(0x59, 2)   # pad column 95 = blank
    for reg, d in ((0x08, cx), (0x10, LC.ROOMU - cx), (0x0A, cz), (0x12, LC.ROOMU - cz)):
        v = LD[max(1, d)]; a.ld0(reg, v & 0xFF); a.ld0(reg + 1, v >> 8)
    a.label("A")
    a.ldw(0, K.LCT); a.ldw(1, K.ANG + 8*((yaw - K.MID) % K.NA)); a.ldw(2, K.OUT - 1)
    a.ld(0x6F, SW)
    K.emit_cast(a, packed=True)
    a.label("C")
    emit_draw(a)
    a.label("B"); a.jmp("B")
    code = a.assemble()
    assert K.KERNEL + len(code) <= COLT
    dst = os.path.join(K.ROOT, "out", "rom-draw"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(K.ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(K.ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for addr, blob in ((K.KERNEL, code), (K.ANG, ang), (K.LCT, lct), (K.EXPB, exp), (COLT, coltable())):
        rom1[addr:addr+len(blob)] = blob
    rom1[K.HOOK:K.HOOK+3] = bytes([0x70, K.KERNEL >> 8, K.KERNEL & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, len(code)


def run(cx, cz, yaw, shot, AB=("A", "B")):
    labels, dst, csize = build(cx, cz, yaw)
    env = dict(os.environ, BENCH_A=f"{labels[AB[0]]:04X}", BENCH_B=f"{labels[AB[1]]:04X}")
    open("/tmp/claude-0/draw.txt", "w").write(f"wait 2500\npress AC\nwait 500\nwait 800\nscale 1\nshot {shot}\n")
    out = subprocess.run([os.path.join(K.ROOT, "build/fxbench"), "-d", dst, "/tmp/claude-0/draw.txt"],
                         capture_output=True, text=True, env=env).stderr
    cyc = next((int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH ")), None)
    return cyc, csize


def read_pgm(path):
    d = open(path, "rb").read(); parts = d.split(b"\n", 3)
    w, h = map(int, parts[1].split()); px = parts[3]
    return [[1 if px[y*w + x] < 128 else 0 for x in range(w)] for y in range(h)]


if __name__ == "__main__":
    from PIL import Image
    T = LC.tables(K.K); ok = True; shots = []
    for n, (rx, rz, ryaw) in enumerate([(6, 2.5, 15), (1.5, 1.5, 45), (8, 9, 200), (3, 7, 125)]):
        cx, cz, yaw = round(rx*LC.ROOMU/12), round(rz*LC.ROOMU/12), round(ryaw*K.NA/360) % K.NA
        shot = f"/tmp/claude-0/draw{n}.pgm"
        tot, csize = run(cx, cz, yaw, shot)
        drw, _ = run(cx, cz, yaw, shot, ("C", "B"))
        got = read_pgm(shot); want = ref_image(LC.frame(cx, cz, yaw, T))
        diff = sum(got[y][x] != want[y][x] for y in range(64) for x in range(95))
        ok &= diff == 0; shots.append(shot)
        print(f"cam=({rx},{rz},{ryaw}): pixel diffs {diff}   cast {tot-drw} + draw {drw} = {tot} cyc = {910000/tot:.1f} fps")
    sheet = Image.new("L", (96*4*2 + 8, 64*4*2 + 8), 255)
    for n, s in enumerate(shots):
        im = Image.open(s).resize((96*4, 64*4), Image.NEAREST)
        sheet.paste(im, ((n % 2)*(96*4 + 8), (n // 2)*(64*4 + 8)))
    out = os.path.join(K.ROOT, "out", "draw_frames.png"); sheet.save(out)
    print(f"code {csize} bytes; all frames pixel-exact: {ok}; contact sheet {out}")
