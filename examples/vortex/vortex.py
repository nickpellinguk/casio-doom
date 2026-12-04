#!/usr/bin/env python3
"""Vortex: a spaceship flying into a rolling tunnel, native from external ROM.

The background is a 4-frame vortex loop, each frame 120 columns wide (25% wider than the screen),
stored band by band. Since an LCD byte is one column of a band, showing a different 96-column window
is only a different start address: as the ship moves right the window slides left, so the far end
of the tunnel follows the ship across the screen and the view seems to swing round inside it.

The ship sits at the bottom front (rows 48-59, bands 6 and 7). Those two bands are copied to RAM,
the ship is patched in with 8-byte AND (mask) and OR (ink) at any column (bytes are columns, so no
shifting), and then streamed like the rest. Three sprites: banking left, level, banking right.
"""
import math, os, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, "tools"))
from asm import Asm, CMD, DAT
import logkernel as Kn, drawkernel as D, extrom as X

ROOT = Kn.ROOT
HOOK, CODE = Kn.HOOK, 0x1800
VORT, OTAB, SPR = 0x0000, 0x1000, 0x1100       # 4 frames x 8 bands x 128 (120 used); offset table; sprites
BUF = 0x4100                                   # bands 6 and 7, columns at +1..+96
W, NF = 120, 4
SX0, SPEED, ANIM = 40, 2, 3                    # ship start column, pixels a frame, frames per vortex step
SY = 48                                        # ship top row


def bit(w): return (0x8 >> (w % 4)) << (4*(w // 4))


# ---------------------------------------------------------------- art
def vortex(f):
    """Frame f (0..3) as rows of 0/1, W x 64: a twisted checker tunnel. Depth z = K / r; the
    checker moves half a cell in depth a frame, so 4 frames loop."""
    cx, cy = (W - 1)/2, 31.5
    img = [[0]*W for _ in range(64)]
    for y in range(64):
        for x in range(W):
            dx, dy = x - cx, (y - cy)*1.15
            r = math.hypot(dx, dy)
            if r < 7: img[y][x] = 1; continue                    # the far end: solid black
            z = 40/r
            u = math.atan2(dy, dx)*8/(2*math.pi) + 0.6*z
            v = 2*z + f/2
            img[y][x] = (math.floor(u) + math.floor(v)) & 1
    return img


SHIP = ["................",              # inset a pixel all round, so the white halo
        "......####......",              # (the mask, one pixel wider) closes everywhere
        ".....######.....",
        ".....##..##.....",
        "....########....",
        ".##.########.##.",
        ".##############.",
        ".##############.",
        ".#####.##.#####.",
        "..###..##..###..",
        "......#..#......",
        "................"]


def ship(bank):
    """(ink, mask) as 12 rows x 16 of 0/1; bank -1, 0, 1 rolls the ship about its centre."""
    a = math.radians(14*bank)
    ink = [[0]*16 for _ in range(12)]
    for y in range(12):
        for x in range(16):
            u, v = x - 7.5, y - 5.5
            su, sv = u*math.cos(a) + v*math.sin(a) + 7.5, -u*math.sin(a) + v*math.cos(a) + 5.5
            i, j = round(sv), round(su)
            if 0 <= i < 12 and 0 <= j < 16 and SHIP[i][j] == "#": ink[y][x] = 1
    cover = [[int(any(ink[y + dy][x + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                      if 0 <= y + dy < 12 and 0 <= x + dx < 16)) for x in range(16)] for y in range(12)]
    return ink, cover


def offset(sx):
    """Window start for ship column sx (0..80): ship right -> window left."""
    return 24 - (sx*24 + 40)//80


def model(f, sx, bank):
    img = vortex(f); o = offset(sx); ink, cover = ship(bank)
    out = [row[o:o + 96] for row in img]
    for y in range(12):
        for x in range(16):
            if cover[y][x]: out[SY + y][sx + x] = ink[y][x]
    return out


def tables():
    vort = bytearray()
    for f in range(NF):
        img = vortex(f)
        for b in range(8):
            vort += bytes(sum(bit(w) for w in range(8) if img[8*b + w][x]) for x in range(W)) + bytes(128 - W)
    spr = bytearray()
    for bank in (-1, 0, 1):
        ink, cover = ship(bank)
        for b in range(2):
            col = lambda m, x: sum(bit(w) for w in range(8) if 8*b + w < 12 and m[8*b + w][x])
            for g in range(2):
                spr += bytes(~col(cover, 8*g + x) & 0xFF for x in range(8))
                spr += bytes(col(ink, 8*g + x) & col(cover, 8*g + x) for x in range(8))
    otab = bytes(offset(min(sx, 80)) for sx in range(256))
    return bytes(vort), otab, bytes(spr)


# ---------------------------------------------------------------- native
# bank 0 state: $10 ship column, $12 sprite offset (0, 64, 128), $13 frame * 4, $14 window offset, $15 anim count
def emit_keys(a):
    a.ld0(0x12, 64)
    a.pst("KO", 0x44); a.gst_ki(0x45); a.movrr0(0x17, 0x45)
    for bitm, d, lim, spr in ((0x08, -SPEED, 0, 0), (0x10, SPEED, 80, 128)):
        no, ok = Kn.L("k"), Kn.L("ko")
        a.movrr(0x45, 0x17); a.an(0x45, bitm); a.jmp(no, cc="NZ", neg=True)
        a.ld0(0x12, spr)
        a.movrr(0x57, 0x10)
        if d < 0:
            a.sb(0x57, -d); a.jmp(ok, cc="C", neg=True); a.ld(0x57, lim)
        else:
            a.sb(0x57, (-d) & 0xFF); a.ld(0x56, lim); a.movrr0(0x1E, 0x57); a.subrr(0x56, 0x1E)
            a.jmp(ok, cc="C", neg=True); a.ld(0x57, lim)
        a.label(ok); a.movrr0(0x10, 0x57)
        a.label(no)


def emit_draw(a):
    a.ld(0x78, OTAB >> 8); a.ld0(0x38, 0); a.ld_ro(0x57, 0x10); a.movrr0(0x14, 0x57)     # o
    for b in range(8):
        if b in (0, 4): D.gfx_cmd(a, b // 4)
        a.ld(0x56, (b & 1)*128); a.addrr(0x56, 0x14); a.movrr0(0x38, 0x56)              # I0 = source band
        a.ld(0x78, (VORT >> 8) + b//2); a.addrr(0x78, 0x13)
        lp = Kn.L("g")
        if b < 6:
            a.ld(0x47, 12); a.label(lp)
            a.ldm(0x48, 0x4F, ireg=0); a.stlem(0x48, 0x4F, DAT)
            a.sb(0x47, 1); a.jmp(lp, cc="NZ")
            continue
        page = (BUF >> 8) + b - 6
        a.ld(0x7A, page); a.ld0(0x3A, 0); a.ld(0x47, 12); a.label(lp)                   # copy to RAM
        a.ldm(0x48, 0x4F, ireg=0); a.stm(0x48, 0x4F, ireg=2)
        a.sb(0x47, 1); a.jmp(lp, cc="NZ")
        a.movrr(0x56, 0x10); a.movrr0(0x3A, 0x56); a.ld(0x7A, page)                        # I2 = BUF + sx (pre-inc)
        a.sb(0x56, 0xFF); a.movrr0(0x38, 0x56); a.ld(0x78, page)                          # I0 = BUF + sx + 1
        a.ld(0x56, (SPR + 32*(b - 6)) & 0xFF); a.addrr(0x56, 0x12); a.movrr0(0x39, 0x56); a.ld(0x79, SPR >> 8)
        for g in range(2):
            a.ldm(0x48, 0x4F, ireg=0); a.ldm(0x00, 0x07, ireg=1, bank1=False); a.ldm(0x08, 0x0F, ireg=1, bank1=False)
            a.andm(0x48, 0x00); a.orm(0x48, 0x08); a.stm(0x48, 0x4F, ireg=2)
        a.ld0(0x38, 1); lp2 = Kn.L("s"); a.ld(0x47, 12); a.label(lp2)                    # stream it
        a.ldm(0x48, 0x4F, ireg=0); a.stlem(0x48, 0x4F, DAT)
        a.sb(0x47, 1); a.jmp(lp2, cc="NZ")


def build(stop_after=None):
    vort, otab, spr = tables()
    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ld0(0x10, SX0); a.ld0(0x13, 0); a.ld0(0x15, ANIM); a.ld0(0x16, 0)
    if stop_after is not None: a.ld(0x6E, stop_after & 0xFF); a.ld(0x6D, stop_after >> 8)
    a.label("frame"); a.label("A")
    emit_keys(a)
    emit_draw(a)
    a.label("B")
    if stop_after is not None:
        a.sb(0x6E, 1); a.jmp("go", cc="C", neg=True); a.sb(0x6D, 1); a.jmp("halt", cc="C")
        a.label("go")
    a.ad(0x16, 1)                                                     # frame count (for the tests)
    a.movrr(0x57, 0x15); a.sb(0x57, 1); a.movrr0(0x15, 0x57); a.jmp("frame", cc="NZ")
    a.ld0(0x15, ANIM)
    a.movrr(0x57, 0x13); a.sb(0x57, 0xFC); a.an(0x57, 0x0C); a.movrr0(0x13, 0x57)  # next vortex frame
    a.jmp("frame")
    a.label("halt"); a.jmp("halt")
    code = a.assemble()
    assert CODE + len(code) <= 0x3000, len(code)
    dst = os.path.join(ROOT, "out", "rom-vortex"); os.makedirs(dst, exist_ok=True)
    for fn in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, fn), "wb").write(open(os.path.join(ROOT, "rom", fn), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    X.wipe(rom1)
    X.place(rom1, [(CODE, code), (VORT, vort), (OTAB, otab), (SPR, spr)])
    rom1[HOOK:HOOK+3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, len(code)


def run(nframes, keys=""):
    labels, dst, cs = build(stop_after=nframes)
    shot = os.path.join(ROOT, "out", "vortex.pgm")
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}", BENCH_REGS="10,12,13")
    sc = os.path.join(ROOT, "out", "vortex.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait 200\n{keys}wait {300 + nframes*20}\nscale 1\nshot {shot}\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True, env=env).stderr
    cyc = next((int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH ")), None)
    rd = {}
    for l in out.splitlines():
        if l.startswith("REGS "):
            for t in l.split()[1:]:
                k, v = t.split("="); rd[int(k, 16)] = int(v, 16)
    return cyc, D.read_pgm(shot), rd, cs


def record_gif(path=os.path.join(ROOT, "media", "vortex.gif"), ms=40):
    from PIL import Image
    labels, dst, _ = build()
    rec = os.path.join(ROOT, "out", "vortex-frames"); os.makedirs(rec, exist_ok=True)
    for fn in os.listdir(rec): os.remove(os.path.join(rec, fn))
    moves = [("LEFT", 500), ("RIGHT", 900), ("LEFT", 400), ("RIGHT", 300), ("LEFT", 700)]
    body = "".join(f"wait 700\nhold {t}\ngap 0\npress {k}\n" for k, t in moves) + "wait 800\n"
    sc = os.path.join(ROOT, "out", "vortex-rec.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait 200\nrecord {rec} {ms}\n{body}record off\n")
    subprocess.run([os.path.join(ROOT, "build", "fxrun"), "-d", dst, sc], check=True, capture_output=True)
    files = sorted(fn for fn in os.listdir(rec) if fn.endswith(".pgm"))
    frames = [Image.open(os.path.join(rec, fn)).convert("L").resize((96*3, 64*3), Image.NEAREST).convert("P") for fn in files]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=ms, loop=0, optimize=True)
    print(f"{len(frames)} frames -> {path}")


if __name__ == "__main__":
    if "gif" in sys.argv[1:]: record_gif(); sys.exit()
    ok = True
    for n, keys in ((0, ""), (5, ""), (13, ""), (250, "hold 400\npress LEFT\n"), (250, "hold 300\npress RIGHT\n"),
                    (250, "hold 5000\npress LEFT\n"), (250, "hold 200\npress LEFT\nhold 5000\npress RIGHT\n")):
        cyc, got, rd, cs = run(n, keys)
        sx, bank, f = rd[0x10], {0: -1, 64: 0, 128: 1}[rd[0x12]], rd[0x13] >> 2
        want = model(f, sx, bank)
        diff = sum(got[y][x] != want[y][x] for y in range(64) for x in range(96))
        ok &= diff == 0
        print(f"after {n:3d} frames: ship {sx:2d} bank {bank:+d} vortex {f}: pixel diffs {diff}   {cyc} cyc = {910000/cyc:.1f} fps")
    print(f"code {cs} bytes; all exact: {ok}")
