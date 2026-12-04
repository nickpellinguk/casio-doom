#!/usr/bin/env python3
"""Vortex: a spaceship flying into a rolling tunnel, native from external ROM.

The background is a 4-frame vortex loop, each frame 160 columns wide, stored band by band. Since an
LCD byte is one column of a band, the screen can show any source column in any screen column just
by choosing which bytes to load. The vortex centre sits near screen column 48, moving a little away from the ship; around it,
columns are dropped on the ship's side, increasingly toward the screen edge, while the other side
is shown 1:1 and just clips, to finesse the perspective. Each view position (11, set by the ship's
column) has its own unrolled routine: runs of consecutive source columns load straight into the 8
output registers with one ldm each, a skip just sets the read pointer's low byte, and
every 8 go out with stlem.

The ship (from 3D Wars) sits at the bottom front (rows 49-63, bands 6 and 7). Those two bands are copied to RAM,
the ship is patched in with 8-byte AND (mask) and OR (ink) at any column (bytes are columns, so no
shifting), and then streamed like the rest. Three sprites: banking left, level, banking right.
"""
import math, os, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, "tools"))
from asm import Asm, CMD, DAT
import logkernel as Kn, drawkernel as D, extrom as X

ROOT = Kn.ROOT
HOOK, CODE = Kn.HOOK, 0x2800
VORT, RTAB, SPR = 0x0000, 0x2000, 0x2400       # 4 frames x 8 bands x 256 (160 used); routine tables; sprites (a page each)
ROUT, ROUT2 = 0x8000, 0x2A00                   # the unrolled column-gather routines: to the LCD, to RAM
NP = 11                                        # view positions
SHIFT = 8                                      # how far the vortex centre moves, fully turned
BUF = 0x4100                                   # bands 6 and 7, columns at +1..+96
W, NF = 160, 4
SW, SH, SY = 40, 15, 49                         # ship box: width (5 groups), height, top row (bands 6-7)
XMAX = 96 - SW
SX0, SPEED, ANIM = XMAX // 2, 2, 3             # ship start column, pixels a frame, frames per vortex step


def bit(w): return (0x8 >> (w % 4)) << (4*(w // 4))


# ---------------------------------------------------------------- art
def vortex(f):
    """Frame f (0..3) as rows of 0/1, W x 64: a 3D Wars-style tunnel of elliptical rings rushing
    toward the viewer (depth z = K / r, alternating bands, so rings bunch up toward the centre),
    where each of NR rays around the centre pushes its rings in and out sinusoidally: the depth
    offset is a smooth function of angle whose amplitude pulses over the loop. The rings move half a
    band a frame (a black and a white band per loop), so 4 frames loop."""
    import numpy as np
    NR = 8
    cx, cy = W/2, 31.5
    y, x = np.mgrid[0:64, 0:W].astype(float)
    dx, dy = x - cx, (y - cy)*1.3                              # elliptical, wider than tall
    r = np.maximum(np.hypot(dx, dy), 0.5)
    th = np.arctan2(dy, dx)
    ph = 2*np.pi*f/4
    ray = np.sin(NR*th)*np.cos(ph) + 0.5*np.sin(NR*th + np.pi/2)*np.sin(ph)   # rays pulse in and out
    z = 60/(r*(1 + 0.07*ray))                                  # each ray's rings pushed out / in a few %
    out = (np.floor(2*z + f/2) % 2 == 0).astype(int)              # bands: 1 = black
    out[r < 9] = 1                                             # the far end: solid black
    return out.tolist()


# The ship from 3D Wars (Nick Pelling's unreleased BBC Micro game), resampled from a screenshot to square
# pixels: left half, mirrored. Red engine pods become a checker.
HALF = ["..........####.....",
        ".........###o###.##",
        "........###oo#####o",
        "......###ooooo##ooo",
        ".....###o#####oo#oo",
        "#########o###o#####",
        "#ooooo##o###o#oo#oo",
        "#####o##o####ooo#oo",
        "..######oo##o#oo#o#",
        "......###o#########",
        ".........#######..."]
SHIP = ["." * SW] * 2 + ["." + h + h[::-1] + "." for h in HALF] + ["." * SW] * 2


def ship(bank):
    """(ink, cover) as SH rows x SW of 0/1; bank -1, 0, 1 rolls the ship a little about its centre.
    cover is the ship grown by a pixel: a white halo so it reads on black."""
    a = math.radians(5*bank)
    cx, cy = (SW - 1)/2, (SH - 1)/2
    ink = [[0]*SW for _ in range(SH)]; body = [[0]*SW for _ in range(SH)]
    for y in range(SH):
        for x in range(SW):
            u, v = x - cx, y - cy
            j, i = round(u*math.cos(a) + v*math.sin(a) + cx), round(-u*math.sin(a) + v*math.cos(a) + cy)
            if 0 <= i < SH and 0 <= j < SW and SHIP[i][j] != ".":
                body[y][x] = 1; ink[y][x] = int(SHIP[i][j] == "#")
    cover = [[int(any(body[y + dy][x + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                      if 0 <= y + dy < SH and 0 <= x + dx < SW)) for x in range(SW)] for y in range(SH)]
    return ink, cover


def colmap(p):
    """The source column (of W) shown in each screen column at view position p (0..NP-1). The
    vortex centre (source W/2) lands near screen column 48, moved up to SHIFT away from the ship's
    side. On the ship's side columns are dropped, more and more toward the screen edge (a step of up
    to 1.8 when fully turned), so that side seems to turn away; the other side is shown 1:1 and
    simply runs off the screen edge."""
    t = (p - (NP - 1)/2)/((NP - 1)/2)                         # -1: ship at the left
    def step(x):                                              # 1 on the far side (it just clips at the edge);
        d = (x - 47.5)/47.5                                   # on the ship's side, growing toward the edge
        return 1 + 0.8*abs(t)*max(0.0, -d if t < 0 else d)
    xc = round(48 - SHIFT*t)                                  # the centre moves a little, away from the ship
    S, acc = [0]*96, W/2
    for x in range(xc, 96): S[x] = round(acc); acc += step(x)
    acc = W/2
    for x in range(xc - 1, -1, -1): acc -= step(x); S[x] = round(acc)
    assert all(b >= a for a, b in zip(S, S[1:])) and 0 <= S[0] and S[-1] < W
    return S


def pos(sx): return min(NP - 1, round(sx*(NP - 1)/XMAX))


def model(f, sx, bank):
    img = vortex(f); S = colmap(pos(sx)); ink, cover = ship(bank)
    out = [[row[c] for c in S] for row in img]
    for y in range(SH):
        for x in range(SW):
            if cover[y][x]: out[SY + y][sx + x] = ink[y][x]
    return out


def tables():
    vort = bytearray()
    for f in range(NF):
        img = vortex(f)
        for b in range(8):
            vort += bytes(sum(bit(w) for w in range(8) if img[8*b + w][x]) for x in range(W)) + bytes(256 - W)
    spr = bytearray()
    for bank in (-1, 0, 1):                                  # a page each: per band 6, 7, per group: mask, ink
        ink, cover = ship(bank)
        page = bytearray()
        for b in range(2):
            rows = [(w, 48 + 8*b + w - SY) for w in range(8)]
            col = lambda m, x: sum(bit(w) for w, y in rows if 0 <= y < SH and m[y][x])
            for g in range(SW // 8):
                page += bytes(~col(cover, 8*g + x) & 0xFF for x in range(8))
                page += bytes(col(ink, 8*g + x) & col(cover, 8*g + x) for x in range(8))
        spr += page + bytes(256 - len(page))
    return bytes(vort), bytes(spr)


def emit_routines(r, kinds=("lcd", "ram")):
    """Per view position, unrolled band routines (to the LCD, or to the RAM band): each run of
    consecutive source columns loads with one ldm into the output group; wherever the next column
    is not the next byte (a skip, or a column shown again) the read pointer's low byte ($38, I0) is
    simply set. Each full group goes out with stlem (or stm)."""
    for p in range(NP):
        S = colmap(p)
        for kind in kinds:
            r.label(f"{kind}{p}")
            cur = None
            for g in range(12):
                k = 0
                while k < 8:
                    src = S[8*g + k]
                    if src != cur: r.ld0(0x38, src); cur = src         # skip or repeat
                    n = 1
                    while k + n < 8 and S[8*g + k + n] == src + n: n += 1
                    r.ldm(0x48 + k, 0x48 + k + n - 1, ireg=0); cur += n; k += n
                if kind == "lcd": r.stlem(0x48, 0x4F, DAT)
                else: r.stm(0x48, 0x4F, ireg=2)
            r.jmp(f"r{kind}")


# ---------------------------------------------------------------- native
# bank 0 state: $10 ship column, $12 sprite offset (0, 64, 128), $13 frame * 4, $14 window offset, $15 anim count
def emit_keys(a):
    a.ld0(0x12, 1)
    a.pst("KO", 0x44); a.gst_ki(0x45); a.movrr0(0x17, 0x45)
    for bitm, d, lim, spr in ((0x08, -SPEED, 0, 0), (0x10, SPEED, XMAX, 2)):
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
    """Band loop: point I0 at the band in the current vortex frame, jump into the routine for this
    view position; bands 6 and 7 gather into RAM, get the ship patched in, then stream."""
    for i, (t, reg) in enumerate(((0x1A, None), (None, 0x5A), (0x1B, None), (None, 0x5B))):
        a.ld(0x78, (RTAB >> 8) + i); a.ld0(0x38, 0); a.ld_ro(0x57, 0x10)
        if t: a.movrr0(t, 0x57)
        else: a.movrr0(0x1E, 0x57); a.movrr(reg, 0x1E)
    a.ld0(0x19, 0)
    a.label("band")
    nb, b1 = Kn.L("nb"), Kn.L("b1")
    a.movrr(0x57, 0x19); a.an(0x57, 0x03); a.jmp(nb, cc="NZ")
    a.movrr(0x57, 0x19); a.an(0x57, 0x04); a.jmp(b1, cc="NZ")
    D.gfx_cmd(a, 0); a.jmp(nb)
    a.label(b1); D.gfx_cmd(a, 1)
    a.label(nb)
    a.ld0(0x38, 0); a.movrr(0x57, 0x19)                                      # I0 = band page of this frame
    a.sb(0x57, (-(VORT >> 8)) & 0xFF); a.addrr(0x57, 0x13); a.movrr0(0x1E, 0x57); a.movrr(0x78, 0x1E)
    a.movrr(0x57, 0x19); a.sb(0x57, 6); a.jmp("ship", cc="C", neg=True)
    a.ijmp(0x1A, 0x5A)
    a.label("rlcd"); a.jmp("next")
    a.label("ship")                                                  # $57 = band - 6
    a.ld(0x5C, BUF >> 8); a.movrr0(0x1E, 0x57); a.addrr(0x5C, 0x1E)
    a.movrr0(0x1E, 0x5C); a.movrr(0x7A, 0x1E); a.ld0(0x3A, 0)
    a.ijmp(0x1B, 0x5B)
    a.label("rram")
    a.movrr(0x57, 0x19); a.sb(0x57, 6)
    a.ld0(0x39, 0); a.an(0x57, 1); a.jmp("s0", cc="NZ", neg=True); a.ld0(0x39, 16*SW//8)   # I1 = sprite band
    a.label("s0"); a.ld(0x79, SPR >> 8); a.addrr(0x79, 0x12)
    a.movrr0(0x1E, 0x5C); a.movrr(0x7A, 0x1E); a.movrr(0x78, 0x1E)
    a.movrr(0x56, 0x10); a.movrr0(0x3A, 0x56)                         # I2 = BUF + sx (pre-inc)
    a.sb(0x56, 0xFF); a.movrr0(0x38, 0x56)                            # I0 = BUF + sx + 1
    for g in range(SW // 8):
        a.ldm(0x48, 0x4F, ireg=0); a.ldm(0x00, 0x07, ireg=1, bank1=False); a.ldm(0x08, 0x0F, ireg=1, bank1=False)
        a.andm(0x48, 0x00); a.orm(0x48, 0x08); a.stm(0x48, 0x4F, ireg=2)
    a.ld0(0x38, 1); lp2 = Kn.L("s"); a.ld(0x47, 12); a.label(lp2)
    a.ldm(0x48, 0x4F, ireg=0); a.stlem(0x48, 0x4F, DAT)
    a.sb(0x47, 1); a.jmp(lp2, cc="NZ")
    a.label("next")
    a.ad(0x19, 1); a.movrr(0x57, 0x19); a.an(0x57, 0x08); a.jmp("band", cc="NZ", neg=True)


def build(stop_after=None):
    vort, spr = tables()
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
    a.movrr(0x57, 0x13); a.sb(0x57, 0xF8); a.an(0x57, 0x18); a.movrr0(0x13, 0x57)  # next vortex frame (8 pages)
    a.jmp("frame")
    a.label("halt"); a.jmp("halt")
    code = a.assemble()                                  # first, for the labels the routines return to
    r, r2 = Asm(ROUT), Asm(ROUT2)
    for q in (r, r2):
        for k in ("rlcd", "rram"): q.labels[k] = a.labels[k]
    emit_routines(r, ("lcd",)); emit_routines(r2, ("ram",)); rcode, rcode2 = r.assemble(), r2.assemble()
    assert CODE + len(code) <= ROUT2 and ROUT2 + len(rcode2) <= 0x4000 and ROUT + len(rcode) <= 0x9FD0, \
        (len(code), len(rcode), len(rcode2))
    rt = [r.labels[f"lcd{pos(sx)}"] for sx in range(256)] + [r2.labels[f"ram{pos(sx)}"] for sx in range(256)]
    rtab = bytes(v & 0xFF for v in rt[:256]) + bytes(v >> 8 for v in rt[:256]) + \
        bytes(v & 0xFF for v in rt[256:]) + bytes(v >> 8 for v in rt[256:])
    dst = os.path.join(ROOT, "out", "rom-vortex"); os.makedirs(dst, exist_ok=True)
    for fn in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, fn), "wb").write(open(os.path.join(ROOT, "rom", fn), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    X.wipe(rom1)
    X.place(rom1, [(CODE, code), (ROUT, rcode), (ROUT2, rcode2), (VORT, vort), (RTAB, rtab), (SPR, spr)])
    rom1[HOOK:HOOK+3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, len(code) + len(rcode) + len(rcode2)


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
                    (250, "hold 12000\npress LEFT\n"), (250, "hold 200\npress LEFT\nhold 12000\npress RIGHT\n")):
        cyc, got, rd, cs = run(n, keys)
        sx, bank, f = rd[0x10], rd[0x12] - 1, rd[0x13] >> 3
        want = model(f, sx, bank)
        diff = sum(got[y][x] != want[y][x] for y in range(64) for x in range(96))
        ok &= diff == 0
        print(f"after {n:3d} frames: ship {sx:2d} bank {bank:+d} vortex {f}: pixel diffs {diff}   {cyc} cyc = {910000/cyc:.1f} fps")
    print(f"code {cs} bytes; all exact: {ok}")
