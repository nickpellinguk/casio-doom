#!/usr/bin/env python3
"""Vortex: a spaceship flying into a rolling tunnel, native from external ROM.

The background is a 4-frame vortex loop, each frame 120 columns wide (25% wider than the screen),
stored band by band. Since an LCD byte is one column of a band, any 96 of the 120 columns can be
shown just by choosing which bytes to load. Each view position (11, set by the ship's column) has
its own unrolled routine: runs of kept columns load straight into the 8 output registers with one
ldm each, dropped columns are stepped over with a throwaway ldm, and every 8 go out with stlem. The
dropped columns bunch up on the side away from the ship, so that side seems to turn away.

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
VORT, RTAB, SPR = 0x0000, 0x1000, 0x1400       # 4 frames x 8 bands x 128 (120 used); routine tables; sprites
ROUT = 0x8000                                  # the unrolled column-gather routines
NP = 11                                        # view positions
BUF = 0x4100                                   # bands 6 and 7, columns at +1..+96
W, NF = 120, 4
SX0, SPEED, ANIM = 40, 2, 3                    # ship start column, pixels a frame, frames per vortex step
SY = 48                                        # ship top row


def bit(w): return (0x8 >> (w % 4)) << (4*(w // 4))


# ---------------------------------------------------------------- art
def vortex(f):
    """Frame f (0..3) as rows of 0/1, W x 64: a swirling maelstrom. Three logarithmic-spiral arms
    with wispy harmonics, lit by a glow at the far end and darkening outward, then error-diffusion
    dithered (which survives column skipping better than an ordered pattern). Every term moves a
    whole number of periods per 4 frames, so the loop is seamless."""
    import numpy as np
    cx, cy = (W - 1)/2, 31.5
    y, x = np.mgrid[0:64, 0:W].astype(float)
    dx, dy = x - cx, (y - cy)*1.15
    r = np.maximum(np.hypot(dx, dy), 0.5)
    th = np.arctan2(dy, dx)
    lr = np.log(r)
    ph = f/4*2*np.pi                                          # one loop = one period of the motion below
    u = th + 1.6*lr                                           # logarithmic spiral: how real vortices wind
    tex = 0.9*np.sin(3*u - ph)                                # three main arms, turning a third a loop
    rng = np.random.default_rng(7)
    for fu, fv, amp in ((5, 1, 0.45), (7, 2, 0.35), (11, 3, 0.25), (17, 4, 0.15)):  # wispy detail
        a, b = rng.uniform(0, 2*np.pi, 2)
        tex += amp*np.sin(fu*u + a - ph*(fu % 3 == 0))*np.cos(fv*3*lr - fv*ph + b)
    tex = 1/(1 + np.exp(-2.4*tex))                            # steep tone curve: clear arms, little mid-grey
    glow = np.exp(-(r/7)**2)                                  # the light at the end of the tunnel
    fade = np.clip((r - 6)/50, 0, 1)                          # arms emerge from the glow, darken outward
    lum = np.clip(tex*(1 - 0.55*fade) + 1.3*glow, 0, 1)
    # Floyd-Steinberg, serpentine; black = 1
    g = lum.copy(); out = np.zeros_like(g, dtype=int)
    for j in range(64):
        xs = range(W) if j % 2 == 0 else range(W - 1, -1, -1); d = 1 if j % 2 == 0 else -1
        for i in xs:
            v = 1.0 if g[j, i] >= 0.5 else 0.0
            out[j, i] = 0 if v else 1
            e = g[j, i] - v
            if 0 <= i + d < W: g[j, i + d] += e*7/16
            if j + 1 < 64:
                if 0 <= i - d < W: g[j + 1, i - d] += e*3/16
                g[j + 1, i] += e*5/16
                if 0 <= i + d < W: g[j + 1, i + d] += e*1/16
    return out.tolist()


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


def colmap(p):
    """The 96 source columns (of 120) shown at view position p (0..NP-1). All 24 dropped columns are
    spread with a density that leans to one side: at the centre one in five everywhere; turned
    fully, every other column on one side and none on the other. The squeezed side seems to turn
    away, the other to face you."""
    t = (p - (NP - 1)/2)/((NP - 1)/2)
    S, acc = [], 0.0
    for x in range(96):
        S.append(x + round(acc))
        acc += 0.25*(1 + t*(2*x/95 - 1))
    assert all(b > a for a, b in zip(S, S[1:])) and S[-1] <= W - 1
    return S


def pos(sx): return min(NP - 1, (sx + 4)//8)


def model(f, sx, bank):
    img = vortex(f); S = colmap(pos(sx)); ink, cover = ship(bank)
    out = [[row[c] for c in S] for row in img]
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
    return bytes(vort), bytes(spr)


def emit_routines(r):
    """Per view position, two unrolled band routines (to the LCD, to the RAM band): I0 at source
    column 0; each run of consecutive source columns loads with one ldm into the output group, each
    gap is skipped by a throwaway ldm, and each full group goes out with stlem (or stm)."""
    for p in range(NP):
        S = colmap(p)
        for kind in ("lcd", "ram"):
            r.label(f"{kind}{p}")
            cur = 0
            for g in range(12):
                k = 0
                while k < 8:
                    src = S[8*g + k]
                    while cur < src:                                   # skip
                        n = min(8, src - cur); r.ldm(0x28, 0x28 + n - 1, ireg=0, bank1=False); cur += n
                    n = 1
                    while k + n < 8 and S[8*g + k + n] == src + n: n += 1
                    r.ldm(0x48 + k, 0x48 + k + n - 1, ireg=0); cur += n; k += n
                if kind == "lcd": r.stlem(0x48, 0x4F, DAT)
                else: r.stm(0x48, 0x4F, ireg=2)
            r.jmp(f"r{kind}")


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
    a.movrr(0x57, 0x19); a.clc(); a.rod(0x57); a.ld(0x56, 0); a.jmp("lo0", cc="C", neg=True); a.ld(0x56, 0x80)
    a.label("lo0"); a.movrr0(0x38, 0x56)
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
    a.ld(0x56, SPR & 0xFF); a.an(0x57, 1); a.jmp("s0", cc="NZ", neg=True); a.ld(0x56, (SPR + 32) & 0xFF)
    a.label("s0"); a.addrr(0x56, 0x12); a.movrr0(0x39, 0x56); a.ld(0x79, SPR >> 8)
    a.movrr0(0x1E, 0x5C); a.movrr(0x7A, 0x1E); a.movrr(0x78, 0x1E)
    a.movrr(0x56, 0x10); a.movrr0(0x3A, 0x56)                         # I2 = BUF + sx (pre-inc)
    a.sb(0x56, 0xFF); a.movrr0(0x38, 0x56)                            # I0 = BUF + sx + 1
    for g in range(2):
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
    a.movrr(0x57, 0x13); a.sb(0x57, 0xFC); a.an(0x57, 0x0C); a.movrr0(0x13, 0x57)  # next vortex frame
    a.jmp("frame")
    a.label("halt"); a.jmp("halt")
    code = a.assemble()                                  # first, for the labels the routines return to
    r = Asm(ROUT)
    for k in ("rlcd", "rram"): r.labels[k] = a.labels[k]
    emit_routines(r); rcode = r.assemble()
    assert CODE + len(code) <= 0x3000 and ROUT + len(rcode) <= 0x9FD0, (len(code), len(rcode))
    rt = [r.labels[f"{k}{pos(sx)}"] for k in ("lcd", "ram") for sx in range(256)]
    rtab = bytes(v & 0xFF for v in rt[:256]) + bytes(v >> 8 for v in rt[:256]) + \
        bytes(v & 0xFF for v in rt[256:]) + bytes(v >> 8 for v in rt[256:])
    dst = os.path.join(ROOT, "out", "rom-vortex"); os.makedirs(dst, exist_ok=True)
    for fn in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, fn), "wb").write(open(os.path.join(ROOT, "rom", fn), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    X.wipe(rom1)
    X.place(rom1, [(CODE, code), (ROUT, rcode), (VORT, vort), (RTAB, rtab), (SPR, spr)])
    rom1[HOOK:HOOK+3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, len(code) + len(rcode)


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
