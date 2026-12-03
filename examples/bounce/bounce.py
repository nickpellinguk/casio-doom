#!/usr/bin/env python3
"""Bouncing checkered ball (an homage to the classic 16-bit-era demo), native, from external ROM.

Per frame: the background streams ROM -> LCD 8 bytes at a time; only the 8-column
groups the ball covers are patched, byte = (bg & mask) | ink.
The bounce (N frames) and the spin are locked together, so one bounce needs only
N prerendered images (each with its own vertical placement and shadow). On the way
back the frames play reversed: y(k) = y(N-k) and the spin runs backwards, so the
same images serve both directions. Horizontal position is free (1 byte = 1 column).
"""
import math, os, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, "tools"))
from asm import Asm, CMD, DAT
import logkernel as Kn
import drawkernel as D

ROOT = Kn.ROOT
HOOK, CODE = 0x7138, 0x1800
BG, FTAB, IMGT, SPR0 = 0x0000, 0x0300, 0x0500, 0x0600
R = 15                      # ball radius (px)
W = 2*R + 6                 # sprite width incl. shadow offset
SHX = 3                     # shadow centre offset (right of the ball)
SHY0, SHRY = 54, 3.4        # shadow centre row on the floor, half-height
N = 24                      # frames per bounce (= images)
S = 3*N                     # frames per sweep (left -> right)
XMIN = 2                    # gap left of the ball at the left end
XMAX = 96 - 2*R - XMIN      # same gap right of the ball at the right end
YTOP, YBOT = 1, 26          # ball top row at apex / when it lands on its shadow
FLOOR = 44                  # floor line row
TILT = math.radians(18)
CELL = math.pi/6               # checker cell (longitude and latitude)
DELAY = 0


# ---------------- pictures (Python) ----------------
def background():
    img = [[0]*96 for _ in range(64)]
    for y in range(64):
        for x in range(96):
            if y < FLOOR:
                if x % 12 == 2 or y % 12 == 8: img[y][x] = 1          # back wall grid
            else:
                t = (y - FLOOR + 1)/(64 - FLOOR)
                if y in (FLOOR, 47, 51, 56, 63): img[y][x] = 1        # floor rows
                for k in range(-6, 14):                               # converging lines
                    xc = 48 + (k*12 + 2 - 48)*(1 + 1.6*t)
                    if abs(x - xc) < 0.6: img[y][x] = 1
    return img


def ball(phase, y0):
    """(ink, mask) of the spinning ball with its floor shadow; rows y0 .. below the shadow."""
    H = max(2*R, int(SHY0 + SHRY + 1) - y0 + 1)
    ink = [[0]*W for _ in range(H)]; mask = [[0]*W for _ in range(H)]
    inside = lambda x, y: (x - R + 0.5)**2 + (y - R + 0.5)**2 <= R*R
    lift = (YBOT - y0)/(YBOT - YTOP)                     # 0 on the floor .. 1 at the apex
    rx = R*(1.15 - 0.45*lift); ry = SHRY*(1.0 - 0.35*lift)
    for y in range(H):                                   # shadow: dither on the floor, keeps background
        for x in range(W):
            if ((x + 0.5 - R - SHX)/rx)**2 + ((y0 + y + 0.5 - SHY0)/ry)**2 <= 1 and (x + y0 + y) % 2 == 0:
                ink[y][x] = 1; mask[y][x] = 0
    for y in range(2*R):
        for x in range(2*R):
            if not inside(x, y): continue
            px, py = (x - R + 0.5)/R, (R - y - 0.5)/R
            pz = math.sqrt(max(0.0, 1 - px*px - py*py))
            # tilt about the view axis, then spin about the ball's own axis
            qx = px*math.cos(TILT) + py*math.sin(TILT); qy = -px*math.sin(TILT) + py*math.cos(TILT)
            lon = math.atan2(qx, pz) + phase; lat = math.asin(max(-1, min(1, qy)))
            c = (int(math.floor(lon/CELL)) + int(math.floor(lat/CELL))) & 1
            edge = (x - R + 0.5)**2 + (y - R + 0.5)**2 > (R - 1.2)**2
            ink[y][x] = 1 if (c or edge) else 0; mask[y][x] = 1      # ball replaces background
    return ink, mask


def path(k):                                             # bounce frame k -> top row of the ball
    u = (2*k/N) - 1
    return round(YBOT - (YBOT - YTOP)*(1 - u*u))


def frame_seq():
    """Per frame of the full cycle (2S): (x, image index)."""
    out = []
    for f in range(2*S):
        if f < S: x = XMIN + round((XMAX - XMIN)*f/S); img = f % N
        else:
            g = f - S; x = XMAX - round((XMAX - XMIN)*g/S); img = (N - g % N) % N
        out.append((x, img))
    return out


WB = 2*R                    # ball sprite width (shadow sprites use W)


def pixbits(rows, b, t, y0=0):
    v = 0
    for w in range(8):
        if (8*b + w - y0, t) in rows: v |= (0x8 >> (w % 4)) << (4*(w // 4))
    return v


def images():
    """Ball images (one per bounce frame: [ink, ~mask] per byte, width WB) and shadow
    images (ink only, OR-ed onto the floor, width W; one per distinct ball height)."""
    balls, shadows, sidx = [], [], {}
    for k in range(N):
        y0 = path(k)
        ink, mask = ball(2*CELL*k/N, y0)                  # one checker pair per bounce (seamless loop)
        bink = {(y, t) for y in range(2*R) for t in range(WB) if mask[y][t] and ink[y][t]}
        bmask = {(y, t) for y in range(2*R) for t in range(WB) if mask[y][t]}
        sh = {(y0 + y, t) for y in range(len(ink)) for t in range(W) if ink[y][t] and not mask[y][t]}
        b0, b1 = y0 // 8, (y0 + 2*R - 1) // 8
        data = bytearray()
        for b in range(b0, b1 + 1):
            for t in range(WB):
                data += bytes([pixbits(bink, b, t, y0), ~pixbits(bmask, b, t, y0) & 0xFF])
        key = frozenset(sh)
        if key not in sidx:
            ys = [y for y, _ in sh]; s0, s1 = min(ys) // 8, max(ys) // 8
            sd = bytes(pixbits(sh, b, t) for b in range(s0, s1 + 1) for t in range(W))
            sidx[key] = len(shadows); shadows.append(dict(b0=s0, nb=s1 - s0 + 1, data=sd, rows=sh))
        balls.append(dict(b0=b0, nb=b1 - b0 + 1, data=bytes(data), y0=y0, ink=bink, mask=bmask, s=sidx[key]))
    return balls, shadows


def pack(img):                                           # 64x96 -> 768 LCD bytes (band-major)
    out = bytearray(768)
    for b in range(8):
        for x in range(96):
            v = 0
            for w in range(8):
                if img[8*b + w][x]: v |= (0x8 >> (w % 4)) << (4*(w // 4))
            out[b*96 + x] = v
    return out


def model_frame(f, bg, ims, seq):
    balls, shadows = ims
    x0, k = seq[f % (2*S)]; bl = balls[k]
    img = [row[:] for row in bg]
    for (y, t) in shadows[bl["s"]]["rows"]:
        if 0 <= x0 + t < 96: img[y][x0 + t] = 1
    for (y, t) in bl["mask"]:
        if 0 <= x0 + t < 96: img[bl["y0"] + y][x0 + t] = 1 if (y, t) in bl["ink"] else 0
    return img


# ---------------- native ----------------
def build(stop_after=None):
    bg = background(); ims = images(); seq = frame_seq()
    regions = [[SPR0, 0x1800], [0x1C00, 0x3000], [0x3900, 0x4000]]   # code lives at $1800..$1BFF
    blobs = []
    def place(data):
        reg = next(r for r in regions if r[1] - r[0] >= len(data))
        p = reg[0]; reg[0] += len(data); blobs.append((p, data)); return p
    balls, shadows = ims
    sp = [place(sh["data"]) for sh in shadows]
    imgt = bytearray()
    for bl in balls:
        p = place(bl["data"]); sh = shadows[bl["s"]]
        imgt += bytes([p & 0xFF, p >> 8, bl["b0"], bl["nb"], sp[bl["s"]] & 0xFF, sp[bl["s"]] >> 8, sh["b0"], sh["nb"]])
    ftab = bytearray()
    for x0, k in seq: ftab += bytes([x0, (IMGT & 0xFF) + k*8])

    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    if stop_after is not None: a.ld(0x6E, stop_after & 0xFF); a.ld(0x6D, stop_after >> 8)
    a.label("cycle")
    a.ldw(1, FTAB); a.ld(0x6F, 2*S)                          # IY walks the frame table
    a.label("frame")
    a.label("A")
    a.ldm(0x10, 0x11, ireg=1, bank1=False)                   # $10 = x0, $11 = image*4
    a.movrr(0x5C, 0x39); a.movrr0(0x1C, 0x79)                # save frame-table pointer
    # image header -> $20..$27: ball ptr lo/hi, b0, nb ; shadow ptr lo/hi, b0, nb
    a.movrr(0x57, 0x11); a.movrr0(0x38, 0x57); a.ld(0x78, IMGT >> 8)
    a.ldm(0x20, 0x27, ireg=0, bank1=False)
    # group range (shadow width W covers the ball): gl = x0 >> 3 ; gn = ((x0 + W - 1) >> 3) - gl + 1
    a.movrr(0x57, 0x10); a.clc(); a.rod(0x57); a.clc(); a.rod(0x57); a.clc(); a.rod(0x57)
    a.movrr0(0x16, 0x57)
    a.movrr(0x56, 0x10); a.sb(0x56, (256 - (W - 1)) & 0xFF)
    a.clc(); a.rod(0x56); a.clc(); a.rod(0x56); a.clc(); a.rod(0x56)
    a.movrr0(0x1E, 0x57); a.subrr(0x56, 0x1E); a.sb(0x56, 0xFF); a.movrr0(0x17, 0x56)
    a.ld0(0x19, 0); a.ldw(0, BG)
    a.label("band")
    a.movrr(0x57, 0x19); a.an(0x57, 0x03); a.jmp("nb", cc="NZ")
    a.movrr(0x57, 0x19); a.an(0x57, 0x04); a.jmp("b1", cc="NZ")
    D.gfx_cmd(a, 0); a.jmp("nb")
    a.label("b1"); D.gfx_cmd(a, 1)
    a.label("nb")
    def overlay(flag, ptr, b0, nb, stride, ireg):
        """flag = 1 if this band holds the overlay; its pointer = ptr + (band - b0)*stride."""
        no, ml, md = Kn.L("no"), Kn.L("ml"), Kn.L("md")
        a.ld0(flag, 0)
        a.movrr(0x57, 0x19); a.subrr(0x57, b0); a.movrr0(0x18, 0x57)
        a.subrr(0x57, nb); a.jmp(no, cc="C", neg=True)
        a.ld0(flag, 1)
        a.movrr(0x4A, ptr); a.movrr(0x4B, ptr + 1)
        a.movrr(0x57, 0x18); a.ld0(0x1A, stride); a.ld0(0x1B, 0)
        a.label(ml); a.an(0x57, 0xFF); a.jmp(md, cc="NZ", neg=True)
        a.addm(0x4A, 0x1A, 2); a.sb(0x57, 1); a.jmp(ml)
        a.label(md)
        lo, hi = (0x39, 0x79) if ireg == 1 else (0x3A, 0x7A)
        a.movrr0(lo, 0x4A); a.movrr0(0x1E, 0x4B); a.movrr(hi, 0x1E)
        a.label(no)
    overlay(0x1F, 0x20, 0x22, 0x23, 2*WB, 1)                 # ball   -> IY
    overlay(0x28, 0x24, 0x26, 0x27, W, 2)                    # shadow -> IZ
    a.movrr(0x57, 0x1F); a.orrr(0x57, 0x28); a.movrr0(0x29, 0x57)   # any overlay in this band
    a.ld0(0x1D, 0)                                           # group index
    a.movrr(0x58, 0x10); a.ld(0x59, 0); a.movrr0(0x1E, 0x58); a.subrr(0x59, 0x1E)    # t = -x0
    a.ld(0x47, 12)
    a.label("grp")
    a.ldm(0x48, 0x4F, ireg=0, bank1=True)                    # background bytes
    a.movrr(0x57, 0x29); a.an(0x57, 1); a.jmp("send", cc="NZ", neg=True)
    a.movrr(0x57, 0x1D); a.subrr(0x57, 0x16); a.subrr(0x57, 0x17); a.jmp("send", cc="C", neg=True)
    a.movrr0(0x2A, 0x59)                                     # t at group start
    # shadow pass: byte |= ink
    a.movrr(0x57, 0x28); a.an(0x57, 1); a.jmp("nosh", cc="NZ", neg=True)
    a.movrr(0x5F, 0x2A)
    for k in range(8):
        r = 0x48 + k; sk = Kn.L("ss")
        a.movrr0(0x1E, 0x5F); a.movrr(0x57, 0x1E); a.sb(0x57, W); a.jmp(sk, cc="C", neg=True)
        a.ldm(0x5A, 0x5A, ireg=2, bank1=True); a.movrr0(0x1A, 0x5A); a.orrr(r, 0x1A)
        a.label(sk); a.sb(0x5F, 0xFF)
    a.label("nosh")
    # ball pass: byte = (byte & ~mask) | ink
    a.movrr(0x57, 0x1F); a.an(0x57, 1); a.jmp("nobl", cc="NZ", neg=True)
    a.movrr(0x5F, 0x2A)
    for k in range(8):
        r = 0x48 + k; sk = Kn.L("sb")
        a.movrr0(0x1E, 0x5F); a.movrr(0x57, 0x1E); a.sb(0x57, WB); a.jmp(sk, cc="C", neg=True)
        a.ldm(0x5A, 0x5B, ireg=1, bank1=True)
        a.movrr0(0x1A, 0x5B); a.andrr(r, 0x1A); a.movrr0(0x1A, 0x5A); a.orrr(r, 0x1A)
        a.label(sk); a.sb(0x5F, 0xFF)
    a.label("nobl")
    a.label("send")
    a.sb(0x59, 0xF8)                                         # t += 8
    a.stlem(0x48, 0x4F, DAT)
    a.ad(0x1D, 1); a.sb(0x47, 1); a.jmp("grp", cc="NZ")
    a.ad(0x19, 1); a.movrr(0x57, 0x19); a.an(0x57, 0x08); a.jmp("band", cc="NZ", neg=True)
    a.label("B")
    if DELAY:
        a.ld(0x50, DELAY); a.label("dl"); a.ld(0x51, 0xFF); a.label("di")
        a.sb(0x51, 1); a.jmp("di", cc="NZ"); a.sb(0x50, 1); a.jmp("dl", cc="NZ")
    if stop_after is not None:
        a.sb(0x6E, 1); a.jmp("go", cc="C", neg=True); a.sb(0x6D, 1); a.jmp("halt", cc="C")
        a.label("go")
    a.movrr0(0x39, 0x5C); a.movrr(0x79, 0x1C)                # restore frame-table pointer
    a.sb(0x6F, 1); a.jmp("frame", cc="NZ"); a.jmp("cycle")
    a.label("halt"); a.jmp("halt")
    code = a.assemble()
    assert CODE + len(code) <= 0x1C00, len(code)
    dst = os.path.join(ROOT, "out", "rom-bounce"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    orig = bytes(rom1)
    allb = [(CODE, code), (BG, pack(bg)), (FTAB, ftab), (IMGT, imgt)] + blobs
    used = []
    for adr, blob in allb:
        for u0, u1 in used: assert adr + len(blob) <= u0 or adr >= u1, hex(adr)
        assert all(orig[i] == 0xFF for i in range(adr, adr + len(blob))), hex(adr)
        used.append((adr, adr + len(blob))); rom1[adr:adr+len(blob)] = blob
    rom1[HOOK:HOOK+3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, len(code), sum(len(b) for _, b in allb[1:]), (bg, ims, seq)


def run_until(nframes, shot):
    labels, dst, cs, ds, M = build(stop_after=nframes)
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}")
    sc = os.path.join(ROOT, "out", "bounce.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait {500 + nframes*70}\nscale 1\nshot {shot}\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc],
                         capture_output=True, text=True, env=env).stderr
    cyc = next((int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH ")), None)
    return cyc, cs, ds, M


if __name__ == "__main__":
    ok = True
    for n in (0, 5, 30, 71, 80, 143, 150):
        shot = os.path.join(ROOT, "out", f"bounce{n}.pgm")
        cyc, cs, ds, (bg, ims, seq) = run_until(n, shot)
        got = D.read_pgm(shot); want = model_frame(n, bg, ims, seq)
        diff = sum(got[y][x] != want[y][x] for y in range(64) for x in range(96))
        ok &= diff == 0
        print(f"after {n:3d} frames: pixel diffs {diff}   frame {cyc} cyc = {910000/cyc:.1f} fps")
    print(f"code {cs} bytes, data {ds} bytes; all exact: {ok}")
