#!/usr/bin/env python3
"""A checkered octahedron, rendered in real time on the fx-7000G from external ROM.

The octahedron's vertices are the rotated axes, so a frame needs only the rotation matrix. With
yaw a and tilt b (each a byte, 256 to a turn), every matrix entry is a sine or, by the
product-to-sum identities, a sum of two half-scale sines of a + b and a - b: table lookups and adds,
no multiplies. Faces alternate black and white (four meet at every vertex); a face is black when
the product of its signs is +1, and visible when its normal has a positive depth component.

Picture = fill(silhouette, drawn 1.8 px oversize) xor fill(visible white faces): black faces,
white faces and a thin black rim where white faces meet the white background. Both fills come from
one edge-flag buffer: each drawn edge toggles one pixel per row, and a running xor along each row
fills it while it streams to the LCD. Vertex rows snap to pixel centres, so an edge starts exactly
on its vertex and needs one 16 / 8-bit division for its slope.

Integer model (this file) and native code match bit for bit.
"""
import math, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [os.path.join(ROOT, "tools"), os.path.join(ROOT, "examples", "teapot")]
import extrom
from asm import Asm, CMD, DAT

S, BIG = 27.0, 28.8                      # radius in pixels; the silhouette's
DA, DB = 3, 2                            # angle steps per frame (256 frames to a loop)
CX, CY = 48*256 + 127, 32*256            # screen centre, 8.8 (x biased so column = high byte)
BIT = [8 >> r if r < 4 else 0x80 >> (r - 4) for r in range(8)]
CODE = 0x8000
TAB = 0x9000                             # sine tables: F, H, F2, H2 (lo page, hi page each)
ROWT = 0x9800                            # per row: buffer page, walk entry lo, hi (a page each)
BUF = 0x40                               # edge flags: band b in page BUF + b, column c at c + 1
VREC = 0x4800                            # vertex records (x lo, x hi, y lo, y hi): 6 + 6 (big)

sine = lambda amp: [round(amp*math.sin(2*math.pi*t/256)) & 0xFFFF for t in range(256)]
TABLES = [sine(S*256), sine(S*128), sine(BIG*256), sine(BIG*128)]     # F, H, F2, H2
s16 = lambda v: (v & 0xFFFF) - 65536*((v >> 15) & 1)

FACES = [(sx, sy, sz) for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)]   # id = index
EDGES = []                               # (vertex a, vertex b, white face id, black face id)
for p, q in ((0, 1), (0, 2), (1, 2)):
    r = 3 - p - q
    for sp in (1, -1):
        for sq in (1, -1):
            fs = []
            for sr in (1, -1):
                f = [0, 0, 0]; f[p], f[q], f[r] = sp, sq, sr; fs.append(FACES.index(tuple(f)))
            white = next(i for i in fs if math.prod(FACES[i]) < 0)
            EDGES.append((2*p + (sp < 0), 2*q + (sq < 0), white, next(i for i in fs if i != white)))


# ---------------------------------------------------------------- model

def geometry(a, b, F, H):
    s, d = (a + b) & 255, (a - b) & 255
    Xx, Xz, Fb64, zy = F[(a + 64) & 255], F[a], F[(b + 64) & 255], F[b]
    Yz, Yx = (H[s] - H[d]) & 0xFFFF, (H[(s + 64) & 255] - H[(d + 64) & 255]) & 0xFFFF
    W, zz = (H[s] + H[d]) & 0xFFFF, (H[(s + 64) & 255] + H[(d + 64) & 255]) & 0xFFFF
    verts = []
    for xa, ya, ysg in ((Xx, Yx, 1), (Fb64, Fb64, -1), (Xz, Yz, 1)):
        for sg in (1, -1):
            x = CX if ysg < 0 else (CX + sg*xa) & 0xFFFF      # the Y axis stays on the centre line
            verts.append((x, (CY + sg*ysg*ya) & 0xFFFF))
    return verts, (zy, zz, W)


def visible(zy, zz, W):
    V = [0]*8
    for fid, sy, sz in ((0, 1, 1), (1, 1, -1), (2, -1, 1), (3, -1, -1)):
        D = s16(sy*zy + sz*zz - W)
        V[fid], V[7 - fid] = (0xFF, 0) if D >= 0 else (0, 0xFF)
    return V


def edge(buf, A, B):
    n = (B[1] >> 8) - (A[1] >> 8)
    if n == 0: return
    dx = s16(B[0] - A[0])
    top, flip = (B, 1) if n < 0 else (A, 0)
    if dx < 0: flip ^= 1
    q = abs(dx) // abs(n)
    slope = (-q if flip else q) & 0xFFFF
    x, row = top[0], top[1] >> 8
    for r in range(row, row + abs(n)):
        buf[r >> 3][x >> 8] ^= BIT[r & 7]
        x = (x + slope) & 0xFFFF


def frame(a, b):
    """The LCD image (64 x 96, 1 = black) of the native frame for angles a, b."""
    vn, z = geometry(a, b, TABLES[0], TABLES[1])
    vb, _ = geometry(a, b, TABLES[2], TABLES[3])
    V = visible(*z)
    buf = [[0]*96 for _ in range(8)]
    for va, vb_, w, k in EDGES:
        if V[w]: edge(buf, vn[va], vn[vb_])
        if V[w] != V[k]: edge(buf, vb[va], vb[vb_])
    img = np.zeros((64, 96), np.uint8)
    for band in range(8):
        acc = 0
        for c in range(96):
            acc ^= buf[band][c]
            for r in range(8):
                if acc & BIT[r]: img[band*8 + r, c] = 1
    return img


# ---------------------------------------------------------------- native

def build_code(a0=0, b0=0, loop=True):
    a = Asm(CODE)
    page = lambda t, hi: (TAB >> 8) + 2*t + hi

    def tob0(d0, s1): a.movrr0(d0, s1); a.movrr0(d0 + 1, s1 + 1)

    def lk(dst, ang, t):                                      # dst (bank 1 pair) = table t [ang]
        a.ld(0x78, page(t, 0)); a.ld_ro(dst, ang); a.ld(0x78, page(t, 1)); a.ld_ro(dst + 1, ang)

    def geom(t, first, rec):
        F, H = t, t + 1
        lk(0x40, 0x2C, F); lk(0x42, 0x28, F); lk(0x44, 0x2D, F); lk(0x46, 0x29, F)
        lk(0x48, 0x2A, H); lk(0x4A, 0x2B, H); lk(0x4C, 0x2E, H); lk(0x4E, 0x2F, H)
        tob0(0x08, 0x4A); tob0(0x12, 0x48); tob0(0x16, 0x4C); tob0(0x0C, 0x4E)
        a.subm(0x48, 0x08); a.addm(0x4E, 0x16); a.subm(0x4C, 0x0C); a.addm(0x4A, 0x12)  # Yz zz Yx W
        if first:                                             # visibility, faces 0-3 and opposites
            tob0(0x10, 0x46); tob0(0x18, 0x4E); tob0(0x20, 0x4A)
            for fid, (dst, sy, sz) in enumerate(((0x50, 1, 1), (0x58, 1, -1), (0x60, -1, 1), (0x70, -1, -1))):
                a.ld(dst, 0); a.ld(dst + 1, 0)
                (a.addm if sy > 0 else a.subm)(dst, 0x10); (a.addm if sz > 0 else a.subm)(dst, 0x18)
                a.subm(dst, 0x20)
                a.ld0(0x30 + fid, 0xFF); a.ld0(0x37 - fid, 0)
                a.an(dst + 1, 0x80); a.jmp(f"v{fid}", cc="NZ", neg=True)
                a.ld0(0x30 + fid, 0); a.ld0(0x37 - fid, 0xFF)
                a.label(f"v{fid}")
        a.ld0(0x3A, (rec - 1) & 0xFF); a.ld(0x7A, (rec - 1) >> 8)
        for xa, ya, ysg in ((0x40, 0x4C, 1), (None, 0x44, -1), (0x42, 0x48, 1)):
            if xa: tob0(0x20, xa)
            tob0(0x22, ya)
            for sg in (1, -1):
                a.ld(0x58, CX & 0xFF); a.ld(0x59, CX >> 8); a.ld(0x5A, CY & 0xFF); a.ld(0x5B, CY >> 8)
                if xa: (a.addm if sg > 0 else a.subm)(0x58, 0x20)
                (a.addm if sg*ysg > 0 else a.subm)(0x5A, 0x22)
                a.stm(0x58, 0x5B, ireg=2)

    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    for k in range(8): a.ld(0x68 + k, 0)
    for b in range(8):                                        # clear the edge-flag buffer
        a.ldw(2, (BUF + b)*256); a.ld(0x47, 12)
        a.label(f"clr{b}"); a.stm(0x68, 0x6F, ireg=2); a.sb(0x47, 1); a.jmp(f"clr{b}", cc="NZ")
    a.ld0(0x28, a0); a.ld0(0x29, b0)

    a.label("A")
    a.ld0(0x38, 0)
    for dst, x, y, op in ((0x2A, 0x28, 0x29, "add"), (0x2B, 0x28, 0x29, "sub")):
        a.movrr(0x40, x); (a.addrr if op == "add" else a.subrr)(0x40, y); a.movrr0(dst, 0x40)
    for dst, src in ((0x2C, 0x28), (0x2D, 0x29), (0x2E, 0x2A), (0x2F, 0x2B)):
        a.movrr(0x40, src); a.sb(0x40, 0xC0); a.movrr0(dst, 0x40)     # + 64
    geom(0, True, VREC)
    geom(2, False, VREC + 0x20)
    for k, (va, vb, w, bl) in enumerate(EDGES):
        for big in (False, True):
            t = f"e{k}{int(big)}"
            a.movrr(0x60, 0x30 + w)
            if big: a.xorrr(0x60, 0x30 + bl)
            a.an(0x60, 0xFF); a.jmp(t, cc="NZ", neg=True)
            rec = VREC + (0x20 if big else 0)
            a.ldw(1, rec + 4*va); a.ldm(0x18, 0x1B, ireg=1, bank1=False)
            a.ldw(1, rec + 4*vb); a.ldm(0x1C, 0x1F, ireg=1, bank1=False)
            a.cal("edge")
            a.label(t)
    # fill along each band row, stream it to the LCD, clear it behind
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        for b in range(4*half, 4*half + 4):
            a.ldw(0, (BUF + b)*256 + 1); a.ldw(2, (BUF + b)*256); a.ld0(0x30, 0); a.ld(0x47, 12)
            a.label(f"f{b}")
            a.ldm(0x48, 0x4F, ireg=0); a.xorrr(0x48, 0x30)
            for k in range(7): a.movrr0(0x31, 0x48 + k); a.xorrr(0x49 + k, 0x31)
            a.movrr0(0x30, 0x4F)
            a.stlem(0x48, 0x4F, DAT); a.stm(0x68, 0x6F, ireg=2)
            a.sb(0x47, 1); a.jmp(f"f{b}", cc="NZ")
    a.label("B")
    if not loop: a.jmp("B")
    a.ad(0x28, DA); a.ad(0x29, DB)
    a.jmp("A")

    # ---- edge: A in bank 0 $18-$1B (x lo, x hi, y lo, y hi = row), B in $1C-$1F
    a.label("edge")
    a.movrr(0x44, 0x1F); a.subrr(0x44, 0x1B); a.an(0x44, 0xFF); a.jmp("eret", cc="NZ", neg=True)
    a.movrr(0x40, 0x1C); a.movrr(0x41, 0x1D); a.subm(0x40, 0x18)          # dx
    a.ld(0x45, 0)
    a.movrr0(0x15, 0x44); a.movrr(0x4F, 0x15); a.an(0x4F, 0x80); a.jmp("eA", cc="NZ", neg=True)
    a.inv(0x44); a.sb(0x44, 0xFF); a.ld(0x45, 1)                           # B on top
    a.movrr(0x56, 0x1C); a.movrr(0x57, 0x1D); a.movrr(0x4A, 0x1F); a.jmp("eS")
    a.label("eA")
    a.movrr(0x56, 0x18); a.movrr(0x57, 0x19); a.movrr(0x4A, 0x1B)
    a.label("eS")
    a.movrr0(0x16, 0x4A)                                      # top row (bank 0)
    tob0(0x10, 0x40); a.movrr(0x4F, 0x11); a.an(0x4F, 0x80); a.jmp("ep", cc="NZ", neg=True)
    a.ld(0x40, 0); a.ld(0x41, 0); a.subm(0x40, 0x10); a.xr(0x45, 1)       # |dx|
    a.label("ep")
    a.movrr0(0x12, 0x44); a.ld(0x4B, 0)                       # |dx| / |n|: the borrow is the
    for i in range(16):                                       # inverted quotient bit
        a.rou(0x40); a.rou(0x41); a.rou(0x4B); a.subrr(0x4B, 0x12)
        a.jmp(f"dq{i}", cc="C", neg=True); a.addrr(0x4B, 0x12); a.stc()
        a.label(f"dq{i}")
    a.rou(0x40); a.rou(0x41); a.inv(0x40); a.inv(0x41)
    a.an(0x45, 0xFF); a.jmp("es", cc="NZ", neg=True)
    tob0(0x10, 0x40); a.ld(0x40, 0); a.ld(0x41, 0); a.subm(0x40, 0x10)
    a.label("es")
    a.movrr0(0x06, 0x40); a.movrr0(0x07, 0x41)               # slope (bank 0)
    a.ld(0x78, ROWT >> 8); a.ld_ro(0x7A, 0x16)                # buffer page of the top row
    a.ld(0x78, (ROWT >> 8) + 1); a.ld_ro(0x4C, 0x16); a.movrr0(0x14, 0x4C)
    a.ld(0x78, (ROWT >> 8) + 2); a.ld_ro(0x4D, 0x16)
    a.movrr0(0x13, 0x7A); a.movrr(0x78, 0x13); a.ld0(0x38, 1)
    a.movrr(0x4E, 0x12)                                       # rows
    a.ijmp(0x14, 0x4D)
    for k in range(8):
        a.label(f"R{k}")
        a.movrr0(0x3A, 0x57); a.ld_ro(0x5D, 0x3A); a.xr(0x5D, BIT[k]); a.st_inc(0x5D, 2)
        a.addm(0x56, 0x06); a.sb(0x4E, 1); a.jmp("wdone", cc="NZ", neg=True)
    a.sb(0x78, 0xFF); a.sb(0x7A, 0xFF); a.jmp("R0")
    a.label("wdone"); a.ld0(0x38, 0)
    a.label("eret"); a.rtn()
    return a


def build(a0=0, b0=0, loop=True, name="rom-octa"):
    a = build_code(a0, b0, loop); code = a.assemble()
    assert CODE + len(code) <= TAB, len(code)
    tabs = b''.join(bytes(v & 0xFF for v in T) + bytes(v >> 8 for v in T) for T in TABLES)
    rowt = bytes(BUF + (r >> 3) for r in range(256)) + \
        bytes(a.labels[f"R{r & 7}"] & 0xFF for r in range(256)) + bytes(a.labels[f"R{r & 7}"] >> 8 for r in range(256))
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for o in range(0x8000):
        if not any(k0 <= o < k1 for k0, k1 in extrom.KEEP): rom1[o] = 0xFF
    extrom.place(rom1, [(CODE, code), (TAB, tabs), (ROWT, rowt)])
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst, a.labels, len(code)


if __name__ == "__main__":
    import teaplay as TP
    worst = 0
    for a0, b0 in ((0, 0), (20, 7), (45, 100), (77, 200), (130, 33), (190, 150), (233, 251)):
        dst, labels, ncode = build(a0, b0, loop=False)
        cyc, img = TP.shoot(dst, labels)
        want = frame(a0, b0)
        diff = int((img[:64, :96] != want).sum())
        worst = max(worst, cyc)
        print(f"angles ({a0:3d},{b0:3d}): {cyc:,} cycles ({910000/cyc:.1f} fps), pixels unlike the model: {diff}")
    print(f"code {ncode} B")
