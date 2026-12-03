#!/usr/bin/env python3
"""Checkered solids rendered in real time on the fx-7000G, from external ROM.

A solid is given as vertices (integer sums of the unit axes), faces (an integer normal, a colour,
its edges) and edges (two vertices, a white and a black face): faces alternate black and white, so
every edge separates the two colours. Supported: the octahedron (black faces where the product of
the normal's signs is +1) and the cuboctahedron (black triangles, white squares).

Rotation R = Rz(roll) Rx(tilt) Ry(yaw), from three angle bytes (256 to a turn). Every entry of R is
a sum of products of up to three sines and cosines; product-to-sum identities turn each into sines
of a +- b +- c, so an entry is a short sum of lookups in a quarter-scale sine table: no multiplies.
A vertex's screen position is then a sum of +- entries; a face is visible when its normal's depth
(the third row of R) is positive.

Picture = fill(silhouette, drawn about 1.8 px oversize) xor fill(visible white faces): black faces,
white faces and a thin black rim where white faces meet the white background. Both fills come from
one edge-flag buffer: each drawn edge toggles one pixel per row, and a running xor along each row
fills it while it streams to the LCD. Vertex rows snap to pixel centres, so an edge starts exactly
on its vertex and needs one 16 / 8-bit division for its slope.

The integer model here and the native code match bit for bit.
"""
import math, os, sys
from fractions import Fraction
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [os.path.join(ROOT, "tools"), os.path.join(ROOT, "examples", "teapot")]
import extrom
from asm import Asm, CMD, DAT

R, RIM = 27.0, 1.8                       # vertex radius in pixels; the silhouette's extra
STEP = (3, 2, 1)                         # yaw, tilt, roll steps per frame (256 frames to a loop)
CX, CY = 48*256 + 127, 32*256            # screen centre, 8.8 (x biased so column = high byte)
BIT = [8 >> r if r < 4 else 0x80 >> (r - 4) for r in range(8)]
CODE = 0x8000
TAB = 0xB200                             # quarter-scale sine tables: Q, Q big (lo page, hi page)
ROWT = 0xB600                            # per row: buffer page, walk entry lo, hi (a page each)
BUF = 0x40                               # edge flags: band b in page BUF + b, column c at c + 1
VREC, VRECB = 0x4800, 0x4840             # vertex records (x lo, x hi, y lo, y hi), normal / big
ENT, ENTB = 0x4900, 0x4920               # matrix entries (16-bit), normal / big
s16 = lambda v: (v & 0xFFFF) - 65536*((v >> 15) & 1)


# ---------------------------------------------------------------- solids

class Solid:
    def __init__(self, name, verts, faces, edges, unit):
        self.name, self.verts, self.faces, self.edges, self.unit = name, verts, faces, edges, unit


def octahedron():
    verts = [tuple(s if k == ax else 0 for k in range(3)) for ax in range(3) for s in (1, -1)]
    faces = [((sx, sy, sz), sx*sy*sz > 0) for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)]
    edges = []
    for p, q in ((0, 1), (0, 2), (1, 2)):
        r = 3 - p - q
        for sp in (1, -1):
            for sq in (1, -1):
                fs = []
                for sr in (1, -1):
                    n = [0, 0, 0]; n[p], n[q], n[r] = sp, sq, sr
                    fs.append(next(i for i, (m, _) in enumerate(faces) if m == tuple(n)))
                w = next(i for i in fs if not faces[i][1])
                edges.append((verts.index(tuple(sp if k == p else 0 for k in range(3))),
                              verts.index(tuple(sq if k == q else 0 for k in range(3))), w,
                              next(i for i in fs if i != w)))
    return Solid("octahedron", verts, faces, edges, R)


def cuboctahedron():
    verts = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        for si in (1, -1):
            for sj in (1, -1):
                v = [0, 0, 0]; v[i], v[j] = si, sj; verts.append(tuple(v))
    tris = [(sx, sy, sz) for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)]
    squares = [tuple(s if k == ax else 0 for k in range(3)) for ax in range(3) for s in (1, -1)]
    faces = [(t, True) for t in tris] + [(q, False) for q in squares]     # black triangles
    edges = []
    for ti, t in enumerate(tris):
        for k in range(3):
            i, j = [m for m in range(3) if m != k]
            va = [0, 0, 0]; va[k], va[i] = t[k], t[i]
            vb = [0, 0, 0]; vb[k], vb[j] = t[k], t[j]
            sq = 8 + squares.index(tuple(t[k] if m == k else 0 for m in range(3)))
            edges.append((verts.index(tuple(va)), verts.index(tuple(vb)), sq, ti))
    return Solid("cuboctahedron", verts, faces, edges, R/math.sqrt(2))


SOLIDS = {"octa": octahedron, "cubocta": cuboctahedron}


# ---------------------------------------------------------------- rotation, as sine sums

def expand(factors):
    """A product of ('s'|'c', angle index) as {(ka, kb, kc, phase): coefficient}: sum of
    coefficient * sin(ka a + kb b + kc c + phase), sin(phase 64) = cos."""
    terms = {}
    for n, (fn, ang) in enumerate(factors):
        k = [0, 0, 0, 64 if fn == 'c' else 0]; k[ang] = 1
        if n == 0: terms = {tuple(k): Fraction(1)}; continue
        new = {}
        for t, c in terms.items():                        # sin X sin Y = (sin(X-Y+64) - sin(X+Y+64))/2
            for sg, cc in ((-1, c/2), (1, -c/2)):
                u = tuple((t[m] + sg*k[m]) for m in range(3)) + ((t[3] + sg*k[3] + 64) % 256,)
                new[u] = new.get(u, 0) + cc
        terms = new
    return terms


def normal_terms(terms):
    out = {}
    for (ka, kb, kc, ph), c in terms.items():
        ph %= 256
        if ph >= 128: ph -= 128; c = -c                    # sin(x + 128) = -sin x
        key = (ka, kb, kc, ph); out[key] = out.get(key, 0) + c
    return {k: int(c*4) for k, c in out.items() if c}      # in units of the quarter-scale table


A, B, C = 0, 1, 2
MATRIX = {                                                 # (row, column): [(sign, factors)]
    ('x', 0): [(1, [('c', C), ('c', A)]), (-1, [('s', C), ('s', A), ('s', B)])],
    ('x', 1): [(-1, [('s', C), ('c', B)])],
    ('x', 2): [(1, [('c', C), ('s', A)]), (1, [('s', C), ('c', A), ('s', B)])],
    ('y', 0): [(1, [('s', C), ('c', A)]), (1, [('c', C), ('s', A), ('s', B)])],
    ('y', 1): [(1, [('c', C), ('c', B)])],
    ('y', 2): [(1, [('s', C), ('s', A)]), (-1, [('c', C), ('c', A), ('s', B)])],
    ('z', 0): [(-1, [('s', A), ('c', B)])],
    ('z', 1): [(1, [('s', B)])],
    ('z', 2): [(1, [('c', A), ('c', B)])],
}
TERMS = {}
for key, prods in MATRIX.items():
    tot = {}
    for sg, fac in prods:
        for t, c in expand(fac).items(): tot[t] = tot.get(t, 0) + sg*c
    TERMS[key] = normal_terms(tot)
KEYS = list(MATRIX)                                        # entry order in RAM


def tables(solid):
    q = lambda unit: [round(unit*64*math.sin(2*math.pi*t/256)) & 0xFFFF for t in range(256)]
    return q(solid.unit), q(solid.unit*(R + RIM)/R)


# ---------------------------------------------------------------- model

def angle(t, ang):
    return (t[0]*ang[0] + t[1]*ang[1] + t[2]*ang[2] + t[3]) & 255


def entries(Q, ang, rows):
    return {key: sum(c*Q[angle(t, ang)] for t, c in TERMS[key].items()) & 0xFFFF
            for key in KEYS if key[0] in rows}


def vertices(solid, E):
    out = []
    for v in solid.verts:
        x, y = CX, CY
        for k, c in enumerate(v):
            x += c*E['x', k]; y -= c*E['y', k]
        out.append((x & 0xFFFF, y & 0xFFFF))
    return out


def edge(buf, A_, B_):
    n = (B_[1] >> 8) - (A_[1] >> 8)
    if n == 0: return
    dx = s16(B_[0] - A_[0])
    top, flip = (B_, 1) if n < 0 else (A_, 0)
    if dx < 0: flip ^= 1
    q = abs(dx) // abs(n)
    slope = (-q if flip else q) & 0xFFFF
    x, row = top[0], top[1] >> 8
    for r in range(row, row + abs(n)):
        buf[r >> 3][x >> 8] ^= BIT[r & 7]
        x = (x + slope) & 0xFFFF


def frame(solid, ang):
    """The LCD image (64 x 96, 1 = black) of the native frame for angles (yaw, tilt, roll)."""
    Q, QB = tables(solid)
    E, EB = entries(Q, ang, 'xyz'), entries(QB, ang, 'xy')
    vn, vb = vertices(solid, E), vertices(solid, EB)
    vis = [s16(sum(n[k]*E['z', k] for k in range(3)) - 1) >= 0 for n, _ in solid.faces]
    buf = [[0]*96 for _ in range(8)]
    for va, vb_, w, k in solid.edges:
        if vis[w]: edge(buf, vn[va], vn[vb_])
        if vis[w] != vis[k]: edge(buf, vb[va], vb[vb_])
    img = np.zeros((64, 96), np.uint8)
    for band in range(8):
        acc = 0
        for c in range(96):
            acc ^= buf[band][c]
            for r in range(8):
                if acc & BIT[r]: img[band*8 + r, c] = 1
    return img


def angles_at(k, start=(0, 0, 0)):
    return tuple((s + k*d) & 255 for s, d in zip(start, STEP))


# ---------------------------------------------------------------- native

def build_code(solid, start=(0, 0, 0), loop=True):
    a = Asm(CODE)
    assert len(solid.faces) <= 16
    page = lambda t, hi: (TAB >> 8) + 2*t + hi
    V = lambda f: 0x60 + f                                    # face visible: $FF (bank 1)

    def tob0(d0, s1): a.movrr0(d0, s1); a.movrr0(d0 + 1, s1 + 1)

    def lk(dst, ang, t):                                      # dst (bank 1 pair) = table t [ang]
        a.ld(0x78, page(t, 0)); a.ld_ro(dst, ang); a.ld(0x78, page(t, 1)); a.ld_ro(dst + 1, ang)

    def ptr(ireg, adr):
        a.ldw(ireg, adr)

    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    for k in range(8): a.ld(0x70 + k, 0)
    for b in range(8):                                        # clear the edge-flag buffer
        ptr(2, (BUF + b)*256); a.ld(0x47, 12)
        a.label(f"clr{b}"); a.stm(0x70, 0x77, ireg=2); a.sb(0x47, 1); a.jmp(f"clr{b}", cc="NZ")
    for k in range(3): a.ld0(0x28 + k, start[k])

    a.label("A")
    a.ld0(0x38, 0)
    # matrix entries: each a sum of quarter-scale sines; screen rows at both scales
    for i, key in enumerate(KEYS):
        both = key[0] != 'z'
        a.ld(0x50, 0); a.ld(0x51, 0)
        if both: a.ld(0x58, 0); a.ld(0x59, 0)
        for t, c in TERMS[key].items():
            a.ld(0x40, t[3])
            for m in range(3):
                for _ in range(abs(t[m])): (a.addrr if t[m] > 0 else a.subrr)(0x40, 0x28 + m)
            a.movrr0(0x12, 0x40)
            for tab, acc in ((0, 0x50), (1, 0x58))[:2 if both else 1]:
                lk(0x42, 0x12, tab); tob0(0x10, 0x42)
                for _ in range(abs(c)): (a.addm if c > 0 else a.subm)(acc, 0x10)
        a.ld0(0x3A, (ENT + 2*i - 1) & 0xFF); a.ld(0x7A, (ENT + 2*i - 1) >> 8); a.stm(0x50, 0x51, ireg=2)
        if both:
            a.ld0(0x3A, (ENTB + 2*i - 1) & 0xFF); a.ld(0x7A, (ENTB + 2*i - 1) >> 8); a.stm(0x58, 0x59, ireg=2)
    # face visibility: depth of the normal - 1 >= 0
    for f, (n, _) in enumerate(solid.faces):
        a.ld(0x50, 0xFF); a.ld(0x51, 0xFF)
        for k in range(3):
            if n[k]:
                ptr(1, ENT + 2*KEYS.index(('z', k))); a.ldm(0x10, 0x11, ireg=1, bank1=False)
                for _ in range(abs(n[k])): (a.addm if n[k] > 0 else a.subm)(0x50, 0x10)
        a.ld(V(f), 0xFF); a.an(0x51, 0x80); a.jmp(f"vf{f}", cc="NZ", neg=True); a.ld(V(f), 0)
        a.label(f"vf{f}")
    # vertices, both scales
    for ent, rec in ((ENT, VREC), (ENTB, VRECB)):
        a.ld0(0x3A, (rec - 1) & 0xFF); a.ld(0x7A, (rec - 1) >> 8)
        for v in solid.verts:
            a.ld(0x58, CX & 0xFF); a.ld(0x59, CX >> 8); a.ld(0x5A, CY & 0xFF); a.ld(0x5B, CY >> 8)
            for k, c in enumerate(v):
                if not c: continue
                ptr(1, ent + 2*KEYS.index(('x', k))); a.ldm(0x20, 0x21, ireg=1, bank1=False)
                ptr(1, ent + 2*KEYS.index(('y', k))); a.ldm(0x22, 0x23, ireg=1, bank1=False)
                for _ in range(abs(c)):
                    (a.addm if c > 0 else a.subm)(0x58, 0x20); (a.subm if c > 0 else a.addm)(0x5A, 0x22)
            a.stm(0x58, 0x5B, ireg=2)
    # edges: a visible white face's at its size, the silhouette's oversize
    def call(rec, va, vb):
        ptr(1, rec + 4*va); a.ldm(0x18, 0x1B, ireg=1, bank1=False)
        ptr(1, rec + 4*vb); a.ldm(0x1C, 0x1F, ireg=1, bank1=False)
        a.cal("edge")
    for k, (va, vb, w, bl) in enumerate(solid.edges):
        a.an(V(w), 0xFF); a.jmp(f"wh{k}", cc="NZ", neg=True)
        call(VREC, va, vb)
        a.an(V(bl), 0xFF); a.jmp(f"nx{k}", cc="NZ"); a.jmp(f"sil{k}")
        a.label(f"wh{k}")
        a.an(V(bl), 0xFF); a.jmp(f"nx{k}", cc="NZ", neg=True)
        a.label(f"sil{k}"); call(VRECB, va, vb)
        a.label(f"nx{k}")
    # fill along each band row, stream it to the LCD, clear it behind
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        for b in range(4*half, 4*half + 4):
            ptr(0, (BUF + b)*256 + 1); ptr(2, (BUF + b)*256); a.ld0(0x30, 0); a.ld(0x47, 12)
            a.label(f"f{b}")
            a.ldm(0x48, 0x4F, ireg=0); a.xorrr(0x48, 0x30)
            for k in range(7): a.movrr0(0x31, 0x48 + k); a.xorrr(0x49 + k, 0x31)
            a.movrr0(0x30, 0x4F)
            a.stlem(0x48, 0x4F, DAT); a.stm(0x70, 0x77, ireg=2)
            a.sb(0x47, 1); a.jmp(f"f{b}", cc="NZ")
    a.label("B")
    if not loop: a.jmp("B")
    for k in range(3): a.ad(0x28 + k, STEP[k])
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


def build(solid, start=(0, 0, 0), loop=True, name=None):
    a = build_code(solid, start, loop); code = a.assemble()
    assert CODE + len(code) <= 0x9FD0, len(code)
    tabs = b''.join(bytes(v & 0xFF for v in T) + bytes(v >> 8 for v in T) for T in tables(solid))
    rowt = bytes(BUF + (r >> 3) for r in range(256)) + \
        bytes(a.labels[f"R{r & 7}"] & 0xFF for r in range(256)) + bytes(a.labels[f"R{r & 7}"] >> 8 for r in range(256))
    dst = os.path.join(ROOT, "out", name or f"rom-{solid.name}"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for o in range(0x8000):
        if not any(k0 <= o < k1 for k0, k1 in extrom.KEEP): rom1[o] = 0xFF
    extrom.place(rom1, [(CODE, code), (TAB, tabs), (ROWT, rowt)])
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst, a.labels, len(code)


def check_matrix():
    """The sine sums against a float rotation matrix, in pixels."""
    worst = 0
    for ang in ((0, 0, 0), (17, 90, 201), (100, 33, 66), (240, 128, 5)):
        Q, _ = tables(cuboctahedron())
        E = entries(Q, ang, 'xyz')
        a_, b_, c_ = (2*math.pi*t/256 for t in ang)
        Ry = np.array([[math.cos(a_), 0, math.sin(a_)], [0, 1, 0], [-math.sin(a_), 0, math.cos(a_)]])
        Rx = np.array([[1, 0, 0], [0, math.cos(b_), -math.sin(b_)], [0, math.sin(b_), math.cos(b_)]])
        Rz = np.array([[math.cos(c_), -math.sin(c_), 0], [math.sin(c_), math.cos(c_), 0], [0, 0, 1]])
        M = Rz @ Rx @ Ry
        for (row, col), v in E.items():
            worst = max(worst, abs(s16(v)/256 - M['xyz'.index(row), col]*cuboctahedron().unit))
    return worst


if __name__ == "__main__":
    import teaplay as TP
    print(f"rotation from sine sums vs float: worst {check_matrix():.3f} px")
    for key in sys.argv[1:] or SOLIDS:
        solid = SOLIDS[key]()
        for k in (0, 13, 50, 101, 166, 230):
            ang = angles_at(k, (11, 40, 7))
            dst, labels, ncode = build(solid, ang, loop=False)
            cyc, img = TP.shoot(dst, labels)
            diff = int((img[:64, :96] != frame(solid, ang)).sum())
            print(f"{solid.name} {ang}: {cyc:,} cycles ({910000/cyc:.1f} fps), pixels unlike the model: {diff}")
        print(f"code {ncode} B")


def record_gif(solid, path, seconds, ms):
    """Run the loop in fxbench; keep the shots that show a whole model frame; one 256-frame loop."""
    import subprocess
    from PIL import Image
    dst, labels, _ = build(solid, name=f"rom-{solid.name}-gif")
    rec = os.path.join(ROOT, "out", f"{solid.name}-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    sc = os.path.join(ROOT, "out", f"{solid.name}-rec.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nscale 3\nwait 300\nrecord {rec} 10\nwait {seconds*1000}\nrecord off\n")
    subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True,
                   env=dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}"))
    want = [frame(solid, angles_at(k)).tobytes() for k in range(256)]
    cap, torn = {}, 0
    for f in sorted(os.listdir(rec)):
        im = Image.open(os.path.join(rec, f)).convert("L")
        b = (np.array(im)[1::3, 1::3][:64, :96] < 128).astype(np.uint8).tobytes()
        if b in want: cap.setdefault(b, im)
        else: torn += 1
    missing = [k for k in range(256) if want[k] not in cap]
    fr = [cap[want[k]] for k in range(256) if want[k] in cap]
    fr[0].save(path, save_all=True, append_images=fr[1:], duration=ms, loop=0)
    return len(fr), missing, torn
