#!/usr/bin/env python3
"""Milestone 2: one tumbling ship, hidden-line wireframe, on the NM-320.

Per frame, all on the calculator:

1. Orientation. The ship's three axis vectors (16-bit components, 1.0 = $7000) turn by two
   small-angle rotations, each a Minsky pair a -= b/16, b += a/16 (the second step uses the
   new a, which keeps the turn stable). The matrix bytes m_ij are the components' high bytes.
2. The chain. The matrix's 18 nibble-routine low bytes are written into the column-by-column
   return-stack chain of mat.py, plus a 6-byte chain for the depth row alone.
3. Vertices. Each batch of four vertices goes through the matrix with one CAL (mat.py: all
   three rows, 4 lanes). The lanes are unpacked and each vertex is projected by one table:
   P[z][x] = x * F / (D + z), indexed by the high bytes of the view-space lanes.
4. Faces. Each batch of four face normals goes through the depth-row chain only. A face is
   visible when its normal's depth is below a per-face threshold (from the plane's distance
   and the viewing distance), so perspective is right, not just the normal's sign.
5. Edges. An edge is drawn when either of its faces is visible: Bresenham lines (x-major or
   y-major, normalised to step +x or +y) into a RAM frame buffer in natural bit order, bit 7
   at the top of each 8-row band.
6. The LCD. The buffer streams to the LCD 8 bytes at a time with an unrolled nibble swap
   per byte (the LCD wants rows 3,2,1,0,7,6,5,4), and is cleared behind.

The Python model below follows the same integer steps, so the LCD is compared pixel for pixel.

    python3 examples/space/ship.py           # check frames, cycles; build the looping ROM
    python3 examples/space/ship.py gif       # also record examples/space/ship.gif
"""
import itertools, math, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, HERE)
from asm import Asm, CMD, DAT
import extrom as XR
from nibble import shortest, XS
from dot import expanded, SP_LO, SP_HI
import mat
from mat import ACCS, PAGES, M

HOOK = 0x7138
MISC, CODE = 0x8000, 0x8800                       # mat.py's pages sit at $8100-$86FF
PT, ZH, ZL, ROWHI, ROWMASK, DATA = 0xA100, 0xB200, 0xB280, 0xB300, 0xB380, 0xB400
FB = 0x4000                                       # band b at FB + 256 b, columns 0..95
CHAIN, CHAINZ = 0x4060, 0x4090                    # 44 and 20 bytes
SXY, VIS, ORI = 0x4160, 0x41A0, 0x4260            # screen (x, y) per vertex; face flags; axes
SAVL, SAVH = 0x5A, 0x3C
D, F, ONE = 96, 82, 0x7000                        # view distance and focal length (index units)
s8 = lambda v: (v & 0xFF) - 256 * ((v >> 7) & 1)
s16 = lambda v: (v & 0xFFFF) - 65536 * ((v >> 15) & 1)


# ---------------------------------------------------------------- the ship (an original design)

VERTS = [(0, 0, 62), (0, 14, 8), (-58, 0, -22), (58, 0, -22),
         (-16, 10, -34), (16, 10, -34), (-16, -8, -34), (16, -8, -34), (0, -10, 4)]


def hull(pts):
    """Faces of the convex hull: (integer outward normal, vertex set), and its edges."""
    P = [np.array(p, float) for p in pts]
    faces = {}
    for a, b, c in itertools.combinations(range(len(P)), 3):
        n = np.cross(P[b] - P[a], P[c] - P[a])
        if np.linalg.norm(n) < 1e-6: continue
        n /= np.linalg.norm(n); d = n @ P[a]
        s = [n @ p - d for p in P]
        if max(s) > 1e-6: n, d, s = -n, -d, [-x for x in s]
        if max(s) > 1e-6: continue
        on = frozenset(k for k, x in enumerate(s) if abs(x) < 1e-6)
        faces[on] = n
    out = []
    for on, n in faces.items():
        ni = tuple(int(round(v * 60)) for v in n)
        out.append((ni, on))
    edges = []
    for (f1, (_, a)), (f2, (_, b)) in itertools.combinations(enumerate(out), 2):
        c = a & b
        if len(c) == 2: edges.append((*sorted(c), f1, f2))
    return out, edges


FACES, EDGES = hull(VERTS)
NORMS = [n for n, _ in FACES]
DM = D * 256 / 112                                  # the view distance in model units
TH = [round(-112 * (np.array(n) @ np.array(VERTS[min(on)])) / DM) for n, on in FACES]


def ptable():
    return [[round((x - 32) * F / (D + z - 32)) for x in range(64)] for z in range(64)]


# ---------------------------------------------------------------- the model, step for step

def start_axes():
    return [[ONE, 0, 0], [0, ONE, 0], [0, 0, ONE]]


def turn(A):
    A = [r[:] for r in A]
    for p, q in ((0, 1), (1, 2)):
        for j in range(3):
            A[p][j] = s16(A[p][j] - (A[q][j] >> 4))
            A[q][j] = s16(A[q][j] + (A[p][j] >> 4))
    return A


def line(fb, xa, ya, xb, yb):
    dx, dy = xb - xa, yb - ya
    ax, ay = abs(dx), abs(dy)
    sgn = lambda v: -1 if v < 0 else 1
    if ax >= ay:
        (x, y), d = ((xb, yb), -sgn(dy)) if dx < 0 else ((xa, ya), sgn(dy))
        if dy == 0: d = 0
        err = ax >> 1
        for _ in range(ax + 1):
            fb[y, x] = 1
            err -= ay
            if err < 0: err += ax; y += d
            x += 1
    else:
        (x, y), d = ((xb, yb), -sgn(dx)) if dy < 0 else ((xa, ya), sgn(dx))
        err = ay >> 1
        for _ in range(ay + 1):
            fb[y, x] = 1
            err -= ax
            if err < 0: err += ay; x += d
            y += 1


def frame(A):
    """The picture drawn from axes A (after the turn), and the screen points."""
    Mx = [[A[i][j] >> 8 for j in range(3)] for i in range(3)]
    view = lambda v: [sum(Mx[i][j] * v[j] for j in range(3)) for i in range(3)]
    P = ptable()
    pts = []
    for v in VERTS:
        x, y, z = (c >> 8 for c in view(v))
        assert -32 <= min(x, y, z) and max(x, y, z) < 32, (x, y, z)
        pts.append((48 + P[z + 32][x + 32], 32 - P[z + 32][y + 32]))
    vis = [view(n)[2] - t < 0 for n, t in zip(NORMS, TH)]
    fb = np.zeros((64, 96), np.uint8)
    for va, vb, f1, f2 in EDGES:
        if vis[f1] or vis[f2]: line(fb, *pts[va], *pts[vb])
    return fb, pts


# ---------------------------------------------------------------- the NM-320 code

def misc():
    a = Asm(MISC)
    for name, ch in (("matgo", CHAIN), ("zgo", CHAINZ)):
        a.label(name)
        for acc in ACCS: a.ldm_fill(acc, acc + 7, 0)
        a.movrr(SAVL, SP_LO); a.movrr0(SAVH, SP_HI)
        a.ldw(7, ch); a.rtn()
    a.label("load")
    for r in XS: a.ldm(r, r + 7, ireg=1, bank1=False)
    a.rtn()
    a.label("exit")
    a.movrr0(SP_LO, SAVL); a.movrr(SP_HI, SAVH)
    a.rtn()
    a.assemble()
    return a


def emit_chains_init(a, lab):
    a.ldw(0, CHAIN - 1)
    for j in range(3):
        a.st_imm(0, lab["load"] >> 8); a.st_imm(0, lab["load"] & 0xFF)
        for ph, pl in PAGES:
            for v in (ph >> 8, 0, pl >> 8, 0): a.st_imm(0, v)
    a.st_imm(0, lab["exit"] >> 8); a.st_imm(0, lab["exit"] & 0xFF)
    a.ldw(0, CHAINZ - 1)
    for j in range(3):
        for v in (lab["load"] >> 8, lab["load"] & 0xFF, PAGES[2][0] >> 8, 0, PAGES[2][1] >> 8, 0):
            a.st_imm(0, v)
    a.st_imm(0, lab["exit"] >> 8); a.st_imm(0, lab["exit"] & 0xFF)


def emit_chain_bytes(a, T0=0x3D):
    def put(m, off_h, off_l):
        a.movrr0(T0, m); a.an0(T0, 0xF0); a.st_io(T0, 0, off_h)
        a.movrr0(T0, m); a.swp(T0); a.an0(T0, 0xF0); a.st_io(T0, 0, off_l)
    a.ldw(0, CHAIN)
    for j in range(3):
        for i in range(3):
            o = 14 * j + 2 + 4 * i
            put(M[3 * i + j], o + 1, o + 3)
    a.ldw(0, CHAINZ)
    for j in range(3):
        put(M[6 + j], 6 * j + 3, 6 * j + 5)


_n = itertools.count()


def emit_unpack(a, acc):
    for i in range(3):
        lab = f"u{next(_n)}"
        a.bit_i(acc + 2 * i + 1, 0x80); a.jmp(lab, cc="NZ")
        a.adm_i(acc + 2 * i + 2, acc + 2 * i + 3, 1)
        a.label(lab)


# line registers: bank 0 XA YA XB YB AX AY MASK0 T0 = $00-$07; bank 1 $68-$6F
XA, YA, XB, YB, AX, AY, MASK0, T0 = range(8)
DX, DY, ERR, CNT, V, S, T1, MASK1 = range(0x68, 0x70)


def emit_line(a):
    """Plot a line from (XA, YA) to (XB, YB) into the frame buffer (bank-0 inputs)."""
    a.label("line")
    a.movrr(DX, XB); a.subrr(DX, XA)
    a.movrr(DY, YB); a.subrr(DY, YA)
    a.movrr0(AX, DX); a.bit_i(DX, 0x80); a.jmp("lx", cc="NZ"); a.cmp(AX)
    a.label("lx")
    a.movrr0(AY, DY); a.bit_i(DY, 0x80); a.jmp("ly", cc="NZ"); a.cmp(AY)
    a.label("ly")
    a.movrr0(T0, DX); a.movrr(S, T0); a.movrr0(T0, DY); a.xorrr(S, T0)     # S: sign of dx * dy
    a.movrr(T1, AX); a.subrr(T1, AY); a.jmp("ymaj", cc="C")

    def from_b(sign_reg, tag):
        a.bit_i(sign_reg, 0x80); a.jmp(tag, cc="NZ")
        a.movrr(T1, XB); a.movrr0(XA, T1); a.movrr(T1, YB); a.movrr0(YA, T1)
        a.label(tag)

    def start(major):
        a.ldw(0, ROWHI); a.ld_ro(0x7A, YA)                  # I2 = the pixel's byte
        a.movrr(T1, XA); a.movrr0(0x3A, T1)
        a.ldw(0, ROWMASK)
        a.movrr(ERR, major); a.clc(); a.rod(ERR)
        a.movrr(CNT, major); a.sb(CNT, 0xFF)

    # x-major: step +x, one pixel per column
    from_b(DX, "xs")
    start(AX); a.ld_ro(MASK1, YA)
    a.bit_i(S, 0x80); a.jmp("xd", cc="NZ")
    plot = lambda: (a.ld_io(T0, 2, 0), a.orm0(T0, MASK1, 1), a.st_io(T0, 2, 0), a.adw(2, 1))
    a.label("xu")                                           # y goes up
    plot()
    a.subrr(ERR, AY); a.jmp("xu1", cc="C", neg=True); a.addrr(ERR, AX)
    a.biu(MASK1); a.jmp("xu1", cc="C", neg=True); a.ld(MASK1, 1); a.sb(0x7A, 1)
    a.label("xu1"); a.sb(CNT, 1); a.jmp("xu", cc="NZ"); a.rtn()
    a.label("xd")                                           # y goes down
    plot()
    a.subrr(ERR, AY); a.jmp("xd1", cc="C", neg=True); a.addrr(ERR, AX)
    a.clc(); a.rod(MASK1); a.jmp("xd1", cc="C", neg=True); a.rod(MASK1); a.sb(0x7A, 0xFF)
    a.label("xd1"); a.sb(CNT, 1); a.jmp("xd", cc="NZ"); a.rtn()

    # y-major: step +y, one pixel per row
    a.label("ymaj")
    from_b(DY, "ys")
    start(AY); a.ld_ro(MASK1, YA)
    a.bit_i(S, 0x80); a.jmp("yrP", cc="NZ"); a.jmp("ylP")
    for tag, step in (("yl", a.sbw), ("yr", a.adw)):
        a.label(tag)                                        # carry is clear here
        a.rod(MASK1); a.jmp(tag + "P", cc="C", neg=True); a.rod(MASK1); a.sb(0x7A, 0xFF)
        a.label(tag + "P")
        a.ld_io(T0, 2, 0); a.orm0(T0, MASK1, 1); a.st_io(T0, 2, 0)
        a.subrr(ERR, AX); a.jmp(tag + "1", cc="C", neg=True); a.addrr(ERR, AY); step(2, 1)
        a.label(tag + "1"); a.sb(CNT, 1); a.jmp(tag, cc="NZ"); a.rtn()


def batches(vecs):
    out = []
    for k in range(0, len(vecs), 4):
        b = list(vecs[k:k + 4]) + [(0, 0, 0)] * (4 - len(vecs[k:k + 4]))
        out.append(b"".join(expanded([v[j] for v in b]) for j in range(3)))
    return out


def build_code(start, loop=True):
    lab = misc().labels
    vb, nb = batches(VERTS), batches(NORMS)
    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    for k in range(8): a.ld(0x70 + k, 0)
    for b in range(8):
        a.ldw(2, FB + 256 * b - 1); a.ld(0x47, 12)
        a.label(f"clr{b}"); a.stm(0x70, 0x73, ireg=2); a.stm(0x74, 0x77, ireg=2)
        a.sb(0x47, 1); a.jmp(f"clr{b}", cc="NZ")
    emit_chains_init(a, lab)
    a.ldw(2, ORI - 1)                                       # the starting axes
    for i in range(3):
        for j in range(3):
            for v in (start[i][j] & 0xFF, (start[i][j] >> 8) & 0xFF): a.st_imm(2, v)
        a.st_imm(2, 0); a.st_imm(2, 0)

    a.label("A")
    a.ldw(1, ORI)
    for i in range(3): a.ldm(8 * i, 8 * i + 7, ireg=1, bank1=False)
    for p, q in ((0, 1), (1, 2)):
        for src, dst, op in ((q, p, a.subm0), (p, q, a.addm0)):
            for j in range(3):
                t, r = 0x68 + 2 * j, 8 * src + 2 * j
                a.movrr(t, r); a.movrr(t + 1, r + 1)
                a.xr(t + 1, 0x80); a.didm(t + 1, t); a.sb(t + 1, 8)        # (b + $8000) >> 4 - $800
                op(8 * dst + 2 * j, t, 2)
    a.ldw(2, ORI - 1)
    for i in range(3): a.stm(8 * i, 8 * i + 3, ireg=2, bank1=False); a.stm(8 * i + 4, 8 * i + 7, ireg=2, bank1=False)
    for i in range(3):
        for j in range(3): a.movrr(M[3 * i + j], 8 * i + 2 * j + 1)
    emit_chain_bytes(a)

    # vertices: transform four at a time, project
    a.label("verts")
    for k, _ in enumerate(vb):
        a.ldw(1, DATA + 168 * k); a.cal(lab["matgo"])
        for acc in ACCS: emit_unpack(a, acc)
        for i in range(min(4, len(VERTS) - 4 * k)):
            v = 4 * k + i
            hx, hy, hz = (acc + 2 * i + 1 for acc in ACCS)
            a.sb(hz, 0xE0); a.movrr0(0x10, hz)                             # z + 32
            a.ldw(0, ZH); a.ld_ro(0x79, 0x10); a.ldw(0, ZL); a.ld_ro(0x6E, 0x10); a.movrr0(0x39, 0x6E)
            a.sb(hx, 0xE0); a.movrr0(0x11, hx); a.ld_ro(0x6C, 0x11, ireg=1); a.sb(0x6C, 0xD0)   # 48 + P
            a.sb(hy, 0xE0); a.movrr0(0x12, hy); a.ld_ro(0x6D, 0x12, ireg=1); a.cmp(0x6D); a.sb(0x6D, 0xE0)
            a.movrr0(0x13, 0x6C); a.movrr0(0x14, 0x6D)
            a.ldw(2, SXY + 2 * v); a.st_io(0x13, 2, 0); a.st_io(0x14, 2, 1)
    # faces: the depth row only
    a.label("faces")
    for k, _ in enumerate(nb):
        a.ldw(1, DATA + 168 * (len(vb) + k)); a.cal(lab["zgo"])
        emit_unpack(a, ACCS[2])
        for i in range(min(4, len(NORMS) - 4 * k)):
            f = 4 * k + i
            lo = ACCS[2] + 2 * i
            a.ld0(0x10 + 2 * i, TH[f] & 0xFF); a.ld0(0x11 + 2 * i, (TH[f] >> 8) & 0xFF)
            a.subm(lo, 0x10 + 2 * i, 2)
            a.ldw(2, VIS + f); a.st_imm(2, 0, "w")
            a.bit_i(lo + 1, 0x80); a.jmp(f"nv{f}", cc="NZ"); a.st_imm(2, 0xFF, "w")
            a.label(f"nv{f}")
    # edges
    a.label("edges")
    a.ldw(1, VIS); a.ldm(0x50, 0x57, ireg=1)
    if len(FACES) > 8: a.ldm(0x60, 0x60 + len(FACES) - 9, ireg=1)
    flag = lambda f: 0x50 + f if f < 8 else 0x60 + f - 8
    for e, (va, vb_, f1, f2) in enumerate(EDGES):
        a.an(flag(f1), 0xFF); a.jmp(f"dr{e}", cc="NZ")
        a.an(flag(f2), 0xFF); a.jmp(f"sk{e}", cc="NZ", neg=True)
        a.label(f"dr{e}")
        a.ldw(1, SXY + 2 * va); a.ldm(XA, YA, ireg=1, bank1=False)
        a.ldw(1, SXY + 2 * vb_); a.ldm(XB, YB, ireg=1, bank1=False)
        a.cal("line")
        a.label(f"sk{e}")
    # to the LCD, a nibble swap per byte, clearing behind
    a.label("lcd")
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        for b in range(4 * half, 4 * half + 4):
            a.ldw(0, FB + 256 * b); a.ldw(2, FB + 256 * b - 1); a.ld(0x47, 12)
            a.label(f"f{b}")
            a.ldm(0x48, 0x4F, ireg=0)
            for r in range(0x48, 0x50): a.swp(r)
            a.stlem(0x48, 0x4F, DAT); a.stm(0x70, 0x73, ireg=2); a.stm(0x74, 0x77, ireg=2)
            a.sb(0x47, 1); a.jmp(f"f{b}", cc="NZ")
    a.label("B")
    a.jmp("A" if loop else "B")
    emit_line(a)
    return a, vb + nb


def build(start, loop=True, name="rom-ship"):
    a, data = build_code(start, loop)
    code = a.assemble()
    assert CODE + len(code) <= 0x9FD0, len(code)
    P = ptable()
    pt = bytes(v & 0xFF for row in P for v in row)
    zt = bytes((PT + 64 * z) >> 8 for z in range(64)) + bytes(64) + bytes((PT + 64 * z) & 0xFF for z in range(64))
    rows = bytes((FB >> 8) + (y >> 3) for y in range(64)) + bytes([0] * 64) + bytes(0x80 >> (y & 7) for y in range(64))
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    XR.wipe(rom1)
    XR.place(rom1, [(MISC, misc().assemble())] + mat.pages() +
             [(CODE, code), (PT, pt), (ZH, zt), (ROWHI, rows), (DATA, b"".join(data))])
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst, a.labels, len(code)


def shoot(dst, labels):
    from PIL import Image
    shot = os.path.join(ROOT, "out", "ship.pgm")
    sc = os.path.join(ROOT, "out", "ship.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait 3000\nscale 1\nshot {shot}\n")
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}")
    err = subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True,
                         text=True, env=env).stderr
    cyc = next((int(l.split()[1]) for l in err.splitlines() if l.startswith("BENCH ")), None)
    return cyc, (np.array(Image.open(shot)) < 128).astype(np.uint8)


def record_gif(path, seconds=12, ms=100):
    from PIL import Image
    dst, labels, _ = build(start_axes(), name="rom-ship-gif")
    rec = os.path.join(ROOT, "out", "ship-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    sc = os.path.join(ROOT, "out", "ship-rec.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nscale 3\nwait 300\nrecord {rec} {ms}\nwait {seconds * 1000}\nrecord off\n")
    subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True,
                   env=dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}"))
    fr = [Image.open(os.path.join(rec, f)).convert("L") for f in sorted(os.listdir(rec))]
    fr[0].save(path, save_all=True, append_images=fr[1:], duration=ms, loop=0)
    return len(fr)


if __name__ == "__main__":
    print(f"ship: {len(VERTS)} vertices, {len(FACES)} faces, {len(EDGES)} edges")
    A = start_axes()
    states = []
    for k in range(400):
        A = turn(A); states.append(A)
        frame(A)                                    # asserts the view stays inside the table
    worst = 0
    for k in (0, 7, 40, 111, 250, 399):
        s = states[k - 1] if k else start_axes()
        dst, labels, ncode = build(s, loop=False, name="rom-ship-test")
        cyc, img = shoot(dst, labels)
        want, _ = frame(states[k])
        diff = int((img[:64, :96] != want).sum())
        worst = max(worst, cyc)
        print(f"frame {k:3d}: {cyc:,} cycles ({910000 / cyc:.1f} fps), pixels unlike the model: {diff}")
    print(f"code {ncode} bytes")
    dst, _, _ = build(start_axes())
    print(f"looping ROM: {os.path.relpath(dst, ROOT)}")
    if sys.argv[1:] == ["gif"]:
        print("gif frames:", record_gif(os.path.join(HERE, "ship.gif")))
