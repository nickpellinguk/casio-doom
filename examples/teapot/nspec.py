#!/usr/bin/env python3
"""Integer spec of the native teapot front end: every step is the arithmetic nfront.py's NM-320
code does, so the native frame must match this one bit for bit.

Per frame, from three angle bytes (yaw, elevation, roll):
- matrix: right, up, toward-viewer as signed bytes (scale 127), from a sine table and 8x8 products;
- six tables T[c][a][u] (screen x / y, model axis a, quantised coordinate u): 8.8 pixels, so a
  vertex's screen position is three lookups and two adds per coordinate;
- facing per normal cell: n15 . v > 0 (n15 = the cell's normal x 15, rounded);
- part order: reference points' depth, far first; each part's screen box is its reference point's
  position +- a radius, clipped;
- per grid: vertices transformed into RAM, quad codes (facing ? 1 | black << 1 : 0), then every
  grid edge once: toggles = code xor code of its two quads, bit 1 to the image, bit 0 to the mask;
- per segment: rows and x at the first row's centre, slope from base-2 logs (doom's LOG / EXP).
"""
import math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(ROOT, "doom"), os.path.join(ROOT, "tools"), os.path.join(ROOT, "frak")]
import edgeflag as E
import zfix as Z

W, H = E.W, E.H
DELTA = (3.1/127, 1.95/127, 2.05/127)          # model units per quantisation step, per axis
K = [round(d/E.U.UNIT/127*65536) for d in DELTA]  # 8.16 pixels per step, per unit of matrix (127)
OFF = (round(W/2*65536), round(H/2*65536))      # screen centre, 8.16
SIN = [round(127*math.sin(2*math.pi*a/256)) for a in range(256)]
N15 = [tuple(round(15*c) for c in n) for n in E.OCTN]
s8 = lambda v: (v & 0xFF) - 256*((v >> 7) & 1)
s16 = lambda v: (v & 0xFFFF) - 65536*((v >> 15) & 1)
MULS = lambda a, b: (a*b) >> 7


# ---------------------------------------------------------------- model, quantised

_grid = E.Part.grid


def _rec(self, pts, colour, inside, wrap):
    n0, q0 = len(self.V), len(self.Q)
    _grid(self, pts, colour, inside, wrap)
    assert wrap and len(self.Q) - q0 == (len(pts) - 1)*len(pts[0]), "every grid quad is kept"
    self.__dict__.setdefault("grids", []).append((n0, len(pts), len(pts[0]), q0))


E.Part.grid = _rec


def quant(p):
    u = [round((p[a] - E.C0[a])/DELTA[a]) + 128 for a in range(3)]
    assert all(0 <= v <= 255 for v in u), (p, u)
    return u


def model():
    """[(name, ref u, radius px, [(R, N, verts u, quads (cell, code))])] in model order."""
    out = []
    for p in E.model():
        rad = math.ceil(max(np.linalg.norm(p.V - p.ref, axis=1))/E.U.UNIT) + 2
        gs = []
        for n0, R, N, q0 in p.grids:
            vs = [quant(p.V[n0 + k]) for k in range(R*N)]
            qs = [(cell, 1 | (0 if col else 2)) for q, col, cell in p.Q[q0:q0 + (R - 1)*N]]
            assert (R + 1)*N <= 256
            gs.append((R, N, vs, qs))
        out.append((p.name, quant(p.ref), rad, gs))
    return out


def angles(view):
    return [round(d*256/360) & 255 for d in view]


# ---------------------------------------------------------------- per frame

def matrix(ang):
    yaw, el, ro = ang
    sy, cy, se, ce, sr, cr = (SIN[a & 255] for a in (yaw, yaw + 64, el, el + 64, ro, ro + 64))
    t1, t2 = MULS(se, sy), MULS(se, cy)
    v = [MULS(sy, ce), se, MULS(cy, ce)]
    r = [MULS(cy, cr) - MULS(t1, sr), MULS(ce, sr), -MULS(sy, cr) - MULS(t2, sr)]
    u = [-MULS(t1, cr) - MULS(cy, sr), MULS(ce, cr), -MULS(t2, cr) + MULS(sy, sr)]
    for x in r + u + v: assert -127 <= x <= 127
    return r, u, v


def tables(r, u):
    T = {}
    for c, M in ((0, r), (1, [-x for x in u])):
        for a in range(3):
            m = M[a]*K[a]
            off = OFF[c] if a == c else 0
            T[c, a] = [((off + (q - 128)*m) >> 8) & 0xFFFF for q in range(256)]
    return T


def xform(T, u):
    return tuple(sum(T[c, a][u[a]] for a in range(3)) & 0xFFFF for c in (0, 1))


def facing(v):
    return [sum(n[a]*v[a] for a in range(3)) > 0 for n in N15]


def order(parts, v):
    d = [sum((p[1][a] - 128)*v[a] for a in range(3)) for p in parts]
    return sorted(range(len(parts)), key=lambda k: (d[k], k))


def box(T, ref, rad):
    """Group header (b0, nb, c0, nch), or None when the part is off screen. The native code works
    on the high bytes biased by 96, so the reference point must stay within -96 + rad .. 159 - rad."""
    X, Y = xform(T, ref)
    px, py = s16(X) >> 8, s16(Y) >> 8
    assert -96 + rad <= min(px, py) and max(px, py) <= 159 - rad
    c0, c1, r0, r1 = px - rad, px + rad, py - rad, py + rad
    if c1 < 0 or r1 < 0 or c0 > 94 or r0 > H - 1: return None
    c0, c1, r0, r1 = max(0, c0), min(94, c1), max(0, r0), min(H - 1, r1)
    b0 = r0 >> 3
    return b0, (r1 >> 3) - b0 + 1, c0, (c1 - c0 + 8) >> 3


def segment(P0, P1):
    """Bresenham, exact: (first row, [column per row]), rows clipped to the screen.
    The toggled column at row j is floor(x + 1/2) at the row's centre, with the start position's
    sub-pixel parts cut to 1/16: e counts the error in units of 1/(256 dy) pixel against D = 256 dy;
    each row adds A = 256 |dx| and steps a column while e >= D (mirrored when dx < 0)."""
    (X0, Y0), (X1, Y1) = P0, P1
    Y0, Y1 = s16(Y0), s16(Y1)
    if Y1 < Y0: (X0, Y0), (X1, Y1) = (X1, Y1), (X0, Y0)
    j0, j1 = (Y0 + 127) >> 8, (Y1 + 127) >> 8
    j0c, j1 = max(j0, 0), min(j1, 63)
    n = j1 - j0c
    if n <= 0: return None
    dx, dy = s16(X1 - X0), Y1 - Y0
    adx, st = abs(dx), (1 if dx >= 0 else -1)
    D, A = 256*dy, 256*adx
    Xb = (X0 + 128) & 0xFFFF
    col, e = Xb >> 8, (Xb & 0xF0)*dy
    if dx < 0: e = D - 1 - e
    e += ((128 - Y0) & 0xF0)*adx
    cols = []
    for k in range(j0c - j0 + n):
        while e >= D: e -= D; col += st
        if k >= j0c - j0: cols.append(col)
        e += A
    assert all(0 <= c <= 94 for c in cols), "teapot off screen"
    return (j0c, cols)


def expected(plan):
    """native.expected() for column-list segments: the RAM the native frame must leave."""
    F, G, M = 0x40, 0x44, 0x48
    BIT = [8 >> r if r < 4 else 0x80 >> (r - 4) for r in range(8)]
    ram = np.zeros(0x2000, np.uint8)
    adr = lambda page, b, col: (page - 0x40 + (b >> 1))*256 + (b & 1)*128 + 1 + col
    def walk(page, segs):
        for row0, cols in segs:
            for k, c in enumerate(cols):
                r = row0 + k; ram[adr(page, r >> 3, c)] ^= BIT[r & 7]
    def chunk(b0, nb, c0, nch): return [adr(F, b, c0) + i for b in range(b0, b0 + nb) for i in range(8*nch)]
    def fill(page, b0, nb, c0, nch, seed):
        for b in range(b0, b0 + nb):
            acc = seed
            for i in range(8*nch):
                a = adr(page, b, c0) + i; acc ^= ram[a]; ram[a] = acc
    for k, b0, nb, c0, nch, img, msk in plan:
        if not k:
            walk(F, img); fill(F, b0, nb, c0, nch, 0); continue
        for a in chunk(b0, nb, c0, nch): ram[a + (G - F)*256] = 0; ram[a + (M - F)*256] = 0
        walk(G, img); walk(M, msk)
        fill(G, b0, nb, c0, nch, 0); fill(M, b0, nb, c0, nch, 0xFF)
        for a in chunk(b0, nb, c0, nch):
            ram[a] = ram[a] & ram[a + (M - F)*256] | ram[a + (G - F)*256]
    return ram


def frame(parts, view):
    """The plan native.expected() replays: [(kind, b0, nb, c0, nch, image segments, mask segments)]."""
    r, u, v = matrix(angles(view))
    T, face = tables(r, u), facing(v)
    plan = []
    for pos, k in enumerate(order(parts, v)):
        name, ref, rad, gs = parts[k]
        bx = box(T, ref, rad)
        if bx is None: continue
        img, msk = [], []
        for R, N, vs, qs in gs:
            P = [xform(T, q) for q in vs]
            QC = [0]*N + [code if face[cell] else 0 for cell, code in qs] + [0]*N
            for i in range(R):
                for j in range(N):
                    idx = i*N + j
                    es = [(idx, i*N + (j + 1) % N, QC[idx] ^ QC[idx + N])]
                    if i < R - 1: es.append((idx, idx + N, QC[(i + 1)*N + (j - 1) % N] ^ QC[idx + N]))
                    for a, b, t in es:
                        if not t: continue
                        s = segment(P[a], P[b])
                        if s is None: continue
                        if t & 2: img.append(s)
                        if t & 1 and pos: msk.append(s)
        plan.append((1 if pos else 0, *bx, img, msk))
    return plan


if __name__ == "__main__":
    from PIL import Image
    import native as NB
    parts = model(); FP = E.model()
    print("grids:", [(n, [(R, N) for R, N, *_ in gs]) for n, _, _, gs in parts])
    shots = []
    for view in E.VIEWS:
        plan = frame(parts, view)
        img = NB.to_image(expected(plan))[:H, :W]
        NB.ENTRY.update({k: 0x8000 for k in range(8)})
        ref = NB.to_image(NB.expected(NB.frame(FP, E.camera(*view))[1]))[:H, :W]
        print(view, "pixels unlike the float front end:", int((img != ref).sum()),
              " segments:", sum(len(p[5]) + len(p[6]) for p in plan))
        shots.append(np.hstack([img, np.full((H, 2), 128, np.uint8), ref]))
    sheet = np.vstack([np.vstack([s, np.full((2, s.shape[1]), 128, np.uint8)]) for s in shots])
    Image.fromarray(sheet).resize((sheet.shape[1]*3, sheet.shape[0]*3), Image.NEAREST).save(
        os.path.join(HERE, "nspec-views.png"))
