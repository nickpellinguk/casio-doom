#!/usr/bin/env python3
"""Rhombicosidodecahedron: prerotated tumble plus a live Minsky roll. Picture model.

62 faces (12 pentagons, 20 triangles, 30 squares), 60 vertices. Around every vertex the faces
go triangle, square, pentagon, square, so the faces alternate: black triangles and pentagons,
white squares, and the solids demo's drawing works unchanged (edge flags, xor fill, white rims).

Split of the work:
  ROM, per stored position (NPOS of them around a tumble loop): every vertex's 2D position
      (x, y as signed bytes, pixel units, before the roll) and the visible faces (62 bits).
      The roll about the view axis cannot change visibility, so the bits hold for any roll.
  Live, per frame: the 2D roll basis (c, s) turns by one Minsky step (no trig, no drift
      into a spiral), each vertex goes through the 2x2 matrix [c -s; s c], then edges are drawn.
The roll period and the tumble loop differ, so the two motions keep drifting against each other.

    python3 examples/rid/rid.py        writes rid-model.gif and rid-sheet.png
"""
import math, os, sys
from itertools import permutations, product
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, "solids"))
import solids as S

PHI = (1 + 5 ** .5) / 2
R = 29.0                                   # circumradius in pixels
NPOS = 64                                  # stored tumble positions
MINSKY = 1 / 32                            # roll step, radians-ish per frame
NFRAMES = 192
BLACKMIN = 0.0                             # a black face this nearly edge-on counts as hidden


def even_perms(t):
    return [(t[0], t[1], t[2]), (t[1], t[2], t[0]), (t[2], t[0], t[1])]


def signed(t):
    out = set()
    for s in product((1, -1), repeat=3):
        out.add(tuple(a * b for a, b in zip(s, t)))
    return out


def model():
    V = set()
    for t in [(1, 1, PHI ** 3), (PHI ** 2, PHI, 2 * PHI), (2 + PHI, 0, PHI ** 2)]:
        for e in even_perms(t):
            V |= {tuple(round(c, 9) for c in v) for v in signed(e)}
    V = np.array(sorted(V))
    assert len(V) == 60
    normals = set()
    for t in [(0, PHI, 1), (1, 1, 1), (0, 1 / PHI, PHI), (1, 0, 0), (.5, PHI / 2, PHI * PHI / 2)]:
        for e in even_perms(t):
            normals |= {tuple(round(c, 9) for c in v) for v in signed(e)}
    N = np.array(sorted(normals)); N /= np.linalg.norm(N, axis=1, keepdims=True)
    assert len(N) == 62
    faces = []
    for n in N:
        d = V @ n; faces.append(set(np.where(d > d.max() - 1e-6)[0]))
    sizes = [len(f) for f in faces]
    black = [s != 4 for s in sizes]                     # triangles and pentagons black, squares white
    edges = []
    for f in range(62):
        for g in range(f + 1, 62):
            sh = faces[f] & faces[g]
            if len(sh) == 2:
                assert black[f] != black[g]
                va, vb = sorted(sh)
                w, k = (f, g) if not black[f] else (g, f)
                edges.append((va, vb, w, k))
    assert len(edges) == 120
    V = V * (R / np.linalg.norm(V[0]))
    return V, N, black, edges


def rot(yaw, tilt):
    cy, sy, ct, st = math.cos(yaw), math.sin(yaw), math.cos(tilt), math.sin(tilt)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])
    return Rx @ Ry


def positions():
    """The stored tumble: yaw a full turn, tilt one full wobble, per NPOS positions; looped."""
    V, N, black, edges = model()
    out = []
    for k in range(NPOS):
        a = 2 * math.pi * k / NPOS
        M = rot(a, 0.55 * math.sin(a) + 0.35)
        P = V @ M.T
        xy = np.round(P[:, :2]).astype(int)              # signed bytes in ROM
        z = (N @ M.T)[:, 2]
        vis = [zz > (BLACKMIN if b else 0.0) for zz, b in zip(z, black)]   # edge-on black: hidden
        out.append((xy, vis))
    return out, black, edges


def frame(pos, cs, edges):
    """Draw one frame with the solids demo's edge and rim routines. cs: roll basis (c, s)."""
    xy, vis = pos
    c, s = cs
    x = xy[:, 0] * c - xy[:, 1] * s
    y = xy[:, 0] * s + xy[:, 1] * c
    vn = [(int(round((48 + px) * 256)) + 127, int(round((32 - py) * 256))) for px, py in zip(x, y)]
    buf = [[0] * 98 for _ in range(8)]
    over = np.zeros((64, 97), np.uint8)               # rims OR-ed on top, so meeting rims can't cancel
    for va, vb, w, k in edges:
        if vis[k]: S.edge(buf, vn[va], vn[vb])
        if vis[k] != vis[w]: line(over, vn[va], vn[vb])         # the silhouette, whatever the colours
    img = np.zeros((64, 96), np.uint8)
    for band in range(8):
        acc = 0
        for col in range(96):
            acc ^= buf[band][col]
            for r in range(8):
                if acc & S.BIT[r]: img[band * 8 + r, col] = 1
    return img | over[:, :96]


def line(over, A, B):
    """Bresenham line between two 8.8 points, pixels set."""
    x0, y0, x1, y1 = A[0] >> 8, A[1] >> 8, B[0] >> 8, B[1] >> 8
    dx, dy = abs(x1 - x0), -abs(y1 - y0)
    sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
    err = dx + dy
    while True:
        if 0 <= y0 < 64 and 0 <= x0 < 97: over[y0, x0] = 1
        if x0 == x1 and y0 == y1: return
        e2 = 2 * err
        if e2 >= dy: err += dy; x0 += sx
        if e2 <= dx: err += dx; y0 += sy


def frames(n=NFRAMES):
    pos, black, edges = positions()
    c, s = 1.0, 0.0
    out = []
    for f in range(n):
        out.append(frame(pos[f % NPOS], (c, s), edges))
        c -= MINSKY * s                                 # Minsky: the new c feeds the new s
        s += MINSKY * c
    return out


if __name__ == "__main__":
    from PIL import Image
    fr = frames()
    im = [Image.fromarray(((1 - f) * 255).astype(np.uint8)).resize((384, 256), Image.NEAREST) for f in fr]
    im[0].save(os.path.join(HERE, "rid-model.gif"), save_all=True, append_images=im[1:], duration=80, loop=0)
    sheet = np.ones((6 * 68, 8 * 100), np.uint8) * 128
    for i in range(48):
        r, c = divmod(i, 8)
        sheet[r * 68 + 2: r * 68 + 66, c * 100 + 2: c * 100 + 98] = (1 - fr[i * 4]) * 255
    Image.fromarray(sheet).resize((1600, 816), Image.NEAREST).save(os.path.join(HERE, "rid-sheet.png"))
