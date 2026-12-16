#!/usr/bin/env python3
"""Cheap 1-bit (half-pixel) edges for the rid demo, modelled.

Each vertex is rounded once to half pixels. The slope is the half-pixel deltas (one byte each, no
normalising), so the fast whole-pixel walker runs unchanged; only its start differs: the first row
is chosen by rounding y, and the accumulator preset adds +/- dy for x's half and +/- dx for y's half.

    python3 examples/rid/half.py      writes rid-half.gif: today | 1-bit half-pixel | exact
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import native as N
import solids as S
import subpix as P

h = lambda v: (v + 0x40) >> 7                      # 8.8 -> nearest half pixel


def edge(buf, A, B):
    if B[1] < A[1]: A, B = B, A
    ax, ay, bx, by = h(A[0]), h(A[1]), h(B[0]), h(B[1])
    r0, r1 = (ay + 1) >> 1, (by + 1) >> 1           # rows whose centres (2r+1)/2 lie in [ay, by)
    if r1 <= r0: return
    dx, dy = bx - ax, max(by - ay, 1)
    sx = 1 if dx >= 0 else -1; dx = abs(dx)
    # in half units: x at first row centre = ax + (2r0+1-ay)*dx/dy, sample its pixel by rounding
    D = 2 * r0 + 1 - ay                             # 1 or 2 half-units (the y preset: +dx or +2dx)
    E = (ax + 1) * dy + sx * D * dx                 # 2*dy*(x + 1/2) in half units -> 2*dy per pixel
    x, E = divmod(E, 2 * dy)
    lo, hi = sorted((A[0] >> 8, (B[0] >> 8) + 1))
    for r in range(r0, r1):
        S.toggle(buf, r, min(max(x, lo), hi)); E += 2 * sx * dx
        while E >= 2 * dy: E -= 2 * dy; x += 1
        while E < 0: E += 2 * dy; x -= 1


def line(fb, A, B):
    ax, ay = abs((B[0] >> 8) - (A[0] >> 8)), abs((B[1] >> 8) - (A[1] >> 8))
    M = 0 if ax >= ay else 1; m = 1 - M
    if B[M] < A[M]: A, B = B, A
    a0, am, b0, bm = h(A[M]), h(A[m]), h(B[M]), h(B[m])
    dM, dm = max(b0 - a0, 1), bm - am
    p0 = A[M] >> 8
    D = 2 * p0 + 1 - a0                             # half-units to the first major centre
    E = (am + 1) * dM + D * dm
    v, E = divmod(E, 2 * dM)
    mlo, mhi = sorted((A[m] >> 8, B[m] >> 8))
    for p in range(p0, (B[M] >> 8) + 1):
        vv = min(max(v, mlo), mhi)
        if M == 0: fb[vv, p] = 1
        else: fb[p, vv] = 1
        E += 2 * dm
        while E >= 2 * dM: E -= 2 * dM; v += 1
        while E < 0: E += 2 * dM; v -= 1


def model(view, ang, mir, mode):
    if mode != "half": return P.model(view, ang, mir, mode)
    raw, ab, unit, Nn, black, edges, bfaces, fedges = N.SOL
    comps, bits, lines = N.VIEWS_D[view]
    vn = N.verts(view, ang, mir)
    buf = [[0] * 98 for _ in range(8)]
    over = np.zeros((66, 99), np.uint8)
    for j, f in enumerate(bfaces):
        if bits[j >> 3] >> (j & 7) & 1:
            for va, vb in fedges[f]: edge(buf, vn[va], vn[vb])
    for i in lines:
        va, vb, w, k = edges[i]; line(over, vn[va], vn[vb])
    img = np.zeros((64, 96), np.uint8)
    for band in range(8):
        acc = 0
        for col in range(96):
            acc ^= buf[band][col]
            for r in range(8):
                if acc & S.BIT[r]: img[band * 8 + r, col] = 1
    return img | over[:64, :96]


if __name__ == "__main__":
    from PIL import Image
    modes = (None, "half", 8)
    errs = {m: 0 for m in modes}; frames = []
    for k in range(N.NF):
        imgs = [model(*N.PLAN_D[k], m) for m in modes]
        for m, im in zip(modes, imgs): errs[m] += int((im != imgs[-1]).sum())
        row = np.concatenate([np.pad(1 - im, ((2, 2), (2, 2)), constant_values=1) for im in imgs], 1)
        frames.append(Image.fromarray((row * 200 + 30).astype(np.uint8)).resize((row.shape[1] * 3, row.shape[0] * 3), Image.NEAREST))
    frames[0].save(os.path.join(HERE, "rid-half.gif"), save_all=True, append_images=frames[1:], duration=190, loop=0)
    for m in modes: print(m, "pixels off exact per frame:", round(errs[m] / N.NF, 1))
