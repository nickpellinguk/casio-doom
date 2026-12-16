#!/usr/bin/env python3
"""Sub-pixel edges for the rid demo, modelled (no native code yet).

The idea (Nick's): the walkers take their slope from whole-pixel ends, so an edge's gradient jumps as
its ends cross pixel boundaries. Instead take the 8.8 deltas, shift both until the larger one sets
bit 7 (a byte each: the true slope to better than 1%), and run the same byte Bresenham with those;
then use the top F of the minor axis's lost fraction bits to preset the accumulator, so the
line is phased to where the edge really starts. Rows (the major axis) stay whole-pixel, so faces
still meet exactly.

    python3 examples/rid/subpix.py      writes rid-subpix.gif: today | F = 1 | F = 2
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import native as N
import solids as S


def norm(a, b):
    """|a|, |b| (8.8) shifted together until the larger sets bit 7."""
    a, b = abs(a), abs(b); m = max(a, b)
    if m == 0: return 0, 0
    while m >= 256: a >>= 1; b >>= 1; m >>= 1
    while m < 128: a <<= 1; b <<= 1; m <<= 1
    return a, b


def preset(frac, thr, sgn, F):
    """The accumulator's start: the minor axis's fraction (8 bits) cut to F bits, times thr."""
    e = (frac >> (8 - F)) * thr >> F
    return e if sgn > 0 else thr - 1 - e


def edge(buf, A, B, F):
    """A black face's boundary, one toggle per row (whole-pixel rows, the slope from 8.8)."""
    if B[1] >> 8 < A[1] >> 8: A, B = B, A
    rt, n = A[1] >> 8, (B[1] >> 8) - (A[1] >> 8)
    if n == 0: return
    dxn, dyn = norm(B[0] - A[0], B[1] - A[1])
    sx = 1 if B[0] >= A[0] else -1
    x = A[0] >> 8
    if F is None:                                   # today: whole-pixel Bresenham
        adx, err = abs((B[0] >> 8) - x), 0
        for r in range(rt, rt + n):
            S.toggle(buf, r, x); err += adx
            while err >= n: err -= n; x += sx
        return
    dyn = max(dyn, 1)                               # (a near-level edge crossing one row)
    lo, hi = sorted((A[0] >> 8, B[0] >> 8))
    err = preset(A[0] & 0xFF, dyn, sx, F)
    for r in range(rt, rt + n):
        S.toggle(buf, r, min(max(x, lo), hi)); err += dxn
        while err >= dyn and lo <= x <= hi: err -= dyn; x += sx


def line(fb, A, B, F):
    """An outline line: one pixel per step of the major axis (whole pixels), the minor from 8.8."""
    if F is None:
        return N.line(fb, A[0] >> 8, A[1] >> 8, B[0] >> 8, B[1] >> 8)
    ax, ay = abs((B[0] >> 8) - (A[0] >> 8)), abs((B[1] >> 8) - (A[1] >> 8))
    M = 0 if ax >= ay else 1                        # the major axis
    m = 1 - M
    if B[M] >> 8 < A[M] >> 8: A, B = B, A
    dMn, dmn = norm(B[M] - A[M], B[m] - A[m])
    sm = 1 if B[m] >= A[m] else -1
    p, q = A[M] >> 8, A[m] >> 8
    mlo, mhi = sorted((A[m] >> 8, B[m] >> 8))
    err = preset(A[m] & 0xFF, max(dMn, 1), sm, F)
    for _ in range((B[M] >> 8) - p + 1):
        qq = min(max(q, mlo), mhi)
        if M == 0: fb[qq, p] = 1
        else: fb[p, qq] = 1
        err += dmn; p += 1
        while dMn and err >= dMn and mlo <= q <= mhi: err -= dMn; q += sm


def model(view, ang, mir, F):
    raw, ab, unit, Nn, black, edges, bfaces, fedges = N.SOL
    comps, bits, lines = N.VIEWS_D[view]
    vn = N.verts(view, ang, mir)
    buf = [[0] * 98 for _ in range(8)]
    over = np.zeros((66, 99), np.uint8)
    for j, f in enumerate(bfaces):
        if bits[j >> 3] >> (j & 7) & 1:
            for va, vb in fedges[f]: edge(buf, vn[va], vn[vb], F)
    for i in lines:
        va, vb, w, k = edges[i]; line(over, vn[va], vn[vb], F)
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
    assert all((model(*N.PLAN_D[k], None) == N.model(*N.PLAN_D[k])).all() for k in (0, 90, 151))
    Fs = (None, 1, 2)
    frames = []
    for k in range(N.NF):
        row = np.concatenate([np.pad(1 - model(*N.PLAN_D[k], F), ((2, 2), (2, 2)), constant_values=1) for F in Fs], 1)
        im = Image.fromarray((row * 200 + 30).astype(np.uint8)).resize((row.shape[1] * 3, row.shape[0] * 3), Image.NEAREST)
        frames.append(im)
    frames[0].save(os.path.join(HERE, "rid-subpix.gif"), save_all=True, append_images=frames[1:], duration=190, loop=0)
    print("rid-subpix.gif:", len(frames), "frames")
