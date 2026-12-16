#!/usr/bin/env python3
"""Sub-pixel edges for the rid demo, modelled (no native code yet).

The idea (Nick's): the walkers take their slope from whole-pixel ends, so an edge's gradient jumps as
its ends cross pixel boundaries. Instead take the 8.8 deltas, shift both until the larger one sets
bit 7 (a byte each: the true slope to better than 1%), and run the same byte Bresenham with those;
then preset the accumulator from both ends' fractions (F bits each): the start x, plus the y
distance to the first row centre times the slope, so each row is sampled where the edge really is
at that row's centre. Rows are chosen per vertex (by rounding), so faces still meet exactly.

    python3 examples/rid/subpix.py      writes rid-subpix.gif: today | F = 1 | F = 2 | F = 3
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


def edge(buf, A, B, F):
    """A black face's boundary: one toggle per row whose centre (r + 1/2) the edge crosses, at the
    column whose centre the edge has passed (round, not floor). Slope: the normalised bytes.
    Start: the accumulator preset from both fractions (F bits each): x's, and y's distance to the
    first row centre times the slope."""
    if B[1] < A[1]: A, B = B, A
    if F is None:                                   # today: whole-pixel Bresenham
        if B[1] >> 8 == A[1] >> 8: return
        rt, n = A[1] >> 8, (B[1] >> 8) - (A[1] >> 8)
        x = A[0] >> 8; adx, err = abs((B[0] >> 8) - x), 0
        sx = 1 if B[0] >= A[0] else -1
        for r in range(rt, rt + n):
            S.toggle(buf, r, x); err += adx
            while err >= n: err -= n; x += sx
        return
    K = 1 << F
    q = lambda v: v >> (8 - F)                       # 8.8 -> units of 1/K pixel
    r0 = (2 * q(A[1]) + K) // (2 * K); r1 = (2 * q(B[1]) + K) // (2 * K)
    if r1 <= r0: return
    dxn, dyn = norm(B[0] - A[0], B[1] - A[1]); dyn = max(dyn, 1)
    Sx = dxn if B[0] >= A[0] else -dxn
    T = 2 * K * dyn
    D = (2 * r0 + 1) * K - 2 * q(A[1])              # 2K (first row centre - y0), in [0, 2K)
    E = 2 * q(A[0]) * dyn + D * Sx + K * dyn        # 2K dyn (x at that centre + 1/2)
    x, E = divmod(E, T)
    lo, hi = sorted((A[0] >> 8, (B[0] >> 8) + 1))
    for r in range(r0, r1):
        S.toggle(buf, r, min(max(x, lo), hi)); E += 2 * K * Sx
        while E >= T: E -= T; x += 1
        while E < 0: E += T; x -= 1


def line(fb, A, B, F):
    """An outline line: a pixel per column (row) of the major axis, the minor axis's pixel where the
    line is at that column's (row's) centre; both fractions preset the accumulator."""
    if F is None:
        return N.line(fb, A[0] >> 8, A[1] >> 8, B[0] >> 8, B[1] >> 8)
    ax, ay = abs((B[0] >> 8) - (A[0] >> 8)), abs((B[1] >> 8) - (A[1] >> 8))
    M = 0 if ax >= ay else 1
    m = 1 - M
    if B[M] < A[M]: A, B = B, A
    K = 1 << F
    q = lambda v: v >> (8 - F)
    dMn, dmn = norm(B[M] - A[M], B[m] - A[m]); dMn = max(dMn, 1)
    Sm = dmn if B[m] >= A[m] else -dmn
    T = 2 * K * dMn
    p0 = A[M] >> 8
    D = (2 * p0 + 1) * K - 2 * q(A[M])              # 2K (first major centre - start), in (-2K, 2K]
    E = 2 * q(A[m]) * dMn + D * Sm
    v, E = divmod(E, T)
    mlo, mhi = sorted((A[m] >> 8, B[m] >> 8))
    for p in range(p0, (B[M] >> 8) + 1):
        vv = min(max(v, mlo), mhi)
        if M == 0: fb[vv, p] = 1
        else: fb[p, vv] = 1
        E += 2 * K * Sm
        while E >= T: E -= T; v += 1
        while E < 0: E += T; v -= 1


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
    assert all((model(*N.PLAN_D[k], None) == N.model(*N.PLAN_D[k])).all() for k in (0, 90, 151))   # F = None is today
    Fs = (None, 1, 2, 3)
    frames = []
    for k in range(N.NF):
        row = np.concatenate([np.pad(1 - model(*N.PLAN_D[k], F), ((2, 2), (2, 2)), constant_values=1) for F in Fs], 1)
        im = Image.fromarray((row * 200 + 30).astype(np.uint8)).resize((row.shape[1] * 3, row.shape[0] * 3), Image.NEAREST)
        frames.append(im)
    frames[0].save(os.path.join(HERE, "rid-subpix.gif"), save_all=True, append_images=frames[1:], duration=190, loop=0)
    print("rid-subpix.gif:", len(frames), "frames")


# ---------------------------------------------------------------- the presets as the native code will do them
# Unsigned bytes and branches only, one routine per case. The reference above is signed (divmod);
# check() runs both over every edge and line of the plan and wants them identical.

CASES = {}


def preset8(ix, f, D, q, rm, d, K, rnd, sm):
    """Start pixel and byte accumulator. ix, f: the minor start (whole, F-bit fraction); D: 2K times
    the major distance to the first sample (signed: lines can start past it); q, rm: the slope's whole
    steps and remainder per major step (bytes, d the normalised major); rnd: 1 to sample pixel
    centres on the minor axis (face edges); sm: the minor direction. The accumulator always counts
    up: going the negative way it is reflected (d - 1 - a)."""
    K2, T = 2 * K, 2 * K * d
    base = 2 * f + rnd * K                       # < 4K
    s = sm if D >= 0 else -sm                    # the slope term's sign in x
    aD = abs(D)
    R = aD * rm                                  # < T
    if s > 0:
        W = base + aD * q
        xo, E = W // K2, (W % K2) * d + R        # (a shift and a mask: 2K is a power of 2)
        if E >= T: E -= T; xo += 1
    else:
        W = base - aD * q
        if W >= 0: xo, Wm = W // K2, W % K2
        else: n = -W; xo = -((n + K2 - 1) // K2); Wm = W - K2 * xo
        E = Wm * d - R
        if E < 0: E += T; xo -= 1
    a = E // K2                                  # a byte: the per-step adds are multiples of 2K
    return ix + xo, (a if sm > 0 else d - 1 - a)


def run(q, rm, d, sm, x, a, n):
    """The unchanged per-step loop: x += sm q; a += rm, past d: one more."""
    out = []
    for _ in range(n):
        out.append(x)
        x += sm * q; a += rm
        if a >= d: a -= d; x += sm
    return out


def edge8(A, B, F):
    if B[1] < A[1]: A, B = B, A
    K = 1 << F
    qv = lambda v: v >> (8 - F)
    r0 = (2 * qv(A[1]) + K) // (2 * K); r1 = (2 * qv(B[1]) + K) // (2 * K)
    if r1 <= r0: return []
    dxn, dyn = norm(B[0] - A[0], B[1] - A[1]); dyn = max(dyn, 1)
    sm = 1 if B[0] >= A[0] else -1
    q, rm = divmod(dxn, dyn)
    CASES[("edge", "shallow" if q else "steep", "+x" if sm > 0 else "-x")] = CASES.get(("edge", "shallow" if q else "steep", "+x" if sm > 0 else "-x"), 0) + 1
    D = (2 * r0 + 1) * K - 2 * qv(A[1])
    x, a = preset8(A[0] >> 8, qv(A[0]) & (K - 1), D, q, rm, dyn, K, 1, sm)
    lo, hi = sorted((A[0] >> 8, (B[0] >> 8) + 1))
    return [(r, min(max(x_, lo), hi)) for r, x_ in zip(range(r0, r1), run(q, rm, dyn, sm, x, a, r1 - r0))]


def line8(A, B, F):
    ax, ay = abs((B[0] >> 8) - (A[0] >> 8)), abs((B[1] >> 8) - (A[1] >> 8))
    M = 0 if ax >= ay else 1
    m = 1 - M
    if B[M] < A[M]: A, B = B, A
    K = 1 << F
    qv = lambda v: v >> (8 - F)
    dMn, dmn = norm(B[M] - A[M], B[m] - A[m]); dMn = max(dMn, 1)
    sm = 1 if B[m] >= A[m] else -1
    q, rm = divmod(dmn, dMn)
    p0 = A[M] >> 8
    D = (2 * p0 + 1) * K - 2 * qv(A[M])
    key = ("line", "x-major" if M == 0 else "y-major", ("+y" if sm > 0 else "-y") if M == 0 else ("+x" if sm > 0 else "-x"))
    CASES[key] = CASES.get(key, 0) + 1
    v, a = preset8(A[m] >> 8, qv(A[m]) & (K - 1), D, q, rm, dMn, K, 0, sm)
    mlo, mhi = sorted((A[m] >> 8, B[m] >> 8))
    n = (B[M] >> 8) - p0 + 1
    return [((p, min(max(v_, mlo), mhi)) if M == 0 else (min(max(v_, mlo), mhi), p)) for p, v_ in zip(range(p0, p0 + n), run(q, rm, dMn, sm, v, a, n))]


def check():
    """Every edge and line of every frame: the eight presets against the signed reference."""
    class Rec:                                   # records toggles / pixels instead of drawing
        def __init__(self): self.t = []
    raw, ab, unit, Nn, black, edges, bfaces, fedges = N.SOL
    bad = total = 0
    for F in (1, 2, 3):
        for view, ang, mir in N.PLAN_D:
            comps, bits, lines = N.VIEWS_D[view]
            vn = N.verts(view, ang, mir)
            for j, f in enumerate(bfaces):
                if not bits[j >> 3] >> (j & 7) & 1: continue
                for va, vb in fedges[f]:
                    ref = [[0] * 98 for _ in range(8)]; mine = [[0] * 98 for _ in range(8)]
                    edge(ref, vn[va], vn[vb], F)
                    for r, x in edge8(vn[va], vn[vb], F): S.toggle(mine, r, x)
                    total += 1; bad += ref != mine
            for i in lines:
                va, vb, w, k = edges[i]
                ref = np.zeros((66, 99), np.uint8); mine = np.zeros((66, 99), np.uint8)
                line(ref, vn[va], vn[vb], F)
                for x, y in line8(vn[va], vn[vb], F): mine[y, x] = 1
                total += 1; bad += int((ref != mine).any())
    return total, bad
