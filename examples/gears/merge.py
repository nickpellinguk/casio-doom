"""Gears, one merge per column: the pattern renderer with each gear column built in registers.

There is no RAM for per-view column images (2K: the screen takes 768 bytes), so every column is
rebuilt each frame from a few numbers: the rows where it enters and leaves the solid disc
(radius <= r1) and the bore, and its tooth-band segments (row, pattern, offset). With a column as
8 bytes (bit r = row r):
  disc, bore   spans: two 8-byte masks ("all rows from r down") XORed
  band         the pattern bytes for this spin state, placed at their rows
  face         disc - bore + band;  fb = disc + band (face and bore)
  body         everything fb sweeps through back to the back face: the disc part is one span (the
               union of the disc's shifted spans, from the numbers alone); the band part is each
               earlier band column (a small ring buffer) shifted down its step and ORed
  see-through  the bore of the column the back offset comes from, shifted
  outline      face less the pixels whose four neighbours are all face (the ring buffer again)
  merge        screen = screen & ~(body | fb) | body & ~fb | bore & ~see-through | outline
Everything is checked against pwm.paint (the layer-by-layer painting), and each 8-byte operation is
tallied to estimate the frame time.
"""
import numpy as np
import model as M, tween as T, pwm as P, patterns as PT

H, W = M.H, M.W
FULL = (1 << H) - 1
CYC = {"run": 50, "op": 18, "table": 33}       # an 8-byte run op, a plain instruction, a table read


def span(a, b):
    """Rows a..b (inclusive) as a column; empty when b < a."""
    if b < a: return 0
    return ((1 << (b + 1)) - 1) ^ ((1 << a) - 1)


def sh(m, d):
    """Shift a column down d rows (up for d < 0)."""
    return (m << d) & FULL if d >= 0 else m >> -d


def col_of(mask, x):
    return sum(1 << r for r in range(H) if mask[r, x])


def rows_of(mask, x):
    r = np.nonzero(mask[:, x])[0]
    if not len(r): return 0, -1
    assert len(r) == r[-1] - r[0] + 1, "not a span"
    return int(r[0]), int(r[-1])


def steps(bo):
    k = int(max(abs(bo[0]), abs(bo[1])))
    return [(int(round(bo[0] * i / k)), int(round(bo[1] * i / k))) for i in range(1, k + 1)]


def gear_columns(img_cols, g, gear, step, tally):
    """Paint gear g over the screen columns img_cols (a list of ints), column by column."""
    A, c, bo, off, n = gear; bo = (int(bo[0]), int(bo[1]))
    static, bore, segs = PT.column_parts(g, A, c, off, n)
    r0, r1, r2, _ = P.RS[g]
    Y, X = np.mgrid[0:H, 0:W] + 0.5
    rho, _ = P.polar(A, c, X, Y)
    disc_m = rho <= r1
    q = step % PT.Q if g == 0 else (-2 * step) % PT.Q
    st = steps(bo)
    xs = [x for x in range(W) if disc_m[:, x].any() or x in segs]
    if not xs: return
    # the columns a sweep or the outline reaches
    lo = max(0, min(xs) - 1 + min(0, min(dx for dx, _ in st))); hi = min(W - 1, max(xs) + 1 + max(0, max(dx for dx, _ in st)))
    face, fbc, borec, band = {}, {}, {}, {}
    for x in range(lo, hi + 1):                       # (on the calculator: one pass, a ring buffer behind it)
        d0, d1 = rows_of(disc_m, x); b0, b1 = rows_of(bore, x)
        disc = span(d0, d1); bo_c = span(b0, b1)
        tally["run"] += 3; tally["op"] += 8            # two masks and an XOR for each span (pointer set-up)
        bd = 0
        for row, ln, pat in segs.get(x, []):
            cp, k = PT.canonical(pat); byte = cp[(q - k) % PT.Q]
            bd |= byte << row
            tally["op"] += 10; tally["table"] += 2
        band[x] = bd; face[x] = (disc & ~bo_c) | bd; fbc[x] = disc | bd; borec[x] = bo_c
    for x in range(lo, hi + 1):
        if not (fbc.get(x) or any(fbc.get(x - dx, 0) for dx, _ in st)): continue
        tally["cols"] += 1
        # body: the disc's swept spans are one span (from the numbers), the band swept bit by bit
        tops, bots, body = [], [], 0
        for dx, dy in st:
            d0, d1 = rows_of(disc_m, x - dx) if 0 <= x - dx < W else (0, -1)
            if d1 >= d0: tops.append(max(0, d0 + dy)); bots.append(min(H - 1, d1 + dy))
            bnd = band.get(x - dx, 0)
            if bnd: body |= sh(bnd, dy); tally["run"] += 2 + abs(dy)
            tally["op"] += 6
        if tops: body |= span(min(tops), max(bots)); tally["run"] += 3
        fb = fbc.get(x, 0); fc = face.get(x, 0); bc = borec.get(x, 0)
        bx = x - bo[0]
        see = sh(borec.get(bx, 0), bo[1]) if bx in borec else 0
        tally["run"] += 3 + abs(bo[1]) // 2
        e = fc & ~(sh(fc, 1) & sh(fc, -1) & face.get(x - 1, 0) & face.get(x + 1, 0))
        tally["run"] += 7
        old = img_cols[x]
        img_cols[x] = (old & ~(body | fb)) | (body & ~fb) | (bc & ~see) | e
        tally["run"] += 9; tally["op"] += 6


def frame(yaw, step, tally=None):
    gears, order = P.view(yaw)
    cols = [0] * W
    t = tally if tally is not None else {"run": 0, "op": 0, "table": 0, "cols": 0}
    for g in order: gear_columns(cols, g, gears[g], step, t)
    img = np.zeros((H, W), bool)
    for x in range(W):
        for r in range(H): img[r, x] = cols[x] >> r & 1
    return img


if __name__ == "__main__":
    frames, diffs, cyc, ncols = [], [], [], []
    for t, (yaw, _) in enumerate(P.demo()):
        ta = {"run": 0, "op": 0, "table": 0, "cols": 0}
        f = frame(yaw, t, ta); frames.append(f)
        diffs.append(int((f != PT.frame(yaw, t)).sum()))
        cyc.append(sum(ta[k] * CYC[k] for k in CYC) + PT.C_LCD); ncols.append(ta["cols"])
    T.save_gif(frames, "gears-merge.gif", ms=80)
    cy = np.array(cyc)
    print(f"{len(frames)} frames; pixels unlike the layer-by-layer painting: max {max(diffs)}")
    print(f"gear columns a frame: mean {np.mean(ncols):.0f}; cycles a frame: mean {cy.mean():.0f}, max {cy.max()} "
          f"(~{910000 / cy.mean():.1f} fps; per column {(cy.mean() - PT.C_LCD) / np.mean(ncols):.0f})")
