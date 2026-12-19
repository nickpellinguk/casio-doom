"""Gears from ready-made pulse patterns: pwm.py's duty-cycle rule with no per-pixel work.

Spinning moves every gear by whole half-tooth-units a frame (the big gear +0.5, the small ones -1), so
any pixel is in one of Q = 8 states. Per gear column, the pixels split into:
  static   the solid disc (radius <= r1) less the bore: fixed for the view, rebuilt only when it turns
  bore     the bore (radius < r0): fixed for the view
  segments runs of tooth-band pixels (r1 < radius <= r2): each a pulse pattern, one byte per state
Two segments whose patterns are rotations of each other share one table entry, with an offset.
The column is the static bytes ORed with each segment's pattern byte for (state + offset), placed at
its row. The swept body (a copy of the face at each pixel step back to the back face), bores and outline
then go in as pwm.paint does, so the picture equals the exact rule.
"""
import numpy as np
import model as M, tween as T, pwm as P

Q = 8                                       # spin states per tooth (0.5 tooth units each)
H, W = M.H, M.W


def column_parts(g, A, c, off, n):
    """Per column: static mask, bore mask and the band segments [(row, length, pattern bytes per state)]."""
    r0, r1, r2, _ = P.RS[g]
    Y, X = np.mgrid[0:H, 0:W] + 0.5
    rho, th = P.polar(A, c, X, Y)
    static = (rho <= r1) & (rho >= r0); bore = rho < r0
    band = (rho > r1) & (rho <= r2)
    lev = (rho - r1) / (r2 - r1)
    segs = {}
    for x in range(W):
        rows = np.nonzero(band[:, x])[0]
        if not len(rows): continue
        runs = np.split(rows, np.nonzero(np.diff(rows) != 1)[0] + 1)
        out = []
        for run in runs:
            for k in range(0, len(run), 8):                     # (a run longer than a byte splits)
                part = run[k:k + 8]
                pat = []
                for q in range(Q):
                    on = P.h(P.tpos(th[part, x], off, n, 0.5 * q)) >= lev[part, x]
                    pat.append(int(sum(1 << i for i, b in enumerate(on) if b)))
                out.append((int(part[0]), len(part), tuple(pat)))
        segs[x] = out
    return static, bore, segs


def canonical(pat):
    """The smallest rotation of a pattern, and the rotation that gives it."""
    rots = [(pat[k:] + pat[:k], k) for k in range(Q)]
    return min(rots)


def frame(yaw, step, tables=None, stats=None):
    """The picture at a view and spin step (0.5 tooth units of the big gear a step), from patterns."""
    gears, order = P.view(yaw)
    img = np.zeros((H, W), bool)
    for g in order:
        A, c, bo, off, n = gears[g]
        static, bore, segs = column_parts(g, A, c, off, n)
        q = step % Q if g == 0 else (-2 * step) % Q
        face = static.copy()
        for x, lst in segs.items():
            if stats is not None: stats["cols"] += 1
            for row, ln, pat in lst:
                cp, k = canonical(pat)
                if tables is not None: tables.add(cp)
                if stats is not None: stats["segs"] += 1
                byte = cp[(q - k) % Q]
                for i in range(ln):
                    if byte >> i & 1: face[row + i, x] = True
        P.paint(img, face, bore, bo)
        if stats is not None: stats["sweep"] += max(abs(bo[0]), abs(bo[1])) * len(segs)
    return img


# a per-operation tally (cycles): about 18 a plain instruction, 33 a table read (ld_ro), 50 an 8-byte run op
C_SEG = 6 * 18 + 2 * 33 + 4 * 18            # state + offset, read the pattern, place it at its row (2 bytes)
C_COL = 50 + 4 * 18 + 2 * 50 + 4 * (3 * 50 + 3 * 18) + 10 * 50     # static in, back shift, 4 layer merges, outline
C_LCD = 10000
C_SWEEP = 3 * 50 + 2 * 18                   # per column, per pixel step of the sweep: shift, OR (8-byte ops)


if __name__ == "__main__":
    tables, frames, diffs, cyc = set(), [], [], []
    for t, (yaw, _) in enumerate(P.demo()):
        st = {"cols": 0, "segs": 0, "sweep": 0}
        f = frame(yaw, t, tables, st); frames.append(f)
        diffs.append(int((f != P.frame(yaw, 0.5 * t, "exact")).sum()))
        cyc.append(st["cols"] * C_COL + st["segs"] * C_SEG + st["sweep"] * C_SWEEP + C_LCD)
    T.save_gif(frames, "gears-patterns.gif", ms=80)
    allv = set()
    for s in range(T.SUB * (T.NK - 1) + 1):
        gears, _ = P.view(M.YAW0 + M.DYAW * s / T.SUB)
        for g in range(3):
            for lst in column_parts(g, *gears[g][:2], *gears[g][3:])[2].values():
                for _, _, pat in lst: allv.add(canonical(pat)[0])
    cy = np.array(cyc)
    print(f"{len(frames)} frames; pixels unlike the exact rule: max {max(diffs)}")
    print(f"unique patterns over all 81 views: {len(allv)} ({len(allv) * Q} bytes of ROM)")
    print(f"per frame: {np.mean([0])}" if False else
          f"cycles a frame: mean {cy.mean():.0f} (~{910000 / cy.mean():.1f} fps); per column {C_COL}, per segment {C_SEG}, per column sweep step {C_SWEEP}")
