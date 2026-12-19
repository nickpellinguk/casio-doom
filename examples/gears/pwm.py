"""Gears as duty cycles: each gear is a rule in its own plane, rendered column by column.

At radius rho, going round a gear is a pulse train: solid out to the tooth root r1 (100%), nothing
inside the bore r0, and across the tooth band r1..r2 a duty that falls from 75% at the root to 25% at
the tip (the trapezoid teeth). With the tooth position t in [0, 4) (a tooth is 4 units: up the flank,
the top, down the flank, the gap), a point is solid when h(t) >= (rho - r1) / (r2 - r1). Spinning a
gear adds to t: any amount, so the spin can be as fine as we like.

Each gear's front face maps to the screen by an affine map fitted per view (the camera is far away);
the back face is the front moved by a whole-pixel offset, and the gear is solid between: its dark
body is everything the front face sweeps through on the way back (a copy at each whole-pixel step).
Paint, far to near: the swept body black, front face white, front bore black, the see-through (front
and back bores) white, then the front outline.

Two renderers:
  exact     every pixel tested by the rule (the ground truth for this geometry)
  columns   what a player would do. Per gear column, from the column's crossings of the r1 and r2
            ellipses (a table per view):
            - radial columns (top and bottom of a gear, crossing the band steeply): the tooth edge is
              at the radius the profile gives for the crossing's angle, so y = a blend of the r1 and
              r2 crossings by h (a lookup), then the face is one span;
            - rim columns (the sides, crossing the band at a grazing angle): the band's pixels run
              along the rim at nearly one radius, so the column is a PWM pattern: each band pixel
              tested by the rule (a table of its angle and radius level; the player would copy
              ready-made pulse patterns).
"""
import numpy as np
from math import pi
import model as M
import tween as T

W, H = M.W, M.H
RS = [(1.0, 3.65, 4.35, 20), (0.5, 1.65, 2.35, 10), (1.3, 1.65, 2.35, 10)]    # r0, r1, r2, teeth
GRAZE = 0.5                       # a column whose tooth position changes more than this (tooth units) across the band is a rim column
SPIN = 0.5                        # tooth units a frame for the big gear (a tooth is 4): 2.25 degrees


def h(t):
    """The tooth profile over a tooth (t in [0, 4)): 0 at the root, 1 at the tip."""
    t = np.mod(t, 4.0)
    return np.clip(np.minimum(t, 3.0 - t), 0.0, 1.0)


def view(yaw):
    """Per gear: the affine map (A, c: screen = A @ (u, v) + c), the whole-pixel back offset, and the
    far-to-near order, fitted to the projected rings."""
    out, zs = [], []
    for g in range(3):
        r, zc = T.ring_points(g, yaw); zs.append(zc)
        inner, outer, width, teeth, depth = T.SPECS[g]
        (gx, gy), mul, off = T.PLACE[g]
        radii = (outer - depth / 2, outer + depth / 2, inner)
        n = teeth * 4; a = np.radians(off) + 2 * pi / n * np.arange(n)
        UV = np.concatenate([np.stack([radii[ri] * np.cos(a), radii[ri] * np.sin(a)], 1) for ri in range(3)])
        XY = np.concatenate([r[ri, 0] for ri in range(3)])
        P = np.hstack([UV, np.ones((len(UV), 1))])
        sol, *_ = np.linalg.lstsq(P, XY, rcond=None)
        A, c = sol[:2].T, sol[2]
        backoff = np.round(np.mean([(r[ri, 1] - r[ri, 0]).mean(0) for ri in range(3)], 0)).astype(int)
        out.append((A, c, backoff, np.radians(off), n))
    return out, list(np.argsort(zs)[::-1])


def polar(A, c, X, Y):
    """Gear-plane radius and angle of screen points."""
    Ai = np.linalg.inv(A)
    u = Ai[0, 0] * (X - c[0]) + Ai[0, 1] * (Y - c[1]); v = Ai[1, 0] * (X - c[0]) + Ai[1, 1] * (Y - c[1])
    return np.hypot(u, v), np.arctan2(v, u)


def tpos(theta, off, n, phase):
    return np.mod((theta - off) / (2 * pi / n) + phase, 4.0)


def solid_exact(g, A, c, off, n, phase, X, Y):
    r0, r1, r2, _ = RS[g]
    rho, th = polar(A, c, X, Y)
    band = (rho - r1) / (r2 - r1)
    face = (rho <= r1) | ((rho <= r2) & (h(tpos(th, off, n, phase)) >= band))
    return face & (rho >= r0), rho < r0


def solid_columns(g, A, c, off, n, phase, X, Y, stats):
    """The column renderer for one gear: (face, bore) masks."""
    r0, r1, r2, _ = RS[g]
    face = np.zeros((H, W), bool)
    rho, th = polar(A, c, X, Y)
    bore = rho < r0                                         # a span per column (the bore never changes with the spin)
    ys = np.arange(H) + 0.5
    for x in range(W):
        col = rho[:, x]
        if col.min() > r2: continue
        # the column's crossings of r1 and r2, top and bottom (sub-pixel, from the fine polar field)
        yf = np.linspace(0, H, 4 * H + 1); xf = np.full_like(yf, x + 0.5)
        rf, tf = polar(A, c, xf, yf)
        in2 = np.nonzero(rf <= r2)[0]
        if len(in2) == 0: continue
        in1 = np.nonzero(rf <= r1)[0]
        stats["cols"] += 1
        stats.setdefault("rim", 0)
        da = lambda i, j: abs((tf[i] - tf[j] + pi) % (2 * pi) - pi) / (2 * pi / n) * 4
        if len(in1) == 0 or da(in2[0], in1[0]) > GRAZE or da(in2[-1], in1[-1]) > GRAZE:
            # a rim column: the band's pixels as a pulse train (each tested by the rule)
            stats["rim"] += 1
            bandpx = (col <= r2) & (col > r1)
            stats["pwm_px"] += int(bandpx.sum())
            f, _ = solid_exact(g, A, c, off, n, phase, np.full(H, x + 0.5), ys)
            face[:, x] = f | ((col <= r1) & (col >= r0))
            continue
        # a radial column: the edge where the profile says, blended between the r1 and r2 crossings
        y2t, y1t, y1b, y2b = yf[in2[0]], yf[in1[0]], yf[in1[-1]], yf[in2[-1]]
        mt = (in2[0] + in1[0]) // 2; mb = (in1[-1] + in2[-1]) // 2
        ht = h(tpos(tf[mt], off, n, phase)); hb = h(tpos(tf[mb], off, n, phase))
        top = y1t + (y2t - y1t) * ht; bot = y1b + (y2b - y1b) * hb
        face[:, x] = (ys >= top) & (ys <= bot) & ~bore[:, x]
    return face, bore


def sweep(m, bo):
    """Everything m covers moving to its back-face position bo (whole pixels), a copy each pixel step."""
    k = int(max(abs(bo[0]), abs(bo[1]))); out = np.zeros_like(m)
    for i in range(1, k + 1):
        out |= np.roll(np.roll(m, int(round(bo[1] * i / k)), 0), int(round(bo[0] * i / k)), 1)
    return out


def shift(m, bo): return np.roll(np.roll(m, int(bo[1]), 0), int(bo[0]), 1)


def paint(img, face, bore, bo):
    """One gear over img: the swept body black, the front face white, the bore black, the see-through white, the outline."""
    img |= sweep(face | bore, bo); img &= ~(face | bore); img |= bore; img &= ~(bore & shift(bore, bo))
    img |= face & ~(np.roll(face, 1, 0) & np.roll(face, -1, 0) & np.roll(face, 1, 1) & np.roll(face, -1, 1))


def frame(yaw, phase0, method="columns", stats=None):
    """The picture at a view (yaw, degrees) and spin (tooth units of the big gear)."""
    gears, order = view(yaw)
    Y, X = np.mgrid[0:H, 0:W] + 0.5
    img = np.zeros((H, W), bool)
    st = stats if stats is not None else {"cols": 0, "pwm_px": 0}
    for g in order:
        A, c, bo, off, n = gears[g]
        phase = phase0 if g == 0 else -2 * phase0                  # the small gears turn twice as fast, the other way
        if method == "exact": face, bore = solid_exact(g, A, c, off, n, phase, X, Y)
        else: face, bore = solid_columns(g, A, c, off, n, phase, X, Y, st)
        paint(img, face, bore, bo)
    return img


def demo():
    """The demo path: (yaw, spin) per frame, turning left, then right, then back, while spinning."""
    mid = T.SUB * (T.NK // 2); end = T.SUB * (T.NK - 1)
    path = T.demo_path()
    return [(M.YAW0 + M.DYAW * s / T.SUB, SPIN * t) for t, s in enumerate(path)]


if __name__ == "__main__":
    frames, diffs, cost, rims = [], [], [], []
    for yaw, ph in demo():
        st = {"cols": 0, "pwm_px": 0}
        f = frame(yaw, ph, "columns", st); frames.append(f)
        diffs.append(int((f != frame(yaw, ph, "exact")).sum()))
        cost.append(70 * st["cols"] + 8 * st["pwm_px"]); rims.append(st.get("rim", 0) / max(1, st["cols"]))
    T.save_gif(frames, "gears-pwm.gif", ms=80)
    true = [int((frame(M.YAW0 + M.DYAW * k, 0, "exact") != M.frame(k, 0)).sum()) for k in range(T.NK)]
    print("exact rule vs the true polygon render, pixels differing per key view:", true)
    d, c = np.array(diffs), np.array(cost)
    print(f"{len(frames)} frames; column renderer vs exact rule: mean {d.mean():.0f}, max {d.max()} pixels differ")
    print(f"rim columns: {100 * np.mean(rims):.0f}% of gear columns")
    print(f"estimated instructions a frame: mean {c.mean():.0f}, max {c.max()} "
          f"(~{910000 / (18 * c.mean()):.1f} fps at 18 cycles an instruction)")
