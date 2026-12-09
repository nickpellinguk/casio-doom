#!/usr/bin/env python3
"""Model of a clipping line drawer: start on screen, count to the edge, same pixels as ship.line.

The reference is ship.line on an unbounded plane, keeping only the pixels that land on the
96 x 64 screen. The drawer must set exactly those pixels, with no per-pixel bounds test.

Every line is one walk of the usual cells (pixel; err -= minor; on a borrow err += major and
step the minor axis), along +major, with the minor step +1 or -1. What changes per line is
only where the walk starts, the starting error, and the pixel count.

The trick that makes starting from either end cheap: Bresenham run backwards is Bresenham.
Forward, err_{n+1} = (err_n - ay) mod ax with a minor step on each wrap. Write e' = ax - 1 - err:
then e'_{n} = (e'_{n+1} - ay) mod ax, wrapping exactly where the forward walk wrapped. So the
walk from the far end towards the start, with e' as its error, is the same cells with the
major and minor directions both negated, and sets the same pixels. After the full line,
err = (ax >> 1 - ax * ay) mod ax = ax >> 1, so the far end starts with e' = ax - 1 - (ax >> 1):
a constant, no arithmetic.

Cases, by which ends are on screen:
  A  start on screen:          walk forward from the start, err = ax >> 1.
  B  start off, end on:        walk backward from the end,  err = ax - 1 - (ax >> 1).
  C  both off:                 find the first on-screen pixel of the forward walk; its error
                               needs n * ay mod ax and the minor position floor(...): one
                               division (or Bresenham in 16-bit to the edge). Rare in flight:
                               a line crossing the screen with both ends outside.
  (A wins when both ends are on screen; nothing visible means nothing is drawn.)

The count: the walk stops at the first of
  - the line's own end;
  - the major axis reaching the screen edge (a subtraction: known before the walk);
  - the minor axis leaving the screen. That is not counted in advance: the walk's own band
    stub (x-major, the band changes) or column stub (y-major, the block re-centred for the
    next band) sees the minor position go off screen and ends the line. The frame buffer's
    8 guard columns each side take the y-major pixels written before that stub runs
    (at most 7 columns of travel in one band), so no cell tests anything.
The model counts how many pixels land in the guards, which is wasted work but not wrong.
"""
import random
import sys

W, H = 96, 64
GUARD = 8


def ref(xa, ya, xb, yb):
    """ship.line's pixels on an unbounded plane, clipped to the screen."""
    out = set()
    dx, dy = xb - xa, yb - ya
    ax, ay = abs(dx), abs(dy)
    sgn = lambda v: -1 if v < 0 else 1
    if ax >= ay:
        (x, y), d = ((xb, yb), -sgn(dy)) if dx < 0 else ((xa, ya), sgn(dy))
        err = ax >> 1
        for _ in range(ax + 1):
            if 0 <= x < W and 0 <= y < H: out.add((x, y))
            err -= ay
            if err < 0: err += ax; y += d
            x += 1
    else:
        (x, y), d = ((xb, yb), -sgn(dx)) if dy < 0 else ((xa, ya), sgn(dx))
        err = ay >> 1
        for _ in range(ay + 1):
            if 0 <= x < W and 0 <= y < H: out.add((x, y))
            err -= ax
            if err < 0: err += ay; x += d
            y += 1
    return out


def plan(xa, ya, xb, yb):
    """What the setup hands the cells, or None when nothing is drawn.

    Returned in major/minor terms: (xmaj, xmin, smaj, smin, amaj, amin, err, count, case, ymajor)
    where (xmaj, xmin) is the first pixel and smaj, smin are the +1/-1 steps.
    """
    dx, dy = xb - xa, yb - ya
    ymajor = abs(dy) > abs(dx)
    if ymajor:                               # work in (major, minor) = (y, x)
        xa, ya, xb, yb = ya, xa, yb, xb
    LMAJ, LMIN = (H, W) if ymajor else (W, H)
    if xb < xa:                              # canonical start: the low end of the major axis
        xa, ya, xb, yb = xb, yb, xa, ya
    amaj, amin = xb - xa, abs(yb - ya)
    d = 1 if yb > ya else -1
    on = lambda u, v: 0 <= u < LMAJ and 0 <= v < LMIN

    if on(xa, ya):
        case, (u, v), su, sv, err = "A", (xa, ya), 1, d, amaj >> 1
    elif on(xb, yb):
        case, (u, v), su, sv, err = "B", (xb, yb), -1, -d, amaj - 1 - (amaj >> 1)
    else:
        case, su, sv = "C", 1, d
        # first forward pixel whose major coordinate is on screen and minor not yet past
        n = max(0, -xa)                      # skip to the left edge (major)
        if amaj == 0:
            return None
        def at(n):                           # pixel n of the forward walk, and its error
            t = (amaj >> 1) - n * amin       # err before wrapping
            k = 0 if t >= 0 else (-t + amaj - 1) // amaj
            return ya + d * k, t + k * amaj
        v, err = at(n)
        # minor still before the screen: jump to where it enters
        if not 0 <= v < LMIN:
            target = 0 if d > 0 else LMIN - 1
            if (target - v) * d < 0:         # moving away: never visible
                return None
            k = abs(target - ya)             # minor steps needed from the start
            # first pixel after the k-th wrap: (amaj>>1) - n*amin + (k-1)*amaj < 0
            n = max(n, ((amaj >> 1) + (k - 1) * amaj) // amin + 1) if amin else n
            v, err = at(n)
        u = xa + n
        if u > xb or not on(u, v):
            return None
    # count to the major edge or the line's end; the minor edge is the stubs' business
    if su > 0:
        count = min(xb, LMAJ - 1) - u + 1
    else:
        count = u - max(xa, 0) + 1
    return u, v, su, sv, amaj, amin, err, count, case, ymajor


def walk(p):
    """The cells and stubs. Returns (pixels, guard writes)."""
    u, v, su, sv, amaj, amin, err, count, case, ymajor = p
    LMIN = W if ymajor else H
    out, guard = set(), 0
    band = None
    for _ in range(count):
        if ymajor:
            # stub at each band of 8 rows: the column block is re-centred; it ends the line
            # when the column has gone off screen
            if u >> 3 != band:
                band = u >> 3
                if not 0 <= v < LMIN: break
            if -GUARD <= v < W + GUARD:
                if 0 <= v < W: out.add((v, u))
                else: guard += 1
            else:
                raise AssertionError("past the guard columns")
        else:
            if not 0 <= v < LMIN: break       # the band stub: new band off screen
            out.add((u, v))
        err -= amin
        if err < 0: err += amaj; v += sv
        u += su
    return out, guard


def draw(xa, ya, xb, yb):
    p = plan(xa, ya, xb, yb)
    return (set(), 0, None) if p is None else (*walk(p), p[8])


def test(n=200000, span=400, seed=1):
    rnd = random.Random(seed)
    cases, guard, bad = {}, 0, 0
    def pt():
        r = rnd.random()
        if r < 0.5: return rnd.randrange(W), rnd.randrange(H)
        return rnd.randrange(-span, W + span), rnd.randrange(-span, H + span)
    lines = [(*pt(), *pt()) for _ in range(n)]
    lines += [(x, y, x + dx, y + dy) for x in (0, 47, 95) for y in (0, 31, 63)
              for dx in range(-130, 131, 7) for dy in range(-90, 91, 5)]
    for l in lines:
        want = ref(*l)
        got, g, c = draw(*l)
        if got != want:
            bad += 1
            if bad <= 5: print("mismatch", l, sorted(want ^ got)[:6])
        cases[c] = cases.get(c, 0) + 1
        guard += g
    print(f"{len(lines)} lines, {bad} mismatches; cases {cases}; guard writes {guard}")
    return bad


if __name__ == "__main__":
    sys.exit(1 if test() else 0)
