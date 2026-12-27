#!/usr/bin/env python3
"""The dungeon walk drawn from zones whose data holds the occlusion (Python prototype).

zonewalk.py keeps a window (top, bottom) per screen column and narrows it item by item at run time.
Here the occlusion is part of each zone's data instead, and nothing is kept per column:

Offline:
  - zones: rectangles of cells with one floor and ceiling (zonewalk.ZONES); being convex, a ray that
    enters one leaves it through exactly one side;
  - sides: each zone's boundary split where the far side changes (a solid cell, or another zone). A
    side has white faces (the heights its far side doesn't share) and, if the two zones' height
    ranges overlap, an opening into the zone beyond;
  - per zone, its draw tree: plan rays cast from many points in the zone, through openings, up to a
    solid side. A node is a zone reached through a chain of openings; it lists the sides of that zone
    the rays leave by (their faces are drawn) and, for sides with an opening, the child node.
Each frame:
  - the camera's zone's tree, from the root: per node, the window is its chain of openings, each
    projected to a screen trapezoid (an x range, a top and a bottom line); a node whose window is
    empty is skipped with everything below it;
  - per side of the node: project it, and fill its white faces column by column inside the window
    (top = the lowest of the window's top lines, bottom = the highest of its bottom lines). Pixels
    are owned by exactly one side (zones are convex, windows nest), so there's no order and no
    overdraw; floors and ceilings are black, so they're whatever is left;
  - crease lines as zonewalk.py draws them: a dot row along a step or lintel edge, a vertical line at
    a true corner.

    python3 examples/stellar/zoneportal.py [sheet.png]
"""
import math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dungeon as D, zonewalk as ZW

W, H, F, NEAR = ZW.W, ZW.H, ZW.F, ZW.NEAR
CXP, CYP = ZW.CXP, ZW.CYP
CELLS, ZONES, ZONE_OF = ZW.CELLS, ZW.ZONES, ZW.ZONE_OF


# ---------------------------------------------------------------- sides
def sides_of(z):
    """[(ax, pos, a0, a1, inward sign, far zone or None)]: zone z's boundary, split where the far side changes."""
    i0, j0, i1, j1 = ZONES[z]
    out = []
    for ax, pos, rng, inside, sgn in (("x", i0, range(j0, j1 + 1), i0, 1), ("x", i1 + 1, range(j0, j1 + 1), i1, -1),
                                      ("z", j0, range(i0, i1 + 1), j0, 1), ("z", j1 + 1, range(i0, i1 + 1), j1, -1)):
        run = None
        for a in rng:
            out_cell = (pos - 1, a) if ax == "x" and sgn > 0 else (pos, a) if ax == "x" else (a, pos - 1) if sgn > 0 else (a, pos)
            far = ZONE_OF.get(out_cell)
            if run and run[5] == far and run[3] == a: run[3] = a + 1
            else:
                if run: out.append(tuple(run))
                run = [ax, pos, a, a + 1, sgn, far]
        out.append(tuple(run))
    return out


SIDES = [sides_of(z) for z in range(len(ZONES))]


def heights(z, pt=None):
    """Zone z's (floor, ceiling); a ramp's at the point pt (x, z), else at its middle."""
    i0, j0, i1, j1 = ZONES[z]
    if pt is None: pt = ((i0 + i1 + 1) / 2, (j0 + j1 + 1) / 2)
    return D.hat(CELLS[(i0, j0)], *pt)


def side_pt(sd, k):
    """A side's end 0 (a0), end 1 (a1) or middle (k = 0.5) as a point (x, z)."""
    ax, pos, a0, a1 = sd[:4]; a = a0 + k * (a1 - a0)
    return (pos, a) if ax == "x" else (a, pos)


def faces(z, far, pt=None):
    """White height ranges of a side (at the point pt for ramps), and its opening (lo, hi) or None."""
    fl, ce = heights(z, pt)
    if far is None: return [(fl, ce)], None
    bf, bc = heights(far, pt)
    lo, hi = max(fl, bf), min(ce, bc)
    if lo >= hi: return [(fl, ce)], None
    out = []
    if bf > fl: out.append((fl, bf))
    if bc < ce: out.append((bc, ce))
    return out, (lo, hi)


# ---------------------------------------------------------------- draw trees
def exit_side(z, px, pz, dx, dz):
    """(side index, t) where the ray leaves zone z (convex)."""
    i0, j0, i1, j1 = ZONES[z]
    tx = ((i1 + 1 - px) / dx if dx > 0 else (i0 - px) / dx) if abs(dx) > 1e-12 else 1e30
    tz = ((j1 + 1 - pz) / dz if dz > 0 else (j0 - pz) / dz) if abs(dz) > 1e-12 else 1e30
    t = min(tx, tz)
    x, y = px + dx * t, pz + dz * t
    for k, (ax, pos, a0, a1, sgn, far) in enumerate(SIDES[z]):
        if ax == "x" and tx <= tz and abs(x - pos) < 1e-9 and a0 <= y <= a1: return k, t
        if ax == "z" and tz < tx and abs(y - pos) < 1e-9 and a0 <= x <= a1: return k, t
    raise AssertionError((z, px, pz))


def build_tree(z, step=0.5, rays=360):
    """{chain (tuple of side indices, one per opening crossed): set of side indices drawn}."""
    i0, j0, i1, j1 = ZONES[z]
    tree = defaultdict(set)
    for px in np.arange(i0 + step / 2, i1 + 1, step):
        for pz in np.arange(j0 + step / 2, j1 + 1, step):
            for k in range(rays):
                a = 2 * math.pi * (k + 0.5) / rays; dx, dz = math.sin(a), math.cos(a)
                zz, x, y, chain = z, px, pz, ()
                for _ in range(40):
                    s, t = exit_side(zz, x, y, dx, dz)
                    tree[chain].add(s)
                    far = SIDES[zz][s][5]
                    if faces(zz, far, side_pt(SIDES[zz][s], 0.5))[1] is None: break
                    chain += (s,); x, y = x + dx * t, y + dz * t
                    x += dx * 1e-9; y += dz * 1e-9; zz = far
    return dict(tree)


def trees():
    path = os.path.join(HERE, "__pycache__", "zoneportal_trees%s_%s.npy" % ("_ramps" if D.RAMPS else "", D.LEVEL_KEY))
    if not hasattr(trees, "T"):
        if os.path.exists(path) and os.path.getmtime(path) > os.path.getmtime(__file__):
            trees.T = list(np.load(path, allow_pickle=True))
        else:
            trees.T = [build_tree(z) for z in range(len(ZONES))]
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.save(path, np.array(trees.T, dtype=object), allow_pickle=True)
    return trees.T


def zone_at(z0, chain):
    z = z0
    for s in chain: z = SIDES[z][s][5]
    return z


# ---------------------------------------------------------------- one frame
def unit_front_back(ax, pos, a, sgn):
    """Heights on the zone's side and the far side of one unit boundary (or None)."""
    if ax == "x": inside, out = ((pos, a), (pos - 1, a)) if sgn > 0 else ((pos - 1, a), (pos, a))
    else: inside, out = ((a, pos), (a, pos - 1)) if sgn > 0 else ((a, pos - 1), (a, pos))
    return CELLS.get(inside), CELLS.get(out)


def render(t, stats=None):
    eye, R = D.camera(t)
    ex, ey, ez = eye
    z0 = ZONE_OF[(int(math.floor(ex)), int(math.floor(ez)))]
    tree = trees()[z0]
    rx, rz = R[0][0], R[0][2]; fx, fz = R[2][0], R[2][2]
    img = np.ones((H, W), bool)                      # True = black
    dots = []
    cnt = defaultdict(int)

    def project(ax, pos, a0, a1):
        """Screen (sa, sb, ia, ib, true ends) of a boundary segment, near-clipped, left to right; or None."""
        p = ((pos, a0), (pos, a1)) if ax == "x" else ((a0, pos), (a1, pos))
        P = [((x - ex) * rx + (zz - ez) * rz, (x - ex) * fx + (zz - ez) * fz) for x, zz in p]
        (va, wa), (vb, wb) = P
        cnt["project"] += 1
        if wa < NEAR and wb < NEAR: return None
        ta, tb = 0.0, 1.0
        if wa < NEAR: ta = (NEAR - wa) / (wb - wa)
        if wb < NEAR: tb = (NEAR - wa) / (wb - wa)
        A = (va + ta * (vb - va), wa + ta * (wb - wa)); B = (va + tb * (vb - va), wa + tb * (wb - wa))
        sa, sb = CXP + F * A[0] / A[1], CXP + F * B[0] / B[1]
        e = [(ta == 0.0, 0), (tb == 1.0, 1)]
        if sa > sb: return (sb, sa, 1 / B[1], 1 / A[1], e[::-1])
        return (sa, sb, 1 / A[1], 1 / B[1], e)

    def yat(seg, c, h):
        sa, sb, ia, ib = seg[:4]
        u = min(1.0, max(0.0, (c + 0.5 - sa) / (sb - sa))) if sb > sa else 0.0
        return CYP + F * (ey - h) * (ia + u * (ib - ia))

    def win_at(win, c):
        tp, bt = 0.0, float(H)
        for seg, lo, hi in win:
            cnt["window line"] += 2
            tp = max(tp, yat(seg, c, hi)); bt = min(bt, yat(seg, c, lo))
        return tp, bt

    # walk the tree: chains in order of length, so a parent's window comes first
    windows = {(): (0, W, [])}
    for chain in sorted(tree, key=len):
        if chain[:-1] not in windows: continue
        x0, x1, win = windows[chain[:-1]] if chain else windows[()]
        if chain:
            zp = zone_at(z0, chain[:-1]); ax, pos, a0, a1, sgn, far = SIDES[zp][chain[-1]]
            cnt["opening"] += 1
            d, along = (ex - pos, ez) if ax == "x" else (ez - pos, ex)
            seg = None if abs(d) < NEAR and a0 <= along <= a1 else project(ax, pos, a0, a1)
            if seg is None:                          # the camera is in the opening: it clips nothing
                if not (abs(d) < NEAR and a0 <= along <= a1): continue
            else:
                (ta, _), (tb, _) = seg[4]               # a near-clipped end: open to that screen edge
                if ta: x0 = max(x0, math.ceil(seg[0] - 0.5))
                if tb: x1 = min(x1, math.ceil(seg[1] - 0.5))
                if x1 <= x0: continue
                lo, hi = faces(zp, far)[1]
                win = win + [(seg, lo, hi)]
            windows[chain] = (x0, x1, win)
        z = zone_at(z0, chain)
        fl, ce = heights(z)
        for s in sorted(tree[chain]):
            ax, pos, a0, a1, sgn, far = SIDES[z][s]
            wr, opening = faces(z, far)
            if not wr and opening is None: continue
            seg = project(ax, pos, a0, a1)
            if seg is None: continue
            cnt["side"] += 1
            c0, c1 = max(x0, math.ceil(seg[0] - 0.5)), min(x1, math.ceil(seg[1] - 0.5))
            bf = bc = None
            if opening is not None: bf, bc = heights(far)
            for c in range(c0, c1):
                tp, bt = win_at(win, c)
                if tp >= bt: continue
                cnt["column"] += 1
                for l, h in wr:
                    ya, yb = max(tp, yat(seg, c, h)), min(bt, yat(seg, c, l))
                    if yb > ya:
                        img[max(0, math.ceil(ya - 0.5)):min(H, math.ceil(yb - 0.5)), c] = False
                if opening is not None:                # the step and lintel edges
                    for cond, h in ((bf > fl and bf >= ey, bf), (bf < fl, fl), (bc < ce and bc <= ey, bc), (bc > ce, ce)):
                        if cond:
                            y = yat(seg, c, h)
                            if tp <= y < bt: dots.append((c, int(y)))
            # corner lines at true ends: the white heights the boundary beyond the end doesn't continue
            for true, e in seg[4]:
                if not true: continue
                sx = seg[0] if e == seg[4][0][1] else seg[1]
                col = int(sx)
                if not (0 <= sx < W and x0 <= col < x1): continue
                aend = a0 - 1 if (e == 0) else a1
                fr, bk = unit_front_back(ax, pos, aend, sgn)
                share = ZW.white_ranges(fr, bk) if fr is not None and fr != bk else []
                for l, h in wr:
                    cuts = [(l, h)]
                    for sl, sh in share:
                        cuts = [p for (u, v) in cuts for p in ((u, min(v, sl)), (max(u, sh), v)) if p[1] > p[0]]
                    for l2, h2 in cuts:
                        tp, bt = win_at(win, col)
                        ya, yb = max(tp, yat(seg, col, h2)), min(bt, yat(seg, col, l2))
                        for r in range(max(0, math.ceil(ya - 0.5)), min(H, math.ceil(yb - 0.5))): dots.append((col, r))
    for c, r in dots:
        if 0 <= r < H: img[r, c] = True
    if stats is not None: stats.append(dict(cnt, nodes=len(tree)))
    return img


if __name__ == "__main__":
    from PIL import Image
    T = trees()
    print(f"{len(ZONES)} zones, {sum(len(s) for s in SIDES)} sides; tree nodes per zone "
          f"{min(len(t) for t in T)}..{max(len(t) for t in T)}, sides listed per zone "
          f"{min(sum(len(v) for v in t.values()) for t in T)}..{max(sum(len(v) for v in t.values()) for t in T)}")
    st, st2, diff, imgs, ref = [], [], [], [], []
    for i in range(D.NF):
        img = render(i / D.NF, st); imgs.append(img)
        r = ZW.render(i / D.NF, st2); ref.append(r)
        diff.append(int((img != r).sum()))
    keys = ["nodes", "opening", "side", "project", "column", "window line"]
    print("a frame (mean, max): " + ", ".join(f"{k} {np.mean([s.get(k, 0) for s in st]):.0f} ({max(s.get(k, 0) for s in st)})" for k in keys))
    print(f"zonewalk.py a frame: items projected {np.mean([s[1] for s in st2]):.1f}, item columns {np.mean([s[2] for s in st2]):.0f}")
    print(f"differs from zonewalk.py by {np.mean(diff):.1f} pixels a frame (median {np.median(diff):.0f}, max {max(diff)} at {int(np.argmax(diff))})")
    if len(sys.argv) > 1:
        tiles = []
        for i in range(0, D.NF, D.NF // 8):
            tiles.append(np.vstack([np.pad(np.where(x, 30, 215).astype(np.uint8), 2, constant_values=255) for x in (imgs[i], ref[i])]))
        sheet = np.hstack(tiles)
        Image.fromarray(sheet).resize((sheet.shape[1] * 3, sheet.shape[0] * 3), Image.NEAREST).save(sys.argv[1])
