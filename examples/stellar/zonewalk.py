#!/usr/bin/env python3
"""The dungeon walk drawn in real time, Doom-style: zones with precomputed draw lists (Python prototype).

dungeon.py records the walk frame by frame. This draws the same view from the level itself, the way a
native renderer could each frame, and is checked against dungeon.py's z-buffered reference and the
recording.

Offline:
  - items: every cell boundary where the heights change (a wall, a step, a lintel), merged along a
    grid line into runs with the same heights on both sides;
  - zones: the empty cells split into rectangles of one floor and ceiling height;
  - per zone, its draw list: rays cast in plan from many points in the zone collect every item that
    can be seen (up to the first solid wall) and which item comes before which along a ray; the
    list is those items, nearest first (a topological order; a cycle would mean splitting the zone).
Each frame:
  - find the camera's zone; walk its list; per item, rotate its two ends into view, clip to the near
    plane, project; skip it if it's off screen;
  - per screen column it covers (1/z and every height's screen y are linear across the columns):
    draw its white wall parts inside the column's open window (top, bottom), then narrow the window
    (a solid wall closes it; a step or lintel raises the bottom or lowers the top), as Doom's
    sector renderer does; floors and ceilings are black, so they're whatever is left;
  - crease lines (black on black, white on white where the planes differ): a dot in the column where
    a step's edge is seen, or a riser's top (a lintel's bottom) with no tread (ceiling) showing above
    it, and a vertical line at a wall run's corner.
Counts the work done (items projected, item columns) for a native estimate.

    python3 examples/stellar/zonewalk.py [sheet.png] [anim.gif]
"""
import math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dungeon as D, model as M

W, H, F, NEAR = D.W, D.H, D.F / 2, D.NEAR          # F in whole pixels here
CXP, CYP = W / 2, H / 2
CELLS = D.CELLS


# ---------------------------------------------------------------- items
def items_of(cells):
    """Runs of cell boundaries with a height change: (axis, pos, a0, a1, low side heights, high side)."""
    unit = {}
    for (i, j), fc in cells.items():
        for ax, (ni, nj) in (("x", (i + 1, j)), ("z", (i, j + 1)), ("x", (i - 1, j)), ("z", (i, j - 1))):
            nb = cells.get((ni, nj))
            hi_side = (ni, nj) > (i, j) if ax == "x" else nj > j
            pos = max(i, ni) if ax == "x" else max(j, nj)
            along = j if ax == "x" else i
            lo, hi = (fc, nb) if hi_side else (nb, fc)
            if lo == hi: continue
            unit[(ax, pos, along)] = (lo, hi)
    runs, of_unit = [], {}
    for key in sorted(unit, key=lambda k: (k[0], k[1], k[2])):
        ax, pos, a = key
        r = runs[-1] if runs else None
        if r and r[0] == ax and r[1] == pos and r[3] == a and (r[4], r[5]) == unit[key]:
            r[3] = a + 1
        else:
            runs.append([ax, pos, a, a + 1, *unit[key]])
        of_unit[key] = len(runs) - 1
    return [tuple(r) for r in runs], of_unit


ITEMS, OF_UNIT = items_of(CELLS)


def ends(it):
    ax, pos, a0, a1 = it[:4]
    return ((pos, a0), (pos, a1)) if ax == "x" else ((a0, pos), (a1, pos))


# ---------------------------------------------------------------- zones and their lists
def zones_of(cells):
    """Rectangles (i0, j0, i1, j1) of cells with one floor and ceiling."""
    left, out = set(cells), []
    while left:
        i0, j0 = min(left, key=lambda t: (t[1], t[0])); h = cells[(i0, j0)]
        i1 = i0
        while (i1 + 1, j0) in left and cells[(i1 + 1, j0)] == h: i1 += 1
        j1 = j0
        while all((i, j1 + 1) in left and cells[(i, j1 + 1)] == h for i in range(i0, i1 + 1)): j1 += 1
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1): left.discard((i, j))
        out.append((i0, j0, i1, j1))
    return out


ZONES = zones_of(CELLS)
ZONE_OF = {(i, j): z for z, (i0, j0, i1, j1) in enumerate(ZONES) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)}


def cast(px, pz, ang):
    """Items crossed by a plan ray, in order, up to the first solid boundary."""
    dx, dz = math.sin(ang), math.cos(ang)
    i, j = int(math.floor(px)), int(math.floor(pz))
    si, sj = (1 if dx > 0 else -1), (1 if dz > 0 else -1)
    tdx = abs(1 / dx) if abs(dx) > 1e-12 else 1e30; tdz = abs(1 / dz) if abs(dz) > 1e-12 else 1e30
    tx = ((i + 1 - px) if dx > 0 else (px - i)) * tdx; tz = ((j + 1 - pz) if dz > 0 else (pz - j)) * tdz
    seq = []
    while True:
        if tx < tz:
            key = ("x", i + (1 if si > 0 else 0), j); i += si; tx += tdx
        else:
            key = ("z", j + (1 if sj > 0 else 0), i); j += sj; tz += tdz
        it = OF_UNIT.get(key)
        if it is not None and (not seq or seq[-1] != it): seq.append(it)
        if (i, j) not in CELLS: return seq
        here = CELLS[(i, j)]
        if len(seq) > 60: return seq


def build_list(z, step=0.25, rays=720):
    i0, j0, i1, j1 = ZONES[z]
    seen, before = set(), defaultdict(set)
    xs = np.arange(i0 + step / 2, i1 + 1, step); zs = np.arange(j0 + step / 2, j1 + 1, step)
    for px in xs:
        for pz in zs:
            for k in range(rays):
                seq = cast(px, pz, 2 * math.pi * (k + 0.5) / rays)
                seen.update(seq)
                for a, b in zip(seq, seq[1:]): before[a].add(b)
    # nearest first: Kahn's algorithm, ties by distance from the zone's centre
    cz = ((i0 + i1 + 1) / 2, (j0 + j1 + 1) / 2)
    def dist(it):
        (x0, z0), (x1, z1) = ends(ITEMS[it]); return math.hypot((x0 + x1) / 2 - cz[0], (z0 + z1) / 2 - cz[1])
    indeg = {it: 0 for it in seen}
    for a in seen:
        for b in before[a]:
            if b in indeg and b != a: indeg[b] += 1
    order, ready = [], sorted((it for it in seen if indeg[it] == 0), key=dist)
    while ready:
        a = ready.pop(0); order.append(a)
        for b in before[a]:
            if b in indeg and b != a:
                indeg[b] -= 1
                if indeg[b] == 0: ready.append(b); ready.sort(key=dist)
    cyc = len(seen) - len(order)
    if cyc: order += sorted((it for it in seen if it not in order), key=dist)   # reported; kept in
    return order, cyc


def lists():
    path = os.path.join(HERE, "__pycache__", "zonewalk_lists.npy")
    if not hasattr(lists, "L"):
        if os.path.exists(path) and os.path.getmtime(path) > os.path.getmtime(__file__):
            lists.L = list(np.load(path, allow_pickle=True))
        else:
            lists.L = [build_list(z) for z in range(len(ZONES))]
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.save(path, np.array(lists.L, dtype=object), allow_pickle=True)
    return lists.L


# ---------------------------------------------------------------- one frame, at run time
def coplanar_white(it, end):
    """White height ranges of the run continuing item it beyond its end (0 or 1), on the same line."""
    ax, pos, a0, a1, lo, hi = ITEMS[it]
    key = (ax, pos, a0 - 1) if end == 0 else (ax, pos, a1)
    nb = OF_UNIT.get(key)
    return nb


def white_ranges(front, back):
    """Heights of the wall faces seen from the front side."""
    fl, ce = front
    if back is None: return [(fl, ce)]
    out = []
    if back[0] > fl: out.append((fl, min(back[0], ce)))
    if back[1] < ce: out.append((max(back[1], fl), ce))
    return out


def render(t, stats=None):
    eye, R = D.camera(t)
    ex, ey, ez = eye
    z = ZONE_OF[(int(math.floor(ex)), int(math.floor(ez)))]
    order = lists()[z][0]
    top = np.zeros(W); bot = np.full(W, float(H))
    white = [[] for _ in range(W)]; dots = []            # white spans per column; black crease pixels
    rx, rz = R[0][0], R[0][2]; fx, fz = R[2][0], R[2][2]
    open_cols = W; nproj = ncols = 0
    for it in order:
        if open_cols == 0: break
        ax, pos, a0, a1, lo, hi = ITEMS[it]
        (x0, z0), (x1, z1) = ends(ITEMS[it])
        cam_low = (ex < pos) if ax == "x" else (ez < pos)
        front, back = (lo, hi) if cam_low else (hi, lo)
        if front is None: continue                        # seen from inside a wall
        nproj += 1
        P = [((x - ex) * rx + (zz - ez) * rz, (x - ex) * fx + (zz - ez) * fz) for x, zz in ((x0, z0), (x1, z1))]
        (va, wa), (vb, wb) = P
        if wa < NEAR and wb < NEAR: continue
        ta, tb = 0.0, 1.0
        if wa < NEAR: ta = (NEAR - wa) / (wb - wa)
        if wb < NEAR: tb = (NEAR - wa) / (wb - wa)
        A = (va + ta * (vb - va), wa + ta * (wb - wa)); B = (va + tb * (vb - va), wa + tb * (wb - wa))
        sa, sb = CXP + F * A[0] / A[1], CXP + F * B[0] / B[1]
        ia, ib = 1 / A[1], 1 / B[1]
        ends_true = (ta == 0.0, tb == 0.0 if False else tb == 1.0)
        if sa > sb: sa, sb, ia, ib = sb, sa, ib, ia; ends_true = ends_true[::-1]; flip = True
        else: flip = False
        if sb <= 0 or sa >= W or sb - sa < 1e-9: continue
        hs = {"fc": front[1], "ff": front[0]}
        if back is not None: hs["bc"] = back[1]; hs["bf"] = back[0]
        wr = white_ranges(front, back)
        # corner lines: at each true end, the white heights the run beyond it doesn't continue
        corner = {}
        for k, (sx, endi) in enumerate(((sa, 0 if not flip else 1), (sb, 1 if not flip else 0))):
            if not ends_true[k] or not (0 <= sx < W): continue
            nb = coplanar_white(it, endi)
            share = []
            if nb is not None:
                nit = ITEMS[nb]; nfront, nback = (nit[4], nit[5]) if cam_low else (nit[5], nit[4])
                if nfront is not None: share = white_ranges(nfront, nback)
            rngs = []
            for l, h in wr:
                cuts = [(l, h)]
                for sl, sh in share:
                    cuts = [p for (u, v) in cuts for p in ((u, min(v, sl)), (max(u, sh), v)) if p[1] > p[0]]
                rngs += cuts
            if rngs: corner[int(sx)] = rngs
        c0 = max(0, math.ceil(sa - 0.5)); c1 = min(W, math.ceil(sb - 0.5))
        for c in list(range(c0, c1)) + [c for c in corner if not c0 <= c < c1]:
            if top[c] >= bot[c]: continue
            u = (c + 0.5 - sa) / (sb - sa); u = min(1.0, max(0.0, u))
            iz = ia + u * (ib - ia)
            y = {k: CYP + F * (ey - h) * iz for k, h in hs.items()}
            tp, bt = top[c], bot[c]
            if c in corner:
                for l, h in corner[c]:
                    ya, yb = max(tp, CYP + F * (ey - h) * iz), min(bt, CYP + F * (ey - l) * iz)
                    for r in range(max(0, math.ceil(ya - 0.5)), min(H, math.ceil(yb - 0.5))): dots.append((c, r))
            if not c0 <= c < c1: continue
            ncols += 1
            for l, h in wr:
                ya, yb = max(tp, CYP + F * (ey - h) * iz), min(bt, CYP + F * (ey - l) * iz)
                if yb > ya: white[c].append((ya, yb))
            if back is None: nt, nbt = bt, bt
            else:
                if back[1] < front[1]:
                    nt = max(tp, y["bc"])
                    if back[1] <= ey and tp <= y["bc"] < bt: dots.append((c, int(y["bc"])))   # lintel's edge, no ceiling seen
                else:
                    nt = max(tp, y["fc"])
                    if back[1] > front[1] and tp <= y["fc"] < bt: dots.append((c, int(y["fc"])))
                if back[0] > front[0]:
                    nbt = min(bt, y["bf"])
                    if back[0] >= ey and tp <= y["bf"] < bt: dots.append((c, int(y["bf"])))   # riser's top, no tread seen
                else:
                    nbt = min(bt, y["ff"])
                    if back[0] < front[0] and tp <= y["ff"] < bt: dots.append((c, int(y["ff"])))
            top[c], bot[c] = nt, nbt
            if nt >= nbt: open_cols -= 1
    img = np.ones((H, W), bool)                          # True = black
    rows = np.arange(H) + 0.5
    for c in range(W):
        for ya, yb in white[c]: img[(rows >= ya) & (rows < yb), c] = False
    for c, r in dots:
        if 0 <= r < H: img[r, c] = True
    if stats is not None:
        stats.append((len(order), nproj, ncols))
    return img


if __name__ == "__main__":
    from PIL import Image
    L = lists()
    print(f"{len(ITEMS)} items, {len(ZONES)} zones; list lengths {min(len(o) for o, _ in L)}..{max(len(o) for o, _ in L)} "
          f"(total {sum(len(o) for o, _ in L)}), zones with a cycle {sum(1 for _, c in L if c)}")
    rec = [M.rasterise(p, e) for p, e in D.frames()]
    st, d_ref, d_rec, imgs = [], [], [], []
    for i in range(D.NF):
        img = render(i / D.NF, st); imgs.append(img)
        d_rec.append(int((img != rec[i]).sum()))
        if i % 10 == 0:
            ref = D.reference(i / D.NF)
            d_ref.append(int(((img & (ref < 0.1)) | (~img & (ref > 0.9))).sum()))
    st = np.array(st)
    print(f"list walked {st[:, 0].mean():.1f} (max {st[:, 0].max()}), items projected {st[:, 1].mean():.1f} (max {st[:, 1].max()}), "
          f"item columns {st[:, 2].mean():.0f} (max {st[:, 2].max()})")
    print(f"differ from the reference (sure pixels) {np.mean(d_ref):.1f} a frame (the recording: see dungeon.py); "
          f"from the recording {np.mean(d_rec):.1f} a frame (max {max(d_rec)} at {int(np.argmax(d_rec))})")
    if len(sys.argv) > 1:
        tiles = []
        for i in range(0, D.NF, D.NF // 8):
            tiles.append(np.vstack([np.pad(np.where(x, 30, 215).astype(np.uint8), 2, constant_values=255) for x in (imgs[i], rec[i])]))
        sheet = np.hstack(tiles)
        Image.fromarray(sheet).resize((sheet.shape[1] * 3, sheet.shape[0] * 3), Image.NEAREST).save(sys.argv[1])
    if len(sys.argv) > 2:
        g = [Image.fromarray(np.where(m, 35, 215).astype(np.uint8)).resize((288, 192), Image.NEAREST) for m in imgs]
        g[0].save(sys.argv[2], save_all=True, append_images=g[1:], duration=200, loop=0)
