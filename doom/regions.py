#!/usr/bin/env python3
"""Prototype: walls without casting. The map's wall faces are merged into straight segments; every
open cell gets a precomputed list of the faces visible from anywhere in it, sorted front to back.
Walls lie on grid lines and a viewer in a cell is wholly on one side of every grid line, so the
order is exact for the whole cell. A frame is then: cell = (py >> 8) * 16 + (px >> 8), walk the
list, project each face to its column range, fill the columns no nearer face has taken, stop when
all columns are taken.
Checked against the exact caster (nspan.cast) column by column; prints ROM and work estimates."""
import math, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nwalls as NW, rcast as RCS, nspan as S

GW, GH = 16, 9
_, ZM = NW.data_blobs()


def wall(cx, cy): return not (0 <= cx < GW and 0 <= cy < GH) or ZM[cy * GW + cx] == 0xFF


MERGE = os.environ.get("MERGE", "1") == "1"            # MERGE=0: one face per cell edge


def faces():
    """Merged faces: (axis, line, lo, hi, n). axis 0: on the line x = line, spanning y lo..hi;
    axis 1: y = line, spanning x. n: the side the open space is on (+1: larger coordinate)."""
    edges = {}
    for cy in range(GH):
        for cx in range(GW):
            if wall(cx, cy): continue
            if wall(cx - 1, cy): edges.setdefault((0, cx, +1), []).append(cy)
            if wall(cx + 1, cy): edges.setdefault((0, cx + 1, -1), []).append(cy)
            if wall(cx, cy - 1): edges.setdefault((1, cy, +1), []).append(cx)
            if wall(cx, cy + 1): edges.setdefault((1, cy + 1, -1), []).append(cx)
    out = []
    for (ax, line, n), ps in sorted(edges.items()):
        ps.sort(); lo = prev = ps[0]
        for p in ps[1:] + [None]:
            if p != prev + 1 or not MERGE:
                out.append((ax, line, lo, prev + 1, n))
                lo = p
            prev = p
    return out


F = faces()


def hit(f, ox, oy, dx, dy):
    """Ray (o + t d) against face f: t > 0 and the facing side, or None."""
    ax, line, lo, hi, n = f
    o, d, oo, dd = (ox, dx, oy, dy) if ax == 0 else (oy, dy, ox, dx)
    if d * n >= 0 or (o - line) * n <= 0: return None              # moving away, or behind the face
    t = (line - o) / d; p = oo + t * dd
    return t if lo <= p <= hi else None


def visible_from(cx, cy, pts=7, rays=720):
    """Dense sampling from points in the cell (a prototype's PVS): -> the faces seen first, and the
    occlusion pairs (a, b): one ray meets a and then b."""
    seen, pairs = set(), set()
    for i in range(pts):
        for j in range(pts):
            ox, oy = cx + (i + 0.5) / pts, cy + (j + 0.5) / pts
            for r in range(rays):
                a = 2 * math.pi * r / rays; dx, dy = math.cos(a), math.sin(a)
                hs = sorted((t, n) for n, f in enumerate(F) if (t := hit(f, ox, oy, dx, dy)) is not None)
                if not hs: continue
                seen.add(hs[0][1])
                for t, n in hs[1:]:
                    if t > hs[0][0] + 1e-9: pairs.add((hs[0][1], n))   # (not two faces meeting at the corner hit)
    return seen, pairs


def order(cx, cy, ids, pairs):
    """Front to back: a before b whenever some ray from the cell meets a, then b. With walls on grid
    lines this can't depend on where in the cell the viewer stands, so a cycle would be a bug."""
    ids = list(ids); succ = {a: [b for b in ids if (a, b) in pairs] for a in ids}
    indeg = {a: 0 for a in ids}
    for a in ids:
        for b in succ[a]: indeg[b] += 1
    ready = sorted(a for a in ids if indeg[a] == 0); out = []
    while ready:
        a = ready.pop(0); out.append(a)
        for b in succ[a]:
            indeg[b] -= 1
            if indeg[b] == 0: ready.append(b)
    assert len(out) == len(ids), f"cycle in cell {cx},{cy}"
    return out


def build():
    lists = {}
    for cy in range(GH):
        for cx in range(GW):
            if not wall(cx, cy): lists[cy * GW + cx] = order(cx, cy, *visible_from(cx, cy))
    return lists


def render(lists, px, py, k):
    """-> per column the face id, and the work: faces looked at, faces that drew."""
    ox, oy = px / 256, py / 256; W = len(RCS.log_tables(k))
    dirs = [RCS.ray(k, x) for x in range(W)]
    col = [None] * W; left = W; looked = drew = 0
    for i in lists[(py >> 8) * GW + (px >> 8)]:
        looked += 1; got = 0
        for x in range(W):
            if col[x] is None and hit(F[i], ox, oy, *dirs[x]) is not None: col[x] = i; got += 1
        drew += got > 0; left -= got
        if left == 0: break
    return col, looked, drew


def check(lists, px, py, k):
    """Columns whose face differs from the exact caster's."""
    col, looked, drew = render(lists, px, py, k)
    T = RCS.log_tables(k); bad = 0
    for x in range(len(T)):
        (ax, sg, D), cell, _ = S.cast(px, py, T, x, ZM)
        line = (px + sg * D) / 256 if ax == 0 else (py + sg * D) / 256
        f = F[col[x]] if col[x] is not None else None
        bad += f is None or f[0] != ax or abs(f[1] - line) > 1e-6 or f[4] != -sg
    return bad, looked, drew


if __name__ == "__main__":
    lists = build()
    nent = sum(len(v) for v in lists.values())
    print(f"{len(F)} faces ({"merged" if MERGE else "cell edges"}), {len(lists)} open cells; list entries {nent} "
          f"(mean {nent / len(lists):.1f}, max {max(len(v) for v in lists.values())})")
    views = [(549, 1096, k) for k in range(16)] + [(2176, 640, 3), (1251, 1914, 10)]
    rnd = random.Random(5); opens = list(lists)
    for _ in range(40):
        c = rnd.choice(opens); views.append(((c % GW) * 256 + rnd.randrange(20, 236), (c // GW) * 256 + rnd.randrange(20, 236), rnd.randrange(16)))
    tb = tl = td = mx = 0; cols = 0
    for px, py, k in views:
        b, l, d = check(lists, px, py, k); tb += b; tl += l; td += d; mx = max(mx, l); cols += len(RCS.log_tables(k))
    n = len(views)
    print(f"{n} views: columns differing from the exact caster {tb} of {cols}; "
          f"faces looked at per frame {tl / n:.1f} (max {mx}), faces drawn {td / n:.1f}")
