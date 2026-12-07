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


# ================================================================ integer model of the projection
# A face's columns from its two endpoints: endpoint angle = octant + ATAN[log ratio] (logs: the
# game's ilog), relative to the view, then COLT[angle] = the first column at or right of it.
# Only integers and table reads; no per-column test.
import zfix as M


class Proj:
    def __init__(self, AU=4096, s=1, N=1024):
        self.AU, self.s, self.N = AU, s, N                          # angle units a turn, log >> s, ATAN size
        self.ATAN = [round(math.atan(2 ** (-((i << s) + (1 << s) / 2 - 0.5) / 256)) * AU / (2 * math.pi)) for i in range(N)]
        W = len(RCS.log_tables(0)); self.W = W
        th = [math.atan2(*RCS.ray(0, x)[::-1]) * AU / (2 * math.pi) for x in range(W)]   # (view 0: centre angle 0)
        self.F = int(max(abs(t) for t in th)) + 2
        self.COLT = [sum(t < r for t in th) for r in range(-self.F, self.F + 1)]       # 2F + 1 entries

    def angle(self, ex, ey):
        ax, ay = abs(ex), abs(ey); q = self.AU // 4
        lx, ly = NW.lgi(ax), NW.lgi(ay)
        if ax >= ay: t = self.ATAN[min((lx - ly) >> self.s, self.N - 1)]
        else: t = q - self.ATAN[min((ly - lx) >> self.s, self.N - 1)]
        if ex < 0: t = 2 * q - t
        if ey < 0: t = -t
        return t % self.AU

    def cols(self, f, px, py, k):
        """-> (first, last + 1) column ranges of face f."""
        ax, line, lo, hi, n = f
        e = [(line * 256 - px, lo * 256 - py), (line * 256 - px, hi * 256 - py)] if ax == 0 else \
            [(lo * 256 - px, line * 256 - py), (hi * 256 - px, line * 256 - py)]
        AU = self.AU; v = k * AU // 16
        r1, r2 = [(self.angle(*p) - v + AU // 2) % AU - AU // 2 for p in e]
        if (r2 - r1) % AU > AU // 2: r1, r2 = r2, r1
        sp = (r2 - r1) % AU; out = []
        for st in (r1, r1 - AU):
            a, b = max(st, -self.F), min(st + sp, self.F)
            if a < b:
                c0, c1 = self.COLT[a + self.F], self.COLT[b + self.F]
                if c0 < c1: out.append((c0, c1))
        return out


def render_int(lists, P, px, py, k):
    col = [None] * P.W; left = P.W; looked = 0
    for i in lists[(py >> 8) * GW + (px >> 8)]:
        looked += 1
        for c0, c1 in P.cols(F[i], px, py, k):
            for x in range(c0, c1):
                if col[x] is None: col[x] = i; left -= 1
        if left == 0: break
    return col, looked


def check_int(lists, P, views):
    bad = cols = 0
    for px, py, k in views:
        col, _ = render_int(lists, P, px, py, k); T = RCS.log_tables(k)
        for x in range(len(T)):
            (ax, sg, D), cell, _ = S.cast(px, py, T, x, ZM)
            line = (px + sg * D) / 256 if ax == 0 else (py + sg * D) / 256
            f = F[col[x]] if col[x] is not None else None
            bad += f is None or f[0] != ax or abs(f[1] - line) > 1e-6 or f[4] != -sg; cols += 1
    return bad, cols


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
    for AU, sh, NA in ((2048, 2, 512), (4096, 2, 512), (4096, 1, 768)):
        P = Proj(AU, sh, NA); b, c = check_int(lists, P, views)
        print(f"integer projection, {AU} angle units a turn, ATAN {NA} entries: columns differing {b} of {c}; "
              f"COLT {len(P.COLT)} bytes")
