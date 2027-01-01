#!/usr/bin/env python3
"""How much information a frame holds in plan: the visual-event cells of each zone, measured.

From an eye in plan, every direction meets a stack of sides: the openings it passes through that change height
(a step or a lintel: something is drawn there), up to the first wall. Around the full circle the stacks form a
cyclic sequence, changing at vertices' directions. That sequence (which walls and openings are seen in which
order, and what starts and ends each) only changes when the eye crosses a line through two vertices: a visual
event. Within a cell of those events the plan picture is fixed; only the break angles move, each a vertex's
projection. A renderer built on that would take, per frame: the projections, the cell, and the vertical
comparisons at openings (a step hiding the floor beyond); everything else stored per cell.

Measured by sampling: each zone covered by a grid of eyes (spacing h, at least MARGIN from walls, as the walk),
each eye's description found, and the distinct ones counted (a cell with a neighbour of the same description is
one). Refining h shows whether the counts converge (cells thinner than h can be missed).

Per zone: distinct descriptions, their stored bytes (a side id a byte, one more per stack), and the distinct
stacks (a dictionary would store each once, a description a byte per stack). Also: how many stack entries are
openings with a height change (the vertical part, not stored here).

    python3 examples/stellar/freezonecells.py [h ...]        (default 16 8 4)
"""
import os, sys, math, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import freezonenative as F, freezone as FZ
import freezonestore as S

MARGIN = 8.0
MINW = float(os.environ.get("MINW", "0"))                  # radians: intervals narrower are dropped (a column: 0.010 at the edge)


class Plan:
    def __init__(self):
        self.zones, self.sd, self.rn, self.outside, self.fmt, self.zb, self.offs = F.load_level()
        sb, verts, hts = self.fmt["sb"], self.fmt["verts"], self.fmt["hts"]
        n = len(sb) // FZ.SIDE_BYTES
        self.seg = np.zeros((n, 4)); self.kind = np.zeros(n, int)   # kind: 0 wall, 1 opening drawn, 2 invisible
        for g in range(n):
            b = sb[FZ.SIDE_BYTES * g:FZ.SIDE_BYTES * (g + 1)]
            k0, k1, far = b[0] | b[1] << 8, b[2] | b[3] << 8, b[4]
            h = [hts[i] for i in b[7:15]]
            self.seg[g] = (*verts[k0], *verts[k1])
            if far == 0xFF: self.kind[g] = 0
            else: self.kind[g] = 2 if (h[2] == h[0] and h[3] == h[1] and h[6] == h[4] and h[7] == h[5]) else 1
        self.vx = np.array(sorted({(float(x), float(y)) for x, y in verts}))
        for zi, s in enumerate(self.sd):
            for i, t in enumerate(s): S._WALLS[(zi, i)] = t[2] is None

    def describe(self, px, py):
        """The cyclic sequence of stacks around (px, py): a tuple of tuples of side ids (walls last)."""
        x0, y0, x1, y1 = self.seg.T
        front = (x1 - x0) * (py - y0) - (y1 - y0) * (px - x0) > 0
        ang = np.sort(np.unique(np.round(np.arctan2(self.vx[:, 1] - py, self.vx[:, 0] - px), 9)))
        mids = (ang + np.roll(ang, -1)) / 2; mids[-1] = (ang[-1] + ang[0] + 2 * math.pi) / 2
        dx, dy = np.cos(mids)[:, None], np.sin(mids)[:, None]                  # rays x sides
        ex, ey = (x1 - x0)[None, :], (y1 - y0)[None, :]
        den = dx * ey - dy * ex
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((x0 - px) * ey - (y0 - py) * ex) / den                          # along the ray
            u = ((x0 - px) * dy - (y0 - py) * dx) / den                          # along the side
        hit = (t > 1e-9) & (u >= 0) & (u <= 1) & front[None, :] & (self.kind != 2)[None, :]
        width = (np.roll(ang, -1) - ang) % (2 * math.pi)                          # each interval's angle
        out = []
        for r in range(len(mids)):
            if width[r] < MINW: continue                                        # narrower than a column: unseen
            idx = np.nonzero(hit[r])[0]
            order = idx[np.argsort(t[r, idx])]
            st = []
            for g in order:
                st.append(int(g))
                if self.kind[g] == 0: break
            st = tuple(st)
            if not out or out[-1] != st: out.append(st)
        if len(out) > 1 and out[0] == out[-1]: out.pop()
        k = min(range(len(out)), key=lambda i: out[i])                          # canonical rotation
        return tuple(out[k:] + out[:k])

    def grid(self, zi, h):
        poly = self.zones[zi]["poly"]
        xs, ys = [v[0] for v in poly], [v[1] for v in poly]
        out = []
        for x in np.arange(min(xs) + h / 2, max(xs), h):
            for y in np.arange(min(ys) + h / 2, max(ys), h):
                if not S.point_in(poly, x, y): continue
                if any(S.seg_dist(x, y, poly[i], poly[(i + 1) % len(poly)]) < MARGIN
                       for i in range(len(poly)) if S.is_wall(self.zones, zi, i)): continue
                out.append((x, y))
        return out


def main(hs):
    pl = Plan()
    print(f"{len(pl.zones)} zones, {len(pl.seg)} sides ({(pl.kind == 0).sum()} walls, {(pl.kind == 1).sum()} openings"
          f" with a height change, {(pl.kind == 2).sum()} invisible openings), {len(pl.vx)} vertices")
    for h in hs:
        tot_d = tot_b = tot_pts = 0; stacks = set(); allds = set(); mx = (0, None); vert = []
        rows = []
        for zi in range(len(pl.zones)):
            pts = pl.grid(zi, h); tot_pts += len(pts)
            ds = {}
            for x, y in pts:
                d = pl.describe(x, y); ds[d] = ds.get(d, 0) + 1
            b = sum(sum(len(s) + 1 for s in d) for d in ds)
            for d in ds:
                stacks.update(d); allds.add(d)
                vert.append(sum(1 for s in d for g in s if pl.kind[g] == 1))
            tot_d += len(ds); tot_b += b
            rows.append((zi, len(pts), len(ds), b))
            if len(ds) > mx[0]: mx = (len(ds), zi)
        dict_b = sum(len(s) + 1 for s in stacks) + sum(len(d) for d in allds)
        meanlen = np.mean([len(d) for d in allds])
        print(f"h = {h:4.1f}: {tot_pts:,} eyes; {tot_d:,} cells (distinct per zone; most {mx[0]} in zone {mx[1]}); "
              f"plain {tot_b:,} bytes; distinct stacks {len(stacks):,}, with a stack dictionary {dict_b:,} bytes; "
              f"mean {meanlen:.1f} stacks per description, {np.mean(vert):.1f} drawn-opening entries", flush=True)
        if h == hs[-1]:
            print("  per zone (eyes, cells, plain bytes):", " ".join(f"{z}:{n}/{c}/{b}" for z, n, c, b in rows))


if __name__ == "__main__" and sys.argv[1:2] not in (["events"], ["exact"], ["sizes"], ["vertical"]):
    main([float(v) for v in sys.argv[1:]] or [16.0, 8.0, 4.0])


def events(h):
    """Neighbouring grid eyes with different descriptions: how big the change is (stacks differing, by a diff of
    the two sequences), and which event lines (through two vertices that are sides' ends in either description)
    pass between them: the events that matter, per zone."""
    import difflib
    pl = Plan(); tot_ev = 0; edits = []; rows = []
    vid = {tuple(v): i for i, v in enumerate(pl.vx)}
    ends = lambda d: {vid[(float(pl.seg[g, 0]), float(pl.seg[g, 1]))] for s in d for g in s} | \
                     {vid[(float(pl.seg[g, 2]), float(pl.seg[g, 3]))] for s in d for g in s}
    for zi in range(len(pl.zones)):
        pts = pl.grid(zi, h); D = {p: pl.describe(*p) for p in pts}
        if not pts: rows.append((zi, 0, 0, 0)); continue
        mx, my = min(x for x, _ in pts), min(y for _, y in pts)
        key = {(round((x - mx) / h), round((y - my) / h)): (x, y) for x, y in pts}
        ev = set(); nd = 0
        for (i, j), p in key.items():
            for q in (key.get((i + 1, j)), key.get((i, j + 1))):
                if q is None or D[p] == D[q]: continue
                nd += 1
                sm = difflib.SequenceMatcher(a=D[p], b=D[q], autojunk=False)
                edits.append(sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal"))
                vs = sorted(ends(D[p]) | ends(D[q]))
                for a in range(len(vs)):
                    for b in range(a + 1, len(vs)):
                        (ax, ay), (bx, by) = pl.vx[vs[a]], pl.vx[vs[b]]
                        s1 = (bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax)
                        s2 = (bx - ax) * (q[1] - ay) - (by - ay) * (q[0] - ax)
                        if s1 * s2 < 0: ev.add((vs[a], vs[b]))
        rows.append((zi, len(pts), nd, len(ev))); tot_ev += len(ev)
    e = np.array(edits)
    print(f"h = {h}: event lines that matter, per zone: " + " ".join(f"{z}:{n}" for z, _, _, n in rows))
    print(f"  total {tot_ev:,}; per zone mean {tot_ev / len(rows):.0f}, most {max(r[3] for r in rows)}")
    print(f"  edits between neighbouring eyes (stacks changed): median {np.median(e):.0f}, mean {e.mean():.1f},"
          f" 90% {np.percentile(e, 90):.0f}, max {e.max()}  over {len(e):,} differing neighbour pairs")


if __name__ == "__main__" and sys.argv[1:2] == ["events"]:
    events(float(sys.argv[2]) if sys.argv[2:] else 8.0)


EVENTS = {}
KEEPALL = os.environ.get("KEEPALL") == "1"                   # keep every candidate line (not only checked ones)


def validate(h):
    """Every neighbouring pair of grid eyes with different pictures must have an event crossing between them."""
    pl = Plan(); bad = tot = 0; ex = []
    for zi in range(len(pl.zones)):
        pts = pl.grid(zi, h)
        if not pts: continue
        mx, my = min(x for x, _ in pts), min(y for _, y in pts)
        key = {(round((x - mx) / h), round((y - my) / h)): (x, y) for x, y in pts}
        D = {p: pl.describe(*p) for p in pts}
        evs = EVENTS.get(zi, [])
        for (i, j), p in key.items():
            for q in (key.get((i + 1, j)), key.get((i, j + 1))):
                if q is None or D[p] == D[q]: continue
                tot += 1
                ok = False
                for a, d, s0, s1, *_ in evs:
                    nx, ny = -d[1], d[0]
                    sp = nx * (p[0] - a[0]) + ny * (p[1] - a[1]); sq = nx * (q[0] - a[0]) + ny * (q[1] - a[1])
                    if sp * sq <= 0:
                        t = ((p[0] + q[0]) / 2 - a[0]) * d[0] + ((p[1] + q[1]) / 2 - a[1]) * d[1]
                        if s0 - h <= t <= s1 + h: ok = True; break
                if not ok:
                    bad += 1
                    if len(ex) < 5: ex.append((zi, p, q))
    print(f"neighbour pairs with different pictures: {tot:,}; with no event between them: {bad}" + (f"  e.g. {ex}" if ex else ""))


def exact_events():
    """Per zone, the visual events exactly: for vertices a (nearer) and b (farther), the part of the ray from b
    through a, beyond a, inside the zone, where the sight line to b past a is not blocked by a wall (strictly:
    touching a or b is not blocking). Each candidate then checked: pictures just either side of it, at three
    points along it; an event that matters changes the picture at one of them. Collinear vertex pairs on one line
    count once (the line's part in the zone)."""
    pl = Plan(); V = pl.vx; walls = pl.seg[pl.kind == 0]
    def blocked(p, q):
        for x0, y0, x1, y1 in walls:
            d1 = (q[0] - p[0]) * (y0 - p[1]) - (q[1] - p[1]) * (x0 - p[0])
            d2 = (q[0] - p[0]) * (y1 - p[1]) - (q[1] - p[1]) * (x1 - p[0])
            d3 = (x1 - x0) * (p[1] - y0) - (y1 - y0) * (p[0] - x0)
            d4 = (x1 - x0) * (q[1] - y0) - (y1 - y0) * (q[0] - x0)
            L1 = math.hypot(q[0] - p[0], q[1] - p[1]); L2 = math.hypot(x1 - x0, y1 - y0)
            d1, d2, d3, d4 = d1 / L1, d2 / L1, d3 / L2, d4 / L2           # distances: touching within 1e-6
            if min(abs(d1), abs(d2), abs(d3), abs(d4)) < 1e-6: continue
            if d1 * d2 < 0 and d3 * d4 < 0: return True
        return False
    rows = []; tot = tot_c = 0; per = {}
    for zi, z in enumerate(pl.zones):
        poly = [tuple(v) for v in z["poly"]]
        if len(poly) < 3: rows.append((zi, 0, 0)); continue
        n = len(poly); cx = sum(p[0] for p in poly) / n; cy = sum(p[1] for p in poly) / n
        hs = []
        for k in range(n):
            (x0, y0), (x1, y1) = poly[k], poly[(k + 1) % n]
            a_, b_ = y1 - y0, -(x1 - x0); c_ = a_ * x0 + b_ * y0
            if a_ * cx + b_ * cy > c_: a_, b_, c_ = -a_, -b_, -c_
            hs.append((a_, b_, c_))
        cand = 0; lines = {}
        for i in range(len(V)):
            for j in range(len(V)):
                if i == j: continue
                a, b = V[i], V[j]
                d = a - b; L = math.hypot(*d); d = d / L
                s0, s1 = 0.0, 1e7                             # eye = a + s d, inside: a_ x + b_ y <= c_
                for a_, b_, c_ in hs:
                    den = a_ * d[0] + b_ * d[1]; num = c_ - (a_ * a[0] + b_ * a[1])
                    if abs(den) < 1e-12:
                        if num < 0: s0, s1 = 1, 0
                        continue
                    t = num / den
                    if den > 0: s1 = min(s1, t)
                    else: s0 = max(s0, t)
                if s1 - s0 < 1e-6: continue
                e0 = a + s0 * d
                if blocked(e0, b): continue
                cand += 1
                # one line through collinear vertices: keyed by the line (direction, offset) and the interval
                nx, ny = -d[1], d[0]; off = nx * a[0] + ny * a[1]
                key = (round(math.atan2(d[1], d[0]), 6), round(off, 3))
                lines.setdefault(key, []).append((a, d, s0, s1, i, j))
        ev = 0
        for key, segs in lines.items():
            hit = False
            for a, d, s0, s1, *_ in segs:
                nrm = np.array([-d[1], d[0]])
                for f in (0.1, 0.3, 0.5, 0.7, 0.9):
                    e = a + (s0 + (min(s1, s0 + 5000) - s0) * f) * d
                    if pl.describe(*(e + 0.05 * nrm)) != pl.describe(*(e - 0.05 * nrm)): hit = True; break
                if hit: break
            ev += hit
            if hit or KEEPALL: EVENTS.setdefault(zi, []).extend(segs)    # (every pair's interval on the line)
        rows.append((zi, cand, ev)); tot += ev; tot_c += cand
        print(f"zone {zi:2d}: {cand:5d} candidate rays, {len(lines):5d} lines, {ev:4d} events that change the picture", flush=True)
    print(f"all zones: {tot_c:,} candidates, {tot:,} events (mean {tot / len(rows):.0f} a zone, most {max(r[2] for r in rows)})")


if __name__ == "__main__" and sys.argv[1:2] == ["exact"]:
    exact_events()
    if sys.argv[2:3] == ["validate"]: validate(8.0)


def edit_sizes():
    """Per event (exact_events' kept ones): the edit crossing it makes, at its middle: stacks changed and the
    bytes to store it (a side id a byte, one more per stack), plus 2 bytes for the event's two vertices."""
    import difflib
    pl = Plan(); st = []; by = []; lines = set()
    for zi, evs in EVENTS.items():
        for a, d, s0, s1, *_ in evs:
            e = a + (s0 + (min(s1, s0 + 5000) - s0) * 0.5) * d; n = np.array([-d[1], d[0]])
            A, B = pl.describe(*(e + 0.05 * n)), pl.describe(*(e - 0.05 * n))
            sm = difflib.SequenceMatcher(a=A, b=B, autojunk=False)
            ch = [(A[i1:i2], B[j1:j2]) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal"]
            st.append(sum(max(len(x), len(y)) for x, y in ch))
            by.append(2 + sum(sum(len(s) + 1 for s in y) + 1 for x, y in ch))
            lines.add((round(math.atan2(d[1], d[0]) % math.pi, 6), round(-d[1] * a[0] + d[0] * a[1], 3)))
    st, by = np.array(st), np.array(by)
    print(f"{len(st):,} event entries (one per vertex pair and zone; {len(lines):,} distinct lines): edit stacks mean"
          f" {st.mean():.1f}, median {np.median(st):.0f}, max {st.max()}; table {by.sum():,} bytes plain"
          f" (mean {by.mean():.1f} an event)")


if __name__ == "__main__" and sys.argv[1:2] == ["sizes"]:
    exact_events(); edit_sizes()


# ---------------------------------------------------------------- the vertical part: what a stack shows
ROW = 16 / 960                                                # a screen row, in elevation ((h - E) / distance)
ETOP = 512 / 960                                              # the screen's top and bottom, in elevation (centre)


class Vert(Plan):
    def __init__(self):
        super().__init__()
        sb, hts = self.fmt["sb"], self.fmt["hts"]
        self.h = np.array([[hts[i] for i in sb[FZ.SIDE_BYTES * g + 7:FZ.SIDE_BYTES * g + 15]]
                           for g in range(len(self.seg))], float)   # Lf, Lc, Lbf, Lbc at end 0; then at end 1

    def rays(self, px, py):
        """The intervals around (px, py): (angle lo, angle hi) and per sampled ray (one a column's angle) the hits
        along it: (side, distance, u along the side)."""
        x0, y0, x1, y1 = self.seg.T
        front = (x1 - x0) * (py - y0) - (y1 - y0) * (px - x0) > 0
        ang = np.sort(np.unique(np.round(np.arctan2(self.vx[:, 1] - py, self.vx[:, 0] - px), 9)))
        nxt = np.roll(ang, -1); nxt[-1] += 2 * math.pi
        out = []
        for lo, hi in zip(ang, nxt):
            k = max(1, int((hi - lo) / ROW))
            ths = lo + (hi - lo) * (np.arange(k) + 0.5) / k
            dx, dy = np.cos(ths)[:, None], np.sin(ths)[:, None]
            ex, ey = (x1 - x0)[None, :], (y1 - y0)[None, :]
            den = dx * ey - dy * ex
            with np.errstate(divide="ignore", invalid="ignore"):
                t = ((x0 - px) * ey - (y0 - py) * ex) / den
                u = ((x0 - px) * dy - (y0 - py) * dx) / den
            hit = (t > 1e-9) & (u >= 0) & (u <= 1) & front[None, :] & (self.kind != 2)[None, :]
            rs = []
            for r in range(k):
                idx = np.nonzero(hit[r])[0]; order = idx[np.argsort(t[r, idx])]
                hs = []
                for g in order:
                    hs.append((int(g), float(t[r, g]), float(u[r, g])))
                    if self.kind[g] == 0: break
                rs.append(hs)
            out.append(((lo, hi), rs))
        return out

    def column(self, hits, E):
        """The faces a ray shows, near to far: (side, "S" step / "L" lintel / "W" wall), each at least a row tall
        inside the window; and how many of its drawn openings show nothing (hidden, or no face)."""
        top, bot = ETOP, -ETOP                               # the window, in elevation
        faces = []; hidden = 0
        for g, t, u in hits:
            hh = self.h[g, :4] * (1 - u) + self.h[g, 4:] * u
            ef, ec, ebf, ebc = ((hh - E) / t)
            if self.kind[g] == 0:
                lo_, hi_ = max(bot, ef), min(top, ec)
                if hi_ - lo_ >= ROW: faces.append((g, "W"))
                break
            shown = False
            if ebf > ef:                                      # a step: from this floor up to the next
                lo_, hi_ = max(bot, ef), min(top, ebf)
                if hi_ - lo_ >= ROW: faces.append((g, "S")); shown = True
            if ebc < ec:                                      # a lintel: from the next ceiling up to this one
                lo_, hi_ = max(bot, ebc), min(top, ec)
                if hi_ - lo_ >= ROW: faces.append((g, "L")); shown = True
            hidden += not shown
            bot, top = max(bot, ef, ebf), min(top, ec, ebc)
            if top - bot < ROW:                               # closed: the rest of the stack is hidden
                break
        return tuple(faces), hidden

    def picture(self, px, py, E):
        """Per interval: its stack (plan) and the distinct vertical pictures over its columns."""
        out = []
        for (lo, hi), rs in self.rays(px, py):
            stack = tuple(g for g, _, _ in rs[0]) if rs else ()
            cols = [self.column(h, E) for h in rs]
            out.append((lo, hi, stack, cols))
        return out


def vertical():
    """Over the walk's poses: how much of each stack shows (faces against drawn openings, hidden ones); how many
    stacks change their vertical picture across their own columns (a vertical crossing inside the interval);
    and between consecutive poses, how many stacks (with the same plan stack) change their vertical picture."""
    vt = Vert()
    P = [[int(v) for v in p] for p in json.load(open("/tmp/claude-0/e1/poses.json"))]
    ent = shown = hid = 0; nst = varying = 0; ncol = 0; prev = None; chg = []; same_plan = []
    for k, (px, py, a, z, E) in enumerate(P):
        pic = vt.picture(px / 16, py / 16, E / 16)
        cur = {}
        for lo, hi, stack, cols in pic:
            if not stack: continue
            nst += 1; ncol += len(cols)
            ent += sum(1 for g in stack if vt.kind[g] == 1)
            shown += len(cols[len(cols) // 2][0]); hid += cols[len(cols) // 2][1]
            ds = {c[0] for c in cols}
            varying += len(ds) > 1
            cur[stack] = cur.get(stack, ()) + (tuple(sorted(ds)),)
        if prev is not None:
            common = set(cur) & set(prev)
            same_plan.append(len(common))
            chg.append(sum(1 for s in common if cur[s] != prev[s]))
        prev = cur
    n = len(P)
    print(f"{n} walk poses, per picture: {nst / n:.1f} stacks ({ncol / n:.0f} column rays), {ent / n:.1f} drawn-opening"
          f" entries, of which showing a face {(ent - hid) / n:.1f} and showing nothing {hid / n:.1f}"
          f" (faces shown at a stack's middle column, walls included: {shown / n:.1f})")
    print(f"stacks whose vertical picture changes across their own columns: {varying / n:.1f} of {nst / n:.1f} a picture")
    c = np.array(chg); sp = np.array(same_plan)
    print(f"between consecutive poses: of {sp.mean():.1f} stacks kept by the plan, {c.mean():.1f} change their vertical"
          f" picture (median {np.median(c):.0f}, 90% {np.percentile(c, 90):.0f}, max {c.max()})")


if __name__ == "__main__" and sys.argv[1:2] == ["vertical"]:
    vertical()
