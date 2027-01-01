#!/usr/bin/env python3
"""Costing the incremental picture renderer (freezoneinc) for the NM-320, from the native profile's unit costs.

Counts taken from the model on the 507-pose walk, priced with the per-operation cycles measured on the native
renderer's four slowest poses (freezoneprof / mapprof): LOG 210, EXP 152, MUL 706, a division (LOG, LOG, EXP)
572. Vertex projection is left out of both sides (a separate issue: VERT, PROJX/PROJY, 107k on the slowest poses).

Per frame:
  events   each test is a sign of a x + b y - c: two MULs and an add (1,500). Tested: all the zone's events
           (naive), or those in the 32-unit tiles the path touches (bucketed).
  recast   each recast ray walks zones: per zone it passes, a side test per side (1,500) until the exit, then the
           stack's depths: a division per side met (572).
  columns  per column per stack step: the depth by one LOG of a linear denominator, the visible edges by an EXP
           each (about 2.5), window compares (150): per-column variant.
           span variant: per visible side once a frame, a division per height (4 x 572); per interval and stack
           entry a setup (400); per column per step the edges stepped by adding (2.5 x 40) and compared (80).
  faces    2 row toggles per face column (50 each), as the bit-table XOR; FINISH (integrate and LCD) as now, 28.7k.

    python3 examples/stellar/freezoneinccost.py
"""
import os, sys, math, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import freezoneinc as I, freezonestore as S, freezoneint as FI, freezonenative as F

DIV, LOG, EXP = 572, 210, 152
SIGN = 1500; TOG = 50; FINISH = 28_728
NOW = {237: 1_831_646, 238: 1_847_510, 74: 1_369_638, 35: 1_566_172}; VERTS = 107_632
TILE = 32


class Costed(I.Inc):
    def __init__(self):
        super().__init__()
        self.rays = []
        self.tiles = {}                                  # zone -> tile -> events touching it
        for zi, evs in self.events.items():
            for e in evs:
                a, d, s0, s1 = e[:4]; L = min(s1, s0 + 5000)
                for t in np.arange(s0, L + 1, TILE / 4):
                    p = a + t * d; self.tiles.setdefault(zi, {}).setdefault((int(p[0] // TILE), int(p[1] // TILE)), set()).add(id(e))

    def stack_at(self, theta, eye):
        self.rays.append((theta, tuple(eye)))
        return super().stack_at(theta, eye)

    def walk_cost(self, theta, eye):
        """A ray's zone walk: side tests until it leaves each zone; a depth division per drawn side met."""
        zi = self.zone_of(eye); tests = 0; divs = 0; px, py = eye; tmin = 1e-9; self.n("walks")
        dx, dy = math.cos(theta), math.sin(theta)
        for _ in range(64):
            best = None
            for g in I.S_sides(self.vt, zi):
                tests += 1
                x0, y0, x1, y1 = self.vt.seg[g]
                den = dx * (y1 - y0) - dy * (x1 - x0)
                if abs(den) < 1e-12: continue
                t = ((x0 - px) * (y1 - y0) - (y0 - py) * (x1 - x0)) / den
                u = ((x0 - px) * dy - (y0 - py) * dx) / den
                if t > tmin and -1e-9 <= u <= 1 + 1e-9 and (best is None or t < best[0]): best = (t, g)
            if best is None: break
            tmin, g = best[0] + 1e-9, best[1]
            if self.vt.kind[g] != 2: divs += 1
            if self.far[g] == 0xFF: break
            zi = self.far[g]
        return tests * SIGN + divs * DIV

    def bucketed(self, p, q, zones):
        ids = set()
        for t in np.linspace(0, 1, 5):
            x = p + (q - p) * t
            for zi in zones:
                for ox in (-1, 0, 1):
                    for oy in (-1, 0, 1):
                        ids |= self.tiles.get(zi, {}).get((int(x[0] // TILE) + ox, int(x[1] // TILE) + oy), set())
        return len(ids)

    def frame(self, a, E):
        """Counts for the columns: steps, visible edges, face columns; visible sides; interval entries on screen."""
        vt = self.vt; ex, ey = self.eye
        sn, cs = F.BSIN[a % FI.NA] / 128, F.BSIN[(a + FI.NA // 4) % FI.NA] / 128
        fl = math.hypot(sn, cs); fx, fy = sn / fl, cs / fl; rx, ry = fy, -fx
        angs = [self.ang(v) for v, _ in self.pic]; order = np.argsort(angs)
        sa = [angs[i] for i in order]; ss = [self.pic[i][1] for i in order]
        steps = edges = 0; sides = set(); entries = set()
        for c in range(I.W):
            k = (16 * c + 8 - 768) / FI.FOC; th = math.atan2(fy + k * ry, fx + k * rx)
            i = int(np.searchsorted(sa, th, side="right")) - 1; stack = ss[i % len(ss)]
            for n_, g in enumerate(stack):
                steps += 1; sides.add(g); entries.add((i % len(ss), n_))
                edges += 2 if vt.kind[g] == 0 else 2.5
        return steps, edges, len(sides), len(entries)


def main():
    S.CORNERS = S.CREASES = False
    inc = Costed(); vt = inc.vt
    P = [[int(v) for v in p] for p in json.load(open("/tmp/claude-0/e1/poses.json"))]
    rows = []
    for k, (px, py, a, z, E) in enumerate(P):
        prev = inc.eye.copy() if inc.eye is not None else None
        inc.st = {}; inc.rays = []
        inc.update((px / 16, py / 16), z)
        first = prev is None
        costs = [] if first else [inc.walk_cost(th, e) for th, e in inc.rays]
        recast = sum(costs)
        smart = int(np.mean(costs) * inc.st.get("intervals recomputed", 0)) if costs else 0   # a ray per interval
        zones = {inc.zone_of(prev), inc.zone_of(inc.eye)} if not first else set()
        naive = inc.st.get("event tests", 0); buck = 0 if first else inc.bucketed(prev, inc.eye, zones)
        inc.render(a, E)
        steps, edges, nsides, nent = inc.frame(a, E)
        faces = inc.st.get("faces", 0)
        col = steps * (LOG + 150) + edges * EXP
        span = nsides * 4 * DIV + nent * 400 + steps * 80 + edges * 40
        draw = 2 * faces * TOG + FINISH
        rows.append(dict(k=k, ev_naive=naive * SIGN, ev_buck=buck * SIGN, recast=recast, col=col, span=span,
                         draw=draw, rays=len(inc.rays), tests=buck, smart=smart))
    R = {key: np.array([r[key] for r in rows[1:]]) for key in rows[1]}
    print("cycles a frame (vertex projection left out), walk poses 1..506:")
    for key in ("ev_naive", "ev_buck", "recast", "smart", "col", "span", "draw"):
        v = R[key]; print(f"  {key:9s} mean {v.mean():9,.0f}  90% {np.percentile(v, 90):9,.0f}  max {v.max():9,.0f}")
    tot_col = R["ev_buck"] + R["recast"] + R["col"] + R["draw"]
    tot_span = R["ev_buck"] + R["recast"] + R["span"] + R["draw"]
    for name, t in (("per-column", tot_col), ("span", tot_span)):
        w = int(np.argmax(t)) + 1
        print(f"total, {name:10s}: mean {t.mean():9,.0f}  90% {np.percentile(t, 90):9,.0f}  max {t.max():9,.0f} (pose {w}:"
              f" recast {rows[w]['recast']:,}, {rows[w]['rays']} rays)")
    print(f"bucketed event tests: mean {R['tests'].mean():.0f}, max {R['tests'].max()}")
    print("slowest native poses (now, less vertex projection -> span variant, steady part | with its recast):")
    for q in NOW:
        r = rows[q]; steady = r["ev_buck"] + r["span"] + r["draw"]
        print(f"  pose {q}: {NOW[q] - VERTS:,} -> {steady:,.0f} | {steady + r['recast']:,.0f}"
              f"  ({(NOW[q] - VERTS) / (steady + r['recast']):.2f}x)")
    worst_now = max(NOW.values()) - VERTS
    t = R["ev_buck"] + R["smart"] + R["span"] + R["draw"]; w = int(np.argmax(t)) + 1
    print(f"total, span with a ray per recast interval: mean {t.mean():,.0f}  90% {np.percentile(t, 90):,.0f}  max {t.max():,.0f}"
          f" (pose {w}: {rows[w]['smart']:,} recast); over 0.55 of the native worst: {(t > 0.55 * (max(NOW.values()) - VERTS)).sum()} frames")
    for q in NOW: print(f"  pose {q}: {rows[q]['ev_buck'] + rows[q]['span'] + rows[q]['draw'] + rows[q]['smart']:,.0f}")
    t = tot_span; print(f"worst frame, span variant: {t.max():,.0f} against the native worst {worst_now:,}"
                        f" ({worst_now / t.max():.2f}x); frames over half the native worst: {(t > worst_now / 2).sum()}")
    np.save("/tmp/claude-0/s/392689776071/scratchpad/inccost.npy", np.array([tot_span, R["recast"]]))


if __name__ == "__main__":
    main()
