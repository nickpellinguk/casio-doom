#!/usr/bin/env python3
"""Costing a middle ground: freezoneinc's kept plan picture, with its recasts done by a portal walk in plan.

freezoneinccost found the incremental renderer 4.5-5x faster than the native one on steady frames, but its recasts
(rays, each walking the zones side by side) took the worst frame to 3.26M cycles. Here a recast interval (lo, hi)
is redone as the portal renderer does a window, in plan only (no Y, no drawing): from the eye's zone, each side
tested for facing, a facing side's angular extent compared against the window, an opening that overlaps entered
with the window narrowed to it, a wall that overlaps ending the stack there (a piece of the new picture). Vertex
directions are taken as given, as in freezoneinccost (vertex projection left out of both sides).

Unit costs from today's native profile (pose 238): a side entry with its facing test 350 (SIDE: 354 an entry),
a facing side's angle compare 300, a zone visit 600, a child window 700 (push and narrowing), a picture piece out
400. The rest (event tests bucketed, columns drawn by the span variant, faces and FINISH) as freezoneinccost.

    python3 examples/stellar/freezonemid.py
"""
import os, sys, math, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import freezoneinccost as IC, freezonestore as S
from freezonefacts import S_sides

SIDE_T, OVL, ZV, CH, OUT = 350, 300, 600, 700, 400
TAU = 2 * math.pi


class Mid(IC.Costed):
    def __init__(self):
        super().__init__()
        self.wins = []

    def build(self, eye, lo, hi):
        self.wins.append((lo, hi, tuple(eye)))
        return super().build(eye, lo, hi)

    def plan_walk(self, lo, hi, eye):
        """A portal walk in plan over directions lo .. hi: its counts priced."""
        span = (hi - lo) % TAU or TAU
        px, py = eye; vt = self.vt; c = dict(zones=0, sides=0, front=0, children=0, pieces=0)

        def walk(zi, a, w, came, depth):
            c["zones"] += 1
            for g in S_sides(vt, zi):
                c["sides"] += 1
                if g in came: continue
                x0, y0, x1, y1 = vt.seg[g]
                if (x1 - x0) * (py - y0) - (y1 - y0) * (px - x0) <= 0: continue
                c["front"] += 1
                t0, t1 = math.atan2(y0 - py, x0 - px), math.atan2(y1 - py, x1 - px)
                d = (t1 - t0) % TAU
                b, ww = ((t0, d) if d <= math.pi else (t1, TAU - d))
                b = (b - lo) % TAU
                for s in (b, b - TAU):                        # the side's extent against the window [a, a + w]
                    p0, p1 = max(s, a), min(s + ww, a + w)
                    if p1 <= p0: continue
                    if vt.kind[g] == 0 or self.far[g] == 0xFF: c["pieces"] += 1; continue
                    if depth < 40: c["children"] += 1; walk(self.far[g], p0, p1 - p0, self.twins[g], depth + 1)

        walk(self.zone_of(np.array(eye)), 0.0, span, set(), 0)
        return c["sides"] * SIDE_T + c["front"] * OVL + c["zones"] * ZV + c["children"] * CH + c["pieces"] * OUT, c


def main():
    S.CORNERS = S.CREASES = False
    m = Mid()
    P = [[int(v) for v in p] for p in json.load(open("/tmp/claude-0/e1/poses.json"))]
    rows = []
    for k, (px, py, a, z, E) in enumerate(P):
        prev = m.eye.copy() if m.eye is not None else None
        m.st = {}; m.rays = []; m.wins = []
        m.update((px / 16, py / 16), z)
        first = prev is None
        rays = 0 if first else sum(m.walk_cost(th, e) for th, e in m.rays)
        mid = 0 if first else sum(m.plan_walk(lo, hi, e)[0] for lo, hi, e in m.wins)
        buck = 0 if first else m.bucketed(prev, m.eye, {m.zone_of(prev), m.zone_of(m.eye)}) * IC.SIGN
        m.render(a, E)
        steps, edges, nsides, nent = m.frame(a, E)
        span = nsides * 4 * IC.DIV + nent * 400 + steps * 80 + edges * 40
        draw = 2 * m.st.get("faces", 0) * IC.TOG + IC.FINISH
        full = m.plan_walk(0.0, TAU, m.eye)[0]                # the whole picture redone by one walk
        sn, cs = IC.F.BSIN[a % IC.FI.NA] / 128, IC.F.BSIN[(a + IC.FI.NA // 4) % IC.FI.NA] / 128
        fl = math.hypot(sn, cs); fx, fy = sn / fl, cs / fl; rx, ry = fy, -fx      # as freezoneinccost.frame
        th = [math.atan2(fy + kk * ry, fx + kk * rx) for kk in ((0 - 768) / IC.FI.FOC, (1536 - 768) / IC.FI.FOC)]
        lo_, hi_ = (th[0], th[1]) if (th[1] - th[0]) % TAU < math.pi else (th[1], th[0])
        view = m.plan_walk(lo_ - 0.02, hi_ + 0.02, m.eye)[0]   # only the view cone (no event tests: nothing kept)
        rows.append(dict(steady=buck + span + draw, rays=rays, mid=mid, full=full, view=view - buck, nwin=len(m.wins)))
    R = {key: np.array([r[key] for r in rows[1:]], float) for key in rows[1]}
    worst_now = max(IC.NOW.values()) - IC.VERTS
    print("cycles a frame, vertex projection left out (walk poses 1..506):")
    for name, t in (("steady part only", R["steady"]), ("recast by rays (freezoneinccost)", R["steady"] + R["rays"]),
                    ("recast by plan portal walk", R["steady"] + R["mid"]),
                    ("whole picture by plan walk each frame", R["steady"] + R["full"]),
                    ("view cone walk each frame, no events", R["steady"] + R["view"])):
        w = int(np.argmax(t)) + 1
        print(f"  {name:38s} mean {t.mean():9,.0f}  90% {np.percentile(t, 90):9,.0f}  max {t.max():9,.0f} (pose {w})"
              f"  {worst_now / t.max():.2f}x the native worst")
    print(f"  plan walk recasts alone: mean {R['mid'].mean():,.0f}, max {R['mid'].max():,.0f};"
          f" whole-picture walk: mean {R['full'].mean():,.0f}, max {R['full'].max():,.0f}")
    print("slowest native poses (now, less vertex projection -> steady + plan-walk recast | whole-picture walk):")
    for q in IC.NOW:
        r = rows[q]
        print(f"  pose {q}: {IC.NOW[q] - IC.VERTS:,} -> {r['steady'] + r['mid']:,.0f} | {r['steady'] + r['full']:,.0f} | view cone {r['steady'] + r['view']:,.0f}"
              f"  (recast windows {r['nwin']})")


if __name__ == "__main__":
    main()
