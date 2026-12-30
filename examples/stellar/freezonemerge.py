#!/usr/bin/env python3
"""freezoneedge.py's renderer with each zone visited once: its windows merged.

freezoneedge walks depth first, so a zone seen through several openings is walked once per window: every side
of it projected, tested, cut and drawn again. Here every window into a zone is collected first and the zone
walked once, over all their spans. The zones are taken in an order in which a zone comes after every zone with
a facing opening into it (depth first from the camera's zone through facing openings, reverse post-order); a
window that arrives at a zone already walked (only where that order has a cycle) is walked at once, on its own,
as freezoneedge does. A window's pixels are disjoint from every other window's into the same zone, so drawing
does not depend on the order.

Each span carries its depth (the openings it came through), so the depth limit is freezoneedge's.

    python3 examples/stellar/freezonemerge.py [pose ...]     # pixels against freezoneedge, and the work saved
"""
import os, sys, json, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import freezonenative as F, freezoneint as FI, freezone as FZ
import freezoneedge as G
from freezoneedge import const, row, Frame, pieces, amax, amin

W, H, NEAR = FI.W, FI.H, FI.NEAR
MAXDEP = 8                                                    # freezoneedge's: children only below depth 8
# Experiments (the defaults: freezoneedge's output): a child window only below depth maxdep; child spans narrower
# than minw columns dropped; a zone's adjacent spans whose top and bottom lines continue each other (within tol,
# 1/16 pixel, at both ends) joined into one (join).
OPT = dict(maxdep=MAXDEP, minw=0, join=False, tol=8)


_STATIC = {}
def static_order(fmt, zb, offs, z0, zones=None):
    """The fixed order for camera zone z0, as the native build's ZORD (freezonenative.zone_orders)."""
    if not _STATIC:
        if zones is None: zones = F.load_level()[0]
        _STATIC.update(enumerate(F.zone_orders(zones, fmt, zb, offs)))
    return _STATIC[z0]


def render(fmt, zb, offs, z0, px, py, a, E, fr=None, parts=("lintel", "step", "crease"), order="topo", prepend=False):
    """order: "topo" (each zone once where the opening graph allows), "dfs" (freezoneedge's walk, for the
    counts)."""
    sb, verts, hts = fmt["sb"], fmt["verts"], fmt["hts"]
    sn, cs = F.BSIN[a % FI.NA], F.BSIN[(a + FI.NA // 4) % FI.NA]
    fr = fr or Frame()
    vc = {}; ends, starts = {}, {}; CR = []; pc = {}          # (wall pieces drawn, by last column, by first)
    MID = const(16 * H // 2)

    def vert(k):
        if k not in vc: vc[k] = F.byte_vert(*verts[k], px, py, sn, cs)
        return vc[k]

    def rec(g):
        b = sb[FZ.SIDE_BYTES * g:FZ.SIDE_BYTES * (g + 1)]
        return b[0] | b[1] << 8, b[2] | b[3] << 8, b[4]

    def facing(g):
        k0, k1, _ = rec(g); (vx0, vy0), (vx1, vy1) = verts[k0], verts[k1]
        return (16 * (vx1 - vx0)) * (py - 16 * vy0) - (16 * (vy1 - vy0)) * (px - 16 * vx0) >= 0

    def project(g):                                           # freezoneedge's, memoised (the native side cache)
        if g in pc: fr.n("projections repeated"); return pc[g]
        fr.n("projections")
        b = sb[FZ.SIDE_BYTES * g:FZ.SIDE_BYTES * (g + 1)]
        k0, k1, far = b[0] | b[1] << 8, b[2] | b[3] << 8, b[4]; run = b[5] | b[6] << 8; h = [hts[i] for i in b[7:15]]
        out = None
        if facing(g):
            (c0, z0_), (c1, z1) = vert(k0), vert(k1)
            h0, h1 = h[0:4], h[4:8]
            if not (z0_ < NEAR and z1 < NEAR):
                if z0_ < NEAR:
                    n, d = NEAR - z0_, z1 - z0_
                    c0 = c0 + (c1 - c0) * n // d; h0 = [16 * u + (16 * v - 16 * u) * n // d for u, v in zip(h0, h1)]; z0_ = NEAR
                    h1 = [16 * v for v in h1]
                elif z1 < NEAR:
                    n, d = NEAR - z1, z0_ - z1
                    c1 = c1 + (c0 - c1) * n // d; h1 = [16 * v + (16 * u - 16 * v) * n // d for u, v in zip(h0, h1)]; z1 = NEAR
                    h0 = [16 * u for u in h0]
                else:
                    h0 = [16 * u for u in h0]; h1 = [16 * v for v in h1]
                X0 = 768 + F.foc_div(c0, z0_); X1 = 768 + F.foc_div(c1, z1)
                Y0 = [512 + F.foc_div(E - u, z0_) for u in h0]; Y1 = [512 + F.foc_div(E - v, z1) for v in h1]
                if X0 > X1: X0, X1, Y0, Y1 = X1, X0, Y1, Y0
                k_lo = max(0, (X0 - 8 + 15) // 16); k_hi = min(W - 1, (X1 - 8 - 1) // 16)
                if not (X1 <= X0 or k_hi < k_lo):
                    out = far, run, k_lo, k_hi, [G.Line(X0, X1, Y0[i], Y1[i]) for i in range(4)]
        pc[g] = out
        return out

    want, held = {}, {}                                       # per column, corner lines' rows: asked for, drawn (bits)
    def flip(k, bits):                                        # column k, the rows in bits: two toggles per run of
        r = 0                                                 # rows, like a crease dot
        while bits >> r:
            if bits >> r & 1:
                r1 = r
                while bits >> r1 & 1: r1 += 1
                fr.tog(k, r, r1); fr.tog(k + 1, r, r1); r = r1
            else: r += 1

    def settle(k):                                            # column k draws what it asks for but its left
        while True:                                           # neighbour's rows (a wall one column wide: one
            now = want.get(k, 0) & ~held.get(k - 1, 0)        # line, not two side by side); then column k + 1
            if now == held.get(k, 0): return
            flip(k, now ^ held.get(k, 0)); held[k] = now; k += 1

    def corner(k, T0, B0, T1, B1):                            # a line in column k over the rows both walls cover
        lo_ = max(row(T0, k - 1), row(T1, k)); hi_ = min(row(B0, k - 1), row(B1, k))   # (T0, B0 the left wall's)
        if hi_ <= lo_: return
        fr.n("corners"); want[k] = want.get(k, 0) | ((1 << hi_) - (1 << lo_)); settle(k)

    def wall_piece(a_, b_, run, T, B):                        # a wall's piece: a corner where it meets another wall's
        if run != 0xFFFF:                                     # (a different run) at one of its ends
            for r2, T2, B2 in ends.get(a_ - 1, ()):
                if r2 != run and r2 != 0xFFFF: corner(a_, T2, B2, T, B)
            for r2, T2, B2 in starts.get(b_ + 1, ()):
                if r2 != run and r2 != 0xFFFF: corner(b_ + 1, T, B, T2, B2)
        ends.setdefault(b_, []).append((run, T, B)); starts.setdefault(a_, []).append((run, T, B))

    def sides(zi):
        o = offs[zi]
        return [int.from_bytes(zb[o + 1 + 2 * i:o + 3 + 2 * i], "little") for i in range(zb[o])]

    live = [0]
    def hold(k):                                              # spans held in the arena (20 bytes each, native)
        live[0] += k; fr.st["peak spans held"] = max(fr.st.get("peak spans held", 0), live[0])

    def join(win, zi):                                        # adjacent spans on continuing lines → one
        tol = OPT["tol"]; out = []
        for sp in sorted(win, key=lambda s_: s_[0]):
            if out:
                lo, hi, T, B, d = out[-1]
                same = lambda P, Q: max(abs(P.y(c) - Q.y(c)) for c in (lo, sp[1])) <= tol
                if sp[0] == hi + 1 and same(T, sp[2]) and same(B, sp[3]):
                    out[-1] = (lo, sp[1], T, B, min(d, sp[4])); fr.n("spans joined"); fr.n(("joins", zi)); continue
            out.append(sp)
        return out

    def visit(zi, win, emit):
        """Walk zone zi over the spans win (lo, hi, top, bottom, depth); each child window → emit(far, spans)."""
        if len(win) > 1: fr.n(("multi-span visits", zi))
        if OPT["join"]: win = join(win, zi)
        fr.n("visits"); fr.n("window spans", len(win))
        for g in sides(zi):
            fr.n("side tests")
            pr = project(g)
            if pr is None: continue
            far, run, kl, kh, (Lf, Lc, Lbf, Lbc) = pr
            if not any(max(lo, kl) <= min(hi, kh) for lo, hi, *_ in win): fr.n("outside the window"); continue
            fr.n("sides drawn")
            child = []
            for lo, hi, T, B, dep in win:
                lo, hi = max(lo, kl), min(hi, kh)
                if lo > hi: continue
                fr.n("stretches"); fr.n(f"stretches at depth {dep}")
                if far == 0xFF:
                    for a_, b_ in pieces(lo, hi, [T, B, Lf, Lc], fr):
                        m = (a_ + b_) / 2; t, bt = amax([T, Lc], m), amin([B, Lf], m)
                        fr.n("pieces")
                        if bt.y(m) > t.y(m): fr.face(a_, b_, t, bt)
                        wall_piece(a_, b_, run, t, bt)
                    continue
                ls = [T, B, Lf, Lc, Lbf, Lbc, MID]
                for a_, b_ in pieces(lo, hi, ls, fr):
                    m = (a_ + b_) / 2; fr.n("pieces")
                    t, bt, yf, yc, ybf, ybc = (L.y(m) for L in (T, B, Lf, Lc, Lbf, Lbc))
                    if ybc > yc and "lintel" in parts:
                        lt, lb = amax([T, Lc], m), amin([B, Lbc, Lf], m)
                        if lb.y(m) > lt.y(m): fr.face(a_, b_, lt, lb)
                    if ybf < yf and "step" in parts:
                        st, sbt = amax([T, Lbf, Lc], m), amin([B, Lf], m)
                        if sbt.y(m) > st.y(m): fr.face(a_, b_, st, sbt)
                    inw = lambda v: t <= v < bt
                    lines_ = []
                    if ybc > yc and inw(ybc) and ybc < yf and ybc >= 512: lines_.append(Lbc)
                    if not ybf < yf and ybf > yf and inw(yf): lines_.append(Lf)
                    if ybf < yf and ybf > yc and ybf <= 512 and inw(ybf): lines_.append(Lbf)
                    if ybc < yc and inw(yc): lines_.append(Lc)
                    for bit, L in ((1, Lf), (2, Lc)):
                        if run & bit and inw(L.y(m)): lines_.append(L)
                    for L in (lines_ if "crease" in parts else []):
                        for c in range(a_ + (a_ & 1), b_ + 1, 2): CR.append((L, c)); fr.n("crease dots")
                    ct, cb = amax([T, Lc, Lbc], m), amin([B, Lf, Lbf], m)
                    if cb.y(m) > ct.y(m) and dep < OPT["maxdep"]:    # the child: open pieces, merged on the same lines
                        if child and child[-1][2] is ct and child[-1][3] is cb and child[-1][1] == a_ - 1 and child[-1][4] == dep + 1:
                            child[-1] = (child[-1][0], b_, ct, cb, dep + 1)
                        else: child.append((a_, b_, ct, cb, dep + 1))
            if OPT["minw"]:
                for c in child:
                    if c[1] - c[0] + 1 < OPT["minw"]: fr.n("narrow spans dropped")
                child = [c for c in child if c[1] - c[0] + 1 >= OPT["minw"]]
            for c in child: fr.n(f"child spans {min(c[1] - c[0] + 1, 9)} wide")
            if far != 0xFF and child:
                fr.n("child windows"); fr.n("spans made", len(child))
                fr.st["max child spans"] = max(fr.st.get("max child spans", 0), len(child))
                fr.st["max depth"] = max(fr.st.get("max depth", 0), max(c[4] for c in child))
                emit(far, child)

    def dfs(zi, win):                                         # freezoneedge's walk
        hold(len(win)); visit(zi, win, dfs); hold(-len(win))

    root = [(0, W - 1, const(0), const(16 * H), 0)]
    if order == "dfs":
        dfs(z0, root)
    elif order == "static":
        # A fixed order per camera zone (ROM in a native build): reverse post-order of a depth-first search from it
        # through the openings facing its centroid, then every other zone. A window for a zone already walked
        # restarts the walk from that zone (the native loop: correct for any order, only slower).
        seq = static_order(fmt, zb, offs, z0)
        rank = {z: i for i, z in enumerate(seq)}
        pend, restart = {z0: list(root)}, [len(seq)]
        p = [0]
        def emit(far, spans):
            hold(len(spans)); pend[far] = spans + pend.get(far, [])
            if rank[far] <= p[0]: fr.n("late windows"); restart[0] = min(restart[0], rank[far])
        while p[0] < len(seq):
            zi = seq[p[0]]
            if zi in pend:
                win = pend.pop(zi); restart[0] = len(seq)
                visit(zi, win, emit); hold(-len(win))
                if restart[0] <= p[0]: p[0] = restart[0]; continue
            p[0] += 1
    elif order == "fifo":
        # First come, first walked: a zone's windows merged while it waits; one arriving after it was walked
        # waits again (a second visit).
        pend, queue, done = {z0: list(root)}, [z0], set()
        def emit(far, spans):
            if far not in pend:
                if far in done: fr.n("late windows")
                pend[far] = []; queue.append(far)
            pend[far].extend(spans); hold(len(spans))
        hold(1)
        while queue:
            zi = queue.pop(0); win = pend.pop(zi); done.add(zi)
            visit(zi, win, emit); hold(-len(win))
    else:
        # The order: reverse post-order of a depth-first search from the camera's zone through facing openings
        # ("topo"), or only those on screen ("screen": projected, as the walk will need most of them anyway).
        seen, post = set(), []
        def topo(zi):
            seen.add(zi); fr.n("order: zones")
            for g in sides(zi):
                _, _, far = rec(g)
                if far != 0xFF: fr.n("order: openings")
                if far != 0xFF and far not in seen:
                    fr.n("order: facing tests")
                    if (project(g) is not None) if order == "screen" else facing(g): topo(far)
            post.append(zi)
        topo(z0); rank = {z: i for i, z in enumerate(reversed(post))}
        pend, done = {z0: list(root)}, set()

        def emit(far, spans):
            hold(len(spans))
            if far in done or far not in rank: fr.n("late windows"); visit(far, spans, emit); hold(-len(spans))
            elif prepend: pend[far] = spans + pend.get(far, [])     # (the native chain: the newest block first)
            else: pend.setdefault(far, []).extend(spans)
        hold(1)
        for zi in sorted(rank, key=rank.get):
            if zi in pend:
                win = pend.pop(zi); done.add(zi)
                visit(zi, win, emit); hold(-len(win))
        assert not pend, pend

    for L, c in CR:
        r = min(H - 1, max(0, math.floor((L.y(c) + 8) / 16))); fr.tog(c, r, r + 1); fr.tog(c + 1, r, r + 1)
    img = np.logical_xor.accumulate(fr.D[:H, :W], axis=1)
    return img


if __name__ == "__main__":
    zones, sd, rn, outside, fmt, zb, offs = F.load_level()
    poses = [[int(v) for v in p] for p in json.load(open("/tmp/claude-0/e1/poses.json"))]
    idxs = [int(v) for v in sys.argv[1:]] or list(range(len(poses)))
    keys = ("visits", "side tests", "projections", "outside the window", "sides drawn", "window spans",
            "stretches", "pieces", "faces", "child windows", "late windows",
            "order: zones", "order: openings", "order: facing tests", "peak spans held")
    ORD = ("dfs", "topo", "screen", "fifo", "static")
    tot = {o: {} for o in ORD}; diffs = []; rows = []
    for i in idxs:
        px, py, a, z, E = poses[i]
        ref = G.render(fmt, zb, offs, z, px, py, a, E)
        st = {}
        for o in ORD:
            fr = Frame(); img = render(fmt, zb, offs, z, px, py, a, E, fr, order=o); st[o] = fr.st
            for k, v in fr.st.items(): tot[o][k] = tot[o].get(k, 0) + v
            if o != "dfs": d = int((img != ref).sum()); diffs.append((d, i))
            else: assert (img == ref).all(), i
        rows.append((st["dfs"].get("side tests", 0), i, st))
        if len(idxs) <= 20:
            print(f"pose {i:3d}: {d:3d} px off freezoneedge; " + ", ".join(
                f"{k} " + "/".join(str(st[o].get(k, 0)) for o in ORD) for k in keys))
    n = len(idxs)
    print(f"{n} poses: {sum(d for d, _ in diffs)} px off freezoneedge in all ({sum(1 for d, _ in diffs if d)} poses differ;"
          f" worst {sorted(diffs, reverse=True)[:5]})")
    print("per frame:" + " " * 13 + "".join(f"{o:>9s}" for o in ORD))
    for k in keys: print(f"  {k:20s} " + "".join(f"{tot[o].get(k, 0) / n:9.1f}" for o in ORD))
    if len(idxs) > 20:
        print("the heaviest 10 (side tests, depth first):")
        for t, i, st in sorted(rows, reverse=True)[:10]:
            print(f"  pose {i:3d}: " + ", ".join(f"{k} " + "/".join(str(st[o].get(k, 0)) for o in ORD) for k in keys))
