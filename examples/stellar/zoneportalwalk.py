#!/usr/bin/env python3
"""The zone renderer with run-time visibility (Python prototype): a portal walk instead of the sector lists.

zonestep.py draws each (zone, view sector)'s precomputed tree (14.7KB for this level). Here each zone keeps only
its sides, and each opening the zone beyond (about 110 bytes); per frame, from the camera's zone:
  - a side facing away (the camera on its outer side: a sign test, no projection) is skipped, unless it is an
    opening with corner spans (then it draws only its corners: a door's jambs, whose walls all face away);
  - otherwise its ends' camera-space points (the cheap 8-byte add) are tested against the window's x range
    (one end behind: cut at the near plane first; both behind: skipped) before the full projection;
  - a projected side draws as in zonestep.py; an opening cuts the window and the walk goes into the zone beyond
    (the camera in the opening: the same window), up to an empty window;
  - corners: per (zone, vertex) the group of that zone's sides meeting there, with its merged spans
    (zonescreenxor.OWN), drawn by the first of them the walk processes; a line drawn already this frame (the
    same column and rows: two zones sharing a window, the camera in an opening) is not drawn again.
Built by rewriting zonestep.render's node loop (the side code is zonestep.py's own).

    RAMPS=1 python3 examples/stellar/zoneportalwalk.py      (against the sector lists: cost model, differences)
    RAMPS=0 python3 examples/stellar/zoneportalwalk.py truth (corner lines against dungeon.py's exact lines)
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zonestep as S, zoneint as M
_V = []; _D = []; _K = []
NZ = len(S.ZP.ZONES)
ZS = {z: S.parse(S.TREEB[z])[0][3] for z in range(NZ)}            # each zone's own sides
FAR = {}
GRP = {}                                                         # (g, end): the zone's sides at that corner, merged spans
import zonescreenxor as X_
_at = {}
for (z_, si), g_ in X_.PF.GID.items():
    for e_ in (0, 1): _at.setdefault((z_, S.SIDEP[g_][2 + e_]), []).append((g_, e_))
for ms_ in _at.values():
    ms_.sort(); sp_ = X_.OWN[ms_[0]]; key_ = ms_[0]
    for m_ in ms_: GRP[m_] = (key_, sp_)
INW = {}                                                         # side g: +1/-1, which side of its line is inside
for z in range(NZ):
    i0, j0, i1, j1 = S.ZP.ZONES[z]
    for g in ZS[z]:
        ax, pos = S.SIDEP[g][:2]
        INW[g] = 1 if pos == (i0 if ax == 0 else j0) else -1
for z in range(NZ):
    for o, d, g, sd in S.parse(S.TREEB[z]):
        if d == 1:
            fz = [zz for zz in range(NZ) if set(sd) <= set(ZS[zz])]
            assert len(fz) == 1, (z, g, fz); FAR[g] = fz[0]
_mem = {}
for m_, (k_, sp_) in GRP.items(): _mem.setdefault(k_, []).append(m_)
CK = {g_: g_ in FAR and any(GRP[(g_, e_)][1] for e_ in (0, 1)) for g_ in range(len(S.SIDEP))}   # facing away: an opening draws its corners
src = open(S.__file__).read(); body = "def render(" + src.split("def render(", 1)[1].split("\n# ----")[0]
a0 = body.index("    tb = SEC[(z0, sector(a))]"); a1 = body.index("    global LAST_TOG")
loop = body[a0:a1]
side = loop[loop.index("        for g in sides:\n"):loop.index("        o += 4 + n")]
side = side.replace("        for g in sides:\n", "        for g in ZS[z]:\n            _V.append((z, g, len(win)))\n")
pass
opn = '''
            if g in FAR and FAR[g] not in path and not (BF and not abs(2 * ((px if SIDEP[g][0] == 0 else pz)) - 512 * SIDEP[g][1]) < M.NEAR):
                ax, pos, E0, E1, a0_, a1_, hs, opn = SIDEP[g][:8]
                d, along = (2 * px - 512 * pos, pz) if ax == 0 else (2 * pz - 512 * pos, px)
                if abs(d) < M.NEAR and 256 * a0_ <= along <= 256 * a1_: cw = win
                elif p is None or p["X"][1] <= p["X"][0]: cw = None
                else: op("node"); cw = cut(*quad_cols(p, opn[0], opn[1]), win)
                _V.append(("op", g, len(cw or ()), abs(d), along, a0_, a1_, None if p is None else p["X"]))
                if cw: visit(FAR[g], cw, path + (FAR[g],))
                p = project(g)
'''
hdr = "        for g in ZS[z]:\n            _V.append((z, g, len(win)))\n"
assert side.startswith(hdr); hlen = len(hdr)
hdr += "            ax, pos = SIDEP[g][:2]\n            BF = INW[g] * ((px if ax == 0 else pz) - 256 * pos) <= 0\n            if BF: op(\"bf\")\n            if INW[g] * ((px if ax == 0 else pz) - 256 * pos) <= 0 and not CK[g] and not (g in FAR and FAR[g] not in path and abs(2 * (px if ax == 0 else pz) - 512 * pos) < M.NEAR): continue\n"
hdr += """            inop = g in FAR and FAR[g] not in path and abs(2 * (px if ax == 0 else pz) - 512 * pos) < M.NEAR
            if not inop:
                op("pretest"); E0, E1 = SIDEP[g][2:4]
                (c0, q0), (c1, q1) = M.corner(tabs, *E0), M.corner(tabs, *E1)
                if q0 <= M.NEAR and q1 <= M.NEAR: continue
                if (q0 > M.NEAR) != (q1 > M.NEAR):
                    op("pretest_clip"); t_ = (M.NEAR + 1 - q0) / (q1 - q0)
                    if q0 <= M.NEAR: c0, q0 = c0 + t_ * (c1 - c0), M.NEAR + 1
                    else: c1, q1 = c0 + t_ * (c1 - c0), M.NEAR + 1
                if True:
                    lb, rb = 16 * min(win) - 40 - M.X0, 16 * max(win) + 40 - M.X0
                    if 960 * c0 < lb * q0 and 960 * c1 < lb * q1: continue
                    if 960 * c0 > rb * q0 and 960 * c1 > rb * q1: continue
"""
opn = opn.replace("            if g in FAR", "            p = project(g)\n            if g in FAR")
new = '''    screen = {c: (0, 4 * H - 1) for c in range(W)}
    def visit(z, win, path):
''' + hdr + opn.strip("\n") + "\n" + side[hlen:].rstrip() + "\n" + '''
    op("node"); visit(z0, screen, (z0,))
'''
new = new.replace('            if p["X"][1] > p["X"][0]:\n', '            if not BF and p["X"][1] > p["X"][0] and col(p["X"][0]) < max(win) + 1 and col(p["X"][1]) > min(win):\n')
new = new.replace("                if not p[\"true\"][k]: continue", "                if not p[\"true\"][k]: continue")
new = new.replace("                for ht, lt in X.OWN[(g, p[\"orig\"][k])]:", "                key_, sp_ = GRP[(g, p[\"orig\"][k])]\n                if key_ in DONE: continue\n                DONE.add(key_)\n                for ht, lt in sp_:")
new = new.replace("    def visit(z, win, path):", "    DONE = set()\n    def FACING(h):\n        ax_, pos_ = SIDEP[h][:2]\n        return INW[h] * ((px if ax_ == 0 else pz) - 256 * pos_) > 0\n    def visit(z, win, path):")
new = new.replace("for ht, lt in sp_:", "for ht, lt in sp_:")
body = body[:a0] + new + body[a1:]
body = body.replace("if b_ > a_: T(cc, 4 * a_); T(cc, 4 * b_)", "if b_ > a_ and (cc, a_, b_) not in DONE: DONE.add((cc, a_, b_)); _K.append((cc, a_, b_)); T(cc, 4 * a_); T(cc, 4 * b_)")
body = body.replace("def T(c, v): tog[","def T(c, v): _D.append((_C[0], c, v)); tog[").replace("            p = project(g)\n","            p = project(g); _C[0] = g\n")
g = vars(S).copy(); g.update(_K=_K, CK=CK, GRP=GRP, INW=INW, ZS=ZS, FAR=FAR, _V=_V, _D=_D, _C=[None]); exec(compile(body.replace("def render(", "def render_dyn(", 1), "dyn", "exec"), g)
render_dyn = g["render_dyn"]
def corner_truth():
    """Corner-line pixels missed and spurious (within a column) against dungeon.py's exact DOUBLE vertical edges,
    for the sector lists and for this walk (the stepped level: dungeon.py's exact renderer has no ramps)."""
    import numpy as np, dungeon as D
    W, H = M.W, M.H
    src = open(S.__file__).read(); body = "def render(" + src.split("def render(", 1)[1].split("\n# ----")[0]
    body = body.replace("if b_ > a_: T(cc, 4 * a_); T(cc, 4 * b_)", "if b_ > a_: _K.append((cc, a_, b_)); T(cc, 4 * a_); T(cc, 4 * b_)")
    g = vars(S).copy(); KT = []; g.update(_K=KT); exec(compile(body, "r", "exec"), g); tree = g["render"]
    def lit(K):
        t = np.zeros((H + 1, W), bool)
        for cc, a, b in K: t[a, cc] ^= True; t[b, cc] ^= True
        return np.logical_xor.accumulate(t[:H], axis=0)
    def truth(t):
        pts, edges = D.scene(t); m = np.zeros((H, W), bool)
        for a, b, st in edges:
            (x0, y0), (x1, y1) = pts[a], pts[b]
            if st != D.DOUBLE or abs(x0 - x1) > 0.5: continue
            c = int((x0 + x1) / 4)
            if 0 <= c < W: r0, r1 = sorted((y0 / 2, y1 / 2)); m[max(0, round(r0)):min(H, round(r1)), c] = True
        return m
    def score(L, T):
        near = lambda X: X | np.roll(X, 1, 1) | np.roll(X, -1, 1)
        return np.array([(T & ~near(L)).sum(), (L & ~near(T)).sum()])
    SEC = S.sectors(); a = b = 0
    for i in range(D.NF if False else 80):
        t = i / 80; p = M.pose(t); T = truth(t)
        KT.clear(); tree(*p, SEC); a = a + score(lit(KT), T)
        _K.clear(); render_dyn(*p, SEC); b = b + score(lit(_K), T)
    print(f"corner-line pixels over 80 frames, missed / spurious: sector lists {a[0]} / {a[1]}, portal walk {b[0]} / {b[1]}")


if __name__ == "__main__" and sys.argv[1:] == ["truth"]: corner_truth()
elif __name__ == "__main__":
    S.COST["pretest"] = 500; S.COST["pretest_clip"] = 1500
    SEC = S.sectors(); bad = 0; ref = new_ = 0; w = [0, 0]; worst = None
    for i in range(80):
        p = M.pose(i / 80)
        A = S.render(*p, SEC); ca = sum(S.price(dict(S.OPS)).values())
        B = render_dyn(*p, SEC); cb = sum(S.price(dict(S.OPS)).values())
        bad += int((A != B).any()); ref += ca; new_ += cb
        if cb - ca > (worst or (0,))[0]: worst = (cb - ca, i / 80)
        w = [max(w[0], ca), max(w[1], cb)]
    print(f"frames differing {bad}/80; modelled mean {ref/80/1000:.0f}k -> {new_/80/1000:.0f}k, worst {w[0]/1000:.0f}k -> {w[1]/1000:.0f}k; biggest rise {worst}")
    print("data: zone side lists", sum(len(v) + 1 for v in ZS.values()), "bytes; far zones", len(FAR))
