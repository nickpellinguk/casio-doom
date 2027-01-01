#!/usr/bin/env python3
"""How much of a frame could be stored instead of worked out: freezonemerge.py's walk (the native "static"
order), recording every decision it makes in symbolic form, and counting the distinct ones over sampled views.

A frame's decisions, with every number left out:
  per zone visit: each side's outcome (not drawn: away / behind / off screen; outside the window; drawn), in
  order; per drawn side and window span, the stretch's ends (which bounds it: the span's end or the side's), and
  per piece the lines that cut it (the crossing pairs, by line identity), the faces drawn (each by its top and
  bottom line), the creases and the child span (its lines).
A line's identity is (side, slot) or a screen constant: a symbolic program names lines, it holds no values.

What runtime work a stored program leaves: the projections of the sides it names, one divide per crossing it
names, the line values the faces need, and the drawing (edges, toggles, FINISH). What it removes: the walk,
side tests, window tests, pair tests that find no crossing, the choices of top and bottom, child-window
bookkeeping (in freezoneprof.py's groups: walk, SIDE's tests, near/guard, spans, PIECE0, child windows, PUSHI,
ZJOIN, most of creases).

Sharing is measured at three grains:
  frame  — the whole program, per camera zone (the stored-order design's own grain);
  visit  — a zone visit's program given the window it is entered with (its spans' line identities);
  side   — one drawn side's program given one window span (the stretch's pieces).
Each grain's count of distinct programs over the samples, and their bytes in a plain encoding, are an upper
bound on what a shared store would need; the counts' growth with more samples says whether they converge.

    python3 examples/stellar/freezonestore.py [samples per zone] [seed]       (default 200, 1)
    python3 examples/stellar/freezonestore.py check                           (the 507 walk poses: pixels)
"""
import os, sys, json, math, random, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import freezonenative as F, freezoneint as FI, freezone as FZ
import freezoneedge as G
import freezonemerge as M
from freezoneedge import const, row, Frame, amax, amin

W, H, NEAR = FI.W, FI.H, FI.NEAR


def ident(L):
    return L.side


def cuts_sym(lines, lo, hi, fr, rec):
    """freezoneedge.cuts, recording each crossing that cuts (the pair's identities) and the number of pair tests."""
    out = {}
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            p, q = lines[i], lines[j]
            if p is q: continue
            d0, d1 = p.y(lo) - q.y(lo), p.y(hi) - q.y(hi)
            fr.n("pair tests")
            if (d0 < 0) == (d1 < 0) or d0 == d1: continue
            fr.n("crossings")
            if CLIP == "frustum":                             # where the two lines meet (inside both bands)
                if p.k == q.k: continue
                X = (q.Y0 - p.Y0 + p.k * p.X0 - q.k * q.X0) / (p.k - q.k)
                inside = lambda L: (not isinstance(L, YLine)) or L.X0 - 1 <= X <= L.X1 + 1
                if not (inside(p) and inside(q)): continue           # they meet where one is off its band
                if abs(p.Y0 + p.k * (X - p.X0) - 512) >= YBAND - 1: continue  # (on the edge: a tie of clamps)
                c = (X - 8) / 16
            else: c = lo + d0 * (hi - lo) / (d0 - d1)
            k = math.floor(c) + 1
            if lo < k <= hi: out.setdefault(k, []).append((ident(p), ident(q)))
    ks = sorted(out)
    rec.append(("cuts", tuple(tuple(sorted(out[k], key=repr)) for k in ks)))
    return ks


def pieces_sym(lo, hi, lines, fr, rec):
    if PW is not None: PW[-1] += hi - lo + 1                   # (columns per visit, for freezonewin's costing)
    cs = cuts_sym(lines, lo, hi, fr, rec)
    ends = [lo] + cs + [hi + 1]
    return [(ends[i], ends[i + 1] - 1) for i in range(len(ends) - 1)]


VIS = None                                                    # a set: beyond the eye zone, only these sides (freezonechain)
WL = None                                                     # a list: each visit's window (lo, hi) columns (freezonevirt)
PW = None                                                     # a list: each visit's stretch columns (freezonewin)
TAGS = None                                                   # a list: each visit's eye-zone openings (freezonecache)
CORNERS = CREASES = True                                      # (off: comparing with renderers that draw neither)
CLIP = os.environ.get("CLIP", "near")                         # near: freezonemerge's (pixel-identical); frustum
KCLIP = 0.85                                                  # the frustum's sides: |c| <= KCLIP z (the screen: 0.8)


YBAND = int(os.environ.get("YBAND", "768"))                  # lines kept within |Y - 512| <= YBAND (1/16 px)


class YLine(G.Line):
    """A line clipped to the band |Y - 512| <= YBAND: its stored ends are the clipped ones (integers), so every
    stored value fits 16 bits; past them it holds the band's edge (it only has to say which side of the screen
    it is on there). Crossings are found where two lines meet (cuts_sym), never by interpolating clamped ends:
    a crossing with a window line is on the screen, so inside both lines' bands."""
    __slots__ = ()

    def y(self, c):
        return min(max(G.Line.y(self, c), 512 - YBAND), 512 + YBAND)


def band_line(X0, X1, Y0, Y1):
    lo, hi = 512 - YBAND, 512 + YBAND
    if X1 == X0: return YLine(X0, X0 + 1, min(max(Y0, lo), hi), min(max(Y0, lo), hi))
    k = (Y1 - Y0) / (X1 - X0)
    ta, tb = X0, X1                                           # the X range where the line is inside the band
    if k != 0:
        xa, xb = X0 + (lo - Y0) / k, X0 + (hi - Y0) / k
        ta, tb = max(ta, min(xa, xb)), min(tb, max(xa, xb))
    elif not lo <= Y0 <= hi:
        v = lo if Y0 < lo else hi; return YLine(X0, X1, v, v)
    if tb - ta < 1:                                           # wholly outside: flat at the edge it is beyond
        v = lo if (Y0 + Y1) / 2 < 512 else hi; return YLine(X0, X1, v, v)
    xa, xb = math.ceil(ta), math.floor(tb)
    if xb <= xa: xa, xb = math.floor(ta), math.ceil(tb)
    ya, yb = round(Y0 + k * (xa - X0)), round(Y0 + k * (xb - X0))
    return YLine(xa, xb, min(max(ya, lo), hi), min(max(yb, lo), hi))


def frustum(c0, z0, c1, z1):
    """The part t0..t1 of a view-space segment inside the wedge |c| <= KCLIP z (and z >= NEAR): each end then
    projects just past the screen's edge at most, so no screen coordinate is out of range of the true line's."""
    t0, t1 = 0.0, 1.0
    for f0, f1 in ((KCLIP * z0 - c0, KCLIP * z1 - c1), (KCLIP * z0 + c0, KCLIP * z1 + c1), (z0 - NEAR, z1 - NEAR)):
        if f0 < 0 and f1 < 0: return None
        if f0 < 0: t0 = max(t0, f0 / (f0 - f1))
        elif f1 < 0: t1 = min(t1, f0 / (f0 - f1))
    return (t0, t1) if t1 > t0 else None


def render(fmt, zb, offs, z0, px, py, a, E, fr=None):
    """freezonemerge.render(order="static"), every decision recorded. Returns (image, program) where program is
    a list of visits: (zone, entry window (its spans' line identities), [per side: (g, outcome, [stretches])])."""
    sb, verts, hts = fmt["sb"], fmt["verts"], fmt["hts"]
    sn, cs = F.BSIN[a % FI.NA], F.BSIN[(a + FI.NA // 4) % FI.NA]
    fr = fr or Frame()
    vc = {}; ends, starts = {}, {}; CR = []; pc = {}
    MID = const(16 * H // 2); MID.side = "MID"
    prog = []

    def vert(k):
        if k not in vc: vc[k] = F.byte_vert(*verts[k], px, py, sn, cs)
        return vc[k]

    def project(g):
        if g in pc: return pc[g]
        b = sb[FZ.SIDE_BYTES * g:FZ.SIDE_BYTES * (g + 1)]
        k0, k1, far = b[0] | b[1] << 8, b[2] | b[3] << 8, b[4]; run = b[5] | b[6] << 8; h = [hts[i] for i in b[7:15]]
        (vx0, vy0), (vx1, vy1) = verts[k0], verts[k1]
        out = "away"
        if (16 * (vx1 - vx0)) * (py - 16 * vy0) - (16 * (vy1 - vy0)) * (px - 16 * vx0) >= 0:
            (c0, z0_), (c1, z1) = vert(k0), vert(k1)
            h0, h1 = h[0:4], h[4:8]
            out = "behind"
            if CLIP == "frustum":
                fc = frustum(c0, z0_, c1, z1)
                if fc is not None:
                    t0, t1 = fc
                    pa = [(c0 + (c1 - c0) * t, z0_ + (z1 - z0_) * t, [16 * (u + (v - u) * t) for u, v in zip(h0, h1)])
                          for t in (t0, t1)]
                    (ca, za, ha), (cb, zb_, hb) = pa
                    X0 = 768 + round(FI.FOC * ca / za); X1 = 768 + round(FI.FOC * cb / zb_)
                    Y0 = [512 + round(FI.FOC * (E - u) / za) for u in ha]; Y1 = [512 + round(FI.FOC * (E - v) / zb_) for v in hb]
                    if X0 > X1: X0, X1, Y0, Y1 = X1, X0, Y1, Y0
                    k_lo = max(0, (X0 - 8 + 15) // 16); k_hi = min(W - 1, (X1 - 8 - 1) // 16)
                    out = "offscreen"
                    if not (X1 <= X0 or k_hi < k_lo):
                        ls = [band_line(X0, X1, Y0[i], Y1[i]) for i in range(4)]
                        for i, L in enumerate(ls): L.side, L.level = (g, i), None
                        out = far, run, k_lo, k_hi, ls
            elif not (z0_ < NEAR and z1 < NEAR):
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
                out = "offscreen"
                if not (X1 <= X0 or k_hi < k_lo):
                    ls = [G.Line(X0, X1, Y0[i], Y1[i]) for i in range(4)]
                    for i, L in enumerate(ls): L.side, L.level = (g, i), None
                    out = far, run, k_lo, k_hi, ls
        pc[g] = out
        return out

    def corner(k, T0, B0, T1, B1):
        if not CORNERS: return
        lo_ = max(row(T0, k - 1), row(T1, k)); hi_ = min(row(B0, k - 1), row(B1, k))
        if hi_ > lo_: fr.n("corners"); fr.tog(k, lo_, hi_); fr.tog(k + 1, lo_, hi_)

    def wall_piece(a_, b_, run, T, B):
        if run != 0xFFFF:
            for r2, T2, B2 in ends.get(a_ - 1, ()):
                if r2 != run and r2 != 0xFFFF: corner(a_, T2, B2, T, B)
            for r2, T2, B2 in starts.get(b_ + 1, ()):
                if r2 != run and r2 != 0xFFFF: corner(b_ + 1, T, B, T2, B2)
        ends[b_] = [(run, T, B)]; starts[a_] = [(run, T, B)]

    def sides(zi):
        o = offs[zi]
        return [int.from_bytes(zb[o + 1 + 2 * i:o + 3 + 2 * i], "little") for i in range(zb[o])]

    def visit(zi, win, emit):
        entry = tuple((ident(T), ident(B), dep) for lo, hi, T, B, dep in win)
        sv = []; prog.append((zi, entry, sv))
        if PW is not None: PW.append(0)
        if WL is not None: WL.append([(lo, hi) for lo, hi, *_ in win])
        if TAGS is not None: TAGS.append(frozenset(ptag.pop(zi, ())) if zi != z0 else frozenset())
        for g in sides(zi):
            if VIS is not None and zi != z0 and g not in VIS: sv.append((g, "skipped", ())); continue
            fr.n("side tests")
            pr = project(g)
            if isinstance(pr, str): sv.append((g, pr, ())); continue
            far, run, kl, kh, (Lf, Lc, Lbf, Lbc) = pr
            if not any(max(lo, kl) <= min(hi, kh) for lo, hi, *_ in win):
                fr.n("outside the window"); sv.append((g, "outside", ())); continue
            fr.n("sides drawn")
            sts = []; sv.append((g, "drawn", sts))
            child = []
            for si, (lo0, hi0, T, B, dep) in enumerate(win):
                lo, hi = max(lo0, kl), min(hi0, kh)
                if lo > hi: sts.append((si, "miss")); continue
                fr.n("stretches")
                rec = [("span", si, "side" if kl > lo0 else "span", "side" if kh < hi0 else "span")]
                if far == 0xFF:
                    for a_, b_ in pieces_sym(lo, hi, [T, B, Lf, Lc], fr, rec):
                        m = (a_ + b_) / 2; t, bt = amax([T, Lc], m), amin([B, Lf], m)
                        fr.n("pieces")
                        drawn = bt.y(m) > t.y(m)
                        if drawn: fr.face(a_, b_, t, bt)
                        rec.append(("wall", ident(t), ident(bt), drawn))
                        wall_piece(a_, b_, run, t, bt)
                    sts.append(tuple(rec)); continue
                ls = [T, B, Lf, Lc, Lbf, Lbc, MID]
                for a_, b_ in pieces_sym(lo, hi, ls, fr, rec):
                    m = (a_ + b_) / 2; fr.n("pieces")
                    t, bt, yf, yc, ybf, ybc = (L.y(m) for L in (T, B, Lf, Lc, Lbf, Lbc))
                    pc_ = ["open"]
                    if ybc > yc:
                        lt, lb = amax([T, Lc], m), amin([B, Lbc, Lf], m)
                        if lb.y(m) > lt.y(m): fr.face(a_, b_, lt, lb); pc_.append(("lintel", ident(lt), ident(lb)))
                    if ybf < yf:
                        st, sbt = amax([T, Lbf, Lc], m), amin([B, Lf], m)
                        if sbt.y(m) > st.y(m): fr.face(a_, b_, st, sbt); pc_.append(("step", ident(st), ident(sbt)))
                    inw = lambda v: t <= v < bt
                    lines_ = []
                    if ybc > yc and inw(ybc) and ybc < yf and ybc >= 512: lines_.append(Lbc)
                    if not ybf < yf and ybf > yf and inw(yf): lines_.append(Lf)
                    if ybf < yf and ybf > yc and ybf <= 512 and inw(ybf): lines_.append(Lbf)
                    if ybc < yc and inw(yc): lines_.append(Lc)
                    for bit, L in ((1, Lf), (2, Lc)):
                        if run & bit and inw(L.y(m)): lines_.append(L)
                    for L in (lines_ if CREASES else ()):
                        for c in range(a_ + (a_ & 1), b_ + 1, 2): CR.append((L, c)); fr.n("crease dots")
                    if lines_: pc_.append(("crease",) + tuple(ident(L) for L in lines_))
                    ct, cb = amax([T, Lc, Lbc], m), amin([B, Lf, Lbf], m)
                    if cb.y(m) > ct.y(m) and dep < M.OPT["maxdep"]:
                        pc_.append(("child", ident(ct), ident(cb)))
                        if child and child[-1][2] is ct and child[-1][3] is cb and child[-1][1] == a_ - 1 and child[-1][4] == dep + 1:
                            child[-1] = (child[-1][0], b_, ct, cb, dep + 1)
                        else: child.append((a_, b_, ct, cb, dep + 1))
                    rec.append(tuple(pc_))
                sts.append(tuple(rec))
            if far != 0xFF and child:
                fr.n("child windows")
                cur[0] = {g} if zi == z0 else TAGS[-1] if TAGS is not None else ()
                if TAGS is not None: tagv = TAGS[len(prog) - 1] if zi != z0 else frozenset({g})
                if TAGS is not None: ptag.setdefault(far, set()).update(tagv)
                emit(far, child)

    root = [(0, W - 1, const(0), const(16 * H), 0)]
    root[0][2].side, root[0][3].side = "TOP", "BOT"
    seq = M.static_order(fmt, zb, offs, z0)
    rank = {z: i for i, z in enumerate(seq)}
    pend, restart = {z0: list(root)}, [len(seq)]
    ptag = {}; cur = [()]
    p = [0]
    def emit(far, spans):
        pend[far] = spans + pend.get(far, [])
        if rank[far] <= p[0]: fr.n("late windows"); restart[0] = min(restart[0], rank[far])
    while p[0] < len(seq):
        zi = seq[p[0]]
        if zi in pend:
            win = pend.pop(zi); restart[0] = len(seq)
            visit(zi, win, emit)
            if restart[0] <= p[0]: p[0] = restart[0]; continue
        p[0] += 1

    for L, c in CR:
        r = min(H - 1, max(0, math.floor((L.y(c) + 8) / 16))); fr.tog(c, r, r + 1); fr.tog(c + 1, r, r + 1)
    img = np.logical_xor.accumulate(fr.D[:H, :W], axis=1)
    return img, prog


# ---------------------------------------------------------------- sampling
def point_in(poly, x, y):
    n = len(poly); s = None
    for i in range(n):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % n]
        c = (x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)
        if abs(c) < 1e-9: continue
        if s is None: s = c > 0
        elif (c > 0) != s: return False
    return True


def samples(zones, zi, n, rng, margin=8.0):
    """n views in zone zi: a point at least margin from its edges (none closer: the walk keeps its distance),
    any angle; the eye 41 above the floor (as the walk's poses)."""
    poly = zones[zi]["poly"]
    xs, ys = [v[0] for v in poly], [v[1] for v in poly]
    out = []; tries = 0
    while len(out) < n and tries < 200 * n:
        tries += 1
        x, y = rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys))
        if not point_in(poly, x, y): continue
        if any(seg_dist(x, y, poly[i], poly[(i + 1) % len(poly)]) < margin for i in range(len(poly))
               if is_wall(zones, zi, i)): continue
        px, py = round(16 * x), round(16 * y)
        E = round(16 * FZ.height(zones[zi]["floor"], px / 16, py / 16)) + 16 * 41
        out.append((px, py, rng.randrange(FI.NA), zi, E))
    return out


_WALLS = {}
def is_wall(zones, zi, i):
    return _WALLS.get((zi, i), True)


def seg_dist(x, y, p, q):
    (x0, y0), (x1, y1) = p, q
    dx, dy = x1 - x0, y1 - y0; L2 = dx * dx + dy * dy
    t = 0 if L2 == 0 else max(0, min(1, ((x - x0) * dx + (y - y0) * dy) / L2))
    return math.hypot(x - x0 - t * dx, y - y0 - t * dy)


# ---------------------------------------------------------------- the grains, and a plain encoding's bytes
def enc_bytes(x):
    """Bytes in a plain encoding: a line identity 1 byte (side numbers < 256 with the slot in 2 bits do not fit:
    side, slot = 2 bytes), a tag or count 1 byte."""
    if isinstance(x, tuple) and len(x) == 2 and isinstance(x[0], int) and isinstance(x[1], int): return 2
    if isinstance(x, (tuple, list)): return 1 + sum(enc_bytes(y) for y in x)
    return 1


def grains(prog):
    """frame: the whole program; visit: (zone, entry) -> its sides' program; side: (g, span lines) -> pieces."""
    frame = tuple((zi, entry, tuple((g, o, tuple(s)) for g, o, s in sv)) for zi, entry, sv in prog)
    visits, sidep = [], []
    for zi, entry, sv in prog:
        visits.append(((zi, entry), tuple((g, o, tuple(s)) for g, o, s in sv)))
        for g, o, sts in sv:
            if o != "drawn": continue
            for st in sts:
                if st[1] == "miss": continue
                si = st[0][1]
                sidep.append(((g, entry[si][:2]), st))
    return frame, visits, sidep


def main(nper, seed):
    zones, sd, rn, outside, fmt, zb, offs = F.load_level()
    for zi, s in enumerate(sd):                               # which zone edges are walls (for the margin)
        for i, t in enumerate(s): _WALLS[(zi, i)] = t[2] is None
    rng = random.Random(seed)
    frames = {}; visits = {}; sidep = {}
    stats = {}
    n = 0
    for zi in range(len(zones)):
        smp = samples(zones, zi, nper, rng); n += len(smp); frames.setdefault(zi, {})
        for k, (px, py, a, z, E) in enumerate(smp):
            fr = Frame()
            _, prog = render(fmt, zb, offs, z, px, py, a, E, fr)
            for kk, v in fr.st.items(): stats[kk] = stats.get(kk, 0) + v
            f, vs, ss = grains(prog)
            frames.setdefault(zi, {}).setdefault(f, 0); frames[zi][f] += 1
            for key, val in vs: visits.setdefault(key, set()).add(val)
            for key, val in ss: sidep.setdefault(key, set()).add(val)
        nf = sum(len(v) for v in frames.values()); nv = sum(len(v) for v in visits.values()); ns = sum(len(v) for v in sidep.values())
        print(f"zone {zi:2d}: {len(frames[zi]):4d} distinct frames of {len(smp)};  so far: frames {nf}, visit programs {nv}"
              f" ({len(visits)} entries), side programs {ns} ({len(sidep)} keys)", flush=True)
    fb = sum(enc_bytes(f) for v in frames.values() for f in v)
    vb = sum(enc_bytes(k) + sum(enc_bytes(p) for p in v) for k, v in visits.items())
    sb_ = sum(enc_bytes(k) + sum(enc_bytes(p) for p in v) for k, v in sidep.items())
    print(f"\n{n} samples. Plain-encoded bytes: frame grain {fb:,}; visit grain {vb:,}; side grain {sb_:,}")
    print("per frame (mean):", ", ".join(f"{k} {v / n:.1f}" for k, v in sorted(stats.items()) if not isinstance(k, tuple)))
    pickle.dump(dict(frames=frames, visits=visits, sidep=sidep, n=n, stats=stats),
                open(f"/tmp/claude-0/e1/store-{nper}-{seed}.pkl", "wb"))


def check():
    """The recorder's walk must draw exactly what freezonemerge's static order draws."""
    zones, sd, rn, outside, fmt, zb, offs = F.load_level()
    poses = [[int(v) for v in p] for p in json.load(open("/tmp/claude-0/e1/poses.json"))]
    bad = 0
    for i, (px, py, a, z, E) in enumerate(poses):
        ref = M.render(fmt, zb, offs, z, px, py, a, E, order="static")
        img, _ = render(fmt, zb, offs, z, px, py, a, E)
        bad += int((img != ref).any())
    print(f"{len(poses)} poses: {bad} differ from freezonemerge's static order")


if __name__ == "__main__" and sys.argv[1:2] != ["mayset"]:
    if sys.argv[1:2] == ["check"]: check()
    else: main(int(sys.argv[1]) if sys.argv[1:] else 200, int(sys.argv[2]) if sys.argv[2:] else 1)


# ---------------------------------------------------------------- may-sets: stored superset facts
def collect(zones, fmt, zb, offs, nper, seed):
    """Per sample: (camera zone, program, stats)."""
    rng = random.Random(seed); out = []
    for zi in range(len(zones)):
        for px, py, a, z, E in samples(zones, zi, nper, rng):
            fr = Frame(); _, prog = render(fmt, zb, offs, z, px, py, a, E, fr)
            out.append((z, prog, fr.st))
    return out


def facts(runs):
    """sides[(camera zone, zone)]: the sides ever drawn there; pairs[(g, T, B)]: the line pairs ever cutting."""
    sides, pairs = {}, {}
    for z0, prog, _ in runs:
        for zi, entry, sv in prog:
            s = sides.setdefault((z0, zi), set())
            for g, o, sts in sv:
                if o != "drawn": continue
                s.add(g)
                for st in sts:
                    if st[1] == "miss": continue
                    si = st[0][1]; key = (g,) + entry[si][:2]
                    p = pairs.setdefault(key, set())
                    for r in st:
                        if r[0] == "cuts":
                            for at in r[1]: p.update(at)
    return sides, pairs


def mayset(ntrain, ntest):
    zones, sd, rn, outside, fmt, zb, offs = F.load_level()
    for zi, s in enumerate(sd):
        for i, t in enumerate(s): _WALLS[(zi, i)] = t[2] is None
    for nt in sorted({ntrain // 8, ntrain // 4, ntrain // 2, ntrain}):
        sides, pairs = facts(collect(zones, fmt, zb, offs, nt, 1))
        test = collect(zones, fmt, zb, offs, ntest, 2)
        c = dict(st=0, sn=0, smiss=0, sunseen=0, pt=0, pn=0, pmiss=0, punseen=0, stretches=0)
        for z0, prog, st in test:
            c["st"] += st.get("side tests", 0); c["pt"] += st.get("pair tests", 0)
            for zi, entry, sv in prog:
                may = sides.get((z0, zi))
                if may is None: c["sunseen"] += 1; c["sn"] += len(sv)
                else: c["sn"] += len(may)
                for g, o, sts in sv:
                    if o != "drawn": continue
                    if may is not None and g not in may: c["smiss"] += 1
                    nl = 4 if fmt["sb"][FZ.SIDE_BYTES * g + 4] == 0xFF else 7
                    for s_ in sts:
                        if s_[1] == "miss": continue
                        c["stretches"] += 1
                        si = s_[0][1]; key = (g,) + entry[si][:2]; mp = pairs.get(key)
                        if mp is None: c["punseen"] += 1; c["pn"] += nl * (nl - 1) // 2; continue
                        got = {q for r in s_ if r[0] == "cuts" for at in r[1] for q in at}
                        c["pn"] += len(mp); c["pmiss"] += len(got - mp)
        n = len(test)
        nbytes = sum(len(v) for v in sides.values()) + 3 * len(sides) + sum(2 * len(v) for v in pairs.values()) + 4 * len(pairs)
        print(f"train {nt:4d}/zone: facts {len(sides)} zone pairs, {len(pairs)} stretch keys, ~{nbytes:,} bytes plain | "
              f"test {n} views/frame: side tests {c['st'] / n:.1f} -> {c['sn'] / n:.1f} (missed {c['smiss']}, unseen visits "
              f"{c['sunseen']}), pair tests {c['pt'] / n:.1f} -> {c['pn'] / n:.1f} (missed {c['pmiss']}, unseen keys "
              f"{c['punseen']} of {c['stretches']})", flush=True)


if __name__ == "__main__" and sys.argv[1:2] == ["mayset"]:
    mayset(int(sys.argv[2]), int(sys.argv[3]))
