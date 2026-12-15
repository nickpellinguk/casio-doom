"""Layered C128 (VIC-II, PAL) Rick: bitmap detail, hires edge sprites, multicolour colour underneath.

Three layers per frame, back to front as the VIC-II draws them:
  * multicolour sprites with sprite-behind-background priority: Rick's colour. They show only through the
    bitmap's paper (0) pixels, so they never need black: shared 01 light red (skin), shared 11 the frame's
    commonest other colour, 10 the sprite's own.
  * the hires bitmap. Cells wholly inside Rick are rewritten: ink black for his detail lines, paper his commonest
    fill colour there (so flat areas need no sprite at all). Cells on his edge keep the backdrop's pixels outside
    him (blue ink on white) and are cleared under him, so the sprites behind show through.
  * hires sprites (one colour, 1-px pixels) in front: black outline and detail in the edge cells, where the ink
    belongs to the backdrop. Lower sprite numbers than the multicolour ones, so they win where they overlap.
Never more than 8 sprites on a raster line, with 2 lines' slack where a slot is re-used. What no sprite reaches:
interior colour falls back to the cell's paper; edge outline left over turns its cell's ink black ("altered edge
cells", backdrop lines in it drawn black) - the count to keep small.

    python3 examples/c128rick/c128layers.py [shot]   -> out/c128/L/frames{shot}.npy, plan{shot}.png
"""
import os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import c128mock as M
import c128plan as P

OUT = os.path.join(M.OUT, "L")
SLACK = P.SLACK


def cells(a):
    return a.reshape(25, 8, 40, 8).transpose(0, 2, 1, 3).reshape(25, 40, 64)


def uncells(a):
    return a.reshape(25, 40, 8, 8).transpose(0, 2, 1, 3).reshape(200, 320)


def bitmap(bg, want, grey_paper=False):
    """-> bits, ink, paper (200x320 each, per pixel), interior / edge cell masks (25x40), hires-need, residual."""
    F = want >= 0
    cF, cw, cb = cells(F), cells(want), cells(bg)
    inner = cF.all(-1); edge = cF.any(-1) & ~inner
    bits, ink, paper = cb.copy(), np.full(cb.shape, M.BG_INK), np.full(cb.shape, M.BG_PAPER)
    if grey_paper:                                                 # a dim wall: its gaps grey, lit cells left white
        paper[cb.sum(-1) > 32] = M.GREY
    # interior: black lines as ink, commonest other colour as paper
    for cy, cx in zip(*np.nonzero(inner)):
        w = cw[cy, cx]; nb = w[w != M.BLACK]
        p = np.bincount(nb, minlength=16).argmax() if len(nb) else M.BLACK
        bits[cy, cx] = w == M.BLACK; ink[cy, cx] = M.BLACK; paper[cy, cx] = p
    # edge: backdrop outside him; under him cleared. If no backdrop ink is left outside, his black goes in the ink.
    clean = edge & ~(cb & ~cF).any(-1)
    for cy, cx in zip(*np.nonzero(edge)):
        b = cb[cy, cx] & ~cF[cy, cx]
        if clean[cy, cx]: b = b | (cw[cy, cx] == M.BLACK); ink[cy, cx] = M.BLACK
        bits[cy, cx] = b
    bits, ink, paper = uncells(bits), uncells(ink), uncells(paper)
    shown = np.where(bits, ink, paper)
    resid = F & (want != M.BLACK) & (shown != want)               # colour the bitmap can't give: sprites behind
    hneed = F & (want == M.BLACK) & (shown != M.BLACK)            # black it can't give: hires sprites in front
    return bits, ink, paper, inner, edge, hneed, resid


def mix(v, have):
    """Best way to show colour v from the colours a sprite has: (err, a, b or None for a checker)."""
    L = P.LAB
    o = [(np.linalg.norm(L[a] - L[v]), a, None) for a in have]
    o += [(np.linalg.norm((L[a] + L[b]) / 2 - L[v]) + 4, a, b) for i, a in enumerate(have) for b in have[i + 1:]]
    if v != M.LRED: o = [q for q in o if q[1] != M.LRED or q[2] is not None] or o
    GR = (M.BLACK, M.WHITE, 11, M.GREY, M.LGREY)                  # greys only ever from greys (no brown flashes)
    if v in GR: o = [q for q in o if q[1] in GR and (q[2] is None or q[2] in GR)] or o
    return min(o)


def mc_layer(want, resid, picks, s2):
    """Multicolour sprites over the residual: -> 200x320 colour (-1 transparent)."""
    rw = np.where(resid, want, -1)
    claim = np.full((200, 320), -1)
    for n, p in enumerate(picks):
        for a, b, x in P.segs(p):
            w = P.SIZES[p[2]][0]; r = claim[a:b, x:x + w]; r[(r < 0) & resid[a:b, x:x + w]] = n
    spr = np.full((200, 320), -1); owns = {}; mc_layer.owns = []
    for n, p in enumerate(picks):
        x, y, k = p[:3]; w, h, pw, ph = P.SIZES[k]
        mine = claim == n; fat = []
        for a, b, sx in P.segs(p):
            for yy in range(a, min(b, 200), ph):
                for xx in range(sx, min(sx + w, 320), pw):
                    m = mine[yy:yy + ph, xx:xx + pw]
                    if m.any(): fat.append((yy, xx, int(np.bincount(rw[yy:yy + ph, xx:xx + pw][m]).argmax())))
        vs = np.bincount([f[2] for f in fat], minlength=16)
        cands = [int(c) for c in np.argsort(-vs)[:5] if vs[c] and c not in (M.LRED, s2)] or [s2]
        par = owns.get((x, y - h, k))
        if par is not None and par not in cands: cands.append(par)
        err = lambda o: sum(vs[v] * mix(v, (M.LRED, s2, o))[0] for v in range(16) if vs[v])
        own = min(cands, key=lambda o: err(o) * (0.85 if o == par else 1.0)); owns[(x, y, k)] = own
        mc_layer.owns.append(own)
        for yy, xx, v in fat:
            _, a2, b2 = mix(v, (M.LRED, s2, own))
            c = a2 if (b2 is None or ((xx // pw) + (yy // ph)) % 2 == 0) else b2
            spr[yy:yy + ph, xx:xx + pw] = c                        # whole fat pixel (2 px): it is behind the bitmap
    return spr


def hires_layer(hneed, count, gain_min=6, most=40):
    """Black hires sprites in free slots, greedily over the black the bitmap can't give -> mask, [(x, y)]."""
    need = hneed.copy(); count = count.copy(); out = []; spr = np.zeros((200, 320), bool)
    for _ in range(most):
        I = np.pad(need.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        g = I[21:, 24:] - I[:-21, 24:] - I[21:, :-24] + I[:-21, :-24]
        full = np.array([(count[max(0, y - SLACK):y + 21 + SLACK] >= 8).any() for y in range(g.shape[0])])
        g[full] = 0
        y, x = np.unravel_index(g.argmax(), g.shape)
        if g[y, x] < gain_min: break
        spr[y:y + 21, x:x + 24] |= need[y:y + 21, x:x + 24]; need[y:y + 21, x:x + 24] = False
        count[max(0, y - SLACK):y + 21 + SLACK] += 1; out.append((int(x), int(y)))
    return spr, out, count


def mc_plan(rw, resid, hneed, taken):
    """Band tiler over the residual, around the slots the hires sprites hold: best grid offset."""
    best = None
    offs = [FIXED_OFFSET] if FIXED_OFFSET else [(dx, dy) for dx in range(0, 24, 2) for dy in range(0, 21, 3)]
    for dx, dy in offs:
        pk, _, ct = P.plan_bands(rw, dx, dy, taken)
        cov = np.zeros((200, 320), bool)
        for p in pk:
            for a, b, x in P.segs(p): cov[a:b, x:x + P.SIZES[p[2]][0]] = True
        key = ((resid & ~cov).sum(), len(pk))
        if best is None or key < best[0]: best = (key, pk, ct)
    return best[1], best[2]


YDOUBLE = {}           # was {7: 2.0}: Y-expanded sprites restacked under plain ones need their expand bit flipped
                       # in the horizontal blank on the C64, so the merge is off     # shot -> merge threshold. YDOUBLE_DE (set per shot) >0: stacked colour sprites merged into one Y-expanded sprite where that changes
                       # the picture by less than this (mean Lab difference)
YDOUBLE_DE = 0
FIXED_OFFSET = None    # (dx, dy): the colour sprites' grid offset held for the shot (None: best per frame)
W_ALT, W_INNER = 40, 0.3     # an altered edge cell (ink turned black); a pixel of his shown as its cell's paper


HALO = {}              # shot -> width of the plain-checker band round him
GREY_PAPER = {8}      # shots whose wall's mortar is grey, not white
POLE = {3: 9, 4: 9}          # shot -> character column of a mic-stand pole drawn in front of everything (x 72-79)


def ydouble(want, resid, picks, s2, mc, bits, under, hs):
    """Merge each colour sprite with the one of the same column and size below it into one Y-expanded sprite
    (21 rows drawn twice), top down, wherever the picture changes by less than YDOUBLE_DE (mean Lab difference
    over his pixels there, lightly blurred)."""
    def lab(m):
        img = np.where(hs, M.BLACK, np.where(~bits & (m >= 0), m, under))   # the picture as seen
        return cv2.GaussianBlur(cv2.cvtColor(M.PAL[img].astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), 1.0)
    pk = list(picks); base = lab(mc); tried = set()
    while True:
        cand = sorted((p for p in pk if p[2] < 2 and (p[0], p[1]) not in tried), key=lambda p: (p[1], p[0]))
        pair = None
        for top in cand:
            tried.add((top[0], top[1]))
            low = next((q for q in pk if q[2] == top[2] and q[0] == top[0] and q[1] == top[1] + 21), None)
            if low is not None: pair = (top, low); break
        if pair is None: break
        top, low = pair
        q = [p for p in pk if p is not top and p is not low] + [(top[0], top[1], top[2] + 2, top[3], low[4])]
        m2 = mc_layer(want, resid, q, s2)
        x, y, k = top[:3]; reg = np.s_[y:min(200, y + 42), x:x + P.SIZES[k][0]]
        sel = want[reg] >= 0
        d = np.linalg.norm(lab(m2)[reg] - base[reg], axis=-1)[sel].mean() if sel.any() else 0
        lost = ((mc[reg] >= 0) & (m2[reg] < 0)).sum()
        if d < YDOUBLE_DE and lost == 0:
            pk = q; mc = m2; base = lab(mc); tried.add((low[0], low[1]))
    return pk, mc


def frame(bg, want, tries=(0, 4, 8, 12, 16, 24, 40), pole=None, grey_paper=False):
    """Hires and multicolour planned together: for each number of hires sprites placed first (their slots taken
    from the multicolour tiler), tile the colour around them, top up hires in what is left, and keep the cheapest
    by a cost on altered edge cells and colour falling back to cell paper. Edge pixels no sprite reached (white
    specks inside him, mostly on the shoulders) are drawn black: their cell's ink turns black."""
    if pole is not None:                                           # the pole's column: nothing of his to plan there
        want = want.copy(); want[:, pole * 8:pole * 8 + 8] = -1
    bits, ink, paper, inner, edge, hneed, resid = bitmap(bg, want, grey_paper)
    rw = np.where(resid, want, -1)
    o2 = (rw >= 0) & (rw != M.LRED)
    s2 = np.bincount(rw[o2], minlength=16).argmax() if o2.any() else M.GREY
    eb = np.repeat(np.repeat(edge, 8, 0), 8, 1)
    best = None
    for k in tries:
        hs1, hp1, taken = hires_layer(hneed, np.zeros(264, int), most=k)
        if k and len(hp1) < k and best is not None and best[2] < k: continue   # same as a smaller try
        if resid.any(): picks, mct = mc_plan(rw, resid, hneed, taken)
        else: picks, mct = [], np.zeros(264, int)
        hs2, hp2, cnt = hires_layer(hneed & ~hs1, mct + taken)
        hs = hs1 | hs2; hp = hp1 + hp2
        mc = mc_layer(want, resid, picks, s2)
        rl = resid & (mc < 0)
        left = (hneed & ~hs) | (rl & eb)                           # edge pixels nothing reached: black, not white
        alt = (cells(hneed & ~hs).sum(-1) >= 2) | cells(rl & eb).any(-1)
        cost = W_ALT * alt.sum() + W_INNER * (rl & ~eb).sum()
        if best is None or cost < best[0]: best = (cost, (picks, mc, hs, hp, alt, left, cnt), len(hp1))
    picks, mc, hs, hpicks, alt, left, count2 = best[1]
    if YDOUBLE_DE and picks:                                       # stacked colour sprites: one Y-expanded sprite
        picks, mc = ydouble(want, resid, picks, s2, mc, bits, np.where(bits, ink, paper), hs)    # where that barely shows
    ab = np.repeat(np.repeat(alt, 8, 0), 8, 1)
    busy = cells(bg & (want < 0)).sum(-1) > 6                     # backdrop ink there would all turn black (a dark
    bb = np.repeat(np.repeat(busy, 8, 0), 8, 1)                    # box flashing round him): keep its ink blue
    bits = np.where(ab, bits | left, bits); ink = np.where(ab & ~bb, M.BLACK, ink)
    if pole is not None:                                           # bitmap cells: light grey ink, black paper edges
        sl = np.s_[:, pole * 8:pole * 8 + 8]
        bits[sl] = False; bits[:, pole * 8 + 1:pole * 8 + 7] = True; ink[sl] = M.LGREY; paper[sl] = M.BLACK
        hs = hs.copy(); hs[sl] = False; mc = mc.copy(); mc[sl] = -1
    img = np.where(bits, ink, paper)
    img = np.where(~bits & (mc >= 0), mc, img)                     # multicolour: behind the bitmap's ink
    img = np.where(hs, M.BLACK, img)                               # hires: in front
    rl = resid & (mc < 0)
    st = dict(mc=len(picks), ydoubled=sum(p[2] >= 2 for p in picks), hires=len(hpicks), first=best[2], altered=int(alt.sum()), specks=int((rl & eb).sum()),
              paper_fallback=int((rl & ~eb).sum()), maxline=int(count2[:200].max()), s2=int(s2))
    mc_layer(want, resid, picks, s2); owns = list(mc_layer.owns)  # each colour sprite's own colour, in pick order
    frame.raw = dict(bits=bits, ink=ink, paper=paper, mc=mc, hs=hs, picks=picks, hpicks=hpicks, s2=int(s2), owns=owns,
                     want=want, resid=resid, img=img)
    return img, picks, hpicks, alt, st


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    os.makedirs(OUT, exist_ok=True)
    frames, cls, bg, hb = P.prepare(n)
    global YDOUBLE_DE; YDOUBLE_DE = YDOUBLE.get(n, 0)
    pics, ovs, raws = [], [], []
    for i, c in zip(frames, cls):
        want = P.target(i, c, hb)
        bgf = bg
        if n in HALO:                                                # the plate is unreliable right round his head:
            yy, xx = np.indices(bg.shape)                            # plain checker in a band around him
            near = cv2.dilate((want >= 0).astype(np.uint8), np.ones((HALO[n], HALO[n]), np.uint8)) > 0
            bgf = np.where(near, (xx + yy) % 2 == 0, bg)
        img, picks, hpicks, alt, st = frame(bgf, want, pole=POLE.get(n), grey_paper=n in GREY_PAPER)
        rgb = M.PAL[img]; pics.append(rgb)
        o = (rgb * 0.55).astype(np.uint8)
        for p in picks:
            for a, b, x in P.segs(p): cv2.rectangle(o, (x, a), (x + P.SIZES[p[2]][0] - 1, b - 1), (255, 0, 255), 1)
        for x, y in hpicks: cv2.rectangle(o, (x, y), (x + 23, y + 20), (255, 255, 255), 1)
        for cy, cx in zip(*np.nonzero(alt)): cv2.rectangle(o, (cx * 8, cy * 8), (cx * 8 + 7, cy * 8 + 7), (255, 0, 0), -1)
        ovs.append(o); raws.append(frame.raw)
        print(f"frame {i}: " + ", ".join(f"{k} {v}" for k, v in st.items()), flush=True)
    np.save(os.path.join(OUT, f"frames{n}.npy"), np.array(pics))
    np.save(os.path.join(OUT, f"over{n}.npy"), np.array(ovs))
    import pickle                                                   # the hardware data, for the C64 player
    pickle.dump(dict(kind="hires", frames=list(frames), raw=raws), open(os.path.join(OUT, f"hw{n}.pkl"), "wb"))


if __name__ == "__main__":
    main()
