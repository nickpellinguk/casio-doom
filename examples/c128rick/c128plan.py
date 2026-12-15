"""Per-frame sprite multiplexing plan for the C128 (VIC-II, PAL) Rick.

The shot's backdrop is a static hires bitmap, never rewritten except for overflow cells. Rick is a full-colour
target picture (frame colours mapped onto the C64 palette, plus a hand-drawn black outline and black detail lines)
that a planner covers frame by frame with freely placed multicolour sprites, each normal or X/Y-expanded, never more
than 8 overlapping any raster line (counting 2 lines' slack for the raster IRQ to re-use a sprite). Sprite colours:
shared 01 black, shared 11 light red (skin), 10 the sprite's own, picked from its own pixels. Whatever Rick has left
uncovered is written into the bitmap as overflow cells (two colours each): the count to keep small.

    python3 examples/c128rick/c128plan.py [shot]     -> out/c128/plan{shot}.png
"""
import os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import c128mock as M

PAL = M.PAL.astype(int)
SHARED = (M.BLACK, M.LRED)
CHOICE = [0, 1, 2, 7, 8, 9, 10, 11, 12, 15, 6, 14]          # colours Rick's pixels may map to
SIZES = [(24, 21, 2, 1), (48, 21, 4, 1), (24, 42, 2, 2), (48, 42, 4, 2)]   # w, h, fat px w, h
WEIGHT = {0: 1.0, 1: 0.72, 2: 0.8, 3: 0.6}                # expanded sprites lose detail: prefer plain ones
SLACK = 2
MATTE_SHOTS = {3, 9}                                       # shots whose figure needs the Spectrum mattes
DARK_SHOTS = {4}                                           # shots whose dark clothes need adding by darkness
LIGHT_CLOTHES = {3, 8, 9, 10}                              # shots whose clothes are genuinely light
RIM_FRAMES = range(93, 99)                                 # shot 8's blue rim-lit face
HAIR_TRACE = range(51, 66)                                 # shot 6: hair edge from the 4K
WARM_FRAMES = range(66, 93)                               # shot 7: motion-blurred hands the segmenter calls clothes
HEADLESS = {4}                                             # close-ups with no head: no hair, no face
MATTE_ONLY = {3}                                           # ...and those where it alone is the figure


def target(i, c, hairbase=None):
    """Rick at 320x200 as palette indices (-1 outside): colours, outline, detail lines."""
    f = cv2.imread(os.path.join(M.HI, f"{i}.png"))
    g4 = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
    rgb = cv2.resize(f, (320, 200), interpolation=cv2.INTER_AREA)[..., ::-1].astype(int)
    fig = cv2.morphologyEx((c != 0).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    pad = np.pad(fig, ((0, 1), (0, 0)), constant_values=True).astype(np.uint8)   # gaps closed by him or the bottom
    nl, lb = cv2.connectedComponents((pad == 0).astype(np.uint8))                # edge (a belt buckle): filled, unless
    out = set(lb[0]) | set(lb[:, 0]) | set(lb[:, -1])                           # it reaches the top, left or right
    hole = ~np.isin(lb[:200], list(out)) & ~fig; c = np.where(hole & (c == 0), 4, c); fig |= hole
    c = np.where(fig, c, 0)
    edge = np.zeros((200, 320), bool)
    if i in HAIR_TRACE:                                        # the hair's edge traced in the 4K: warm hair against the
        b4 = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)[..., 2]        # cool window, then outlined in black
        w4 = cv2.morphologyEx((b4 > 130).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        w = cv2.resize(w4.astype(np.float32), (320, 200), interpolation=cv2.INTER_AREA) > 0.5
        band = (cv2.dilate((c == 1).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & \
               ~(cv2.dilate(np.isin(c, (4, 5)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        c = np.where(band & w & ~fig, 1, np.where(band & ~w & (c == 1), 0, c)); fig = c != 0
        edge = band & fig & ~(cv2.erode(fig.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    lab = lambda a: cv2.cvtColor(np.uint8(a).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(int)
    pl, px = lab(PAL[CHOICE]), lab(np.clip(rgb * 1.15 + 10, 0, 255)).reshape(200, 320, 3)   # lifted a little
    d = ((px[:, :, None, :] - pl[None, None]) ** 2).sum(-1).astype(float)
    lab4 = cv2.cvtColor(np.uint8(rgb[..., ::-1]), cv2.COLOR_BGR2LAB).astype(int)
    warm = (i in WARM_FRAMES) & np.isin(c, (4, 5)) & fig & (lab4[..., 1] >= 143) & (lab4[..., 2] >= 132)   # a motion-blurred hand the
    c = np.where(warm, 2, c)                                   # segmenter calls clothes (it came out grey): skin
    skin = np.isin(c, (2, 3)) & fig
    dark = skin & (px[..., 0] < 75)                            # "skin" that dark is jacket the segmenter mistook
    skin &= ~dark; c = np.where(dark, 4, c)                    # (it came out olive): clothes
    if hairbase == M.YELLOW:                                   # blonde hair blurred across a face (the segmenter
        fly = skin & (lab4[..., 2] - lab4[..., 1] > 2) & (lab4[..., 0] > 115)   # says skin): yellower than red,
        fly = cv2.morphologyEx(fly.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0   # and bright
        skin &= ~fly; c = np.where(fly, 1, c)
    nl, lb = cv2.connectedComponents((skin & (c == 2)).astype(np.uint8))   # "skin" with no red in it (a lit
    for k in range(1, nl):                                     # shoulder, not a hand): jacket
        m = lb == k
        if m.sum() < 300 and lab4[..., 1][m].mean() < 143 and not (cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & (c == 3)).any():
            skin &= ~m; c = np.where(m, 4, c)
    d[skin, CHOICE.index(M.LRED)] *= 0.5                      # skin prefers the shared skin colour
    for k in (1, 11, 12, 15, 6, 14): d[skin, CHOICE.index(k)] = 1e9   # ...never white, grey or blue (washed-out faces)
    if i in RIM_FRAMES:                                        # blue rim light down the lit side of the face
        rim = skin & (lab4[..., 2] < 124) & (lab4[..., 0] > 125)
        d[rim, :] = 1e9; d[rim, CHOICE.index(14)] = 0
    d[:, :, CHOICE.index(7)] = 1e9                              # yellow: only the blonde ramp
    cloth = np.isin(c, (4, 5)) & fig                           # clothes: greys only (no olive, orange, red or white,
    for k in (1, 2, 8, 9): d[cloth, CHOICE.index(k)] = 1e9     # which flickered against light grey on the coat)
    d[~skin, CHOICE.index(M.LRED)] = 1e9                       # ...which nothing else may use (shoes read as skin)
    want = np.where(fig, np.array(CHOICE)[d.argmin(-1)], -1)
    gb = cv2.GaussianBlur(g4, (0, 0), 2)
    dog = (cv2.GaussianBlur(gb, (0, 0), 16) - gb).reshape(200, 8, 320, 8)
    lines = (dog > 7).mean((1, 3)) >= 0.3
    sk = np.isin(c, (2, 3)) & fig                                  # a low-contrast face (the dancer's) gets fainter
    if sk.sum() > 200 and (lines & sk).mean() / sk.mean() < 0.04:    # lines too; a well-lit one keeps the usual
        lines = np.where(sk, (dog > 4).mean((1, 3)) >= 0.3, lines)
    hair = (c == 1) & fig
    nl, lb, st, _ = cv2.connectedComponentsWithStats(hair.astype(np.uint8))   # stray "hair" (on a shoulder, a
    if nl > 1:                                                                 # sleeve) is clothes: greys
        fc = cv2.morphologyEx((c == 3).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        if fc.sum() < 150: fc[:] = 0                                    # (a real face, not a few stray pixels)
        near = cv2.dilate(fc, np.ones((25, 25), np.uint8)) > 0          # hair is by the face
        ok = [k for k in range(1, nl) if (near & (lb == k)).any()]
        if not fc.any() and st[1:, 4].max() > 2000:                     # no face (seen from behind): the head of
            ok = [1 + int(st[1:, 4].argmax())]                          # hair is the largest piece
        big = max([st[k, 4] for k in ok], default=0)
        small = np.isin(lb, [k for k in range(1, nl) if k not in ok or st[k, 4] < 0.3 * big])
        hair &= ~small
        gi = [CHOICE.index(k) for k in (M.BLACK, 11, M.GREY, M.LGREY)]
        want = np.where(small, np.array(CHOICE)[np.array(gi)[d[..., gi].argmin(-1)]], want)
    if hair.sum() > 200:                                           # hair: one hue, shaded by checkers with the shared
        Lh = px[..., 0]; t1, t2 = np.percentile(Lh[hair], (30, 80))     # light red and black (no hue patchwork)
        blonde = np.median(Lh[hair]) > 135 or hairbase == M.YELLOW      # (the shot's verdict: blonde in shadow too)
        hs = want[hair]; hs = hs[~np.isin(hs, SHARED)]
        base = M.YELLOW if blonde else (hairbase if hairbase is not None else (int(np.bincount(hs).argmax()) if len(hs) else M.BROWN))
        target.base = base
        yy, xx = np.indices(want.shape); chk = ((xx // 2) + yy) % 2 == 0
        want[hair] = base
        if blonde:
            want[hair & (Lh < t2) & chk] = M.LRED                    # most: yellow / light red, a warm blonde
            want[hair & (Lh < t1)] = np.where(chk, M.BLACK, M.LRED)[hair & (Lh < t1)]
        else:
            want[hair & (Lh >= t2) & chk] = M.LRED                   # highlights: base / light red
            want[hair & (Lh < t1) & chk] = M.BLACK                   # shadows: base / black
    want[fig & lines] = M.BLACK
    out = cv2.dilate(fig.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    want[out & ~fig] = M.BLACK                                # 1-px outline outside the figure
    want[edge] = M.BLACK
    return want


def value_maps(want):
    """Per pixel and sprite size: how much of the pixel's detail survives that size's fat pixels (1 = all)."""
    w = np.where(want >= 0, want, 99)
    eh = np.zeros(w.shape, bool); eh[:, 1:] = w[:, 1:] != w[:, :-1]
    ev = np.zeros(w.shape, bool); ev[1:] = w[1:] != w[:-1]
    vs = []
    for (_, _, pw, ph) in SIZES:
        lh = cv2.boxFilter(eh.astype(np.float32), -1, (pw, 1), normalize=False) > 0
        lv = cv2.boxFilter(ev.astype(np.float32), -1, (1, ph), normalize=False) > 0 if ph > 1 else np.zeros_like(lh)
        vs.append(1.0 - 0.55 * lh - 0.55 * lv)
    return [0.6 + 0.4 * np.clip(v, 0, 1) for v in vs]


def plan(want):
    """Greedy cover of Rick's pixels by sprites under the 8-per-line rule -> list of (x, y, size, chained).
    A sprite directly below another of the same x and size is that hardware sprite plexed with itself: it needs no
    raster-line slack (only a new y and pointer), so it is cheaper and is preferred a little."""
    fg = want >= 0; U = fg.copy(); count = np.zeros(200 + 64, int); picks = []
    V = value_maps(want)
    while len(picks) < 200:
        best = None
        full = (count >= 8).astype(int); c = np.r_[0, np.cumsum(full)]
        for k, (w, h, _, _) in enumerate(SIZES):
            S = np.pad(np.pad((U * V[k]).astype(np.float32), ((0, 64), (0, 64))).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            g = S[h:h + 200, w:w + 320] - S[:200, w:w + 320] - S[h:h + 200, :320] + S[:200, :320]
            ok = (c[np.arange(200) + h + SLACK] - c[np.arange(200)]) == 0
            sc = np.where(ok[:, None], g, -1)
            y, x = np.unravel_index(sc.argmax(), sc.shape)
            if best is None or sc[y, x] > best[0]: best = (sc[y, x], x, y, k, False)
            for (px, py, pk, _) in picks:                               # continuations: no slack needed
                if pk != k: continue
                ny = py + h
                if ny >= 200 or any(q[0] == px and q[1] == ny and q[2] == k for q in picks): continue
                if (c[min(ny + h, 263)] - c[ny]) != 0: continue
                v = g[ny, px] * 1.15
                if v > best[0]: best = (v, px, ny, k, True)
        s, x, y, k, ch = best
        if s < 12: break
        w, h = SIZES[k][:2]
        picks.append((int(x), int(y), k, ch)); U[y:y + h, x:x + w] = False
        count[y:y + h + (0 if ch else SLACK)] += 1
    return picks, U, count


ANCHORED = False       # band tiler: grid from the screen's corner (steady slots) instead of from Rick


def plan_bands(want, dx=0, dy=0, taken=None):
    """Band tiler: 21-line bands from Rick's top, each tiled on one 24-px column grid fixed for the frame; while a
    band needs more than 8 columns, the adjacent pair losing least detail becomes one X-expanded sprite. A sprite
    below one of the same x and size is the same hardware sprite plexed with itself (only y and pointer change)."""
    fg = want >= 0; V = value_maps(want)
    ys, xs = np.nonzero(fg); x0 = max(0, (xs.min() - dx) & ~1); y0 = max(0, ys.min() - dy)
    if ANCHORED: x0, y0 = dx, dy                                         # a grid fixed to the screen, not to him
    picks, count = [], np.zeros(264, int); prev = set(); prevj = []; trim = set()
    for by in range(y0, 200, 21):
        band = fg[by:by + 21]
        cols = [q for q in range(-(-(320 - x0) // 24)) if band[:, x0 + q * 24:x0 + q * 24 + 24].any()]
        if not cols: prev = set(); continue
        runs = [[q] for q in cols]                                       # groups: 1 column plain, 2 X-expanded
        lim = 8 if taken is None else 8 - int(taken[max(0, by - SLACK):by + 21 + SLACK].max())   # slots others hold
        while len(runs) > lim:
            best = None
            for j in range(len(runs) - 1):
                a, b = runs[j], runs[j + 1]
                if len(a) + len(b) != 2 or b[0] != a[-1] + 1: continue
                xa = x0 + a[0] * 24
                loss = (band[:, xa:xa + 48] * (V[0][by:by + 21, xa:xa + 48] - V[1][by:by + 21, xa:xa + 48])).sum()
                if best is None or loss < best[0]: best = (loss, j)
            if best is None: break
            j = best[1]; runs[j:j + 2] = [runs[j] + runs[j + 1]]
        while len(runs) > max(0, lim):                                   # still too many: drop the least needed
            val = [band[:, x0 + r[0] * 24:x0 + r[0] * 24 + 24 * len(r)].sum() for r in runs]
            runs.pop(int(np.argmin(val)))
        new = [(x0 + r[0] * 24, 1 if len(r) == 2 else 0) for r in runs]
        cont = [q for q in new if q in prev]
        need = len(new) - len(cont) - (lim - len(prev))                     # re-used slots must end SLACK rows early
        ending = [j for j in prevj if (picks[j][0], picks[j][2]) not in cont]
        ending.sort(key=lambda j: fg[by - SLACK:by, picks[j][0]:picks[j][0] + SIZES[picks[j][2]][0]].sum())
        for j in ending[:max(0, need)]: trim.add(j)
        prevj = []
        for (x, k) in new:
            prevj.append(len(picks)); picks.append((int(x), int(by), k, (x, k) in prev))
            count[by:by + 21] += 1
        prev = set(new)
    picks = [p + (j in trim,) for j, p in enumerate(picks)]
    return picks, None, count




def segs(p):
    """A pick's rows as [(first line, last line + 1, x)]: a re-used slot's last SLACK rows are blank."""
    x, y, k = p[:3]
    return [(y, y + SIZES[k][1] - (SLACK if len(p) > 4 and p[4] else 0), x)]


LAB = cv2.cvtColor(M.PAL.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
_MIX = {}


def best_mix(v, own):
    """How a sprite with this own colour best shows colour v: (error, colour, second colour of a checker or None).
    Light red only stands in for skin-ish colours."""
    key = (v, own)
    if key not in _MIX:
        have = [c for c in (M.BLACK, M.LRED, own)]
        opts = [(np.linalg.norm(LAB[a] - LAB[v]), a, None) for a in have]
        opts += [(np.linalg.norm((LAB[a] + LAB[b]) / 2 - LAB[v]) + 4, a, b) for i, a in enumerate(have) for b in have[i + 1:]]
        if v != M.LRED: opts = [o for o in opts if o[1] != M.LRED or o[2] is not None] or opts   # no flat skin on non-skin
        _MIX[key] = min(opts)
    return _MIX[key]


def compose(bg, want, picks, quick=False):
    """Backdrop, overflow cells, then the sprites (first picked in front) -> palette image, overflow cell count."""
    fg = want >= 0
    claim = np.full((200, 320), -1)
    for n, p in enumerate(picks):
        w = SIZES[p[2]][0]
        for a, b, x in segs(p):                                   # (a re-used slot's last rows are blank)
            r = claim[a:b, x:x + w]; r[(r < 0) & fg[a:b, x:x + w]] = n
    if quick:                                                  # grid search: coverage only
        cells = (fg & (claim < 0)).reshape(25, 8, 40, 8).sum((1, 3)) >= 4
        return None, cells
    spr = np.full((200, 320), -1); owns = {}
    for n, (x, y, k, *_) in enumerate(picks):
        w, h, pw, ph = SIZES[k]
        mine = (claim == n)
        fat = []                                               # (y, x, wanted colour) per covered fat pixel
        for yy, xx in ((yy, xx) for a, b, sx in segs(picks[n]) for yy in range(a, min(b, 200), ph)
                       for xx in range(sx, min(sx + w, 320), pw)):
            m = mine[yy:yy + ph, xx:xx + pw]
            if m.sum() * 2 < m.size: continue
            fat.append((yy, xx, int(np.bincount(want[yy:yy + ph, xx:xx + pw][m]).argmax())))
        vs = np.bincount([f[2] for f in fat], minlength=16)
        cands = [int(c) for c in np.argsort(-vs)[:5] if vs[c] and c not in SHARED] or [M.ORANGE]
        par = owns.get((x, y - h, k))
        if par is not None and par not in cands: cands.append(par)
        def err(o): return sum(vs[v] * best_mix(v, o)[0] for v in range(16) if vs[v])
        own = min(cands, key=lambda o: err(o) * (0.85 if o == par else 1.0))   # continuity: keep the colour above
        owns[(x, y, k)] = own
        for yy, xx, v in fat:
            _, a2, b2 = best_mix(v, own)
            c = a2 if (b2 is None or ((xx // pw) + (yy // ph)) % 2 == 0) else b2   # unavailable: checker of two
            blk = spr[yy:yy + ph, xx:xx + pw]; blk[mine[yy:yy + ph, xx:xx + pw] | (blk < 0)] = c
    img = np.where(bg, M.BG_INK, M.BG_PAPER)
    left = fg & (spr < 0)                                      # Rick's pixels no sprite drew
    cells = left.reshape(25, 8, 40, 8).sum((1, 3)) >= 4
    for cy, cx in zip(*np.nonzero(cells)):                     # overflow: hires cell, black + its commonest colour
        sl = np.s_[cy * 8:cy * 8 + 8, cx * 8:cx * 8 + 8]
        t = np.where(left[sl], want[sl], img[sl])
        lw = want[sl][left[sl] & (want[sl] != M.BLACK)]                 # paper: the commonest colour Rick needs there
        p = np.bincount(lw, minlength=16).argmax() if len(lw) else M.WHITE
        img[sl] = np.where(t == M.BLACK, M.BLACK, p)
    img = np.where(spr >= 0, spr, img)
    return img, cells


def hires_pass(img, want, count, gain_min=24, most=24):
    """Hires sprites (one colour, 1-px pixels, or 2-px when X-expanded) in slots the band tiler left free: each drawn
    in front of the multicolour sprites, setting only the pixels Rick wants in its colour - mostly black outline and
    detail lines the 2-px multicolour pixels blurred. Placed greedily by pixels fixed, where every line it spans (plus
    SLACK either side, for the slot it re-uses) has fewer than 8 sprites. -> img, [(x, y, colour, x-expanded)]."""
    img = img.copy(); count = count.copy(); fg = want >= 0; out = []
    for _ in range(most):
        best = None
        for c in np.unique(want[fg]):
            fix = ((want == c) & (img != c)).astype(np.int32)
            pair = fix[:, 0::2] + fix[:, 1::2]                          # X-expanded: both pixels of a pair want c
            pair = np.where((want[:, 0::2] == c) & (want[:, 1::2] == c), pair, 0)
            for xe, m, w in ((False, fix, 24), (True, pair, 24)):
                I = np.pad(m, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
                H, W = m.shape
                g = I[21:, w:] - I[:-21, w:] - I[21:, :-w] + I[:-21, :-w]        # sum over every 21 x w box
                full = np.array([(count[max(0, y - SLACK):y + 21 + SLACK] >= 8).any() for y in range(g.shape[0])])
                g[full] = 0
                y, x = np.unravel_index(g.argmax(), g.shape)
                if best is None or g[y, x] > best[0]: best = (int(g[y, x]), int(x) * (2 if xe else 1), int(y), int(c), xe)
        if best is None or best[0] < gain_min: break
        _, x, y, c, xe = best
        w = 48 if xe else 24; sl = np.s_[y:y + 21, x:x + w]
        if xe:
            ok = (want[sl][:, 0::2] == c) & (want[sl][:, 1::2] == c)
            img[sl] = np.where(np.repeat(ok, 2, 1), c, img[sl])
        else:
            img[sl] = np.where(want[sl] == c, c, img[sl])
        count[max(0, y - SLACK):y + 21 + SLACK] += 1
        out.append((x, y, c, xe))
    return img, out


def fix_classes(n):
    """A shot's frames and corrected class maps."""
    frames = list(M.SHOTS[n]); M.extract(frames)
    cls = M.classes(frames)
    mt = np.load(os.path.join(M.ROOT, "out", "zx", "mattes.npy"))     # the Spectrum version's corrected mattes (4:3)
    for j, i in enumerate(frames if n in MATTE_SHOTS else []):         # cropped as the 4K frames were, then merged:
        m = mt[i][int(384 / 9 * 0.3):int(384 / 9 * 0.3) + 341]          # what they add (a lone trouser leg) is clothes,
        m = cv2.resize(m.astype(np.uint8), (320, 200), interpolation=cv2.INTER_AREA) > 0   # less small blobs
        if n in MATTE_ONLY:                                             # the matte is the figure, less the bluish light
            lab = cv2.cvtColor(cv2.resize(cv2.imread(os.path.join(M.HI, f"{i}.png")), (320, 200), interpolation=cv2.INTER_AREA),
                               cv2.COLOR_BGR2LAB).astype(int)           # floor and its shadow round the shoe; all of it
            dk = np.nonzero((m & (lab[..., 0] < 100)).sum(1) > 20)[0]   # (below the shoe's top: the trousers keep
            st0 = dk.min() if len(dk) else 0                            # their bluish highlights)
            blu = (lab[..., 2] < 119) & (lab[..., 0] > 95); blu[:st0] = False
            pk = st0 + int(np.argmax((m & (lab[..., 0] < 100)).sum(1)[st0:])) if len(dk) else 200
            sh = (lab[..., 0] > 95) & (lab[..., 2] < 130); sh[:pk] = False   # below the shoe's widest: its sole and
            blu |= sh                                                   # the grey shadow ahead of the toe
            m &= ~blu                                                   # clothes (no hair or skin in a shoe close-up)
            m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
            cls[j] = np.where(m, 4, 0)
            continue
        f0 = cls[j] != 0                                                # the segmenter's figure, less far-off bits (a lamp)
        nl, lb, st, _ = cv2.connectedComponentsWithStats(f0.astype(np.uint8))
        if nl > 1:
            main = lb == 1 + st[1:, 4].argmax()
            near = cv2.dilate(main.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
            for k in range(1, nl):
                if not (near & (lb == k)).any(): cls[j][lb == k] = 0
        top = np.nonzero((cls[j] != 0).any(1))[0].min() if (cls[j] != 0).any() else 0
        add = m & (cls[j] == 0)                                         # else what it adds that touches the figure,
        add[:top] = False                                               # never above its head (an arch's shadow)
        hd = np.nonzero(np.isin(cls[j], (1, 3)).any(1))[0]             # nor beside it: the mattes are a little out
        if len(hd): add[:hd.max() + 1] = False                          # of line there (a box flashed round his head)
        nl, lb = cv2.connectedComponents(add.astype(np.uint8))
        near = cv2.dilate((cls[j] != 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        for k in range(1, nl):
            if (near & (lb == k)).any(): cls[j][lb == k] = 4
    for j, i in enumerate(frames if n not in LIGHT_CLOTHES else []):  # bright bluish haze round a blurred hand,
        lab = cv2.cvtColor(cv2.resize(cv2.imread(os.path.join(M.HI, f"{i}.png")), (320, 200), interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2LAB).astype(int)              # called clothes, mostly on his outer edge: gone
        out = cv2.dilate((cls[j] == 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        hz = np.isin(cls[j], (4, 5)) & (lab[..., 0] > 135) & (lab[..., 2] < 126)
        nl, lb, st, _ = cv2.connectedComponentsWithStats(hz.astype(np.uint8))
        for k in range(1, nl):
            if st[k, 4] > 40 and (out & (lb == k)).sum() > 0.2 * st[k, 4]: cls[j][lb == k] = 0
    for j, i in enumerate(frames if n in DARK_SHOTS else []):          # dark clothes the segmenter misses, against
        g = cv2.cvtColor(cv2.resize(cv2.imread(os.path.join(M.HI, f"{i}.png")), (320, 200), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)                            # a light backdrop: dark areas joined to him
        t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dk = cv2.morphologyEx((g < t).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        nl, lb = cv2.connectedComponents(dk)
        near = cv2.dilate((cls[j] != 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        for k in range(1, nl):
            if (near & (lb == k)).any(): cls[j][(lb == k) & (cls[j] == 0)] = 4
    for j, i in enumerate(frames if n not in LIGHT_CLOTHES else []):  # bright haze the segmenter calls clothes: large
        g = cv2.cvtColor(cv2.resize(cv2.imread(os.path.join(M.HI, f"{i}.png")), (320, 200), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)                            # bright patches on the figure's outer edge
        f0 = cls[j] != 0
        edge = f0 & ~(cv2.erode(f0.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        br = np.isin(cls[j], (4, 5)) & (g > 120)
        nl, lb, st, _ = cv2.connectedComponentsWithStats(br.astype(np.uint8))
        for k in range(1, nl):
            x, y, w, h = st[k, :4]                                       # ...that reach the screen edge (a collar never does)
            border = x == 0 or y == 0 or x + w >= 320 or y + h >= 200
            if st[k, 4] > 150 and border and (edge & (lb == k)).sum() > 10: cls[j][lb == k] = 0
    for j in range(len(frames) if n in HEADLESS else 0):              # (the segmenter calls jacket hair there)
        cls[j] = np.where(cls[j] == 1, 4, np.where(cls[j] == 3, 2, cls[j]))
    return frames, cls


SYM_GROUPS = [(2, 5), (7,)]            # rose-window shots: (the same view merged), mirrored about its centre
SYMMETRIC = {k for g in SYM_GROUPS for k in g}
PLAIN = {4}                            # a backdrop that never worked (a pan past a pole): the 50% blue checker
BROAD = {8}                            # the smiling close-up: broad shapes only
POLE_ONLY = {3}                        # the shoe close-up: only the pole, no scribbles round the leg


LANCETS = {6: 320}     # close-up shots before a row of identical lancets -> their spacing (1280 scale)


def lancet_plate(n):
    """The close-up's window rebuilt from all its frames: each frame lined up on the middle one, Rick cut out along
    his segmentation and the 4K's warm hair edge (and the glow round it), the median taken; the lancet he always
    hides is copied from its neighbours one spacing either side (the window is a row of identical lancets, as shot
    11 shows), its fine pattern laid on the haze interpolated across from round it."""
    fr, cls = fix_classes(n); F, Ms = [], []
    for i, c in zip(fr, cls):
        im = cv2.imread(os.path.join(M.HI, f"{i}.png"))
        F.append(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (1280, 800), interpolation=cv2.INTER_AREA).astype(np.float32))
        b = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[..., 2], (1280, 800), interpolation=cv2.INTER_AREA)
        m = cv2.resize((c != 0).astype(np.uint8), (1280, 800), interpolation=cv2.INTER_NEAREST) | (b > 128).astype(np.uint8)
        Ms.append(cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))) > 0)
    def flat(j):
        g = cv2.resize(F[j], (640, 400)); m = cv2.resize(Ms[j].astype(np.uint8), (640, 400)) > 0
        return np.where(m, g[~m].mean(), g).astype(np.float32)
    ref = len(F) // 2
    for j in range(len(F)):
        dx, dy = cv2.phaseCorrelate(flat(ref), flat(j))[0]; T = np.float32([[1, 0, -2 * dx], [0, 1, -2 * dy]])
        F[j] = cv2.warpAffine(F[j], T, (1280, 800), borderMode=cv2.BORDER_REPLICATE)
        Ms[j] = cv2.warpAffine(Ms[j].astype(np.uint8), T, (1280, 800), borderValue=1) > 0
    with np.errstate(all="ignore"):
        pl = np.nanmedian(np.where(np.array(Ms), np.nan, np.array(F)), 0)
    pl[cv2.dilate(np.isnan(pl).astype(np.uint8), np.ones((31, 31), np.uint8)) > 0] = np.nan
    h, w = pl.shape; P = LANCETS[n]; hole = np.isnan(pl)
    Lf = np.roll(pl, P, 1); Lf[:, :P] = np.nan; Rf = np.roll(pl, -P, 1); Rf[:, w - P:] = np.nan
    with np.errstate(all="ignore"):
        both = np.nanmean(np.array([Lf, Rf]), 0)
    def blurnan(a, sg):
        o = ~np.isnan(a); v = cv2.GaussianBlur(np.where(o, a, 0).astype(np.float32), (0, 0), sg)
        return v / np.maximum(cv2.GaussianBlur(o.astype(np.float32), (0, 0), sg), 1e-4)
    lo = blurnan(pl, 40); low = np.where(hole, blurnan(np.where(hole, np.nan, lo), 80), lo)
    q = np.where(hole, low + (both - blurnan(both, 20)), pl)
    for y in range(h):                                                  # anything still unseen: across its row
        r = q[y]; o = ~np.isnan(r)
        if o.any() and (~o).any(): q[y] = np.interp(np.arange(w), np.arange(w)[o], r[o])
    return cv2.resize(q.astype(np.float32), (2560, 1600), interpolation=cv2.INTER_LINEAR)


def shot_plate(n):
    """The shot's plate, cached. Window shots keep anything seen even once (a frame where he stands aside shows the
    lower tracery): mirroring and averaging clean it up there."""
    f = os.path.join(M.OUT, f"plate{n}{'t' if n in SYMMETRIC else ''}.npy")
    if not os.path.exists(f):
        if n in LANCETS: np.save(f, lancet_plate(n)); return np.load(f)
        fr, cl = fix_classes(n)
        np.save(f, M.plate(fr, cl, min_frac=0.15 if n in SYMMETRIC else 0.4).astype(np.float32))
    return np.load(f)


def symmetric_backdrop(n):
    """Both shots' plates lined up and merged (each fills the other's gaps), mirrored about the window's centre
    (found by best agreement with its own reflection, averaged with it), gaps left drawn as solid checker, and the
    320x200 result mirrored exactly, left onto right."""
    sm = lambda a: cv2.resize(a, (640, 400), interpolation=cv2.INTER_AREA)
    grp = [g for g in SYM_GROUPS if n in g][0]
    pls = {k: shot_plate(k) for k in grp}
    filled = {k: sm(np.where(np.isnan(v), np.nanmean(v), v).astype(np.float32)) for k, v in pls.items()}
    win = cv2.createHanningWindow((640, 400), cv2.CV_32F)
    def warp(a, dx, dy):
        T = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(a, T, (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    st = [pls[n]]
    for o in grp:
        if o == n: continue
        (dx, dy), _ = cv2.phaseCorrelate(filled[n], filled[o], win)     # where the other shot's window sits in this
        st.append(warp(pls[o], -4 * dx, -4 * dy))
    with np.errstate(all="ignore"): pl = np.nanmean(np.stack(st), 0)
    r0 = 720                                                            # the lancets low down repeat across the
    band = pl[r0:]                                                      # window: fill what he always hides from the
    b6 = cv2.resize(np.nan_to_num(band, nan=0).astype(np.float32), (640, (1600 - r0) // 4), interpolation=cv2.INTER_AREA)
    v6 = cv2.resize((~np.isnan(band)).astype(np.float32), (640, (1600 - r0) // 4), interpolation=cv2.INTER_AREA) > 0.99
    hp = b6 - cv2.GaussianBlur(b6, (0, 0), 8)                          # fine detail (the haze hides a plain profile)
    best = None
    for lag in range(40, 200, 2):
        mm = v6[:, :-lag] & v6[:, lag:]
        if mm.sum() < 5000: continue
        r = np.corrcoef(hp[:, :-lag][mm], hp[:, lag:][mm])[0, 1]
        if best is None or r > best[0]: best = (r, 4 * lag)
    if best is not None and best[0] > 0.1:
        Pd = best[1]
        for m in (1, -1, 2, -2):
            src = np.roll(band, -m * Pd, 1)
            if m > 0: src[:, -m * Pd:] = np.nan
            else: src[:, :-m * Pd] = np.nan
            band = np.where(np.isnan(band), src, band)
        pl = pl.copy(); pl[r0:] = band
    s6 = sm(np.nan_to_num(pl, nan=-1).astype(np.float32)); ok = sm((~np.isnan(pl)).astype(np.float32)) > 0.99
    best = None
    for A in range(321, 960, 2):                                        # mirror at 640: x -> A - x (A odd: exact at 320)
        x = np.arange(640); xm = A - x; v = (xm >= 0) & (xm < 640)
        if v.sum() < 400: continue
        both = ok[:, x[v]] & ok[:, xm[v]]
        if both.sum() < 20000: continue
        d = np.abs(s6[:, x[v]] - s6[:, xm[v]])[both].mean()
        if best is None or d < best[0]: best = (d, A)
    A = best[1]
    x4 = np.arange(2560); xm4 = 4 * A + 3 - x4; v4 = (xm4 >= 0) & (xm4 < 2560)
    mir = np.full_like(pl, np.nan); mir[:, x4[v4]] = pl[:, xm4[v4]]
    with np.errstate(all="ignore"): pl = np.nanmean(np.stack([pl, mir]), 0)
    bg = M.render_plate(pl, gaps="checker", local=True)
    bg[:, :2] = bg[:, 2:4]; bg[:, -2:] = bg[:, -4:-2]                 # (the merge's own edges drew lines there)
    bg[:2] = bg[2:4]; bg[-2:] = bg[-4:-2]
    X = np.arange(320); Xm = (A - 1) // 2 - X; v = (Xm >= 0) & (Xm < 320)
    left = X < Xm                                                       # left of the axis: the master half
    out = bg.copy(); out[:, X[v & ~left]] = bg[:, Xm[v & ~left]]
    fx = WINDOW_FIX.get(n)
    if fx:                                                              # what the haze hid, set by eye:
        yy, xx = np.indices(out.shape)
        (r0, r1), (x0, x1), ax = fx["rows"], fx["src"], fx["axis2"]
        out[r0:r1, ax - x1 + 1:ax - x0 + 1] = out[r0:r1, x0:x1][:, ::-1]   # the X panel again beyond its bar
        out[fx["flat"]:] = ((xx + yy) % 2 == 0)[fx["flat"]:]            # the strip below: flat, right across
        out[:, X[v & ~left]] = out[:, Xm[v & ~left]]                    # and mirrored onto the right again
    d = (319 - (A - 1) // 2) // 2                                      # the axis moved to the screen's centre, and
    out = np.roll(out, d, 1)                                            # the right half made from the left (half the
    if d > 0: out[:, :d] = out[:, d:2 * d][:, ::-1]                     # screen to store)
    out[:, 160:] = out[:, :160][:, ::-1]
    print(f"shot {n}: mirror axis {((A - 1) // 2) / 2:.1f} -> 159.5 (shift {d})")
    return out


WINDOW_FIX = {7: dict(rows=(118, 176), src=(84, 109), axis2=227, flat=176)}   # shot 7: the X panel at x 84-108
                                                                    # mirrors across the bar at 109-118


def brick_wall(frames, cls):
    """The smiling close-up's wall, rebuilt: the bricks' courses (height, tilt, offset) and staggered joints
    (length, offset) fitted to the mortar wherever the wall is seen, then drawn right across it - through where he
    always stands - as 1-px paper lines on the solid checker. The orange-lit arch is left white."""
    S = (640, 400); labs, ms = [], []
    for i, c in zip(frames, cls):
        f = cv2.resize(cv2.imread(os.path.join(M.HI, f"{i}.png")), S, interpolation=cv2.INTER_AREA)
        labs.append(cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32))
        ms.append(cv2.dilate(cv2.resize((c != 0).astype(np.uint8), S, interpolation=cv2.INTER_NEAREST), np.ones((25, 25), np.uint8)) > 0)
    with np.errstate(all="ignore"):
        lab = np.nanmedian(np.where(np.array(ms)[..., None], np.nan, np.array(labs)), 0)
    Lc = lab[..., 0]; seen = ~np.isnan(Lc)
    # Traced in frame 98 (the camera has settled): every mortar line runs to one vanishing point off to the right
    # at about eye level, so the courses converge rightwards - the top ones run down across the screen, the low
    # ones up. Where each line meets the left edge (640 scale) is a smooth function of its course number k.
    xv, yv = 2260.0, 154.0
    c2, c1, c0 = -0.0214, 16.4731, 3.6812                               # y at x=0 of course k: c0 + c1 k + c2 k^2
    yy, xx = np.indices((200, 320)); X, Y = 2 * xx + 0.5, 2 * yy + 0.5
    y0 = yv + (Y - yv) * xv / (xv - X)                                  # follow the line back to the left edge
    V = (-c1 + np.sqrt(c1 * c1 - 4 * c2 * (c0 - y0))) / (2 * c2)       # course coordinate
    dV = np.abs(np.gradient(V, axis=0))
    mortar = np.abs(V - np.round(V)) < 0.5 * dV
    U = -xv * np.log(xv - X) / (3.0 * c1) + 0.5 * (np.floor(V) % 2)    # bricks three courses long, shrinking with
    dU = np.abs(np.gradient(U, axis=1))                                 # the courses towards the vanishing point
    mortar |= np.abs(U - np.round(U)) < 0.5 * dU
    arch = cv2.resize((np.nan_to_num(lab[..., 2], nan=0) >= 135).astype(np.uint8), (320, 200), interpolation=cv2.INTER_AREA)
    arch = cv2.morphologyEx(cv2.morphologyEx(arch, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)), cv2.MORPH_CLOSE,
                            np.ones((9, 9), np.uint8)) > 0
    return ~arch & ~mortar                                              # dark bricks, mortar the (grey) paper


def shot_backdrop(n, frames, cls):
    yy, xx = np.indices((200, 320))
    if n in PLAIN: return (xx + yy) % 2 == 0
    if n in SYMMETRIC: return symmetric_backdrop(n)
    if n in BROAD: return brick_wall(frames, cls)
    bg = M.render_plate(shot_plate(n))
    if n in POLE_ONLY:                                                  # the shoe: the floor's two shadow bands
        f = lambda x0, y0, x1, y1: y0 + (y1 - y0) * (xx - x0) / (x1 - x0)   # (traced in frame 18's 4K, static), as checker;
        band = lambda t, b: (yy >= f(0, t[0], 320, t[1])) & (yy < f(0, b[0], 320, b[1]))   # the pole is drawn in front
        b2 = (yy >= 180 - 0.33 * xx) & (yy < 238 - 0.45 * xx) & (xx < 200)   # the lower one slants the other way
        bg = (band((68, 133), (122, 168)) | b2) & ((xx + yy) % 2 == 0)
    return bg


def prepare(n):
    """A shot's frames, corrected class maps, backdrop (ink mask) and hair hue."""
    frames, cls = fix_classes(n)
    bg = shot_backdrop(n, frames, cls)
    bases = []                                                          # one hair hue for the whole shot (it flickered)
    for i, c in zip(frames, cls):
        target.base = None; target(i, c)
        if target.base is not None: bases.append(target.base)
    hb = max(set(bases), key=bases.count) if bases else None
    return frames, cls, bg, hb


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    frames, cls, bg, hb = prepare(n)
    pics, over, tg, ovc = [], [], [], []
    for i, c in zip(frames, cls):
        want = target(i, c, hb)
        cw = want.reshape(25, 8, 40, 8).transpose(0, 2, 1, 3).reshape(25, 40, 64)
        blk = (cw[..., :1] == cw).all(-1) & (cw[..., 0] >= 0)          # single-colour cells: ink = paper = that colour,
        solid = np.repeat(np.repeat(np.where(blk, cw[..., 0], -1), 8, 0), 8, 1)   # set in screen RAM, no sprite
        bk = solid >= 0; want = np.where(bk, -1, want)
        best = None
        for dx in range(0, 24, 2):                                      # the grid offset with fewest overflow cells
            for dy in range(0, 21, 3):
                pk, U, ct = plan_bands(want, dx, dy)
                _, ce = compose(bg, want, pk, quick=True)
                key = (ce.sum(), len(pk))
                if best is None or key < best[0]: best = (key, pk, ct)
        _, picks, count = best
        img, cells = compose(bg, want, picks)
        img, hires = hires_pass(img, want, count)
        img[bk] = solid[bk]
        rgb = M.PAL[img]; pics.append(rgb)
        tg.append(M.PAL[np.where(want >= 0, want, np.where(bk, solid, np.where(bg, M.BG_INK, M.BG_PAPER)))])
        o = (rgb * 0.6).astype(np.uint8)
        hues = [(255, 0, 255), (0, 255, 255), (255, 255, 0), (0, 255, 0)]
        for p in picks:
            w = SIZES[p[2]][0]
            for a, b, x in segs(p): cv2.rectangle(o, (int(x), int(a)), (int(x) + w - 1, int(b) - 1), hues[p[2]], 1)
        for x, y, c, xe in hires: cv2.rectangle(o, (x, y), (x + (47 if xe else 23), y + 20), (255, 255, 255), 1)
        for cy, cx in zip(*np.nonzero(cells)): cv2.rectangle(o, (cx * 8, cy * 8), (cx * 8 + 7, cy * 8 + 7), (255, 0, 0), -1)
        over.append(o); ovc.append((cells, img.copy()))
        ks = np.bincount([p[2] for p in picks], minlength=4); nch = sum(p[3] for p in picks); ntr = sum(p[4] for p in picks)
        print(f"frame {i}: {len(picks)} sprites (plain {ks[0]}, X {ks[1]}, Y {ks[2]}, XY {ks[3]}), "
              f"{len(hires)} hires (colours {sorted(set(h[2] for h in hires))}), {nch} self-plexed, {ntr} cut short, max {count[:200].max()} per line incl. slack, {cells.sum()} overflow cells, {blk.sum()} solid colour-only cells, "
              f"{(want >= 0).sum()} figure px")
    a, b = 1, min(3, len(frames) - 1)
    up = lambda im: cv2.resize(im, (960, 600), interpolation=cv2.INTER_NEAREST)
    grid = np.vstack([np.hstack([up(tg[a]), up(pics[a]), up(over[a])]), np.hstack([up(tg[b]), up(pics[b]), up(over[b])])])
    cv2.imwrite(os.path.join(M.OUT, f"plan{n}.png"), grid[..., ::-1])
    np.save(os.path.join(M.OUT, f"frames{n}.npy"), np.array(pics))
    np.save(os.path.join(M.OUT, f"over{n}.npy"), np.array(over))
    np.save(os.path.join(M.OUT, f"cells{n}.npy"), np.array([c for c, _ in ovc]))
    np.save(os.path.join(M.OUT, f"img{n}.npy"), np.array([m for _, m in ovc]))
    print("->", os.path.join(M.OUT, f"plan{n}.png"))


if __name__ == "__main__":
    main()
