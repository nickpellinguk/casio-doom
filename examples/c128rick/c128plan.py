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
MATTE_SHOTS = {3, 9}
DARK_SHOTS = {4}                                           # shots whose dark clothes need adding by darkness
LIGHT_CLOTHES = {3, 9, 10}                                 # shots whose clothes are genuinely light
MATTE_ONLY = {3}                                           # ...and those where it alone is the figure                                         # shots whose figure needs the Spectrum mattes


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
    lab = lambda a: cv2.cvtColor(np.uint8(a).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(int)
    pl, px = lab(PAL[CHOICE]), lab(np.clip(rgb * 1.15 + 10, 0, 255)).reshape(200, 320, 3)   # lifted a little
    d = ((px[:, :, None, :] - pl[None, None]) ** 2).sum(-1).astype(float)
    skin = np.isin(c, (2, 3)) & fig
    d[skin, CHOICE.index(M.LRED)] *= 0.5                      # skin prefers the shared skin colour
    for k in (1, 11, 12, 15, 6, 14): d[skin, CHOICE.index(k)] = 1e9   # ...never white, grey or blue (washed-out faces)
    d[:, :, CHOICE.index(7)] = 1e9                              # yellow: only the blonde ramp
    cloth = np.isin(c, (4, 5)) & fig                           # clothes: greys only (no olive, orange, red or white,
    for k in (1, 2, 8, 9): d[cloth, CHOICE.index(k)] = 1e9     # which flickered against light grey on the coat)
    d[~skin, CHOICE.index(M.LRED)] = 1e9                       # ...which nothing else may use (shoes read as skin)
    want = np.where(fig, np.array(CHOICE)[d.argmin(-1)], -1)
    gb = cv2.GaussianBlur(g4, (0, 0), 2)
    dog = (cv2.GaussianBlur(gb, (0, 0), 16) - gb).reshape(200, 8, 320, 8)
    lines = np.where(np.isin(c, (2, 3)), (dog > 4).mean((1, 3)) >= 0.3, (dog > 7).mean((1, 3)) >= 0.3)  # fainter on faces
    hair = (c == 1) & fig
    if hair.sum() > 200:                                           # hair: one hue, shaded by checkers with the shared
        Lh = px[..., 0]; t1, t2 = np.percentile(Lh[hair], (30, 80))     # light red and black (no hue patchwork)
        blonde = np.median(Lh[hair]) > 135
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


def plan_bands(want, dx=0, dy=0):
    """Band tiler: 21-line bands from Rick's top, each tiled on one 24-px column grid fixed for the frame; while a
    band needs more than 8 columns, the adjacent pair losing least detail becomes one X-expanded sprite. A sprite
    below one of the same x and size is the same hardware sprite plexed with itself (only y and pointer change)."""
    fg = want >= 0; V = value_maps(want)
    ys, xs = np.nonzero(fg); x0 = max(0, (xs.min() - dx) & ~1); y0 = max(0, ys.min() - dy)
    picks, count = [], np.zeros(264, int); prev = set(); prevj = []; trim = set()
    for by in range(y0, 200, 21):
        band = fg[by:by + 21]
        cols = [q for q in range(-(-(320 - x0) // 24)) if band[:, x0 + q * 24:x0 + q * 24 + 24].any()]
        if not cols: prev = set(); continue
        runs = [[q] for q in cols]                                       # groups: 1 column plain, 2 X-expanded
        while len(runs) > 8:
            best = None
            for j in range(len(runs) - 1):
                a, b = runs[j], runs[j + 1]
                if len(a) + len(b) != 2 or b[0] != a[-1] + 1: continue
                xa = x0 + a[0] * 24
                loss = (band[:, xa:xa + 48] * (V[0][by:by + 21, xa:xa + 48] - V[1][by:by + 21, xa:xa + 48])).sum()
                if best is None or loss < best[0]: best = (loss, j)
            if best is None: break
            j = best[1]; runs[j:j + 2] = [runs[j] + runs[j + 1]]
        new = [(x0 + r[0] * 24, 1 if len(r) == 2 else 0) for r in runs[:8]]
        cont = [q for q in new if q in prev]
        need = len(new) - len(cont) - (8 - len(prev))                     # re-used slots must end SLACK rows early
        ending = [j for j in prevj if (picks[j][0], picks[j][2]) not in cont]
        ending.sort(key=lambda j: fg[by - SLACK:by, picks[j][0]:picks[j][0] + SIZES[picks[j][2]][0]].sum())
        # a slot can also jump to its new x with no gap if its X and pointer are rewritten on the boundary line itself
        # (not a badline): chained sprites need their pointer written there anyway, so the line's budget is shared
        free = 0 if by % 8 == 0 else max(0, (BUDGET - len(cont)) // 2)
        cut = ending[:max(0, need)]
        for j in cut[::-1][:free]: cut.remove(j)
        for j in cut: trim.add(j)
        prevj = []
        for (x, k) in new:
            prevj.append(len(picks)); picks.append((int(x), int(by), k, (x, k) in prev))
            count[by:by + 21] += 1
        prev = set(new)
    picks = [p + (j in trim,) for j, p in enumerate(picks)]
    return picks, None, count


BUDGET = 8                                                 # register writes a boundary line affords
MAXW = 2                                                   # X writes a raster line can afford besides plexing


def segs(p):
    """A pick's horizontal segments: [(first row, last row + 1, x)] in screen lines (mid-sprite X shifts)."""
    x, y, k = p[:3]; h = SIZES[k][1] - (SLACK if len(p) > 4 and p[4] else 0)
    sh = p[5] if len(p) > 5 else ()
    rows = [y] + [y + r for r, _ in sh] + [y + h]; xs = [x] + [nx for _, nx in sh]
    return [(rows[j], rows[j + 1], xs[j]) for j in range(len(xs))]


def shift_pass(want, picks):
    """Mid-sprite X shifts: each sprite's rows split into three chunks at ordinary lines (never a badline, never on a
    band's first lines where slots are re-used), each moved sideways to cover Rick's pixels no sprite reaches,
    within MAXW X writes per raster line."""
    fg = want >= 0
    picks = [tuple(p) + ((),) if len(p) < 6 else p for p in picks]
    starts = {p[1] for p in picks}
    writes = np.zeros(264, int)
    def claimmap(skip=None):
        cov = np.zeros((200, 320), int)
        for n, p in enumerate(picks):
            if n == skip: continue
            w = SIZES[p[2]][0]
            for a, b, x in segs(p): cov[a:min(b, 200), x:x + w] += 1
        return cov
    for _ in range(2):
        for n, p in enumerate(picks):
            x, y, k = p[:3]; w, h, pw, ph = SIZES[k]
            h -= SLACK if p[4] else 0
            cuts = []
            for r in (h // 3, 2 * h // 3):
                r -= r % ph
                while r < h and ((y + r) % 8 == 0 or any(0 <= y + r - s0 < 3 for s0 in starts)): r += ph
                if 0 < r < h and (not cuts or r > cuts[-1]): cuts.append(r)
            if not cuts: continue
            for a2, b2, _ in segs(p)[1:]: writes[a2] -= 1                 # undo this sprite's old shifts
            cov = claimmap(n)
            need = fg & (cov == 0)
            bounds = [0] + cuts + [h]; newsh = []; prevx = x
            for j in range(len(bounds) - 1):
                a, b = y + bounds[j], min(y + bounds[j + 1], 200)
                if j == 0: bx = x
                else:
                    best = (-1, x)
                    for nx in range(max(0, x - 24), min(320 - w, x + 24) + 1, 2):
                        g = need[a:b, nx:nx + w].sum() - 0.01 * abs(nx - x)
                        if g > best[0] + 0.5: best = (g, nx)
                    bx = best[1]
                    if need[a:b, bx:bx + w].sum() <= need[a:b, x:x + w].sum(): bx = x
                    if bx != prevx and writes[a] >= MAXW: bx = prevx
                if j and bx != prevx: newsh.append((bounds[j], bx)); writes[a] += 1
                prevx = bx
            picks[n] = p[:5] + (tuple(newsh),)
    return picks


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


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    frames = list(M.SHOTS[n]); M.extract(frames)
    cls = M.classes(frames)
    mt = np.load(os.path.join(M.ROOT, "out", "zx", "mattes.npy"))     # the Spectrum version's corrected mattes (4:3)
    for j, i in enumerate(frames if n in MATTE_SHOTS else []):         # cropped as the 4K frames were, then merged:
        m = mt[i][int(384 / 9 * 0.3):int(384 / 9 * 0.3) + 341]          # what they add (a lone trouser leg) is clothes,
        m = cv2.resize(m.astype(np.uint8), (320, 200), interpolation=cv2.INTER_AREA) > 0   # less small blobs
        if n in MATTE_ONLY:                                             # the matte is the figure: what the segmenter
            cls[j] = np.where(m, np.where(np.isin(cls[j], (2, 3)), cls[j], 4), 0)   # calls hair there is clothes too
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
        nl, lb = cv2.connectedComponents(add.astype(np.uint8))
        near = cv2.dilate((cls[j] != 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        for k in range(1, nl):
            if (near & (lb == k)).any(): cls[j][lb == k] = 4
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
    bg, hole = M.backdrop(frames, cls)
    pics, over, tg, ovc = [], [], [], []
    bases = []                                                          # one hair hue for the whole shot (it flickered)
    for i, c in zip(frames, cls):
        target.base = None; target(i, c)
        if target.base is not None: bases.append(target.base)
    hb = max(set(bases), key=bases.count) if bases else None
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
        picks = shift_pass(want, picks)
        img, cells = compose(bg, want, picks)
        img[bk] = solid[bk]
        rgb = M.PAL[img]; pics.append(rgb)
        tg.append(M.PAL[np.where(want >= 0, want, np.where(bk, solid, np.where(bg, M.BG_INK, M.BG_PAPER)))])
        o = (rgb * 0.6).astype(np.uint8)
        hues = [(255, 0, 255), (0, 255, 255), (255, 255, 0), (0, 255, 0)]
        for p in picks:
            w = SIZES[p[2]][0]
            for a, b, x in segs(p): cv2.rectangle(o, (int(x), int(a)), (int(x) + w - 1, int(b) - 1), hues[p[2]], 1)
        for cy, cx in zip(*np.nonzero(cells)): cv2.rectangle(o, (cx * 8, cy * 8), (cx * 8 + 7, cy * 8 + 7), (255, 0, 0), -1)
        over.append(o); ovc.append((cells, img.copy()))
        ks = np.bincount([p[2] for p in picks], minlength=4); nch = sum(p[3] for p in picks); ntr = sum(p[4] for p in picks)
        print(f"frame {i}: {len(picks)} sprites (plain {ks[0]}, X {ks[1]}, Y {ks[2]}, XY {ks[3]}), "
              f"{nch} self-plexed, {ntr} cut short, {sum(len(p[5]) for p in picks)} X shifts, max {count[:200].max()} per line incl. slack, {cells.sum()} overflow cells, {blk.sum()} solid colour-only cells, "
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
