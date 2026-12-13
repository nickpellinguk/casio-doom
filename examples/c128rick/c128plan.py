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
CHOICE = [0, 1, 2, 8, 9, 10, 11, 12, 15, 6, 14]          # colours Rick's pixels may map to
SIZES = [(24, 21, 2, 1), (48, 21, 4, 1), (24, 42, 2, 2), (48, 42, 4, 2)]   # w, h, fat px w, h
WEIGHT = {0: 1.0, 1: 0.72, 2: 0.8, 3: 0.6}                # expanded sprites lose detail: prefer plain ones
SLACK = 2


def target(i, c):
    """Rick at 320x200 as palette indices (-1 outside): colours, outline, detail lines."""
    f = cv2.imread(os.path.join(M.HI, f"{i}.png"))
    g4 = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
    rgb = cv2.resize(f, (320, 200), interpolation=cv2.INTER_AREA)[..., ::-1].astype(int)
    fig = cv2.morphologyEx((c != 0).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    lab = lambda a: cv2.cvtColor(np.uint8(a).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(int)
    pl, px = lab(PAL[CHOICE]), lab(np.clip(rgb * 1.15 + 10, 0, 255)).reshape(200, 320, 3)   # lifted a little
    d = ((px[:, :, None, :] - pl[None, None]) ** 2).sum(-1).astype(float)
    skin = np.isin(c, (2, 3)) & fig
    d[skin, CHOICE.index(M.LRED)] *= 0.5                      # skin prefers the shared skin colour
    want = np.where(fig, np.array(CHOICE)[d.argmin(-1)], -1)
    gb = cv2.GaussianBlur(g4, (0, 0), 2)
    lines = ((cv2.GaussianBlur(gb, (0, 0), 16) - gb) > 7).reshape(200, 8, 320, 8).mean((1, 3)) >= 0.3
    want[fig & lines] = M.BLACK
    out = cv2.dilate(fig.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    want[out & ~fig] = M.BLACK                                # 1-px outline outside the figure
    return want


def plan(want):
    """Greedy cover of Rick's pixels by sprites under the 8-per-line rule -> list of (x, y, size)."""
    fg = want >= 0; U = fg.copy(); count = np.zeros(200 + 48, int); picks = []
    while len(picks) < 160:
        S = np.pad(U.astype(np.int32), ((0, 48), (0, 48))).cumsum(0).cumsum(1)
        S = np.pad(S, ((1, 0), (1, 0)))
        best = None
        for k, (w, h, _, _) in enumerate(SIZES):
            g = S[h:h + 200, w:w + 320] - S[:200, w:w + 320] - S[h:h + 200, :320] + S[:200, :320]
            full = np.r_[(count >= 8).astype(int)]
            c = np.r_[0, np.cumsum(full)]
            ok = (c[np.arange(200) + min(h + SLACK, 248 - 200 + h)] - c[np.arange(200)]) == 0   # rows y..y+h+slack free
            sc = np.where(ok[:, None], g * WEIGHT[k], -1)
            y, x = np.unravel_index(sc.argmax(), sc.shape)
            if best is None or sc[y, x] > best[0]: best = (sc[y, x], x, y, k)
        s, x, y, k = best
        if s < 24: break
        w, h = SIZES[k][:2]
        picks.append((x, y, k)); U[y:y + h, x:x + w] = False; count[y:y + h + SLACK] += 1
    return picks, U, count


def compose(bg, want, picks):
    """Backdrop, overflow cells, then the sprites (first picked in front) -> palette image, overflow cell count."""
    fg = want >= 0
    claim = np.full((200, 320), -1)
    for n, (x, y, k) in enumerate(picks):
        w, h = SIZES[k][:2]
        r = claim[y:y + h, x:x + w]; r[(r < 0) & fg[y:y + h, x:x + w]] = n
    spr = np.full((200, 320), -1)
    for n, (x, y, k) in enumerate(picks):
        w, h, pw, ph = SIZES[k]
        mine = (claim == n)
        ws = want[mine]; ws = ws[~np.isin(ws, SHARED)]
        own = int(np.bincount(ws).argmax()) if len(ws) else M.ORANGE
        have = SHARED + (own,)
        for yy in range(y, min(y + h, 200), ph):
            for xx in range(x, min(x + w, 320), pw):
                m = mine[yy:yy + ph, xx:xx + pw]
                if m.sum() * 2 < m.size: continue
                v = int(np.bincount(want[yy:yy + ph, xx:xx + pw][m]).argmax())
                if v not in have: v = min(have, key=lambda z: np.abs(PAL[z] - PAL[v]).sum())
                blk = spr[yy:yy + ph, xx:xx + pw]; blk[mine[yy:yy + ph, xx:xx + pw] | (blk < 0)] = v
    img = np.where(bg, M.BG_INK, M.BG_PAPER)
    left = fg & (spr < 0)                                      # Rick's pixels no sprite drew
    cells = left.reshape(25, 8, 40, 8).sum((1, 3)) >= 4
    for cy, cx in zip(*np.nonzero(cells)):                     # overflow: hires cell, black + its commonest colour
        sl = np.s_[cy * 8:cy * 8 + 8, cx * 8:cx * 8 + 8]
        t = np.where(left[sl], want[sl], img[sl])
        p = np.bincount(t[t != M.BLACK].ravel(), minlength=16).argmax() if (t != M.BLACK).any() else M.WHITE
        img[sl] = np.where(t == M.BLACK, M.BLACK, p)
    img = np.where(spr >= 0, spr, img)
    return img, cells


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    frames = list(M.SHOTS[n]); M.extract(frames)
    cls = M.classes(frames); bg, hole = M.backdrop(frames, cls)
    pics, over, tg = [], [], []
    for i, c in zip(frames, cls):
        want = target(i, c)
        picks, U, count = plan(want)
        img, cells = compose(bg, want, picks)
        rgb = M.PAL[img]; pics.append(rgb)
        tg.append(M.PAL[np.where(want >= 0, want, np.where(bg, M.BG_INK, M.BG_PAPER))])
        o = (rgb * 0.6).astype(np.uint8)
        hues = [(255, 0, 255), (0, 255, 255), (255, 255, 0), (0, 255, 0)]
        for (x, y, k) in picks:
            w, h = SIZES[k][:2]; cv2.rectangle(o, (int(x), int(y)), (int(x) + w - 1, int(y) + h - 1), hues[k], 1)
        for cy, cx in zip(*np.nonzero(cells)): cv2.rectangle(o, (cx * 8, cy * 8), (cx * 8 + 7, cy * 8 + 7), (255, 0, 0), -1)
        over.append(o)
        ks = np.bincount([k for *_, k in picks], minlength=4)
        print(f"frame {i}: {len(picks)} sprites (plain {ks[0]}, X {ks[1]}, Y {ks[2]}, XY {ks[3]}), "
              f"max {count[:200].max() - 0} per line incl. slack, {cells.sum()} overflow cells, "
              f"{(want >= 0).sum()} figure px")
    a, b = 1, min(3, len(frames) - 1)
    up = lambda im: cv2.resize(im, (960, 600), interpolation=cv2.INTER_NEAREST)
    grid = np.vstack([np.hstack([up(tg[a]), up(pics[a]), up(over[a])]), np.hstack([up(tg[b]), up(pics[b]), up(over[b])])])
    cv2.imwrite(os.path.join(M.OUT, f"plan{n}.png"), grid[..., ::-1])
    print("->", os.path.join(M.OUT, f"plan{n}.png"))


if __name__ == "__main__":
    main()
