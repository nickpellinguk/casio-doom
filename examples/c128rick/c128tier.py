"""Shot 7 in two tiers of multicolour sprites over a static backdrop.

  body: a grid of sprites following his body's centre, its pixels redrawn only every K frames (between
        redraws it just moves with him: positions only);
  overlays: sprites over his head (hair + face) and each hand, redrawn every frame, in front of the body,
        clear everywhere off the head / hand.
Each sprite: 12 fat px x 21, 00 clear, 01 black, 10 its own colour, 11 jacket grey (shared).

Cost per frame: a sprite whose bytes changed costs 8 (mask of changed bytes) + the changed bytes; a new sprite
63; 3 bytes per moved sprite position (overlays) or 2 for the whole body grid; 1 per own-colour change.
Lines over 8 sprites: body cells fully under an overlay are dropped first; what is still over is counted.
Usage: python3 c128tier.py [K values, e.g. 1,2,3,4]  -> out/c128/tier7.png, tier7-K{k}.gif"""
import os, sys
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
import c128mock as M
import c128plan as P
import c128layers as Ly

S1, S2 = M.BLACK, 11
OWN = [M.LRED, M.LGREY, M.GREY, M.ORANGE, M.WHITE, M.BROWN, M.YELLOW]
LAB = cv2.cvtColor(M.PAL.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
BCOLS, BROWS = 7, 10
N = 7


def sprite(tgt, under, x, y, prev=None):
    """One multicolour sprite at (x, y) for target tgt (-1: leave clear) -> codes 21x12, own colour."""
    t = np.full((21, 24), -1); u = np.zeros((21, 24), int)
    a0, b0 = max(0, -y), max(0, -x); a1, b1 = min(21, 200 - y), min(24, 320 - x)
    if a1 > a0 and b1 > b0:
        t[a0:a1, b0:b1] = tgt[y + a0:y + a1, x + b0:x + b1]; u[a0:a1, b0:b1] = under[y + a0:y + a1, x + b0:x + b1]
    need = (t >= 0).reshape(21, 12, 2).any(-1)
    if not need.any(): return np.zeros((21, 12), np.uint8), 0
    Lt = LAB[np.where(t >= 0, t, u)]
    e = lambda c: np.linalg.norm(LAB[c] - Lt, axis=-1).reshape(21, 12, 2).sum(-1)
    base = [e(u), e(np.full((21, 24), S1)), None, e(np.full((21, 24), S2))]
    best = None
    for o in OWN:
        st = np.stack([base[0], base[1], e(np.full((21, 24), o)), base[3]]); s = st.min(0)[need].sum()
        if prev is not None and o == prev: s *= 0.9                       # keep last colour unless clearly worse
        if best is None or s < best[0]: best = (s, o, st)
    _, o, st = best
    return np.where(need, st.argmin(0), 0).astype(np.uint8), o


def draw(pic, codes, own, x, y):
    pal = np.array([-1, S1, own, S2]); v = np.repeat(pal[codes], 2, 1)
    a0, b0 = max(0, -y), max(0, -x); a1, b1 = min(21, 200 - y), min(24, 320 - x)
    if a1 <= a0 or b1 <= b0: return
    v = v[a0:a1, b0:b1]; d = pic[y + a0:y + a1, x + b0:x + b1]; d[v >= 0] = v[v >= 0]


def tobytes(c):
    c = c.astype(np.uint8)
    return ((c[:, 0::4] << 6) | (c[:, 1::4] << 4) | (c[:, 2::4] << 2) | c[:, 3::4]).ravel()


def dcost(old, new):
    if old is None: return 63
    ch = int((tobytes(old) != tobytes(new)).sum())
    return 8 + ch if ch else 0


def regions(c, want):
    """Overlay boxes: head (hair + face) and each hand (skin pieces), as tiles of 24x21 from each box's corner."""
    out = []
    head = cv2.dilate(np.isin(c, (1, 3)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    hands = (c == 2) & (want >= 0)
    nl, lb, st, _ = cv2.connectedComponentsWithStats(hands.astype(np.uint8))
    parts = [("head", head & (want >= 0))]
    for j in sorted(range(1, nl), key=lambda j: st[j, 0]):                # hands left to right
        if st[j, 4] >= 60: parts.append((f"hand{len(parts)}", cv2.dilate((lb == j).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0))
    for name, m in parts:
        m = m & (want >= 0)
        if not m.any(): continue
        ys, xs = np.nonzero(m); x0 = int(xs.min()) & ~1; y0 = int(ys.min())
        nx = (xs.max() - x0) // 24 + 1; ny = (ys.max() - y0) // 21 + 1
        out.append((name, m, x0, y0, int(nx), int(ny)))
    return out


def run(wants, clss, under, K):
    cen = np.array([np.argwhere(w >= 0).mean(0) for w in wants])
    cen = np.array([np.median(cen[max(0, j - 2):j + 3], 0) for j in range(len(cen))])
    body = None; bpos = None; ov_prev = {}; costs = []; des = []; dhh = []; over = []; pics = []
    for f, (w, c) in enumerate(zip(wants, clss)):
        bx, by = int(round(cen[f, 1] - BCOLS * 12)) & ~1, int(round(cen[f, 0] - BROWS * 10.5))
        cost = 0
        regs = regions(c, w)
        if f % K == 0:                                             # body redraw: drawn where he is now, without
            hh = np.zeros((200, 320), bool)                        # head and hands (those are overlays): jacket
            for _, m, *_ in regs: hh |= cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0   # behind a
            torso = cv2.morphologyEx(((c == 4) & (w >= 0)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)) > 0
            bw = np.where(hh, np.where(torso, S2, -1), w)          # hand inside his outline, nothing outside it
            nb = {}
            for r in range(BROWS):
                for q in range(BCOLS):
                    pc = body[(r, q)] if body else None
                    cd, o = sprite(bw, under, bx + q * 24, by + r * 21, pc[1] if pc else None)
                    nb[(r, q)] = (cd, o)
                    if cd.any() or (pc and pc[0].any()):
                        cost += dcost(pc[0] if pc else None, cd) + (1 if pc and pc[1] != o and cd.any() else 0)
            body = nb; borg = (bx, by)
        else:                                                      # in between: the old body moved with him
            bx, by = bx, by
        if bpos != (bx, by): cost += 2
        bpos = (bx, by)
        ov = {}
        for name, m, x0, y0, nx, ny in regs:
            tgt = w                                                # the whole box: what's under it is current
            for j in range(ny):
                for i in range(nx):
                    key = (name, j, i); pv = ov_prev.get(key)
                    cd, o = sprite(tgt, under, x0 + i * 24, y0 + j * 21, pv[1] if pv else None)
                    ov[key] = (cd, o, x0 + i * 24, y0 + j * 21)
                    cost += dcost(pv[0] if pv else None, cd) + (3 if not pv or pv[2:] != (x0 + i * 24, y0 + j * 21) else 0) \
                        + (1 if pv and pv[1] != o else 0)
        ov_prev = ov
        # sprites per line: body cells wholly under an overlay box are dropped
        cover = np.zeros((200, 320), bool)
        for (_, _, _), (cd, o, x, y) in ov.items(): cover[max(0, y):y + 21, max(0, x):x + 24] = True
        cnt = np.zeros(220, int); live = []
        for (r, q), (cd, o) in body.items():
            x, y = bx + q * 24, by + r * 21
            if not cd.any(): continue
            box = cover[max(0, y):max(0, y + 21), max(0, x):max(0, x + 24)]
            if box.size and box.all(): continue
            live.append((cd, o, x, y)); cnt[max(0, y):max(0, y + 21)] += 1
        for cd, o, x, y in ov.values():
            if cd.any(): cnt[max(0, y):max(0, y + 21)] += 1
        over.append(int((cnt[:200] > 8).sum()))
        pic = under.copy()
        for cd, o, x, y in live: draw(pic, cd, o, x, y)
        for cd, o, x, y in ov.values(): draw(pic, cd, o, x, y)
        pics.append(pic); costs.append(cost)
        fig = w >= 0; ref = np.where(fig, w, under)
        d = np.linalg.norm(LAB[pic] - LAB[ref], axis=-1)
        des.append(d[fig | (pic != under)].mean())
        hh = np.zeros_like(fig)
        for _, m, *_ in regs: hh |= m
        dhh.append(d[hh].mean() if hh.any() else 0)
    return costs, des, dhh, over, pics


def main():
    ks = [int(v) for v in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1, 2, 3, 4]
    frames, cls, bg, hb = P.prepare(N)
    bits, ink, paper = Ly.bitmap(bg, np.full((200, 320), -1))[:3]
    under = np.where(bits, ink, paper)
    wants = [P.target(i, c, hb) for i, c in zip(frames, cls)]
    print(f"shot {N}, {len(frames)} frames; body {BCOLS}x{BROWS} grid, redrawn every K frames; head and hands every frame")
    print(" K   first B   then B/frame   shot KB   dE Rick   dE head+hands   lines over 8 (per frame)")
    res = {}
    for K in ks:
        costs, des, dhh, over, pics = run(wants, cls, under, K)
        res[K] = pics
        print(f"{K:2d}  {costs[0]:7d}   {np.mean(costs[1:]):11.0f}   {sum(costs) / 1024:7.1f}   {np.mean(des):7.2f}"
              f"   {np.mean(dhh):13.2f}   {np.mean(over):6.1f}", flush=True)
        ims = [Image.fromarray(M.PAL[p].astype(np.uint8)).resize((640, 400), Image.NEAREST) for p in pics]
        ims[0].save(os.path.join(M.OUT, f"tier{N}-K{K}.gif"), save_all=True, append_images=ims[1:], duration=80, loop=0)
    pick = [1, 2, 3, 13, 14, 15]
    ref = np.hstack([M.PAL[np.where(wants[j] >= 0, wants[j], under)] for j in pick])
    rows = [ref] + [np.hstack([M.PAL[res[K][j]] for j in pick]) for K in ks]
    sheet = np.vstack(rows).astype(np.uint8)[..., ::-1]
    cv2.imwrite(os.path.join(M.OUT, f"tier{N}.png"), cv2.resize(sheet, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_NEAREST))


if __name__ == "__main__":
    main()
