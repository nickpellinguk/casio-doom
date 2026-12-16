"""The outside (night) shots in multicolour bitmap mode: the whole screen is 160x200 with wide pixels, and each
4x8 cell shows the shared background colour (black) plus three colours of its own. Rick and the backdrop share the
bitmap; black hires sprites in front give his outline back at full resolution where the wide pixels lose it.
Writes out/c128/L/frames{n}.npy like c128layers.py.  Usage: python3 c128mcb.py 8"""
import os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import c128mock as M
import c128plan as P
import c128layers as Ly

MCB_SHOTS = {8, 9, 10}
BGPAL = [0, 1, 2, 6, 8, 9, 11, 12, 14, 15]                          # night colours the backdrop may use
GR = (0, 1, 11, 12, 15)
DARKEN_DROP = (14, 15)                                              # shots 9-10: left out


def backdrop(n, i, bgmask):
    """The frame outside Rick in palette colours (no lift: the night stays dark)."""
    f = cv2.resize(cv2.imread(os.path.join(M.HI, f"{i}.png")), (320, 200), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(float)
    pal = [k for k in BGPAL if n == 8 or k not in DARKEN_DROP]
    d = ((lab[:, :, None] - P.LAB[pal][None, None]) ** 2).sum(-1)
    q = np.array(pal)[d.argmin(-1)]
    if n != 8:                                                      # the arcade: anything bluish is deep blue (or
        L = lab[..., 0]; blu = lab[..., 2] < 122                    # black where dark, pale blue only where lit)
        q = np.where(blu, np.where(L < 32, M.BLACK, np.where(L > 150, 14, M.BLUE)), q)
    if n == 8:                                                      # the rebuilt wall: blue bricks, grey mortar;
        warm = cv2.morphologyEx((lab[..., 2] >= 135).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        mortar = cv2.dilate((~bgmask).astype(np.uint8), np.ones((1, 2), np.uint8)) > 0   # joints a full wide pixel
        L = lab[..., 0]                                             # the lit arch: orange, brown in its shade, black
        arch = np.where(L > 85, M.ORANGE, np.where(L > 50, M.BROWN, M.BLACK))
        q = np.where(warm, arch, np.where(mortar, 11, M.BLUE))
    return q


def nearest(v, have):
    o = [h for h in have if v not in GR or h in GR] or have
    return min(o, key=lambda h: np.linalg.norm(P.LAB[h] - P.LAB[v]))


def frame(want, bgc):
    full = np.where(want >= 0, want, bgc)
    a, b = full[:, 0::2], full[:, 1::2]; ra, rb = want[:, 0::2] >= 0, want[:, 1::2] >= 0
    w = np.where(a == b, a, np.where(a == M.BLACK, b, np.where(b == M.BLACK, a, np.where(rb & ~ra, b, a))))
    out = w.copy()                                                  # 200x160: each cell black + three of its own
    for cy in range(25):
        for cx in range(40):
            c = w[cy * 8:cy * 8 + 8, cx * 4:cx * 4 + 4]
            cnt = np.bincount(c.ravel(), minlength=16); cnt[M.BLACK] = 0
            have = [M.BLACK] + [int(k) for k in np.argsort(-cnt)[:3] if cnt[k]]
            lut = {int(v): nearest(int(v), have) for v in np.unique(c)}
            out[cy * 8:cy * 8 + 8, cx * 4:cx * 4 + 4] = np.vectorize(lut.get)(c)
    shown = np.repeat(out, 2, 1)
    hneed = (want == M.BLACK) & (shown != M.BLACK)
    hs, hp, cnt = Ly.hires_layer(hneed, np.zeros(264, int))
    img = np.where(hs, M.BLACK, shown)
    frame.raw = dict(fat=out, hs=hs, hpicks=hp, img=img)            # 200x160 fat-pixel colours per legal cell
    return img, dict(hires=len(hp), black_missed=int((hneed & ~hs).sum()), maxline=int(cnt[:200].max()))


TEX = 5.0                                                           # mortar contrast (grey levels)
STATIC = {9, 10}                                                    # one fixed screen: the pan taken out


def shift(a, dx, dy, fill):
    M_ = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(a.astype(np.float32), M_, (320, 200), flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_REPLICATE if fill is None else cv2.BORDER_CONSTANT,
                          borderValue=0 if fill is None else fill).astype(int)


def static_back(n, frames, bg, wants):
    """One fixed screen of the backdrop for a panning shot, with each frame's camera offset and Rick moved by it."""
    g = [cv2.resize(cv2.imread(os.path.join(M.HI, f"{i}.png"), 0), (320, 200), interpolation=cv2.INTER_AREA)
         .astype(np.float32) for i in frames]
    sh = [np.round(cv2.phaseCorrelate(g[len(g) // 2], x)[0]).astype(int) for x in g]
    qs = np.array([shift(backdrop(n, i, bg), -dx, -dy, -1) for i, (dx, dy) in zip(frames, sh)])
    rk = np.array([shift((w >= 0).astype(int), -dx, -dy, 0) > 0 for w, (dx, dy) in zip(wants, sh)])
    rk = np.array([cv2.dilate(r.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 for r in rk])
    static = np.zeros((200, 320), int)
    for y in range(200):                                        # each pixel: its commonest colour where seen
        for x in range(320):
            v = qs[:, y, x]; ok = (v >= 0) & ~rk[:, y, x]
            v = v[ok] if ok.any() else v[v >= 0]
            static[y, x] = np.bincount(v, minlength=16).argmax() if len(v) else 0
    gs = np.array([cv2.warpAffine(x, np.float32([[1, 0, -dx], [0, 1, -dy]]), (320, 200),
                                  borderMode=cv2.BORDER_REPLICATE) for x, (dx, dy) in zip(g, sh)])
    Ls = np.nanmedian(np.where(rk, np.nan, gs), 0); Ls = np.where(np.isnan(Ls), np.median(gs, 0), Ls)
    hp = Ls - cv2.GaussianBlur(Ls.astype(np.float32), (0, 0), 3)
    static = np.where((static == M.BLUE) & (hp > TEX), 14, static)   # the bricks' lit mortar back on the walls
    static = np.where((static == 14) & (hp < -TEX), M.BLUE, static)
    wants = [shift(w, -dx, -dy, None) for w, (dx, dy) in zip(wants, sh)]   # Rick moved with the camera offset
    return static, sh, wants


def main():
    n = int(sys.argv[1])
    frames, cls, bg, hb = P.prepare(n)
    wants = [P.target(i, c, hb) for i, c in zip(frames, cls)]
    for k, w in enumerate(wants):                                   # small pieces apart from him (something in an
        nl, lb, st, _ = cv2.connectedComponentsWithStats((w >= 0).astype(np.uint8))   # arch the segmenter took for
        if nl > 2:                                                  # a person) are backdrop
            big = st[1:, 4].max()
            wants[k] = np.where(np.isin(lb, [j for j in range(1, nl) if st[j, 4] < 0.2 * big]), -1, w)
    if n in STATIC:
        static, sh, wants = static_back(n, frames, bg, wants)
    pics, raws = [], []
    for i, want in zip(frames, wants):
        img, st = frame(want, static if n in STATIC else backdrop(n, i, bg))
        pics.append(M.PAL[img]); raws.append(frame.raw)
        print(f"frame {i}: " + ", ".join(f"{k} {v}" for k, v in st.items()), flush=True)
    np.save(os.path.join(Ly.OUT, f"frames{n}.npy"), np.array(pics))
    import pickle                                                   # the hardware data, for the C64 player
    pickle.dump(dict(kind="multi", frames=list(frames), raw=raws), open(os.path.join(Ly.OUT, f"hw{n}.pkl"), "wb"))


if __name__ == "__main__":
    main()
