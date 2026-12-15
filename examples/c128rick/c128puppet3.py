"""Shot 3 through a puppet lens: the shoe close-up as two parts, shoe and trouser leg (PC-side preview).

Shot 3 is 13 frames of his shoe tapping by the mic-stand pole: the shoe rocks (flat, heel up, toe down), the
trouser leg sways and its cuff folds. The pole and the floor shadow are backdrop.

The puppet: Ks key shoes and Kt key trouser legs, cut from the frames (shoe = the black and greys of the shoe,
trousers = the light grey cloth and the rest, carried on down behind the shoe), each frame shows the nearest of each moved into place, trousers
behind, shoe in front. Moves are whole cells (8x8: a bitmap block copy) with "cell", else any even x / any y.

Writes out/c128/puppet3[-cell].png (key counts compared), compare3[-cell].png (video vs puppet), and a GIF.
"""
import os, sys, itertools
import numpy as np, cv2
from PIL import Image

import c128mock as M

SHOT = next((int(a) for a in sys.argv[1:] if a.isdigit()), 3)        # 3: shoe + trousers, 4: hand + jacket
CELL = "cell" in sys.argv[1:]
LAB = cv2.cvtColor(M.PAL.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
D = np.sqrt(((LAB[:, None] - LAB[None]) ** 2).sum(2))
SH = [(dy, dx) for dy in range(-24, 25, 8) for dx in range(-24, 25, 8)] if CELL else \
     [(dy, dx) for dy in range(-16, 17, 2) for dx in range(-16, 17, 2)]
if SHOT == 4:          # the body holds still bar a little drift (cells); the hand flies about (sprites: anywhere)
    SHB = [(dy, dx) for dy in range(-16, 17, 8) for dx in range(-16, 17, 8)]
    SHF = [(dy, dx) for dy in range(-40, 41, 2) for dx in range(-64, 65, 2)]
else:
    SHB = SHF = SH


def load():
    f = os.path.join(M.OUT, f"puppet{SHOT}.npz")
    if not os.path.exists(f):
        import c128plan as P, c128layers as Ly
        frames, cls, bg, hb = P.prepare(SHOT)
        bits, ink, paper = Ly.bitmap(bg, np.full((200, 320), -1))[:3]
        np.savez_compressed(f, wants=np.stack([P.target(i, c, hb) for i, c in zip(frames, cls)]),
                            under=np.where(bits, ink, paper))
    z = np.load(f); return z["wants"], z["under"]


def shift(a, dy, dx):
    out = np.full_like(a, -1); h, w = a.shape
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = a[ys, xs]; return out


FRONT = {3: [M.BLACK, 11, 12], 4: [M.LRED, M.ORANGE, 2, M.BROWN, 9]}  # colours of the front part per shot
LOWER = {3: 120, 4: 0}
NAMES = {3: ("shoe", "trousers"), 4: ("hand", "jacket")}[SHOT]                                                  # front part must reach below this row


def split(w):
    """Front part (shot 3: the shoe, the dark mass reaching the lower half; shot 4: the hand, the skin); the rest
    is the back part (trousers / jacket)."""
    dark = np.isin(w, FRONT[SHOT])
    n, cc, st, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
    keep = [k for k in range(1, n) if st[k, cv2.CC_STAT_TOP] + st[k, cv2.CC_STAT_HEIGHT] > LOWER[SHOT]
            and st[k, cv2.CC_STAT_AREA] > 400]
    shoe = np.isin(cc, keep)
    shoe = cv2.morphologyEx(shoe.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    shoe &= w >= 0
    if SHOT == 4:                                                       # the hand's outline and shade go with it
        ring = cv2.dilate(shoe.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        shoe |= ring & np.isin(w, [M.BLACK, 11, 12]) & (w != M.BLACK) | (ring & (w == 11)) | (ring & (w == 12))
        shoe |= cv2.dilate(shoe.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & (w == M.BLACK)
    tr = np.where(~shoe & (w >= 0), w, -1)
    for x in (np.where(shoe.any(0))[0] if SHOT == 3 else []):           # trouser cloth carries on down behind the
        last = -1                                                       # shoe, so a moved leg leaves no hole
        for y in range(200):
            if tr[y, x] >= 0 and not shoe[y, x]: last = tr[y, x]
            elif shoe[y, x] and last >= 0: tr[y, x] = last
    return np.where(shoe, w, -1), tr


def main():
    wants, under = load(); T = len(wants)
    shoes, trous = map(np.stack, zip(*[split(w) for w in wants]))
    # the mic-stand pole (backdrop layer of the pipeline, drawn in front of everything): character column 9
    pole = np.full((200, 320), -1); pole[:, 72] = pole[:, 79] = M.BLACK; pole[:, 73:79] = M.LGREY
    def show(img): return np.where(img >= 0, img, under) if SHOT == 4 else np.where(pole >= 0, pole, np.where(img >= 0, img, under))
    def ferr(img, t, region=None):
        a, b = show(img), show(wants[t]); m = (img >= 0) | (wants[t] >= 0)
        if region is not None: m &= region
        return D[a, b][m].sum(), m.sum()
    # each part on its own: error against the frame where that part (or the moved one) is
    def table(parts, real, SH):
        E, S = np.zeros((T, T)), {}
        for s in range(T):
            for t in range(T):
                reg = (real[t] >= 0)
                best = None
                for dy, dx in SH:
                    p = shift(parts[s], dy, dx)
                    e, n = ferr(p, t, reg | (p >= 0))
                    if best is None or e < best[0]: best = (e, dy, dx)
                E[s, t] = best[0]; S[s, t] = best[1:]
        return E, S
    if SHOT == 4:
        # one clean jacket: each frame's jacket with the hand's place filled from the other frames, lined up by
        # the jacket's own drift (best whole-cell move on the pixels both show)
        filled = []
        for b in range(T):
            pl = trous[b].copy()
            for o in sorted(range(T), key=lambda o: abs(o - b)):
                if o == b: continue
                def mis(dy, dx):
                    q = shift(trous[o], dy, dx); m = (q >= 0) & (pl >= 0)
                    return (q[m] != pl[m]).mean() if m.sum() > 2000 else 1
                dy, dx = min(SHB, key=lambda d: mis(*d))
                q = shift(trous[o], dy, dx); hole = (pl < 0) & (shoes[b] >= 0)
                pl[hole] = q[hole]
            hole = (pl < 0) & (shoes[b] >= 0); pl[hole] = M.BLACK          # never seen: the jacket is black there
            filled.append(pl)
        trous = np.stack(filled)
    Es, Ss = table(shoes, shoes, SHF); Et, St = table(trous, trous, SHB)
    def keys(E, K):
        k = min(itertools.combinations(range(T), K), key=lambda c: E[list(c)].min(0).sum())
        return k, [k[int(np.argmin(E[list(k), t]))] for t in range(T)]
    def puppet(Ks, Kt):
        ks, ps = keys(Es, Ks); kt, pt = keys(Et, Kt)
        imgs = []
        for t in range(T):
            b = shift(trous[pt[t]], *St[pt[t], t]); f = shift(shoes[ps[t]], *Ss[ps[t], t])
            im = np.where(f >= 0, f, b)
            if SHOT == 4:                                               # the pole travels with the jacket (camera)
                im = np.where(shift(pole, *St[pt[t], t]) >= 0, shift(pole, *St[pt[t], t]), im)
            imgs.append(im)
        e = np.mean([ferr(im, t)[0] / max(1, ferr(im, t)[1]) for t, im in enumerate(imgs)])
        return imgs, e, (ks, ps, kt, pt)
    res = {}
    for Ks, Kt in ([(1, 1), (2, 1), (3, 1), (4, 1)] if SHOT == 4 else [(1, 1), (2, 1), (2, 2), (3, 2), (3, 3), (4, 3)]):
        imgs, e, (ks, ps, kt, pt) = puppet(Ks, Kt); res[Ks, Kt] = (imgs, e, ps, pt)
        print(f"{NAMES[0]}s {Ks}, {NAMES[1]} {Kt}: error {e:5.1f}   {NAMES[0]} keys {[k + M.SHOTS[SHOT][0] for k in ks]} "
              f"per frame {' '.join(str(ks.index(k) + 1) for k in ps)}   {NAMES[1]} keys "
              f"{[k + M.SHOTS[SHOT][0] for k in kt]} per frame {' '.join(str(kt.index(k) + 1) for k in pt)}")
    def rgb(img): return M.PAL[show(img)].astype(np.uint8)
    tag = "-cell" if CELL else ""
    cols = [(1, 1), (2, 1), (3, 1)] if SHOT == 4 else [(2, 1), (3, 2), (4, 3)]
    rows = []
    for t, i in enumerate(M.SHOTS[SHOT]):
        src = cv2.resize(cv2.imread(os.path.join(M.HI, f"{i}.png"))[..., ::-1], (320, 200), interpolation=cv2.INTER_AREA)
        rows.append(np.hstack([np.pad(x, ((2, 2), (2, 2), (0, 0))) for x in
                               [src, rgb(wants[t])] + [rgb(res[c][0][t]) for c in cols]]))
    hdr = np.zeros((16, rows[0].shape[1], 3), np.uint8)
    for j, txt in enumerate(["video", "C64 target"] + [f"{a} {NAMES[0]}s + {b} {NAMES[1]}" for a, b in cols]):
        cv2.putText(hdr, txt, (j * 324 + 6, 12), cv2.FONT_HERSHEY_PLAIN, 0.9, (255, 255, 255), 1)
    Image.fromarray(np.vstack([hdr] + rows)).save(os.path.join(M.OUT, f"puppet{SHOT}{tag}.png"))
    C = (3, 2) if SHOT == 3 else (2, 1); imgs, _, ps, pt = res[C]
    ks = sorted(set(ps)); kt = sorted(set(pt))
    pairs = []
    for t, i in enumerate(M.SHOTS[SHOT]):
        src = cv2.resize(cv2.imread(os.path.join(M.HI, f"{i}.png"))[..., ::-1], (320, 200), interpolation=cv2.INTER_AREA)
        im = cv2.copyMakeBorder(np.hstack([src, np.zeros((200, 4, 3), np.uint8), rgb(imgs[t])]), 0, 14, 0, 0,
                                cv2.BORDER_CONSTANT, value=(0, 0, 0))
        cv2.putText(im, f"frame {i}: video", (4, 210), cv2.FONT_HERSHEY_PLAIN, 0.8, (255, 255, 255), 1)
        cv2.putText(im, f"puppet: {NAMES[0]} {ks.index(ps[t]) + 1} {Ss[ps[t], t][0]:+d},{Ss[ps[t], t][1]:+d}, {NAMES[1]} "
                    f"{kt.index(pt[t]) + 1} {St[pt[t], t][0]:+d},{St[pt[t], t][1]:+d}", (328, 210),
                    cv2.FONT_HERSHEY_PLAIN, 0.8, (255, 255, 255), 1)
        pairs.append(cv2.copyMakeBorder(im, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(40, 40, 40)))
    pairs += [np.zeros_like(pairs[0])] * (-T % 3)
    Image.fromarray(np.vstack([np.hstack(pairs[i:i + 3]) for i in range(0, len(pairs), 3)])).save(
        os.path.join(M.OUT, f"compare{SHOT}{tag}.png"))
    fr = [Image.fromarray(np.hstack([rgb(wants[t]), np.zeros((200, 8, 3), np.uint8), rgb(imgs[t])]))
          .resize((1296, 400), Image.NEAREST) for t in range(T)]
    fr[0].save(os.path.join(M.OUT, f"puppet{SHOT}{tag}.gif"), save_all=True, append_images=fr[1:], duration=80, loop=0)


if __name__ == "__main__":
    main()
