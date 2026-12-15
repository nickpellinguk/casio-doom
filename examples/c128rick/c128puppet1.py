"""Shot 1 through a puppet lens: the close-up head as K key pictures slid into place (PC-side preview).

Shot 1 is 7 frames of a close-up: his head fills half the screen (180-270 hires pixels wide, full height),
bowing and turning while the camera holds still. The face slides almost rigidly (82-93% of its pixels match
after the best shift from one frame to the next); the hair less so, as the crown comes into view.

The puppet: K key pictures of the whole of Rick (taken from the frames, mic painted out, grown by the 25 rows
of the 4K frame below the crop so they can move up), each frame shows the
nearest one moved into place over the static backdrop, with the mic as its own layer in front (as in shot 7).
Moves are whole character cells (8x8) when CELL is set, so the head could be block-copied in the bitmap
(no sprites, no shifting); otherwise any even x / any y (a sprite mosaic could do that).

Writes out/c128/puppet1.png (video | puppet K=1 | K=2 | K=3 per frame) and puppet1.gif.
"""
import os, sys
import numpy as np, cv2
from PIL import Image

import c128mock as M

SHOT = 1
CELL = "cell" in sys.argv[1:]
LAB = cv2.cvtColor(M.PAL.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
D = np.sqrt(((LAB[:, None] - LAB[None]) ** 2).sum(2))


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


def mic_mask(wants):
    """The mic: the bottom-middle block whose colours hold still across the shot (it is on a stand)."""
    st = (wants == wants[0]).all(0) & (wants[0] >= 0)
    st[:150] = False
    n, cc, stats, _ = cv2.connectedComponentsWithStats(st.astype(np.uint8))
    if n < 2: return np.zeros_like(st)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return cc == k


def main():
    wants, under = load(); T = len(wants)
    mm = mic_mask(wants)
    mic = np.where(mm, wants[0], -1)
    print(f"shot {SHOT}: {T} frames; mic: {mm.sum()} pixels held still at the bottom")
    import c128puppet as PP                                             # shot 7's helpers: mic infill, 4K rows below
    mm5 = cv2.dilate(mm.astype(np.uint8), np.ones((3, 5), np.uint8)) > 0
    clean = np.stack([PP.unmic(w, mm5) for w in wants])                 # the mic is drawn on its own
    clean = np.stack([PP.extend(c, i) for c, i in zip(clean, M.SHOTS[SHOT])])   # 225 rows: room to move up
    def show(img): return np.where(img >= 0, img, under)
    def fe(img, t):
        a, b = show(img), show(wants[t]); m = (img >= 0) | (wants[t] >= 0)
        return D[a, b][m].mean()
    YS = range(-48, 49, 8) if CELL else range(-48, 49)
    XS = range(-48, 49, 8) if CELL else range(-48, 49, 2)
    E = np.zeros((T, T)); S = {}
    for s in range(T):
        for t in range(T):
            best = None
            for dy in YS:
                for dx in XS:
                    p = shift(clean[s], dy, dx)[:200]; p = np.where(mic >= 0, mic, p)
                    e = fe(p, t)
                    if best is None or e < best[0]: best = (e, dy, dx)
            E[s, t] = best[0]; S[s, t] = best[1:]
    res = {}
    for K in (1, 2, 3):
        import itertools
        keys = min(itertools.combinations(range(T), K), key=lambda c: E[list(c)].min(0).sum())
        pick = [keys[int(np.argmin(E[list(keys), t]))] for t in range(T)]
        imgs = [np.where(mic >= 0, mic, shift(clean[k], *S[k, t])[:200]) for t, k in enumerate(pick)]
        res[K] = (keys, pick, imgs)
        print(f"K={K}: key frames {[k + 1 for k in keys]}, per frame {' '.join(str(k + 1) for k in pick)}, "
              f"moves {' '.join(f'{S[k, t][0]:+d},{S[k, t][1]:+d}' for t, k in enumerate(pick))}; "
              f"error {np.mean([E[k, t] for t, k in enumerate(pick)]):.1f}")
    def rgb(img): return M.PAL[show(img)].astype(np.uint8)
    rows = []
    for t, i in enumerate(M.SHOTS[SHOT]):
        src = cv2.resize(cv2.imread(os.path.join(M.HI, f"{i}.png"))[..., ::-1], (320, 200), interpolation=cv2.INTER_AREA)
        tiles = [src, rgb(wants[t])] + [rgb(res[K][2][t]) for K in (1, 2, 3)]
        row = np.hstack([np.pad(x, ((2, 2), (2, 2), (0, 0))) for x in tiles])
        rows.append(row)
    sheet = np.vstack(rows)
    hdr = np.zeros((16, sheet.shape[1], 3), np.uint8)
    for j, txt in enumerate(["video", "C64 target", "puppet: 1 key picture", "2 key pictures", "3 key pictures"]):
        cv2.putText(hdr, txt, (j * 324 + 6, 12), cv2.FONT_HERSHEY_PLAIN, 0.9, (255, 255, 255), 1)
    tag = "-cell" if CELL else ""
    Image.fromarray(np.vstack([hdr, sheet])).save(os.path.join(M.OUT, f"puppet{SHOT}{tag}.png"))
    fr = [Image.fromarray(np.hstack([rgb(wants[t]), np.zeros((200, 8, 3), np.uint8), rgb(res[2][2][t])]))
          .resize((1296, 400), Image.NEAREST) for t in range(T)]
    fr[0].save(os.path.join(M.OUT, f"puppet{SHOT}{tag}.gif"), save_all=True, append_images=fr[1:], duration=80, loop=0)


if __name__ == "__main__":
    main()
