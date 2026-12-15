"""Shot 7 as a static backdrop with Rick drawn only by a grid of multicolour sprites, built to be deltaed.

The backdrop bitmap is fixed for the shot and never changes. Rick is a grid of COLS x ROWS multicolour sprites
(12 fat px x 21 rows each; 00 clear, 01 shared black, 10 the sprite's own colour, 11 shared jacket grey), its
rows reused down the screen by multiplexing. Three things are tried for how compressible it is:
  - screen: the grid fixed to the screen;
  - anchored: the grid follows his body (its centre of mass), so what is under each sprite stays the same;
  - steady: anchored, and a fat pixel keeps last frame's code unless a new one is better by more than TAU
    (Lab distance summed over its two pixels), the sprite its last own colour unless clearly worse.
Cost per frame: for each sprite, 8 bytes of changed-byte mask if any byte changed plus the changed bytes; 1 byte
for an own-colour change; 2 bytes for the grid's position.
Usage: python3 c128grid.py [shot=7]  -> out/c128/grid{n}.png, out/c128/grid{n}.gif (steady), and a table."""
import os, sys
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
import c128mock as M
import c128plan as P
import c128layers as Ly

COLS, ROWS = 7, 10
S1, S2 = M.BLACK, 11                                            # shared multicolour sprite colours
OWN = [M.LRED, M.LGREY, M.GREY, M.ORANGE, M.WHITE, M.BROWN, M.YELLOW]
TAU = 12.0
LAB = cv2.cvtColor(M.PAL.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)


def lab(img): return LAB[img]


def encode(want, under, x0, y0, prev, tau, rx=None):
    """-> codes (ROWS, COLS, 21, 12), own (ROWS, COLS), picture."""
    W, H = COLS * 24, ROWS * 21
    rx = np.zeros(ROWS, int) if rx is None else np.asarray(rx)
    yy, xx = np.indices((H, W)); sy, sx = yy + y0, xx + x0 + np.repeat(rx, 21)[:, None]
    on = (sy >= 0) & (sy < 200) & (sx >= 0) & (sx < 320)
    cy, cx = sy.clip(0, 199), sx.clip(0, 319)
    w = np.where(on, want[cy, cx], -1); u = under[cy, cx]
    tgt = np.where(w >= 0, w, u)                                # what each pixel should look like
    Lt = lab(tgt)
    pair = lambda a: a.reshape(H, W // 2, 2, *a.shape[2:])
    def err(col):                                               # summed over a fat pixel's two hires pixels
        c = np.broadcast_to(col, (H, W)) if np.ndim(col) == 0 else col
        return np.linalg.norm(pair(lab(c) - Lt), axis=-1).sum(2)
    e = [err(u), err(S1), None, err(S2)]
    codes = np.zeros((ROWS, COLS, 21, 12), np.uint8); own = np.zeros((ROWS, COLS), int)
    rick = pair(w >= 0).any(2)
    for r in range(ROWS):
        for c in range(COLS):
            sl = np.s_[r * 21:r * 21 + 21, c * 12:c * 12 + 12]
            if not rick[sl].any(): continue                     # nothing of him here: sprite stays clear
            cand = []
            for o in OWN:
                eo = err(o)[sl]; stack = np.stack([e[0][sl], e[1][sl], eo, e[3][sl]])
                cand.append((stack.min(0)[rick[sl]].sum(), o, stack))
            best = min(cand)
            if prev is not None:
                po = prev[1][r, c]; pc = next((x for x in cand if x[1] == po), None)
                if pc is not None and pc[0] <= best[0] * 1.1 + tau: best = pc
            _, o, stack = best; own[r, c] = o
            k = stack.argmin(0)
            k = np.where(rick[sl], k, 0)                        # off him: clear
            if prev is not None:
                pk = prev[0][r, c]; ek = np.take_along_axis(stack, pk[None].astype(int), 0)[0]
                keep = ek <= stack.min(0) + tau
                k = np.where(keep & (rick[sl] | (pk == 0)), pk, k)
            codes[r, c] = k
    pic = under.copy()
    for r in range(ROWS):
        for c in range(COLS):
            pal = np.array([-1, S1, own[r, c], S2])
            v = np.repeat(pal[codes[r, c]], 2, 1)
            ys, xs = y0 + r * 21, x0 + rx[r] + c * 24
            a0, b0 = max(0, -ys), max(0, -xs); a1, b1 = min(21, 200 - ys), min(24, 320 - xs)
            if a1 <= a0 or b1 <= b0: continue
            v = v[a0:a1, b0:b1]; dst = pic[ys + a0:ys + a1, xs + b0:xs + b1]
            dst[v >= 0] = v[v >= 0]
    return codes, own, pic


def tobytes(codes):
    k = codes.astype(np.uint8)
    return ((k[..., 0::4] << 6) | (k[..., 1::4] << 4) | (k[..., 2::4] << 2) | k[..., 3::4]).reshape(ROWS, COLS, 63)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    frames, cls, bg, hb = P.prepare(n)
    bits, ink, paper = Ly.bitmap(bg, np.full((200, 320), -1))[:3]
    under = np.where(bits, ink, paper)
    wants = [P.target(i, c, hb) for i, c in zip(frames, cls)]
    cen = np.array([np.argwhere(w >= 0).mean(0) for w in wants])            # (y, x) of his mass
    cen = np.array([np.median(cen[max(0, j - 2):j + 3], 0) for j in range(len(cen))])   # steadied
    variants = {"screen": (False, 0.0), "anchored": (True, 0.0), "steady": (True, TAU), "rows": ("rows", TAU)}
    fixed = (int(round(cen[:, 1].mean() - COLS * 12)) & ~1, int(round(cen[:, 0].mean() - ROWS * 10.5)))
    out = {}
    for name, (anch, tau) in variants.items():
        prev = None; pb = None; ppos = None; prx = np.zeros(ROWS, int); pw = None; prow = prx; tot = []; des = []; pics = []; lost = []
        for w, (cyv, cxv) in zip(wants, cen):
            x0, y0 = ((int(round(cxv - COLS * 12)) & ~1), int(round(cyv - ROWS * 10.5))) if anch else fixed
            y0 = min(y0, 200 - ROWS * 21 + 21)                    # keep the grid's top on his head
            rx = np.zeros(ROWS, int)
            if anch == "rows":                                    # each row follows its own band's motion
                y0 = fixed[1]; x0 = fixed[0]
                if prev is not None:
                    rx = prx.copy()
                    for r in range(ROWS):
                        a, b = max(0, y0 + r * 21), min(200, y0 + r * 21 + 21)
                        if b <= a: continue
                        cur, old = w[a:b], pw[a:b]
                        if not (cur >= 0).any(): continue
                        sc = []
                        for d in range(-8, 9, 2):         # band now vs band before, moved by d
                            sh = np.roll(old, d, 1)
                            sc.append((((cur >= 0) != (sh >= 0)) | ((cur != sh) & (cur >= 0))).sum() + abs(d) * 0.1)
                        rx[r] = prx[r] + (np.argmin(sc) * 2 - 8)
                        f = np.nonzero((cur >= 0).any(0))[0]   # keep him inside the row: recentre if he'd fall out
                        lo, hi = x0 + rx[r], x0 + rx[r] + COLS * 24
                        if f.min() < lo or f.max() >= hi:
                            rx[r] = (int((f.min() + f.max()) // 2 - COLS * 12 - x0)) & ~1
                prx = rx; pw = w
            codes, own, pic = encode(w, under, x0, y0, prev, tau, rx)
            b = tobytes(codes)
            if pb is None: cost = int((b != 0).any(-1).sum() * 63) + 2 + int((own > 0).sum())
            else:
                ch = (b != pb).sum(-1)
                cost = int((ch > 0).sum() * 8 + ch.sum()) + int((own != prev[1]).sum()) + (2 if (x0, y0) != ppos else 0) \
                    + (int((rx != prow).sum()) if anch == "rows" else 0)
            tot.append(cost); prev = (codes, own); pb = b; ppos = (x0, y0); prow = rx.copy()
            fig = w >= 0
            des.append(np.linalg.norm(lab(pic) - lab(np.where(fig, w, under)), axis=-1)[fig].mean())
            gx = np.zeros((200, 320), bool)
            for r in range(ROWS): gx[max(0, y0 + r * 21):max(0, y0 + r * 21 + 21), max(0, x0 + rx[r]):max(0, x0 + rx[r] + COLS * 24)] = True
            lost.append(int((fig & ~gx).sum())); pics.append(pic)
        out[name] = pics
        live = int((pb != 0).any(-1).sum())
        print(f"{name:9}  first frame {tot[0]:5d} B, then {np.mean(tot[1:]):6.0f} B/frame (max {max(tot[1:])}), "
              f"shot {sum(tot) / 1024:5.1f} KB | dE Rick {np.mean(des):.2f} | sprites in use {live} | "
              f"his pixels outside grid {np.mean(lost):.0f}/frame", flush=True)
    pick = [0, 6, 12, 18, 24]
    rows = [np.hstack([M.PAL[out[k][j]] for j in pick]) for k in variants]
    ref = np.hstack([M.PAL[np.where(wants[j] >= 0, wants[j], under)] for j in pick])
    sheet = np.vstack([ref] + rows).astype(np.uint8)
    cv2.imwrite(os.path.join(M.OUT, f"grid{n}.png"), cv2.resize(sheet[..., ::-1], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
    ims = [Image.fromarray(M.PAL[p].astype(np.uint8)).resize((640, 400), Image.NEAREST) for p in out["steady"]]
    ims[0].save(os.path.join(M.OUT, f"grid{n}.gif"), save_all=True, append_images=ims[1:], duration=80, loop=0)


if __name__ == "__main__":
    main()
