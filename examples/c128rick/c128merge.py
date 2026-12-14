"""Shot-wide library of colour sprites: each multicolour sprite is kept as its 12x21 grid of 2-bit codes (0 clear,
1 light red, 2 its own colour, 3 the shared second colour) with a mask of the fat pixels that can actually be seen
(not under the bitmap's ink, a hires sprite, or an earlier sprite). Sprites are merged greedily into prototypes
when, in one of four orientations (as is, mirrored left-right, upside down, both), they differ in at most a given
share of the pixels both can see; a prototype takes up the pixels only the newcomer can see. Every frame is then
redrawn from the library and compared with the original.

Usage: python3 c128merge.py 7 [thresholds, e.g. 0,0.02,0.05,0.1]
Writes out/c128/merge{n}.png: original | merged at each threshold, for two frames."""
import os, sys, pickle
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(__file__))
import c128mock as M
import c128plan as P
import c128layers as Ly

POS = 5                                                         # per placed sprite: x (2), y, pointer+flip, colour


def orients(c):
    return [c, c[:, ::-1], c[::-1], c[::-1, ::-1]]


def extract(r):
    """-> [(pick, code 21x12, care 21x12, own colour)] for one frame."""
    mc, bits, hs, s2 = r["mc"], r["bits"], r["hs"], r["s2"]
    resid = r["resid"]; picks = r["picks"]
    claim = np.full((200, 320), -1)
    for n, p in enumerate(picks):
        for a, b, x in P.segs(p):
            w = P.SIZES[p[2]][0]; c = claim[a:b, x:x + w]; c[(c < 0) & resid[a:b, x:x + w]] = n
    vis = ~bits & ~hs
    out = []
    for n, p in enumerate(picks):
        x, y, k = p[:3]; w, h, pw, ph = P.SIZES[k]
        mine = claim == n
        cols = mc[mine & (mc >= 0)]; cols = cols[(cols != M.LRED) & (cols != s2)]
        own = int(np.bincount(cols).argmax()) if len(cols) else 0
        code = np.zeros((21, 12), np.uint8); care = np.zeros((21, 12), bool)
        for j in range(21):
            for i in range(12):
                yy, xx = y + j * ph, x + i * pw
                if yy >= 200 or xx >= 320: continue
                sl = np.s_[yy:yy + ph, xx:xx + pw]
                m = mine[sl]
                if m.any():
                    v = mc[sl][m][0]
                    code[j, i] = 1 if v == M.LRED else (3 if v == s2 else (2 if v >= 0 else 0))
                    care[j, i] = (vis[sl] & m).any()
                else:                                           # clear here: would show if painted
                    care[j, i] = (vis[sl] & (claim[sl] < 0)).any()
        out.append((p, code, care, own))
    return out


def cluster(sprs, t):
    """Greedy: -> library [code, care], per sprite (index, orientation)."""
    lib = []; asg = []
    order = sorted(range(len(sprs)), key=lambda s: -sprs[s][2].sum())   # best-seen first
    res = [None] * len(sprs)
    for s in order:
        _, code, care, _ = sprs[s]
        best = None
        for li, (lc, lk) in enumerate(lib):
            for o, (c2, k2) in enumerate(zip(orients(code), orients(care))):
                both = lk & k2; nb = both.sum()
                if nb == 0: continue
                d = (lc != c2)[both].sum()
                if d <= t * max(nb, 1) and (best is None or d / nb < best[0]):
                    best = (d / nb, li, o)
        if best is None:
            lib.append([code.copy(), care.copy()]); res[s] = (len(lib) - 1, 0)
        else:
            _, li, o = best; lc, lk = lib[li]
            c2, k2 = orients(code)[o], orients(care)[o]
            add = k2 & ~lk; lc[add] = c2[add]; lk |= k2; res[s] = (li, o)
    return lib, res


def redraw(r, sprs, lib, res):
    s2 = r["s2"]; mc = np.full((200, 320), -1)
    for (p, _, _, own), (li, o) in zip(sprs, res):
        x, y, k = p[:3]; w, h, pw, ph = P.SIZES[k]
        code = orients(lib[li][0])[o]                           # the inverse of each flip is itself
        pal = np.array([-1, M.LRED, own, s2])
        for j in range(21):
            for i in range(12):
                yy, xx = y + j * ph, x + i * pw
                if yy >= 200 or xx >= 320 or not code[j, i]: continue
                sl = mc[yy:yy + ph, xx:xx + pw]; sl[sl < 0] = pal[code[j, i]]
    img = np.where(r["bits"], r["ink"], r["paper"])
    img = np.where(~r["bits"] & (mc >= 0), mc, img)
    return np.where(r["hs"], M.BLACK, img)


def lab(img):
    return cv2.cvtColor(M.PAL[img].astype(np.uint8), cv2.COLOR_RGB2LAB).astype(float)


def main():
    n = int(sys.argv[1])
    ts = [float(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 0.02, 0.05, 0.1, 0.2]
    cache = os.path.join(M.OUT, f"merge{n}.pkl")
    if os.path.exists(cache):
        raws = pickle.load(open(cache, "rb"))
    else:
        frames, cls, bg, hb = P.prepare(n); Ly.YDOUBLE_DE = Ly.YDOUBLE.get(n, 0); raws = []
        for i, c in zip(frames, cls):
            Ly.frame(bg, P.target(i, c, hb), pole=Ly.POLE.get(n), grey_paper=n in Ly.GREY_PAPER)
            raws.append({k: v for k, v in Ly.frame.raw.items()})
        pickle.dump(raws, open(cache, "wb"))
    per = [extract(r) for r in raws]
    allspr = [s for f in per for s in f]
    print(f"shot {n}: {len(raws)} frames, {len(allspr)} colour sprites, "
          f"{np.mean([s[2].mean() for s in allspr]) * 100:.0f}% of their pixels seen")
    print("threshold  library  flipped  sprite KB (lib + placements)  vs per-frame KB   dE all  dE Rick  worst frame")
    rows = []; base_kb = len(allspr) * (63 + 4) / 1024
    for t in ts:
        lib, res = cluster(allspr, t)
        flips = sum(o != 0 for _, o in res)
        kb = (len(lib) * 63 + len(allspr) * POS) / 1024
        des, dr, imgs = [], [], []; at = 0
        for r, sp in zip(raws, per):
            im = redraw(r, sp, lib, res[at:at + len(sp)]); at += len(sp)
            d = np.linalg.norm(lab(im) - lab(r["img"]), axis=-1)
            des.append(d.mean()); dr.append(d[r["want"] >= 0].mean()); imgs.append(im)
        print(f"{t:9.2f}  {len(lib):7d}  {flips:7d}  {kb:10.1f}                      {base_kb:7.1f}"
              f"        {np.mean(des):5.2f}  {np.mean(dr):6.2f}  {max(dr):6.2f}")
        rows.append(imgs)
    pick = [len(raws) // 3, 2 * len(raws) // 3]
    sheet = np.vstack([np.hstack([M.PAL[raws[f]["img"]]] + [M.PAL[im[f]] for im in rows]) for f in pick])
    sheet = cv2.cvtColor(sheet.astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(M.OUT, f"merge{n}.png"),
                cv2.resize(sheet, (sheet.shape[1] * 2, sheet.shape[0] * 2), interpolation=cv2.INTER_NEAREST))


if __name__ == "__main__":
    main()
