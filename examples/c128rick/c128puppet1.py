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

SHOT = next((int(a) for a in sys.argv[1:] if a.isdigit()), 1)        # a close-up shot: 1, 6 or 8
KS = (2, 3, 4) if SHOT == 6 else (1, 2, 3)                          # key-picture counts tried
KA, KB = KS[1], KS[2]                                               # ... and given eye/mouth sprites
CELL = "cell" in sys.argv[1:]
SLIDE = "slide" in sys.argv[1:]                                     # one key picture slid about, nothing else
LAB = cv2.cvtColor(M.PAL.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
D = np.sqrt(((LAB[:, None] - LAB[None]) ** 2).sum(2))


MCB_BACK = {8, 9, 10}                                               # backdrop: c128mcb's multicolour version
WIDE = {9, 10}                                                      # whole figure in frame: key pictures slid, no face sprites


def load():
    f = os.path.join(M.OUT, f"puppet{SHOT}.npz")
    if not os.path.exists(f):
        import c128plan as P, c128layers as Ly
        frames, cls, bg, hb = P.prepare(SHOT)
        bits, ink, paper = Ly.bitmap(bg, np.full((200, 320), -1))[:3]
        np.savez_compressed(f, wants=np.stack([P.target(i, c, hb) for i, c in zip(frames, cls)]),
                            under=np.where(bits, ink, paper))
    z = np.load(f); wants, under = z["wants"], z["under"]
    if SHOT in MCB_BACK:                                                # the night wall from c128mcb (multicolour)
        g = os.path.join(M.OUT, f"mcback{SHOT}.npy")
        if not os.path.exists(g):
            import c128plan as P, c128mcb as MB
            frames, cls, bg, hb = P.prepare(SHOT)
            mid = list(frames)[len(frames) // 2]
            if SHOT in MB.STATIC:                                       # panning: one fixed wall, Rick moved with
                static, sh, w2 = MB.static_back(SHOT, frames, bg, list(wants))   # the pan taken out
                np.save(g.replace("mcback", "mcwants"), np.array(w2))
            else:
                static = MB.backdrop(SHOT, mid, bg)
            np.save(g, MB.frame(np.full((200, 320), -1), static)[0])
        under = np.load(g)
        if os.path.exists(g.replace("mcback", "mcwants")): wants = np.load(g.replace("mcback", "mcwants"))
    return wants, under


def shift(a, dy, dx):
    out = np.full_like(a, -1); h, w = a.shape
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = a[ys, xs]; return out


def mic_traced():
    """The mic traced from the 4K frames: their median (the mic holds still, his face moves behind it), the mic
    being the grey there (low saturation, against skin and hair), its largest blob reaching the bottom; then a
    multicolour sprite: 16x8 4K px per fat pixel, the nearest of black / dark grey / grey / light grey / white."""
    Y0, X0, X1 = 1200, 800, 1760
    F = np.stack([cv2.imread(os.path.join(M.HI, f"{i}.png"))[Y0:, X0:X1] for i in M.SHOTS[SHOT]])
    med = np.median(F, 0).astype(np.uint8)
    sat = cv2.cvtColor(med, cv2.COLOR_BGR2HSV)[..., 1]
    grey = (sat < 70).astype(np.uint8)
    grey = cv2.morphologyEx(grey, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(grey)
    ks = [k for k in range(1, n) if st[k, cv2.CC_STAT_TOP] + st[k, cv2.CC_STAT_HEIGHT] >= grey.shape[0] - 2]
    k = max(ks, key=lambda k: st[k, cv2.CC_STAT_AREA])
    mask = cv2.morphologyEx((cc == k).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)) > 0
    rgb = med[..., ::-1]
    cols = [M.BLACK, 11, 12, M.LGREY, M.WHITE]
    spr = np.full((200, 320), -1)
    for yy in range(Y0 // 8, 200):
        for xx in range(X0 // 16, X1 // 16):
            ys, xs = yy * 8 - Y0, xx * 16 - X0
            m = mask[ys:ys + 8, xs:xs + 16]
            if m.mean() < 0.5: continue
            c = cv2.cvtColor(rgb[ys:ys + 8, xs:xs + 16][m].mean(0).reshape(1, 1, 3).astype(np.uint8),
                             cv2.COLOR_RGB2LAB).reshape(3).astype(float)
            spr[yy, 2 * xx:2 * xx + 2] = cols[int(np.argmin([((LAB[g] - c) ** 2).sum() for g in cols]))]
    ys, xs = np.where(spr >= 0)
    print(f"mic traced from the 4K median: rows {ys.min()}-{ys.max()}, x {xs.min()}-{xs.max()}")
    return spr


def mic_mask(wants):
    """The mic: the bottom-middle block whose colours hold still across the shot (it is on a stand)."""
    st = (wants == wants[0]).all(0) & (wants[0] >= 0)
    st[:150] = False
    n, cc, stats, _ = cv2.connectedComponentsWithStats(st.astype(np.uint8))
    if n < 2: return np.zeros_like(st)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return cc == k


FEAT = {"eye L": (33, 133, 48), "eye R": (362, 263, 48), "mouth": (61, 291, 72)}   # landmark pair, patch width
PH = 21                                                                 # patch height: one sprite tall


def features(wants, under):
    """Centre of each eye and the mouth per frame on the C64 grid: from the face landmarker on the 4K frame where
    it finds the face, else tracked on from the frame before by template matching on the C64 target."""
    f = os.path.join(M.OUT, f"feat{SHOT}.npy")
    if os.path.exists(f): return np.load(f)
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=BaseOptions(
        model_asset_path=os.path.join(M.ROOT, "out", "models", "face_landmarker.task"))))
    T = len(wants); out = np.full((T, len(FEAT), 2), np.nan)
    rgbs = [M.PAL[np.where(w >= 0, w, under)].astype(np.float32) for w in wants]
    for t, i in enumerate(M.SHOTS[SHOT]):
        im = np.ascontiguousarray(cv2.imread(os.path.join(M.HI, f"{i}.png"))[..., ::-1])
        r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=im))
        if r.face_landmarks:
            L = r.face_landmarks[0]
            for j, (a, b, _) in enumerate(FEAT.values()):
                out[t, j] = [(L[a].x + L[b].x) * 160, (L[a].y + L[b].y) * 100]
            continue
        # track from the frame before: the features move together (one offset for all, the face is rigid)
        best = None
        for dy in range(-4, 17):
            for dx in range(-8, 13, 2):
                e = n = 0
                for j, (_, _, w) in enumerate(FEAT.values()):
                    x, y = out[t - 1, j]; x0, y0 = int(x) - w // 2, int(y) - PH // 2
                    if y0 + PH + dy > 200 or y0 + PH > 200: continue      # off the bottom: no say
                    a_ = rgbs[t - 1][y0:y0 + PH, x0:x0 + w]; b_ = rgbs[t][y0 + dy:y0 + dy + PH, x0 + dx:x0 + dx + w]
                    e += ((a_ - b_) ** 2).sum(); n += a_.size
                if n and (best is None or e / n < best[0]): best = (e / n, dy, dx)
        out[t] = out[t - 1] + [best[2], best[1]]
    np.save(f, out); return out


def patches(target, base, cent, mic):
    """Sprites over the puppet frame: for each feature, a row of 24-pixel multicolour sprites (12 fat pixels x 21
    rows) cut from the real frame round its centre. Colours: two shared by all sprites (black, skin) and one of its
    own; a pixel goes transparent where the puppet already shows something at least as close."""
    shared = [M.BLACK, M.LRED]
    out = base.copy(); used = []
    for j, (name, (_, _, w)) in enumerate(FEAT.items()):
        x, y = cent[j]
        if not np.isfinite(y) or y > 200 + PH // 2: continue
        x0, y0 = 2 * int(round((x - w / 2) / 2)), int(round(y - PH / 2))
        for k in range(w // 24):
            sx = x0 + 24 * k
            ys, xs = slice(max(0, y0), min(200, y0 + PH)), slice(max(0, sx), min(320, sx + 24))
            tg = np.where(target[ys, xs] >= 0, target[ys, xs], -1); bs = base[ys, xs]
            if tg.size == 0: continue
            vals, cnt = np.unique(tg[(tg >= 0) & ~np.isin(tg, shared)], return_counts=True)
            own = int(vals[cnt.argmax()]) if len(vals) else M.GREY
            cols = shared + [own]
            spr = np.full(tg.shape, -1)
            for yy in range(tg.shape[0]):
                for xx in range(0, tg.shape[1] - 1, 2):                 # fat pixels: a pair takes one value
                    want = tg[yy, xx]
                    if want < 0: continue
                    c = min(cols, key=lambda c: D[c, want])
                    if D[bs[yy, xx], want] <= D[c, want] or mic[ys][yy, xs][xx] >= 0: continue
                    spr[yy, xx:xx + 2] = c
            if (spr >= 0).any():
                out[ys, xs] = np.where(spr >= 0, spr, out[ys, xs]); used.append((name, y0, sx))
    return out, used


def extend_close(want, i, mm):
    """A close-up frame grown by the 25 rows below the crop, traced from its 4K: each new pixel (an 8x8 4K block) takes
    the label (colour, or -1 backdrop) of its nearest neighbours in colour among the whole frame (so collar, shirt
    and jacket colours are known, not only the face's); the mic's columns carried down and painted out."""
    import c128puppet as PP
    from sklearn.neighbors import KNeighborsClassifier
    HH = PP.HH
    im = PP.full(i).astype(np.float32)
    blk = cv2.resize(im, (320, HH), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor((blk / 255).astype(np.float32), cv2.COLOR_RGB2LAB).reshape(HH, 320, 3)
    ok = ~mm; ok[:20] = False
    knn = KNeighborsClassifier(7).fit(lab[:200][ok], want[ok])
    out = np.full((HH, 320), -1); out[:200] = want
    out[200:] = knn.predict(lab[200:].reshape(-1, 3)).reshape(HH - 200, 320)
    big = np.zeros((HH, 320), bool); big[:200] = mm
    big[200:] = mm[190:200].any(0)                                      # the grille goes on below the crop
    out = PP.unmic(out, big)
    n, cc = cv2.connectedComponents((out >= 0).astype(np.uint8))       # keep only what joins him above
    out[~np.isin(cc, np.unique(cc[:200][want >= 0]))] = -1
    return out


def main():
    wants, under = load(); T = len(wants)
    mic = mic_traced() if SHOT in (1, 6) else np.full((200, 320), -1); mm = mic >= 0   # shot 8: no mic
    print(f"shot {SHOT}: {T} frames; mic: {mm.sum()} pixels")
    import c128puppet as PP                                             # shot 7's helpers: mic infill, 4K rows below
    mm5 = cv2.dilate(mm.astype(np.uint8), np.ones((5, 7), np.uint8)) > 0
    clean = np.stack([PP.unmic(w, mm5) for w in wants])                 # the mic is drawn on its own
    if SHOT in WIDE:                                                    # whole figure in frame: no 4K rows needed
        clean = np.concatenate([clean, np.full((T, 25, 320), -1)], 1)
    else:
        clean = np.stack([extend_close(c, i, mm5) for c, i in zip(clean, M.SHOTS[SHOT])])   # 225 rows: room to move up
    def show(img): return np.where(img >= 0, img, under)
    def fe(img, t):
        a, b = show(img), show(wants[t]); m = (img >= 0) | (wants[t] >= 0)
        return D[a, b][m].mean()
    YS = range(-24, 49, 8) if CELL else range(-25, 49)               # up no further than the 4K reaches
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
    for K in KS:
        import itertools
        keys = min(itertools.combinations(range(T), K), key=lambda c: E[list(c)].min(0).sum())
        pick = [keys[int(np.argmin(E[list(keys), t]))] for t in range(T)]
        imgs = [np.where(mic >= 0, mic, shift(clean[k], *S[k, t])[:200]) for t, k in enumerate(pick)]
        res[K] = (keys, pick, imgs)
        print(f"K={K}: key frames {[k + 1 for k in keys]}, per frame {' '.join(str(k + 1) for k in pick)}, "
              f"moves {' '.join(f'{S[k, t][0]:+d},{S[k, t][1]:+d}' for t, k in enumerate(pick))}; "
              f"error {np.mean([E[k, t] for t, k in enumerate(pick)]):.1f}")
    if SLIDE:
        return slide_sheet(res[1], S, wants, under)
    if SHOT in WIDE:
        for K in KS: slide_sheet(res[K], S, wants, under, f"-K{K}")
        return
    # ---- eye and mouth sprites on top of the puppet
    FE = features(wants, under)
    for t in range(T):
        print(f"  frame {t + 1}: " + ", ".join(f"{n} {FE[t, j, 0]:.0f},{FE[t, j, 1]:.0f}" for j, n in enumerate(FEAT)))
    pat, nspr = {}, {}
    for K in (KA, KB):
        imgs, lines = [], np.zeros((T, 200), int); nspr[K] = []
        for t in range(T):
            im, used = patches(wants[t], show(res[K][2][t]), FE[t], mic); nspr[K].append(len(used))
            im = np.where(mic >= 0, mic, im); imgs.append(im)
            for _, y0, _ in used: lines[t, max(0, y0):min(200, y0 + PH)] += 1
        mic_rows = np.where((mic >= 0).any(1))[0]
        if len(mic_rows): lines[:, mic_rows] += int(np.ceil(np.ptp(np.where((mic >= 0).any(0))[0] + 1) / 24))
        pat[K] = imgs
        print(f"K={K} + sprites: error {np.mean([fe(imgs[t], t) for t in range(T)]):.1f} "
              f"(without {np.mean([fe(res[K][2][t], t) for t in range(T)]):.1f}); "
              f"sprites on one line at most {lines.max()} (mic included)")
    def rgb(img): return M.PAL[show(img)].astype(np.uint8)
    rows = []
    for t, i in enumerate(M.SHOTS[SHOT]):
        src = cv2.resize(cv2.imread(os.path.join(M.HI, f"{i}.png"))[..., ::-1], (320, 200), interpolation=cv2.INTER_AREA)
        tiles = [src, rgb(wants[t]), rgb(res[KA][2][t]), rgb(pat[KA][t]), rgb(pat[KB][t])]
        row = np.hstack([np.pad(x, ((2, 2), (2, 2), (0, 0))) for x in tiles])
        rows.append(row)
    sheet = np.vstack(rows)
    hdr = np.zeros((16, sheet.shape[1], 3), np.uint8)
    for j, txt in enumerate(["video", "C64 target", f"{KA} key pictures", f"{KA} keys + eye/mouth sprites", f"{KB} keys + eye/mouth sprites"]):
        cv2.putText(hdr, txt, (j * 324 + 6, 12), cv2.FONT_HERSHEY_PLAIN, 0.9, (255, 255, 255), 1)
    tag = "-cell" if CELL else ""
    Image.fromarray(np.vstack([hdr, sheet])).save(os.path.join(M.OUT, f"puppet{SHOT}{tag}.png"))
    fr = [Image.fromarray(np.hstack([rgb(wants[t]), np.zeros((200, 8, 3), np.uint8), rgb(pat[KA][t])]))
          .resize((1296, 400), Image.NEAREST) for t in range(T)]
    fr[0].save(os.path.join(M.OUT, f"puppet{SHOT}{tag}.gif"), save_all=True, append_images=fr[1:], duration=80, loop=0)
    # comparison sheet: video grab next to the sprite puppet (2 key pictures + eye/mouth sprites + mic)
    np.save(os.path.join(M.OUT, f"seq{SHOT}{tag}.npy"), np.array([rgb(x) for x in pat[KA]]).astype(np.uint8))
    K = KA; pairs = []
    for t, i in enumerate(M.SHOTS[SHOT]):
        src = cv2.resize(cv2.imread(os.path.join(M.HI, f"{i}.png"))[..., ::-1], (320, 200), interpolation=cv2.INTER_AREA)
        k = res[K][1][t]; dy, dx = S[k, t]
        im = np.hstack([src, np.zeros((200, 4, 3), np.uint8), rgb(pat[K][t])])
        im = cv2.copyMakeBorder(im, 0, 14, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        cv2.putText(im, f"frame {i}: video", (4, 210), cv2.FONT_HERSHEY_PLAIN, 0.8, (255, 255, 255), 1)
        cv2.putText(im, f"puppet: key {k + 1} moved {dy:+d},{dx:+d}, {nspr[K][t]} face sprites", (328, 210),
                    cv2.FONT_HERSHEY_PLAIN, 0.8, (255, 255, 255), 1)
        pairs.append(cv2.copyMakeBorder(im, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(40, 40, 40)))
    pairs += [np.zeros_like(pairs[0])] * (-T % 3)
    Image.fromarray(np.vstack([np.hstack(pairs[i:i + 3]) for i in range(0, len(pairs), 3)])).save(
        os.path.join(M.OUT, f"compare{SHOT}{tag}.png"))


def slide_sheet(r, S, wants, under, tag=None):
    """Video next to the one key picture, slid to each frame: the whole puppet is a move."""
    keys, pick, imgs = r; T = len(wants); tag = tag or "-slide" + ("-cell" if CELL else "")
    def rgb(img): return M.PAL[np.where(img >= 0, img, under)].astype(np.uint8)
    np.save(os.path.join(M.OUT, f"seq{SHOT}{tag}.npy"), np.array([rgb(x) for x in imgs]).astype(np.uint8))
    pairs = []
    for t, i in enumerate(M.SHOTS[SHOT]):
        src = cv2.resize(cv2.imread(os.path.join(M.HI, f"{i}.png"))[..., ::-1], (320, 200), interpolation=cv2.INTER_AREA)
        k = pick[t]; dy, dx = S[k, t]
        im = np.hstack([src, np.zeros((200, 4, 3), np.uint8), rgb(imgs[t])])
        im = cv2.copyMakeBorder(im, 0, 14, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        cv2.putText(im, f"frame {i}: video", (4, 210), cv2.FONT_HERSHEY_PLAIN, 0.8, (255, 255, 255), 1)
        cv2.putText(im, f"frame {k + M.SHOTS[SHOT][0]} slid {dy:+d},{dx:+d}", (328, 210),
                    cv2.FONT_HERSHEY_PLAIN, 0.8, (255, 255, 255), 1)
        pairs.append(cv2.copyMakeBorder(im, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(40, 40, 40)))
    pairs += [np.zeros_like(pairs[0])] * (-T % 3)
    Image.fromarray(np.vstack([np.hstack(pairs[i:i + 3]) for i in range(0, len(pairs), 3)])).save(
        os.path.join(M.OUT, f"compare{SHOT}{tag}.png"))
    fr = [Image.fromarray(rgb(imgs[t])).resize((640, 400), Image.NEAREST) for t in range(T)]
    fr[0].save(os.path.join(M.OUT, f"puppet{SHOT}{tag}.gif"), save_all=True, append_images=fr[1:], duration=80, loop=0)


if __name__ == "__main__":
    main()
