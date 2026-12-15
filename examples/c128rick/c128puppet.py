"""Shot 7 as a puppet: a few head poses over one body that is sometimes flipped left-right (PC-side preview).

Starts from the per-frame C64-colour targets of the layered pipeline (c128plan.target: 320x200, palette index
per pixel, -1 where the backdrop shows). Shot 7's mirror axis is already moved to x = 159.5, so a flip is x -> 319 - x.

  body  rows from the chin line down. Two jackets ("left" and "third-left": the pair of frames that best stand in
        for all the others), each either way round: four states, L l r R. Each frame picks one, with a small shift.
  head  rows above the chin line (each frame's own chin). K head poses = k-medoids over the frames' heads,
        each frame picks its nearest pose and its best shift.

Error: mean CIELAB distance per pixel between the puppet frame and the real target, over the area where either
shows Rick. Writes out/c128/puppet7.png (choice of K, flipped-body check, contact sheet) and puppet7-K*.gif.
"""
import os, sys
import numpy as np, cv2
from PIL import Image

import c128mock as M

SHOT = 7
MIC = "mic" in sys.argv[1:]                                       # the mic as its own sprite on top
SEAT = "free" not in sys.argv[1:]                                 # heads sit on the jacket (default)
TAG = ("-mic" if MIC else "") + ("" if SEAT else "-free")
CACHE = os.path.join(M.OUT, f"puppet{SHOT}.npz")
LAB = cv2.cvtColor(M.PAL.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
D = np.sqrt(((LAB[:, None] - LAB[None]) ** 2).sum(2))                 # palette colour distance
HSH = [(dy, dx) for dy in range(-6, 7) for dx in range(-8, 9, 2)]     # head shifts (multicolour: even x)
BSH = [(dy, dx) for dy in range(-4, 5) for dx in range(-6, 7, 2)]     # body shifts


def load():
    if os.path.exists(CACHE):
        z = np.load(CACHE); return z["wants"], z["under"]
    import c128plan as P, c128layers as Ly
    frames, cls, bg, hb = P.prepare(SHOT)
    bits, ink, paper = Ly.bitmap(bg, np.full((200, 320), -1))[:3]
    under = np.where(bits, ink, paper)
    wants = np.stack([P.target(i, c, hb) for i, c in zip(frames, cls)])
    np.savez_compressed(CACHE, wants=wants, under=under)
    return wants, under


def shift(a, dy, dx):
    out = np.full_like(a, -1)
    h, w = a.shape
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = a[ys, xs]
    return out


def err(part, want, under, rows):
    """Error of showing `part` (-1 = see-through) over the backdrop, against the target, in rows `rows`."""
    p, w, u = part[rows], want[rows], under[rows]
    a = np.where(p >= 0, p, u); b = np.where(w >= 0, w, u)
    m = (p >= 0) | (w >= 0)
    return D[a, b][m].sum(), m.sum()


def best_shift(part, want, under, rows, shifts):
    best = None
    for dy, dx in shifts:
        e, n = err(shift(part, dy, dx), want, under, rows)
        if best is None or e < best[0]: best = (e, n, dy, dx)
    return best


def mic_sprite():
    """The mic and its stand, traced from the 4K frames: the shot's median (Rick moves behind it, the stand never
    moves) inside a silhouette measured off that median (head 86-177, clip 100-162, stand 106-137 4K px across the
    crop at x 1100), then a multicolour sprite: 16x8 4K px per fat pixel, black / grey 12 / light grey 15."""
    X0, Y0 = 1100, 560
    F = np.stack([cv2.imread(os.path.join(M.HI, f"{i}.png"))[Y0:, X0:X0 + 320] for i in M.SHOTS[SHOT]]).astype(float)
    med = np.median(F, 0)[..., ::-1]
    mask = np.zeros(med.shape[:2], bool)
    mask[90:262, 86:177] = True; mask[262:420, 100:162] = True; mask[420:, 106:137] = True
    cols = [M.BLACK, 12, 15]
    spr = np.full((200, 320), -1)
    for yy in range(Y0 // 8, 200):
        for xx in range(X0 // 16 + 1, (X0 + 320) // 16):
            ys, xs = yy * 8 - Y0, xx * 16 - X0
            m = mask[ys:ys + 8, xs:xs + 16]
            if m.mean() < 0.4: continue
            c = cv2.cvtColor(med[ys:ys + 8, xs:xs + 16][m].mean(0).reshape(1, 1, 3).astype(np.uint8),
                             cv2.COLOR_RGB2LAB).reshape(3).astype(float)
            spr[yy, 2 * xx:2 * xx + 2] = cols[int(np.argmin([((LAB[g] - c) ** 2).sum() for g in cols]))]
    st = np.where(spr[150] >= 0)[0]                                     # stand: grey with a dark right edge (a rod)
    spr[124:, st[0]:st[-1] + 1] = -1; spr[124:, st[0]:st[0] + 2] = 12; spr[124:, st[0] + 2:st[0] + 4] = M.BLACK
    for y in range(Y0 // 8, 124):                                       # black outline round head and clip, as drawn
        xs = np.where(spr[y] >= 0)[0]
        if len(xs): spr[y, xs[0]:xs[0] + 2] = spr[y, xs[-1] - 1:xs[-1] + 1] = M.BLACK
    top = np.where((spr >= 0).any(1))[0][0]; spr[top][spr[top] >= 0] = M.BLACK
    return spr


def unmic(a, mm):
    """Take the mic out of a picture of Rick: each covered pixel takes the nearest uncovered one in its row."""
    a = a.copy()
    for y in np.where(mm.any(1))[0]:
        xs = np.where(mm[y])[0]; l, r = xs.min() - 1, xs.max() + 1
        for x in xs: a[y, x] = a[y, l] if x - l <= r - x else a[y, min(r, 319)]
    return a


def main():
    wants, under = load()
    T = len(wants)
    fig = wants >= 0
    # chin: per frame, the row under the face where the skin narrows to the neck (face width -> < 60% for good)
    def chin(w):
        sk = np.convolve((w[40:140] == M.LRED).sum(1), np.ones(5) / 5, "same")   # eyes and mouth dip for a row
        top = int(sk.argmax()); low = sk < 0.6 * sk.max()                         # or two: wait for a lasting drop
        return 40 + next(y for y in range(top, 94) if low[y:y + 6].all())
    chins = np.array([chin(w) for w in wants])
    print(f"shot {SHOT}: {T} frames, chin rows {chins.min()}-{chins.max()} (median {int(np.median(chins))})")
    head_rows = slice(0, int(chins.max()) + 2)
    body_rows = slice(int(chins.min()), 200)
    mic = mic_sprite() if MIC else np.full((200, 320), -1)
    mm = cv2.dilate((mic >= 0).astype(np.uint8), np.ones((1, 5), np.uint8)) > 0
    clean = np.stack([unmic(w, mm) for w in wants]) if MIC else wants
    heads = np.full_like(wants, -1); bodies = np.full_like(wants, -1)
    for t in range(T):                                                  # head sprites: from the chin line up
        heads[t, :chins[t]] = clean[t, :chins[t]]; bodies[t, chins[t]:] = clean[t, chins[t]:]

    # ---- body: two jackets, each either way round = four states; the pair that best stands in for every frame
    E = np.zeros((T, 2, T)); ESH = {}
    for s_ in range(T):
        for f in range(2):
            c = bodies[s_][:, ::-1] if f else bodies[s_]
            for t in range(T):
                e, n, dy, dx = best_shift(c, wants[t], under, body_rows, BSH)
                E[s_, f, t] = e; ESH[s_, f, t] = (dy, dx)
    Em = E.min(1)
    pair = min(((i, j) for i in range(T) for j in range(i + 1, T)), key=lambda p: np.minimum(Em[p[0]], Em[p[1]]).sum())
    # name them: the more lopsided one (its own mirror fits it worst) is "left", the other "third-left"; each turned
    # so the striped shirt shows right of the jacket's middle (both facing the same way)
    def lopsided(s_): return err(bodies[s_][:, ::-1], wants[s_], under, body_rows)[0]
    def facing(s_):
        b = bodies[s_]; ys, xs = np.where(b >= 0); sy, sx = np.where(np.isin(b, [15]) & (np.arange(200)[:, None] < 150))
        return int(sx.mean() < xs.mean()) if len(sx) else 0              # 1: flip it to face the agreed way
    order = sorted(pair, key=lopsided, reverse=True)
    canon = [(s_, facing(s_)) for s_ in order]                          # (frame, flip) of "left" and "third-left"
    STATES = [(canon[0][0], canon[0][1], "L"), (canon[1][0], canon[1][1], "l"),
              (canon[1][0], 1 - canon[1][1], "r"), (canon[0][0], 1 - canon[0][1], "R")]
    bpick = []
    for t in range(T):
        k = min(range(4), key=lambda k: E[STATES[k][0], STATES[k][1], t])
        bpick.append((k, E[STATES[k][0], STATES[k][1], t]) + ESH[STATES[k][0], STATES[k][1], t])
    print(f"jackets: left = frame {order[0]}, third-left = frame {order[1]}; per frame (L l r R):")
    print("   " + "".join(STATES[p[0]][2] for p in bpick))

    def body_img(t):
        k, _, dy, dx = bpick[t]; s_, f, _ = STATES[k]
        return shift(bodies[s_][:, ::-1] if f else bodies[s_], dy, dx)
    self_flip = [err(bodies[t][:, ::-1], wants[t], under, body_rows) for t in range(T)]

    # ---- heads: k-medoids with shifts
    # every head sits on the jacket's neck: chin anchor (row, middle of the jaw) of the head's own frame goes onto
    # the neck anchor the jacket's frame had (its own chin), flipped and shifted with the jacket
    def jaw_x(t):
        ys, xs = np.where(clean[t, chins[t] - 8:chins[t]] == M.LRED); return xs.mean()
    anchor = [(chins[t], jaw_x(t)) for t in range(T)]
    def neck(t):
        k, _, dy, dx = bpick[t]; s_, f, _ = STATES[k]
        y, x = anchor[s_]; return y + dy, (319 - x if f else x) + dx
    H = np.zeros((T, T)); SH = {}
    for s in range(T):
        for t in range(T):
            ny, nx = neck(t)
            sh = (int(ny - anchor[s][0]), 2 * int(round((nx - anchor[s][1]) / 2)))
            if not SEAT: e, n, *sh = best_shift(heads[s], wants[t], under, head_rows, HSH)
            else: e = err(shift(heads[s], *sh), wants[t], under, head_rows)[0]
            H[s, t] = e; SH[s, t] = tuple(sh)

    def kmedoids(K):
        med = [int(H.sum(1).argmin())]
        while len(med) < K:                                             # greedy build, then swap
            gain = [(H[med].min(0) - np.minimum(H[med].min(0), H[s])).sum() if s not in med else -1 for s in range(T)]
            med.append(int(np.argmax(gain)))
        improved = True
        while improved:
            improved = False
            for i in range(K):
                for s in range(T):
                    if s in med: continue
                    m2 = med.copy(); m2[i] = s
                    if H[m2].min(0).sum() < H[med].min(0).sum() - 1e-9: med, improved = m2, True
        return med

    def compose(t, med):
        k = med[int(np.argmin(H[med, t]))]
        b = body_img(t)
        h = shift(heads[k], *SH[k, t])
        out = np.where(h >= 0, h, b)
        return np.where(mic >= 0, mic, out), k

    def frame_err(img, t):
        a = np.where(img >= 0, img, under); b = np.where(wants[t] >= 0, wants[t], under)
        m = (img >= 0) | (wants[t] >= 0)
        return D[a, b][m].mean()

    Ks = [1, 2, 3, 4, 6, 8, 12]
    table, outs = [], {}
    for K in Ks:
        med = kmedoids(K)
        imgs, ks = zip(*[compose(t, med) for t in range(T)])
        e = np.mean([frame_err(im, t) for t, im in enumerate(imgs)])
        he = np.mean([H[med, t].min() / max(1, (heads[t] >= 0).sum()) for t in range(T)])
        table.append((K, e, med, ks)); outs[K] = imgs
        print(f"K={K:2d} heads {sorted(med)}: frame error {e:5.1f}   sequence {' '.join(str(sorted(med).index(k)) for k in ks)}")
    # what a perfect head would give (only the body is wrong): lower bound for the head count
    floor = np.mean([frame_err(np.where(heads[t] >= 0, heads[t], body_img(t)), t) for t in range(T)])
    print(f"body-only floor (every frame's real head over the puppet body): {floor:.1f}")
    sf = np.mean([e / max(n, 1) for e, n in self_flip])
    print(f"asymmetry: each frame's own body mirrored vs itself: {sf:.1f} per pixel of Rick's body")

    def body_img_k(k):
        s_, f, _ = STATES[k]; return bodies[s_][:, ::-1] if f else bodies[s_]

    # ---- pictures
    def rgb(img): return M.PAL[np.where(img >= 0, img, under)].astype(np.uint8)
    K0 = 4
    sheet = []
    for t in range(T):
        a, b = rgb(wants[t]), rgb(outs[K0][t])
        sheet.append(np.vstack([a, b]))
    rows = [np.hstack(sheet[i:i + 9] + [np.zeros_like(sheet[0])] * (9 - len(sheet[i:i + 9]))) for i in range(0, T, 9)]
    cs = np.vstack(rows)
    cs = cv2.resize(cs, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    Image.fromarray(cs).save(os.path.join(M.OUT, f"puppet{SHOT}{TAG}.png"))
    # the puppet on its own: every frame at full size, labelled frame / jacket state / head pose
    med0 = sorted(table[Ks.index(K0)][2]); ks0 = table[Ks.index(K0)][3]
    tiles = []
    for t in range(T):
        im = cv2.copyMakeBorder(rgb(outs[K0][t]), 0, 14, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        cv2.putText(im, f"{M.SHOTS[SHOT][t]}  jacket {STATES[bpick[t][0]][2]}  head {med0.index(ks0[t]) + 1}",
                    (4, 210), cv2.FONT_HERSHEY_PLAIN, 0.8, (255, 255, 255), 1)
        tiles.append(cv2.copyMakeBorder(im, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(0, 0, 0)))
    C = 6
    tiles += [np.zeros_like(tiles[0])] * (-T % C)
    Image.fromarray(np.vstack([np.hstack(tiles[i:i + C]) for i in range(0, len(tiles), C)])).save(
        os.path.join(M.OUT, f"contact{SHOT}{TAG}-puppet.png"))
    # comparison: the source video grab (the 4K frame, as cropped for the C64 screen) next to the sprite Rick
    pairs = []
    for t, i in enumerate(M.SHOTS[SHOT]):
        src = cv2.resize(cv2.imread(os.path.join(M.HI, f"{i}.png"))[..., ::-1], (320, 200), interpolation=cv2.INTER_AREA)
        im = np.hstack([src, np.zeros((200, 4, 3), np.uint8), rgb(outs[K0][t])])
        im = cv2.copyMakeBorder(im, 0, 14, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        cv2.putText(im, f"frame {i}: video", (4, 210), cv2.FONT_HERSHEY_PLAIN, 0.8, (255, 255, 255), 1)
        cv2.putText(im, f"sprites: jacket {STATES[bpick[t][0]][2]}, head {med0.index(ks0[t]) + 1}", (328, 210),
                    cv2.FONT_HERSHEY_PLAIN, 0.8, (255, 255, 255), 1)
        pairs.append(cv2.copyMakeBorder(im, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(40, 40, 40)))
    C = 3
    pairs += [np.zeros_like(pairs[0])] * (-T % C)
    Image.fromarray(np.vstack([np.hstack(pairs[i:i + C]) for i in range(0, len(pairs), C)])).save(
        os.path.join(M.OUT, f"compare{SHOT}{TAG}.png"))
    for K in (2, 4, 8):
        fr = [Image.fromarray(np.hstack([rgb(wants[t]), np.zeros((200, 8, 3), np.uint8), rgb(outs[K][t])]))
              .resize((1296, 400), Image.NEAREST) for t in range(T)]
        fr[0].save(os.path.join(M.OUT, f"puppet{SHOT}{TAG}-K{K}.gif"), save_all=True, append_images=fr[1:],
                   duration=80, loop=0)
    # the poses themselves + the body both ways
    K = K0; med = sorted(table[Ks.index(K)][2])
    hb = int(chins.max()); poses = [rgb(heads[k])[:hb] for k in med]
    Image.fromarray(np.hstack(poses)).resize((320 * K, hb * 2), Image.NEAREST).save(
        os.path.join(M.OUT, f"puppet{SHOT}{TAG}-heads.png"))
    Image.fromarray(np.hstack([rgb(body_img_k(k)) for k in range(4)])).save(os.path.join(M.OUT, f"puppet{SHOT}{TAG}-body.png"))


if __name__ == "__main__":
    main()
