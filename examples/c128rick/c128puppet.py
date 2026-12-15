"""Shot 7 as a puppet: a few head poses over one body that is sometimes flipped left-right (PC-side preview).

Starts from the per-frame C64-colour targets of the layered pipeline (c128plan.target: 320x200, palette index
per pixel, -1 where the backdrop shows). Shot 7's mirror axis is already moved to x = 159.5, so a flip is x -> 319 - x.

  body  rows from the neck down. One body image (the frame that best stands in for all the others, either
        way round) and its mirror. Each frame picks the better of the two, with a small shift.
  head  rows above the neck (plus a little overlap). K head poses = k-medoids over the frames' heads,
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
TAG = "-mic" if MIC else ""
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
    # neck: the narrowest row between head and shoulders (median over frames)
    width = np.median([[np.ptp(np.where(r)[0]) + 1 if r.any() else 0 for r in f] for f in fig], 0)
    neck = 55 + int(np.argmin(width[55:100]))
    print(f"shot {SHOT}: {T} frames, neck at row {neck}")
    head_rows = slice(0, neck + 6)                                      # head sprite overlaps the collar a little
    body_rows = slice(neck, 200)
    mic = mic_sprite() if MIC else np.full((200, 320), -1)
    mm = cv2.dilate((mic >= 0).astype(np.uint8), np.ones((1, 5), np.uint8)) > 0
    clean = np.stack([unmic(w, mm) for w in wants]) if MIC else wants
    heads = np.full_like(wants, -1); heads[:, head_rows] = clean[:, head_rows]
    bodies = np.full_like(wants, -1); bodies[:, body_rows] = clean[:, body_rows]
    bodies_f = bodies[:, :, ::-1]

    # ---- body: the frame (either way round) that best stands in for all frames, each frame picking a flip + shift
    def body_cost(b):
        tot, picks = 0.0, []
        for t in range(T):
            o = [best_shift(c, wants[t], under, body_rows, BSH) for c in (b, b[:, ::-1])]
            f = int(o[1][0] < o[0][0]); tot += o[f][0]; picks.append((f,) + o[f][1:])
        return tot, picks
    # pre-screen candidates without shifts, then search shifts on the best few
    quick = [sum(min(err(c, wants[t], under, body_rows)[0] for c in (bodies[s], bodies_f[s])) for t in range(T))
             for s in range(T)]
    cands = np.argsort(quick)[:4]
    res = {s: body_cost(bodies[s]) for s in cands}
    bsrc = min(res, key=lambda s: res[s][0]); bpick = res[bsrc][1]
    body = bodies[bsrc]
    flips = [p[0] for p in bpick]
    print(f"body: frame {bsrc}; flipped in {sum(flips)} of {T} frames: {''.join('F' if f else '.' for f in flips)}")

    # body-only check: per frame, error of the chosen body vs. its own real body, and the 'honest' one: each frame's
    # own body mirrored onto itself, i.e. how asymmetric he really is
    self_flip = [err(bodies_f[t], wants[t], under, body_rows) for t in range(T)]

    # ---- heads: k-medoids with shifts
    H = np.zeros((T, T)); SH = {}
    for s in range(T):
        for t in range(T):
            e, n, dy, dx = best_shift(heads[s], wants[t], under, head_rows, HSH)
            H[s, t] = e; SH[s, t] = (dy, dx)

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
        f, _, dy, dx = bpick[t]
        b = shift(body[:, ::-1] if f else body, dy, dx)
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
    floor = np.mean([frame_err(np.where(heads[t] >= 0, heads[t], shift(body[:, ::-1] if bpick[t][0] else body,
                                                                           *bpick[t][2:])), t) for t in range(T)])
    print(f"body-only floor (every frame's real head over the puppet body): {floor:.1f}")
    sf = np.mean([e / max(n, 1) for e, n in self_flip])
    print(f"asymmetry: each frame's own body mirrored vs itself: {sf:.1f} per pixel of Rick's body")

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
    for K in (2, 4, 8):
        fr = [Image.fromarray(np.hstack([rgb(wants[t]), np.zeros((200, 8, 3), np.uint8), rgb(outs[K][t])]))
              .resize((1296, 400), Image.NEAREST) for t in range(T)]
        fr[0].save(os.path.join(M.OUT, f"puppet{SHOT}{TAG}-K{K}.gif"), save_all=True, append_images=fr[1:],
                   duration=80, loop=0)
    # the poses themselves + the body both ways
    K = K0; med = sorted(table[Ks.index(K)][2])
    poses = [rgb(heads[k])[:neck + 6] for k in med]
    Image.fromarray(np.hstack(poses)).resize((320 * K, (neck + 6) * 2), Image.NEAREST).save(
        os.path.join(M.OUT, f"puppet{SHOT}{TAG}-heads.png"))
    Image.fromarray(np.hstack([rgb(body), rgb(body[:, ::-1])])).save(os.path.join(M.OUT, f"puppet{SHOT}{TAG}-body.png"))


if __name__ == "__main__":
    main()
