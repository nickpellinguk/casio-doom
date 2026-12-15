"""Shot 7 as a puppet: a few head poses over one body that is sometimes flipped left-right (PC-side preview).

Starts from the per-frame C64-colour targets of the layered pipeline (c128plan.target: 320x200, palette index
per pixel, -1 where the backdrop shows). Shot 7's mirror axis is already moved to x = 159.5, so a flip is x -> 319 - x.

  body  rows from the chin line down, grown by the 25 rows of the 4K frame below the crop. Two jackets ("left" and
        "third-left"), each either way round: four states, L l r R. The shoulders decide: a pose landmarker on the
        4K frames gives each frame's shoulder yaw (how far he has turned) and shoulder points; the pair of frames
        whose yaws (and their mirrors) best cover every frame's yaw become the jackets, each frame takes the state
        nearest its yaw, placed so the jacket's shoulders sit on the frame's shoulders.
  head  rows above the chin line (each frame's own chin). K head poses = k-medoids over the frames' heads,
        each frame picks its nearest pose and its best shift.

Error: mean CIELAB distance per pixel between the puppet frame and the real target, over the area where either
shows Rick. Writes out/c128/puppet7.png (choice of K, flipped-body check, contact sheet) and puppet7-K*.gif.
"""
import os, sys
import numpy as np, cv2
from PIL import Image

import c128mock as M

SHOT = next((int(a) for a in sys.argv[1:] if a.isdigit()), 7)        # which shot (default 7)
MIC = "mic" in sys.argv[1:]                                       # the mic as its own sprite on top
FACE = "fit" not in sys.argv[1:]                                  # heads by face angle (default) or best fit
NECK = "chin" not in sys.argv[1:]                                 # heads anchored at the neck (default) or chin
SEAT = "free" not in sys.argv[1:]                                 # heads sit on the jacket (default)
MOVING_MIC = {5}                                                   # shots where the stand drifts a little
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
    F = np.stack([cv2.imread(os.path.join(M.HI, f"{i}.png"))[Y0:, X0:X0 + 320] for i in M.SHOTS[7]]).astype(float)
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


FULL = os.path.join(M.OUT, "hifull")      # the 4K frames uncropped (2560x1800): crop row 0 is full row 60, and
HH = 225                                   # 140 more 4K rows below the crop = rows 200-224 of the C64 grid


def full(i):
    p = os.path.join(FULL, f"{i}.png")
    if not os.path.exists(p):
        os.makedirs(FULL, exist_ok=True)
        V = __import__("glob").glob("/mnt/user-data/uploads/*/*4K Remaster*.webm")[0]
        __import__("subprocess").run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{i * 0.08 + 0.005}", "-i", V,
                        "-frames:v", "1", "-vf", "crop=ih*4/3:ih:(iw-ih*4/3)/2:0,scale=2560:1800:flags=area", p], check=True)
    return cv2.imread(p)[60:60 + HH * 8, :, ::-1]


def pose():
    """Shoulders from the 4K frames (MediaPipe pose landmarker, heavy): per frame yaw (degrees, from the 3D shoulder
    positions: how far he has turned), and the two shoulder points on the C64 grid."""
    f = os.path.join(M.OUT, f"pose{SHOT}.npy")
    if os.path.exists(f): return np.load(f)
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    det = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=BaseOptions(
        model_asset_path=os.path.join(M.ROOT, "out", "models", "pose_landmarker_heavy.task"))))
    out = []
    for i in M.SHOTS[SHOT]:
        full(i)
        im = np.ascontiguousarray(cv2.imread(os.path.join(FULL, f"{i}.png"))[..., ::-1])
        r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=im))
        l, w = r.pose_landmarks[0], r.pose_world_landmarks[0]
        yaw = np.degrees(np.arctan2(w[11].z - w[12].z, w[11].x - w[12].x))
        out.append([yaw] + [v for j in (11, 12) for v in (l[j].x * 320, (l[j].y * 1800 - 60) / 8)])
    np.save(f, np.array(out)); return np.array(out)


def face():
    """Face from the 4K frames (MediaPipe face landmarker): yaw, pitch, roll in degrees (its head transform) and
    the chin point (landmark 152) as x, row on the C64 grid."""
    f = os.path.join(M.OUT, f"face{SHOT}.npy")
    if os.path.exists(f): return np.load(f)
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=BaseOptions(
        model_asset_path=os.path.join(M.ROOT, "out", "models", "face_landmarker.task")),
        output_facial_transformation_matrixes=True))
    out = []
    for i in M.SHOTS[SHOT]:
        full(i)
        im = np.ascontiguousarray(cv2.imread(os.path.join(FULL, f"{i}.png"))[..., ::-1])
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=im)); sc, ox, oy = 1, 0, 0
        if not res.facial_transformation_matrixes:                      # motion blur: try the face crop at 2x
            sc, ox, oy = 2, 800, 0
            big = np.ascontiguousarray(cv2.resize(im[0:1000, 800:1800], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
            res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=big))
        if not res.facial_transformation_matrixes: print(f"  no face found in frame {i}"); out.append([np.nan] * 5); continue
        R = np.array(res.facial_transformation_matrixes[0])[:3, :3]
        h, w = (1000 * sc, 1000 * sc) if sc > 1 else im.shape[:2]
        c = res.face_landmarks[0][152]                                  # the chin point
        cx, cy = ox + c.x * w / sc, oy + c.y * h / sc
        yaw = np.degrees(np.arctan2(R[0, 2], R[2, 2])); pitch = np.degrees(np.arcsin(-R[1, 2]))
        roll = np.degrees(np.arctan2(R[1, 0], R[1, 1]))
        out.append([yaw, pitch, roll, cx / 8, (cy - 60) / 8])            # chin on the C64 grid
    out = np.array(out)
    for c in range(5):                                                  # a missed frame: between its neighbours
        bad = np.isnan(out[:, c]); out[bad, c] = np.interp(np.where(bad)[0], np.where(~bad)[0], out[~bad, c])
    np.save(f, out); return out


def extend(want, i):
    """A frame's target grown downwards by the 25 rows below the crop: each new pixel (an 8x8 4K block) takes the
    label (colour, or -1 backdrop) of its nearest neighbours in colour among the frame's own bottom 50 rows."""
    from sklearn.neighbors import KNeighborsClassifier
    im = full(i).astype(np.float32)
    blk = cv2.resize(im, (320, HH), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor((blk / 255).astype(np.float32), cv2.COLOR_RGB2LAB).reshape(HH, 320, 3)
    X = lab[150:200].reshape(-1, 3); y = want[150:200].ravel()
    knn = KNeighborsClassifier(7).fit(X, y)
    out = np.full((HH, 320), -1); out[:200] = want
    out[200:] = knn.predict(lab[200:].reshape(-1, 3)).reshape(HH - 200, 320)
    m = out[200:] >= 0                                                  # keep only what joins his body above
    n, cc = cv2.connectedComponents((out >= 0).astype(np.uint8))
    keep = np.isin(cc, np.unique(cc[:200][want >= 0]))
    out[~keep] = -1
    return out


def mic_found(wants):
    """Any shot but 7: the mic and stand as the pixels that hold still across the shot round the stand (the column
    with the longest run of grey down the lower screen), black and greys only."""
    g = np.isin(wants, [12, 15]).all(0) if len(wants) < 3 else (np.isin(wants, [12, 15]).mean(0) > 0.5)
    run = np.zeros(320, int)
    for x in range(320):
        r = m = 0
        for v in g[60:, x]: r = r + 1 if v else 0; m = max(m, r)
        run[x] = m
    sx = int(run.argmax())
    still = (wants == wants[0]).all(0) & np.isin(wants[0], [M.BLACK, 11, 12, 15])
    still[:50] = False; still[:, :max(0, sx - 20)] = False; still[:, sx + 20:] = False
    n, cc = cv2.connectedComponents(still.astype(np.uint8))
    k = np.bincount(cc[100:, sx][cc[100:, sx] > 0]).argmax() if (cc[100:, sx] > 0).any() else 0
    m = cc == k if k else np.zeros_like(still)
    print(f"mic: stand at x {sx}, {m.sum()} pixels held still")
    return np.where(m, wants[0], -1)


def mic_tracked(wants, under):
    """Shots where the stand drifts a little in the frame (5): shot 7's traced mic, found in each frame by the
    small move (up to 12 px) that best matches it to the frame, the stand carried on down to the bottom."""
    base = mic_sprite(); m = base >= 0
    ys, xs = np.where(m)
    out = []
    for w in wants:
        img = np.where(w >= 0, w, under); best = None
        for dy in range(-12, 13, 2):
            for dx in range(-12, 13, 2):
                y2, x2 = ys + dy, xs + dx; ok = (y2 >= 0) & (y2 < 200) & (x2 >= 0) & (x2 < 320)
                if ok.sum() < 0.6 * len(ys): continue
                e = D[base[ys[ok], xs[ok]], img[y2[ok], x2[ok]]].mean()
                if best is None or e < best[0]: best = (e, dy, dx)
        _, dy, dx = best
        mt = np.full((200, 320), -1); y2, x2 = ys + dy, xs + dx; ok = (y2 >= 0) & (y2 < 200) & (x2 >= 0) & (x2 < 320)
        mt[y2[ok], x2[ok]] = base[ys[ok], xs[ok]]
        last = np.where((mt >= 0).any(1))[0].max()
        mt[last + 1:] = mt[last]                                        # the stand goes on down
        out.append(mt)
    print("mic moves per frame: " + " ".join(f"{np.where(o >= 0)[1].min() - xs.min():+d}" for o in out))
    return np.stack(out)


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
    FA = face(); chins = np.round(FA[:, 4]).astype(int)                # the chin line: from the face landmarker
    print(f"shot {SHOT}: {T} frames, chin rows {chins.min()}-{chins.max()} (median {int(np.median(chins))})")
    head_rows = slice(0, int(chins.max()) + 2)
    body_rows = slice(int(chins.min()), 200)
    if not MIC: mics = np.full((T, 200, 320), -1)
    elif SHOT in MOVING_MIC: mics = mic_tracked(wants, under)
    else: mics = np.repeat((mic_sprite() if SHOT == 7 else mic_found(wants))[None], T, 0)
    mms = [cv2.dilate((m >= 0).astype(np.uint8), np.ones((1, 5), np.uint8)) > 0 for m in mics]
    clean = np.stack([unmic(w, mm) for w, mm in zip(wants, mms)]) if MIC else wants
    heads = np.full_like(wants, -1); bodies = np.full_like(wants, -1)
    for t in range(T):                                                  # head sprites: from the chin line up
        heads[t, :chins[t]] = clean[t, :chins[t]]; bodies[t, chins[t]:] = clean[t, chins[t]:]

    # ---- body: two jackets ("left", "third-left"), each either way round = four states L l r R, chosen by how far
    # his shoulders have turned (yaw from the pose landmarker on the 4K frames); placed by his shoulders
    P7 = pose(); yaw = P7[:, 0]; mid = np.stack([(P7[:, 1] + P7[:, 3]) / 2, (P7[:, 2] + P7[:, 4]) / 2], 1)   # x, y
    tall = np.stack([extend(clean[t], i) for t, i in enumerate(M.SHOTS[SHOT])])
    if MIC:                                                             # the stand goes on down
        tall = np.stack([unmic(w, np.vstack([mm, np.repeat(mm[-1:], HH - 200, 0)])) for w, mm in zip(tall, mms)])
    bodies = np.full_like(tall, -1)
    for t in range(T): bodies[t, chins[t]:] = tall[t, chins[t]:]
    # the pair: same side, a further round than b; four yaws a, b, -b, -a; every frame takes the nearest
    def fit(a, b): Y = np.array([yaw[a], yaw[b], -yaw[b], -yaw[a]]); return ((yaw[:, None] - Y) ** 2).min(1).sum()
    pairs = [(a, b) for a in range(T) for b in range(T) if a != b and yaw[a] * yaw[b] > 0 and abs(yaw[a]) > abs(yaw[b])]
    pair = min(pairs or [(a, b) for a in range(T) for b in range(T) if abs(yaw[a]) > abs(yaw[b])], key=lambda p: fit(*p))
    STATES = [(pair[0], 0, "L"), (pair[1], 0, "l"), (pair[1], 1, "r"), (pair[0], 1, "R")]
    SY = np.array([yaw[pair[0]], yaw[pair[1]], -yaw[pair[1]], -yaw[pair[0]]])
    bpick = []
    for t in range(T):
        k = int(np.abs(yaw[t] - SY).argmin()); s_, f, _ = STATES[k]
        sx, sy = mid[s_]; sx = 319 - sx if f else sx
        bpick.append((k, 0.0, int(round(mid[t, 1] - sy)), 2 * int(round((mid[t, 0] - sx) / 2))))
    print(f"shoulder yaw per frame: {' '.join(f'{v:.0f}' for v in yaw)}")
    print(f"jackets: left = frame {M.SHOTS[SHOT][pair[0]]} (yaw {yaw[pair[0]]:.0f}), third-left = frame "
          f"{M.SHOTS[SHOT][pair[1]]} (yaw {yaw[pair[1]]:.0f}); states L l r R at {' '.join(f'{v:.0f}' for v in SY)}")
    print("   per frame: " + "".join(STATES[p[0]][2] for p in bpick))

    def body_img(t):
        k, _, dy, dx = bpick[t]; s_, f, _ = STATES[k]
        return shift(bodies[s_][:, ::-1] if f else bodies[s_], dy, dx)[:200]

    # ---- heads: k-medoids with shifts
    # every head sits on the jacket's neck: chin anchor (row, middle of the jaw) of the head's own frame goes onto
    # the neck anchor the jacket's frame had (its own chin), flipped and shifted with the jacket
    def jaw_x(t):
        ys, xs = np.where(clean[t, chins[t] - 8:chins[t]] == M.LRED); return xs.mean()
    anchor = [(chins[t], FA[t, 3]) for t in range(T)]
    def neck(t):
        k, _, dy, dx = bpick[t]; s_, f, _ = STATES[k]
        y, x = anchor[s_]; return y + dy, (319 - x if f else x) + dx
    # anchored at the neck: a head keeps the place it had over its own frame's shoulders, moved onto the shoulders
    # the jacket now sits on (= this frame's shoulder midpoint). A side-on head's chin juts forward of its neck, so
    # anchoring the chin would pull it off the collar; the shoulders don't move with the face.
    # Each head brings its own neck (the skin and outline just under its chin) drawn behind the jacket.
    necks = np.full_like(wants, -1)
    for t in range(T):
        y0, y1, xc = chins[t], min(200, chins[t] + 16), int(FA[t, 3])
        band = clean[t, y0:y1, max(0, xc - 16):xc + 16]
        necks[t, y0:y1, max(0, xc - 16):xc + 16] = np.where(np.isin(band, [M.LRED, M.BLACK]), band, -1)
    H = np.zeros((T, T)); SH = {}
    for s in range(T):
        for t in range(T):
            if NECK: sh = (int(round(mid[t, 1] - mid[s, 1])), 2 * int(round((mid[t, 0] - mid[s, 0]) / 2)))
            else: ny, nx = neck(t); sh = (int(ny - anchor[s][0]), 2 * int(round((nx - anchor[s][1]) / 2)))
            if not SEAT: e, n, *sh = best_shift(heads[s], wants[t], under, head_rows, HSH)
            else: e = err(shift(heads[s], *sh), wants[t], under, head_rows)[0]
            H[s, t] = e; SH[s, t] = tuple(sh)

    # which head: by face angle (yaw, pitch, roll from the face landmarker on the 4K frames), like the jackets by
    # shoulders: the K poses are the k-medoids of the frames' face angles, each frame takes the nearest pose
    print(f"face yaw per frame:   {' '.join(f'{v:.0f}' for v in FA[:, 0])}")
    print(f"face pitch per frame: {' '.join(f'{v:.0f}' for v in FA[:, 1])}")
    print(f"face roll per frame:  {' '.join(f'{v:.0f}' for v in FA[:, 2])}")
    A = np.sqrt((((FA[:, None, :3] - FA[None, :, :3]) * [1, 1, 0.5]) ** 2).sum(2))
    Hs = A if FACE else H

    def kmedoids(K):
        med = [int(Hs.sum(1).argmin())]
        while len(med) < K:                                             # greedy build, then swap
            gain = [(Hs[med].min(0) - np.minimum(Hs[med].min(0), Hs[s])).sum() if s not in med else -1 for s in range(T)]
            med.append(int(np.argmax(gain)))
        improved = True
        while improved:
            improved = False
            for i in range(K):
                for s in range(T):
                    if s in med: continue
                    m2 = med.copy(); m2[i] = s
                    if Hs[m2].min(0).sum() < Hs[med].min(0).sum() - 1e-9: med, improved = m2, True
        return med

    def compose(t, med):
        k = med[int(np.argmin(Hs[med, t]))]
        b = body_img(t)
        h = shift(heads[k], *SH[k, t])
        if NECK: n = shift(necks[k], *SH[k, t]); b = np.where(b >= 0, b, n)    # its neck, behind the jacket
        out = np.where(h >= 0, h, b)
        return np.where(mics[t] >= 0, mics[t], out), k

    def frame_err(img, t):
        a = np.where(img >= 0, img, under); b = np.where(wants[t] >= 0, wants[t], under)
        m = (img >= 0) | (wants[t] >= 0)
        return D[a, b][m].mean()

    Ks = [k for k in (1, 2, 3, 4, 6, 8, 12) if k < T] or [1]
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

    def body_img_k(k):
        s_, f, _ = STATES[k]; return bodies[s_][:, ::-1] if f else bodies[s_]

    # ---- pictures
    def rgb(img): return M.PAL[np.where(img >= 0, img, under)].astype(np.uint8)
    K0 = 4 if T > 8 else Ks[-1]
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
    np.save(os.path.join(M.OUT, f"seq{SHOT}{TAG}.npy"), np.array([rgb(outs[K0][t]) for t in range(T)]).astype(np.uint8))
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
    for K in [k for k in (2, 4, 8) if k in Ks] or [K0]:
        fr = [Image.fromarray(np.hstack([rgb(wants[t]), np.zeros((200, 8, 3), np.uint8), rgb(outs[K][t])]))
              .resize((1296, 400), Image.NEAREST) for t in range(T)]
        fr[0].save(os.path.join(M.OUT, f"puppet{SHOT}{TAG}-K{K}.gif"), save_all=True, append_images=fr[1:],
                   duration=80, loop=0)
    # the poses themselves + the body both ways
    K = K0; med = sorted(table[Ks.index(K)][2])
    hb = int(chins.max()); poses = [rgb(heads[k])[:hb] for k in med]
    Image.fromarray(np.hstack(poses)).resize((320 * K, hb * 2), Image.NEAREST).save(
        os.path.join(M.OUT, f"puppet{SHOT}{TAG}-heads.png"))
    Image.fromarray(np.hstack([M.PAL[np.where(body_img_k(k) >= 0, body_img_k(k), 0)].astype(np.uint8)
                               for k in range(4)])).save(os.path.join(M.OUT, f"puppet{SHOT}{TAG}-body.png"))


if __name__ == "__main__":
    main()
