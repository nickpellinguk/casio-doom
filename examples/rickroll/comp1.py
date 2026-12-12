#!/usr/bin/env python3
"""Shot composite: background layer, a 1-pixel white gap around the figure, then the figure
(flat8 + graded knight shading).  python3 examples/rickroll/comp1.py SHOT -> out/shots/sNN-comp.gif (quarter speed + normal)"""
import os, sys
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import layers as LY, face as FC, importance as IM, hatch as HT, background as BG, hires as HI, stripes as ST, mic as MC
from PIL import Image

n = int(sys.argv[1]); W, H = 96, 64
NOPAN = '--nopan' in sys.argv                                     # wide background held at the first frame's view
P = dict(IM.PRESETS["flat8"], **HT.SHOT.get(n, {}))
fr = LY.load("out/src/rick30.mp4", 12.5); ms = np.load("out/layers/mattes.npy"); shot = LY.cuts(fr)
idx = np.flatnonzero(shot == n); LM = FC.shot_landmarks(fr[idx], ms[idx])
Ls = [None if np.isnan(LM[j, 0, 0]) else LM[j] for j in range(len(idx))]
j0 = len(idx) // 2; t = IM.render(fr[idx[j0]], ms[idx[j0]], Ls[j0], P)[2]
bg = BG.layer(n)[0] if n in BG.SHOTS else np.zeros((H, W), bool)
hi = HI.load(); LINES = (np.indices((H, W))[0] % 2 == 0)      # the striped shirt: alternate rows
mics = MC.track([hi[i] for i in idx], n)
import measure as ME
M2 = ME.mattes2x(np.array([hi[i] for i in idx]), f"s{n:02d}") if n in (5, 6, 7, 8, 9, 10) else None   # head shape from the 2x matte
def fix_heads(M):
    """A matte whose area jumps past both neighbours' (the background taken in as head) gets its head
    and neck from the neighbours' mattes, aligned on the body."""
    M = M.copy(); a = M.reshape(len(M), -1).sum(1)
    for j in range(1, len(M) - 1):
        if a[j] < 1.12 * max(a[j - 1], a[j + 1]): continue
        h = M.shape[1]; ys = np.flatnonzero(M[j].any(1)); mid = slice(ys[0] + (ys[-1] - ys[0]) // 3, ys[-1])
        cx = lambda m: np.flatnonzero(m[mid].any(0)).mean()
        nb = np.ones_like(M[j])
        for k in (j - 1, j + 1): nb &= np.roll(M[k], int(round(cx(M[j]) - cx(M[k]))), 1)
        w = nb.sum(1); sh = int(np.flatnonzero(w > 0.5 * w.max())[0])             # the shoulders
        M[j][:sh] = nb[:sh]
        print(f"matte {j}: head replaced above row {sh} ({a[j]} -> {M[j].sum()} px)")
    return M
if M2 is not None: M2 = fix_heads(M2)
if M2 is not None:                                             # landmarks found on the 2x frames themselves: the two
    sm2 = np.array([cv2.resize(np.asarray(hi[i]), (384, 256), interpolation=cv2.INTER_AREA) for i in idx])   # sources
    LM2 = FC.shot_landmarks(sm2, M2.astype(np.float32)[:, ::2, ::2])                                     # don't quite line up
ONE = np.ones((3, 3), np.uint8)
OUTLINE = {9, 10, 11}
CLOTHES_BLACK = {11}
PANO = {}
if n == 10:                                                    # one wide arcade the camera pans across
    z = np.load(f"out/layers/pano{n}_2x.npz"); PANO[n] = (BG.wall9(z["plate"], z["hole"], w=int(round(z["plate"].shape[1] / 8))), z["x"])
if n == 9:                                                     # the arcade: a clean plate from all ten frames
    BG9 = BG.wall9(np.load("out/layers/plate9_2x.npy"), np.load("out/layers/hole9_2x.npy"))
if n == 8:                                                     # the wall from frame 5, where the bricks show best;
    k5 = idx[4]; BG8, light = BG.from_bricks(hi[k5])           # behind Rick the brick checker continues, with a
    occ = cv2.resize(ms[k5].astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.3   # mortar course on every
    vis = ~occ & ~light; lines = vis & ~BG8 & BG.CHECK        # row that has one in the visible wall
    rows = lines.sum(1) > 0.25 * np.maximum(1, vis.sum(1) / 2)
    fill = occ & ~light
    BG8 = np.where(fill, BG.CHECK & ~rows[:, None], BG8)
    h5 = cv2.resize(cv2.cvtColor(np.asarray(hi[k5]), cv2.COLOR_RGB2HSV)[..., 0].astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
    pillar = light & ~occ & (h5 > 90) & (h5 < 135)             # the pale blue wall at the right: knight's 20%
    pillar = cv2.morphologyEx(pillar.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    BG8 = np.where(pillar, BG.STONE["knight"], BG8)
def cap50(b):
    """Anything denser than a 50% checker (judged per 2x2 cell) becomes the checker."""
    d = cv2.blur(b.astype(np.float32), (2, 2), anchor=(0, 0), borderType=cv2.BORDER_REPLICATE)
    chk = (np.indices(b.shape).sum(0) % 2 == 0)
    return np.where(d > 0.5, chk, b)


FIX = {5, 6, 7, 8, 9, 10}
SHADE = {6: 0.10}
REDRAW = {6, 8}
CLEAN_BROW = {8}                                        # shot 6: every face from the segmenter                                   # shot 6: only the clearly shaded side


_SEG = []
def hair4x(i, m2):
    """Hair from the 4x frame by a learned segmenter (MediaPipe selfie multiclass, class 1 = hair): it treats the
    thick styled hair and the short hair round the ears as one thing, which colour tests did not."""
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    del _SEG[1:]
    if not _SEG:
        _SEG.append(vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path="out/models/selfie_multiclass.tflite"), output_confidence_masks=True)))
    f = np.ascontiguousarray(cv2.imread(f"out/src/hi4/{i}.png")[..., ::-1])
    cm = _SEG[0].segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=f)).confidence_masks
    lo = lambda c: cv2.resize(cm[c].numpy_view().astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.5
    g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32)      # creases (nose side, nostril, eyelids, mouth):
    dog = cv2.GaussianBlur(g, (0, 0), 24) - cv2.GaussianBlur(g, (0, 0), 6)   # darker than their surroundings at 4x
    inner = cv2.erode((cm[3].numpy_view() > 0.5).astype(np.uint8), np.ones((S5["crease_in"],) * 2, np.uint8)).astype(bool)  # away from the face's edge
    _SEG.append(cv2.resize(((dog > S5["crease"]) & inner).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.3)
    _SEG.append((lo(2) | lo(3), lo(4)))                               # skin (face + body), clothes
    return lo(1), lo(3)                                               # hair, face skin


def hair2x(f2, m2, L):
    """Hair and ears at 2x, by example. Skin is sampled from the middle of the face, hair from the figure well above
    the face; every other pixel of the head (outside the face landmarks, above the chin) goes to the nearer of the
    two colour models. Returns (hair, ears) at screen res."""
    lab = cv2.cvtColor(cv2.GaussianBlur(f2, (0, 0), 1.5), cv2.COLOR_RGB2LAB).astype(np.float32)
    h2 = np.zeros(m2.shape, np.uint8); cv2.fillConvexPoly(h2, cv2.convexHull((L[:, :2] * 2).astype(np.int32)), 1)
    hb = h2.astype(bool); core = cv2.erode(h2, np.ones((15, 15), np.uint8)).astype(bool)
    chin = int(L[152, 1] * 2); fh = (L[152, 1] - L[10, 1]) * 2
    topr = np.where(hb.any(0), hb.argmax(0), 10 ** 6)
    above = m2 & (np.arange(m2.shape[0])[:, None] < topr[None, :] - S5["hairline"] * fh)
    g = lab[..., 0]; dark = m2 & ~hb & (g < np.median(g[core]) * 0.6); dark[chin:] = False
    hs = above | dark                                                 # hair examples: above the face, or clearly dark
    def model(x):
        x = x.reshape(-1, 3); mu = x.mean(0); C = np.cov(x.T) + np.eye(3) * 4; return mu, np.linalg.inv(C)
    def dist(mu, Ci):
        d = lab - mu; return np.einsum("...i,ij,...j->...", d, Ci, d)
    head = m2 & ~hb; head[int(L[1, 1] * 2 + 0.15 * fh):] = False   # down to the ear lobes, not the neck
    if hs.sum() < 50 or core.sum() < 50:
        hair, ear = hs, np.zeros_like(hs)
    else:
        dh, ds = dist(*model(lab[hs])), dist(*model(lab[core]))
        hair = head & (dh < ds) | above; ear = head & ~hair
    hair = cv2.morphologyEx(hair.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    ear = cv2.morphologyEx(ear.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    lo = lambda k: cv2.resize(k.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.4
    return lo(hair), lo(ear)
S5 = dict(hair_hi=0.80, hair_dark=0.80, hair_sat=25, hair_hue=3, h4_hue=15, lm_iou=0.6, brow_frac=0.28, hair_shade=0.80, shade_d=0.12, crease=6, crease_in=49, shade_ramp=0.15, feature=0.72, h4_sat=175, hairline=0.25)
STRIPE = {7: dict(side=0.2, amp=4, anti=-0.3), 6: dict(side=0.2, amp=4, anti=-0.3), 5: dict(side=0.2, amp=4, anti=-0.3)}       # shot 5: the mic stand crosses the shirt at the collar
out = []; BGS = []
for j, i in enumerate(idx):
    b = IM.render(fr[i], ms[i], Ls[j], P, t)[0]
    b |= HT.knight(HT.amount(fr[i], ms[i], Ls[j], P, b, SHADE.get(n, 0.07)))
    sh = ST.lowres(ST.mask(np.asarray(hi[i]), ms[i], **STRIPE.get(n, {}))); b = np.where(sh, LINES, b)
    fig = cv2.resize(np.asarray(ms[i], np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.5
    if M2 is not None and Ls[j] is not None:
        c = int(np.ceil(Ls[j][152, 1] / 4)) + 1
        f2 = cv2.resize(M2[j].astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.5
        fig = f2                                                   # the 2x matte throughout: no seam at the chin
    halo = cv2.dilate(fig.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if n in PANO: x0 = int(round(PANO[n][1][0 if NOPAN else j] / 8)); bg = PANO[n][0][:, x0:x0 + W]   # pan across one wide wall
    elif n == 9: bg = BG9                                          # one static arcade (built by plate9 below)
    elif n == 8: bg = BG8                                          # one static wall for the whole shot
    elif "tone" in BG.SHOTS.get(n, {}): bg = BG.from_tone(n, **BG.SHOTS[n]["tone"], frame=fr[i])[0]   # per frame: the camera moves
    bg = cap50(bg)                                                 # backgrounds: never darker than 50%
    BGS.append(bg)
    o = np.where(fig, b, bg & ~halo)
    if Ls[j] is not None:                                          # black outline round the head, white beyond
        chin = int(np.ceil(Ls[j][152, 1] / 4)) + 1
        head = fig.copy(); head[chin:] = False
        ring1 = cv2.dilate(head.astype(np.uint8), ONE).astype(bool) & ~fig
        ring2 = cv2.dilate(ring1.astype(np.uint8), ONE).astype(bool) & ~fig & ~ring1
        o[ring2] = False; o[ring1] = True
    if n in FIX:                                                   # per-shot drawing fixes
        sm = cv2.resize(fr[i], (W, H), interpolation=cv2.INTER_AREA)
        ycc = cv2.cvtColor(cv2.GaussianBlur(sm, (3, 3), 0), cv2.COLOR_RGB2YCrCb).astype(np.int32)
        skin = fig & (ycc[..., 1] > 140) & (ycc[..., 2] < 128) & (ycc[..., 0] > 70)
        if Ls[j] is not None:
            chin = int(np.ceil(Ls[j][152, 1] / 4)) + 1; top = int(Ls[j][10, 1] / 4); cx = Ls[j][1, 0] / 4
            fh = (Ls[j][152, 1] - Ls[j][10, 1]) / 4
            hands = skin.copy(); hands[:int(chin + 0.6 * fh)] = False   # hands: skin well below the chin (not the neck)              # hands: skin below the chin
            hands = cv2.morphologyEx(hands.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(bool)
            o[cv2.dilate(hands.astype(np.uint8), ONE).astype(bool) & ~hands] = True   # black outline round the hands
            hull = np.zeros((H, W), np.uint8)                          # the face: landmark hull, so ginger hair
            cv2.fillConvexPoly(hull, cv2.convexHull((Ls[j][:, :2] / 4).astype(np.int32)), 1)   # isn't taken for skin
            brow = int(Ls[j][334, 1] / 4)
            if os.path.exists(f"out/src/hi4/{i}.png"):
                (hair, face), ear = hair4x(i, M2[j]), np.zeros((H, W), bool)
                sk, cl = _SEG[2]                                       # neck against collar: a black line on the
                col = cl & cv2.dilate(sk.astype(np.uint8), ONE).astype(bool) & ~sk   # collar side where they meet
                col[: chin - 1] = False; col[chin + int(fh * 0.8):] = False   # just under the chin, round the neck
                col[:, : max(0, int(cx - fh * 0.7))] = False; col[:, int(cx + fh * 0.7) + 1:] = False
                o[col & fig] = True
                iou = (face & hull.astype(bool)).sum() / max(1, (face | hull.astype(bool)).sum())
                if iou < S5["lm_iou"] or n in REDRAW:                  # landmarks lost the face, or the shot is
                    g4 = cv2.cvtColor(sm, cv2.COLOR_RGB2GRAY).astype(np.float32)   # drawn this way throughout:
                    ref = np.median(g4[face]) if face.any() else 128             # face skin from the segmenter,
                    lit = np.percentile(g4[face], 80) if face.any() else 128      # features clearly dark -> black,
                    d = (lit - cv2.GaussianBlur(g4, (0, 0), 1.0)) / lit           # shade by darkness against the
                    a = np.clip((d - S5["shade_d"]) / S5["shade_ramp"], 0, 1)     # lit skin -> graded knight
                    a[~cv2.erode(face.astype(np.uint8), ONE).astype(bool)] = 0   # (none along the outline)
                    o[face] = ((g4 < ref * S5["feature"]) | HT.knight(a) | _SEG[1])[face]
                    print("face redrawn", j, round(float(iou), 2))
            else: hair, ear = hair2x(np.asarray(hi[i]), M2[j], LM2[j])
            hair &= fig; ear &= fig & ~hair
            o[ear] = False                                             # ears: plain white, no shade       # hair found in the 2x image
            first = hair & (np.cumsum(hair, 0) == 1)                   # the top pixel of the hair in each column
            gy = cv2.cvtColor(sm, cv2.COLOR_RGB2GRAY) / 255.0
            lit = np.zeros((H, W), bool); lit[:, : int(cx)] = True     # light from the top left: highlight on the left half only
            o[hair & ~(first & lit) & ~(lit & (gy >= S5["hair_hi"]))] = True   # black elsewhere, unless really bright
            if n in CLEAN_BROW and face.any():                         # forehead: no stray black blobs between the
                ys = np.flatnonzero(face.any(1)); top = ys[0]          # hairline and the brows
                brow = top + int(S5["brow_frac"] * (ys[-1] - top))
                fh_ = face.copy(); fh_[brow:] = False
                o[fh_ & ~hair] = False
    if n in CLOTHES_BLACK and os.path.exists(f"out/src/hi4/{i}.png"):   # clothes: plain black, no modelling
        hb, _ = hair4x(i, ms[i] > 0.5); o[_SEG[2][1] & fig] = True
        g4 = cv2.resize(cv2.cvtColor(cv2.imread(f"out/src/hi4/{i}.png"), cv2.COLOR_BGR2GRAY).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
        hf = hb & fig; ref = np.percentile(g4[hf], 85) if hf.any() else 0   # against the lit hair
        dk = hf & (o | (g4 < ref * S5["hair_shade"]))              # fair hair: its darker parts 50%, never solid
        o[dk] = (np.indices((H, W)).sum(0) % 2 == 0)[dk]
    if n in OUTLINE:                                               # whole figure: black outline, white gap beyond
        r1 = cv2.dilate(fig.astype(np.uint8), ONE).astype(bool) & ~fig
        r2 = cv2.dilate(r1.astype(np.uint8), ONE).astype(bool) & ~fig & ~r1
        o[r2] = False; o[r1] = True
    o = MC.draw(o, mics[j])                                        # the mic: front vector layer
    out.append(o)
np.save(f"out/shots/s{n:02d}-comp.npy", np.array(out))
np.save(f"out/shots/s{n:02d}-bg.npy", cap50(PANO[n][0]) if n in PANO and not NOPAN else cap50(PANO[n][0][:, int(round(PANO[n][1][0]/8)):][:, :W]) if n in PANO else BGS[0])   # the static background layer, for encode.py
K = 4; on, off = (30, 40, 35), (170, 185, 160)
def lcd(x):
    a = np.repeat(np.repeat(x, K, 0), K, 1); img = np.where(a[..., None], on, off).astype(np.uint8)
    img[K - 1::K] = (img[K - 1::K] * 0.9).astype(np.uint8); img[:, K - 1::K] = (img[:, K - 1::K] * 0.9).astype(np.uint8); return img
gap = np.full((H * K, 8, 3), 60, np.uint8)
ims = [Image.fromarray(np.concatenate([np.array(Image.fromarray(fr[i]).resize((W * K, H * K))), gap, lcd(x)], 1)).quantize(64) for i, x in zip(idx, out)]
ims[0].save(f"out/shots/s{n:02d}-comp-quarter.gif", save_all=True, append_images=ims[1:], duration=320, loop=0)
ims[0].save(f"out/shots/s{n:02d}-comp.gif", save_all=True, append_images=ims[1:], duration=80, loop=0)
Image.fromarray(lcd(out[0])).save(f"out/shots/s{n:02d}-comp.png")
print("wrote", f"out/shots/s{n:02d}-comp-quarter.gif")
