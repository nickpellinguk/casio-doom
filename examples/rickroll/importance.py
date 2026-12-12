#!/usr/bin/env python3
"""Importance-guided 1-bit filter: amplify facial features, play everything else down.

Nothing is drawn: the result is the picture itself, reshaped so that what the eye looks for survives
at 96x64. For each frame (working size 384x256, 4x the screen):

  1. importance  from the face landmarks: 1 at the eyes, brows, nostrils and mouth, falling off
                 over the face (mid), low on hair, clothes and background
  2. enlarge     a smooth local magnification (mag) around each eye and the mouth, so they cover
                 whole screen pixels
  3. abstract    edge-preserving smoothing, strong where importance is low (hair becomes one shape,
                 a cheek one tone), none at the features
  4. contrast    local contrast raised in proportion to importance (gain)
  5. shrink      to 96x64 per 4x4 block: the mean where importance is low; towards the block's
                 extreme (darkest or lightest, whichever is further from the mean) where it is high,
                 so a two-pixel nostril survives as a pixel (after Kopf et al. 2013, much simplified)
  6. 1-bit       one threshold for the shot (Otsu over the people), nudged by importance (bias)

    python3 examples/rickroll/importance.py SHOT [--clip out/src/rick30.mp4]
Writes out/shots/sNN-imp.png: source, importance, then subtle / medium / strong settings.
"""
import argparse, os, sys
import numpy as np, cv2
from scipy import ndimage as ndi
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import layers as LY, face as FC

W, H, K = 96, 64, 4
EYE_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
EYE_L = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
BROW_R = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
BROW_L = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
NOSE = [64, 98, 97, 2, 326, 327, 294, 48, 278]
MOUTH = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]

PRESETS = {
    "flat8": dict(mag=1.2, smooth=0.6, gain=1.2, extreme=0.5, bias=0.06, flat=8),
    "flat16": dict(mag=1.2, smooth=0.6, gain=1.2, extreme=0.5, bias=0.06, flat=16),
    "flat28": dict(mag=1.2, smooth=0.6, gain=1.2, extreme=0.5, bias=0.06, flat=28),
    "subtle": dict(mag=1.2, smooth=0.6, gain=1.2, extreme=0.5, bias=0.06),
}


def feature_size(L, idxs):
    p = L[idxs]; return p.mean(0), max(np.ptp(p[:, 0]), np.ptp(p[:, 1]), 4.0)


def ears(L):
    """Ear ellipses guessed from the landmarks (MediaPipe has none): just outside the face's side edge
    (234 / 454), between eye and nose-tip height. Returns [(centre, (ax, ay), angle, visibility)].
    Visibility falls as the head turns that side away (nose tip near that edge)."""
    fw = np.linalg.norm(L[454] - L[234]); fh = np.linalg.norm(L[152] - L[10])
    up = (L[10] - L[152]) / max(fh, 1e-6)                     # face "up" direction
    ang = np.degrees(np.arctan2(up[0], -up[1]))
    out = []
    for edge, other in ((234, 454), (454, 234)):
        side = (L[edge] - L[other]) / max(fw, 1e-6)
        eye_y = L[[33, 263]].mean(0); mid = L[edge] + (L[1] - L[edge]) * 0 + up * np.dot(((eye_y + L[1]) / 2 - L[edge]), up)
        c = mid + side * 0.03 * fw
        vis = np.clip((2 * np.dot(L[1] - L[edge], -side) / fw - 0.6) / 0.3, 0, 1)   # nose's distance across the face
        out.append((c, (0.09 * fw, 0.16 * fh), ang, vis))
    return out


def ear_mask(L, shape, weighted=False, f=None, red=6):
    """Ears. Without a frame: the landmark guess. With one: the guess (moved outward and enlarged) is only
    the search area; the ear is the largest patch in it redder (YCrCb Cr) than the face by `red`."""
    m = np.zeros(shape, np.float32)
    if f is not None:
        cr = cv2.cvtColor(f, cv2.COLOR_RGB2YCrCb)[..., 1].astype(np.float32)
        ov = np.zeros(shape, np.uint8); cv2.fillPoly(ov, [np.round(FC.oval(L)).astype(np.int32)], 1)
        ref = np.median(cr[ov > 0]); fw = np.linalg.norm(L[454] - L[234])
    for k, (c, (ax, ay), ang, vis) in enumerate(ears(L)):
        if vis <= 0.2: continue
        if f is None:
            cv2.ellipse(m, (int(c[0]), int(c[1])), (int(ax), int(ay)), ang, 0, 360, float(vis), -1); continue
        side = (L[234] - L[454]) if k == 0 else (L[454] - L[234]); side = side / max(np.linalg.norm(side), 1e-6)
        cs = c + side * 0.06 * fw
        area = np.zeros(shape, np.uint8)
        cv2.ellipse(area, (int(cs[0]), int(cs[1])), (int(ax * 1.8), int(ay * 1.4)), ang, 0, 360, 1, -1)
        cand = ((cr > ref + red) & (area > 0) & (ov == 0)).astype(np.uint8)
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(cand)
        if n > 1:
            b = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
            if st[b, cv2.CC_STAT_AREA] > 0.15 * np.pi * ax * ay: m[lab == b] = vis
    return m if weighted else m > 0


def importance(L, m, shape):
    h, w = shape; yy, xx = np.mgrid[0:h, 0:w]
    imp = np.where(m, 0.15, 0.0)
    if L is None: return imp
    ov = np.zeros(shape, np.uint8); cv2.fillPoly(ov, [np.round(FC.oval(L)).astype(np.int32)], 1)
    imp = np.maximum(imp, ndi.gaussian_filter(ov.astype(float), 6) * 0.5)
    for idxs, wgt in ((EYE_R, 1), (EYE_L, 1), (BROW_R, 0.8), (BROW_L, 0.8), (NOSE, 0.9), (MOUTH, 1)):
        c, s = feature_size(L, idxs)
        g = np.exp(-((xx - c[0]) ** 2 + (yy - c[1]) ** 2) / (2 * (0.6 * s) ** 2))
        imp = np.maximum(imp, wgt * g)
    for c, (ax, ay), ang, vis in ears(L):                       # ears: lower weight, fade as they turn away
        a = np.radians(ang); dx, dy = xx - c[0], yy - c[1]
        u, v = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
        imp = np.maximum(imp, 0.7 * vis * np.exp(-((u / ax) ** 2 + (v / ay) ** 2) / 2))
    return np.clip(imp, 0, 1)


def magnify(img, L, mag, extra=()):
    """Inverse-mapped local magnification around each eye and the mouth (smooth falloff to radius R)."""
    if L is None or mag <= 1: return img, extra
    h, w = img.shape[:2]; yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mx, my = xx.copy(), yy.copy()
    for idxs in (EYE_R, EYE_L, MOUTH):
        c, s = feature_size(L, idxs); R = 1.3 * s
        dx, dy = mx - c[0], my - c[1]; r = np.hypot(dx, dy)
        t = np.clip(1 - (r / R) ** 2, 0, 1) ** 2                  # 1 at the centre, 0 at R
        f = 1 - (1 - 1 / mag) * t                                  # sample closer to the centre: magnify
        mx, my = (c[0] + dx * f).astype(np.float32), (c[1] + dy * f).astype(np.float32)
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ex = [cv2.remap(e.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for e in extra]
    return out, ex


def abstract(g, imp, strength):
    """Blend towards a strongly edge-preserving smoothed image where importance is low."""
    s = g.astype(np.float32)
    for _ in range(3): s = cv2.bilateralFilter(s, 9, 0.12, 6)
    s = cv2.medianBlur((s * 255).astype(np.uint8), 7).astype(np.float32) / 255
    a = strength * (1 - imp)
    return a * s + (1 - a) * g


def shrink(g, imp, extreme):
    """4x4 blocks: the mean, pulled towards the block's extreme value by importance."""
    b = g.reshape(H, K, W, K).transpose(0, 2, 1, 3).reshape(H, W, K * K)
    mean = b.mean(-1); lo, hi = b.min(-1), b.max(-1)
    ext = np.where(mean - lo > hi - mean, lo, hi)
    ib = imp.reshape(H, K, W, K).mean((1, 3))
    return mean + extreme * ib * (ext - mean), ib


def otsu(v):
    v = np.clip(v, 0, 1); h, e = np.histogram(v, 64, (0, 1)); c = (e[:-1] + e[1:]) / 2
    best, bt = -1, 0.5
    for i in range(1, 64):
        w0, w1 = h[:i].sum(), h[i:].sum()
        if w0 == 0 or w1 == 0: continue
        m0, m1 = (h[:i] * c[:i]).sum() / w0, (h[i:] * c[i:]).sum() / w1
        bv = w0 * w1 * (m0 - m1) ** 2
        if bv > best: best, bt = bv, e[i]
    return bt


def skin(f, m, hmax=None, L=None, chin=None):
    """Skin by colour (YCrCb box), inside the figure, cleaned up.
    hmax: also require HSV hue <= hmax (OpenCV 0-180 scale), to drop ginger hair.
    chin: with landmarks, drop skin more than chin x face height below the chin (collar, jacket)."""
    y, cr, cb = cv2.split(cv2.cvtColor(f, cv2.COLOR_RGB2YCrCb))
    s = (cr > 138) & (cr < 172) & (cb > 85) & (cb < 128) & (y > 50) & (m > 0.5)
    if hmax is not None:
        hh = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)[..., 0]; s &= (hh <= hmax) | (hh >= 170)
    if chin is not None and L is not None:
        fh = L[152, 1] - L[10, 1]; s[int(max(0, L[152, 1] + chin * fh)):] = False
    s = cv2.morphologyEx(s.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    s = cv2.morphologyEx(s, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(s)
    keep = np.zeros(n, bool); keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 150
    return keep[lab]


def face_region(f, m, L, P={}):
    """Where the lighting is taken out: skin by colour, plus the landmark face oval when there is one."""
    r = skin(f, m, P.get("hmax"), L, P.get("chin"))
    if L is not None:
        ov = np.zeros(r.shape, np.uint8); cv2.fillPoly(ov, [np.round(FC.oval(L)).astype(np.int32)], 1)
        if P.get("near") is not None:                              # only skin within a margin of the face oval
            k = int(P["near"] * (L[152, 1] - L[10, 1])) * 2 + 1
            r &= (cv2.dilate(ov, np.ones((k, k), np.uint8)) > 0) | ear_mask(L, r.shape)
        r |= ov > 0
    return r


def render(f, m, L, P, thresh=None):
    g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    region = face_region(f, m, L, P) if P.get("flat") else None
    earw = ear_mask(L, g.shape, True, f) if (L is not None and P.get("ear")) else None
    if earw is not None: m = np.maximum(np.asarray(m, np.float32), (earw > 0).astype(np.float32))
    imp = importance(L, m, g.shape)
    g, (imp, mm) = magnify(g, L, P["mag"], (imp, m))
    if region is not None and region.sum() > 100:                  # take the lighting out of the skin only
        ov = region.astype(np.uint8)
        wf = cv2.GaussianBlur(ov.astype(np.float32), (0, 0), 6)
        if L is not None:                                          # ears keep their own shading
            if earw is not None: wf *= 1 - cv2.GaussianBlur((earw > 0).astype(np.float32), (0, 0), 3)
        illum = cv2.GaussianBlur(g, (0, 0), P["flat"])
        flat = np.clip(g / np.maximum(illum, 0.05) * np.median(g[ov > 0]), 0, 1)
        g = wf * flat + (1 - wf) * g
    g = abstract(g, imp, P["smooth"])
    if earw is not None:                                           # ears: fold shadows need extra local contrast
        ew = cv2.GaussianBlur(earw, (0, 0), 3)
        g = np.clip(g + P["ear"] * ew * (g - cv2.GaussianBlur(g, (0, 0), 3)), 0, 1)
    g = np.clip(g + P["gain"] * imp * (g - cv2.GaussianBlur(g, (0, 0), 4)), 0, 1)
    v, ib = shrink(g, imp, P["extreme"])
    fig = cv2.resize(np.asarray(mm, np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.5
    sel = fig
    if region is not None:                                         # threshold hair and clothes on their own
        fr_ = cv2.resize(region.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.3
        if (fig & ~fr_).sum() > 50: sel = fig & ~fr_
    t = otsu(v[sel]) if thresh is None and sel.any() else (thresh or 0.5)
    out = (v < t + P["bias"] * ib) & fig                           # True = black; features lean dark
    if L is not None or region is not None:                        # skin: its own threshold, so only features go dark
        if region is not None: ov = region.astype(np.uint8)
        else: ov = np.zeros(g.shape, np.uint8); cv2.fillPoly(ov, [np.round(FC.oval(L)).astype(np.int32)], 1)
        fo = cv2.resize(ov.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.6
        if fo.sum() > 20:
            ts = np.median(v[fo]) - 0.07
            out[fo] = v[fo] < ts + P["bias"] * ib[fo]
    if earw is not None:                                           # ears: their own threshold, folds go dark
        el = cv2.resize((earw > 0).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.4
        if el.sum() >= 4: out[el] = v[el] < np.median(v[el]) - P.get("ear_d", 0.04)
    return out, imp, t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("shot", type=int); ap.add_argument("--clip", default="out/src/rick30.mp4")
    ap.add_argument("--fps", type=float, default=12.5)
    a = ap.parse_args()
    fr = LY.load(a.clip, a.fps); ms = np.load("out/layers/mattes.npy"); shot = LY.cuts(fr)
    idx = np.flatnonzero(shot == a.shot)
    LM = FC.landmarks(fr[idx])
    pick = np.linspace(0, len(idx) - 1, min(4, len(idx))).round().astype(int)
    from PIL import Image, ImageDraw
    S = 3; tw, th = W * S, H * S
    rows = ["source", "importance"] + list(PRESETS)
    sheet = Image.new("RGB", (len(pick) * (tw + 6) + 90, len(rows) * (th + 6)), (70, 70, 70)); d = ImageDraw.Draw(sheet)
    gifs = {k: [] for k in PRESETS}
    # one threshold per shot and preset, from the middle frame
    th_ = {}
    for k, P in PRESETS.items():
        j = len(idx) // 2; L = None if np.isnan(LM[j, 0, 0]) else LM[j]
        th_[k] = render(fr[idx[j]], ms[idx[j]], L, P)[2]
    for j, i in enumerate(idx):
        L = None if np.isnan(LM[j, 0, 0]) else LM[j]
        for k, P in PRESETS.items():
            gifs[k].append(render(fr[i], ms[i], L, P, th_[k])[0])
    for r, name in enumerate(rows):
        d.text((4, r * (th + 6) + th // 2), name, fill=(255, 255, 0))
        for c, j in enumerate(pick):
            i = idx[j]; L = None if np.isnan(LM[j, 0, 0]) else LM[j]
            if name == "source": im = Image.fromarray(fr[i]).resize((tw, th))
            elif name == "importance":
                imp = importance(L, ms[i], fr[i].shape[:2])
                im = Image.fromarray((imp * 255).astype(np.uint8)).resize((tw, th))
            else: im = Image.fromarray(np.where(gifs[name][j], 0, 255).astype(np.uint8)).resize((tw, th), Image.NEAREST)
            sheet.paste(im, (90 + c * (tw + 6), r * (th + 6)))
    os.makedirs("out/shots", exist_ok=True)
    sheet.save(f"out/shots/s{a.shot:02d}-imp.png")
    for k, fs in gifs.items():
        ims = [Image.fromarray(np.where(x, 0, 255).astype(np.uint8)).resize((288, 192), Image.NEAREST) for x in fs]
        ims[0].save(f"out/shots/s{a.shot:02d}-imp-{k}.gif", save_all=True, append_images=ims[1:], duration=80, loop=0)
    print("wrote", f"out/shots/s{a.shot:02d}-imp.png", "thresholds", {k: round(float(v), 3) for k, v in th_.items()})
