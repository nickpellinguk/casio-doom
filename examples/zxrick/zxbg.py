#!/usr/bin/env python3
"""One clean background plate per shot for the Spectrum frames (512 x 384 sources).

Mattes: rembg u2net_human_seg per frame (cached in out/zx/mattes.npy). Plate: the shot's frames aligned
to its middle frame by phase correlation, each pixel averaged over the frames where the (dilated)
figure is not over it; where the figure always is, the hole is inpainted.

    python3 examples/zxrick/zxbg.py          -> out/zx/plates.npz (plate per shot, hole per shot)
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
sys.path.insert(0, os.path.join(ROOT, "examples", "rickroll"))
import numpy as np, cv2

N, W, H = 129, 512, 384


def mattes(src):
    path = os.path.join(ROOT, "out", "zx", "mattes.npy")
    if os.path.exists(path): return np.load(path)
    from rembg import new_session, remove
    from PIL import Image
    s = new_session("u2net_human_seg"); out = []
    for i, f in enumerate(src):
        out.append(np.asarray(remove(Image.fromarray(np.asarray(f)), session=s, only_mask=True)) > 127)
        if i % 20 == 0: print(f"  matte {i}/{len(src)}", flush=True)
    out = np.array(out); np.save(path, out); return out


def classes(src):
    """MediaPipe selfie multiclass per frame (0 background, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 other),
    as a class map at 256 x 192; cached in out/zx/classes.npy."""
    path = os.path.join(ROOT, "out", "zx", "classes.npy")
    if os.path.exists(path): return np.load(path)
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=os.path.join(ROOT, "out", "models", "selfie_multiclass.tflite")),
        output_confidence_masks=True))
    out = []
    for f in src:
        cm = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(f))).confidence_masks
        c = np.stack([cv2.resize(m.numpy_view().astype(np.float32).squeeze(), (256, 192), interpolation=cv2.INTER_AREA) for m in cm])
        out.append(c.argmax(0).astype(np.uint8))
    out = np.array(out); np.save(path, out); return out


def fix_heads(M):
    """As the Casio's comp1.fix_heads, but against the shot's median: a matte whose area is over 1.12 x the
    median (background taken in as head) gets its head and neck from the nearest good mattes either side,
    aligned on the body. Only in shots where the other mattes stay within 12% of the median."""
    M = M.copy(); a = M.reshape(len(M), -1).sum(1); med = np.median(a); good = a <= 1.12 * med
    if (~good).sum() > len(M) / 3 or (np.abs(a[good] / med - 1) > 0.12).any(): return M    # the figure really changes size
    for j in np.flatnonzero(~good):
        nbs = [k for k in (max([k for k in range(j) if good[k]], default=None),
                           min([k for k in range(j + 1, len(M)) if good[k]], default=None)) if k is not None]
        if not nbs: continue
        ys = np.flatnonzero(M[j].any(1)); mid = slice(ys[0] + (ys[-1] - ys[0]) // 3, ys[-1])
        cx = lambda m: np.flatnonzero(m[mid].any(0)).mean()
        nb = np.ones_like(M[j])
        for k in nbs: nb &= np.roll(M[k], int(round(cx(M[j]) - cx(M[k]))), 1)
        w = nb.sum(1); sh = int(np.flatnonzero(w > 0.5 * w.max())[0])
        M[j][:sh] = nb[:sh]; print(f"  matte {j}: head replaced above row {sh} from {nbs}")
    return M


def plate(fr, ms):
    g = lambda x: cv2.cvtColor(x.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    base = fr[len(fr) // 2].astype(np.float32); S, Mk = [], []
    for f, m in zip(fr, ms):
        f = f.astype(np.float32); (dx, dy), _ = cv2.phaseCorrelate(g(base), g(f))
        T = np.float32([[1, 0, -dx], [0, 1, -dy]])
        S.append(cv2.warpAffine(f, T, (W, H), borderMode=cv2.BORDER_REPLICATE))
        Mk.append(cv2.warpAffine(cv2.dilate(m.astype(np.uint8), np.ones((25, 25), np.uint8)), T, (W, H), borderValue=1) > 0)
    S, Mk = np.array(S), np.array(Mk); w = (~Mk).astype(np.float32)[..., None]
    p = (S * w).sum(0) / np.maximum(w.sum(0), 1e-3); hole = w.sum(0)[..., 0] == 0
    p = cv2.inpaint(np.clip(p, 0, 255).astype(np.uint8), hole.astype(np.uint8), 9, cv2.INPAINT_TELEA)
    return p, hole


if __name__ == "__main__":
    import layers as LY
    src = np.load(os.path.join(ROOT, "out", "zx", "src512.npy"), mmap_mode="r")[:N]
    ms = mattes(src)
    small = np.array([cv2.resize(np.asarray(f), (256, 192), interpolation=cv2.INTER_AREA) for f in src])
    shot = LY.cuts(small)
    P, Hs = [], []
    for n in range(shot[-1] + 1):
        idx = np.flatnonzero(shot == n)
        p, h = plate(np.asarray(src[idx]), ms[idx]); P.append(p); Hs.append(h)
        print(f"shot {n}: frames {idx[0]}-{idx[-1]}, hole {100 * h.mean():.1f}%")
    np.savez(os.path.join(ROOT, "out", "zx", "plates.npz"), plates=np.array(P), holes=np.array(Hs), shot=shot)


def fine_lines(n, frames, thr=2.5, strips=()):
    """A shot's fine background detail (e.g. projected leading) traced on the 4K original: 4:3 frames at 2048x1536,
    median of the pixels the figure never covers, dark-line high-pass, thinned, then brought to 256x192 (any line
    pixel in a block) and thinned again to single-pixel lines. Saved as out/zx/fine{n}.npy for zxconv."""
    import subprocess, glob
    from skimage.morphology import skeletonize, remove_small_objects
    V = glob.glob("/mnt/user-data/uploads/*/*4K Remaster*.webm")[0]
    ms = np.load(os.path.join(ROOT, "out", "zx", "mattes.npy"))
    d = os.path.join(ROOT, "out", "zx", "hi"); os.makedirs(d, exist_ok=True)
    fr, mk = [], []
    for i in frames:                                              # src512 frame i is at i * 0.08 + 0.005 s
        p = os.path.join(d, f"{i}.png")
        if not os.path.exists(p):
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{i * 0.08 + 0.005}", "-i", V, "-frames:v", "1",
                            "-vf", "crop=ih*4/3:ih:(iw-ih*4/3)/2:0,scale=2048:1536:flags=area", p], check=True)
        fr.append(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY).astype(float))
        m = cv2.resize(ms[i].astype(np.uint8), (2048, 1536), interpolation=cv2.INTER_NEAREST)
        mk.append(cv2.dilate(m, np.ones((41, 41), np.uint8)) > 0)
    with np.errstate(all="ignore"):
        pl = np.nanmedian(np.where(np.array(mk), np.nan, np.array(fr)), 0)
    hole = np.isnan(pl); pl = np.nan_to_num(pl, nan=128.0)
    L = (cv2.GaussianBlur(pl, (0, 0), 10) - pl > thr) & ~hole
    L = remove_small_objects(skeletonize(L), max_size=60, connectivity=2)
    lo = remove_small_objects(skeletonize(L.reshape(192, 8, 256, 8).any((1, 3))), max_size=4, connectivity=2)
    np.save(os.path.join(ROOT, "out", "zx", f"fine{n}.npy"), lo)
    S = cv2.GaussianBlur(pl, (0, 0), 3)                           # solid parts: dark areas at full detail, holes kept
    k = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(np.clip(S, 0, 255).astype(np.uint8))
    t, _ = cv2.threshold(k[~hole].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    sd = ((k < t - 8) & ~hole).astype(np.uint8)
    for x0, x1 in strips:                                         # screen-x bands lit differently: their own threshold
        b = k[:, x0 * 8:x1 * 8]; hb = hole[:, x0 * 8:x1 * 8]
        tb = np.percentile(b[~hb], 40)                            # as much brick as the wall left of the arch
        sd[:, x0 * 8:x1 * 8] = (b < tb) & ~hb
    sd = cv2.morphologyEx(sd, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    np.save(os.path.join(ROOT, "out", "zx", f"solid{n}.npy"), sd.reshape(192, 8, 256, 8).mean((1, 3)) > 0.5)
    return lo


def hands_hi(n, frames, box=(0.25, 0.3, 0.85, 1.0), cls=2, name="hands"):
    """Hands traced on the 4K original (out/zx/hi frames from fine_lines): MediaPipe on a crop around the body
    (box as fractions x0, y0, x1, y1), so the hands get far more of its input; body-skin class kept, at 256x192.
    Saved as out/zx/hands{n}.npy (frames x 192 x 256) with the frame numbers; zxconv uses it in place of class 2."""
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=os.path.join(ROOT, "out", "models", "selfie_multiclass.tflite")),
        output_confidence_masks=True))
    out = []
    for i in frames:
        f = cv2.imread(os.path.join(ROOT, "out", "zx", "hi", f"{i}.png"))[..., ::-1]
        H, W = f.shape[:2]; x0, y0, x1, y1 = int(box[0] * W), int(box[1] * H), int(box[2] * W), int(box[3] * H)
        cm = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(f[y0:y1, x0:x1]))).confidence_masks
        c = np.stack([cv2.resize(m.numpy_view().astype(np.float32).squeeze(), (x1 - x0, y1 - y0)) for m in cm])
        full = np.zeros((H, W), bool); full[y0:y1, x0:x1] = (c.argmax(0) != 0) if cls < 0 else (c.argmax(0) == cls)   # cls -1: the whole person
        out.append(full.reshape(192, H // 192, 256, W // 256).mean((1, 3)) > 0.4)
    np.savez(os.path.join(ROOT, "out", "zx", f"{name}{n}.npz"), hands=np.array(out), frames=np.array(list(frames)))
    return np.array(out)


def shadows_hi(n, frames, near=60, ratio=0.92):
    """Cast shadows under a dark prop (the shoe) traced on the 4K original: the frame over the shot's clean plate,
    darker than `ratio` (smoothed), not the near-black shoe itself, within `near` px of the shoe and below its
    middle. Saved at 256x192 (frames x 192 x 256) as out/zx/shadows{n}.npz; zxconv draws them as their own layer
    and takes them out of the figure's matte."""
    ms = np.load(os.path.join(ROOT, "out", "zx", "mattes.npy"))
    F = [cv2.cvtColor(cv2.imread(os.path.join(ROOT, "out", "zx", "hi", f"{i}.png")), cv2.COLOR_BGR2GRAY).astype(np.float32) for i in frames]
    M = [cv2.dilate(cv2.resize(ms[i].astype(np.uint8), (2048, 1536), interpolation=cv2.INTER_NEAREST), np.ones((61, 61), np.uint8)) > 0 for i in frames]
    with np.errstate(all="ignore"):
        P = np.nanmedian(np.where(np.array(M), np.nan, np.array(F)), 0)
    P = np.where(np.isnan(P), np.nanmedian(P), P); Ps = cv2.GaussianBlur(P, (0, 0), 4)
    out = []
    for f in F:
        R = cv2.GaussianBlur(f, (0, 0), 4) / np.maximum(Ps, 1)
        shoe = cv2.morphologyEx((cv2.GaussianBlur(f, (0, 0), 2) < 70).astype(np.uint8), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
        n_, lab, st, _ = cv2.connectedComponentsWithStats(shoe)
        shoe = lab == (1 + st[1:, cv2.CC_STAT_AREA].argmax()) if n_ > 1 else shoe > 0      # the biggest dark blob
        ys = np.flatnonzero(shoe.any(1)); mid = (ys[0] + ys[-1]) // 2 if len(ys) else 0
        zone = cv2.dilate(shoe.astype(np.uint8), np.ones((2 * near + 1,) * 2, np.uint8)) > 0
        zone[:mid] = False
        sh = ((R < ratio) & ~shoe & zone).astype(np.uint8)
        n_, lab, st, _ = cv2.connectedComponentsWithStats(sh)            # upright blobs are the stand's pole, not shadow
        sh = np.isin(lab, [i for i in range(1, n_) if st[i, cv2.CC_STAT_HEIGHT] < 1.2 * st[i, cv2.CC_STAT_WIDTH]])
        out.append(sh.reshape(192, 8, 256, 8).mean((1, 3)) > 0.5)
    np.savez(os.path.join(ROOT, "out", "zx", f"shadows{n}.npz"), shadows=np.array(out), frames=np.array(list(frames)))
    return np.array(out)


def edge_figure_hi(n, frames, dark=70):
    """For close shots where the figure fills one side of the screen (the jacket), traced on the 4K original:
    the figure is everything right of the dark jacket's left edge (per row, median-smoothed, the thin stand
    removed first), and the stand is the darkest thin upright left of it, fitted as a straight line. Saved as
    out/zx/edge{n}.npz: mattes (frames x 384 x 512) to replace rembg's, stand masks at 256x192 (2 px)."""
    from scipy.ndimage import median_filter
    M, S = [], []
    for i in frames:
        f = cv2.imread(os.path.join(ROOT, "out", "zx", "hi", f"{i}.png"))
        g = cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (0, 0), 4).astype(float)
        H, W = g.shape
        lab = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 4), cv2.COLOR_BGR2LAB).astype(float)
        warm = lab[..., 1] > np.median(lab[:, :150, 1]) + 6                  # skin: redder than the lilac wall
        d = cv2.morphologyEx(((g < dark) | warm).astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, 41), np.uint8))
        xs = np.where(d.any(1), d.argmax(1), W).astype(float)
        xs = median_filter(xs, size=121, mode="nearest")
        fig = np.arange(W)[None, :] >= xs[:, None]
        M.append(cv2.resize(fig.astype(np.uint8), (512, 384), interpolation=cv2.INTER_AREA) > 0)
        hp = cv2.GaussianBlur(g, (0, 0), 12) - g                   # thin dark uprights
        pts = []
        for y in range(0, H, 16):
            lim = int(xs[y]) - 30
            if lim < 20: continue
            x = int(hp[y, :lim].argmax())
            if hp[y, x] > 6: pts.append((y, x))
        st = np.zeros((192, 256), bool)
        if len(pts) > 10:
            P = np.array(pts, float); A = np.c_[np.ones(len(P)), P[:, 0]]
            for _ in range(3):                                     # robust line fit x = a + b y
                c = np.linalg.lstsq(A, P[:, 1], rcond=None)[0]; r = np.abs(A @ c - P[:, 1])
                A, P = A[r < max(8, np.median(r) * 3)], P[r < max(8, np.median(r) * 3)]
            yy = np.arange(192); x = (c[0] + c[1] * (yy * 8 + 4)) / 8
            for y, xx in zip(yy, x):
                xi = int(np.floor(xx))
                if 0 <= xi < 255: st[y, xi:xi + 2] = True
        S.append(st)
    np.savez(os.path.join(ROOT, "out", "zx", f"edge{n}.npz"), mattes=np.array(M), stands=np.array(S), frames=np.array(list(frames)))
    return np.array(M), np.array(S)


def mic_track_hi(n, frames, ref, box):
    """A moving microphone traced on the 4K original: its head (box x0, y0, x1, y1 in 2048x1536 frame `ref`) found
    in each frame by template match (search near the last place), the stand straight down from it to the bottom.
    Saved as out/zx/mic{n}.npz: per frame the head box and stand x at 256x192."""
    x0, y0, x1, y1 = box
    G = lambda i: cv2.GaussianBlur(cv2.cvtColor(cv2.imread(os.path.join(ROOT, "out", "zx", "hi", f"{i}.png")), cv2.COLOR_BGR2GRAY), (0, 0), 2)
    T = G(ref)[y0:y1, x0:x1]; w, h = x1 - x0, y1 - y0
    res = {}
    for i in frames:
        r = cv2.matchTemplate(G(i), T, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(r)
        res[i] = (x, y, score)
    heads = np.array([[res[i][0] / 8, res[i][1] / 8, (res[i][0] + w) / 8, (res[i][1] + h) / 8] for i in frames])
    np.savez(os.path.join(ROOT, "out", "zx", f"mic{n}.npz"), frames=np.array(list(frames)), heads=heads,
             scores=np.array([res[i][2] for i in frames]))
    return heads, [res[i][2] for i in frames]


def face_lines_hi(n, frames, thr=6.0, sigma=16, frac=0.3):
    """Face detail traced on the 4K original: pixels darker than their surroundings (Gaussian, `sigma` px at 2048
    wide) by `thr`, brought to 256x192 where at least `frac` of a block is line. Saved as out/zx/face{n}.npz;
    zxconv's mono uses it for the skin's detail lines in place of the 256x192 estimate."""
    out = []
    for i in frames:
        g = cv2.cvtColor(cv2.imread(os.path.join(ROOT, "out", "zx", "hi", f"{i}.png")), cv2.COLOR_BGR2GRAY).astype(np.float32)
        g = cv2.GaussianBlur(g, (0, 0), 2)
        L = (cv2.GaussianBlur(g, (0, 0), sigma) - g) > thr
        out.append(L.reshape(192, 8, 256, 8).mean((1, 3)) >= frac)
    np.savez(os.path.join(ROOT, "out", "zx", f"face{n}.npz"), lines=np.array(out), frames=np.array(list(frames)))
    return np.array(out)


def figure_hi(n, frames, thr=6.0, sigma=8, frac=0.25):
    """All of a small figure's drawing from the 4K original: dark areas (Otsu inside the 4K person mask) and detail
    lines (darker than a `sigma` Gaussian by `thr`), each brought to 256x192. Saved as out/zx/figure{n}.npz;
    zxconv's mono draws exactly these inside the figure in place of its 256x192 estimates."""
    P = np.load(os.path.join(ROOT, "out", "zx", f"person{n}.npz"))
    pm = dict(zip(P["frames"].tolist(), P["hands"]))
    dark, lines = [], []
    for i in frames:
        g = cv2.cvtColor(cv2.imread(os.path.join(ROOT, "out", "zx", "hi", f"{i}.png")), cv2.COLOR_BGR2GRAY)
        m = cv2.resize(pm[i].astype(np.uint8), (2048, 1536), interpolation=cv2.INTER_NEAREST) > 0
        g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
        t, _ = cv2.threshold(g[m].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        d = cv2.medianBlur(((g < t) & m).astype(np.uint8) * 255, 9) > 0
        gf = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 2)
        L = ((cv2.GaussianBlur(gf, (0, 0), sigma) - gf) > thr) & m & ~d
        dark.append(d.reshape(192, 8, 256, 8).mean((1, 3)) > 0.5)
        lines.append(L.reshape(192, 8, 256, 8).mean((1, 3)) >= frac)
    np.savez(os.path.join(ROOT, "out", "zx", f"figure{n}.npz"), dark=np.array(dark), lines=np.array(lines),
             frames=np.array(list(frames)))


def hair_warm_hi(n, frames, thr=None):
    """Blonde hair traced on the 4K original by colour: warmer (LAB b) than the cool backdrop, the threshold halfway
    between the backdrop's and the hair's, kept only where it touches the 4K person mask. Saved as out/zx/hair{n}.npz."""
    P = np.load(os.path.join(ROOT, "out", "zx", f"person{n}.npz")); pm = dict(zip(P["frames"].tolist(), P["hands"]))
    out = []
    for i in frames:
        a = cv2.imread(os.path.join(ROOT, "out", "zx", "hi", f"{i}.png"))
        b = cv2.cvtColor(cv2.GaussianBlur(a, (0, 0), 3), cv2.COLOR_BGR2LAB)[..., 2]
        p = cv2.resize(pm[i].astype(np.uint8), (2048, 1536), interpolation=cv2.INTER_NEAREST) > 0
        t = thr or (np.median(b[~cv2.dilate(p.astype(np.uint8), np.ones((61, 61), np.uint8)).astype(bool)]) + 143) / 2
        w = cv2.morphologyEx((b > t).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        w[int(1536 * 0.7):] = 0                                    # hair is in the top of the frame
        k, lab = cv2.connectedComponents(w)
        keep = np.setdiff1d(np.unique(lab[(lab > 0) & p]), [0])
        out.append(cv2.resize(np.isin(lab, keep).astype(np.uint8), (256, 192), interpolation=cv2.INTER_AREA) > 0)
    np.savez(os.path.join(ROOT, "out", "zx", f"hair{n}.npz"), hands=np.array(out), frames=np.array(list(frames)))
