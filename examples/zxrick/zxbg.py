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
