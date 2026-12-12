#!/usr/bin/env python3
"""Split a stretch of video into layers, shot by shot, as the first step to a vector version.

    python3 examples/rickroll/layers.py CLIP.mp4 [--fps 12.5] [--out out/layers]

  shots       cuts from the mean frame difference (plus colour-histogram change)
  matte       the people, from rembg's U2-Net human segmentation, per frame
  camera      per shot: the median global shift between frames (phase correlation on the
              background); a shot is "static" if the camera moves < 1 screen pixel in total
  plate       per static shot: the median of the frames where no one is (the clean background);
              moving shots get no plate (their background must be drawn per frame)
  tones       inside the matte, per shot: luma split into 3 tones (dark / mid / light) by k-means

Writes OUT/layers.npz (frames, shot ids, mattes, tone maps at 96x64; plates at 4x) and
OUT/shots.png, one row per shot: source | matte | plate | tones (black / 50% / white).
"""
import argparse, os, subprocess
import numpy as np, cv2

W, H = 96, 64                     # screen
SW, SH = 4 * W, 4 * H             # working size


def load(path, fps):
    vf = f"fps={fps},crop=iw:iw*2/3:0:(ih-iw*2/3)/2,scale={SW}:{SH}:flags=area"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, SH, SW, 3)


SPLITS = [109]


def cuts(fr, t=0.35):
    hs = []
    for f in fr:
        h = cv2.calcHist([cv2.cvtColor(f, cv2.COLOR_RGB2HSV)], [0, 1], None, [16, 8], [0, 180, 0, 256])
        hs.append(cv2.normalize(h, None).ravel())
    d = [0] + [cv2.compareHist(hs[i - 1], hs[i], cv2.HISTCMP_BHATTACHARYYA) for i in range(1, len(fr))]
    cut = np.array(d) > t
    for k in SPLITS:                                  # cuts the histogram test misses (same set, new framing)
        if k < len(cut): cut[k] = True
    return np.cumsum(cut)


def mattes(fr):
    from rembg import new_session, remove
    from PIL import Image
    s = new_session("u2net_human_seg")
    out = []
    for i, f in enumerate(fr):
        m = remove(Image.fromarray(f), session=s, only_mask=True)
        out.append(np.asarray(m) > 127)
        if i % 50 == 0: print(f"  matte {i}/{len(fr)}", flush=True)
    return np.array(out)


def camera(fr, ms):
    """Per frame: global shift from the frame before, from phase correlation outside the matte."""
    sh = [(0.0, 0.0)]
    win = cv2.createHanningWindow((SW, SH), cv2.CV_32F)
    for i in range(1, len(fr)):
        a = cv2.cvtColor(fr[i - 1], cv2.COLOR_RGB2GRAY).astype(np.float32)
        b = cv2.cvtColor(fr[i], cv2.COLOR_RGB2GRAY).astype(np.float32)
        keep = ~(cv2.dilate(ms[i - 1].astype(np.uint8), np.ones((15, 15))) | cv2.dilate(ms[i].astype(np.uint8), np.ones((15, 15)))).astype(bool)
        m = a[keep].mean() if keep.any() else 0
        (dx, dy), _ = cv2.phaseCorrelate(np.where(keep, a, m) * win, np.where(keep, b, m) * win)
        sh.append((dx, dy))
    return np.array(sh)


def plate(fr, ms):
    big = np.array([cv2.dilate(m.astype(np.uint8), np.ones((21, 21))).astype(bool) for m in ms])
    x = np.where(big[..., None], np.nan, fr.astype(float))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); p = np.nanmedian(x, axis=0)
    hole = np.isnan(p[..., 0])
    if hole.any():
        p = np.nan_to_num(p).astype(np.uint8)
        p = cv2.inpaint(p, hole.astype(np.uint8), 5, cv2.INPAINT_TELEA)
    return p.astype(np.uint8), hole.mean()


def tones(fr, ms):
    """Inside the matte: 3 luma tones from k-means over the whole shot (0 dark, 1 mid, 2 light; -1 = no one)."""
    lum = np.array([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in fr]).astype(np.float32)
    v = lum[ms].reshape(-1, 1)
    out = np.full(lum.shape, -1, np.int8)
    if len(v) < 10: return out
    _, lab, c = cv2.kmeans(v, 3, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    order = np.argsort(c.ravel()); rank = np.empty(3, int); rank[order] = range(3)
    out[ms] = rank[lab.ravel()]
    return out


def small(a, interp=cv2.INTER_AREA):
    return cv2.resize(a.astype(np.float32), (W, H), interpolation=interp)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("clip"); ap.add_argument("--fps", type=float, default=12.5)
    ap.add_argument("--out", default="out/layers")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    fr = load(a.clip, a.fps); print(f"{len(fr)} frames at {a.fps:g} fps")
    shot = cuts(fr); ns = shot.max() + 1; print(f"{ns} shots")
    mp = os.path.join(a.out, "mattes.npy")
    if os.path.exists(mp) and np.load(mp).shape[0] == len(fr): ms = np.load(mp)
    else: ms = mattes(fr); np.save(mp, ms)
    cam = camera(fr, ms)
    rows = []; plates = {}; tone = np.full(ms.shape, -1, np.int8); static = []
    from PIL import Image
    BAY = np.tile(np.array([[0, 2], [3, 1]]), (H // 2, W // 2))
    for s in range(ns):
        idx = np.flatnonzero(shot == s)
        travel = np.abs(cam[idx[1:]].sum(0)).max() / 4 if len(idx) > 1 else 0   # screen pixels
        st = travel < 1; static.append(st)
        p, hole = plate(fr[idx], ms[idx]) if st else (None, 1)
        if st: plates[s] = p
        tone[idx] = tones(fr[idx], ms[idx])
        k = idx[len(idx) // 2]
        cover = ms[k].mean() * 100
        print(f"shot {s:2d}: frames {idx[0]:3d}-{idx[-1]:3d} ({len(idx) / a.fps:4.1f} s)  camera travel {travel:5.1f} px  "
              f"{'static' if st else 'MOVING'}  person {cover:4.1f}% of screen" + (f"  plate hidden {hole * 100:.0f}%" if st else ""))
        t = small(tone[k] + 1, cv2.INTER_NEAREST).round().astype(int) - 1      # tones at screen size
        img = np.where(t == 0, 0, np.where(t == 1, np.where(BAY < 2, 0, 255), 255))
        img = np.where(t < 0, 160, img).astype(np.uint8)
        tiles = [fr[k], np.repeat((ms[k] * 255).astype(np.uint8)[..., None], 3, 2),
                 p if st else np.full_like(fr[k], 80),
                 np.repeat(cv2.resize(img, (SW, SH), interpolation=cv2.INTER_NEAREST)[..., None], 3, 2)]
        rows.append(np.hstack([cv2.resize(x, (192, 128), interpolation=cv2.INTER_AREA) for x in tiles]))
    Image.fromarray(np.vstack(rows)).save(os.path.join(a.out, "shots.png"))
    np.savez_compressed(os.path.join(a.out, "layers.npz"), shot=shot, static=np.array(static), camera=cam,
                        matte=np.array([small(m) for m in ms]), tone=tone[:, ::4, ::4],
                        **{f"plate{s}": p for s, p in plates.items()})
    print("wrote", os.path.join(a.out, "shots.png"))
