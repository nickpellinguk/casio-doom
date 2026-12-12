#!/usr/bin/env python3
"""Live-action video to clean 1-bit 95x63 frames with no dithering, plus what it would cost in ROM.

Each frame is pure black and white shapes, like a poster or a rotoscope, so it suits the column
transition codec (examples/video/codec.py) and, later, polygon fill:

  1. crop to 3:2 (centre, or --xoff), area-scale to 95x63, luma
  2. edge-preserving smooth (bilateral) so skin, cloth and noise flatten into regions
  3. threshold = mix of the shot's median and the local mean (--local), plus --bias
  4. temporal hysteresis: a pixel only changes colour if it crosses the threshold by --hyst
     (kills boundary flicker, which is most of the bytes); reset at shot cuts
  5. despeckle: a pixel with at most one 4-neighbour of its own colour takes the other colour
     (repeated --clean times), so no lone pixels or one-pixel spurs survive
  6. optional ink (--ink T): Sobel edges above T drawn black, one pixel, for outlines on flat areas

    python3 examples/rickroll/convert.py VIDEO [--fps 10] [--start S] [--dur D] [--gif out.gif]

Prints frames, shot cuts and the encoded size (lossless and with the codec's 1- and 2-row snap)
scaled to bytes per minute; the ROM has about 26 KB for data.
The frames of a commercial video are not for the public repo: out/ is ignored by git.
"""
import argparse, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, "video"))

W, H = 95, 63


def grey_frames(path, fps, start, dur, xoff=None):
    """Luma at W x H, 0..1. Crop the source to 3:2 first (centred unless xoff, a fraction 0..1)."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "csv=p=0", path],
                           capture_output=True, text=True, check=True).stdout.split(",")
    sw, sh = int(probe[0]), int(probe[1])
    cw, ch = (sw, sw * 2 // 3) if sw * 2 <= sh * 3 else (sh * 3 // 2, sh)
    x0 = (sw - cw) // 2 if xoff is None else int((sw - cw) * xoff)
    vf = f"fps={fps},crop={cw}:{ch}:{x0}:{(sh - ch) // 2},scale={4 * W}:{4 * H}:flags=area,scale={W}:{H}:flags=area"
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start)] + (["-t", str(dur)] if dur else []) + \
          ["-i", path, "-vf", vf, "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(float) / 255


def box(img, r):
    p = np.pad(img, r, mode="edge"); c = p.cumsum(0).cumsum(1); c = np.pad(c, ((1, 0), (1, 0)))
    n = 2 * r + 1
    return (c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]) / (n * n)


def bilateral(img, s_space=1.2, s_range=0.08, r=2):
    p = np.pad(img, r, mode="edge"); acc = np.zeros_like(img); wsum = np.zeros_like(img)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            n = p[r + dy:r + dy + H, r + dx:r + dx + W]
            w = np.exp(-(dx * dx + dy * dy) / (2 * s_space ** 2) - (n - img) ** 2 / (2 * s_range ** 2))
            acc += w * n; wsum += w
    return acc / wsum


def sobel(img):
    p = np.pad(img, 1, mode="edge")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])
    return np.hypot(gx, gy) / 4


def despeckle(b, passes):
    for _ in range(passes):
        p = np.pad(b, 1, mode="edge")
        same = sum((p[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] == b).astype(int)
                   for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)))
        b = np.where(same <= 1, ~b, b)
    return b


def cuts(g, thresh=0.12):
    d = np.abs(np.diff(g, axis=0)).mean(axis=(1, 2))
    return [0] + [i + 1 for i in np.flatnonzero(d > thresh)]


def convert(g, local=0.6, bias=0.0, hyst=0.06, clean=2, ink=None, cut_thresh=0.12):
    """g: (n, H, W) luma -> (n, H, W) bool, True = black."""
    starts = set(cuts(g, cut_thresh)); out = []; prev = None; shot_med = 0.5
    for i, f in enumerate(g):
        s = bilateral(f)
        if i in starts:
            j = min([c for c in starts if c > i] + [len(g)])
            shot_med = np.median(g[i:j]); prev = None
        thr = (1 - local) * shot_med + local * box(s, 6) + bias
        b = s < thr
        if prev is not None:                                    # hysteresis against last output
            b = np.where(np.abs(s - thr) < hyst, prev, b)
        if ink is not None: b |= sobel(s) > ink
        b = despeckle(b, clean)
        out.append(b); prev = b
    return np.array(out), sorted(starts)


def cost(frames, fps):
    """Encoded bytes with examples/video/codec.py at snap 0 (lossless), 1 and 2 rows, per minute."""
    import codec as C
    res = {}
    for tol in (0, 1, 2):
        allsyms, dec, lL, lD = C.encode(frames, tol)
        n = len(C.bitstream(allsyms, lL, lD)) / 8
        res[tol] = (n, n * 60 * fps / len(frames))
    return res


def gif(path, g, b, fps, scale=3):
    from PIL import Image
    ims = []
    for f, x in zip(g, b):
        l = Image.fromarray((f * 255).astype(np.uint8)).resize((W * scale, H * scale), Image.NEAREST)
        r = Image.fromarray(np.where(x, 0, 255).astype(np.uint8)).resize((W * scale, H * scale), Image.NEAREST)
        im = Image.new("L", (2 * W * scale + 4, H * scale), 128); im.paste(l, (0, 0)); im.paste(r, (W * scale + 4, 0))
        ims.append(im)
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--start", type=float, default=0); ap.add_argument("--dur", type=float)
    ap.add_argument("--xoff", type=float); ap.add_argument("--local", type=float, default=0.6)
    ap.add_argument("--bias", type=float, default=0.0); ap.add_argument("--hyst", type=float, default=0.06)
    ap.add_argument("--clean", type=int, default=2); ap.add_argument("--ink", type=float)
    ap.add_argument("--gif"); ap.add_argument("--npz"); ap.add_argument("--nocost", action="store_true")
    a = ap.parse_args()
    g = grey_frames(a.video, a.fps, a.start, a.dur, a.xoff)
    b, starts = convert(g, a.local, a.bias, a.hyst, a.clean, a.ink)
    flips = (b[1:] != b[:-1]).mean() * 100 if len(b) > 1 else 0
    print(f"{len(b)} frames at {a.fps:g} fps ({len(b) / a.fps:.1f} s), {len(starts)} shots, "
          f"{flips:.1f}% pixels change per frame")
    if not a.nocost:
        for tol, (n, pm) in cost(b, a.fps).items():
            print(f"  snap {tol}: {n / 1024:6.1f} KB  = {pm / 1024:6.1f} KB per minute")
    if a.npz: np.savez_compressed(a.npz, frames=b, starts=starts, fps=a.fps)
    if a.gif: gif(a.gif, g, b, a.fps); print("wrote", a.gif)
