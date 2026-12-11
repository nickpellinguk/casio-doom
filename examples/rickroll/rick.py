#!/usr/bin/env python3
"""A short looping clip as five-level, 2x2-dithered 96x64 frames, and what it costs to store.

    python3 examples/rickroll/rick.py CLIP [--fps 10] [--y0 40] [--x0 0 --cw W] [--white 70] [--gamma 1]
                                          [--sheet out.png] [--gif out.gif] [--npz out.npz]

The clip is cropped to 3:2 (full width, from row --y0 of the source), area-scaled to 48x32 cells and
stretched between the 1st percentile and the --white percentile (everything brighter is white, so a
bright background costs nothing). Cells hold their level unless the grey moves clearly past the step
(--hyst), and the loop is closed: the hysteresis runs twice round, so the last frame leads into the first.

Costs: raw (768 bytes a frame) and an XOR delta against the previous frame stored as (skip, count,
literal bytes) runs over the band-major LCD bytes, round the loop.
The source clip and these frames are not for the public repo: write them under out/.
"""
import argparse, subprocess
import numpy as np

CW, CH = 48, 32
BAYER = np.array([[0, 2], [3, 1]])


def grey(path, fps, y0, x0=0, cw=None):
    w, h = map(int, subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                    "stream=width,height", "-of", "csv=p=0", path],
                                   capture_output=True, text=True, check=True).stdout.split(","))
    cw = cw or w; ch = cw * 2 // 3
    vf = f"fps={fps},crop={cw}:{ch}:{x0}:{y0},scale={CW * 8}:{CH * 8}:flags=area,scale={CW}:{CH}:flags=area"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", vf, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, CH, CW).astype(float) / 255


def levels(g, white=70, gamma=1.0, hyst=0.25):
    lo, hi = np.percentile(g, 1), np.percentile(g, white)
    v = np.clip((g - lo) / (hi - lo), 0, 1) ** gamma * 4
    prev = None
    for _ in range(2):                                   # twice round, so the loop closes
        out = []
        for f in v:
            L = np.clip(np.round(f), 0, 4)
            if prev is not None: L = np.where(np.abs(f - prev) < 0.5 + hyst, prev, L)
            out.append(L); prev = L
    return np.array(out, int)


def dither(L):
    up = np.repeat(np.repeat(L, 2, axis=-2), 2, axis=-1)
    return np.tile(BAYER, (CH, CW)) >= up                # True = black


def lcd_bytes(p):
    """96x64 pixels (True = black) -> 768 LCD bytes, band-major: band b, column x; bit 7 is the top row."""
    out = np.zeros((8, 96), np.uint8)
    for b in range(8):
        for r in range(8): out[b] |= (p[8 * b + r].astype(np.uint8) << (7 - r))
    return out.ravel()


def delta_runs(prev, cur):
    """(skip, count, literals) runs for cur XOR prev; skip and count are one byte each (<= 255)."""
    d = prev ^ cur; i = 0; out = bytearray()
    while i < len(d):
        s = 0
        while i < len(d) and d[i] == 0 and s < 255: s += 1; i += 1
        if i >= len(d): out += bytes([s, 0]); break
        j = i
        while j < len(d) and j - i < 255 and (d[j] != 0 or (j + 1 < len(d) and d[j + 1] != 0 and j + 2 < len(d) and d[j + 2] != 0)): j += 1
        out += bytes([s, j - i]) + bytes(d[i:j]); i = j
    return bytes(out)


def sheet(path, g, pix, picks, scale=3):
    from PIL import Image
    tiles = []
    for n in picks:
        a = Image.fromarray((g[n] * 255).astype(np.uint8)).resize((96 * scale, 64 * scale), Image.BOX)
        b = Image.fromarray(np.where(pix[n], 0, 255).astype(np.uint8)).resize((96 * scale, 64 * scale), Image.NEAREST)
        t = Image.new("L", (192 * scale + 4, 64 * scale), 128); t.paste(a, (0, 0)); t.paste(b, (96 * scale + 4, 0)); tiles.append(t)
    w, h = tiles[0].size; s = Image.new("L", (w, len(tiles) * (h + 4)), 128)
    for i, t in enumerate(tiles): s.paste(t, (0, i * (h + 4)))
    s.save(path)


def gif(path, pix, fps, scale=3):
    from PIL import Image
    ims = [Image.fromarray(np.where(p, 0, 255).astype(np.uint8)).resize((96 * scale, 64 * scale), Image.NEAREST) for p in pix]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(round(1000 / fps)), loop=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("clip"); ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--x0", type=int, default=0); ap.add_argument("--cw", type=int, help="crop width (default all)")
    ap.add_argument("--y0", type=int, default=40); ap.add_argument("--white", type=float, default=70)
    ap.add_argument("--gamma", type=float, default=1.0); ap.add_argument("--hyst", type=float, default=0.25)
    ap.add_argument("--sheet"); ap.add_argument("--gif"); ap.add_argument("--npz")
    a = ap.parse_args()
    g = grey(a.clip, a.fps, a.y0, a.x0, a.cw); L = levels(g, a.white, a.gamma, a.hyst); pix = dither(L)
    fb = [lcd_bytes(p) for p in pix]
    runs = [delta_runs(fb[i - 1], fb[i]) for i in range(len(fb))]  # fb[-1] -> fb[0] closes the loop
    tot = sum(map(len, runs))
    print(f"{len(fb)} frames at {a.fps:g} fps: raw {768 * len(fb)} bytes, "
          f"delta runs {tot} bytes (+768 first frame), mean {tot / len(fb):.0f} a frame, max {max(map(len, runs))}")
    if a.sheet: sheet(a.sheet, g, pix, [0, len(g) // 3, 2 * len(g) // 3])
    if a.gif: gif(a.gif, pix, a.fps)
    if a.npz: np.savez_compressed(a.npz, frames=np.array(fb), fps=a.fps)
