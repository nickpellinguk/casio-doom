"""The scene as layers for the native player.

Waves: Wv.PER frames, left half only (48 columns), in the LCD's byte layout; the right half is the
mirror image, and the next PER frames are the same inverted.
Teapot: per shown frame f, two bit planes over the waves, B (force black) and Wt (force white):
    screen = (waves & ~B) | Wt          (1 = light pixel, as in the model images)
The turn's frames repeat, so the unique teapot frames are the rise, one turn, and the sink.
"""
import numpy as np
import scene as S
import waves as Wv

M = S.M
W, H = 96, 64


def wave_img(t):
    return Wv.frame_sym(t % Wv.NF)


def planes(f):
    """B, Wt for shown frame f: exactly where the scene differs from the waves."""
    full, bg = S.frame(f), wave_img(f)
    return (full == 0) & (bg == 1), (full == 1) & (bg == 0)


def unique_frames():
    """Shown frame -> unique teapot frame index, and the list of shown frames that are stored."""
    r, tf, n = M.RISE, M.TURNF, M.loop_frames()
    stored = list(range(r + tf)) + list(range(r + M.TURNS * tf, n))
    idx = {f: (f if f < r + tf else (r + (f - r) % tf if f < r + M.TURNS * tf else f - (M.TURNS - 1) * tf)) for f in range(n)}
    return stored, idx


def check():
    stored, idx = unique_frames(); n = M.loop_frames()
    P = {f: planes(f) for f in stored}
    bad = 0
    for f in range(n):
        B, Wt = P[stored[idx[f]]]
        img = (wave_img(f) & ~B) | Wt
        bad += int((img != S.frame(f)).sum())
    return bad, len(stored)


if __name__ == "__main__":
    bad, ns = check()
    print(f"layers rebuild every shown frame: {bad} pixels differ; {ns} teapot frames stored")
