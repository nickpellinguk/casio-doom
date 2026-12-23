"""Mondo Casio finale: the cube trail running forwards, MONDO MONDO CASIO CASIO pumping over it (Python model).

The trail steps a frame nearer every 2 frames (half rate, as the calculator draws it: a spacing every 8), while the opening's words pump on the
beat on top, XORed in. The trail leaves out its wall rows, and is cleared from a band across the middle that
widens step by step until only the words are left; over a cube a letter shows white, over the background black.
usage: python3 examples/mondo/finale.py [out.gif]"""
import os, sys
import beat as B, trail as TR

HERE = os.path.dirname(os.path.abspath(__file__))
BARS = 4
QUARTERS = [TR.quarter(p, sides=False) for p in range(4)]        # no wall rows: the words have the middle
FRAMES = B.BEAT * 4 * BARS


M0, FADE = 12, 46                           # rows cleared each side of the middle at first; steps to clear all


def mask(i):
    """Rows cleared above (and below) the middle at half-rate step i: M0, widening to the whole screen."""
    return min(32, M0 + (32 - M0) * i // FADE)


def frame(t):
    t -= t % 2                                                      # half rate: a trail step every 2 frames
    img = TR.full(QUARTERS[(t // 2) % 4]).copy()
    m = mask(t // 2)
    img[32 - m:32 + m] = 0                                          # the trail fades out from the middle
    return img ^ B.frame(t % (B.BEAT * 4))


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "finale.gif")
    B.gif([frame(t) for t in range(FRAMES)], out)
    print(f"wrote {out}: {FRAMES} frames at {B.FPS:g} fps, {B.BPM} bpm")
