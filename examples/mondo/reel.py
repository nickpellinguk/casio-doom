"""Mondo Casio: the sub-demos threaded into one reel, at 130 bpm throughout (Python models).

Title (MONDO over CASIO, still), robot hand, MONDO MONDO CASIO CASIO, turning squares, nested squares, pumping tunnel, triangular tunnel. Each part lasts a whole number of bars and starts on a bar, with its own frame count from 0, so the
beat runs on unbroken from one part to the next.
usage: python3 examples/mondo/reel.py [out.gif]"""
import os, sys, numpy as np
import beat as B, hand, squares, rings, tunnel, cube, trail, finale

HERE = os.path.dirname(os.path.abspath(__file__))
BAR = B.BEAT * 4


def title(t):
    """MONDO over CASIO, still, each 75% of the screen's width."""
    img = np.zeros((B.H, B.W), np.uint8)
    for text, dy in (("MONDO", -13), ("CASIO", 13)):
        xs = [x for p in B.word(text) for x, _ in p]
        im = B.render(B.records(B.W * 0.75 / (max(xs) - min(xs)), text))
        img |= np.roll(im, dy, axis=0)
    return img


PARTS = [("mondo casio", B.frame, 2),
         ("squares", squares.frame, 4), ("rings", rings.frame, rings.BARS), ("tunnel", tunnel.frame, 9),
         ("cube", cube.frame, cube.BARS),
         ("trail", trail.frame, trail.BARS),
         ("finale", finale.frame, finale.BARS)]   # (name, frame, bars)


def frames():
    for name, f, bars in PARTS:
        for t in range(bars * BAR): yield f(t)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "reel.gif")
    fr = list(frames())
    B.gif(fr, out)
    print(f"wrote {out}: {len(fr)} frames, {len(fr) / B.FPS:.1f} s at {B.BPM} bpm")
