"""Mondo Casio: a vector mouth saying "Casio" (Python model).

Plays mouth.npz (from mouth_track.py: 20 outer and 20 inner lip points a frame, tracked from video) once, as
lit lines on black, like a vector display: the outer lip outline and the inner (the opening) as closed polylines.
usage: python3 examples/mondo/mouth.py [out.gif]"""
import os, sys, numpy as np
from PIL import Image, ImageDraw

W, H = 96, 64
HERE = os.path.dirname(os.path.abspath(__file__))
MARGIN = 2                                 # px kept clear round the biggest mouth


def load():
    d = np.load(os.path.join(HERE, "mouth.npz"))
    return d["outer"], d["inner"], float(d["fps"])


def fit(outer):
    """Scale and centre so every frame of the take fits on screen: (span, cx, cy)."""
    x0, y0 = outer.reshape(-1, 2).min(0); x1, y1 = outer.reshape(-1, 2).max(0)
    span = min((W - 1 - 2 * MARGIN) / (x1 - x0), (H - 1 - 2 * MARGIN) / (y1 - y0))
    return span, (W - 1) / 2 - span * (x0 + x1) / 2, (H - 1) / 2 - span * (y0 + y1) / 2


def frame(outer, inner, view):
    """1 = ink (black), lines lit."""
    SPAN, CX, CY = view
    im = Image.new("1", (W, H), 0); dr = ImageDraw.Draw(im)
    for pts in (outer, inner):
        p = [(CX + SPAN * x, CY + SPAN * y) for x, y in pts]
        dr.line(p + p[:1], fill=1)
    return 1 - np.array(im, np.uint8)


def gif(frames, path, fps, k=4):
    ims = [Image.fromarray(np.where(f, 40, 200).astype(np.uint8)).resize((W * k, H * k), Image.NEAREST) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=round(1000 / fps), loop=0)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "mouth.gif")
    o, n, fps = load()
    v = fit(o); fr = [frame(a, b, v) for a, b in zip(o, n)]
    gif(fr, out, fps)
    print(f"wrote {out}: {len(fr)} frames at {fps:.0f} fps")
