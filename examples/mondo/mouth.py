"""Mondo Casio: a vector mouth saying "Casio" (Python model).

Plays mouth.npz (from mouth_track.py: 20 outer and 20 inner lip points a frame, tracked from video) once, as
lit lines on black, like a vector display: the outer lip outline and the inner (the opening) as closed polylines,
and the teeth.

The tracking jitters, so every point is smoothed over time (a Gaussian of SMOOTH frames). The teeth aren't
tracked; they follow the lips, the way they're drawn in cartoons: the upper row hangs UPPER below the upper inner
lip, the lower row stands LOWER above the lower one, and where the gap is smaller the two rows meet (the teeth
together on "-si-"). A tooth is a line from the lip to the tooth edge, at fixed spacings either side of the
mouth's middle, so they don't slide. When the mouth purses (the inner width falls from PURSE[1] to PURSE[0] of the
widest mouth, for "-o") the teeth go back behind the lips.
usage: python3 examples/mondo/mouth.py [out.gif]"""
import os, sys, numpy as np
from PIL import Image, ImageDraw

W, H = 96, 64
HERE = os.path.dirname(os.path.abspath(__file__))
MARGIN = 2                                 # px kept clear round the biggest mouth
SMOOTH = 1.2                               # frames
UPPER, LOWER = 0.11, 0.09                  # teeth depth, in widest-mouth widths
UGAP, LGAP = 0.085, 0.07                   # tooth widths
PURSE = (0.70, 0.76)


def load():
    d = np.load(os.path.join(HERE, "mouth.npz"))
    return smooth(d["outer"]), smooth(d["inner"]), float(d["fps"])


def smooth(a, s=SMOOTH):
    k = np.exp(-0.5 * (np.arange(-3, 4) / s) ** 2); k /= k.sum()
    p = np.concatenate([a[:1].repeat(3, 0), a, a[-1:].repeat(3, 0)])
    return sum(w * p[i:i + len(a)] for i, w in enumerate(k))


def teeth(inner):
    """Line segments (in mouth units) for the teeth: edges and the lines between teeth."""
    up = inner[0:11]; lo = np.vstack([inner[10:20], inner[:1]])
    x0, x1 = inner[0, 0], inner[10, 0]; mx = (x0 + x1) / 2
    f = np.clip(((x1 - x0) - PURSE[0]) / (PURSE[1] - PURSE[0]), 0, 1)
    if f == 0: return []
    yu = lambda x: np.interp(x, *up[np.argsort(up[:, 0])].T); yl = lambda x: np.interp(x, *lo[np.argsort(lo[:, 0])].T)
    du, dl = UPPER * f, LOWER * f
    def edges(x):
        a, b = yu(x), yl(x); gap = max(b - a, 0)
        if gap >= du + dl: return a, a + du, b - dl, b
        m = a + gap * du / (du + dl); return a, m, m, b
    segs = []
    xs = np.linspace(x0, x1, 25)[1:-1]
    E = np.array([edges(x) for x in xs])
    for k, (top, bot) in ((1, (0, 1)), (2, (2, 3))):                  # the tooth edges, where teeth show
        show = np.abs(E[:, bot] - E[:, top]) > 0.01
        for i in range(len(xs) - 1):
            if show[i] and show[i + 1]: segs.append(((xs[i], E[i, k]), (xs[i + 1], E[i + 1, k])))
    for gap, (top, bot) in ((UGAP, (0, 1)), (LGAP, (2, 3))):           # the lines between teeth
        for j in range(-6, 7):
            x = mx + j * gap
            if not x0 < x < x1: continue
            e = edges(x)
            if e[bot] - e[top] > 0.01: segs.append(((x, e[top]), (x, e[bot])))
    return segs


def fit(outer):
    """Scale and centre so every frame of the take fits on screen: (span, cx, cy)."""
    x0, y0 = outer.reshape(-1, 2).min(0); x1, y1 = outer.reshape(-1, 2).max(0)
    span = min((W - 1 - 2 * MARGIN) / (x1 - x0), (H - 1 - 2 * MARGIN) / (y1 - y0))
    return span, (W - 1) / 2 - span * (x0 + x1) / 2, (H - 1) / 2 - span * (y0 + y1) / 2


def frame(outer, inner, view):
    """1 = ink (black), lines lit."""
    SPAN, CX, CY = view
    im = Image.new("1", (W, H), 0); dr = ImageDraw.Draw(im)
    S = lambda x, y: (CX + SPAN * x, CY + SPAN * y)
    for pts in (outer, inner):
        p = [S(x, y) for x, y in pts]
        dr.line(p + p[:1], fill=1)
    for a, b in teeth(inner): dr.line([S(*a), S(*b)], fill=1)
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
