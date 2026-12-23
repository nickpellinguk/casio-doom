"""Mondo Casio: a vector mouth saying "Casio" (Python model).

Plays mouth.npz (from mouth_track.py: the outlines of the lips, the opening and the teeth, traced from video, in
screen px) once, as lit lines on black like a vector display.
usage: python3 examples/mondo/mouth.py [out.gif]"""
import os, sys, numpy as np
from PIL import Image, ImageDraw

W, H = 96, 64
HERE = os.path.dirname(os.path.abspath(__file__))


def load():
    """[frame][outline] -> points (n x 2, screen px); fps."""
    d = np.load(os.path.join(HERE, "mouth.npz"))
    ol = np.split(d["pts"], np.cumsum(d["plen"])[:-1])
    k = np.concatenate([[0], np.cumsum(d["pcount"])])
    return [ol[k[i]:k[i + 1]] for i in range(len(d["pcount"]))], float(d["fps"])


def frame(outlines):
    """1 = ink (black), lines lit."""
    im = Image.new("1", (W, H), 0); dr = ImageDraw.Draw(im)
    for pts in outlines:
        p = [tuple(q) for q in pts]
        dr.line(p + p[:1], fill=1)
    return 1 - np.array(im, np.uint8)


def gif(frames, path, fps, k=4):
    ims = [Image.fromarray(np.where(f, 40, 200).astype(np.uint8)).resize((W * k, H * k), Image.NEAREST) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=round(1000 / fps), loop=0)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "mouth.gif")
    ol, fps = load()
    fr = [frame(f) for f in ol]
    gif(fr, out, fps)
    print(f"wrote {out}: {len(fr)} frames at {fps:.0f} fps")
