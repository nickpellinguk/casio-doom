"""How good can a 1-bit picture be if it is made from a 95x63 4-bit grey image (what the generator would produce)?
For each slideshow picture: the 4-bit grey, three local 1-bit conversions of it (each only needs a few rows of grey,
so each could run on the calculator from a rolling buffer), and the full-resolution converter's output for reference.
  tone   - 16 grey levels to five fills (0-2 black, 3-4 white knight's pattern on black, 5-6 50% checker,
           7-9 black knight's pattern on white, 10-15 white)
  edges  - tone, plus black where a screen-scale difference of Gaussians says "dark side of an edge"
  masses - edges, but flat dark areas solid and lines drawn white inside them (the converter's rules, at 95x63)
Contrast before quantising: env CONTRAST = none, stretch (default), equalise or clahe (see grey4).
Writes out/grey96-compare.png (third-party pictures, so not committed).
usage: python3 examples/diffuse/grey96_compare.py"""
import os, sys, numpy as np, cv2
from PIL import Image, ImageDraw
HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "slideshow"))
sys.argv = sys.argv[:1]
import slideshow as S
R = S.R
W, H = 95, 63
Y, X = np.mgrid[:H, :W]
KNIGHT = (X + 2 * Y) % 5 == 0
CHECK = (X + Y) % 2 == 0


CONTRAST = os.environ.get("CONTRAST", "stretch")


def grey4(rgb, contrast=None):
    """The converter's grey (|rgb|, linear light), cropped and averaged to 95x63, then contrast-adjusted and quantised
    to 16 levels 0..15. contrast: "none"; "stretch" (2nd-98th percentile to the full range); "equalise" (each level
    holds about the same number of pixels); "clahe" (equalised locally, in 4x3 tiles, with the gain limited)."""
    contrast = contrast or CONTRAST
    c = R.C.crop_aspect(rgb).astype(np.float32) / 255
    g = np.asarray(R.G.norm(R.G.mag_lin(c)), np.float32) * 255
    s = cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)
    if contrast == "stretch":
        lo, hi = np.percentile(s, (2, 98)); s = (s - lo) / max(hi - lo, 1) * 255
    elif contrast == "equalise":
        s = (np.argsort(np.argsort(s.ravel())).reshape(s.shape) + 0.5) / s.size * 255
    elif contrast == "clahe":
        s = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 3)).apply(np.clip(s, 0, 255).astype(np.uint8)).astype(np.float32)
        lo, hi = np.percentile(s, (2, 98)); s = (s - lo) / max(hi - lo, 1) * 255
    return np.clip(np.round(s / 255 * 15), 0, 15).astype(np.uint8)


def tone(q):
    """True = black. Level bands: 0-2 black, 3-4 white knight on black, 5-6 checker, 7-9 black knight on white, 10+ white."""
    return np.select([q <= 2, q <= 4, q <= 6, q <= 9], [True, ~KNIGHT, CHECK, KNIGHT], False)


def dog(q, s1=0.7, s2=1.6):
    g = q.astype(np.float32)
    return cv2.GaussianBlur(g, (0, 0), s1) - cv2.GaussianBlur(g, (0, 0), s2)


def edges(q, k=0.45):
    """Black on the dark side of an edge: the fine blur is clearly darker than the coarse one."""
    return tone(q) | (dog(q) < -k)


def masses(q, k=0.45, dark=3, smooth=1.2):
    """Flat dark areas are solid black and their inner edges white; elsewhere as `edges`."""
    d = dog(q); line = d < -k
    flat = np.abs(d) < smooth
    mass = cv2.morphologyEx(((q <= dark) & flat).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(bool)
    mass = cv2.dilate(mass.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & (q <= dark + 2)
    inside = cv2.erode(mass.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    white = inside & (d > k)                          # lighter detail inside a dark mass
    return ((tone(q) | line | mass) & ~white)


if __name__ == "__main__":
    K, GAP = 3, 6
    cols = [("4-bit grey", None), ("tone", tone), ("edges", edges), ("masses", masses), ("converter (reference)", None)]
    cw, ch = W * K + GAP, H * K + 18
    sheet = Image.new("L", (110 + len(cols) * cw, 20 + len(S.SLIDES) * ch), 230); d = ImageDraw.Draw(sheet)
    for j, (n, _) in enumerate(cols): d.text((110 + j * cw, 4), n, fill=0)
    for i, (name, src) in enumerate(S.SLIDES):
        rgb = S.load(src); q = grey4(rgb); y = 20 + i * ch
        d.text((4, y + ch // 2 - 6), name.title(), fill=0)
        tiles = [q.astype(np.float32) * 17] + [np.where(f(q), 0, 255) for _, f in cols[1:4]] + [np.where(R.convert(rgb), 0, 255)]
        for j, t in enumerate(tiles):
            sheet.paste(Image.fromarray(np.asarray(t, np.uint8)).resize((W * K, H * K), Image.NEAREST), (110 + j * cw, y))
    out = os.path.join(S.ROOT, "out", "grey96-compare.png"); sheet.save(out); print("wrote", out, sheet.size)
