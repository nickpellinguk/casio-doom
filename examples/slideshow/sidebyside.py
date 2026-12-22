"""Side-by-side GIF: each original at twice the calculator's resolution (190x126) beside its 1-bit 95x63
conversion (shown 2x, pixel for pixel), one picture per slide. Writes out/slideshow-sidebyside.gif, which holds
the third-party pictures, so it stays uncommitted."""
import os, sys
import numpy as np, cv2
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(__file__))
import slideshow as S

SCALE, GAP, PAD, HEAD = 2, 12, 12, 18
HOLD_MS = 2500


def slide(name, src):
    rgb = S.load(src)
    w, h = S.C.W * SCALE, S.C.H * SCALE
    orig = cv2.resize(S.R.C.crop_aspect(rgb), (w, h), interpolation=cv2.INTER_AREA)
    bits = S.picture(src)[:S.C.H, :S.C.W]
    lcd = np.where(bits, 40, 200).astype(np.uint8).repeat(SCALE, 0).repeat(SCALE, 1)
    im = Image.new("RGB", (PAD * 2 + w * 2 + GAP, PAD + HEAD + h + PAD), (235, 235, 235))
    im.paste(Image.fromarray(orig), (PAD, PAD + HEAD))
    im.paste(Image.fromarray(np.dstack([lcd] * 3)), (PAD + w + GAP, PAD + HEAD))
    d = ImageDraw.Draw(im)
    d.text((PAD, PAD), name.title(), fill=(0, 0, 0))
    d.text((PAD + w + GAP, PAD), "95x63 1-bit", fill=(0, 0, 0))
    return im


if __name__ == "__main__":
    ims = [slide(n, s) for n, s in S.SLIDES]
    path = os.path.join(S.ROOT, "out", "slideshow-sidebyside.gif")
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=HOLD_MS, loop=0, optimize=True)
    print("wrote", path, ims[0].size, len(ims), "slides")
