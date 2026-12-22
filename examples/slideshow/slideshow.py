#!/usr/bin/env python3
"""A slideshow of classic image-processing test pictures on the fx-7000G, each converted to 1 bit by
the CLD converter, examples/onebit/cld_reduce.py (95x63: coherent line drawing, coverage, solid dark masses).

Per picture: a name card (1.6 s), a wipe from the card to the picture, 16 columns a frame (1.2 s), the
picture held (4 s). The calculator side is examples/rickroll/player.py: frames as changed 8x8 chunks
against the frame before, identical frames sharing one copy, so a held picture costs 2 bytes a frame.

The pictures are not in the repository (copyright, and third-party copies): Lena is out/lena/lena.png,
the others out/testimg/ (the USC-SIPI set, from public copies) and scikit-image's bundled photos.

    python3 examples/slideshow/slideshow.py           build out/rom-slideshow, check it, record the GIFs
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
sys.path[:0] = [os.path.join(ROOT, "examples", "rickroll"), os.path.join(ROOT, "examples", "minibox"),
                os.path.join(ROOT, "tools")]
import importlib.util
import numpy as np
import cv2
import player as PL
OB = os.path.join(ROOT, "examples", "onebit")
_spec = importlib.util.spec_from_file_location("convert", os.path.join(OB, "convert.py"))
C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)      # not rickroll's convert.py
sys.modules["convert"] = C                                                    # cld_reduce imports it by name
sys.path.insert(0, OB)
import cld_reduce as R
import shell as SH
import drawkernel as D

FPS = 5
CARD, WIPE, HOLD = 8, 6, 20                  # frames each
W, H = 96, 64

T = os.path.join(ROOT, "out", "testimg")
SLIDES = [                                    # (name on the card, source)
    ("LENA", os.path.join(ROOT, "out", "lena", "lena.png")),
    ("MANDRILL", os.path.join(T, "mandril_color.tif")),
    ("PEPPERS", os.path.join(T, "peppers_color.tif")),
    ("CAMERAMAN", os.path.join(T, "cameraman.tif")),
    ("BARBARA", os.path.join(T, "barbara.bmp")),
    ("BOAT", os.path.join(T, "boat.png")),
    ("JET PLANE", os.path.join(T, "jetplane.tif")),
    ("HOUSE", os.path.join(T, "house.tif")),
    ("PIRATE", os.path.join(T, "pirate.tif")),
    ("WOMAN", os.path.join(T, "woman_darkhair.tif")),
    ("SHEPP-LOGAN", "phantom"),
    ("COINS", "coins"),
    ("ASTRONAUT", "astronaut"),
]


def load(src):
    """-> HxWx3 uint8 RGB."""
    if os.path.sep not in src:
        import skimage.data as d
        if src == "phantom": a = (d.shepp_logan_phantom() * 255).astype(np.uint8)
        else: a = getattr(d, src)()
        return np.dstack([a] * 3) if a.ndim == 2 else a[..., :3]
    cv2.setLogLevel(0) if hasattr(cv2, "setLogLevel") else None
    return cv2.cvtColor(cv2.imread(src), cv2.COLOR_BGR2RGB)


TUNE = {   # per-picture converter settings
    "pirate.tif": dict(sc=2.5, shading=False),                                # coarser edges: hair and fabric texture drops out
    "coins": dict(dark=110, tex=1.0, merged=False, shading=False),        # the whole background solid black, coins white
}


def picture(src):
    """The converter's 95x63 picture on the 96x64 screen (the last column and row white)."""
    p = np.zeros((H, W), bool)
    p[:C.H, :C.W] = R.convert(load(src), **{**dict(merged=True, shading=True), **TUNE.get(os.path.basename(str(src)), {})}); return p


def text(img, s, y, k):
    """Black text, k times size, centred, top row y."""
    x = (W - (4 * len(s) - 1) * k) // 2
    for ch in s:
        for cx, col in enumerate(SH.glyph_cols(ch)):
            for r in range(5):
                if col >> r & 1: img[y + k * r:y + k * r + k, x + k * cx:x + k * cx + k] = True
        x += 4 * k


def card(name, i, n):
    img = np.zeros((H, W), bool)
    img[0, :] = img[-1, :] = img[:, 0] = img[:, -1] = True             # a frame round the card
    text(img, name, 22, 2); text(img, f"{i + 1}/{n}", 40, 1)
    return img


def frames():
    out = []
    for i, (name, src) in enumerate(SLIDES):
        c, p = card(name, i, len(SLIDES)), picture(src)
        out += [c] * CARD
        for k in range(1, WIPE + 1):                                    # the picture from the left
            f = c.copy(); x = W * k // WIPE; f[:, :x] = p[:, :x]; out.append(f)
        out += [p] * (HOLD - 1)
    return np.array(out)


def lcd_gif(pix, path, scale=4):
    from PIL import Image
    ims = [Image.fromarray(np.where(p, 40, 200).astype(np.uint8)).resize((W * scale, H * scale), Image.NEAREST) for p in pix]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=1000 // FPS, loop=0, optimize=True)


if __name__ == "__main__":
    pix = frames(); n = len(pix)
    fbs = [PL.pack(p) for p in pix]
    ok = True
    for k in sorted({0, CARD, CARD + 3, CARD + WIPE + 2, n // 2, n - 1, n, n + CARD + 2}):
        labels, dst, cs, ds = PL.build(fbs, (1, 0), stop_after=k, name="rom-slideshow-test")
        shot = os.path.join(ROOT, "out", "slideshow-check.pgm")
        PL.fxbench(f"wait 2500\npress AC\nwait {300 + 60 * (k + 1)}\nscale 1\nshot {shot}\n", labels, dst)
        got = np.array(D.read_pgm(shot), bool); d = int((got != pix[k % n]).sum()); ok &= d == 0
        print(f"after {k + 1} frames: {d} pixels differ", flush=True)
    coarse, fine = PL.timing(fbs, FPS)
    labels, dst, cs, ds = PL.build(fbs, (coarse, fine), name="rom-slideshow")
    print(f"code {cs} bytes, data {ds} bytes ({n} frames at {FPS} fps), {'all checks pass' if ok else 'MISMATCH'}")
    lcd_gif(pix, os.path.join(ROOT, "out", "slideshow.gif"))            # third-party pictures: not committed
    print("wrote out/slideshow.gif")
