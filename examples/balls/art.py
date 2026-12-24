"""Bauble Blast's backdrops: one-pixel line drawings, one per round in turn (a Christmas tree, a giant Santa, a sack
of presents). Rows 8-59 only: band 0 is the counters' and the floor starts at row 60.

    python3 examples/balls/art.py out.png      a sheet of the three
"""
import sys
import numpy as np
from PIL import Image, ImageDraw

W, H = 96, 64


def canvas():
    im = Image.new("1", (W, H), 0)
    return im, ImageDraw.Draw(im)


def tree():
    im, d = canvas()
    cx = 48
    d.polygon([(cx, 9), (cx + 2, 13), (cx + 6, 13), (cx + 3, 16), (cx + 4, 20), (cx, 17), (cx - 4, 20), (cx - 3, 16),
               (cx - 6, 13), (cx - 2, 13)], outline=1)                                   # the star
    tiers = [(18, 30, 12), (26, 40, 20), (34, 51, 28)]                                   # (top, bottom, half width)
    left, right = [], []
    for k, (t, b, hw) in enumerate(tiers):
        tw = 2 if k == 0 else hw - 8
        left += [(cx - tw, t), (cx - hw, b)]; right += [(cx + tw, t), (cx + hw, b)]
    pts = [(cx, 17)] + right + [(cx + 6, 51), (cx + 6, 59), (cx - 6, 59), (cx - 6, 51)] + left[::-1]
    d.line(pts + [(cx, 17)], fill=1)
    for k, (t, b, hw) in enumerate(tiers):                                               # tier edges and garlands
        d.line([(cx - hw, b), (cx - 6 if k == 2 else cx - hw + 8, b)], fill=1)
        d.line([(cx + hw, b), (cx + 6 if k == 2 else cx + hw - 8, b)], fill=1)
        d.arc([cx - hw + 3, b - 12, cx + hw - 3, b - 3], 20, 160, fill=1)
    for x, y in ((cx - 7, 29), (cx + 9, 36), (cx - 14, 44), (cx + 3, 46), (cx + 18, 49), (cx - 2, 24)):
        d.ellipse([x - 2, y - 2, x + 2, y + 2], outline=1)
    for x in (cx - 12, cx + 12):                                                         # the pot's lines
        pass
    d.line([(cx - 9, 59), (cx + 9, 59)], fill=1)
    return np.array(im, bool)


def santa():
    im, d = canvas()
    cx = 48
    d.line([(cx - 16, 24), (cx - 4, 10), (cx + 10, 8), (cx + 22, 16)], fill=1)          # the hat, flopping right
    d.line([(cx + 16, 24), (cx + 12, 14), (cx + 22, 16)], fill=1)
    d.ellipse([cx + 21, 14, cx + 27, 20], outline=1)                                      # its bobble
    d.rounded_rectangle([cx - 19, 23, cx + 19, 29], 3, outline=1)                         # the brim
    d.arc([cx - 15, 22, cx + 15, 52], 0, 180, fill=1)                                    # the face's sides
    d.line([(cx - 15, 37), (cx - 15, 30)], fill=1); d.line([(cx + 15, 37), (cx + 15, 30)], fill=1)
    for ex in (cx - 6, cx + 6):                                                          # eyes and brows
        d.arc([ex - 3, 32, ex + 3, 37], 200, 340, fill=1)
        d.point((ex, 36), fill=1)
    d.ellipse([cx - 3, 37, cx + 3, 42], outline=1)                                       # nose
    d.arc([cx - 13, 38, cx - 1, 46], 200, 360, fill=1); d.arc([cx + 1, 38, cx + 13, 46], 180, 340, fill=1)  # tache
    d.arc([cx - 4, 44, cx + 4, 49], 20, 160, fill=1)                                     # smile
    xs = list(range(cx - 18, cx + 19, 6))                                                # the beard: scallops
    for k, x in enumerate(xs[:-1]):
        y = 50 + (3 - abs(k - 2.5)) * 2
        d.arc([x, int(y) - 3, x + 6, int(y) + 3], 0, 180, fill=1)
    d.line([(cx - 18, 30), (cx - 18, 50)], fill=1); d.line([(cx + 18, 30), (cx + 18, 50)], fill=1)
    return np.array(im, bool)


def sack():
    im, d = canvas()
    cx = 46
    d.line([(cx - 8, 26), (cx - 18, 34), (cx - 22, 46), (cx - 18, 56), (cx - 8, 59), (cx + 10, 59), (cx + 20, 56),
            (cx + 24, 46), (cx + 20, 34), (cx + 10, 26)], fill=1)                       # the bulging sack
    d.line([(cx - 6, 25), (cx + 8, 25)], fill=1)
    d.line([(cx - 6, 25), (cx - 4, 22)], fill=1); d.line([(cx + 8, 25), (cx + 6, 22)], fill=1)   # the tie
    d.line([(cx - 4, 22), (cx - 12, 18), (cx - 8, 22)], fill=1); d.line([(cx + 6, 22), (cx + 14, 18), (cx + 10, 22)], fill=1)
    d.rectangle([cx - 13, 11, cx - 3, 21], outline=1); d.line([(cx - 8, 11), (cx - 8, 21)], fill=1)     # presents
    d.line([(cx - 11, 8), (cx - 8, 11), (cx - 5, 8)], fill=1)
    d.rectangle([cx + 2, 14, cx + 12, 21], outline=1); d.line([(cx + 2, 17), (cx + 12, 17)], fill=1)
    d.line([(cx + 7, 11), (cx + 7, 14)], fill=1); d.ellipse([cx + 5, 9, cx + 9, 12], outline=1)
    d.line([(cx - 2, 18), (cx, 9), (cx + 2, 18)], fill=1)                                # a candy cane's crook
    d.arc([cx, 6, cx + 4, 12], 180, 360, fill=1)
    d.line([(cx - 14, 38), (cx - 10, 52)], fill=1); d.line([(cx + 16, 40), (cx + 14, 52)], fill=1)   # folds
    d.rectangle([cx + 2, 44, cx + 10, 52], outline=1)                                    # a patch, stitched
    for k in range(3): d.point((cx + 4 + 2 * k, 46), fill=1); d.point((cx + 4 + 2 * k, 50), fill=1)
    d.line([(cx + 30, 59), (cx + 30, 51), (cx + 38, 51), (cx + 38, 59)], fill=1)         # a present beside it
    d.line([(cx + 34, 51), (cx + 34, 59)], fill=1); d.line([(cx + 32, 49), (cx + 34, 51), (cx + 36, 49)], fill=1)
    return np.array(im, bool)


ARTS = [tree(), santa(), sack()]
for a in ARTS:
    a[:8] = False; a[60:] = False

if __name__ == "__main__":
    sheet = np.hstack([np.pad(a, 2, constant_values=False) for a in ARTS])
    Image.fromarray(np.where(sheet, 30, 220).astype(np.uint8)).resize((sheet.shape[1] * 4, sheet.shape[0] * 4), Image.NEAREST).save(sys.argv[1])
