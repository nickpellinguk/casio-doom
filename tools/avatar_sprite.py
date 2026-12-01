#!/usr/bin/env python3
"""Prescaled avatar sprites for the native engine's self-view.

The avatar (original sphere-on-cylinder figure) is ray-traced once in Python at
several on-screen heights, and stored as 1-bit ink + 1-bit mask bitmaps. At
runtime the engine picks the scale nearest the avatar's distance (one reciprocal
LUT) and blits that sprite into the portal view, masked so the room shows
around it. No per-pixel geometry at runtime -- the look of a shaded sphere at
the cost of a sprite blit.
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import portal_poc as P
from PIL import Image

# One sprite per integer pixel height across the whole reachable range
# (14..31 px, tools/avatar_bounds.py): the figurine scales one pixel at a time
# as you move, with no popping between sizes. ROM is cheap, so go dense.
HEIGHTS = list(range(14, 32))


def render_sprite(h_px):
    """Render the lathe figurine (surface of revolution) at h_px tall, shaded,
    with a 1-px black outline. Returns (ink, mask)."""
    scale = h_px / P.AV_TOP
    w_px = max(6, int(2 * P.AV_RMAX * scale) + 3)
    ink = [[0]*w_px for _ in range(h_px)]
    mask = [[0]*w_px for _ in range(h_px)]
    for j in range(h_px):
        wy = (h_px - 1 - j) / scale                  # world height (0 at floor)
        pr = P.profile_r(wy)
        if pr <= 0:
            continue
        for i in range(w_px):
            wx = (i - w_px/2) / scale
            if abs(wx) <= pr:
                mask[j][i] = 1
                nx = wx / pr                          # -1 (left) .. +1 (right)
                nz = (1 - nx*nx) ** .5                # toward viewer
                lit = nx*-0.55 + nz*0.80              # key light front-left
                ink[j][i] = 1 if lit > 0.52 else 0
    # black outline: any masked pixel touching a non-masked pixel (or the edge)
    out = [row[:] for row in ink]
    for j in range(h_px):
        for i in range(w_px):
            if not mask[j][i]:
                continue
            edge = False
            for dj, di in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nj, ni = j+dj, i+di
                if not (0 <= nj < h_px and 0 <= ni < w_px and mask[nj][ni]):
                    edge = True; break
            if edge:
                out[j][i] = 0
    return out, mask


def pack_cols(bitmap, w, h):
    """Pack a bitmap into column-major nibbles (4 vertical px each), like the LCD."""
    nrows = (h + 3)//4
    out = bytearray(w * nrows)
    for x in range(w):
        for r in range(nrows):
            v = 0
            for b in range(4):
                y = r*4 + b
                if y < h and bitmap[y][x]:
                    v |= (8 >> b)
            out[x*nrows + r] = v
    return bytes(out)


if __name__ == "__main__":
    total = 0
    strip = Image.new('L', (sum(int(h*0.55)+2 for h in HEIGHTS)+4, max(HEIGHTS)), 200)
    xo = 2
    for h in HEIGHTS:
        ink, mask = render_sprite(h)
        w = len(ink[0])
        ib = pack_cols(ink, w, h); mb = pack_cols(mask, w, h)
        total += len(ib) + len(mb)
        # preview into the strip
        for j in range(h):
            for i in range(w):
                if mask[j][i]:
                    strip.putpixel((xo+i, j), 255 if ink[j][i] else 0)
        xo += w + 2
        print(f"  height {h:2d}px: {w}x{h}, ink {len(ib)}B + mask {len(mb)}B")
    print(f"\n{len(HEIGHTS)} scales, total {total} bytes of sprite data")
    # cost: pick scale (1 recip LUT ~40cyc) + blit ~w*nrows masked nibbles (~12cyc each)
    w = int(max(HEIGHTS)*0.55); nrows = (max(HEIGHTS)+3)//4
    blit = w*nrows*12 + 40
    print(f"worst-case blit (biggest sprite): ~{blit} cyc  (<1% of a 4-fps frame budget)")
    strip.resize((strip.width*3, strip.height*3), Image.NEAREST).save('out/avatar_sprites.png')
    print("preview -> out/avatar_sprites.png")
