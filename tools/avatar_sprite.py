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

HEIGHTS = [10, 16, 24, 34, 46, 58]      # on-screen avatar heights (px)


def render_sprite(h_px):
    w_px = max(6, int(h_px * 0.55))
    # frame the avatar (floor y=0 .. head top) into an h_px-tall sprite
    top = P.AV_HC + 2 * P.AV_RS
    scale = h_px / top
    ink = [[0]*w_px for _ in range(h_px)]
    mask = [[0]*w_px for _ in range(h_px)]
    for j in range(h_px):
        wy = (h_px - 1 - j) / scale                 # world y (0 at floor)
        for i in range(w_px):
            wx = (i - w_px/2) / scale                # world x offset from centre
            hit = False; shade = 0
            # body cylinder cross-section
            if 0 <= wy <= P.AV_HC and abs(wx) <= P.AV_RC:
                hit = True; shade = 0
            # head sphere cross-section (centre at AV_HC + 0.7*AV_RS)
            cy = P.AV_HC + P.AV_RS*0.7
            dx, dy = wx, wy - cy
            if dx*dx + dy*dy <= P.AV_RS*P.AV_RS:
                hit = True
                nz = (P.AV_RS*P.AV_RS - dx*dx - dy*dy) ** .5
                lit = (dx*-.5 + dy*.7 + nz*-.5) / P.AV_RS
                shade = 1 if lit > -0.15 else 0
            if hit:
                mask[j][i] = 1; ink[j][i] = shade
    return ink, mask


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
