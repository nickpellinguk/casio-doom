"""Swirling time-tunnel test renderer, crisp black and white.

Looking down an endless tube: each pixel's angle round the centre and its
depth down the tube (depth = K / radius, the classic tunnel mapping) pick a
stripe. Adding depth to the angle twists the stripes into spirals; a bend
moves the vanishing point so the tunnel curves away; the middle, where the
stripes would get too fine, is a solid black hole.
"""
import math
from PIL import Image, ImageDraw

def render(w=95, h=63, arms=6, twist=40.0, k=12.0, hole=6.0, bend=(10, 5), bands=0.0, ss=1, phase=0.0):
    img = Image.new('L', (w, h)); px = img.load()
    cx, cy = w / 2, h / 2
    for i in range(w):
        for j in range(h):
            acc = 0
            for a in range(ss):
                for b in range(ss):
                    x = i + (a + .5) / ss - cx; y = cy - (j + (b + .5) / ss)
                    r = math.hypot(x, y)
                    d = k / max(r, 1e-6) * 10           # depth down the tube
                    # the tunnel bends: deeper rings are centred further off
                    ox, oy = bend[0] * (1 - min(1, r / 40)), bend[1] * (1 - min(1, r / 40))
                    r2 = math.hypot(x - ox, y - oy)
                    if r2 < hole: continue              # black hole
                    d = k * 10 / r2
                    ang = math.degrees(math.atan2(y - oy, x - ox))
                    v = (ang + twist * d) * arms / 360 + phase   # phase: flying forward
                    s = int(math.floor(v)) % 2
                    if bands: s ^= int(math.floor(d / bands)) % 2
                    acc += s
            px[i, j] = int(255 * acc / ss / ss)
    return img

V = {
 '1 six arms, gentle twist': dict(),
 '2 four arms, strong twist': dict(arms=4, twist=90),
 '3 eight arms, bent further': dict(arms=8, twist=50, bend=(18, 8)),
 '4 three arms, no bend': dict(arms=3, twist=70, bend=(0, 0)),
 '5 six arms with rings': dict(arms=6, twist=40, bands=40),
 '6 two arms, big hole': dict(arms=2, twist=120, hole=10),
}

if __name__ == '__main__':
    sheet = Image.new('L', (600, 630), 255); dr = ImageDraw.Draw(sheet)
    for n, (name, o) in enumerate(V.items()):
        im = render(**o).resize((285, 189), Image.NEAREST)
        x, y = (n % 2) * 300 + 7, (n // 2) * 210 + 18
        sheet.paste(im, (x, y)); dr.text((x, y - 14), name, fill=0)
    sheet.save('vortex-variants.png')
    render(570, 378, ss=2, k=72, hole=54, bend=(60, 30)).save('vortex.png')
    # flying down the tunnel: the stripes move one full black-white period, so it loops
    frames = [render(arms=6, twist=40, hole=9, phase=-f / 40 * 2).point(lambda v: 60 if v < 128 else 200)
              .resize((380, 252), Image.NEAREST).convert('P') for f in range(40)]
    frames[0].save('vortex-fly.gif', save_all=True, append_images=frames[1:], duration=100, loop=0)

