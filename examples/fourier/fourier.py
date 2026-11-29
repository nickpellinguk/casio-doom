"""Fourier-series outline test: a figure in a long coat, as a few sine waves.

The figure's outline is a closed curve z(s) = x + iy. Resampled to N evenly
spaced points, its discrete Fourier transform gives one complex coefficient
per frequency; keeping only the lowest few (+k and -k for k = 0..K) and
summing them back is the compressed outline:

    z(s) = sum c_k e^(i k s),   s = 0 .. 2 pi

Each kept frequency is a circle turning k times round, so K = 10 means 21
circles, or 42 real numbers, for the whole figure.
"""
import cmath, math
from PIL import Image, ImageDraw

# the outline, screen units (x across, y up), clockwise from the top of the
# head: head, right shoulder and arm, the coat flaring out as if caught by
# the wind, the hem, two legs, the other side, back up to the head
OUTLINE = [(48, 61), (51, 60.5), (53, 59), (53.8, 56), (53.5, 52.5), (52.3, 49.5), (50.5, 47.8),
           (51, 46.5), (54, 45.5), (58, 44.5), (61, 42.5), (62, 39), (62.5, 33), (63, 27),
           (63.5, 22), (65, 17), (68, 12), (72, 8.5), (63, 9.5), (56, 10.5), (55, 6), (54.5, 1),
           (51, 1), (50.5, 8), (48, 10.5), (45.5, 8), (45, 1), (41.5, 1), (41, 6), (40, 10.5),
           (33, 9.5), (25, 8.5), (29, 12), (32, 17), (33.5, 22), (34, 27), (34.5, 33), (35, 39),
           (36, 42.5), (39, 44.5), (43, 45.5), (46, 46.5), (45.5, 47.8), (43.7, 49.5),
           (42.5, 52.5), (42.2, 56), (43, 59), (45, 60.5)]
def outline(): return OUTLINE

def resample(pts, n):
    segs = [(complex(*pts[i]), complex(*pts[(i + 1) % len(pts)])) for i in range(len(pts))]
    lens = [abs(b - a) for a, b in segs]; total = sum(lens)
    out, k, acc = [], 0, 0
    for i in range(n):
        s = total * i / n
        while acc + lens[k] < s: acc += lens[k]; k += 1
        a, b = segs[k]; out.append(a + (b - a) * ((s - acc) / lens[k]))
    return out

def coeffs(z, K):
    n = len(z)
    return {k: sum(z[j] * cmath.exp(-2j * math.pi * k * j / n) for j in range(n)) / n
            for k in range(-K, K + 1)}

def curve(c, steps=96):
    return [sum(ck * cmath.exp(2j * math.pi * k * t / steps) for k, ck in c.items()) for t in range(steps + 1)]

GLASSES = [((43.5, 55.5), (47.5, 55.5)), ((48.5, 55.5), (52.5, 55.5)), ((44, 54.5), (47, 54.5)),
           ((49, 54.5), (52, 54.5))]

def render(K, w=95, h=63, scale=1, fill=False):
    img = Image.new('L', (w * scale, h * scale), 255); dr = ImageDraw.Draw(img)
    P = lambda z: ((z.real - .5) * scale, (63.5 - z.imag) * scale)
    pts = [P(z) for z in curve(coeffs(resample(outline(), 256), K))]
    if fill: dr.polygon(pts, fill=0)
    else: dr.line(pts, fill=0, width=max(1, scale // 2))
    for a, b in GLASSES:
        dr.line([P(complex(*a)), P(complex(*b))], fill=255 if fill else 0, width=max(1, scale // 2))
    return img

if __name__ == '__main__':
    sheet = Image.new('L', (600, 630), 255); d = ImageDraw.Draw(sheet)
    for n, (K, fill) in enumerate(((4, False), (8, False), (12, False), (16, False), (12, True), (40, True))):
        im = render(K, fill=fill).resize((285, 189), Image.NEAREST)
        x, y = (n % 2) * 300 + 7, (n // 2) * 210 + 18
        sheet.paste(im, (x, y)); d.text((x, y - 14), f'K = {K} ({2 * K + 1} circles){" filled" if fill else ""}', fill=0)
    sheet.save('fourier-variants.png')
    render(12, scale=6).save('fourier.png')
    src = Image.new('L', (95, 63), 255); ImageDraw.Draw(src).polygon([(x - .5, 63.5 - y) for x, y in outline()], outline=0)
    src.resize((380, 252), Image.NEAREST).save('fourier-source.png')
