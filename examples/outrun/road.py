"""Sunset road background: 4 looping frames, W x 64, rows of 0/1 (1 = black).

A straight road runs to a vanishing point under a striped sunset sun. Everything along the road
(rumble strips, centre dashes, grass bands, palm trees) repeats with period PZ and moves PZ/4 a
frame, so 4 frames loop. Left-right symmetric about the centre.
"""
import numpy as np

HORIZON, FOCAL = 26, 60           # vanishing point row; pixels per unit at depth 1
CAM = 1.1                         # eye height
ROAD = 1.5                        # road half-width
PZ = 4.0                          # period along the road
ZFAR = 60
PALMS = [(2.8, 0.0)]              # (x, z within the period), mirrored to -x
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5)/16


def palm_sprite(n=200):
    """A palm silhouette on an n x n grid, base at the bottom middle; 1 = black."""
    ys, xs = np.mgrid[0:n, 0:n] / n                 # 0..1, y down
    m = np.zeros((n, n), bool)
    # trunk: leans and curves to the right, tapering
    t = np.linspace(0, 1, 400)
    tx, ty = 0.5 + 0.10*t**2, 1 - 0.72*t
    for x0, y0, tt in zip(tx, ty, t):
        r = 0.035 - 0.015*tt
        m |= (xs - x0)**2 + (ys - y0)**2 < r*r
    cx, cy = tx[-1], ty[-1]
    # fronds: drooping arcs out of the crown, thick in the middle
    for ang, ln in [(-170, .42), (-140, .38), (-100, .30), (-60, .32), (-25, .40), (5, .42), (-120, .2), (-75, .22)]:
        a = np.radians(ang)
        s = np.linspace(0, 1, 120)
        fx = cx + np.cos(a)*ln*s
        fy = cy + np.sin(a)*ln*s + 0.35*ln*s**2          # droop
        for x0, y0, ss in zip(fx, fy, s):
            r = 0.045*np.sin(np.pi*min(ss*1.15, 1)) + 0.006
            m |= (xs - x0)**2 + (ys - y0)**2 < r*r
    # leaflet notches along the fronds' lower edges would vanish at this size; leave solid
    return m


PALM = palm_sprite()
PALM_H = 3.2                     # world height of the sprite square


def frame(f, W=96):
    shift = PZ*f/4
    ys, xs = np.mgrid[0:64, 0:W]
    img = np.zeros((64, W), int)
    # sky: white, a sun on the horizon, black with white slits that widen downwards
    sr, scx, scy = 17, W/2, HORIZON + 2
    d = np.hypot(xs + 0.5 - scx, (ys + 0.5 - scy))
    sun = (d < sr) & (ys < HORIZON)
    k = HORIZON - ys                                      # rows above the horizon
    slit = np.zeros_like(sun)
    for top, h in [(3, 2), (7, 2), (11, 1), (15, 1)]:
        slit |= (k > top - h) & (k <= top)
    img[sun & ~slit] = 1
    # far hills: a low silhouette along the horizon
    hill = HORIZON - (2 + 2*np.sin(xs*0.19) + 1.5*np.sin(xs*0.07 + 1)).clip(0, None)
    img[(ys >= hill) & (ys < HORIZON) & ~sun] = 1
    # ground
    v = (ys + 0.5 - HORIZON)/FOCAL
    g = ys >= HORIZON
    z = np.where(g, CAM/np.maximum(v, 1e-9), np.inf)
    x = (xs + 0.5 - W/2)/FOCAL*z
    zz = (z + shift) % PZ
    band = zz < PZ/2                                       # alternating light/dark bands
    bay = BAYER[ys % 4, xs % 4]
    ax = np.abs(x)
    grass = np.where(band, bay < 0.25, bay < 0.0625)
    road = np.ones_like(grass)                            # black asphalt
    road &= ~((ax < 0.07) & (zz < PZ*0.4))               # white centre dashes
    road &= ~((ax > ROAD - 0.2) & (ax < ROAD - 0.08))    # white edge lines
    rumble = (ax >= ROAD) & (ax < ROAD + 0.45)
    gr = np.where(ax < ROAD, road, np.where(rumble, band, grass))
    gr = np.where(z > ZFAR, 1, gr)
    img = np.where(g, gr, img)
    # palms, far to near
    ph = PALM.shape[0]
    items = []
    for px, pz in PALMS:
        for sx in (px, -px):
            for kk in range(-1, int(ZFAR/PZ) + 2):
                cz = pz + kk*PZ - shift
                if cz > 0.5 and cz < ZFAR: items.append((cz, sx))
    for cz, sx in sorted(items, reverse=True):
        s = FOCAL/cz
        size = PALM_H*s
        bx = W/2 + sx*s; by = HORIZON + CAM*s            # base on screen
        x0, y0 = int(np.floor(bx - size/2)), int(np.floor(by - size))
        x1, y1 = int(np.ceil(bx + size/2)), int(np.ceil(by))
        for yy in range(max(y0, 0), min(y1, 64)):
            sy = int((yy + 0.5 - (by - size))/size*ph)
            if not 0 <= sy < ph: continue
            for xx in range(max(x0, 0), min(x1, W)):
                sxi = int((xx + 0.5 - (bx - size/2))/size*ph)
                if sx < 0: sxi = ph - 1 - sxi                # mirror on the left
                if 0 <= sxi < ph and PALM[sy, sxi]: img[yy, xx] = 1
    return img


if __name__ == "__main__":
    import sys
    from PIL import Image
    fr = [frame(f) for f in range(4)]
    out = sys.argv[1] if len(sys.argv) > 1 else "road-model.gif"
    ims = [Image.fromarray(np.where(f, 40, 200).astype(np.uint8)).resize((288, 192), Image.NEAREST) for f in fr]
    ims[0].save(out, save_all=True, append_images=(ims[1:] + ims) * 4, duration=120, loop=0)
    sheet = Image.new("L", (4*292, 192), 128)
    for i, im in enumerate(ims): sheet.paste(im, (i*292, 0))
    sheet.save(out.replace(".gif", ".png"))
