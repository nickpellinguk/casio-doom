"""The cockpit overlay: 3 poses (wheel turned left, centre, right), drawn 100 columns wide so it
can sway +-2 columns. Values: -1 transparent, 0 white, 1 black.

Roof and A-pillars frame the windscreen; a dashboard with a round gauge and a little screen; the
steering wheel (its top half), held at ten-to-two by blocky, segmented cyber-hands.
"""
import math
import numpy as np

W, H, PAD = 100, 64, 2
POSES = (-22, 0, 22)                      # wheel turn, degrees


def poly(img, pts, val):
    pts = np.array(pts, float)
    for y in range(H):
        yc = y + 0.5; xs = []
        for i in range(len(pts)):
            (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % len(pts)]
            if (y0 <= yc) != (y1 <= yc): xs.append(x0 + (yc - y0)*(x1 - x0)/(y1 - y0))
        xs.sort()
        for a, b in zip(xs[::2], xs[1::2]):
            l, r = max(0, int(math.ceil(a - 0.5))), min(W - 1, int(math.ceil(b - 0.5)) - 1)
            if r >= l: img[y, l:r + 1] = val


def outline(img):
    """Give every drawn black region a 1-pixel white edge where it meets the transparent window."""
    m = img == 1; t = img < 0
    e = np.zeros_like(m)
    e[1:] |= t[:-1]; e[:-1] |= t[1:]; e[:, 1:] |= t[:, :-1]; e[:, :-1] |= t[:, 1:]
    img[m & e] = 0


def layer(pose):
    img = np.full((H, W), -1, int)
    cx = W/2
    # roof and A-pillars
    img[0:3] = 1
    poly(img, [(0, 0), (16, 0), (4, 46), (0, 46)], 1)
    poly(img, [(W, 0), (W - 16, 0), (W - 4, 46), (W, 46)], 1)
    # dashboard: a gentle hump
    xs = np.arange(W)
    top = (43 + 5*((xs - cx)/cx)**2).astype(int)
    for x in xs: img[top[x]:, x] = 1
    outline(img)
    # gauge (left) and screen (right)
    gy, gx, gr = 53, 50, 6
    for a in np.linspace(0, 2*math.pi, 60):
        img[int(round(gy + gr*math.sin(a))), int(round(gx + gr*math.cos(a)))] = 0
    for k in range(5):
        a = math.radians(200 + 35*k); img[int(round(gy + (gr - 2)*math.sin(a))), int(round(gx + (gr - 2)*math.cos(a)))] = 0
    for t in np.linspace(0, 1, 8):
        a = math.radians(-35); img[int(round(gy - 0.5 + t*4.5*math.sin(a))), int(round(gx + t*4.5*math.cos(a)))] = 0
    img[46:54, 80:96] = 1; img[46, 80:96] = 0; img[53, 80:96] = 0; img[46:54, 80] = 0; img[46:54, 95] = 0
    for k, row in enumerate(("111 101 111 111", "100 111 101 101")):          # a tiny readout
        pass
    img[49, 83:93:2] = 0; img[51, 83:90:2] = 0
    # the wheel: the top half of an ellipse ring, turned by the pose
    wy, rx, ry, th = 69, 36, 22, 3.6
    ys, xs2 = np.mgrid[0:H, 0:W]
    d = ((xs2 + 0.5 - cx)/rx)**2 + ((ys + 0.5 - wy)/ry)**2
    ring = (d < 1) & (d > (1 - th/ry)**2)
    img[ring] = 1
    edge = ((d < 1) & (d > (1 - 0.9/ry)**2)) | ((d > (1 - th/ry)**2) & (d < (1 - (th - 0.9)/ry)**2))
    img[edge] = 0
    # a marker at the wheel's top, and the hands at ten to two, turned with the wheel
    a0 = math.radians(pose)
    def on_ring(a): return cx + rx*math.sin(a), wy - ry*math.cos(a)
    mx, my = on_ring(a0)
    img[max(0, int(my) - 1):int(my) + 3, int(mx) - 1:int(mx) + 2] = 0
    for side in (-1, 1):
        hx, hy = on_ring(a0 + side*math.radians(62))
        ang = a0 + side*math.radians(62)
        # the hand: a fist of 4 finger plates across the rim, a wrist plate below, rotated with the rim
        ca, sa = math.cos(ang), math.sin(ang)
        def P(u, v): return (hx + 1.5*(u*ca - v*sa), hy + 1.5*(u*sa + v*ca))     # u along the rim, v outward
        poly(img, [P(-6, -4), P(6, -4), P(7, 6), P(-7, 6)], 1)          # black edges
        poly(img, [P(-5, 5), P(5, 5), P(4, 14), P(-4, 14)], 1)
        poly(img, [P(-5, -3), P(5, -3), P(6, 5), P(-6, 5)], 0)          # the fist: white plates
        poly(img, [P(-4, 5.6), P(4, 5.6), P(3, 13), P(-3, 13)], 0)      # the wrist, toward the driver
        for k in range(3):                                                # plate seams: white lines
            u = -2.5 + 2.5*k
            for t in np.linspace(-3, 4.5, 12):
                x, y = P(u, t)
                if 0 <= int(y) < H and 0 <= int(x) < W: img[int(y), int(x)] = 1
        for t in np.linspace(-4, 4, 12):                                  # the cuff seam
            x, y = P(t, 9)
            if 0 <= int(y) < H and 0 <= int(x) < W: img[int(y), int(x)] = 1
    return img


LAYERS = [layer(p) for p in POSES]


def view(pose, sway):
    """The 96-column overlay for pose index 0..2, swayed -PAD..PAD columns."""
    return LAYERS[pose][:, PAD - sway:PAD - sway + 96]


if __name__ == "__main__":
    import sys
    from PIL import Image
    import city as C
    bg = C.frame(0)
    ims = []
    for p in range(3):
        o = view(p, 0)
        ims.append(np.where(o >= 0, o, bg))
    sh = np.concatenate([np.pad(i, ((0, 0), (0, 4)), constant_values=1) for i in ims], 1)
    Image.fromarray(np.where(sh, 40, 200).astype(np.uint8)).resize((sh.shape[1]*3, 192), Image.NEAREST).save(sys.argv[1])
