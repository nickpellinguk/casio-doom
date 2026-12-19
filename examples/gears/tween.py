"""Gears, tweened: continuous view turning from stored ring points (the model for a vector player).

Every corner of a gear lies on a ring: tooth root r1, tooth tip r2 and bore r0, on the front and the
back face, at evenly spaced angles (4 per tooth). For each of 11 key views the screen position of
front ring point is stored as bytes (x in 1/2 pixels, y in 1/4 pixels); the back face is the front
moved by one offset per gear. The view moves in 8 sub-steps between keys (81 angles): each point is
a + (b - a) * j / 8 from the keys either side, rounded down (a table lookup on the player).

Turning a gear is free: its corners just read ring points one index further round.

A frame is painted gear by gear, far to near, with fills made from column toggles (each edge flips
the pixels below it in every column it crosses, then a running XOR down each column fills between):
the back outline filled black, the front outline filled white, the front bore black, the back bore
white (the see-through), then the front tooth outline and bore as lines. Which gear is nearer comes
from the nearest key view. All of it is integer arithmetic that the native player repeats exactly.
"""
import numpy as np
from math import cos, sin, pi, radians
import model as M

W, H = M.W, M.H
SUB = 8                                   # sub-steps between key views
NK = M.NVIEWS                             # key views, M.YAW0 + M.DYAW * k degrees
SPECS = [(1.0, 4.0, 1.0, 20, 0.7), (0.5, 2.0, 2.0, 10, 0.7), (1.3, 2.0, 0.5, 10, 0.7)]
PLACE = [((-3.0, -2.0), 1, 0.0), ((3.1, -2.0), -2, -9.0), ((-3.1, 4.2), -2, -25.0)]
RINGS = [(ri, side) for ri in range(3) for side in (0, 1)]   # (radius index, 0 front / 1 back)


def project(p, yaw):
    """3D world points (N x 3) to screen pixels (N x 2), as the model camera does."""
    V = M.rot(2, 0) @ M.rot(1, yaw) @ M.rot(0, 20)
    q = (V @ p.T).T; q[:, 2] -= 40
    w = W * M.SS; h = H * M.SS
    sx = (q[:, 0] / -q[:, 2]) * M.ZOOM * w / 2 + w / 2 + M.DX * M.SS
    sy = -(q[:, 1] / -q[:, 2]) * M.ZOOM * w / 2 + h / 2 + M.DY * M.SS
    return np.stack([sx, sy], 1) / M.SS, -q[:, 2]


def ring_points(g, yaw):
    """For gear g: points[ring][k] (screen pixels) at angle offset + k * da, and the gear's centre depth."""
    inner, outer, width, teeth, depth = SPECS[g]
    (gx, gy), mul, off = PLACE[g]
    radii = (outer - depth / 2, outer + depth / 2, inner)
    n = teeth * 4; da = 2 * pi / n
    out = {}
    for ri, side in RINGS:
        z = width / 2 if side == 0 else -width / 2
        a = radians(off) + da * np.arange(n)
        p = np.stack([gx + radii[ri] * np.cos(a), gy + radii[ri] * np.sin(a), np.full(n, z)], 1)
        out[ri, side] = project(p, yaw)[0]
    zc = project(np.array([[gx, gy, 0.0]]), yaw)[1][0]
    return out, zc


QX, QY = 2, 4                             # stored coordinates: x in 1/2 pixels, y in 1/4 pixels (a byte each)
TW = 44                                   # the fill buffer: columns (the widest outline, 42, fits)


def quant(v):
    q = np.round(v * [QX, QY]).astype(int)
    assert q.min() >= 0 and q[:, 0].max() < 256 and q[:, 1].max() < 256, (q.min(0), q.max(0))
    return q


class Keys:
    """The stored data, per key view and gear: the front tooth-root and tooth-tip rings (4 points a
    tooth) and the front bore (1 point a tooth), as bytes; the back face's offset (signed bytes, in the
    same units); and per key the gears' far-to-near order."""
    def __init__(self):
        self.keys, self.order = [], []
        for k in range(NK):
            yaw = M.YAW0 + M.DYAW * k
            per, zs = [], []
            for g in range(3):
                r, zc = ring_points(g, yaw); zs.append(zc)
                off = np.round(np.mean([(r[ri, 1] - r[ri, 0]).mean(0) for ri in range(3)], 0) * [QX, QY]).astype(int)
                q1, q2, q0 = quant(r[0, 0]), quant(r[1, 0]), quant(r[2, 0][::4])
                per.append({"x1": q1[:, 0], "y1": q1[:, 1], "x2": q2[:, 0], "y2": q2[:, 1],
                            "x0": q0[:, 0], "y0": q0[:, 1], "off": off})
            self.keys.append(per); self.order.append([int(g) for g in np.argsort(zs)[::-1]])

    def at(self, s):
        """The working points at view position s (0 .. SUB * (NK - 1)), as the player tweens them."""
        k, j = divmod(s, SUB)
        if k == NK - 1: k, j = k - 1, SUB         # the last key: j = SUB gives b exactly
        A, Bk = self.keys[k], self.keys[k + 1]
        out = []
        for g in range(3):
            d = {key: [tween_byte(int(u), int(v), j) for u, v in zip(A[g][key], Bk[g][key])]
                 for key in ("x1", "y1", "x2", "y2", "x0", "y0")}
            d["off"] = tuple(tween_byte(int(A[g]["off"][i]) & 255, int(Bk[g]["off"][i]) & 255, j, True) for i in (0, 1))
            out.append(d)
        return out, self.order[min(NK - 1, (s + SUB // 2) // SUB)]

    def nbytes(self):
        n = sum(len(self.keys[0][g][key]) for g in range(3) for key in ("x1", "x2", "x0"))
        return NK * (n * 2 + 3 * 2 + 3), n


def tj(d, j):
    """The tween table: (d * j) / SUB, rounded down, for a signed byte d."""
    d = d - 256 if d > 127 else d
    return (d * j) // SUB


def tween_byte(a, b, j, signed=False):
    if signed:
        a = a - 256 if a > 127 else a
        v = a + tj((b - a) & 255, j); assert -128 <= v < 128, v
    else:
        v = a + tj((b - a) & 255, j); assert 0 <= v < 256, v
    return v


def polygon(r, shift, off=(0, 0)):
    """The tooth outline as (x, y) unit points: r1 at 4i, r2 at 4i+1, 4i+2, r1 at 4i+3, read shift places round."""
    n = len(r["x1"]); out = []
    for k in range(n):
        i = (k - shift) % n
        x, y = (r["x1"][i], r["y1"][i]) if k % 4 in (0, 3) else (r["x2"][i], r["y2"][i])
        out.append((x + off[0], y + off[1]))
    return out


def fill(img, poly, mode):
    """Column-toggle fill (x in 1/2 px, y in 1/4 px): an edge toggles, in each column whose centre
    (2c + 1 half-units) is in [x0, x1), the first row whose centre (4r + 2) is at or below its y there;
    a running XOR down each column fills. mode "or" inks the filled pixels, "clear" whitens them."""
    xs = [p[0] for p in poly]
    assert max(xs) // 2 - min(xs) // 2 <= TW
    t = np.zeros((H + 1, W), np.uint8)
    for (xa, ya), (xb, yb) in zip(poly, poly[1:] + poly[:1]):
        if xa == xb: continue
        if xa > xb: xa, ya, xb, yb = xb, yb, xa, ya
        dx, dy = xb - xa, yb - ya
        assert dx <= 127 and abs(dy) <= 63, (dx, dy)
        for c in range(xa // 2, xb // 2):
            y = ya + ((2 * c + 1 - xa) * dy) // dx
            t[min(H, max(0, (y + 1) >> 2)), c] ^= 1
    f = np.bitwise_xor.accumulate(t, 0)[:H].astype(bool)
    if mode == "or": img |= f
    else: img &= ~f


def lines(img, poly):
    """The closed outline in pixels (x >> 1, y >> 2), Bresenham, both ends plotted."""
    p = [(x >> 1, y >> 2) for x, y in poly]
    for (x0, y0), (x1, y1) in zip(p, p[1:] + p[:1]):
        dx, dy = abs(x1 - x0), -abs(y1 - y0); sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
        assert dx <= 40 and -dy <= 40
        err = dx + dy
        while True:
            img[y0, x0] = True
            if x0 == x1 and y0 == y1: break
            e2 = 2 * err
            if e2 >= dy: err += dy; x0 += sx
            if e2 <= dx: err += dx; y0 += sy


def shifts(t):
    """Each gear's ring shift at time t: the big gear one step a frame, the small ones one of theirs the other way."""
    return [t % 80, (-t) % 40, (-t) % 40]


def frame(keys, s, t):
    """View position s, time t (frames)."""
    pts, order = keys.at(s)
    img = np.zeros((H, W), bool)
    for g in order:
        r = pts[g]; sh = shifts(t)[g]
        F = polygon(r, sh); B = polygon(r, sh, r["off"])
        Fb = list(zip(r["x0"], r["y0"])); Bb = [(x + r["off"][0], y + r["off"][1]) for x, y in Fb]
        fill(img, B, "or"); fill(img, F, "clear"); fill(img, Fb, "or"); fill(img, Bb, "clear")
        lines(img, F); lines(img, Fb)
    return img


def save_gif(frames, path, ms=100):
    from PIL import Image
    ims = [Image.fromarray(np.where(f, 35, 215).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=ms, loop=0)


def demo_path():
    mid = SUB * (NK // 2); end = SUB * (NK - 1)
    return [mid] * 10 + list(range(mid - 1, -1, -1)) + [0] * 8 + list(range(1, end + 1)) + [end] * 8 + \
        list(range(end - 1, mid - 1, -1)) + [mid] * 10


if __name__ == "__main__":
    K = Keys()
    fr = [frame(K, s, t) for t, s in enumerate(demo_path())]
    save_gif(fr, "gears-tween.gif")
    nb, npts = K.nbytes()
    exact = [M.frame(v, 0) for v in range(NK)]
    diffs = [int((frame(K, SUB * v, 0) != exact[v]).sum()) for v in range(NK)]
    print(f"{len(fr)} frames; {npts} points a view, {nb} bytes stored; pixels unlike the pre-rendered key views: {diffs}")
