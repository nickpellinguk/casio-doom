"""Gears, tweened: continuous view turning from stored ring points (the model for a vector player).

Every corner of a gear lies on a ring: tooth root r1, tooth tip r2 and bore r0, on the front and the
back face, at evenly spaced angles (4 per tooth). For each of 11 key views the screen position of
every ring point is stored (in 1/8 pixels), with a per-point step toward the next key: the view moves
in 8 sub-steps between keys (81 angles), by adding the step to every point.

Turning a gear is free: its corners just read ring points one index further round.

A frame is drawn gear by gear, far to near, with fills made from column toggles (each edge flips the
pixels below it in every column it crosses, then a running XOR down each column fills between):
  B, F     the back and front tooth outlines, filled; Bb, Fb the back and front bores, filled
  black    B and not F (the rim seen past the front face), plus Fb and not Bb (the bore wall)
  lines    the front tooth outline and the front bore
  cover    B or F: what this gear hides of the gears behind it
Which gear is nearer is taken from the nearest key view.
"""
import numpy as np
from math import cos, sin, pi, radians
import model as M

W, H = M.W, M.H
SUB = 8                                   # sub-steps between key views
NK = M.NVIEWS                             # key views, M.YAW0 + M.DYAW * k degrees
FX = 8                                    # fixed point: 1/8 pixel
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


def quant(v):
    q = np.round(v * [QX, QY]).astype(int)
    assert q.min() >= 0 and q[:, 0].max() < 256 and q[:, 1].max() < 256, (q.min(0), q.max(0))
    return q


class Keys:
    """The stored data, per key view and gear: the front tooth-root and tooth-tip rings (4 points a tooth),
    the front bore (1 point a tooth), all as bytes, and the back face as one offset (in 1/8 pixels).
    Far-to-near gear order per key. Between keys, points are tweened from the two keys around."""
    def __init__(self):
        self.keys, self.order = [], []
        for k in range(NK):
            yaw = M.YAW0 + M.DYAW * k
            per, zs = [], []
            for g in range(3):
                r, zc = ring_points(g, yaw); zs.append(zc)
                off = np.round(np.mean([(r[ri, 1] - r[ri, 0]).mean(0) for ri in range(3)], 0) * FX).astype(int)
                per.append({"r1": quant(r[0, 0]), "r2": quant(r[1, 0]), "r0": quant(r[2, 0][::4]), "off": off})
            self.keys.append(per); self.order.append(list(np.argsort(zs)[::-1]))

    def at(self, s):
        """Points in 1/8 pixels at view position s (0 .. SUB * (NK - 1)), as the player tweens them:
        a + (b - a) * j / SUB, truncated, in the stored units."""
        k, j = divmod(s, SUB)
        a = self.keys[k]; b = self.keys[min(k + 1, NK - 1)]
        out = []
        for g in range(3):
            d = {}
            for key in ("r1", "r2", "r0"):
                q = a[g][key] + ((b[g][key] - a[g][key]) * j) // SUB
                d[key] = q * FX // [QX, QY]
            d["off"] = a[g]["off"] + ((b[g]["off"] - a[g]["off"]) * j) // SUB
            out.append(d)
        return out, self.order[min(NK - 1, (s + SUB // 2) // SUB)]

    def nbytes(self):
        n = sum(len(self.keys[0][g][key]) for g in range(3) for key in ("r1", "r2", "r0"))
        return NK * (n * 2 + 3 * 2), n


def profile(ring_r1, ring_r2, shift):
    """The tooth outline polygon: r1 at 4i, r2 at 4i+1, r2 at 4i+2, r1 at 4i+3, read shift places round."""
    n = len(ring_r1); idx = (np.arange(n) - shift) % n
    sel = [ring_r1, ring_r2, ring_r2, ring_r1]
    return np.array([sel[k % 4][idx[k]] for k in range(n)])


def toggles(poly):
    """Even-odd fill of a closed polygon (1/8 px points) by column toggles and a running XOR."""
    t = np.zeros((H + 1, W), np.uint8)
    p = poly / FX; q = np.roll(p, -1, 0)
    for (x0, y0), (x1, y1) in zip(p, q):
        if x0 == x1: continue
        if x0 > x1: x0, y0, x1, y1 = x1, y1, x0, y0
        c0, c1 = int(np.ceil(x0 - 0.5)), int(np.ceil(x1 - 0.5))          # columns whose centre x + .5 is in [x0, x1)
        for c in range(max(0, c0), min(W, c1)):
            y = y0 + (c + 0.5 - x0) * (y1 - y0) / (x1 - x0)
            r = min(H, max(0, int(np.ceil(y - 0.5))))
            t[r, c] ^= 1
    return np.bitwise_xor.accumulate(t, 0)[:H].astype(bool)


def lines(img, poly):
    """Closed polygon outline (1/8 px points), Bresenham, onto img."""
    p = np.floor(poly / FX).astype(int); q = np.roll(p, -1, 0)
    for (x0, y0), (x1, y1) in zip(p, q):
        dx, dy = abs(x1 - x0), -abs(y1 - y0); sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
        err = dx + dy
        while True:
            if 0 <= x0 < W and 0 <= y0 < H: img[y0, x0] = True
            if x0 == x1 and y0 == y1: break
            e2 = 2 * err
            if e2 >= dy: err += dy; x0 += sx
            if e2 <= dx: err += dx; y0 += sy


def frame(keys, s, t):
    """View position s, time t (frames): the gears turn one ring step (a quarter tooth) a frame.
    Each gear, far to near, is painted into the screen: back outline black, front face white,
    front bore black, the see-through (front and back bores) white, then the front outlines."""
    pts, order = keys.at(s)
    img = np.zeros((H, W), bool)
    for g in order:
        r = pts[g]; shift = t * (1 if PLACE[g][1] > 0 else -1)
        F = profile(r["r1"], r["r2"], shift); B = F + r["off"]
        Fb = r["r0"]; Bb = Fb + r["off"]
        img |= toggles(B); img &= ~toggles(F); img |= toggles(Fb); img &= ~toggles(Bb)
        lines(img, F); lines(img, Fb)
    return img


def save_gif(frames, path, ms=100):
    from PIL import Image
    ims = [Image.fromarray(np.where(f, 35, 215).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=ms, loop=0)


if __name__ == "__main__":
    K = Keys()
    mid = SUB * (NK // 2)
    path = [mid] * 10
    path += list(range(mid - 1, -1, -1)) + [0] * 8 + list(range(1, SUB * (NK - 1) + 1)) + [SUB * (NK - 1)] * 8
    path += list(range(SUB * (NK - 1) - 1, mid - 1, -1)) + [mid] * 10
    fr = [frame(K, s, t) for t, s in enumerate(path)]
    save_gif(fr, "gears-tween.gif")
    nb, npts = K.nbytes()
    exact = [M.frame(v, 0) for v in range(NK)]
    diffs = [int((frame(K, SUB * v, 0) != exact[v]).sum()) for v in range(NK)]
    print(f"{len(fr)} frames; {npts} points a view, {nb} bytes stored; pixels unlike the pre-rendered key views: {diffs}")
