"""Bowl: a skateboard bowl cut in half, for the fx-7000G's 96 x 64 screen.

The back half of a rounded-rectangle bowl, checkerboarded, seen from three-quarters above; the front half
is cut away along x, so the bowl's profile shows as a solid black slab across the foreground. The skater
rides that profile like a halfpipe: left/right pump, up/down nothing yet.

    python3 examples/bowl/model.py      # writes bowl.gif
"""
import math, os
import numpy as np

W, H = 96, 64
HERE = os.path.dirname(os.path.abspath(__file__))
ELEV, DIST, FOC = 26.0, 16.0, 108.0
LOOK = np.array([0.0, 2.0, -2.2])
FLATX, FLATZ = 2.0, 1.5        # half-size of the flat bottom
RAD, LIP = 3.0, 3.0            # transition radius; deck height (vertical at the lip)
DECK = 0.8                     # deck width either side of the cut slab
BASE = -0.7                    # bottom of the cut slab
SQ = 1.25                      # checker square size


def prof(d):
    """Height of the surface d out from the flat bottom (d <= 0 flat, d >= RAD deck)."""
    d = np.clip(d, 0, RAD)
    return RAD - np.sqrt(RAD * RAD - d * d)


def dist(x, z):
    dx = np.maximum(np.abs(x) - FLATX, 0); dz = np.maximum(np.abs(z) - FLATZ, 0)
    return np.hypot(dx, dz), dx, dz


def height(x, z):
    d, _, _ = dist(x, z)
    return np.where(d >= RAD, LIP, prof(d))


def cam():
    e = math.radians(ELEV)
    fwd = -np.array([0, math.sin(e), math.cos(e)])
    right = np.array([1.0, 0, 0]); up = np.cross(right, fwd)
    return LOOK - fwd * DIST, right, up, fwd


def project(p):
    pos, right, up, fwd = cam()
    v = np.asarray(p) - pos
    return W / 2 + FOC * v.dot(right) / v.dot(fwd), H / 2 - FOC * v.dot(up) / v.dot(fwd)


def render_bg():
    """0/1 background, 1 = light."""
    pos, right, up, fwd = cam()
    jj, ii = np.mgrid[0:H, 0:W] + 0.5
    d = fwd * FOC + right * (ii - W / 2)[..., None] - up * (jj - H / 2)[..., None]
    d /= np.linalg.norm(d, axis=2, keepdims=True)
    img = np.ones((H, W), np.uint8)
    kind = np.zeros((H, W), int)                      # 0 sky/deck, 1 bowl, 2 slab
    hitp = np.zeros((H, W, 3))
    done = np.zeros((H, W), bool)
    tz = -pos[2] / d[..., 2]                          # where each ray crosses the cut plane z = 0
    cp = pos + d * tz[..., None]
    slab = (cp[..., 1] < height(cp[..., 0], 0 * tz)) & (cp[..., 1] > BASE) & (np.abs(cp[..., 0]) < FLATX + RAD + DECK)
    kind[slab] = 2; done |= slab | (cp[..., 1] <= BASE)
    for s in np.arange(0.05, 60, 0.02):
        p = pos + d * s
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        under = (~done) & (z < 0) & (y < height(x, z))
        kind[under] = 1; hitp[under] = p[under]; done |= under
    x, y, z = hitp[..., 0], hitp[..., 1], hitp[..., 2]
    dd, dx, dz = dist(x, z)
    on_wall = (dd > 0) & (dd < RAD)
    # wall coordinates: around the rim of the flat bottom (corners by angle) and up the slope
    sg = np.where(x >= 0, 1.0, -1.0)
    ang = np.arctan2(dx, dz)                         # 0 on the back wall, pi/2 on a side wall
    CL = 1.6                                         # corner length
    around = np.where(dx == 0, x, np.where(dz == 0, sg * (FLATX + CL + FLATZ + z), sg * (FLATX + ang / (np.pi / 2) * CL)))
    upw = RAD * np.arcsin(np.clip(dd / RAD, 0, 1))
    a = np.where(on_wall, np.floor(around / SQ) + np.floor(upw / (RAD * np.pi / 8)), np.floor(x / SQ) + np.floor(z / SQ))
    bowl = kind == 1
    img[bowl] = (a[bowl].astype(int) & 1)
    deck = bowl & (dd >= RAD - 1e-3)
    img[deck] = 1
    img[kind == 2] = 0
    return img, kind


BG, KIND = render_bg()


# ---- the skater: a point on the profile y = prof(|x| - FLATX) at z = 0, or in the air ----
G = 18.0
DT = 1 / 12


class Skater:
    def __init__(self):
        self.s = 0.0        # arc length along the profile from x = 0, signed
        self.v = 2.0        # speed along the profile
        self.air = None     # (x, y, vy) when airborne
        self.rot = 0.0

    @staticmethod
    def at(s):
        """x, y, slope angle for arc length s."""
        a = abs(s); sg = 1 if s >= 0 else -1
        if a <= FLATX: return s, 0.0, 0.0
        th = (a - FLATX) / RAD
        return sg * (FLATX + RAD * math.sin(th)), RAD - RAD * math.cos(th), sg * th

    SMAX = FLATX + RAD * math.pi / 2

    def step(self, pump):
        if self.air is not None:
            x, y, vy = self.air
            vy -= G * DT; y += vy * DT
            self.rot += math.pi / 6 if pump else 0
            if y <= LIP and vy < 0:
                self.air = None; self.v = -vy * (1 if x > 0 else -1) * -1; self.s = self.SMAX * (1 if x > 0 else -1); self.rot = 0
            else:
                self.air = (x, y, vy)
            return
        x, y, th = self.at(self.s)
        self.v -= G * math.sin(th) * DT
        if pump and abs(th) < 0.6: self.v += 0.9 * DT * (1 if self.v >= 0 else -1) * 6
        self.v *= 0.995
        self.s += self.v * DT
        if abs(self.s) >= self.SMAX:
            sg = 1 if self.s > 0 else -1
            self.air = (sg * (FLATX + RAD), LIP, abs(self.v)); self.s = sg * self.SMAX

    def pose(self):
        if self.air is not None:
            x, y, _ = self.air
            th = (math.pi / 2 if x > 0 else -math.pi / 2) + self.rot
            return x, y, th
        return self.at(self.s)


def draw_skater(img, x, y, th):
    """Board plus a crouched figure, normal-up at angle th; dark with a light halo."""
    out = img.copy()
    cx, cy = project((x, y, 0.0))
    u = (math.cos(th), -math.sin(th))          # along the board, screen coords
    n = (-math.sin(th), -math.cos(th))         # up from the board, screen coords
    def P(a, b):                               # a along board, b up from it (pixels)
        a, b = a * 1.3, b * 1.3
        return cx + u[0] * a + n[0] * b, cy + u[1] * a + n[1] * b
    segs = [((-5, 1), (5, 1)),                 # board
            ((-3, 0), (-3, 1)), ((3, 0), (3, 1)),   # wheels
            ((-2, 2), (-1, 6)), ((2, 2), (1, 6)),   # legs
            ((0, 6), (0, 11)),                 # body
            ((0, 9), (-4, 8)), ((0, 9), (4, 10)),   # arms
            ]
    pts = set()
    for (a0, b0), (a1, b1) in segs:
        for k in range(13):
            t = k / 12; px, py = P(a0 + (a1 - a0) * t, b0 + (b1 - b0) * t)
            pts.add((int(round(px)), int(round(py)))); pts.add((int(round(px + 0.5)), int(round(py))))
    hx, hy = P(0, 13)
    for dx in range(-2, 2):
        for dy in range(-2, 2):
            if (dx + .5) ** 2 + (dy + .5) ** 2 <= 2.5: pts.add((int(round(hx)) + dx, int(round(hy)) + dy))
    for px, py in pts:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if 0 <= px + dx < W and 0 <= py + dy < H: out[py + dy, px + dx] = 1
    for px, py in pts:
        if 0 <= px < W and 0 <= py < H: out[py, px] = 0
    return out


def demo_keys(n=144):
    sk = Skater(); keys = []
    for f in range(n):
        x, y, th = sk.pose()
        # pump on the flat while heading into a wall; spin in the air
        keys.append(sk.air is not None or abs(th) < 0.5)
        sk.step(keys[-1])
    return keys


def frames(n=144):
    sk = Skater(); out = []
    for k in demo_keys(n):
        out.append(draw_skater(BG, *sk.pose())); sk.step(k)
    return out


def save_gif(path, scale=4, ms=83):
    from PIL import Image
    ims = [Image.fromarray(np.where(f, 215, 35).astype(np.uint8)).resize((W * scale, H * scale), Image.NEAREST)
           for f in frames()]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=ms, loop=0)
    ims[min(40, len(ims) - 1)].save(os.path.join(HERE, "bowl.png"))


if __name__ == "__main__":
    save_gif(os.path.join(HERE, "bowl.gif"))
