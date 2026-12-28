"""Flying through a field of solids: look-and-play model (floating point, for design only).

Rules (from the design brief):
  - no dithering: faces are black or white, checkered as in examples/solids (octahedron:
    alternate faces black; cuboctahedron: black triangles, white squares) on a white field,
    a white face's silhouette rimmed in black;
  - the solids are an octahedron (picked up) and a cuboctahedron (shot);
  - the protagonist is the portal demo's lathe figurine (tools/avatar_sprite.py), standing
    a quarter of the way up the screen;
  - the vanishing point is three quarters of the way up the screen;
  - distant solids are pre-rendered sprites, one per pixel size, at a fixed attitude;
    nearer than TUMBLE they're drawn live and start tumbling from that same attitude.
    python3 examples/field/fieldmodel.py out.gif [frames]
"""
import sys, os, math, random
import numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import avatar_sprite as AS

W, H = 96, 64
HOR = 0                                 # vanishing point: the top of the screen
FIG = H - 10                            # the figure: near the bottom (row 54, its middle)
F = 64.0                                # focal length, pixels
EYE = 3.975                             # eye height over the ground
ZF = F * (EYE - 0.6) / (FIG - HOR)      # the figure's distance: a solid level with it projects to row FIG (4.0)
FLY = 0.6                               # the solids' height over the ground
SIZE = 0.375                            # solids' radius: 12 pixels across beside the figure
TUMBLE = 10.0                           # nearer than this a solid tumbles (drawn live)
FAR = 40.0
R2 = 2 ** 0.5


def octahedron():
    V = [(s * (i == 0), s * (i == 1), s * (i == 2)) for i in range(3) for s in (1, -1)]
    faces = []
    for sx in (1, -1):
        for sy in (1, -1):
            for sz in (1, -1):
                idx = [V.index((sx, 0, 0)), V.index((0, sy, 0)), V.index((0, 0, sz))]
                faces.append((idx, np.array([sx, sy, sz]) / 3 ** .5, sx * sy * sz > 0))
    return np.array(V, float), faces


def cuboctahedron():
    V = []
    for a in range(3):
        for s in (1, -1):
            for t in (1, -1):
                v = [0, 0, 0]; v[(a + 1) % 3] = s; v[(a + 2) % 3] = t; V.append(tuple(v))
    V = np.array(V, float) / R2; faces = []
    norms = [(np.array(n, float), True) for n in [(sx, sy, sz) for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)]]
    norms += [(np.array(n, float), False) for n in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]]
    for n, black in norms:
        d = V @ n; idx = [i for i in range(len(V)) if d[i] > d.max() - 1e-6]
        faces.append((idx, n / np.linalg.norm(n), black))
    return V, faces


SHAPES = {"O": octahedron(), "C": cuboctahedron()}
for V, faces in SHAPES.values():                 # order each face's corners around it
    for idx, n, _ in faces:
        c = V[idx].mean(0); u = V[idx[0]] - c; v = np.cross(n, u)
        idx.sort(key=lambda i: math.atan2((V[i] - c) @ v, (V[i] - c) @ u))

YS, XS = np.mgrid[0:H, 0:W] + 0.5


def inside(pts):
    n = len(pts)
    area = sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n))
    if abs(area) < 1e-9: return None
    if area < 0: pts = pts[::-1]
    m = np.ones((H, W), bool)
    for i in range(n):
        (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % n]
        m &= (x1 - x0) * (YS - y0) - (y1 - y0) * (XS - x0) >= 0
    return m


def rot(a, b):
    ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
    return np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]]) @ np.array([[1, 0, 0], [0, cb, -sb], [0, sb, cb]])


REST = rot(0.35, 0.5)                    # the attitude the sprites are drawn at


def draw_live(img, kind, x, y, z, R):
    """Black/white checkered faces; a white face's silhouette edges in black (one pixel)."""
    V, faces = SHAPES[kind]
    P = (V * SIZE) @ R.T + np.array([x, y, z])
    sx = W / 2 + F * P[:, 0] / P[:, 2]; sy = HOR + F * (EYE - P[:, 1]) / P[:, 2]
    sil = np.zeros((H, W), bool)
    for idx, n, black in faces:
        if (R @ n) @ P[idx[0]] >= 0: continue
        m = inside([(sx[i], sy[i]) for i in idx])
        if m is None: continue
        img[m] = not black; sil |= m
    rim = sil & ~(np.roll(sil, 1, 0) & np.roll(sil, -1, 0) & np.roll(sil, 1, 1) & np.roll(sil, -1, 1))
    img[rim] = False
    return sil


def sprite(kind, z):
    """The pre-rendered sprite for a solid at depth z (one per pixel size), drawn once at REST."""
    key = (kind, int(round(2 * F * SIZE / z)))
    if key not in SPR:
        zz = 2 * F * SIZE / max(1, key[1]); img = np.ones((H, W), bool)
        mask = draw_live(img, kind, 0, EYE, zz, REST)
        ys, xs = np.nonzero(mask)
        SPR[key] = None if len(ys) == 0 else (img[ys.min():ys.max() + 1, xs.min():xs.max() + 1],
                    mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1], xs.min() - W // 2, ys.min() - HOR)
    return SPR[key]


SPR = {}
WAVES = [                                        # (x, z, kind): C shot, O picked up
    [(x, 0, "C") for x in (-3, -1.5, 0, 1.5, 3)],                          # a line
    [(-3, 0, "C"), (-1.5, 1.5, "C"), (0, 3, "O"), (1.5, 1.5, "C"), (3, 0, "C")],   # a V, its tip a pickup
    [(x, 1.5 * i, "C" if i % 2 else "O") for i, x in enumerate((-3, -1.5, 0, 1.5, 3))],   # a diagonal
    [(-1, 0, "C"), (1, 0, "C"), (-1, 3, "O"), (1, 3, "O"), (-1, 6, "C"), (1, 6, "C")],    # pairs
    [(0, 0, "O"), (-1.5, 1.5, "C"), (1.5, 1.5, "C"), (0, 3, "C")],        # a diamond round a pickup
]
FIG_INK, FIG_MASK = (np.array(a, bool) for a in AS.render_sprite(16))


class Game:
    def __init__(s, seed=7):
        s.rng = random.Random(seed); s.x = 0.0; s.z = 0.0; s.objs = []; s.shots = []
        s.score = 0; s.hits = 0; s.t = 0
        s.wz = ZF + 8; s.wave = 0
        while s.wz < s.z + FAR: s.spawn_wave()

    def spawn_wave(s):
        """The next wave, a fixed pattern of (x, z, kind) about the lane the figure is in now."""
        pat = WAVES[s.wave % len(WAVES)]; s.wave += 1; cx = round(s.x)
        for x, z, k in pat: s.objs.append(dict(k=k, x=cx + x, z=s.wz + z, a=0.0, b=0.0))
        s.wz += max(z for _, z, _ in pat) + 6

    def auto(s):
        ahead = [o for o in s.objs if 0 < o["z"] - s.z - ZF < 16]
        oc = sorted([o for o in ahead if o["k"] == "O"], key=lambda o: o["z"])
        goal = oc[0]["x"] if oc else s.x
        for o in ahead:
            if o["k"] == "C" and o["z"] - s.z - ZF < 3 and abs(o["x"] - s.x) < 1.0: goal = s.x + (2 if o["x"] < s.x else -2)
        steer = 0 if abs(goal - s.x) < 0.2 else (1 if goal > s.x else -1)
        aim = any(o["k"] == "C" and abs(o["x"] - s.x) < 0.6 for o in ahead)
        return steer, aim and s.t % 3 == 0

    def step(s, steer, fire):
        s.t += 1; s.z += 0.4; s.x += 0.25 * steer
        if fire and len(s.shots) < 2: s.shots.append([s.x, s.z + ZF])
        for sh in s.shots: sh[1] += 1.6
        for o in list(s.objs):
            d = o["z"] - s.z
            if d < TUMBLE: o["a"] += 0.12; o["b"] += 0.07         # tumbling once near
            hit = [sh for sh in s.shots if o["k"] == "C" and abs(sh[0] - o["x"]) < 0.9 and abs(sh[1] - o["z"]) < 1.0]
            if hit: s.shots.remove(hit[0]); s.objs.remove(o); s.score += 10; continue
            if d < ZF:
                if abs(o["x"] - s.x) < 1.0:
                    if o["k"] == "O": s.score += 50
                    else: s.hits += 1
                s.objs.remove(o)
        s.shots = [sh for sh in s.shots if sh[1] - s.z < FAR]
        while s.wz < s.z + FAR: s.spawn_wave()

    def render(s):
        img = np.ones((H, W), bool)
        for k in range(6):                                      # ground: dotted rows, scrolling
            zr = 3 * k + 3 - (s.z % 3.0)
            y = int(HOR + F * EYE / zr)
            if HOR + 6 < y < H:
                gap = max(4, int(48 / zr)); img[y, int(-s.x * F / zr) % gap::gap] = False
        for o in sorted(s.objs, key=lambda o: -o["z"]):
            d = o["z"] - s.z
            if d < 1 or d > FAR: continue
            if d >= TUMBLE:                                     # far: a pre-rendered sprite, scaled by depth
                sp = sprite(o["k"], d)
                if sp is None: continue
                ink, mask, ox, oy = sp
                cx = int(round(F * (o["x"] - s.x) / d)); cy = int(round(F * (EYE - FLY) / d))
                y0, x0 = HOR + cy + oy, W // 2 + cx + ox
                for j, i in zip(*np.nonzero(mask)):
                    if 0 <= y0 + j < H and 0 <= x0 + i < W: img[y0 + j, x0 + i] = ink[j, i]
            else:
                draw_live(img, o["k"], o["x"] - s.x, FLY, d, REST @ rot(o["a"], o["b"]))
        for sh in s.shots:
            d = sh[1] - s.z; x = int(W / 2 + F * (sh[0] - s.x) / d); y = int(HOR + F * (EYE - FLY) / d)
            if 0 <= x < W and 1 <= y < H: img[y - 1:y + 1, x] = False
        h, w = FIG_INK.shape; y0, x0 = FIG - h // 2, W // 2 - w // 2   # the figure, a quarter up
        sub = img[y0:y0 + h, x0:x0 + w]; sub[FIG_MASK] = FIG_INK[FIG_MASK]
        return ~img                                             # (a black field)


if __name__ == "__main__":
    g = Game(); fr = []; n = int(sys.argv[2]) if len(sys.argv) > 2 else 240
    pal = [24, 26, 30, 170, 184, 160] + [0] * 762
    for i in range(n):
        g.step(*g.auto()); a = g.render().astype(np.uint8).repeat(4, 0).repeat(4, 1)
        im = Image.fromarray(a, "P"); im.putpalette(pal); fr.append(im)
    fr[0].save(sys.argv[1], save_all=True, append_images=fr[1:], duration=150, loop=0)
    print(n, "frames; score", g.score, "crashes", g.hits, "; sprites", sum(v is not None for v in SPR.values()))
