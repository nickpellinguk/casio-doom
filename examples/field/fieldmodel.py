"""Flying through a field of solids: look-and-play model (floating point, for design only).

Fly forward at a constant speed over a dotted ground; steer left and right; fire to break
dodecahedra; fly into tetrahedra to collect them.  Solids are drawn filled, one dither
tone per face by a fixed light, far to near: each solid's columns are cleared to the sky,
then its faces' edges toggled and the column XOR-filled (faces of one convex solid never
overlap once back faces are dropped).  Idle, an autopilot plays (the attract run).
    python3 examples/solids/solidsmodel.py out.gif [frames]
"""
import sys, math, random
import numpy as np
from PIL import Image

W, H, HOR = 96, 64, 22                 # screen; horizon row
F = 64.0                               # focal length, pixels
EYE = 2.0                              # eye height over the ground
PHI = (1 + 5 ** 0.5) / 2


def solid(verts, normals):
    V = np.array(verts, float); faces = []
    for n in normals:
        n = np.array(n, float); d = V @ n; idx = [i for i in range(len(V)) if d[i] > d.max() - 1e-6]
        c = V[idx].mean(0); u = V[idx[0]] - c; v = np.cross(n, u)
        idx.sort(key=lambda i: math.atan2((V[i] - c) @ v, (V[i] - c) @ u))
        faces.append((idx, n / np.linalg.norm(n)))
    return V / np.abs(V).max(), faces


def cyc(p):
    a, b, c = p; return [(a, b, c), (b, c, a), (c, a, b)]


DV = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
for s in (-1, 1):
    for t in (-1, 1): DV += cyc((0, s / PHI, t * PHI))
DN = [q for s in (-1, 1) for t in (-1, 1) for q in cyc((0, s * PHI, t))]
DODEC = solid(DV, DN)
TV = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
TETRA = solid(TV, [tuple(-np.array(v)) for v in TV])

# tones: 4x4 ordered dither levels 0 (sky, black) .. 4 (white)
B4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])
TONE = [B4 < k for k in (0, 4, 8, 12, 16)]
LIGHT = np.array([-0.5, 0.7, -0.5]); LIGHT /= np.linalg.norm(LIGHT)


def rot(a, b):
    ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
    return np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]]) @ np.array([[1, 0, 0], [0, cb, -sb], [0, sb, cb]])


def fill_poly(img, pts, tone, seam=True):
    ys, xs = np.mgrid[0:H, 0:W] + 0.5
    n = len(pts)
    area = sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n))
    if abs(area) < 0.5: return
    if area < 0: pts = pts[::-1]
    inside = np.ones((H, W), bool)
    for i in range(n):
        (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % n]
        L = math.hypot(x1 - x0, y1 - y0) or 1.0
        inside &= ((x1 - x0) * (ys - y0) - (y1 - y0) * (xs - x0)) / L >= (0.5 if seam else -0.5)   # (a seam between faces)
    span = np.zeros((H, W), bool)
    img[inside] = TONE[tone][(ys[inside] - 0.5).astype(int) & 3, (xs[inside] - 0.5).astype(int) & 3]


def draw_solid(img, kind, pos, ang, size):
    V, faces = DODEC if kind == "D" else TETRA
    R = rot(*ang); P = (V * size) @ R.T + pos
    if (P[:, 2] < 0.3).any(): return
    sx = W / 2 + F * P[:, 0] / P[:, 2]; sy = HOR + F * (EYE - P[:, 1]) / P[:, 2]
    vis = [(idx, R @ n) for idx, n in faces if (R @ n) @ P[idx[0]] < 0]
    for idx, nn in vis: fill_poly(img, [(sx[i], sy[i]) for i in idx[::-1]], 0, seam=False)
    for idx, n in faces:
        nn = R @ n
        if nn @ (P[idx[0]]) >= 0: continue                     # back face
        tone = 1 + int(round(3 * max(0.0, nn @ LIGHT)))
        fill_poly(img, [(sx[i], sy[i]) for i in idx[::-1]], tone)


class Game:
    def __init__(s, seed=7):
        s.rng = random.Random(seed); s.x = 0.0; s.z = 0.0; s.objs = []; s.shots = []
        s.score = 0; s.hits = 0; s.bits = []; s.t = 0
        for k in range(8): s.spawn(6 + 3.5 * k)

    def spawn(s, dz):
        kind = "T" if s.rng.random() < 0.35 else "D"
        s.objs.append(dict(k=kind, x=s.x + s.rng.uniform(-5, 5), z=s.z + dz, y=1.6 if kind == "D" else 1.3,
                           a=s.rng.uniform(0, 6.3), b=s.rng.uniform(0, 6.3)))

    def auto(s):
        ahead = [o for o in s.objs if 2 < o["z"] - s.z < 18]
        tet = sorted([o for o in ahead if o["k"] == "T"], key=lambda o: o["z"])
        dod = [o for o in ahead if o["k"] == "D" and abs(o["x"] - s.x) < 1.2]
        goal = tet[0]["x"] if tet else s.x
        for o in ahead:
            if o["k"] == "D" and o["z"] - s.z < 5 and abs(o["x"] - s.x) < 1.4: goal = s.x + (2 if o["x"] < s.x else -2)
        steer = 0 if abs(goal - s.x) < 0.3 else (1 if goal > s.x else -1)
        return steer, bool(dod) and s.t % 4 == 0

    def step(s, steer, fire):
        s.t += 1; s.z += 0.5; s.x += 0.35 * steer
        if fire and len(s.shots) < 2: s.shots.append([s.x, s.z + 1])
        for sh in s.shots: sh[1] += 1.5
        for o in list(s.objs):
            o["a"] += 0.09; o["b"] += 0.05
            for sh in list(s.shots):
                if o["k"] == "D" and abs(sh[0] - o["x"]) < 1.4 and abs(sh[1] - o["z"]) < 1.0:
                    s.objs.remove(o); s.shots.remove(sh); s.score += 10
                    s.bits += [[o["x"], o["y"], o["z"], s.rng.uniform(-.3, .3), s.rng.uniform(0, .3), s.rng.uniform(-.2, .3), 8] for _ in range(6)]
                    break
            else:
                if o["z"] - s.z < 0.8:
                    if abs(o["x"] - s.x) < 1.5:
                        if o["k"] == "T": s.score += 50
                        else: s.hits += 1
                    s.objs.remove(o)
        s.shots = [sh for sh in s.shots if sh[1] - s.z < 24]
        for b in s.bits: b[0] += b[3]; b[1] += b[4]; b[2] += b[5]; b[4] -= 0.05; b[6] -= 1
        s.bits = [b for b in s.bits if b[6] > 0]
        while len(s.objs) < 8: s.spawn(32 + s.rng.uniform(0, 3))

    def render(s):
        img = np.zeros((H, W), bool)
        for k in range(5):                                      # ground: dotted rows, scrolling
            zr = 4 * k + 4 - (s.z % 4.0)
            y = int(HOR + F * EYE / zr)
            if y < H:
                gap = max(4, int(64 / zr))
                off = int((-s.x * F / zr)) % gap
                img[y, off::gap] = True
        for o in sorted(s.objs, key=lambda o: -o["z"]):
            dz = o["z"] - s.z
            if dz < 34: draw_solid(img, o["k"], np.array([o["x"] - s.x, o["y"], dz]), (o["a"], o["b"]), 1.1 if o["k"] == "D" else 1.3)
        for b in s.bits:
            dz = b[2] - s.z
            if dz > 0.5:
                x = int(W / 2 + F * (b[0] - s.x) / dz); y = int(HOR + F * (EYE - b[1]) / dz)
                if 0 <= x < W - 1 and 0 <= y < H - 1: img[y:y + 2, x:x + 2] = True
        for sh in s.shots:
            dz = sh[1] - s.z
            x = int(W / 2 + F * (sh[0] - s.x) / dz); y = int(HOR + F * (EYE - 0.9) / dz)
            if 0 <= x < W and 0 <= y < H: img[max(0, y - 1):y + 1, x] = True
        img[H - 3:H, W // 2 - 3:W // 2 + 4] = [[0, 0, 0, 1, 0, 0, 0], [0, 0, 1, 1, 1, 0, 0], [0, 1, 1, 0, 1, 1, 0]]
        return img


if __name__ == "__main__":
    g = Game(); fr = []; n = int(sys.argv[2]) if len(sys.argv) > 2 else 240
    pal = [24, 26, 30, 170, 184, 160] + [0] * 762
    for i in range(n):
        g.step(*g.auto()); a = g.render().astype(np.uint8).repeat(4, 0).repeat(4, 1)
        im = Image.fromarray(a, "P"); im.putpalette(pal); fr.append(im)
    fr[0].save(sys.argv[1], save_all=True, append_images=fr[1:], duration=150, loop=0)
    print(n, "frames; score", g.score, "crashes", g.hits)
