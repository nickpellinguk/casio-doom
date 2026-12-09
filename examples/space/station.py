#!/usr/bin/env python3
"""Design study: an original space station for flight, and how docking would work.

The station ("the Lantern") is a hexagonal drum with bevelled ends: a small hexagon at each
end, a wide hexagonal waist, sloped faces between them. It spins slowly about its long axis.
The docking slot is a letterbox in the centre of the front hexagon.

It is convex on purpose: back-face culling is then complete hidden-line removal, the same
as for the ship, so it costs nothing new. The slot is not geometry. It is four extra edges
on the front face, drawn when that face is visible.

    24 vertices, 20 faces, 42 hull edges + 4 slot edges.
    Vertices fit in signed bytes (|v| <= 60), like the ship's, so mat.py's chain takes them.

Docking (all in the station's own frame, from e = M^T q, which the culling already makes):

    c = the camera's position in station coordinates (scaled).
    1. Approach: c_z > 0 (in front of the docking face) and in a cone round the axis:
       |c_x|, |c_y| < c_z / 6.
    2. Roll: the slot must be level on screen. The station's x axis in view space is its
       first column (a_x, a_y, a_z); level when |a_y| < |a_x| / 4 (about 14 degrees). The
       station spins, so the player holds a roll key to keep it level. That is the skill.
    3. Speed: the closing speed under a limit. (Flight's speed is fixed today; this needs a
       throttle.)
    4. At the face (c_z <= the face's z): inside the slot and level is docked. Anything
       else is a crash.

Docked: the slot's rectangle rushes outwards past the screen edges (a few frames of growing
rectangles), then the screen says DOCKED.

    python3 examples/space/station.py        # writes examples/space/station.gif
"""
import math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import clipline as CL

# ---------------------------------------------------------------- the model

HEX = [(26, 15), (0, 30), (-26, 15), (-26, -15), (0, -30), (26, -15)]   # near-regular, integer


def ring(k, z):                                    # the hexagon scaled by k: exact, so faces stay flat
    return [(k * x, k * y, z) for x, y in HEX]


ZF, ZW = 58, 24                                     # the end hexagons' z, the waist's
VERTS = ring(1, ZF) + ring(2, ZW) + ring(2, -ZW) + ring(1, -ZF)
SLOT = [(-14, -4, ZF), (14, -4, ZF), (14, 4, ZF), (-14, 4, ZF)]   # on the front face

FACES = []                                         # (vertex indices in order, outward normal)
def face(ix):
    P = [np.array(VERTS[i], float) for i in ix]
    n = np.cross(P[1] - P[0], P[2] - P[0])
    c = sum(P) / len(P)
    if n @ c < 0: ix, n = ix[::-1], -n
    FACES.append((ix, n / np.linalg.norm(n)))
face(list(range(0, 6)))                             # front (docking) hexagon
for k in range(6):
    j = (k + 1) % 6
    face([k, j, 6 + j, 6 + k])                      # front bevel
    face([6 + k, 6 + j, 12 + j, 12 + k])            # waist
    face([12 + k, 12 + j, 18 + j, 18 + k])          # rear bevel
face(list(range(18, 24)))                           # rear hexagon
EDGES = {}
for f, (ix, _) in enumerate(FACES):
    for a, b in zip(ix, ix[1:] + ix[:1]):
        EDGES.setdefault(tuple(sorted((a, b))), []).append(f)
assert all(len(v) == 2 for v in EDGES.values())
FRONT = 0


def convex_ok():
    for ix, n in FACES:
        d = n @ np.array(VERTS[ix[0]], float)
        assert all(n @ np.array(v, float) <= d + 1e-6 for v in VERTS)
    return True


# ---------------------------------------------------------------- viewing (floating point preview)

W, H, F = 96, 64, 48                                # flight's screen and focal length (|1.5 Y| < Z)


def rot(axis, a):
    c, s = math.cos(a), math.sin(a)
    i, j = [(1, 2), (0, 2), (0, 1)][axis]
    R = np.eye(3); R[i, i] = c; R[j, j] = c; R[i, j] = -s; R[j, i] = s
    return R


def draw(fb, M, P, scale, slot=True):
    """Station with axes M (columns in view space), centre P, model units * scale."""
    V = [M @ (np.array(v, float) * scale) + P for v in VERTS]
    if min(v[2] for v in V) < 30: return False
    pt = [(round(48 + F * v[0] / v[2]), round(32 - F * v[1] / v[2])) for v in V]
    vis = [(M @ n) @ (V[ix[0]]) < 0 for ix, n in FACES]
    for (a, b), (f1, f2) in EDGES.items():
        if vis[f1] or vis[f2]: line(fb, pt[a], pt[b])
    if slot and vis[FRONT]:
        S = [M @ (np.array(v, float) * scale) + P for v in SLOT]
        sp = [(round(48 + F * v[0] / v[2]), round(32 - F * v[1] / v[2])) for v in S]
        for a, b in zip(sp, sp[1:] + sp[:1]): line(fb, a, b)
    return True


def line(fb, a, b):
    if max(abs(c) for c in a + b) > 2000: return
    for x, y in CL.ref(*a, *b): fb[y, x] = 1


def camera_in_station(M, P, scale):
    """c: the camera's position in model units (the station's frame)."""
    return M.T @ (-P) / scale


def dock_check(M, P, scale, speed, max_speed=30):
    c = camera_in_station(M, P, scale)
    ax, ay = M[0, 0], M[1, 0]
    level = abs(ay) < abs(ax) / 4
    if c[2] <= 0: return "behind"
    if c[2] > ZF:
        cone = abs(c[0]) < c[2] / 6 and abs(c[1]) < c[2] / 6
        return "approach" if cone and level else "lined up" if cone else "off axis"
    inside = abs(c[0]) < 14 and abs(c[1]) < 4
    return "docked" if inside and level and speed <= max_speed else "crash"


# ---------------------------------------------------------------- the preview

def stars(fb, t, seed=5):
    rs = np.random.default_rng(seed)
    for _ in range(14):
        x, y, z = rs.uniform(-1, 1), rs.uniform(-0.66, 0.66), rs.uniform(0.3, 1)
        z = (z - 0.004 * t) % 1 + 0.05
        sx, sy = round(48 + 48 * x / z), round(32 - 32 * y / z)
        if 0 <= sx < W and 0 <= sy < H: fb[sy, sx] = 1


FONT = {  # 3x5 pixels, one string of 15 per letter (rows top first), an original small font
    "A": "010101111101101", "B": "110101110101110", "C": "011100100100011", "D": "110101101101110",
    "E": "111100110100111", "F": "111100110100100", "G": "011100101101011", "H": "101101111101101",
    "I": "111010010010111", "K": "101101110101101", "L": "100100100100111", "N": "110101101101101",
    "O": "010101101101010", "P": "110101110100100", "R": "110101110101101", "S": "011100010001110",
    "U": "101101101101111", "X": "101101010101101", "Y": "101101010010010", " ": "000000000000000",
    "T": "111010010010010", "W": "101101101111101",
    "0": "111101101101111", "1": "010110010010111", "2": "110001010100111", "3": "110001010001110",
    "4": "101101111001001", "5": "111100110001110", "6": "011100111101111", "7": "111001010010010",
    "8": "111101111101111", "9": "111101111001110",
}


def text(fb, s, x, y):
    """Draw s with FONT: 3x5 letters, 4 pixels apart."""
    for k, ch in enumerate(s):
        g = FONT[ch]
        for r in range(5):
            for c in range(3):
                if g[3 * r + c] == "1" and 0 <= y + r < H and 0 <= x + 4 * k + c < W: fb[y + r, x + 4 * k + c] = 1


def frames():
    out = []
    scale = 3.0
    spin = 0.0
    # 1. far off, the station turns to show its shape
    for t in range(60):
        fb = np.zeros((H, W), np.uint8); stars(fb, t)
        M = rot(1, 0.9 - 0.025 * t) @ rot(0, 0.35) @ rot(2, spin)
        draw(fb, M, np.array([30.0 - 0.4 * t, 10, 900 - 4 * t]), scale)
        out.append(fb); spin += 0.04
    # 2. on the axis, closing; the player's roll catches the spin, then holds it level
    for t in range(80):
        fb = np.zeros((H, W), np.uint8); stars(fb, 60 + t)
        gap = 1.3 * max(0.0, 1 - t / 45) + 0.06 * math.sin(t / 5)   # the player's roll catches the spin
        M = rot(2, gap)
        z = 640 - 5.5 * t
        P = np.array([6 * math.sin(t / 9), 3 * math.cos(t / 11), z])
        Mv = np.diag([-1.0, 1, -1]) @ M                 # front face towards the camera
        draw(fb, Mv, P, scale)
        state = dock_check(Mv, P, scale, 20)
        text(fb, state.upper(), 2, 57)
        out.append(fb); spin += 0.04
    # 3. through the slot: the letterbox rushes outwards
    for k in range(14):
        fb = np.zeros((H, W), np.uint8)
        for j in range(3):
            g = 1.35 ** (k + 4 * j) * 0.6
            hw, hh = 14 * g, 4 * g
            if hw > 140: continue
            r = [(48 - hw, 32 - hh), (48 + hw, 32 - hh), (48 + hw, 32 + hh), (48 - hw, 32 + hh)]
            r = [(round(x), round(y)) for x, y in r]
            for a, b in zip(r, r[1:] + r[:1]): line(fb, a, b)
        out.append(fb)
    for _ in range(25):
        fb = np.zeros((H, W), np.uint8); text(fb, "DOCKED", 37, 30); out.append(fb)
    return out


if __name__ == "__main__":
    convex_ok()
    print(f"station: {len(VERTS)} vertices, {len(FACES)} faces, {len(EDGES)} edges + {len(SLOT)} slot edges; "
          f"max |coordinate| {max(abs(c) for v in VERTS for c in v)}")
    from PIL import Image
    fr = [Image.fromarray(((1 - f) * 255).astype(np.uint8)).resize((288, 192), Image.NEAREST) for f in frames()]
    path = os.path.join(HERE, "station.gif")
    fr[0].save(path, save_all=True, append_images=fr[1:], duration=80, loop=0)
    print("wrote", path, len(fr), "frames")
