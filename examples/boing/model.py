"""A chequered ball twisting and tumbling, modelled with the algorithm the calculator will run.

Chequer: SEGS squares round the axis, BANDS bands pole to pole. Every square edge is a circle on the
sphere (meridians: great circles through the axis; parallels: circles about it), and crossing any
edge flips the colour. So per frame:
  1. the orientation: spin axis A and two perpendicular unit vectors E1, E2 (spun by the twist angle);
  2. grid points G(l, t) = sin(l) A + cos(l) (cos(t) E1 + sin(t) E2) at fixed angles: every product is
     by a fixed constant, so the calculator does them with lookup tables, no multiplies;
  3. the edges are polylines through grid points; their front-facing parts (z >= 0) are drawn as
     colour flips, one per screen column they cross (XOR, as in examples/stellar);
  4. each column is XOR-filled, from one pixel whose colour is found exactly (three dot products: a
     few multiplies a column), chosen in the middle of the column's longest stretch with no edge.
The result is compared with an exact per-pixel render.

    python3 examples/boing/model.py        # writes boing.gif and prints the mismatch
"""
import os
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS, NF = 96, 64, 12, 96
R = 22.0                                   # ball radius, px
CX, CY = 48.0, 32.0
SEGS, BANDS = 8, 8
NT = 32                                    # points round each parallel
X0 = int(np.ceil(CX - R - 0.5))            # the first column whose centre is inside the ball

def orient(f):
    """Twist (spin about the axis) and tumble (the axis swings and precesses)."""
    s = 2 * np.pi * f / 24                                   # spin: a full turn every 2 s
    p = 2 * np.pi * f / NF                                   # precession: once round per loop
    tilt = np.radians(35 + 20 * np.sin(2 * p))
    A = np.array([np.sin(tilt) * np.cos(p), np.cos(tilt), np.sin(tilt) * np.sin(p)])
    u = np.cross(A, [0, 0, 1.0]); u /= np.linalg.norm(u); w = np.cross(A, u)
    E1 = np.cos(s) * u + np.sin(s) * w; E2 = np.cross(A, E1)
    return A, E1, E2

def exact(f):
    A, E1, E2 = orient(f)
    y, x = np.mgrid[0:H, 0:W] + 0.5
    dx, dy = (x - CX) / R, (CY - y) / R
    r2 = dx * dx + dy * dy; inside = r2 < 1
    v = np.stack([dx, dy, np.sqrt(np.clip(1 - r2, 0, 1))], -1)
    lat = np.arcsin(np.clip(v @ A, -1, 1)); lon = np.arctan2(v @ E2, v @ E1)
    c = ((np.floor((lat / np.pi + 0.5) * BANDS) + np.floor(lon / (2 * np.pi) * SEGS)) % 2).astype(bool)
    return inside, c

def point(A, E1, E2, l, t):
    return np.sin(l) * A + np.cos(l) * (np.cos(t) * E1 + np.sin(t) * E2)

def edges(A, E1, E2):
    """Polylines (lists of 3D unit vectors) for every square edge."""
    out = []
    for i in range(1, BANDS):                                   # parallels
        l = -np.pi / 2 + i * np.pi / BANDS
        ts = np.arange(NT + 1) * 2 * np.pi / NT
        out.append([point(A, E1, E2, l, t) for t in ts])
    for j in range(SEGS // 2):                                  # meridians: great circles
        t = j * 2 * np.pi / SEGS
        ls = np.arange(NT + 1) * 2 * np.pi / NT
        out.append([np.cos(a) * (np.cos(t) * E1 + np.sin(t) * E2) + np.sin(a) * A for a in ls])
    return out

def scr(v): return CX + R * v[0], CY - R * v[1]

def flips_render(f):
    A, E1, E2 = orient(f)
    flip = np.zeros((H, W), bool)                               # a colour flip at the top of this pixel
    for pl in edges(A, E1, E2):
        for p, q in zip(pl, pl[1:]):
            if p[2] <= 0 and q[2] <= 0: continue                # front = z > 0 strictly
            if p[2] <= 0 or q[2] <= 0:                            # clip at the limb (z = 0)
                a = p[2] / (p[2] - q[2]); m = p + a * (q - p); m[2] = 0; m /= np.linalg.norm(m)
                if p[2] <= 0: p = m
                else: q = m
                mx, my = scr(m)
            (x0, y0), (x1, y1) = scr(p), scr(q)
            if x1 < x0: x0, y0, x1, y1 = x1, y1, x0, y0
            for xc in range(int(np.ceil(x0 - 0.5)), int(np.ceil(x1 - 0.5))):   # columns whose centre it crosses
                xm = xc + 0.5; yy = y0 + (y1 - y0) * (xm - x0) / (x1 - x0)
                flip[int(np.floor(yy + 0.5)), xc] ^= True
    # each column's colour is found exactly at one pixel: the middle of the column's longest run with
    # no flip in it (so no edge is near it); the rest of the column follows by XOR up and down from it
    y, x = np.mgrid[0:H, 0:W] + 0.5
    inside = (x - CX) ** 2 + (y - CY) ** 2 < R * R
    col = np.zeros((H, W), bool)
    for c in range(W):
        rows = np.flatnonzero(inside[:, c])
        if not len(rows): continue
        r0, r1 = rows[0], rows[-1] + 1
        fr = [r for r in range(r0 + 1, r1) if flip[r, c]]         # a flip at r: rows >= r differ from r-1
        cuts = [r0] + fr + [r1]
        g = max(range(len(cuts) - 1), key=lambda i: cuts[i + 1] - cuts[i])
        re = (cuts[g] + cuts[g + 1]) // 2
        ex, ey = (c + 0.5 - CX) / R, (CY - re - 0.5) / R
        v = np.array([ex, ey, np.sqrt(max(0, 1 - ex * ex - ey * ey))])
        lat = np.arcsin(np.clip(v @ A, -1, 1)); lon = np.arctan2(v @ E2, v @ E1)
        ce = bool((np.floor((lat / np.pi + 0.5) * BANDS) + np.floor(lon / (2 * np.pi) * SEGS)) % 2)
        par = np.cumsum(flip[:, c] & (np.arange(H) > r0)) % 2
        col[:, c] = (par ^ par[re] ^ ce).astype(bool)
    return inside, col

def image(inside, col):
    out = np.ones((H, W), bool)                                 # white paper
    out[inside] = col[inside]
    rim = ~inside & ((np.mgrid[0:H, 0:W][1] + 0.5 - CX) ** 2 + (np.mgrid[0:H, 0:W][0] + 0.5 - CY) ** 2 < (R + 1.2) ** 2)
    out[rim] = False
    return out

if __name__ == "__main__":
    frames, bad = [], []
    for f in range(NF):
        i1, c1 = exact(f); i2, c2 = flips_render(f)
        bad.append(int((c1 != c2)[i1].sum()))
        frames.append(image(i2, c2))
    print(f"mismatch against the exact render: mean {np.mean(bad):.1f} px, max {max(bad)} of {int(i1.sum())}")
    ims = [Image.fromarray(np.where(fr, 200, 40).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST) for fr in frames]
    tc = [round(i * 100 / FPS) for i in range(len(ims) + 1)]
    ims[0].save(os.path.join(HERE, "boing.gif"), save_all=True, append_images=ims[1:],
                duration=[10 * (b - a) for a, b in zip(tc, tc[1:])], loop=0)
    np.save(os.path.join(HERE, "boing.npy"), np.array(frames))
