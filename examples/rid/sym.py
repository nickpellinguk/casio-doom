#!/usr/bin/env python3
"""Rhombicosidodecahedron tumbling, with almost nothing stored: the symmetries do the rest.

Any orientation R of the solid is a view direction d (where the eye sits, in the solid's own
frame) plus a turn of the picture about the screen centre. Two facts cut the views to store:

  1. The solid has full icosahedral symmetry Ih: 120 orthogonal maps g (60 turns, 60 mirror
     turns) that take it to itself. Seen from g d it looks exactly as from d, so only view
     directions in one fundamental cell (1/120 of the sphere) need storing.
  2. Turning about the view axis only turns the picture, and a mirror only flips it, so neither
     changes which faces are visible.

So the ROM holds NV views, the directions on a fine sphere grid that fall in one cell: per view,
every vertex's 2D position and the visible-face bits, with a fixed "up". Per frame, 3 bytes:
which view, the screen angle (256 to a turn) and a mirror flag. Live: one 2x2 turn of the
vertices (cos and sin from a table), x negated if mirrored, then the solids demo's drawing.
A whole sphere of views at the same spacing would be 120 times as many.

    python3 examples/rid/sym.py      checks frames against direct rendering, writes rid-sym.gif
"""
import math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rid

SPACING = math.radians(1.5)                 # grid step between stored view directions
NFRAMES = 240


def group():
    """Ih as 120 matrices: closure of a 5-fold turn and a 3-fold turn, plus -1 times each."""
    n = np.array([0, rid.PHI, 1.0]); n /= np.linalg.norm(n)
    a = 2 * math.pi / 5
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    g5 = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
    g3 = np.array([[0, 0, 1.0], [1, 0, 0], [0, 1, 0]])
    G = [np.eye(3)]
    keys = {tuple(np.round(np.eye(3), 6).ravel())}
    i = 0
    while i < len(G):
        for h in (g5, g3):
            m = h @ G[i]; k = tuple(np.round(m, 6).ravel())
            if k not in keys: keys.add(k); G.append(m)
        i += 1
    assert len(G) == 60
    return np.array(G + [-m for m in G])


C = np.array([0.31, 0.83, 0.47]); C /= np.linalg.norm(C)      # generic point: its cell is the stored one


def reduce(G, d):
    """The g with g d in C's cell (nearest to C)."""
    return int(np.argmax((G @ d) @ C))


def lookat(u):
    """Rotation taking u to +z, with a fixed reference turned upward."""
    up = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0, 0])
    up = np.cross(C, np.array([1.0, 0, 0])); up /= np.linalg.norm(up)
    x = np.cross(up, u); x /= np.linalg.norm(x)
    y = np.cross(u, x)
    return np.array([x, y, u])


def views(G):
    """Stored view directions: a Fibonacci sphere at SPACING, the points in C's cell."""
    n = int(4 * math.pi / SPACING ** 2)
    k = np.arange(n) + .5
    z = 1 - 2 * k / n; r = np.sqrt(1 - z * z); th = math.pi * (1 + 5 ** .5) * k
    P = np.stack([r * np.cos(th), r * np.sin(th), z], 1)
    inc = np.argmax(np.einsum("gij,pj->pgi", G, P) @ C, 1) == 0     # identity is G[0]
    return P[inc], n


def tumble(t):
    a, b, c = 2 * math.pi * t * np.array([1.0, 0.618, 0.382])
    def ax(i, ang):
        m = np.eye(3); j, k = [q for q in range(3) if q != i]
        m[j, j] = m[k, k] = math.cos(ang); m[j, k] = -math.sin(ang); m[k, j] = math.sin(ang); return m
    return ax(2, a) @ ax(0, b) @ ax(1, c)


def plan(G, U):
    """Per frame: (view index, angle byte, mirror)."""
    out = []
    for f in range(NFRAMES):
        R = tumble(f / NFRAMES)
        d = R.T @ np.array([0, 0, 1.0])                  # the eye's direction in the solid's frame
        gi = reduce(G, d); g = G[gi]
        vi = int(np.argmax(U @ (g @ d)))
        Q = lookat(U[vi])
        M = R @ g.T @ Q.T                                 # g orthogonal: g^-1 = g^T
        mir = np.linalg.det(g) < 0
        if mir: M = M @ np.diag([-1.0, 1, 1])
        ang = round(math.atan2(M[1, 0], M[0, 0]) / (2 * math.pi) * 256) & 255
        out.append((vi, ang, mir))
    return out


SIN = [math.sin(2 * math.pi * i / 256) for i in range(256)]


def main():
    from PIL import Image
    V, N, black, edges = rid.model()
    G = group()
    U, nsphere = views(G)
    stored = []
    for u in U:
        Q = lookat(u)
        P = V @ Q.T
        z = (N @ Q.T)[:, 2]
        vis = [zz > (rid.BLACKMIN if b else 0.0) for zz, b in zip(z, black)]
        stored.append((P[:, :2], vis))
    pl = plan(G, U)
    frames, diff = [], []
    for f, (vi, ang, mir) in enumerate(pl):
        xy, vis = stored[vi]
        xy = xy * np.array([-1.0, 1]) if mir else xy
        c, s = SIN[(ang + 64) & 255], SIN[ang]
        img = rid.frame((xy, vis), (c, s), edges)
        R = tumble(f / NFRAMES)                          # direct render, for comparison
        P = V @ R.T; z = (N @ R.T)[:, 2]
        ref = rid.frame((P[:, :2], [zz > (rid.BLACKMIN if b else 0.0) for zz, b in zip(z, black)]), (1, 0), edges)
        frames.append(img); diff.append(int((img != ref).sum()))
    print(f"views stored {len(U)} of {nsphere} on the sphere ({nsphere / len(U):.0f}x fewer); "
          f"ROM {len(U) * (60 * 2 + 8)} B + {3 * NFRAMES} B of frame plan")
    print(f"pixels differing from direct rendering: mean {np.mean(diff):.1f}, max {max(diff)}")
    im = [Image.fromarray(((1 - f) * 255).astype(np.uint8)).resize((384, 256), Image.NEAREST) for f in frames]
    im[0].save(os.path.join(HERE, "rid-sym.gif"), save_all=True, append_images=im[1:], duration=80, loop=0)


if __name__ == "__main__":
    main()
