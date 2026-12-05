"""The trench background for game.py: 4 looping frames, W x 64, rows of 0/1 (1 = black), ray-cast.

A straight, round-bottomed trench (a half-pipe of radius R) whose far end rises up the screen, like
the inside of a ring world: the pipe's axis climbs as CURVE * z^2. Nothing but the trench and stars.
The wall is lined with recessed tech panels, 30 degrees around by PANEL along, moving a quarter
of a panel a frame, so 4 frames loop.
"""
import numpy as np

HORIZON, FOCAL = 14, 56          # row straight ahead; pixels per unit at depth 1
R, AXIS, CURVE = 1.3, -0.2, 0.035
PANEL, ZDET = 1.4, 14             # panel length along the trench; panels drawn to here, black beyond
SECTOR = 30                      # degrees of pipe per panel


def axis(z): return AXIS + CURVE*z*z          # height of the pipe's axis (and of the rims, the plain)


def project(X, Y, Z, W=160):
    """World point to (source column, row)."""
    return W/2 + FOCAL*X/Z, HORIZON - FOCAL*Y/Z


def frame(f, W=160):
    cx = W/2
    img = np.ones((64, W), dtype=int)
    rng = np.random.default_rng(3)
    for _ in range(90):
        img[rng.integers(0, 40), rng.integers(0, W)] = 0    # stars (the rising trench covers some)
    zs = np.concatenate([np.arange(0.02, 8, 0.001), np.arange(8, 90, 0.03)])
    yc = axis(zs)
    for y in range(64):
        v = (HORIZON - y - 0.5)/FOCAL
        for x in range(W):
            u = (x - cx + 0.5)/FOCAL
            X, Y = u*zs, v*zs
            solid = (Y <= yc) & (np.abs(X) < R) & (X*X + (Y - yc)**2 >= R*R)   # the pipe wall only
            hit = np.nonzero(solid)[0]
            if len(hit) == 0: continue                       # stars
            z = zs[hit[0]]
            if z > ZDET: img[y, x] = 1; continue             # too fine for panels
            i = hit[0]
            ang = np.degrees(np.arctan2(X[i], yc[i] - Y[i]))      # around the pipe, 0 at the bottom
            q = (ang + 180 + SECTOR/2)/SECTOR                     # a panel straddles the bottom line
            col, b = int(q), q % 1                                # panel column; across it, 0..1
            a = ((z + PANEL*f/4)/PANEL) % 1                       # along it, 0 near .. 1 far
            img[y, x] = panel(a, b, col, x + y, z)
    return img.tolist()


def panel(a, b, col, parity, z):
    """One recessed tech panel: black seam, a bevel lit on the edges facing the viewer (the far edge
    and the upper side), dark on the others, a dithered face, and a vent slot on alternate columns."""
    seam = 0.05 + 0.004*z
    if a < seam or b < seam or a > 1 - seam or b > 1 - seam: return 1
    bev = 0.17 + 0.006*z
    d = {"near": a, "far": 1 - a, "lo": b, "hi": 1 - b}
    edge, dist = min(d.items(), key=lambda kv: kv[1])
    if dist < bev: return 0 if edge in ("far", "hi") else 1
    if col % 2 and abs(a - 0.5) < 0.07 and 0.32 < b < 0.68: return 1     # vent slot
    return parity & 1                                                     # the face: 50% grey
