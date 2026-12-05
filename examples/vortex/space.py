"""The star-field background for game.py: 4 looping frames, W x 64, rows of 0/1 (1 = black).

A classic starship star field around a black sun: at the vanishing point a black shadow in a thin
white photon ring, lensed light, and a tilted accretion disc whose bands pulse outward. Stars stream
out from behind it (none drawn over the sun or its disc), dim pinpoints far away, growing into short
streaks as they rush past. Each ray carries a string of stars evenly spaced QS in
depth; they move QS/4 a frame, so each takes a small step outward and the next along takes its
place after 4 frames: 4 frames loop. Left-right symmetric (the frames are stored mirrored).
"""
import numpy as np

CX, CY = 80, 31.5                 # vanishing point (the gate tracks it)
FOCAL = 34
QS = 2.0                          # star spacing in depth along a ray
ZMAX = 10
NSTARS = 75


BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5)/16


def clear(px, py):
    """True where a star may be drawn: outside the black sun and its disc."""
    return np.hypot(px - CX, (py - CY)/0.32) > 27 and np.hypot(px - CX, (py - CY)*1.25) > 16


def frame(f, W=160):
    img = np.ones((64, W), dtype=int)
    # the black sun: a shadow inside a thin white photon ring, lensed light over it, and a tilted
    # accretion disc whose bright bands fall inward
    y, x = np.mgrid[0:64, 0:W].astype(float)
    dx, dy = x - CX + 0.5, y - CY
    e = np.hypot(dx, dy/0.32)
    disc = np.clip(1 - np.abs(e - 17)/9, 0, 1)*(0.55 + 0.45*np.cos(2*np.pi*(e/5 - f/4)))
    r = np.hypot(dx, dy*1.25)
    halo = np.clip(1 - np.abs(r - 9.5)/5, 0, 1)*0.7
    b = np.clip(1.5*np.maximum(disc, halo), 0, 1)
    img = np.where(b > BAYER[y.astype(int) % 4, x.astype(int) % 4], 0, img)
    img = np.where(np.abs(r - 7.2) < 0.7, 0, img)
    img = np.where(r < 6.5, 1, img)
    rng = np.random.default_rng(21)
    for _ in range(NSTARS):
        sx, sy, z0 = rng.uniform(-5, 5), rng.uniform(-2.5, 2.5), rng.uniform(0, QS)
        if abs(sx) < 0.25 and abs(sy) < 0.25: continue        # keep the very centre clear
        for k in range(int(ZMAX/QS) + 1):
            z = z0 + k*QS - QS*f/4 + 0.4
            if z <= 0.4: continue
            px, py = CX + FOCAL*sx/z, CY + FOCAL*sy/z
            if not (0 <= px < W and 0 <= py < 64) or not clear(px, py): continue
            if z > 6 and (int(px)*7 + int(py)*3 + k) % 3: continue   # far: dim, most dropped
            img[int(py), int(px)] = 0
            n = int(4/z)                                      # streak length grows as it nears
            if n:
                tx, ty = CX + FOCAL*sx/(z + 0.25*n), CY + FOCAL*sy/(z + 0.25*n)
                for t in np.linspace(0, 1, 2*n + 2):
                    qx, qy = int(px + (tx - px)*t), int(py + (ty - py)*t)
                    if 0 <= qx < W and 0 <= qy < 64 and clear(qx, qy): img[qy, qx] = 0
    return img.tolist()
