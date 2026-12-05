"""The star-field background for game.py: 4 looping frames, W x 64, rows of 0/1 (1 = black).

A classic starship star field: stars stream out from the vanishing point, dim pinpoints far away,
growing into short streaks as they rush past. Each ray carries a string of stars evenly spaced QS in
depth; they move QS/4 a frame, so each takes a small step outward and the next along takes its
place after 4 frames: 4 frames loop. Left-right symmetric (the frames are stored mirrored).
"""
import numpy as np

CX, CY = 80, 31.5                 # vanishing point (the gate tracks it)
FOCAL = 34
QS = 2.0                          # star spacing in depth along a ray
ZMAX = 10
NSTARS = 75


def frame(f, W=160):
    img = np.ones((64, W), dtype=int)
    rng = np.random.default_rng(21)
    for _ in range(NSTARS):
        sx, sy, z0 = rng.uniform(-5, 5), rng.uniform(-2.5, 2.5), rng.uniform(0, QS)
        if abs(sx) < 0.25 and abs(sy) < 0.25: continue        # keep the very centre clear
        for k in range(int(ZMAX/QS) + 1):
            z = z0 + k*QS - QS*f/4 + 0.4
            if z <= 0.4: continue
            px, py = CX + FOCAL*sx/z, CY + FOCAL*sy/z
            if not (0 <= px < W and 0 <= py < 64): continue
            if z > 6 and (int(px)*7 + int(py)*3 + k) % 3: continue   # far: dim, most dropped
            img[int(py), int(px)] = 0
            n = int(4/z)                                      # streak length grows as it nears
            if n:
                tx, ty = CX + FOCAL*sx/(z + 0.25*n), CY + FOCAL*sy/(z + 0.25*n)
                for t in np.linspace(0, 1, 2*n + 2):
                    qx, qy = int(px + (tx - px)*t), int(py + (ty - py)*t)
                    if 0 <= qx < W and 0 <= qy < 64: img[qy, qx] = 0
    return img.tolist()
