"""The land background for game.py: 4 looping frames, W x 64, rows of 0/1 (1 = black), ray-cast.

A wooded canyon. White sky over a vanishing point three-quarters of the way up the screen; a white
canyon floor between dark rock walls that rise above the eye, banded by a few white strata. Trees
stand in staggered rows either side of a clear flight lane: a black trunk and a round crown, black
with dithered white highlights on its lit side, and a shadow on the floor. Grass tufts dot the floor.
Everything is planted with period PZ along the canyon and moves PZ/4 a frame, so 4 frames loop.
Left-right symmetric about the centre.
"""
import numpy as np

HORIZON, FOCAL = 16, 56           # vanishing point row; pixels per unit at depth 1
CAM = 1.3                         # eye height above the floor
HALF = 3.6                        # canyon half-width
WALLH = 4.0                       # wall height
STRATA = (0.7, 1.6, 2.7)          # white lines along the walls (fixed)
PZ = 4.0                          # planting period along the canyon
ZFAR = 30
# trees: (x, z within the period); mirrored to -x
TREES = [(1.3, 0.0), (2.6, 0.6), (1.9, 2.0), (3.1, 2.5)]
TRUNK_R, TRUNK_H = 0.07, 0.75
CROWN_R, CROWN_Y = 0.48, 1.05
TUFTS = [(0.4, 1.0), (0.9, 3.1), (0.25, 2.6), (2.2, 3.6)]
LIGHT = np.array([-0.55, 0.7, -0.45]); LIGHT /= np.linalg.norm(LIGHT)
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5)/16


@np.errstate(invalid='ignore', divide='ignore')
def frame(f, W=160):
    shift = PZ*f/4
    ys, xs = np.mgrid[0:64, 0:W]
    u = (xs - W/2 + 0.5)/FOCAL
    v = (ys + 0.5 - HORIZON)/FOCAL                     # the ray: (u, -v, 1) per unit forward
    img = np.zeros((64, W), dtype=int)                 # white sky
    best = np.full((64, W), np.inf)

    def take(t, val):
        nonlocal best, img
        m = (t > 0.05) & (t < best)
        best = np.where(m, t, best); img = np.where(m, val, img)

    # floor: white, with tree shadows and grass tufts
    tf = np.where(v > 0, CAM/np.maximum(v, 1e-9), np.inf)
    px, pz = u*tf, tf + shift
    ok = np.abs(px) < HALF
    floor = np.zeros_like(img)
    zz = pz % PZ
    for tx, tz in TREES:
        for sx in (tx, -tx):
            for k in (-1, 0, 1):
                dz = zz - (tz + k*PZ) + 0.25
                floor |= (((px - sx - 0.2)/0.55)**2 + (dz/0.28)**2 < 1)
    for gx, gz in TUFTS:
        for sx in (gx, -gx):
            for k in (-1, 0, 1):
                floor |= (np.abs(px - sx) < 0.09) & (np.abs(zz - gz - k*PZ) < 0.03 + 0.012*tf)
    take(np.where(ok, tf, np.inf), floor.astype(int))

    # walls: dark rock, white strata, up to WALLH
    tw = HALF/np.maximum(np.abs(u), 1e-9)
    hw = CAM - v*tw
    wall = np.ones_like(img)
    for s in STRATA: wall = np.where(np.abs(hw - s) < 0.6*tw/FOCAL + 0.02, 0, wall)
    take(np.where((hw >= 0) & (hw <= WALLH), tw, np.inf), wall)

    # trees, every copy in view
    bay = BAYER[ys % 4, xs % 4]
    for tx, tz in TREES:
        for sx in (tx, -tx):
            for k in range(-1, int(ZFAR/PZ) + 2):
                cz = tz + k*PZ - shift
                if cz < 0.3 or cz > ZFAR: continue
                # trunk: vertical cylinder
                a = u*u + 1; b = -2*(u*sx + cz); c = sx*sx + cz*cz - TRUNK_R**2
                disc = b*b - 4*a*c
                t = np.where(disc >= 0, (-b - np.sqrt(np.maximum(disc, 0)))/(2*a), np.inf)
                hy = CAM - v*t
                take(np.where((hy >= 0) & (hy <= TRUNK_H + 0.2), t, np.inf), np.ones_like(img))
                # crown: sphere, shaded
                oy = CAM - CROWN_Y
                a = u*u + v*v + 1; b = 2*(-u*sx - v*oy - cz)
                c = sx*sx + oy*oy + cz*cz - CROWN_R**2
                disc = b*b - 4*a*c
                t = np.where(disc >= 0, (-b - np.sqrt(np.maximum(disc, 0)))/(2*a), np.inf)
                nx, ny, nz = (u*t - sx)/CROWN_R, (CAM - v*t - CROWN_Y)/CROWN_R, (t - cz)/CROWN_R
                lit = nx*LIGHT[0] + ny*LIGHT[1] + nz*LIGHT[2]
                crown = (lit*0.9 < bay).astype(int)                     # black, white where lit
                rim = (nz > -0.25)                                      # dark outline round the edge
                take(t, np.where(rim, 1, crown))
    far = (best > ZFAR) & (best < np.inf)
    img = np.where(far, 1, img)
    return img.tolist()
