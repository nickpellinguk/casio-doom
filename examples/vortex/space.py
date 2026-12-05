"""The deep-space background for game.py: 4 looping frames, W x 64, rows of 0/1 (1 = black).

Beyond the vortex: a singularity at the vanishing point (a black shadow ringed by a thin white photon
ring, inside a tilted, dithered accretion disc), stars streaming out toward the viewer, and jagged
debris tumbling a quarter turn a frame, lit from the upper left. Stars move a quarter of their depth
period a frame, so 4 frames loop. Drawn left-right symmetric (the frames are stored mirrored).
"""
import numpy as np

CX, CY = 80, 31.5                 # the singularity: the vanishing point the gate tracks
FOCAL = 40
PZ = 8.0                          # star depth period
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5)/16
# debris on the left half: (centre x, centre y, radius, phase, spin direction)
ROCKS = [(22, 14, 9, 0.4, 1), (52, 50, 6, 2.1, -1), (12, 44, 5, 4.0, 1), (60, 9, 4, 1.2, -1)]


def frame(f, W=160):
    y, x = np.mgrid[0:64, 0:W].astype(float)
    img = np.ones((64, W), dtype=int)
    bay = BAYER[y.astype(int) % 4, x.astype(int) % 4]

    # stars streaming outward
    rng = np.random.default_rng(11)
    for _ in range(140):
        sx, sy, sz = rng.uniform(-6, 6), rng.uniform(-3, 3), rng.uniform(0, PZ)
        for back in (0.0, 0.5):                                # a short trail behind each near star
            z = (sz - PZ*f/4) % PZ + 0.6 + back
            px, py = int(round(CX + FOCAL*sx/z)), int(round(CY + FOCAL*sy/z/1.25))
            if 0 <= px < W and 0 <= py < 64 and (back == 0 or z < 3.5): img[py, px] = 0

    # the accretion disc, tilted: an ellipse of brightness around the centre
    dx, dy = x - CX + 0.5, y - CY
    e = np.hypot(dx/1.0, dy/0.32)                              # tilted disc, seen nearly edge-on
    disc = np.clip(1 - np.abs(e - 17)/9, 0, 1)*(0.6 + 0.4*np.cos(np.arctan2(dy, dx)*2 + np.pi*f/2))
    r = np.hypot(dx, dy*1.25)
    halo = np.clip(1 - np.abs(r - 9.5)/5, 0, 1)*0.7             # lensed light wrapped over the top
    b = np.clip(1.5*np.maximum(disc, halo), 0, 1)
    img = np.where(b > bay, 0, img)
    img = np.where(np.abs(r - 7.2) < 0.7, 0, img)              # the photon ring
    img = np.where(r < 6.5, 1, img)                            # the shadow

    # tumbling debris, left half (mirrored by storage)
    for cx, cy, rad, ph, spin in ROCKS:
        ang = spin*np.pi/2*f + ph
        squash = 0.65 + 0.35*np.cos(np.pi/2*f + ph)            # tumbling end over end
        rx, ry = x - cx, y - cy
        c, s = np.cos(ang), np.sin(ang)
        u, v = c*rx + s*ry, (-s*rx + c*ry)/squash
        phi = np.arctan2(v, u)
        edge = rad*(1 + 0.22*np.sin(3*phi + ph) + 0.12*np.sin(5*phi + 2*ph) + 0.08*np.sin(9*phi))
        rr = np.hypot(u, v)
        inside = rr < edge
        lit = np.clip(0.5 - 0.55*(rx + ry)/(rad*1.4), 0, 1)     # light from the upper left
        rock = np.where(rr > edge - 1.1, 0, (np.clip(1.6*lit - 0.2, 0, 1) < bay).astype(int))
        img = np.where(inside & (x < W/2), rock, img)
    return img.tolist()
