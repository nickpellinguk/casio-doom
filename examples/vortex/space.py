"""The deep-space background for game.py: 4 looping frames, W x 64, rows of 0/1 (1 = black).

Beyond the vortex: a singularity at the vanishing point (a black shadow ringed by a thin white photon
ring, inside a tilted, dithered accretion disc), stars streaming out toward the viewer, and jagged
debris flying out at the viewer, tumbling a quarter turn a frame, lit from the upper left. Each ray
carries a string of stars (or rocks) evenly spaced in depth, moving a quarter of the spacing a frame,
so everything streams outward in small steps and 4 frames loop. The disc's bands fall inward. Drawn left-right symmetric (the frames are stored mirrored).
"""
import numpy as np

CX, CY = 80, 31.5                 # the singularity: the vanishing point the gate tracks
FOCAL = 40
QS = 1.6                          # star spacing in depth along each ray
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5)/16
# debris rays on the left half
ROCKS = [(-2.6, -1.4, 1.0, 0.4, 1), (-0.9, 1.6, 2.2, 2.1, -1), (-3.2, 1.0, 3.1, 4.0, 1)]   # (x, y, depth, phase, spin)
QR = 3.6                          # debris spacing in depth along each ray


def frame(f, W=160):
    y, x = np.mgrid[0:64, 0:W].astype(float)
    img = np.ones((64, W), dtype=int)
    bay = BAYER[y.astype(int) % 4, x.astype(int) % 4]

    # stars streaming outward: each ray carries a string of stars QS apart in depth, moving QS/4 a frame,
    # so every star takes a small step outward and the next one along takes its place after 4 frames
    rng = np.random.default_rng(11)
    for _ in range(70):
        sx, sy, z0 = rng.uniform(-6, 6), rng.uniform(-3, 3), rng.uniform(0, QS)
        for k in range(int(12/QS) + 1):
            z = z0 + k*QS - QS*f/4 + 0.5
            if z <= 0.5: continue
            px, py = CX + FOCAL*sx/z, CY + FOCAL*sy/z/1.25
            if 0 <= px < W and 0 <= py < 64:
                img[int(py), int(px)] = 0
                if z < 2.5:                                    # near: a short streak back toward the centre
                    tx, ty = CX + FOCAL*sx/(z + 0.35), CY + FOCAL*sy/(z + 0.35)/1.25
                    for t in np.linspace(0, 1, 6):
                        qx, qy = int(px + (tx - px)*t), int(py + (ty - py)*t)
                        if 0 <= qx < W and 0 <= qy < 64: img[qy, qx] = 0

    # the accretion disc, tilted: an ellipse of brightness around the centre
    dx, dy = x - CX + 0.5, y - CY
    e = np.hypot(dx/1.0, dy/0.32)                              # tilted disc, seen nearly edge-on
    disc = np.clip(1 - np.abs(e - 17)/9, 0, 1)*(0.55 + 0.45*np.cos(2*np.pi*(e/5 + f/4)))   # bands falling inward
    r = np.hypot(dx, dy*1.25)
    halo = np.clip(1 - np.abs(r - 9.5)/5, 0, 1)*0.7             # lensed light wrapped over the top
    b = np.clip(1.5*np.maximum(disc, halo), 0, 1)
    img = np.where(b > bay, 0, img)
    img = np.where(np.abs(r - 7.2) < 0.7, 0, img)              # the photon ring
    img = np.where(r < 6.5, 1, img)                            # the shadow

    # debris flying out along rays, a string per ray QR apart in depth, tumbling a quarter turn a frame
    for ax, ay, z0, ph, spin in ROCKS:
        for k in range(4):
            z = z0 + k*QR - QR*f/4
            if z < 0.8: continue
            cx, cy, rad = CX + FOCAL*ax/z, CY + FOCAL*ay/z/1.25, 13/z
            if rad < 0.8: continue
            ang = spin*np.pi/2*f + ph + k
            squash = 0.65 + 0.35*np.cos(np.pi/2*f + ph + k)
            rx, ry = x - cx, y - cy
            c, s_ = np.cos(ang), np.sin(ang)
            u, v = c*rx + s_*ry, (-s_*rx + c*ry)/squash
            phi = np.arctan2(v, u)
            edge = rad*(1 + 0.22*np.sin(3*phi + ph) + 0.12*np.sin(5*phi + 2*ph) + 0.08*np.sin(9*phi))
            rr = np.hypot(u, v)
            lit = np.clip(0.5 - 0.55*(rx + ry)/(rad*1.4), 0, 1)
            rock = np.where(rr > edge - 1.0, 0, (np.clip(1.6*lit - 0.2, 0, 1) < bay).astype(int))
            img = np.where((rr < edge) & (x < W/2), rock, img)
    return img.tolist()
