"""Night city background: 4 looping frames, WIDE x 64, 1 = black.

Rendered WIDE = 128 columns so the player can pan a 96-column window up to +-MARGIN columns: a
small turn of the camera, for swerving round things in the road.

Driving down a canyon of towers at night. The walls are grids of windows, some lit (white); neon
signs jut out from the walls; the road is black with white dashes. Everything repeats with period
PZ along the street and moves PZ/4 a frame, so 4 frames loop. Left-right symmetric except for the
window pattern and the signs, which differ per side.
"""
import numpy as np

HORIZON, FOCAL = 22, 56
WIDE, MARGIN = 128, 16
CAM = 1.0                  # eye height
HALF = 2.0                 # street half-width (wall to wall)
PZ = 4.0
ZFAR = 40
WIN_Z, WIN_H = 0.5, 0.55   # window cell along the street, and up the wall
SIGNS = [(+1, 0.3, 1.4, 3.6), (-1, 2.3, 1.2, 3.0)]   # (side, z within period, bottom, top)
SIGN_OUT = 0.9             # how far a sign juts out from the wall


def lit(side, iz, iy):
    """Is the window lit? A fixed pseudo-random pattern, periodic along the street."""
    iz = iz % int(PZ/WIN_Z)
    h = (int(iz)*7919 + int(iy)*104729 + (side + 2)*1299709) * 2654435761 & 0xFFFFFFFF
    return ((h >> 3) % 7) < 3


def frame(f, W=WIDE, H=64):
    shift = PZ*f/4
    img = np.ones((H, W), int)                        # black sky
    best = np.full((H, W), np.inf)
    ys, xs = np.mgrid[0:H, 0:W]
    u = (xs + 0.5 - W/2)/FOCAL
    v = (ys + 0.5 - HORIZON)/FOCAL

    def take(t, val):
        nonlocal img, best
        m = (t > 0.05) & (t < best)
        best = np.where(m, t, best); img = np.where(m, val, img)

    # road: black, white centre dashes and kerb lines, faint wet sheen (sparse dots)
    with np.errstate(divide="ignore", invalid="ignore"):
        tf = np.where(v > 0, CAM/v, np.inf)
    x, z = u*tf, tf + shift
    road = np.ones_like(img)
    road[(np.abs(x) < 0.05) & ((z % PZ) < PZ*0.35)] = 0
    road[(np.abs(np.abs(x) - (HALF - 0.35)) < 0.04)] = 0
    take(np.where(np.abs(x) < HALF, tf, np.inf), road)

    # walls: window grid
    for side in (-1, 1):
        with np.errstate(divide="ignore", invalid="ignore"):
            tw = np.where(u*side > 0, HALF/np.abs(u), np.inf)
        hy = CAM - v*tw
        zw = tw + shift
        iz, iy = np.floor(zw/WIN_Z).astype(int), np.floor(hy/WIN_H).astype(int)
        fz, fy = (zw/WIN_Z) % 1, (hy/WIN_H) % 1
        win = (fz > 0.2) & (fz < 0.9) & (fy > 0.25) & (fy < 0.9) & (hy > 0.5)
        on = np.vectorize(lambda a, b: lit(side, a, b))(iz, iy)
        wall = np.where(win & on, 0, 1)
        # a white line along the wall's base and every 4th floor
        wall[(np.abs(hy - 0.05) < 0.6*tw/FOCAL)] = 0
        take(np.where(hy > -0.1, tw, np.inf), wall)

    # signs: vertical panels perpendicular to the street, white with black bars
    for side, sz, b, t in SIGNS:
        for k in range(-1, int(ZFAR/PZ) + 2):
            zc = sz + k*PZ - shift
            if zc < 0.3: continue
            sx = u*zc; sy = CAM - v*zc
            inside = (sx*side > HALF - SIGN_OUT) & (sx*side < HALF) & (sy > b) & (sy < t)
            band = ((sy - b)/(t - b)*6) % 1
            face = np.where((band > 0.25) & (band < 0.75) & (np.abs(sx*side - (HALF - SIGN_OUT/2)) < SIGN_OUT*0.3), 1, 0)
            edge = (np.abs(sy - b) < 1.2*zc/FOCAL) | (np.abs(sy - t) < 1.2*zc/FOCAL)
            take(np.where(inside, zc, np.inf), np.where(edge, 1, face))
    bay = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5)/16
    haze = bay[ys % 4, xs % 4] < 0.3*np.exp(-np.abs(ys + 0.5 - HORIZON)/6)          # a glow down the canyon
    img = np.where(best > ZFAR, np.where(haze, 0, 1), img)
    return img


if __name__ == "__main__":
    import sys
    from PIL import Image
    fr = [frame(f)[:, MARGIN:MARGIN + 96] for f in range(4)]
    out = sys.argv[1] if len(sys.argv) > 1 else "city-model.gif"
    ims = [Image.fromarray(np.where(f, 40, 200).astype(np.uint8)).resize((288, 192), Image.NEAREST) for f in fr]
    ims[0].save(out, save_all=True, append_images=(ims[1:] + ims)*4, duration=120, loop=0)
    wide = Image.fromarray(np.where(frame(0), 40, 200).astype(np.uint8)).resize((WIDE*3, 192), Image.NEAREST)
    wide.save(out.replace(".gif", "-wide.png"))


def window(img, pan):
    """The 96 columns on screen, panned -MARGIN..MARGIN (positive: looking right)."""
    return np.asarray(img)[:, MARGIN + pan:MARGIN + pan + 96]
