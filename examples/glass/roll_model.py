"""Glass ball rolling across a checkerboard, worked out live: the picture model.

The ball rolls left and right at a fixed depth, one pixel a frame. A check is
exactly 8 pixels wide at the ball's depth, so one pixel of travel is 1/8 of a
check. Through the ball, each screen pixel sees a floor point at a fixed
offset from the ball (traced once with the ball in the middle). As the ball
moves, that floor point moves with it, so the pixel's colour only needs

    black = bit 3 of (U + pos)  XOR  Vb

where U = floor(8 u) mod 16 (u: the floor point's x in checks, ball in the
middle) and Vb is fixed per pixel. U is stored as 4 bit planes; the player adds
pos to all of them at once with the byte-wise AND, OR and XOR array ops (bit 0..2
build the carry, bit 3 takes it). Nothing else of the ball is stored as a
picture: only per-pixel masks (where the floor shows, black ring, shadow).

frame(pos) -> 64 x 96 array, 1 = black.
"""
import math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import glass as G

W, H = 96, 63
EYE, PITCH, FOV = (0.0, 3.5, -5.0), -25.0, 50.0
RAD, ZB = 1.25, 1.2                        # ball radius, depth of its centre
IOR, RIM = 1.5, .97
F = (W / 2) / math.tan(math.radians(FOV / 2))
CP, SP = math.cos(math.radians(PITCH)), math.sin(math.radians(PITCH))
ZC = (RAD - EYE[1]) * SP + (ZB - EYE[2]) * CP          # camera depth of the ball's centre
K = F / ZC                                              # pixels per world unit there
CHECK = 8 / K                                           # a check is 8 pixels at the ball's depth
XOFF = CHECK / 2
TABLE = 6.0
L = (0.0, 1.0, 0.55); _n = math.sqrt(sum(v * v for v in L)); SHADOW = tuple(v / _n for v in L)
X0 = 0                                                  # box's left column at pos 0
BW, BAND0, NB = 48, 0, 8                                # box: 48 columns, all 8 bands
NPOS = W - BW - 2 * X0 + 1                              # positions 0..NPOS-1
BX0 = ((X0 + BW / 2) - W / 2) / K                      # ball x at pos 0: box centred on the ball


def ray(i, j):
    x = (i + .5 - W / 2) / F; y = (H / 2 - (j + .5)) / F
    return G.norm((x, y * CP + SP, CP - y * SP))


def dither(i, j): return (i + j) % 2


def in_shadow(x, z, cx):
    oc = (x - cx, -RAD, z - ZB); b = G.dot(oc, SHADOW); e = G.dot(oc, oc) - RAD * RAD
    return b < 0 and b * b - e > 0


def board(i, j):
    """Floor without the ball: 1 = black."""
    d = ray(i, j)
    if d[1] >= 0: return 0
    t = -EYE[1] / d[1]; x, z = EYE[0] + t * d[0], EYE[2] + t * d[2]
    if x * x + z * z > TABLE * TABLE: return 1
    return 1 - (math.floor((x + XOFF) / CHECK) + math.floor(z / CHECK)) % 2


def ball_pixel(i, j, cx):
    """With the ball centred at x = cx: None (misses the ball), ('K', black), ('W',) white,
    or ('F', x, z) the floor point seen."""
    c = (cx, RAD, ZB); d = ray(i, j)
    oc = G.sub(EYE, c); b = G.dot(oc, d); e = G.dot(oc, oc) - RAD * RAD; disc = b * b - e
    if disc <= 0 or b > 0: return None
    t = -b - math.sqrt(disc); q = G.mad(EYE, d, t); n = G.norm(G.sub(q, c))
    if -G.dot(d, n) < math.sqrt(1 - RIM * RIM): return ('K', 1)
    d2 = G.refract(d, n, 1 / IOR)
    t2 = -2 * G.dot(G.sub(q, c), d2); q2 = G.mad(q, d2, t2); n2 = G.norm(G.sub(q2, c))
    d3 = G.refract(d2, tuple(-v for v in n2), IOR)
    if d3 is None: return ('K', 1)
    if d3[1] >= 0: return ('K', 0)                         # sky: white
    t3 = -q2[1] / d3[1]
    return ('F', q2[0] + t3 * d3[0], q2[2] + t3 * d3[2])


def masks():
    """Per box pixel (row y 0..63, box column c 0..BW-1), with the ball at pos 0:
    U (0..15), A (floor shows), VB (black when bit 3 of U + pos is 0... folded), M (ball), K (black),
    S0/S1 (shadow dither bits for even / odd pos)."""
    sh = (8 * NB, BW)
    U = np.zeros(sh, np.uint8); A = np.zeros(sh, np.uint8); VB = np.zeros(sh, np.uint8)
    M = np.zeros(sh, np.uint8); KK = np.zeros(sh, np.uint8); SH = np.zeros(sh, np.uint8)
    for r in range(8 * NB):
        j = 8 * BAND0 + r
        for c in range(BW):
            i = X0 + c
            p = ball_pixel(i, j, BX0) if j < H else None
            if p is None:
                if j >= H: continue
                d = ray(i, j)
                if d[1] < 0:
                    t = -EYE[1] / d[1]; x, z = EYE[0] + t * d[0], EYE[2] + t * d[2]
                    if in_shadow(x, z, BX0): SH[r, c] = 1          # white checks here get the dither
                continue
            M[r, c] = 1
            if p[0] == 'K': KK[r, c] = p[1]; continue
            x, z = p[1], p[2]
            U[r, c] = math.floor(8 * (x + XOFF) / CHECK) % 16       # eighths of a check: one pixel of travel
            A[r, c] = 1
            VB[r, c] = 1 - math.floor(z / CHECK) % 2           # black = bit 3 of (U + pos + 8 * fx) ^ VB
            if in_shadow(x, z, BX0): SH[r, c] = 1
    return dict(U=U, A=A, VB=VB, M=M, K=KK, SH=SH)


_bg = None
def background():
    global _bg
    if _bg is None:
        _bg = np.zeros((64, 96), np.uint8)
        for j in range(H):
            for i in range(W): _bg[j, i] = board(i, j)
    return _bg


def frame(pos, mk=None, bg=None):
    mk = masks() if mk is None else mk
    img = (background() if bg is None else bg).copy()
    x0 = X0 + pos
    rows = slice(8 * BAND0, 8 * BAND0 + 8 * NB)
    sub = img[rows, x0:x0 + BW]
    cols = np.arange(BW)[None, :] + x0; rr = np.arange(8 * NB)[:, None] + 8 * BAND0
    D = ((cols + rr) % 2).astype(np.uint8)
    blk = (((mk['U'].astype(int) + pos) >> 3) & 1).astype(np.uint8) ^ mk['VB']
    out = (sub & (1 - mk['M'])) | (blk & mk['A']) | mk['K'] | (mk['SH'] & D)
    out[rr[:, 0] >= H] = 0
    img[rows, x0:x0 + BW] = out
    return img


if __name__ == "__main__":
    from PIL import Image
    mk = masks()
    ims = [frame(p, mk) for p in (0, NPOS // 2, NPOS - 1)]
    out = np.hstack([np.pad(1 - i, 2, constant_values=0) for i in ims]) * 255
    Image.fromarray(out.astype(np.uint8)).resize((out.shape[1] * 4, out.shape[0] * 4), Image.NEAREST).save(
        os.environ.get("OUT", "/tmp/roll-model.png"))
    print("K", K, "CHECK", CHECK, "BX0", BX0, "NPOS", NPOS)
