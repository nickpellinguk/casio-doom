"""Binface Karate sprites for the calculator: every pose of every fighter as a masked column sprite.

Fighters stand on the floor, so each pose sits at a fixed height: a sprite column is whole LCD band
bytes (8 rows each), no shifting needed. A frame is drawn by each fighter's routine in model.py /
slug.py at a known column, on a white and on a black background; where the two agree the sprite
covers the pixel (mask), and the white-background picture gives the ink.

Frame format (ROM): dx (signed byte: left column relative to the fighter's x), width, first band,
band count, then for each column: count mask bytes (1 = keep the background), count ink bytes.
"""
import numpy as np
import model as M, heads as Hd, slug as SL

H, W = M.H, M.W
POSES = ["stand", "walk1", "walk2", "punch", "high", "low", "block", "hit", "spin", "down"]
CAST = ["COUNT", "TORY BOY", "BORIS", "ANDY", "NIGEL"]
X0 = 48                                       # the fighter's x while capturing


def draw(img, who, pose, x=X0):
    if who == "COUNT": M.fighter(img, x, pose, 1, M.BIN, cape=True, armour=True)
    elif who == "NIGEL": SL.draw(img, x, pose, -1)
    else: M.fighter(img, x, pose, -1, Hd.OPPONENTS[who], dims=M.FAT, fat=True)


def capture(who, pose):
    a = np.zeros((H, W), bool); b = np.ones((H, W), bool)
    draw(a, who, pose); draw(b, who, pose)
    cover = a == b
    ink = a & cover
    return cover, ink


def band_byte(col, band):
    """8 rows of one column as an LCD band byte (row 8*band + r -> bit r, as model.B.to_bytes)."""
    v = 0
    for r in range(8):
        if col[8 * band + r]: v |= 1 << r
    return v


def frame(who, pose):
    cover, ink = capture(who, pose)
    xs = np.nonzero(cover.any(0))[0]; ys = np.nonzero(cover.any(1))[0]
    x0, x1 = int(xs[0]), int(xs[-1]); b0, b1 = int(ys[0]) // 8, int(ys[-1]) // 8
    data = bytearray([(x0 - X0) & 0xFF, x1 - x0 + 1, b0, b1 - b0 + 1])
    for x in range(x0, x1 + 1):
        data += bytes(~band_byte(cover[:, x], b) & 0xFF for b in range(b0, b1 + 1))
        data += bytes(band_byte(ink[:, x], b) for b in range(b0, b1 + 1))
    return bytes(data)


def all_frames():
    return {(who, pose): frame(who, pose) for who in CAST for pose in POSES}


def blit(img, data, x):
    """The calculator's blit, in Python: draw frame data with the fighter at column x."""
    dx = data[0] - 256 if data[0] > 127 else data[0]
    w, b0, nb = data[1], data[2], data[3]
    p = 4
    for c in range(w):
        mask, ink = data[p:p + nb], data[p + nb:p + 2 * nb]; p += 2 * nb
        sx = x + dx + c
        if not 0 <= sx < W: continue
        for k in range(nb):
            for r in range(8):
                y = 8 * (b0 + k) + r
                if not mask[k] >> r & 1: img[y, sx] = bool(ink[k] >> r & 1)


if __name__ == "__main__":
    fr = all_frames()
    for who in CAST:
        n = sum(len(fr[who, p]) for p in POSES)
        print(f"{who:9s} {n:5d} bytes")
    print(f"total {sum(len(v) for v in fr.values())} bytes")
    # check the blit reproduces the drawing
    for (who, pose), d in fr.items():
        a = np.zeros((H, W), bool); draw(a, who, pose)
        b = np.zeros((H, W), bool); blit(b, d, X0)
        assert (a == b).all(), (who, pose)
    print("blits exact")
