#!/usr/bin/env python3
"""Torus knots: the float model (precalculated frames, shown XOR-filled on the calculator).

A white tube on black, crossings parted by black outlines, black bands flowing along it. Each knot
(p, q) winds p times round the torus's axis and q times through its hole; it tumbles, then the tube
slides through itself into the next: trefoil (2,3), (2,5), (3,4), (3,5) and back to the trefoil.
"""
import math
import numpy as np

W, H = 96, 64
NT, NV = 1400, 40
PI = math.pi
KNOTS = [(2, 3), (2, 5), (3, 4), (3, 5)]
HOLD, MORPH = 30, 16                              # frames per knot: tumbling, then sliding into the next
END = len(KNOTS) * (HOLD + MORPH)


def smooth(t): t = min(max(t, 0.0), 1.0); return t * t * (3 - 2 * t)


def spine(p, q, t):
    """The torus knot (p, q) on a torus of radii 1.5, 0.75."""
    r = 1.5 + 0.75 * np.cos(q * t)
    return np.stack([r * np.cos(p * t), r * np.sin(p * t), 0.75 * np.sin(q * t)], -1)


def curve(f, t):
    k, g = divmod(f, HOLD + MORPH)
    A = spine(*KNOTS[k], t)
    if g < HOLD: return A
    B = spine(*KNOTS[(k + 1) % len(KNOTS)], t)
    s = smooth((g - HOLD) / MORPH)
    return (1 - s) * A + s * B


def rotation(f):
    """A slow tumble: about z, then tipped about x by a rocking angle."""
    a, b = 0.045 * f, 0.9 + 0.35 * math.sin(0.03 * f)
    ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
    Rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, cb, -sb], [0, sb, cb]])
    return Rx @ Rz


def tube(f, rad=0.21):
    t = np.linspace(0, 2 * PI, NT, endpoint=False)
    c = curve(f, t)
    T = np.roll(c, -1, 0) - np.roll(c, 1, 0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    ref = np.where(np.abs(T[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])
    N = np.cross(T, ref); N /= np.linalg.norm(N, axis=1, keepdims=True)
    B = np.cross(T, N)
    v = np.linspace(0, 2 * PI, NV, endpoint=False)
    P = c[:, None, :] + rad * (np.cos(v)[None, :, None] * N[:, None, :] + np.sin(v)[None, :, None] * B[:, None, :])
    return t, P


def frame(f, ss=3):
    """96x64 booleans, True = white (the tube); black background, outlines and bands."""
    t, P = tube(f)
    P = P @ rotation(f).T
    d = 7.0 + P[..., 1]
    foc = 40.0 * W / 96
    sx, sy = W / 2 + foc * 2.2 * P[..., 0] / d * 1.0, H / 2 - foc * 2.2 * P[..., 2] / d
    band = np.mod(t * 9 / (2 * PI)  - 0.12 * f, 1.0)[:, None] < 0.07     # bands flowing along
    col = np.broadcast_to(~band, P.shape[:2])
    HS, WS = H * ss, W * ss
    xi = np.floor(sx * ss).astype(int); yi = np.floor(sy * ss).astype(int)
    ok = (xi >= 0) & (xi < WS) & (yi >= 0) & (yi < HS)
    xi, yi, dd, cc = xi[ok], yi[ok], d[ok], col[ok]
    zb = np.full((HS, WS), np.inf); cb = np.zeros((HS, WS), bool)
    o = np.argsort(-dd)
    zb[yi[o], xi[o]] = dd[o]; cb[yi[o], xi[o]] = cc[o]
    for _ in range(2):                                                  # pinholes
        bg = np.isinf(zb)
        for dy, dx in ((0, 1), (1, 0)):
            a = np.roll(np.roll(zb, dy, 0), dx, 1); b = np.roll(np.roll(zb, -dy, 0), -dx, 1)
            with np.errstate(invalid="ignore"):
                fill = bg & ~np.isinf(a) & ~np.isinf(b) & (np.abs(a - b) < 0.2)
            zb[fill] = np.minimum(a, b)[fill]; cb[fill] = np.roll(np.roll(cb, dy, 0), dx, 1)[fill]
    img = cb.reshape(H, ss, W, ss).mean((1, 3)) > 0.5
    surf = (~np.isinf(zb)).reshape(H, ss, W, ss).mean((1, 3)) > 0.45
    z = np.where(np.isinf(zb), 99.0, zb).reshape(H, ss, W, ss).min((1, 3))
    edge = np.zeros_like(surf)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):                  # the far tube at a crossing: outlined
        nz = np.roll(np.roll(z, dy, 0), dx, 1)
        edge |= surf & (z - nz > 0.35)
    return surf & img & ~edge


def xor_cost(img):
    b = np.packbits(img.reshape(8, 8, W).transpose(0, 2, 1), axis=2)[..., 0]
    e = b ^ np.concatenate([np.zeros((8, 1), np.uint8), b[:, :-1]], 1)
    return int((e != 0).sum())


if __name__ == "__main__":
    import sys
    from PIL import Image
    frs = [frame(f) for f in range(END)]
    cost = [xor_cost(f) for f in frs]
    print(END, "frames; edge bytes per frame: mean", round(sum(cost) / len(cost)), "max", max(cost), "total", sum(cost))
    out = sys.argv[1] if len(sys.argv) > 1 else "knot-model.gif"
    ims = [Image.fromarray(np.where(f, 255, 0).astype(np.uint8)).resize((288, 192), Image.NEAREST) for f in frs]
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=100, loop=0)
    cols = 10; sel = frs[::max(1, len(frs) // 40)][:40]; rows = (len(sel) + cols - 1) // cols
    sheet = Image.new("L", (cols * 100, rows * 68), 128)
    for i, f in enumerate(sel):
        sheet.paste(Image.fromarray(np.where(f, 255, 0).astype(np.uint8)), ((i % cols) * 100 + 2, (i // cols) * 68 + 2))
    sheet.resize((cols * 200, rows * 136), Image.NEAREST).save(out.replace(".gif", ".png"))
