#!/usr/bin/env python3
"""A checkered Moebius strip turning in the background, a Klein bottle tumbling in front: the float model.

Background: a Moebius strip, C(phi) = R (cos phi, sin phi, 0), its width along d = cos(phi/2) radial + sin(phi/2) z,
checkered NA cells along by NB across (NA + NB odd, so the checks meet themselves after the half twist). It stays
put while its checks run along it half a cell a frame: after two cells the picture repeats, so the background is a
four-frame cycle, stored and looped. Per frame only the bottle is stored: its difference from that background. Foreground: examples/klein's bottle, banded (rings round its axis), tumbling (two axes, whole turns
over the loop), with a black outline and a one-pixel white halo round its silhouette to lift it off the background. Both are point-splatted
into a supersampled z-buffer, each as its own layer.

    python3 examples/mobius/model.py        # mobius-model.gif, mobius-model.png and the edge-flag cost per frame
"""
import math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, "klein"))
import klein as K

W, H, PI = 96, 64, math.pi
NFR = 64                          # frames in the loop: what fits the ROM
BGN = 4                           # the background's cycle: stored, looped
NA, NB = 41, 6                    # the strip's checks: along, across (NA + NB odd)


def rot(yaw, pitch, roll):
    cy, sy, cp, sp, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Ry = np.array([[cr, 0, sr], [0, 1, 0], [-sr, 0, cr]])
    return Rx @ Rz @ Ry


def screen(P, zoom):
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    d = 5.0 - y
    fl = 80.0 * zoom
    return W / 2 + fl * x / d, H / 2 - fl * z / d, d


NBAND = 40                        # the bottle's bands, along its length
MINBAND = 1.5                     # a band narrower than this on screen is drawn white (stripes stay clean finer than checks)
BGZOOM = 2.3                      # the strip's scale: it still overflows the screen a little
MINCELL = 2.5                     # a check smaller than this on screen (either way) is drawn white: no noise


def mobius(f, zoom=None, nu=1800, nv=120):
    zoom = zoom or BGZOOM
    phi = np.linspace(0, 2 * PI, nu, endpoint=False)[:, None]
    s = np.linspace(-1, 1, nv)[None, :]
    R, w = 1.0, 0.5
    a = phi + 0.3                                  # fixed: the strip stays put, its checks move
    d = np.stack([np.cos(phi / 2) * np.cos(a), np.cos(phi / 2) * np.sin(a), np.sin(phi / 2) * np.ones_like(a)], -1)
    C = np.stack([R * np.cos(a), R * np.sin(a), np.zeros_like(a)], -1)
    P = C + (w * s)[..., None] * d
    P = P @ rot(0, 1.2, 0).T                       # nearly face-on
    i = np.floor(phi / (2 * PI) * NA + 0.5 * (f % BGN)).astype(int)   # half a cell a frame: 4 frames, 2 cells
    j = np.minimum(((s + 1) / 2 * NB).astype(int), NB - 1)
    chk = ((i + j) & 1) == 0
    # each check's size on screen, along and across (the grid's screen steps, scaled to a cell)
    sx, sy, _ = screen(P, zoom)
    da = np.hypot(np.gradient(sx, axis=0), np.gradient(sy, axis=0)) * (nu / NA)
    dc = np.hypot(np.gradient(sx, axis=1), np.gradient(sy, axis=1)) * ((nv - 1) / NB)
    col = np.where((da < MINCELL) | (dc < MINCELL), False, chk)
    return P, col


def keys():
    """examples/klein's key circles (x, z, r, theta), with a rounder curl at the bottom: the stem flares inside the body
    and turns over a lip well clear of the body's wall (klein's lip is nearly flat, its sheets almost touching)."""
    k = K.klein_keys()[:13]                        # base .. in through the wall, to the middle
    return k + [
        (0.00, -0.95, 0.45, 3.14),                 # down the middle
        (0.00, -1.22, 0.60, 3.14),                 # flaring
        (0.00, -1.42, 0.78, 3.14),                 # the lip's bottom
        (0.00, -1.32, 0.93, 3.14),                 # turning up outside, into the base
    ]


def shape(u):
    x, z, r, th = K.spline(keys(), u)
    return np.stack([x, np.zeros_like(u), z], -1), r, th


def bottle(f, nu=1200, nv=320):
    """Dense enough that the widest part (the body) has no gaps between its points: its back wall must not show
    through its front."""
    u = np.linspace(0, 1, nu)[:, None]
    v = np.linspace(0, 2 * PI, nv, endpoint=False)[None, :]
    C, r, th = shape(u[:, 0])
    e1 = np.stack([np.cos(th), np.zeros_like(th), -np.sin(th)], -1)
    ey = np.array([0.0, 1.0, 0.0])
    P = C[:, None, :] + r[:, None, None] * (np.cos(v)[..., None] * e1[:, None, :] + np.sin(v)[..., None] * ey)
    P = (P - [0.95, 0, 0.2]) * 0.5                 # centred, about two thirds of the screen's height
    t = 2 * PI * f / NFR
    P = P @ rot(t, 0.5 + 2 * PI * f / NFR, 2 * t).T   # tumbling: whole turns in three axes over the loop
    band = (np.floor(u * NBAND).astype(int) & 1) == 0                      # rings round the tube's axis
    band = np.broadcast_to(band, P.shape[:2])
    sx, sy, _ = screen(P, 1.5)
    da = np.hypot(np.gradient(sx, axis=0), np.gradient(sy, axis=0)) * (P.shape[0] / NBAND)   # a band's width
    col = np.where(da < MINBAND, False, band)
    return P, col


def splat(P, col, ss, zoom):
    sx, sy, d = screen(P, zoom)
    HS, WS = H * ss, W * ss
    xi = np.floor(sx * ss).astype(int).ravel(); yi = np.floor(sy * ss).astype(int).ravel()
    dd, cc = d.ravel(), np.asarray(col).ravel()
    ok = (xi >= 0) & (xi < WS) & (yi >= 0) & (yi < HS)
    xi, yi, dd, cc = xi[ok], yi[ok], dd[ok], cc[ok]
    zb = np.full((HS, WS), np.inf); cb = np.zeros((HS, WS), bool)
    o = np.argsort(-dd); zb[yi[o], xi[o]] = dd[o]; cb[yi[o], xi[o]] = cc[o]
    for _ in range(2):                              # close pinholes between splats
        bg = np.isinf(zb)
        for dy, dx in ((0, 1), (1, 0)):
            a = np.roll(np.roll(zb, dy, 0), dx, 1); b = np.roll(np.roll(zb, -dy, 0), -dx, 1)
            with np.errstate(invalid="ignore"):
                fill = bg & ~np.isinf(a) & ~np.isinf(b) & (np.abs(a - b) < 0.3)
            zb[fill] = np.minimum(a, b)[fill]; cb[fill] = np.roll(np.roll(cb, dy, 0), dx, 1)[fill]
    img = cb.reshape(H, ss, W, ss).mean((1, 3)) > 0.5
    surf = (~np.isinf(zb)).reshape(H, ss, W, ss).mean((1, 3)) > 0.4
    z = np.where(np.isinf(zb), 99.0, zb).reshape(H, ss, W, ss).min((1, 3))
    edge = np.zeros_like(surf)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        nb = np.roll(np.roll(surf, dy, 0), dx, 1); nz = np.roll(np.roll(z, dy, 0), dx, 1)
        edge |= surf & (~nb | (nz - z > 0.5))
    return np.where(surf, img | edge, False), surf


def dilate(m):
    out = m.copy()
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        out |= np.roll(np.roll(m, dy, 0), dx, 1)
    return out


def frame(f, ss=3):
    bg, _ = splat(*mobius(f), ss, BGZOOM)             # the strip overflows the screen
    fg, fs = splat(*bottle(f), ss, 1.5)
    ring = dilate(fs) & ~fs                        # a black outline round the bottle,
    halo = dilate(dilate(fs)) & ~dilate(fs)        # then one pixel of white
    return despeckle(np.where(fs, fg, np.where(ring, True, np.where(halo, False, bg))))


def despeckle(img, passes=2):
    """No dithering: a pixel unlike all four of its neighbours takes their colour."""
    img = img.copy()
    for _ in range(passes):
        p = np.pad(img, 1, mode="edge")
        nb = [p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]]
        lone = np.logical_and.reduce([n != img for n in nb])
        img[lone] = ~img[lone]
    return img


def xor_cost(img):
    """Edge-flag bytes for an XOR fill along the rows: per band, the column bytes that differ from their left."""
    b = np.packbits(img.reshape(8, 8, W).transpose(0, 2, 1), axis=2)[..., 0]
    e = b ^ np.concatenate([np.zeros((8, 1), np.uint8), b[:, :-1]], 1)
    return int((e != 0).sum())


if __name__ == "__main__":
    from PIL import Image
    frs = [frame(f) for f in range(NFR)]
    cost = [xor_cost(f) for f in frs]
    bgs = [despeckle(splat(*mobius(k), 3, BGZOOM)[0]) for k in range(BGN)]
    assert (despeckle(splat(*mobius(BGN), 3, BGZOOM)[0]) == bgs[0]).all(), "the background's cycle does not close"
    dc = [xor_cost(fr ^ bgs[f % BGN]) for f, fr in enumerate(frs)]
    print(f"{NFR} frames; background: {BGN} frames, {sum(xor_cost(b) for b in bgs)} edge-flag bytes in all; "
          f"the bottle's difference per frame: mean {sum(dc) / NFR:.0f}, max {max(dc)} edge-flag bytes "
          f"({sum(dc)} for the loop); whole frames would be {sum(cost) / NFR:.0f}")
    ims = [Image.fromarray(np.where(f, 0, 255).astype(np.uint8)).resize((288, 192), Image.NEAREST) for f in frs]
    ims[0].save(os.path.join(HERE, "mobius-model.gif"), save_all=True, append_images=ims[1:], duration=100, loop=0)
    cols = 8; sel = frs[::12]
    sheet = Image.new("L", (cols * 100, 68 * ((len(sel) + cols - 1) // cols)), 128)
    for i, f in enumerate(sel):
        sheet.paste(Image.fromarray(np.where(f, 0, 255).astype(np.uint8)), ((i % cols) * 100 + 2, (i // cols) * 68 + 2))
    sheet.resize((sheet.width * 2, sheet.height * 2), Image.NEAREST).save(os.path.join(HERE, "mobius-model.png"))
