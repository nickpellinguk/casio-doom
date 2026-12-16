"""Brilliant-cut diamond over a checkerboard under a grid of lights, raytraced in numpy.

The stone is a convex polyhedron (57 facets plus a 32-sided girdle), so a ray meets it
by clipping against half-spaces. Inside, rays bounce with Fresnel weights and total
internal reflection; three refractive indices are averaged for a little fire.
"""
import numpy as np
from PIL import Image

G = 0.02                                           # half girdle thickness
TABLE = 0.53                                       # table half-width (girdle radius 1)
CROWN, PAV = np.radians(34.5), np.radians(40.75)


def plane(az, tilt, pt, up=True):
    """Facet plane at azimuth az, tilted tilt from horizontal, through point pt."""
    s, c = np.sin(tilt), np.cos(tilt)
    n = np.array([s * np.cos(az), c if up else -c, s * np.sin(az)])
    return n, n @ pt


def facets():
    P = []
    top = G + (1 - TABLE) * np.tan(CROWN)
    P.append((np.array([0., 1, 0]), top))                                   # table
    for k in range(8):
        a = k * np.pi / 4
        P.append(plane(a, CROWN, [np.cos(a), G, np.sin(a)]))              # bezels
        P.append(plane(a, PAV, [np.cos(a), -G, np.sin(a)], up=False))     # pavilion mains
        b = a + np.pi / 8; r = TABLE / np.cos(np.pi / 8)
        P.append(plane(b, np.radians(21), [r * np.cos(b), top, r * np.sin(b)]))   # stars
    for k in range(16):
        a = (k + .5) * np.pi / 8
        P.append(plane(a, np.radians(41), [np.cos(a), G, np.sin(a)]))     # upper girdle
        P.append(plane(a, np.radians(42.5), [np.cos(a), -G, np.sin(a)], up=False))  # lower girdle
    for k in range(32):
        a = k * np.pi / 16
        P.append((np.array([np.cos(a), 0, np.sin(a)]), 1.0))               # girdle
    N = np.array([p[0] for p in P], float)
    D = np.array([p[1] for p in P], float)
    return N / np.linalg.norm(N, axis=1, keepdims=True), D


FLOOR = -1.25
BOARD = 3.2


def env(o, d):
    """Radiance seen along rays that have left the stone."""
    out = np.full(len(d), 0.03)
    up = d[:, 1] > 1e-6
    t = (6.0 - o[up, 1]) / d[up, 1]                               # ceiling lights, 9x9 discs
    p = o[up] + t[:, None] * d[up]
    gx, gz = (p[:, 0] + 0.9) % 1.8 - 0.9, (p[:, 2] + 0.9) % 1.8 - 0.9
    lit = (gx * gx + gz * gz < 0.42 ** 2) & (np.abs(p[:, 0]) < 8.2) & (np.abs(p[:, 2]) < 8.2)
    out[np.where(up)[0][lit]] = 12.0
    dn = d[:, 1] < -1e-6
    t = (FLOOR - o[dn, 1]) / d[dn, 1]
    p = o[dn] + t[:, None] * d[dn]
    ch = ((np.floor(p[:, 0] / 0.5 + .5) + np.floor(p[:, 2] / 0.5 + .5)).astype(int) & 1)   # a square's middle at the centre
    on = np.hypot(p[:, 0], p[:, 2]) < BOARD                     # round board, black beyond
    out[dn] = np.where(on & (ch == 1), 1.0, 0.0)
    return out


def fresnel(ci, ct, n1, n2):
    rs = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)
    rp = (n1 * ct - n2 * ci) / (n1 * ct + n2 * ci)
    return 0.5 * (rs * rs + rp * rp)


def trace(o, d, N, D, ior, bounces=10, ids=None):
    col = np.zeros(len(d))
    den = d @ N.T
    num = D[None] - o @ N.T
    with np.errstate(divide="ignore", invalid="ignore"):
        tt = num / den
    tin = np.where(den < 0, tt, -np.inf).max(1)
    tout = np.where(den > 0, tt, np.inf).min(1)
    par_out = ((den >= 0) & (num < 0)).any(1)
    hit = (tin < tout) & (tin > 0) & ~par_out
    col[~hit] = env(o[~hit], d[~hit])
    idx = np.where(hit)[0]
    o, d = o[idx], d[idx]
    face = np.where(den[idx] < 0, tt[idx], -np.inf).argmax(1)
    if ids is not None: ids[idx] = face
    n = N[face]
    p = o + tin[idx, None] * d
    ci = -(d * n).sum(1)
    eta = 1 / ior
    ct = np.sqrt(1 - eta * eta * (1 - ci * ci))
    R = fresnel(ci, ct, 1.0, ior)
    col[idx] += R * env(p, d + 2 * ci[:, None] * n)
    w = 1 - R
    d = eta * d + (eta * ci - ct)[:, None] * n
    for _ in range(bounces):                                       # inside the stone
        den = d @ N.T
        with np.errstate(divide="ignore", invalid="ignore"):
            tt = np.where(den > 1e-9, (D[None] - p @ N.T) / den, np.inf)
        j = tt.argmin(1)
        p = p + tt[np.arange(len(p)), j, None] * d
        n = N[j]
        ci = (d * n).sum(1)
        s2 = ior * ior * (1 - ci * ci)
        tir = s2 >= 1
        ct = np.sqrt(np.clip(1 - s2, 0, 1))
        R = np.where(tir, 1.0, fresnel(ci, ct, ior, 1.0))
        out = ~tir
        if out.any():
            dt = ior * d[out] + (ct[out] - ior * ci[out])[:, None] * n[out]
            col[idx[out]] += (w[out] * (1 - R[out])) * env(p[out], dt)
        d = d - 2 * ci[:, None] * n
        w = w * R
        keep = w > 0.01
        idx, p, d, w = idx[keep], p[keep], d[keep], w[keep]
        if not len(idx):
            break
    return col


def rot(spin, tip):
    cy, sy, cx, sx = np.cos(spin), np.sin(spin), np.cos(tip), np.sin(tip)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    return Rx @ Ry


def render(spin=0.0, tip=0.0, w=380, h=252, ss=2):
    N0, D = facets()
    N = N0 @ rot(0.0, tip).T
    elev = np.radians(50)
    cam = 5.0 * np.array([np.sin(spin) * np.cos(elev), np.sin(elev), -np.cos(spin) * np.cos(elev)])
    fwd = -cam / np.linalg.norm(cam)
    right = np.array([np.cos(spin), 0, np.sin(spin)]); upv = np.cross(right, fwd) * -1
    W, H = w * ss, h * ss
    xs = (np.arange(W) + .5) / W * 2 - 1
    ys = 1 - (np.arange(H) + .5) / H * 2
    X, Y = np.meshgrid(xs * 0.2 * W / H, ys * 0.2)
    d = fwd + X[..., None] * right + Y[..., None] * upv
    d = (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3)
    o = np.broadcast_to(cam, d.shape).copy()
    ids = np.full(len(d), -1)
    img = np.mean([trace(o, d, N, D, n, ids=ids if n == 2.42 else None) for n in (2.40, 2.42, 2.45)], 0)
    ids = ids.reshape(H, W)
    e = np.zeros((H, W), bool)                                     # facet edges and silhouette
    e[1:] |= ids[1:] != ids[:-1]; e[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    edge = e.reshape(h, ss, w, ss).mean((1, 3))
    return img.reshape(H, W).reshape(h, ss, w, ss).mean((1, 3)), edge


def tone(img):
    return np.clip(img / (1 + img) * 1.6, 0, 1)


BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16 + 1 / 32


def casio(img, edge):
    """95x63, 1 = black: plain threshold, no dither; facet edges invert what is under them."""
    g = tone(img).reshape(63, 4, 95, 4).mean((1, 3))
    e = edge.reshape(63, 4, 95, 4).mean((1, 3)) > 0.2
    return ((g < 0.35) ^ e).astype(np.uint8)


def spin_frames(n=24):
    """A quarter turn: stone (8-fold), centred square board and light grid (4-fold) all repeat.
    Orbiting the camera is the same as turning the whole scene the other way."""
    return [casio(*render(spin=k * (np.pi / 2) / n)) for k in range(n)]


if __name__ == "__main__":
    fr = spin_frames()
    im = [Image.fromarray(((1 - f) * 255).astype(np.uint8)).resize((380, 252), Image.NEAREST) for f in fr]
    im[0].save("diamond-spin.gif", save_all=True, append_images=im[1:], duration=83, loop=0)
    big, edge = render()
    Image.fromarray((tone(big) * 255).astype(np.uint8)).save("diamond-grey.png")
    lcd = casio(big, edge)
    Image.fromarray(((1 - lcd) * 255).astype(np.uint8)).resize((95 * 4, 63 * 4), Image.NEAREST).save("diamond-lcd.png")
