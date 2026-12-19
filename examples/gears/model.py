"""Gears on the 96 x 64 mono LCD: the reference model.

Three meshing gears in the classic OpenGL arrangement (20, 10 and 10 teeth), flat-shaded, then
reduced to black and white: solid fills plus edge lines, no dither.
"""
import numpy as np
from math import cos, sin, pi, radians

W, H, SS = 96, 64, 4                       # LCD size, supersampling
ZOOM, DX, DY = 3.9, 7, 1                   # the camera: fit the three gears on the screen
SURF = {"front": 1, "back": 2, "rim": 3, "bore": 4}


def gear(inner, outer, width, teeth, depth):
    """Polygons (list of (points Nx3, normal)) for one gear, in its own frame."""
    r0, r1, r2 = inner, outer - depth / 2, outer + depth / 2
    da = 2 * pi / teeth / 4
    P = lambda r, a, z: (r * cos(a), r * sin(a), z)
    polys = []
    for z, nz in ((width / 2, 1), (-width / 2, -1)):
        sid = "front" if nz > 0 else "back"
        for i in range(teeth):
            a = i * 2 * pi / teeth
            polys.append(([P(r0, a, z), P(r1, a, z), P(r1, a + 3 * da, z), P(r0, a + 3 * da, z)], (0, 0, nz), sid))
            polys.append(([P(r0, a + 3 * da, z), P(r1, a + 3 * da, z), P(r1, a + 4 * da, z), P(r0, a + 4 * da, z)], (0, 0, nz), sid))
            polys.append(([P(r1, a, z), P(r2, a + da, z), P(r2, a + 2 * da, z), P(r1, a + 3 * da, z)], (0, 0, nz), sid))
    for i in range(teeth):
        a = i * 2 * pi / teeth
        rim = [(r1, a), (r2, a + da), (r2, a + 2 * da), (r1, a + 3 * da), (r1, a + 4 * da)]
        for (ra, aa), (rb, ab) in zip(rim, rim[1:]):
            x0, y0, x1, y1 = ra * cos(aa), ra * sin(aa), rb * cos(ab), rb * sin(ab)
            n = np.array([y1 - y0, -(x1 - x0), 0.0]); n /= np.linalg.norm(n)
            w2 = width / 2
            polys.append(([(x0, y0, w2), (x1, y1, w2), (x1, y1, -w2), (x0, y0, -w2)], tuple(n), "rim"))
        for k in range(4):                                      # the bore
            b0, b1 = a + k * da, a + (k + 1) * da
            n = (-cos((b0 + b1) / 2), -sin((b0 + b1) / 2), 0)
            polys.append(([P(r0, b0, width / 2), P(r0, b0, -width / 2), P(r0, b1, -width / 2), P(r0, b1, width / 2)], n, "bore"))
    return [(np.array(p, float), np.array(n, float), sid) for p, n, sid in polys]


GEARS = [(gear(1.0, 4.0, 1.0, 20, 0.7), (-3.0, -2.0), 1, 0),
         (gear(0.5, 2.0, 2.0, 10, 0.7), (3.1, -2.0), -2, -9),
         (gear(1.3, 2.0, 0.5, 10, 0.7), (-3.1, 4.2), -2, -25)]


def rot(ax, deg):
    c, s = cos(radians(deg)), sin(radians(deg))
    i, j = [(1, 2), (0, 2), (0, 1)][ax]
    m = np.eye(3); m[i, i] = m[j, j] = c; m[i, j], m[j, i] = -s, s
    if ax == 1: m[i, j], m[j, i] = s, -s
    return m


def render(angle, view=(20, 30, 0)):
    """Per-pixel (face id, shade) at SS x resolution."""
    w, h = W * SS, H * SS
    zb = np.full((h, w), np.inf); fid = np.full((h, w), -1); shade = np.zeros((h, w))
    V = rot(2, view[2]) @ rot(1, view[1]) @ rot(0, view[0])
    light = np.array([5, 5, 10.0]); light /= np.linalg.norm(light)
    k = 0
    for gi, (g, (gx, gy), mul, off) in enumerate(GEARS):
        R = rot(2, mul * angle + off)
        for pts, n, sid in g:
            k += 1; fk = k if sid is None else 10000 * (gi + 1) + SURF[sid]
            q = (V @ (R @ pts.T + np.array([[gx], [gy], [0]]))).T
            q[:, 2] -= 40
            nn = V @ R @ n
            if nn[2] <= 0: continue                         # back face
            s = max(0.0, nn @ light)
            sx = (q[:, 0] / -q[:, 2]) * ZOOM * w / 2 + w / 2 + DX * SS
            sy = -(q[:, 1] / -q[:, 2]) * ZOOM * w / 2 + h / 2 + DY * SS
            zs = -q[:, 2]
            for t in range(1, len(q) - 1):
                tri(zb, fid, shade, sx[[0, t, t + 1]], sy[[0, t, t + 1]], zs[[0, t, t + 1]], fk, s)
    return fid, shade


def tri(zb, fid, shade, x, y, z, k, s):
    h, w = zb.shape
    x0, x1 = int(max(0, np.floor(x.min()))), int(min(w - 1, np.ceil(x.max())))
    y0, y1 = int(max(0, np.floor(y.min()))), int(min(h - 1, np.ceil(y.max())))
    if x0 > x1 or y0 > y1: return
    X, Y = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5)
    d = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0])
    if abs(d) < 1e-9: return
    l1 = ((X - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (Y - y[0])) / d
    l2 = ((x[1] - x[0]) * (Y - y[0]) - (X - x[0]) * (y[1] - y[0])) / d
    l0 = 1 - l1 - l2
    m = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
    zz = l0 * z[0] + l1 * z[1] + l2 * z[2]
    sub = zb[y0:y1 + 1, x0:x1 + 1]; m &= zz < sub
    sub[m] = zz[m]; fid[y0:y1 + 1, x0:x1 + 1][m] = k; shade[y0:y1 + 1, x0:x1 + 1][m] = s


def mono(fid, shade, th=0.55):
    """Black and white: dark faces black, lit faces white, an edge line where faces meet (inverted on black)."""
    dark = (fid >= 0) & (fid % 10000 >= 3)                 # front and back faces white, rims and bores black
    e = np.zeros_like(dark)
    e[:-1] |= fid[:-1] != fid[1:]; e[:, :-1] |= fid[:, :-1] != fid[:, 1:]
    small = dark.reshape(H, SS, W, SS).mean(axis=(1, 3)) > 0.5
    edge = e.reshape(H, SS, W, SS).any(axis=(1, 3))
    return small | edge & ~small


def save_gif(frames, path, ms=60):
    from PIL import Image
    ims = [Image.fromarray(np.where(f, 35, 215).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=ms, loop=0)


NVIEWS, NFRAMES = 11, 6                    # views 7 degrees apart around the classic one; a loop of frames each
YAW0, DYAW = -5, 7                          # view v turns the scene by YAW0 + DYAW * v degrees about the y axis


def frame(v, f):
    """View v, frame f of its loop: the big gear turns 18 / NFRAMES degrees a frame, so the loop repeats."""
    return mono(*render(f * 18 / NFRAMES, (20, YAW0 + DYAW * v, 0)))


def play(keys, v=5):
    """The demo: one frame per tick; '<' and '>' step the view (keys holds one entry per tick, '' for none)."""
    out = []
    for t, k in enumerate(keys):
        if k == "<": v = max(0, v - 1)
        if k == ">": v = min(NVIEWS - 1, v + 1)
        out.append(frame(v, t % NFRAMES))
    return out


if __name__ == "__main__":
    keys = [""] * 12 + ["<", "", ""] * 5 + [""] * 6 + [">", "", ""] * 10 + [""] * 6 + ["<", "", ""] * 5 + [""] * 6
    save_gif(play(keys), "gears-model.gif", ms=80)
    print(len(keys), "frames")
