"""Style C with a tracked texture: the knight's dots are fixed points on the big gear's face.

The dots are laid out once, in the gear's own coordinates, as a knight's lattice (one in five of a
grid one LCD pixel apart, (u + 2v) mod 5 == 0) over the face between the bore and the tooth roots.
Each frame every dot is turned with the gear, projected, and set in the pixel it lands in, so the
dots move with the metal and the number set never changes (dots stay more than 1.41 px apart after
projection, so no two share a pixel). Left: the resampled pattern from spin_knight.py. Right: tracked.
Writes gears-knight-track.gif.
"""
import numpy as np
import model as M, styles as S, spin_knight as SK

W, H, SS = M.W, M.H, M.SS
r0, r1, width = 1.0, 4.0 - 0.7 / 2, 1.0      # the big gear: bore, tooth root, thickness
MARGIN = 0.35                                 # keep dots clear of the bore and root outlines


def lattice(step):
    n = int(r1 / step) + 2
    pts = [(i * step, j * step) for i in range(-n, n + 1) for j in range(-n, n + 1)
           if (i + 2 * j) % 5 == 0 and r0 + MARGIN <= np.hypot(i * step, j * step) <= r1 - MARGIN]
    return np.array(pts)


def project(pts, angle, view):
    """LCD pixel of each face point of the big gear (as model.render places it)."""
    g, (gx, gy), mul, off = S.CLASSIC[0]
    V = M.rot(2, view[2]) @ M.rot(1, view[1]) @ M.rot(0, view[0]); R = M.rot(2, mul * angle + off)
    p = np.c_[pts, np.full(len(pts), width / 2)]
    q = (V @ (R @ p.T + np.array([[gx], [gy], [0]]))).T; q[:, 2] -= 40
    sx = (q[:, 0] / -q[:, 2]) * M.ZOOM * W / 2 + W / 2 + M.DX
    sy = -(q[:, 1] / -q[:, 2]) * M.ZOOM * W / 2 + H / 2 + M.DY
    return np.floor(sx).astype(int), np.floor(sy).astype(int)


def squash(view):
    """The face's smallest projected scale (LCD px per gear unit), so the dots can be spaced to stay apart."""
    c = np.array([[0, 0], [1, 0], [0, 1]], float) * 0.01
    out = []
    for a in np.linspace(0, 180, 13):
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        x, y = [], []
        M.GEARS, M.ZOOM, M.DX, M.DY = S.CLASSIC, 3.9, 7, 1
        g, (gx, gy), mul, off = S.CLASSIC[0]
        V = M.rot(1, view[1]) @ M.rot(0, view[0])
        d = V[:2, :2] @ np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
        out.append(np.hypot(*d))
    return min(out) * M.ZOOM * W / 2 / 40


if __name__ == "__main__":
    from PIL import Image
    view = (20, 30, 0)
    M.GEARS, M.ZOOM, M.DX, M.DY = S.CLASSIC, 3.9, 7, 1
    # knight's neighbours are sqrt(5) grid steps apart: keep that above 1.5 px after the worst squash
    step = 1.5 / np.sqrt(5) / squash(view)
    step = max(step, 1 / SK.PX)
    pts = lattice(step)
    frames, counts = [], []
    for t in range(60):
        ang = t * 1.5
        a, _ = SK.frame(ang, view)
        resampled = SK.frame(ang, view)[1]
        base = a.copy()
        big = SK_big = None
        # the plain face (no dots): take the static frame and clear the big gear's dots
        fid = SK.render_uv(ang, view)[0]
        f4 = fid.reshape(H, SS, W, SS).transpose(0, 2, 1, 3).reshape(H, W, SS * SS)
        face = (f4 == 10001).mean(axis=2) > 0.5
        inner = face.copy()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)): inner &= np.roll(np.roll(face, dy, 0), dx, 1)
        base[inner] = False
        x, y = project(pts, ang, view)
        ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        x, y = x[ok], y[ok]
        vis = inner[y, x]
        tracked = base.copy(); tracked[y[vis], x[vis]] = True
        counts.append((int(vis.sum()), len(set(zip(x[vis], y[vis])))))
        im = np.ones((H, 2 * W + 4), bool); im[:, :W] = resampled; im[:, W + 4:] = tracked
        frames.append(im)
    ims = [Image.fromarray(np.where(f, 35, 215).astype(np.uint8)).resize((f.shape[1] * 4, H * 4), Image.NEAREST) for f in frames]
    ims[0].save("gears-knight-track.gif", save_all=True, append_images=ims[1:], duration=80, loop=0)
    vis_n = [c[0] for c in counts]; px_n = [c[1] for c in counts]
    print(f"{len(pts)} dots, step {step:.3f} units; visible per frame {min(vis_n)}..{max(vis_n)}; pixels set {min(px_n)}..{max(px_n)}")
