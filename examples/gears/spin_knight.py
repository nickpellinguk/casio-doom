"""Style C in motion: knight's-pattern faces fixed to the screen vs turning with each gear.

The big gear's front face is shaded with the knight's pattern (1 in 5, (u + 2v) mod 5 == 0); the
small gears' faces stay white. "Static" takes u, v from the screen; "rotating" takes them from the
gear's own face, one pattern cell per LCD pixel at the face's scale, so the dots turn with the gear.
Writes gears-knight-spin.gif (static left, rotating right).
"""
import numpy as np
import model as M, styles as S

W, H, SS = M.W, M.H, M.SS
PX = M.ZOOM * W / 2 / 40                   # LCD pixels per gear unit at the gears' depth


def render_uv(angle, view):
    """model.render plus each pixel's position on its gear's own face (gear units)."""
    w, h = W * SS, H * SS
    zb = np.full((h, w), np.inf); fid = np.full((h, w), -1); shade = np.zeros((h, w))
    U = np.zeros((h, w)); V_ = np.zeros((h, w))
    V = M.rot(2, view[2]) @ M.rot(1, view[1]) @ M.rot(0, view[0])
    light = np.array([5, 5, 10.0]); light /= np.linalg.norm(light)
    for gi, (g, (gx, gy), mul, off) in enumerate(M.GEARS):
        R = M.rot(2, mul * angle + off)
        for pts, n, sid in g:
            fk = 10000 * (gi + 1) + M.SURF[sid]
            q = (V @ (R @ pts.T + np.array([[gx], [gy], [0]]))).T; q[:, 2] -= 40
            nn = V @ R @ n
            if nn[2] <= 0: continue
            s = max(0.0, nn @ light)
            sx = (q[:, 0] / -q[:, 2]) * M.ZOOM * w / 2 + w / 2 + M.DX * SS
            sy = -(q[:, 1] / -q[:, 2]) * M.ZOOM * w / 2 + h / 2 + M.DY * SS
            for t in range(1, len(q) - 1):
                i = [0, t, t + 1]
                tri(zb, fid, shade, U, V_, sx[i], sy[i], -q[i, 2], pts[i, 0], pts[i, 1], fk, s)
    return fid, shade, U, V_


def tri(zb, fid, shade, U, V_, x, y, z, u, v, k, s):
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
    sl = (slice(y0, y1 + 1), slice(x0, x1 + 1))
    m &= zz < zb[sl]
    zb[sl][m] = zz[m]; fid[sl][m] = k; shade[sl][m] = s
    U[sl][m] = (l0 * u[0] + l1 * u[1] + l2 * u[2])[m]; V_[sl][m] = (l0 * v[0] + l1 * v[1] + l2 * v[2])[m]


def frame(angle, view=(20, 30, 0)):
    M.GEARS, M.ZOOM, M.DX, M.DY = S.CLASSIC, 3.9, 7, 1
    fid, shade, U, V_ = render_uv(angle, view)
    blk = lambda a: a.reshape(H, SS, W, SS).transpose(0, 2, 1, 3).reshape(H, W, SS * SS)
    f4, s4, u4, v4 = blk(fid), blk(shade), blk(U), blk(V_)
    maj = np.zeros((H, W), int); sh = np.zeros((H, W)); lu = np.zeros((H, W)); lv = np.zeros((H, W))
    for yy in range(H):
        for xx in range(W):
            vals, c = np.unique(f4[yy, xx], return_counts=True); m = vals[np.argmax(c)]
            sel = f4[yy, xx] == m
            maj[yy, xx] = m; sh[yy, xx] = s4[yy, xx][sel].mean()
            lu[yy, xx] = u4[yy, xx][sel].mean(); lv[yy, xx] = v4[yy, xx][sel].mean()
    edge = np.zeros((H, W), bool)
    edge[:-1] |= maj[:-1] != maj[1:]; edge[1:] |= maj[:-1] != maj[1:]; edge[:, :-1] |= maj[:, :-1] != maj[:, 1:]
    kind = np.where(maj < 0, 0, maj % 10000)
    base = S.paint(kind, sh, edge, bg="white", face="white", rim=("white", "light", "black"), bore="black")
    big = (maj == 10001) & ~edge                      # the big gear's front face, inside its outline
    out = []
    for pat in (S.KNIGHT, (np.floor(lu * PX).astype(int) + 2 * np.floor(lv * PX).astype(int)) % 5 == 0):
        img = base.copy(); img[big] = pat[big]; out.append(img)
    return out


if __name__ == "__main__":
    from PIL import Image
    frames = []
    for t in range(60):
        a, b = frame(t * 1.5)
        im = np.ones((H, 2 * W + 4), bool); im[:, :W] = a; im[:, W + 4:] = b
        frames.append(im)
    ims = [Image.fromarray(np.where(f, 35, 215).astype(np.uint8)).resize((f.shape[1] * 4, H * 4), Image.NEAREST) for f in frames]
    ims[0].save("gears-knight-spin.gif", save_all=True, append_images=ims[1:], duration=80, loop=0)
    print(len(frames), "frames")
