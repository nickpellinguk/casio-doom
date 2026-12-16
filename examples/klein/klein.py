#!/usr/bin/env python3
"""Torus to Klein bottle: the float model (precalculated frames, shown XOR-filled on the calculator).

Every shape is a ring of circles: centre C(u) in the xz-plane, radius r(u), and the circle's plane
tilted by theta(u) about y (normal (sin t, 0, cos t)); the point at angle v is
    C + r (cos v e1 + sin v y),   e1 = (cos t, 0, -sin t).
The torus turns theta through 2 pi on the way round, so its last circle meets its first exactly.
The Klein bottle turns it through pi: the body rises, the neck bends over the top, down and back in
through the wall, and flares out inside to meet the base, so the closing circle meets the first one
mirrored (v -> pi - v) and from the other side: the inside's lines run on into the outside's checks.

Story: the torus spins; it is snipped; the tube opens and the neck reaches over, threads through the
wall and rejoins inside; the Klein bottle spins.
"""
import math
import numpy as np
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "space"))
from station import FONT
FONT = dict(FONT, M="101111111101101", V="101101101101010", J="001001001101010")

W, H = 96, 64
NU, NV = 720, 160
PI = math.pi


def smooth(t): t = min(max(t, 0.0), 1.0); return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- the shapes, as (C, r, theta) along u

def torus(u, gap=0.0):
    """Ring of circles round a circle of radius R in the xz-plane; gap opens it at phi = 0 (the snip)."""
    R, rho = 1.25, 0.5
    phi = gap / 2 + u * (2 * PI - gap)
    C = np.stack([R - R * np.cos(phi), np.zeros_like(u), R * np.sin(phi)], -1) + [-R, 0, 0]
    return C, np.full_like(u, rho), phi


def klein_keys():
    """Key circles of the bottle, one lap (x, z, r, theta); the lap closes with theta + pi."""
    return [
        (0.00, -1.00, 0.95, 0.0),       # base: the body starts up from the curl
        (0.00, -0.40, 1.10, 0.0),
        (0.00, 0.30, 0.90, 0.0),        # the body narrows
        (0.00, 0.85, 0.45, 0.0),        # into the neck
        (0.05, 1.40, 0.30, 0.25),
        (0.60, 1.95, 0.30, 1.25),       # over the top
        (1.35, 1.92, 0.30, 2.05),
        (1.88, 1.40, 0.30, 2.80),
        (1.98, 0.60, 0.30, 3.14),       # down the outside
        (1.80, -0.10, 0.30, 3.65),
        (1.20, -0.42, 0.30, 4.45),      # in through the wall
        (0.55, -0.45, 0.30, 4.65),
        (0.08, -0.62, 0.34, 3.80),
        (0.00, -0.95, 0.50, 3.14),      # down the middle
        (0.00, -1.28, 0.78, 3.14),      # flaring
        (0.00, -1.36, 0.92, 3.14),      # the curl round the bottom
    ]


def spline(keys, u):
    """Closed Catmull-Rom through the keys (theta gains pi a lap), resampled by the centre's arc length."""
    k = np.array(keys, float); n = len(k)
    lap = np.array([0, 0, 0, PI])
    ext = np.concatenate([k[-2:] - lap, k, k[:3] + lap])        # 2 before, 3 after
    t = np.linspace(0, n, 4000)
    i = np.minimum(t.astype(int), n - 1); f = (t - i)[:, None]
    p0, p1, p2, p3 = ext[i + 1], ext[i + 2], ext[i + 3], ext[i + 4]
    c = 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f**2 + (-p0 + 3 * p1 - 3 * p2 + p3) * f**3)
    d = np.sqrt(np.diff(c[:, 0])**2 + np.diff(c[:, 1])**2 + np.diff(c[:, 2])**2)       # along the surface
    s = np.concatenate([[0], np.cumsum(d)]); s /= s[-1]
    return [np.interp(u, s, c[:, j]) for j in range(4)]


def klein(u, apart=0.0):
    """The bottle; apart > 0 holds the neck outside the body and the ends open (before the join)."""
    x, z, r, th = spline(klein_keys(), u)
    s = np.clip((u - 0.56) / 0.12, 0, 1)
    s = s * s * (3 - 2 * s)
    x = x + apart * 1.3 * s                       # the last stretch held out to the right
    z = z - apart * 0.35 * np.clip((u - 0.80) / 0.2, 0, 1)
    th = th + apart * (PI / 2) * s * 0          # (tilt unchanged)
    r = r * (1 - 0.25 * apart * np.clip((u - 0.92) / 0.08, 0, 1))
    C = np.stack([x, np.zeros_like(u), z], -1)
    return C, r, th


def blend(A, B, t):
    t = smooth(t)
    return tuple((1 - t) * a + t * b for a, b in zip(A, B))


# ---------------------------------------------------------------- the story

# ---------------------------------------------------------------- act 1: the band

def band(u, gap=0.0, end_twist=0.0, even_twist=0.0):
    """A ring band in the xz-plane, its width along the ring's axis (y); snipped open by gap; its last
    quarter turned by end_twist half-turns, or the whole turned evenly by even_twist."""
    C, _, th = torus(u, gap)
    ramp = np.clip((u - 0.72) / 0.28, 0, 1); ramp = ramp * ramp * (3 - 2 * ramp)
    al = PI / 2 + PI * (end_twist * ramp + even_twist * u)
    return C * 1.05, np.full_like(u, 0.5), th, al


# ---------------------------------------------------------------- the story

#   act 1 (the band)              act 2 (the torus)                    coda
A_SPIN, A_SNIP, A_TWIST, A_JOIN, A_RUN, A_END = 0, 14, 24, 38, 50, 104
B0 = A_END
B_SNIP, B_REACH, B_JOIN, B_RUN, B_END = B0 + 22, B0 + 34, B0 + 62, B0 + 84, B0 + 150
C_SLICE, END = B_END + 6, B_END + 50
RUN_LAPS = 2


def stage(f):
    """Everything that sets up frame f: the surface, the marker's run, the caption, the view."""
    S = dict(kind="tube", cut=0.0, sep=0.0, run=None, caption="")
    if f < A_END:
        S["kind"] = "band"
        if f < A_SNIP: sh = band; args = {}
        elif f < A_TWIST: args = dict(gap=1.2 * smooth((f - A_SNIP) / (A_TWIST - A_SNIP)))
        elif f < A_JOIN: args = dict(gap=1.2, end_twist=smooth((f - A_TWIST) / (A_JOIN - A_TWIST)))
        else:
            t = smooth((f - A_JOIN) / (A_RUN - A_JOIN))
            args = dict(gap=1.2 * (1 - t), end_twist=1 - t, even_twist=t)
        S["shape"] = band(np.linspace(0, 1, NU), **args)
        S["caption"] = ("MOBIUS STRIP" if f < A_SNIP else "SNIP" if f < A_TWIST else "HALF TWIST" if f < A_JOIN
                        else "JOIN" if f < A_RUN else None)
        if f >= A_RUN: S["run"] = (f - A_RUN) / (A_END - 6 - A_RUN)
        yaw = -PI / 2 + 0.45 + (0.05 * (f - A_RUN) if f > A_RUN else 0); pitch = 0.5; S["zoom"] = 1.3
    else:
        u = np.linspace(0, 1, NU)
        if f < B_SNIP: sh = torus(u)
        elif f < B_REACH: sh = torus(u, gap=1.5 * smooth((f - B_SNIP) / (B_REACH - B_SNIP)))
        elif f < B_JOIN: sh = blend(torus(u, gap=1.5), klein(u, apart=1.0), (f - B_REACH) / (B_JOIN - B_REACH))
        elif f < B_RUN: sh = klein(u, apart=1 - smooth((f - B_JOIN) / (B_RUN - B_JOIN)))
        else: sh = klein(u)
        S["shape"] = (*sh, None)
        S["caption"] = ("NOW A TORUS" if f < B_SNIP else "SNIP" if f < B_REACH else "TURN AN END" if f < B_JOIN
                        else "INSIDE OUT" if f < B_RUN else None)
        if B_RUN <= f < B_END: S["run"] = (f - B_RUN) / (B_END - 8 - B_RUN)
        if f >= B_RUN: S["cut"] = smooth((f - B_RUN) / 10) * (1 - smooth((f - (B_END - 4)) / 8))
        if f < B_SNIP: yaw = 0.3 + (2 * PI - 0.75) * (f - B0) / (B_SNIP - B0)
        else: yaw = 2 * PI - 0.45 + 0.85 * smooth((f - B_SNIP) / 30)
        pitch = 0.22
        if f >= B_END:                                      # coda: slice down the mirror plane, part the halves
            S["sep"] = 1.5 * smooth((f - C_SLICE) / 20)
            yaw += 0.55 * smooth((f - B_END) / 16); pitch = 0.22 + 0.25 * smooth((f - B_END) / 16)
            S["zoom"] = 1 - 0.3 * smooth((f - C_SLICE) / 20)
            S["caption"] = "KLEIN BOTTLE" if f < C_SLICE + 8 else "2 MOBIUS STRIPS"
    S["view"] = (yaw, pitch); S.setdefault("zoom", 1.0)
    return S


# the marker's line: the band's centre line; on the bottle a line down its right side. One lap later
# the join hands it to the other side (the bottle's line comes back mirrored, v -> pi - v)
V0 = 3 * PI / 2 + 1.15


def surface(S):
    C, r, th, al = S["shape"]
    e1 = np.stack([np.cos(th), np.zeros_like(th), -np.sin(th)], -1)
    ey = np.array([0.0, 1.0, 0.0])
    if S["kind"] == "band":
        v = np.linspace(0, PI, NV // 2)                                 # across the band: s = -cos v
        sv = -np.cos(v)
        d = np.cos(al)[:, None] * e1 + np.sin(al)[:, None] * ey
        P = C[:, None, :] + (r[:, None] * sv[None, :])[..., None] * d[:, None, :]
        P = P[..., [0, 2, 1]]                                           # lying flat: its axis up
    else:
        v = np.linspace(0, 2 * PI, NV, endpoint=False)
        P = C[:, None, :] + r[:, None, None] * (np.cos(v)[None, :, None] * e1[:, None, :] + np.sin(v)[None, :, None] * ey)
        if S["sep"]:                                                    # the halves apart along y
            P = P + (np.where(np.sin(v) >= 0, 1.0, -1.0) * S["sep"])[None, :, None] * ey
            if S["sep"] > 0.02:                                         # (a gap at the cut so the halves part cleanly)
                P = np.where((np.abs(np.sin(v)) < 0.03)[None, :, None], np.nan, P)
    u = np.linspace(0, 1, len(C))
    return u, v, P, r, th


def project(S, P):
    yaw, pitch = S["view"]
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    x, y, z = P[..., 0], P[..., 1], P[..., 2] - 0.25
    x, y = cy * x - sy * y, sy * x + cy * y
    y, z = cp * y - sp * z, sp * y + cp * z
    d = 6.0 + y
    f_ = 86.0 * W / 96 * S["zoom"]
    return W / 2 + f_ * x / d, (H - 7) / 2 - f_ * z / d, d


def eye_obj(S):
    yaw, pitch = S["view"]
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    ey_, ez = -6.0, 0.0
    ey2, ez2 = cp * ey_ + sp * ez, -sp * ey_ + cp * ez
    return np.array([sy * ey2, cy * ey2, ez2 + 0.25])


def pattern(S, u, v, plus):
    """plus side (\"outside\"): a checkerboard; the other side: black with four twisted white lines."""
    if S["kind"] == "band":
        s = -np.cos(v)
        chk = ((np.floor(u * 12).astype(int) + (s > 0)) & 1) == 0
        lines = np.zeros_like(chk)
        for c in (0, PI / 2, PI, 3 * PI / 2):
            lines |= np.abs(s - 0.75 * np.sin(2 * PI * 1.5 * u + c)) < 0.15
    else:
        chk = ((np.floor(u * 22).astype(int) + np.floor(v / (2 * PI) * 8).astype(int)) & 1) == 0
        lines = np.zeros_like(chk)
        for c, sg in ((0, 1), (PI, 1), (PI / 2, -1), (3 * PI / 2, -1)):
            lines |= np.abs(np.mod(v - sg * 2 * PI * u - c + PI, 2 * PI) - PI) < 0.34
    return np.where(plus, chk, lines)


def run_where(S, t):
    """The marker at run time t (laps 0..RUN_LAPS): (u, v, side) on the surface's parameters."""
    lap = min(int(t * RUN_LAPS), RUN_LAPS - 1); uu = t * RUN_LAPS - lap
    side = 1 if lap % 2 == 0 else -1
    if S["kind"] == "band": return uu, PI / 2, side                    # the centre line, s = 0
    return uu, (V0 if lap % 2 == 0 else PI - V0) % (2 * PI), side


def trail_mask(S, U, V, side_plus):
    """Points on the trail so far: (core, rim) on the side the marker ran on."""
    core = np.zeros(U.shape, bool); rim = np.zeros(U.shape, bool)
    if S["run"] is None: return core, rim
    t = min(S["run"], 1.0)
    for lap in range(RUN_LAPS):
        t0 = lap / RUN_LAPS
        if t < t0: break
        uu = min((t - t0) * RUN_LAPS, 1.0)
        _, vl, side = run_where(S, t0 + 1e-9)
        on = (U <= uu) & (side_plus == (side > 0))
        if S["kind"] == "band": dv = np.abs(-np.cos(V)) / 0.5 * 0.5
        else: dv = np.abs(np.mod(V - vl + PI, 2 * PI) - PI)
        w0, w1 = (0.2, 0.4) if S["kind"] == "band" else (0.3, 0.55)
        core |= on & (dv < w0); rim |= on & (dv >= w0) & (dv < w1)
    return core, rim


def frame(f, ss=3, S=None):
    """One frame, 96x64 booleans (True = black), from a supersampled z-buffered point splat."""
    S = S or stage(f)
    u, v, P, r, th = surface(S)
    U = np.broadcast_to(u[:, None], P.shape[:2]); V = np.broadcast_to(v[None, :], P.shape[:2])
    if S["cut"] > 0:                                     # a window in the front left of the body
        body = ((th < 0.3) & (r > 0.55))[:, None]
        ang = np.mod(V - 3 * PI / 2 + PI, 2 * PI) - PI  # 0 = facing front, + = toward the right
        cut = body & (ang > -0.95) & (ang < 0.55) & (P[..., 2] < 0.45) & (P[..., 2] > 0.45 - 1.4 * S["cut"])
        P = np.where(cut[..., None], np.nan, P)
    sx, sy, d = project(S, P)
    if S["kind"] == "band": Pv = np.gradient(P, axis=1)
    else: Pv = np.roll(P, -1, 1) - np.roll(P, 1, 1)
    Pu = np.gradient(P, axis=0)
    n = np.cross(Pu, Pv)
    plus = (n * (eye_obj(S) - P)).sum(-1) < 0
    col = pattern(S, U, V, plus)
    core, rim = trail_mask(S, U, V, plus)
    col = np.where(core, False, np.where(rim, True, col))
    HS, WS = H * ss, W * ss
    fin = np.isfinite(sx) & np.isfinite(sy)
    xi = np.floor(np.where(fin, sx, -9) * ss).astype(int); yi = np.floor(np.where(fin, sy, -9) * ss).astype(int)
    ok = fin & (xi >= 0) & (xi < WS) & (yi >= 0) & (yi < HS)
    xi, yi, dd, cc = xi[ok], yi[ok], d[ok], col[ok]
    zb = np.full((HS, WS), np.inf); cb = np.zeros((HS, WS), bool)
    o = np.argsort(-dd)
    zb[yi[o], xi[o]] = dd[o]; cb[yi[o], xi[o]] = cc[o]
    for _ in range(2):
        bg = np.isinf(zb)
        for dy, dx in ((0, 1), (1, 0)):
            a = np.roll(np.roll(zb, dy, 0), dx, 1); b = np.roll(np.roll(zb, -dy, 0), -dx, 1)
            with np.errstate(invalid="ignore"):
                fill = bg & ~np.isinf(a) & ~np.isinf(b) & (np.abs(a - b) < 0.3)
            zb[fill] = np.minimum(a, b)[fill]
            cb[fill] = np.roll(np.roll(cb, dy, 0), dx, 1)[fill]
    img = cb.reshape(H, ss, W, ss).mean((1, 3)) > 0.5
    surf = (~np.isinf(zb)).reshape(H, ss, W, ss).mean((1, 3)) > 0.4
    z = np.where(np.isinf(zb), 99.0, zb).reshape(H, ss, W, ss).min((1, 3))
    edge = np.zeros_like(surf)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        nb = np.roll(np.roll(surf, dy, 0), dx, 1); nz = np.roll(np.roll(z, dy, 0), dx, 1)
        edge |= surf & (~nb | (nz - z > 0.6))
    out = np.where(surf, img | edge, False)
    # the marker: a black dot in a white ring where it can be seen, a hollow ring where it is hidden
    cap = S["caption"]
    if S["run"] is not None and S["run"] <= 1.0:
        uu, vv, side = run_where(S, min(S["run"], 0.9999))
        i = min(int(uu * (len(u) - 1)), len(u) - 1); j = int(np.argmin(np.abs(np.mod(v - vv + PI, 2 * PI) - PI)))
        p = P[i, j]
        if np.all(np.isfinite(p)):
            mx, my, md = project(S, p[None])
            mx, my, md = int(round(mx[0])), int(round(my[0])), md[0]
            seen = 0 <= mx < W and 0 <= my < H and md <= z[min(max(my, 0), H - 1), min(max(mx, 0), W - 1)] + 0.2
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    yy, xx = my + dy, mx + dx
                    rr = dx * dx + dy * dy
                    if 0 <= yy < H and 0 <= xx < W and rr <= 10:
                        out[yy, xx] = (rr <= 4) if seen else (5 <= rr)
        cap = "OUTSIDE" if side > 0 else "INSIDE"
    if cap:
        out[H - 7:, :] = False
        text(out, cap, (W - 4 * len(cap) + 1) // 2, H - 6)
    return out


def text(fb, s, x, y):
    for k, ch in enumerate(s):
        g = FONT[ch]
        for r in range(5):
            for c in range(3):
                if g[3 * r + c] == "1" and 0 <= y + r < H and 0 <= x + 4 * k + c < W: fb[y + r, x + 4 * k + c] = True


def xor_cost(img):
    """Edge-flag bytes of a frame stored for an XOR fill: per 8-row band, the column bytes that change."""
    b = np.packbits(img.reshape(8, 8, W).transpose(0, 2, 1), axis=2)[..., 0]     # band, column -> byte
    e = b ^ np.concatenate([np.zeros((8, 1), np.uint8), b[:, :-1]], 1)
    return int((e != 0).sum())


if __name__ == "__main__":
    import sys
    from PIL import Image
    frs = [frame(f) for f in range(END)]
    cost = [xor_cost(f) for f in frs]
    print(END, "frames; edge bytes per frame: mean", round(sum(cost) / len(cost)), "max", max(cost), "total", sum(cost))
    out = sys.argv[1] if len(sys.argv) > 1 else "klein-model.gif"
    ims = [Image.fromarray(np.where(f, 0, 255).astype(np.uint8)).resize((288, 192), Image.NEAREST) for f in frs]
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=100, loop=0)
    cols = 10; step = max(1, len(frs) // 50); sel = frs[::step][:50]; rows = (len(sel) + cols - 1) // cols
    sheet = Image.new("L", (cols * 100, rows * 68), 128)
    for i, f in enumerate(sel):
        sheet.paste(Image.fromarray(np.where(f, 0, 255).astype(np.uint8)), ((i % cols) * 100 + 2, (i // cols) * 68 + 2))
    sheet.resize((cols * 200, rows * 136), Image.NEAREST).save(out.replace(".gif", ".png"))
