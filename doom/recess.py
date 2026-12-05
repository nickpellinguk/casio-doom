#!/usr/bin/env python3
"""Deep recessed tech panels for 16 view directions (Python prototype).

With 16 view directions, the angle at which a screen column's ray meets a wall depends only on
the direction, the wall's axis and the column - never on the position. So each column can draw
the panel as pre-rendered for its own viewing angle band: a deep recess shows its inner side
wall on the far side, lips catch the light, all without run-time maths.

The panel (one map cell wide, TW x TH texels) is a frame around a recess of depth DEPTH; inside
it sits a raised inner plate with a slot. It is ray-traced offline per angle band (horizontal
parallax; the top and bottom inner faces get fixed shading). Walls along one axis are drawn a
shade darker. The floor is oct.py's chequer (half-size tiles).
"""
import math, os
from PIL import Image
import oct as O

W, H, HOR, K = O.W, O.H, O.HOR, O.K
DIRS = 16
TW, TH = 32, 32
DEPTH = 0.22                        # recess depth (cells)
FRAME = 5                           # frame width (texels) either side; recess spans FRAME..TW-FRAME
LIP = 4                             # frame height top and bottom (texels)
PLATE = (11, 21, 0.10)              # raised inner plate: texel range across, height above the recess floor
BANDS = [0, 12, 25, 38, 52, 66, 90]  # angle band edges (degrees from the wall normal)
GREY_BELOW = 10
BAYER = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]


def tone(level, x, y): return 1 if BAYER[y % 4][x % 4] < level else 0      # level 0..16 = black share


def trace(u, v, tan_phi):
    """Panel texel (u, v in texels) seen at horizontal angle phi (tan; + = looking toward +u).
    -> darkness level 0..16. The ray enters the wall plane at u and moves +tan_phi texel-widths
    across per unit depth."""
    t2c = 1 / TW                    # texels -> cells
    lo, hi = FRAME, TW - FRAME
    if v < LIP or v >= TH - LIP or u < lo or u >= hi:                       # the frame face
        edge = (v in (LIP - 1, TH - LIP)) or (int(u) in (lo - 1, hi))
        return 16 if edge else 0
    # into the recess: inner top/bottom faces first (fixed shading by v)
    if v < LIP + 2: return 16                                              # shadow under the top lip
    if v >= TH - LIP - 1: return 0                                         # lit bottom ledge
    px0, px1, ph = PLATE
    # march down to the plate (raised) or the recess floor; side walls of the recess catch the ray
    for depth, inside in ((DEPTH - ph, lambda x: px0 <= x < px1), (DEPTH, lambda x: True)):
        x = u + tan_phi * depth / t2c
        if x < lo: return 16                         # left inner wall (dark, in shade)
        if x >= hi: return 8                                               # right inner wall (lit)
        if inside(x):
            if depth < DEPTH:                                              # the plate
                if v in (LIP + 4, TH - LIP - 4): return 16                 # its slot lines
                if int(x) in (px0, px1 - 1): return 16
                return 0
            # the recess floor beside the plate: plate's side faces shade it
            return 16
    return 16


def band_of(tan_phi):
    a = math.degrees(math.atan(abs(tan_phi)))
    return next(i for i in range(len(BANDS) - 1) if a < BANDS[i + 1])


def band_tan(i): return math.tan(math.radians((BANDS[i] + BANDS[i + 1]) / 2))


def panel_columns():
    """PAN[band][u] -> TH darkness levels (band for phi >= 0; phi < 0 is the mirror)."""
    return [[[trace(u + 0.5, v, band_tan(b)) for v in range(TH)] for u in range(TW)] for b in range(len(BANDS) - 1)]


PAN = panel_columns()


def column_texture(band, u, side):
    """side +1: phi >= 0; -1: mirrored panel. u in [0, 1)."""
    ti = min(TW - 1, int(u * TW))
    if side < 0: return [trace_m for trace_m in PAN[band][TW - 1 - ti]]
    return PAN[band][ti]


def walls(px, py, ang):
    """Per column: (perpendicular depth, along, wall axis, tan of the ray's angle off the wall normal, facing)."""
    f = (math.cos(ang), math.sin(ang)); r = (-f[1], f[0]); best = [None] * W
    for axis, line, cell, facing in O.faces():
        a, b = (0, 1) if axis == 0 else (1, 0)
        D = line - (px, py)[a]
        if D * facing >= 0: continue
        pb = (px, py)[b]
        for x, c in enumerate(O.C):
            G = f[a] + c * r[a]
            if G * D <= 0: continue
            z = D / G; along = pb + z * (f[b] + c * r[b])
            if cell <= along < cell + 1 and (best[x] is None or z < best[x][0]):
                # the panel's u runs along +b on faces with facing -1, mirrored on +1 (so a panel
                # reads the same way from in front); tan phi = ray's along / across, in u terms
                rb = (f[b] + c * r[b]) / abs(G)
                u = along - cell
                if facing > 0: u, rb = 1 - u, -rb
                best[x] = (z, u, axis, rb)
    return best


def frame(px, py, k):
    ang = k * 2 * math.pi / DIRS
    img = [[0] * W for _ in range(H)]
    f = (math.cos(ang), math.sin(ang)); r = (-f[1], f[0])
    for y in range(HOR + 1, H):                                            # floor: half-size chequer
        d = O.depth(y)
        for x in range(W):
            wx = 2 * (px + d * (f[0] + O.C[x] * r[0])); wy = 2 * (py + d * (f[1] + O.C[x] * r[1]))
            img[y][x] = (math.floor(wx) + math.floor(wy)) & 1
    for y in range(HOR + 1, min(H, HOR + 9)):                              # far floor: fade to white
        for x in range(W): img[y][x] &= (y + x) & 1 if y > HOR + 4 else 0
    for x, hit in enumerate(walls(px, py, ang)):
        if hit is None: continue
        z, u, axis, rb = hit
        h = K / z; top = HOR + 0.5 - h / 2
        y0, y1 = max(0, math.floor(top)), min(H, math.ceil(top + h))
        if h < GREY_BELOW:
            for y in range(y0, y1): img[y][x] = tone(7 + 3 * axis, x, y)
            continue
        col = column_texture(band_of(rb), u, 1 if rb >= 0 else -1)
        for y in range(y0, y1):
            v = min(TH - 1, max(0, int((y + 0.5 - top) / h * TH)))
            lev = col[v] + (3 if axis and col[v] < 8 else 0)                                # one axis a shade darker
            img[y][x] = tone(min(16, lev), x, y)
    return img


def route():
    px, py, k = 2.0, 2.5, 0; out = []
    def walk(n, s=0.07):
        nonlocal px, py
        for _ in range(n):
            a = k * 2 * math.pi / DIRS; px += s * math.cos(a); py += s * math.sin(a); out.append((px, py, k))
    def turn(n, d):
        nonlocal k
        for _ in range(n): k = (k + d) % DIRS; out.extend([(px, py, k)] * 2)
    walk(30); turn(4, 1); walk(12); turn(8, -1); walk(10); turn(6, 1); walk(15); turn(2, 1)
    return out


if __name__ == "__main__":
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out")
    distinct = {tuple(c) for band in PAN for c in band}
    print(f"{len(BANDS) - 1} angle bands x {TW} texel columns: {len(distinct)} distinct columns")
    frames = []
    for px, py, k in route():
        img = frame(px, py, k)
        im = Image.new("L", (W, H)); im.putdata([40 if v else 205 for row in img for v in row])
        frames.append(im.resize((W * 3, H * 3), Image.NEAREST).convert("P"))
    frames[0].save(os.path.join(base, "recess16.gif"), save_all=True, append_images=frames[1:], duration=100, loop=0)
    s = Image.new("L", (TW * 4 * (len(BANDS) - 1) + 4 * len(BANDS), TH * 4), 128)
    for b in range(len(BANDS) - 1):
        p = Image.new("L", (TW, TH)); p.putdata([40 if tone(PAN[b][u][v], u, v) else 205 for v in range(TH) for u in range(TW)])
        s.paste(p.resize((TW * 4, TH * 4), Image.NEAREST), (4 + b * (TW * 4 + 4), 0))
    s.save(os.path.join(base, "recess-bands.png"))
    print(len(frames), "frames")
