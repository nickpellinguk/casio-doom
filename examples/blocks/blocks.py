"""Block-world test renderer: ray traversal through a grid of unit cubes.

The world is a formula, not a map: a cell (x, y, z) is solid if y is below a
height h(x, z). The scene is kept low, wide and close to the camera.
Each ray steps from cell to cell, crossing one face at a time (the classic
grid traversal: keep the distance to the next x, y and z face and always step
across the nearest), until it enters a solid cell.

Crisp two-tone faces, no dither: tops are white with dark block edges; sides
are dark with a light band along the top, like turf hanging over soil.
"""
import math
from PIL import Image, ImageDraw

EYE = (0.4, 2.6, -2.6)
YAW, PITCH, FOV = 0.0, -30.0, 75.0
EDGE = .07
BAND = .25
MAXSTEP = 60

# a low, wide, close scene: a ground of big blocks running across the
# screen, a step up to a back terrace, a pit, and a couple of loose blocks.
# Nothing tall; the world stops at z = 5 (white beyond).
def height(x, z):
    h = 1 if z >= 2 else 0                    # the back terrace is one block up
    if -2 <= x <= -1 and 0 <= z <= 1: h = -1  # a pit in the front ground
    if (x, z) in ((2, 0), (3, 3)): h += 1     # loose blocks
    return h

def solid(x, y, z):
    if abs(x) > 8 or z < -3 or z > 4 or y < -2: return False
    return y < height(x, z)

def trace(p, d):
    cell = [math.floor(p[k]) for k in range(3)]
    step = [1 if d[k] > 0 else -1 for k in range(3)]
    tmax, tdel = [], []
    for k in range(3):
        if abs(d[k]) < 1e-12: tmax.append(1e9); tdel.append(1e9); continue
        nxt = cell[k] + (1 if d[k] > 0 else 0)
        tmax.append((nxt - p[k]) / d[k]); tdel.append(abs(1 / d[k]))
    for _ in range(MAXSTEP):
        k = min(range(3), key=lambda a: tmax[a])
        t = tmax[k]; cell[k] += step[k]; tmax[k] += tdel[k]
        if solid(*cell):
            q = [p[a] + t * d[a] for a in range(3)]
            u, v = [q[a] - math.floor(q[a]) for a in range(3) if a != k]
            edge = min(u, v, 1 - u, 1 - v) < EDGE
            if k == 1:                                   # top (or underside)
                return 0 if edge else 1
            fy = q[1] - math.floor(q[1])
            if min(u, v, 1 - u, 1 - v) < EDGE and fy > 1 - BAND: return 0
            return 1 if fy > 1 - BAND else 0             # side: light turf band on top
    return 1                                             # sky: white

def render(w=95, h=63, ss=1):
    f = (w / 2) / math.tan(math.radians(FOV / 2))
    cy, sy = math.cos(math.radians(YAW)), math.sin(math.radians(YAW))
    cp, sp = math.cos(math.radians(PITCH)), math.sin(math.radians(PITCH))
    img = Image.new('L', (w, h)); px = img.load()
    for i in range(w):
        for j in range(h):
            acc = 0
            for a in range(ss):
                for b in range(ss):
                    x = (i + (a + .5) / ss - w / 2) / f; y = (h / 2 - (j + (b + .5) / ss)) / f
                    y2, z2 = y * cp + sp, cp - y * sp
                    acc += trace(EYE, (x * cy + z2 * sy, y2, z2 * cy - x * sy))
            px[i, j] = int(255 * acc / ss / ss)
    return img

if __name__ == '__main__':
    render(570, 378, 2).save('blocks.png')
    render().resize((380, 252), Image.NEAREST).save('blocks-casio.png')
