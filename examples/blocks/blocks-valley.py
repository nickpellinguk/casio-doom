"""Block-world test renderer: ray traversal through a grid of unit cubes.

The world is a formula, not a map: a cell (x, y, z) is solid if y is below a
height h(x, z). The scene is kept low, wide and close to the camera.
Each ray steps from cell to cell, crossing one face at a time (the classic
grid traversal: keep the distance to the next x, y and z face and always step
across the nearest), until it enters a solid cell.

Crisp two-tone faces, no dither: tops are dark (grass) with light block
edges; sides are light (soil) with dark block edges, and surface blocks
have a ragged dark fringe of grass hanging over the top of each side.
"""
import math
from PIL import Image, ImageDraw

EYE = (0.4, 3.0, -3.0)
YAW, PITCH, FOV = 0.0, -8.0, 80.0
EDGE = .07
BAND = .22
MAXSTEP = 80
BACK = 6
SUN = (-.6, 2.2, .3)   # square sun: direction x/y, z/y, half-size

# a blocky valley: flat ground, stepped cliffs rising on both sides in
# terraces, a natural arch of blocks spanning the valley, and a back wall
def height(x, z):
    side = abs(x - .5 * math.sin(z * .6)) - 2              # distance out from the valley floor
    return max(0, int(side + .8 * math.sin(z * .9 + x)))   # one block up per step, a bit uneven

def solid(x, y, z):
    if z < -4 or y < -1 or abs(x) > 12: return False
    if z > 9: return y < 9                                  # back cliff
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
            if k == 1:
                if d[1] > 0: return 1                     # underside: soil, light
                return 1 if edge else 0                  # top: dark grass, light block edges
            fy = q[1] - math.floor(q[1])
            if not solid(cell[0], cell[1] + 1, cell[2]):  # surface block: grass hangs over the side
                a = q[0] + q[2]
                fringe = BAND + .12 * (int(a * 8) % 3 == 0) + .06 * (int(a * 8) % 2)
                if fy > 1 - fringe: return 0
            return 1                                     # side: plain light soil (steps show by their grass)
    if d[1] > 0 and abs(d[0] / d[1] - SUN[0]) < SUN[2] and abs(d[2] / d[1] - SUN[1]) < SUN[2]: return 1
    return 0                                             # sky: black, with a square white sun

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

def hud(img, scale=1):
    w, h = img.size; dr = ImageDraw.Draw(img); S = scale
    cx, cy = w // 2, h // 2
    dr.line([(cx - 2 * S, cy), (cx + 2 * S, cy)], fill=0, width=S)          # crosshair
    dr.line([(cx, cy - 2 * S), (cx, cy + 2 * S)], fill=0, width=S)
    n, bw = 7, 7 * S; x0 = cx - n * bw // 2; y0 = h - bw - S                # hotbar
    dr.rectangle([x0 - S, y0 - S, x0 + n * bw, h - 1], fill=0)
    for k in range(n):
        dr.rectangle([x0 + k * bw + S, y0 + S, x0 + (k + 1) * bw - 2 * S, h - 2 * S], fill=255)
    dr.rectangle([x0 + 2 * bw + 2 * S, y0 + 2 * S, x0 + 3 * bw - 3 * S, h - 3 * S], fill=0)   # selected
    # held block, bottom right: a tilted cube in outline
    bx, by = w - 14 * S, h - 4 * S
    top = [(bx, by - 10 * S), (bx + 7 * S, by - 13 * S), (bx + 13 * S, by - 10 * S), (bx + 6 * S, by - 7 * S)]
    dr.polygon(top, fill=255, outline=0)
    dr.polygon([(bx, by - 10 * S), (bx + 6 * S, by - 7 * S), (bx + 6 * S, by + 2 * S), (bx, by - 1 * S)], fill=0)
    dr.polygon([(bx + 6 * S, by - 7 * S), (bx + 13 * S, by - 10 * S), (bx + 13 * S, by - 1 * S), (bx + 6 * S, by + 2 * S)], fill=255, outline=0)
    return img

if __name__ == '__main__':
    hud(render(570, 378, 2), 6).save('blocks.png')
    hud(render()).resize((380, 252), Image.NEAREST).save('blocks-casio.png')
