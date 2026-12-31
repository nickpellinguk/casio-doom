"""E1M1's start, to the first door, as a ramps-level cell grid (read from the user's WAD at run time)."""
import sys; sys.path.insert(0, '/tmp/claude-0/e1'); import wad
V, L, S, SE, T = wad.load('/home/user/nickpellinguk/doom/DOOM1.WAD')
KEEP = {28, 31, 32, 33, 34, 35, 36, 44, 45, 41, 37, 38, 39, 40, 14, 15, 2, 3} | {18, 19, 21, 22, 23, 24, 25, 26, 27, 29, 42, 43, 47, 49, 50, 63, 64, 65, 66, 67, 77, 13, 5, 16, 17, 20, 48}
import os
CS, X0, Y0 = int(os.environ.get('CS', '32')), -800, -3800                      # cell size; the grid's origin (doom units)

def sec_at(x, y):
    best = None
    for l in L:
        (x1, y1), (x2, y2) = V[l[0]], V[l[1]]
        if (y1 > y) != (y2 > y):
            xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if xi > x and (best is None or xi < best[0]): best = (xi, l, y2 < y1)
    if best is None: return None
    _, l, down = best
    sd = l[5] if down else l[6]
    return S[sd] if sd >= 0 else None

def grid(keep):
    g = {}
    for i in range(0, 2600 // CS):
        for j in range(0, 1540 // CS):
            s = sec_at(X0 + CS * i + CS / 2 + 0.01, Y0 + CS * j + CS / 2 + 0.013)
            if s is not None and s in keep: g[(i, j)] = s
    return g

if __name__ == "__main__":
    g = grid(set(range(85)))
    for j in range(47, -1, -1):
        print("".join("%3d" % g[(i, j)] if (i, j) in g else "  ." for i in range(0, 80)))

REGION = {35, 36, 27, 26, 25, 43, 42, 24, 44, 45, 41, 38, 37, 39, 2, 3}   # (40: the alcove, left out)   # (14, 15: ledges onto the courtyard, left out)
STAIRS = [36, 27, 26, 25, 43, 42]                 # one-cell steps, west to east: one ramp along x
BASE = -16                                        # the lowest floor in the region, made 0

def u(h): return round(2 * (h - BASE) / CS) / 2   # doom units to cells, to the half cell

def cells():
    g = grid(REGION); c = {}
    for (i, j), s in g.items(): c[(i, j)] = (u(SE[s][0]), u(SE[s][1]))
    st = [(i, j) for (i, j), s in g.items() if s in STAIRS]
    if st:
        i0 = min(i for i, _ in st); i1 = max(i for i, _ in st) + 1
        w, e = [s for (i, j), s in g.items() if i == i0 - 1 and (i0, j) in st], [s for (i, j), s in g.items() if i == i1 and (i1 - 1, j) in st]
        f0, f1 = u(SE[w[0]][0]), u(SE[e[0]][0]); c0, c1 = u(SE[w[0]][1]), u(SE[e[0]][1])
        for q in st: c[q] = ("R", "x", i0, i1, f0, f1, max(c0, c1), max(c0, c1))
        js = {j for _, j in st}                   # a ramp meets other zones at its ends only: wall its flanks
        for i in range(i0, i1):
            for j in (min(js) - 1, max(js) + 1): c.pop((i, j), None)
    return c

def start():
    return (1056 - X0) / CS, (-3616 - Y0) / CS
