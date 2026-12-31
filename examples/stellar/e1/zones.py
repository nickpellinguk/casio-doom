"""The region as convex zones: the WAD's subsectors (box clipped by partitions and segs), merged."""
import sys; sys.path.insert(0, "/tmp/claude-0/e1"); import wad, conv
P = "/home/user/nickpellinguk/doom/DOOM1.WAD"
V, L, S, SE, T = conv.V, conv.L, conv.S, conv.SE, conv.T
N, SS, SG = wad.load_bsp(P)

def clip(poly, a, b, c):
    """Keep a*x + b*y + c >= 0."""
    out = []
    for i in range(len(poly)):
        p, q = poly[i], poly[(i + 1) % len(poly)]
        fp, fq = a * p[0] + b * p[1] + c, a * q[0] + b * q[1] + c
        if fp >= 0: out.append(p)
        if (fp >= 0) != (fq >= 0):
            t = fp / (fp - fq); out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out

def right(x, y, dx, dy):                      # the half-plane right of the directed line
    return (dy, -dx, -(dy * x - dx * y))

def subsectors():
    out = []
    def walk(n, poly):
        if n & 0x8000:
            ss = n & 0x7FFF; cnt, first = SS[ss]
            for v1, v2, li, sd in SG[first:first + cnt]:
                (x1, y1), (x2, y2) = V[v1], V[v2]
                poly = clip(poly, *right(x1, y1, x2 - x1, y2 - y1))
            l = L[SG[first][2]]; sec = S[l[5 + SG[first][3]]]
            out.append((sec, poly)); return
        x, y, dx, dy, rc, lc = N[n]
        walk(rc, clip(poly, *right(x, y, dx, dy)))
        a, b, c = right(x, y, dx, dy); walk(lc, clip(poly, -a, -b, -c))
    walk(len(N) - 1, [(-5000, -6000), (-5000, 1000), (6000, 1000), (6000, -6000)])
    return out

if __name__ == "__main__":
    sub = subsectors(); R = conv.REGION | set(conv.STAIRS)
    mine = [(s, p) for s, p in sub if s in R]
    print(len(sub), "subsectors;", len(mine), "in the region; area check:")
    import collections
    ar = collections.Counter()
    for s, p in mine: ar[s] += abs(sum(p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1] for i in range(len(p)))) / 2
    print(sorted((s, round(a)) for s, a in ar.items())[:8])
