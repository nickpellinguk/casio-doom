"""Reference view of the WAD's own geometry (lines, sector heights), in the renderer's style and projection."""
import sys, math; sys.path.insert(0, "/tmp/claude-0/e1"); import wad, conv
import numpy as np
V, L, S, SE, T = wad.load('/home/user/nickpellinguk/doom/DOOM1.WAD')
W, H, F = 96, 64, 60.0
REG = conv.REGION | set(conv.STAIRS)

def view(px, py, ang, eye):
    """px, py, eye in doom units; ang: 0 north, clockwise, radians."""
    img = np.zeros((H, W), bool)
    fx, fy = math.sin(ang), math.cos(ang); rx, ry = fy, -fx
    for c in range(W):
        t = (c + 0.5 - W / 2) / F; dx, dy = fx + t * rx, fy + t * ry
        hits = []
        for l in L:
            (x1, y1), (x2, y2) = V[l[0]], V[l[1]]
            ex, ey = x2 - x1, y2 - y1; den = dx * ey - dy * ex
            if abs(den) < 1e-12: continue
            s = ((x1 - px) * ey - (y1 - py) * ex) / den; u = ((x1 - px) * dy - (y1 - py) * dx) / den
            if s > 1e-6 and 0 <= u <= 1: hits.append((s, l, den))
        hits.sort(key=lambda h: h[0])
        top, bot = 0.0, float(H)
        for s, l, den in hits:
            # s is depth along the view axis (the ray's forward component is 1)
            fr, bk = (l[6], l[5]) if den > 0 else (l[5], l[6])
            fs = S[fr] if fr >= 0 else None; bs = S[bk] if bk >= 0 else None
            if fs is None or fs not in REG: continue
            ff, fc = SE[fs][:2]
            y = lambda h: H / 2 + F * (eye - h) / s
            if bs is None or bs not in REG:
                a, b = max(top, y(fc)), min(bot, y(ff))
                if b > a: img[int(round(a)):int(round(b)), c] = True
                break
            bf, bc = SE[bs][:2]
            if bc < fc:
                a, b = max(top, y(fc)), min(bot, y(max(bc, ff)))
                if b > a: img[int(round(a)):int(round(b)), c] = True
            if bf > ff:
                a, b = max(top, y(min(bf, fc))), min(bot, y(ff))
                if b > a: img[int(round(a)):int(round(b)), c] = True
            top = max(top, y(min(fc, bc))); bot = min(bot, y(max(ff, bf)))
            if bot <= top: break
    return img
