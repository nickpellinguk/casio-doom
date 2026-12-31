"""Boing ball, the row-fill version: every colour is the XOR of half-space regions, each drawn as a closed
outline of row toggles, then filled along the rows (examples/stellar's FINISH: per band, each byte XORed with the
one to its left, straight to the LCD).

colour(v) = 1 XOR  XOR_i [v.A > sin(l_i)]  XOR  XOR_j [v.M_j > 0]
  (7 parallels at l_i = -67.5 .. 67.5 degrees: the band parity; 4 meridian planes M_j = -sin(j 45) E1 + cos(j 45) E2:
   the sector parity; the 1 makes longitude 0+, equator band, come out right).
On the visible disc each half-space [v.n > d] is a region bounded by the circle's front arc and an arc of the limb.
So the toggles are:
  - every circle's front arc (the polyline through its points with z > 0, cut where it crosses z = 0);
  - the limb arcs: all on one circle, so their XOR is a few intervals, found by sorting the arcs' ends (where the
    front arcs were cut) once a frame. Which side of each cut is in is tested at one reference angle, in the middle
    of the widest gap between ends, so the test is never close to an end;
  - a fixed template: the limb (when the XOR of the constant terms is 1) and the black ring round the ball.
Each toggle marks the first pixel centre right of where an edge crosses a row's centre line; filling along the row
then gives exactly "pixel centre inside", for every region at once.

    python3 examples/boing/model2.py      # writes boing.gif, prints the mismatch with the exact render
"""
import os
import numpy as np
from PIL import Image
import model as M

W, H, FPS, NF = M.W, M.H, M.FPS, M.NF
R, CX, CY = M.R, M.CX, M.CY
NP = 24                                    # points round each circle
NL = 64                                    # limb polygon vertices

def toggle_edge(D, x0, y0, x1, y1):
    """Toggles for the segment: at each row whose centre it crosses (half-open), the first column centre right of it."""
    if y1 < y0: x0, y0, x1, y1 = x1, y1, x0, y0
    for r in range(int(np.ceil(y0 - 0.5)), int(np.ceil(y1 - 0.5))):
        yc = r + 0.5; x = x0 + (x1 - x0) * (yc - y0) / (y1 - y0)
        c = int(np.ceil(x - 0.5))
        if 0 <= r < H: D[r, min(max(c, 0), W)] ^= True

def scr(v): return CX + R * v[0], CY - R * v[1]
LIMB = [(np.cos(a), np.sin(a)) for a in np.arange(NL) * 2 * np.pi / NL]

def limb_point(a): return CX + R * np.cos(a), CY - R * np.sin(a)

def circles(A, E1, E2):
    """(n, d, points) per edge circle: points in order round it."""
    out = []
    for i in range(1, M.BANDS):
        l = -np.pi / 2 + i * np.pi / M.BANDS
        out.append((A, np.sin(l), [M.point(A, E1, E2, l, t) for t in np.arange(NP + 1) * 2 * np.pi / NP]))
    for j in range(M.SEGS // 2):
        t = j * 2 * np.pi / M.SEGS
        u = np.cos(t) * E1 + np.sin(t) * E2
        n = -np.sin(t) * E1 + np.cos(t) * E2
        out.append((n, 0.0, [np.cos(a) * u - np.sin(a) * A for a in np.arange(NP + 1) * 2 * np.pi / NP]))
    return out

def render(f):
    A, E1, E2 = M.orient(f)
    D = np.zeros((H, W + 1), bool)
    TP = 2 * np.pi
    arcs = []                                                   # limb arcs (from, to), anticlockwise
    full = 1                                                    # the constant term: a whole limb
    cs = circles(A, E1, E2)
    for n, d, pts in cs:
        pts = pts[:NP] + [pts[0]]                               # closed exactly (the same first point)
        outs, ins, poly = [], [], []
        for p, q in zip(pts, pts[1:]):
            if p[2] <= 0 and q[2] <= 0: continue
            if p[2] <= 0 or q[2] <= 0:
                t = p[2] / (p[2] - q[2]); m = p + t * (q - p); m[2] = 0; m /= np.linalg.norm(m)
                ang = np.arctan2(m[1], m[0]) % TP
                if p[2] <= 0: ins.append(ang); p = m
                else: outs.append(ang); q = m
            poly.append((p, q)); toggle_edge(D, *scr(p), *scr(q))
        if outs:                                                # the region (on the arc's left) closes along the limb
            for o in outs:                                      # anticlockwise from where the arc leaves to where it returns
                arcs.append((o, min(ins, key=lambda i: (i - o) % TP)))
        elif poly:                                              # all in front: the region is inside the polygon if it
            area = sum(p[0] * q[1] - q[0] * p[1] for p, q in poly)   # runs anticlockwise, else it's outside (the limb too)
            if area < 0: full ^= 1
        else:                                                   # all behind: the region holds the front or none of it
            full ^= int(n[2] > d)
    # the limb: a full circle if `full`, XOR every arc; parity of arcs covering each stretch between ends
    ends = sorted({x for ab in arcs for x in ab})
    if not ends: ends = [0.0]
    for k in range(len(ends)):
        a0 = ends[k]; a1 = ends[(k + 1) % len(ends)]
        span = (a1 - a0) % TP or TP
        mid = a0 + span / 2
        cov = full ^ (sum(((mid - f) % TP) < ((t - f) % TP) for f, t in arcs) % 2)
        if cov:
            steps = max(1, int(np.ceil(span / (TP / NL))))
            for s_ in range(steps):
                toggle_edge(D, *limb_point(a0 + span * s_ / steps), *limb_point(a0 + span * (s_ + 1) / steps))
    img = np.logical_xor.accumulate(D[:, :W], axis=1)           # FINISH
    return img

def ring_template():
    """The black ring: a circle 1.3 px out, filled (the ball's own fill sits inside it, XORed)."""
    D = np.zeros((H, W + 1), bool)
    a = np.arange(NL + 1) * 2 * np.pi / NL
    for a0, a1 in zip(a, a[1:]):
        toggle_edge(D, CX + (R + 1.3) * np.cos(a0), CY - (R + 1.3) * np.sin(a0), CX + (R + 1.3) * np.cos(a1), CY - (R + 1.3) * np.sin(a1))
    return np.logical_xor.accumulate(D[:, :W], axis=1)

if __name__ == "__main__":
    ring = ring_template(); frames, bad = [], []
    for f in range(NF):
        img = render(f)                                         # True = black chequer square (1), inside the limb polygon
        ins, c = M.exact(f)
        bad.append(int((img != c)[ins].sum()))
        frames.append(~(img ^ ring))                            # True = light: paper white, ring black, ball XOR ring
    print(f"mismatch against the exact render: mean {np.mean(bad):.1f} px, max {max(bad)} of {int(ins.sum())}")
    ims = [Image.fromarray(np.where(fr, 200, 40).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST) for fr in frames]
    tc = [round(i * 100 / FPS) for i in range(len(ims) + 1)]
    ims[0].save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "boing.gif"), save_all=True,
                append_images=ims[1:], duration=[10 * (b - a) for a, b in zip(tc, tc[1:])], loop=0)
    np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "boing.npy"), np.array(frames))
