#!/usr/bin/env python3
"""Free-vertex convex zones: the level format without the grid (floating-point model, stage 1).

A level is a set of convex zones, each a polygon with free vertices (any coordinates, counter-clockwise)
and a floor and a ceiling that are planes, h = a + b x + c y (a flat zone has b = c = 0; a ramp doesn't).

Offline:
  - merge(): neighbouring zones with the same key (the same floor and ceiling) become one wherever their
    union is still convex (the union's hull has the two areas' sum);
  - sides(): each zone's edges, split wherever the zone on the far side changes (no zone: a wall);
    edges may meet other zones' edges anywhere along them (T-junctions are fine);
  - runs(): wall sides that continue each other in a straight line, in one zone or across neighbours,
    share a run id. With no textures such a seam is invisible, so a corner line is drawn only where
    the run changes: at a true corner.
Each frame (this model): per screen column, a ray from the eye through the camera's zone and on through
openings, as the grid renderer's draw does in effect; walls are white, floors, ramps and ceilings black;
a dot row along each step's or lintel's edge where it is seen against the floor or ceiling beyond;
a black line where the visible wall's run changes between columns.
"""
import math
import numpy as np

W, H, F = 96, 64, 60.0
EPS = 1e-6


def area(p):
    return sum(p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1] for i in range(len(p))) / 2


def hull(pts):
    pts = sorted(set((round(x, 6), round(y, 6)) for x, y in pts))
    if len(pts) < 3: return pts
    def half(ps):
        h = []
        for p in ps:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= EPS: h.pop()
            h.append(p)
        return h
    lo, hi = half(pts), half(pts[::-1])
    return lo[:-1] + hi[:-1]


def clean(p):
    """Drop repeated and collinear vertices (a convex polygon's corners only)."""
    q = []
    for v in p:
        if not q or abs(v[0] - q[-1][0]) > EPS or abs(v[1] - q[-1][1]) > EPS: q.append(v)
    if len(q) > 1 and abs(q[0][0] - q[-1][0]) <= EPS and abs(q[0][1] - q[-1][1]) <= EPS: q.pop()
    out = []
    for i in range(len(q)):
        a, b, c = q[i - 1], q[i], q[(i + 1) % len(q)]
        if abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) > 1e-3: out.append(b)
    return out if area(out) > 0 else out[::-1]                  # (counter-clockwise)


def overlap(e, f):
    """Edges e = (p, q), f = (r, s): the parameter interval of e shared with f, if they're collinear and opposed."""
    (p, q), (r, s) = e, f
    dx, dy = q[0] - p[0], q[1] - p[1]; L2 = dx * dx + dy * dy
    if L2 < EPS: return None
    for v in (r, s):
        if abs(dx * (v[1] - p[1]) - dy * (v[0] - p[0])) / math.sqrt(L2) > 0.01: return None
    if dx * (s[0] - r[0]) + dy * (s[1] - r[1]) >= 0: return None
    t0 = ((s[0] - p[0]) * dx + (s[1] - p[1]) * dy) / L2; t1 = ((r[0] - p[0]) * dx + (r[1] - p[1]) * dy) / L2
    a, b = max(0.0, t0), min(1.0, t1)
    return (a, b) if b - a > 1e-6 else None


def edges(p): return [(p[i], p[(i + 1) % len(p)]) for i in range(len(p))]


def merge(zones):
    """zones: [dict(poly, key, ...)]; merge neighbours of one key while their union stays convex."""
    zs = [dict(z, poly=clean(z["poly"])) for z in zones]
    changed = True
    while changed:
        changed = False
        for i in range(len(zs)):
            for j in range(i + 1, len(zs)):
                a, b = zs[i], zs[j]
                if a["key"] != b["key"]: continue
                if not any(overlap(e, f) for e in edges(a["poly"]) for f in edges(b["poly"])): continue
                h = hull(a["poly"] + b["poly"])
                if abs(area(h) - area(a["poly"]) - area(b["poly"])) < 1e-3 * max(1.0, area(h)):
                    zs[i] = dict(a, poly=clean(h)); zs.pop(j); changed = True; break
            if changed: break
    return zs


def sides(zones):
    """Per zone: [(p, q, far zone or None)], the edges split where the far side changes."""
    out = []
    for zi, z in enumerate(zones):
        ss = []
        for e in edges(z["poly"]):
            cuts = []
            for zj, o in enumerate(zones):
                if zj == zi: continue
                for f in edges(o["poly"]):
                    iv = overlap(e, f)
                    if iv: cuts.append((iv[0], iv[1], zj))
            cuts.sort(); t = 0.0; parts = []
            for a, b, zj in cuts:
                if a > t + 1e-6: parts.append((t, a, None))
                parts.append((max(a, t), b, zj)); t = max(t, b)
            if t < 1 - 1e-6: parts.append((t, 1.0, None))
            (p, q) = e
            P = lambda t: (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))
            for a, b, zj in parts:
                if ss and ss[-1][2] == zj and abs(a) < 1e-9 and False: pass
                ss.append((P(a), P(b), zj))
        merged = []                                             # (continuations within one zone: one side)
        for s in ss:
            if merged and merged[-1][2] == s[2] and abs(cross(merged[-1][0], merged[-1][1], s[1])) < 1e-3 and close(merged[-1][1], s[0]):
                merged[-1] = (merged[-1][0], s[1], s[2])
            else: merged.append(s)
        if len(merged) > 1 and merged[0][2] == merged[-1][2] and abs(cross(merged[-1][0], merged[-1][1], merged[0][1])) < 1e-3 and close(merged[-1][1], merged[0][0]):
            merged[0] = (merged[-1][0], merged[0][1], merged[0][2]); merged.pop()
        out.append(merged)
    return out


def cross(a, b, c): return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
def close(a, b): return abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6
def near(a, b): return math.dist(a, b) < 0.05


def runs(zones, sd):
    """Wall sides that continue each other in a straight line (in any zones) get one run id."""
    walls = [(zi, k) for zi in range(len(sd)) for k, s in enumerate(sd[zi]) if s[2] is None]
    rid = {w: n for n, w in enumerate(walls)}
    def find(w):
        while rid[w] != w if isinstance(rid[w], tuple) else False: w = rid[w]
        return w
    parent = {w: w for w in walls}
    def root(w):
        while parent[w] != w: w = parent[w]
        return w
    for u in walls:
        for v in walls:
            if u >= v: continue
            (p, q, _), (r, s, _) = sd[u[0]][u[1]], sd[v[0]][v[1]]
            if abs(cross(p, q, r)) < 0.05 * math.dist(p, q) and abs(cross(p, q, s)) < 0.05 * math.dist(p, q) \
                    and (near(q, r) or near(s, p)) and (q[0] - p[0]) * (s[0] - r[0]) + (q[1] - p[1]) * (s[1] - r[1]) > 0:
                parent[root(u)] = root(v)
    roots = {}
    return {w: roots.setdefault(root(w), len(roots)) for w in walls}


def height(pl, x, y): return pl[0] + pl[1] * x + pl[2] * y


def zone_at(zones, x, y):
    for zi, z in enumerate(zones):
        p = z["poly"]
        if all(cross(p[i], p[(i + 1) % len(p)], (x, y)) >= -1e-6 for i in range(len(p))): return zi
    return None


def render(zones, sd, rn, x, y, ang, eye):
    """ang: 0 along +y, clockwise (radians); eye: height of the eye (absolute). True: a white pixel."""
    img = np.zeros((H, W), bool)
    fx, fy = math.sin(ang), math.cos(ang); rx, ry = fy, -fx
    z0 = zone_at(zones, x, y); lastrun = [None] * W; span = [(0, 0)] * W; CR = []
    for c in range(W):
        t = (c + 0.5 - W / 2) / F; dx, dy = fx + t * rx, fy + t * ry
        zi, top, bot, depth = z0, 0.0, float(H), 0.0
        Y = lambda h, d: H / 2 + F * (eye - h) / d
        for _ in range(64):
            best = None
            for k, (p, q, far) in enumerate(sd[zi]):
                ex, ey = q[0] - p[0], q[1] - p[1]; den = dx * ey - dy * ex
                if abs(den) < 1e-12: continue
                s = ((p[0] - x) * ey - (p[1] - y) * ex) / den; u = ((p[0] - x) * dy - (p[1] - y) * dx) / den
                if s > depth - 1e-9 and -1e-9 <= u <= 1 + 1e-9 and cross(p, q, (x, y)) >= -1e-9 and (best is None or s < best[0]):
                    best = (s, k, far)
            if best is None: break
            s, k, far = best; hx, hy = x + s * dx, y + s * dy; depth = s
            z = zones[zi]; ff, fc = height(z["floor"], hx, hy), height(z["ceil"], hx, hy)
            if far is None:
                a, b = max(top, Y(fc, s)), min(bot, Y(ff, s))
                if b > a: img[int(round(a)):int(round(b)), c] = True
                lastrun[c] = rn.get((zi, k)); span[c] = (int(round(a)), int(round(b))); break
            o = zones[far]; bf, bc = height(o["floor"], hx, hy), height(o["ceil"], hx, hy)
            if bc < fc:
                a, b = max(top, Y(fc, s)), min(bot, Y(max(bc, ff), s))
                if b > a: img[int(round(a)):int(round(b)), c] = True
                yl = Y(bc, s)                                   # the lintel's edge, seen from below
                if top <= yl < bot and c % 2 == 0 and bc > ff and bc <= eye: CR.append((yl, c))   # (seen from above: white on white)
            if bf > ff:
                a, b = max(top, Y(min(bf, fc), s)), min(bot, Y(ff, s))
                if b > a: img[int(round(a)):int(round(b)), c] = True
            elif bf < ff:                                       # a step down: its edge, seen from above
                yl = Y(ff, s)
                if top <= yl < bot and c % 2 == 0: CR.append((yl + (1 if fold(z, o, (hx, hy), (hx, hy)) & 4 else 0), c))
            if bf > ff and bf < fc and bf >= eye:                 # a step's top edge, seen from below: white on white
                yl = Y(bf, s)
                if top <= yl < bot and c % 2 == 0: CR.append((yl, c))
            if bc > fc:                                             # the ceiling steps up: black on black
                yl = Y(fc, s)
                if top <= yl < bot and c % 2 == 0: CR.append((yl, c))
            fb = fold(z, o, (hx, hy), (hx, hy))                     # a bend, no step: black on black
            for bit, hh in ((1, ff), (2, fc)):
                yl = Y(hh, s)
                if fb & bit and top <= yl < bot and c % 2 == 0: CR.append((yl, c))
            top = max(top, Y(min(fc, bc), s)); bot = min(bot, Y(max(ff, bf), s))
            if bot <= top: break
            zi = far
    for yl, c in CR: img[min(H - 1, int(round(yl))), c] ^= True       # creases: flip the edge's row
    for c in range(1, W):                                       # corner lines: where the wall's run changes
        if lastrun[c] is not None and lastrun[c - 1] is not None and lastrun[c] != lastrun[c - 1]:
            r0, r1 = max(span[c][0], span[c - 1][0]), min(span[c][1], span[c - 1][1])   # (only where both walls are)
            col = img[r0:r1, c] & img[r0:r1, c - 1]; img[r0:r1, c][col] = False
    return img


# ================================================================ stage 2: draw trees and the byte format
def opens(zones, zi, side):
    """Can a ray see through this side at all (some height range shared somewhere along it)?"""
    p, q, far = side
    if far is None: return False
    a, b = zones[zi], zones[far]
    for t in (0.0, 0.5, 1.0):
        x, y = p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])
        if min(height(a["ceil"], x, y), height(b["ceil"], x, y)) > max(height(a["floor"], x, y), height(b["floor"], x, y)) + EPS:
            return True
    return False


def exit_side(zones, sd, zi, x, y, dx, dy):
    best = None
    for k, (p, q, far) in enumerate(sd[zi]):
        ex, ey = q[0] - p[0], q[1] - p[1]; den = dx * ey - dy * ex
        if den <= 1e-12: continue                                # (leaving only: the ray crosses the side outward)
        s = ((p[0] - x) * ey - (p[1] - y) * ex) / den; u = ((p[0] - x) * dy - (p[1] - y) * dx) / den
        if s >= -1e-9 and -1e-9 <= u <= 1 + 1e-9 and (best is None or s < best[0]): best = (s, k)
    return best


def build_tree(zones, sd, zi, spacing=8.0, rays=720, depth=32):
    """{chain (opening side ids crossed, as (zone, side)): set of side indices of the zone reached, drawn}.
    Plan rays from points across the zone (a lattice, plus points just inside each corner), every direction."""
    p = zones[zi]["poly"]; xs = [v[0] for v in p]; ys = [v[1] for v in p]
    pts = [(x, y) for x in np.arange(min(xs) + spacing / 2, max(xs), spacing) for y in np.arange(min(ys) + spacing / 2, max(ys), spacing)
           if all(cross(p[i], p[(i + 1) % len(p)], (x, y)) > 1e-6 for i in range(len(p)))]
    cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
    pts += [(v[0] + 0.02 * (cx - v[0]), v[1] + 0.02 * (cy - v[1])) for v in p] + [(cx, cy)]
    tree = {}
    for x0, y0 in pts:
        for k in range(rays):
            a = 2 * math.pi * (k + 0.5) / rays; dx, dy = math.sin(a), math.cos(a)
            z, x, y, chain = zi, x0, y0, ()
            for _ in range(depth):
                r = exit_side(zones, sd, z, x, y, dx, dy)
                if r is None: break
                s, k2 = r; tree.setdefault(chain, set()).add(k2)
                if not opens(zones, z, sd[z][k2]): break
                chain += ((z, k2),); x, y = x + dx * (s + 1e-7), y + dy * (s + 1e-7); z = sd[z][k2][2]
    return tree


# ---- the byte format (little-endian 16-bit fields where a count can pass 255)
#   vertices:  x, y (16-bit signed, level units)
#   heights:   value (16-bit signed)
#   side:      v0, v1 (16), far zone (8; 0xFF: a wall), run (16; for a wall; for an opening, fold bits:
#              1 the floor bends here, 2 the ceiling bends: same height, a different slope; 4 the floor slopes),
#              heights at v0 and v1: own floor, own ceiling, far floor, far ceiling (8 indices)
#   zone:      floor, ceiling planes are only offline; the sides carry their end heights
#   tree node: depth (8), skip to the next node of depth <= this one (16), opening side (16; 0xFFFF at
#              the root), n (8), side ids (16 each)
def fold(z, o, p, q):
    """An opening's fold bits: 1 where the floor bends without a step, 2 the ceiling; 4 the own floor slopes."""
    f = 0
    for bit, key in ((1, "floor"), (2, "ceil")):
        if z[key] != o[key] and all(abs(height(z[key], *v) - height(o[key], *v)) < 0.5 for v in (p, q)): f |= bit
    if z["floor"][1] or z["floor"][2]: f |= 4                    # a sloped floor: its step-down dots go a row inside
    return f

def build_format(zones, sd, rn, trees):
    verts, vid = [], {}
    def V(p):
        k = (round(p[0]), round(p[1]))
        if k not in vid: vid[k] = len(verts); verts.append(k)
        return vid[k]
    hts, hid = [], {}
    def Hh(h):
        k = round(h)
        if k not in hid: hid[k] = len(hts); hts.append(k)
        return hid[k]
    gid, sides = {}, []
    for zi in range(len(sd)):
        for k, (p, q, far) in enumerate(sd[zi]):
            gid[(zi, k)] = len(sides); z = zones[zi]
            hs = []
            for (x, y) in (p, q):
                hs += [Hh(height(z["floor"], x, y)), Hh(height(z["ceil"], x, y))]
                o = zones[far] if far is not None else z
                hs += [Hh(height(o["floor"], x, y)), Hh(height(o["ceil"], x, y))]
            run = rn.get((zi, k), 0xFFFF) if far is None else fold(z, zones[far], p, q)
            sides.append((V(p), V(q), 0xFF if far is None else far, run, hs))
    assert len(hts) <= 255 and len(zones) < 255 and len(sides) < 0xFFFF
    sb = bytearray()
    for v0, v1, far, run, hs in sides:
        sb += v0.to_bytes(2, "little") + v1.to_bytes(2, "little") + bytes([far]) + run.to_bytes(2, "little") + bytes(hs)
    tb_all = []
    for zi, tree in enumerate(trees):
        kids = {}
        for ch in tree:
            if ch: kids.setdefault(ch[:-1], []).append(ch)
        out = bytearray()
        def node(ch):
            start = len(out); ss = sorted(tree[ch]); zz = ch[-1] and sd[ch[-1][0]][ch[-1][1]][2] if ch else zi
            g = gid[ch[-1]] if ch else 0xFFFF
            out.extend(bytes([len(ch)]) + b"\0\0" + g.to_bytes(2, "little") + bytes([len(ss)]))
            for s in ss: out.extend(gid[(zz, s)].to_bytes(2, "little"))
            for k2 in sorted(kids.get(ch, [])): node(k2)
            out[start + 1:start + 3] = (len(out) - start).to_bytes(2, "little")
        node(())
        tb_all.append(bytes(out))
    vb = b"".join(int(x).to_bytes(2, "little", signed=True) + int(y).to_bytes(2, "little", signed=True) for x, y in verts)
    hb = b"".join(int(h).to_bytes(2, "little", signed=True) for h in hts)
    return dict(verts=verts, hts=hts, sides=sides, sb=bytes(sb), tb=tb_all, vb=vb, hb=hb, gid=gid)


SIDE_BYTES = 15


def render_bytes(fmt, z0, x, y, ang, eye):
    """From the bytes alone: walk the camera zone's tree; per node, the window is its chain of openings,
    each an x range and a top and a bottom (per column, from the opening's end heights); draw its sides'
    white faces inside it; floors and ceilings are whatever is left. Dots and corner lines as render()."""
    sb, verts, hts = fmt["sb"], fmt["verts"], fmt["hts"]
    def side(g):
        b = sb[SIDE_BYTES * g:SIDE_BYTES * (g + 1)]
        v0, v1 = int.from_bytes(b[0:2], "little"), int.from_bytes(b[2:4], "little")
        far, run = b[4], int.from_bytes(b[5:7], "little")
        h = [hts[i] for i in b[7:15]]
        return verts[v0], verts[v1], far, run, h
    img = np.zeros((H, W), bool)
    fx, fy = math.sin(ang), math.cos(ang); rx, ry = fy, -fx
    Y = lambda h, d: H / 2 + F * (eye - h) / d
    def cols(g):
        """Per column the side covers: (depth, t along it), by the column's ray (as the caster's)."""
        p, q, far, run, h = side(g); out = {}
        ex, ey = q[0] - p[0], q[1] - p[1]
        if (ex * (y - p[1]) - ey * (x - p[0])) < -1e-9: return out              # seen from behind
        for c in range(W):
            t = (c + 0.5 - W / 2) / F; dx, dy = fx + t * rx, fy + t * ry
            den = dx * ey - dy * ex
            if abs(den) < 1e-12: continue
            s = ((p[0] - x) * ey - (p[1] - y) * ex) / den; u = ((p[0] - x) * dy - (p[1] - y) * dx) / den
            if s > 1e-9 and -1e-9 <= u <= 1 + 1e-9: out[c] = (s, u)
        return out
    lerp = lambda a, b, u: a + u * (b - a)
    lastrun = [None] * W; lastdepth = [1e30] * W; span = [(0, 0)] * W; CR = []
    tb = fmt["tb"][z0]; o = 0; stack = []                       # stack[d]: the window at depth d: {c: (top, bot)}
    full = {c: (0.0, float(H)) for c in range(W)}
    while o < len(tb):
        d = tb[o]; skip = int.from_bytes(tb[o + 1:o + 3], "little"); g = int.from_bytes(tb[o + 3:o + 5], "little"); n = tb[o + 5]
        ss = [int.from_bytes(tb[o + 6 + 2 * i:o + 8 + 2 * i], "little") for i in range(n)]
        del stack[d:]
        win = full if d == 0 else stack[d - 1]
        if d > 0:                                               # this node's window: the parent's, cut by the opening
            p, q, far, run, h = side(g); cw = cols(g); nw = {}
            for c, (s, u) in cw.items():
                if c not in win: continue
                ff, fc, bf, bc = lerp(h[0], h[4], u), lerp(h[1], h[5], u), lerp(h[2], h[6], u), lerp(h[3], h[7], u)
                tp, bt = max(win[c][0], Y(min(fc, bc), s)), min(win[c][1], Y(max(ff, bf), s))
                if bt > tp: nw[c] = (tp, bt)
            win = nw
            if not win: o += skip; continue
        stack.append(win)
        for gg in ss:
            p, q, far, run, h = side(gg); cw = cols(gg)
            for c, (s, u) in cw.items():
                if c not in win: continue
                top, bot = win[c]
                ff, fc, bf, bc = lerp(h[0], h[4], u), lerp(h[1], h[5], u), lerp(h[2], h[6], u), lerp(h[3], h[7], u)
                if far == 0xFF:
                    a, b = max(top, Y(fc, s)), min(bot, Y(ff, s))
                    if b > a: img[int(round(a)):int(round(b)), c] = True
                    if bot > top: lastrun[c] = run; span[c] = (int(round(a)), int(round(b)))
                    continue
                if bc < fc:
                    a, b = max(top, Y(fc, s)), min(bot, Y(max(bc, ff), s))
                    if b > a: img[int(round(a)):int(round(b)), c] = True
                    yl = Y(bc, s)
                    if top <= yl < bot and c % 2 == 0 and bc > ff and bc <= eye: CR.append((yl, c))   # (seen from above: white on white)
                if bf > ff:
                    a, b = max(top, Y(min(bf, fc), s)), min(bot, Y(ff, s))
                    if b > a: img[int(round(a)):int(round(b)), c] = True
                elif bf < ff:
                    yl = Y(ff, s)
                    if top <= yl < bot and c % 2 == 0: CR.append((yl + (1 if run & 4 else 0), c))   # (a ramp's: a row inside)
                if bf > ff and bf < fc and bf >= eye:                 # a step's top edge, seen from below: white on white
                    yl = Y(bf, s)
                    if top <= yl < bot and c % 2 == 0: CR.append((yl, c))
                if bc > fc:                                             # the ceiling steps up: black on black
                    yl = Y(fc, s)
                    if top <= yl < bot and c % 2 == 0: CR.append((yl, c))
                for bit, hh in ((1, ff), (2, fc)):                      # a bend, no step: black on black
                    yl = Y(hh, s)
                    if far != 0xFF and run & bit and top <= yl < bot and c % 2 == 0: CR.append((yl, c))
        o += 6 + 2 * n
    for yl, c in CR: img[min(H - 1, int(round(yl))), c] ^= True       # creases: flip the edge's row
    for c in range(1, W):
        if lastrun[c] not in (None, 0xFFFF) and lastrun[c - 1] not in (None, 0xFFFF) and lastrun[c] != lastrun[c - 1]:
            r0, r1 = max(span[c][0], span[c - 1][0]), min(span[c][1], span[c - 1][1])   # (only where both walls are)
            col = img[r0:r1, c] & img[r0:r1, c - 1]; img[r0:r1, c][col] = False
    return img


# ================================================================ simplifying the outline
def wall_loops(sd):
    """The walls chained end to end into closed loops of points."""
    segs = [(p, q) for ss in sd for p, q, far in ss if far is None]
    nxt = {}
    for p, q in segs: nxt[(round(p[0], 3), round(p[1], 3))] = (round(q[0], 3), round(q[1], 3))
    loops, seen = [], set()
    for s in nxt:
        if s in seen: continue
        loop, v = [], s
        while v not in seen and v in nxt: seen.add(v); loop.append(v); v = nxt[v]
        loops.append(loop)
    return loops


def dp(pts, tol):
    """Douglas-Peucker on an open chain: the indices kept."""
    keep = {0, len(pts) - 1}; st = [(0, len(pts) - 1)]
    while st:
        i, j = st.pop(); a, b = pts[i], pts[j]; L = math.dist(a, b) or 1.0; best, k = 0.0, None
        for m in range(i + 1, j):
            dd = abs(cross(a, b, pts[m])) / L
            if dd > best: best, k = dd, m
        if k is not None and best > tol: keep.add(k); st += [(i, k), (k, j)]
    return sorted(keep)


def conform(polys, extra=()):
    """Insert into each polygon's edges every other vertex lying on them (no T-junctions left)."""
    pts = {v for p in polys for v in p} | set(extra); out = []
    for p in polys:
        q = []
        for i in range(len(p)):
            a, b = p[i], p[(i + 1) % len(p)]; q.append(a)
            L = math.dist(a, b)
            if L < 1e-9: continue
            on = []
            for v in pts:
                if v in (a, b): continue
                t = ((v[0] - a[0]) * (b[0] - a[0]) + (v[1] - a[1]) * (b[1] - a[1])) / (L * L)
                if 1e-6 < t < 1 - 1e-6 and abs(cross(a, b, v)) / L < 0.01: on.append((t, v))
            q += [v for _, v in sorted(on)]
        out.append(q)
    return out


def convex(p):
    return len(p) >= 3 and all(cross(p[i - 1], p[i], p[(i + 1) % len(p)]) >= -1e-6 for i in range(len(p)))


def simplify(zones, sd, tol):
    """Straighten the outline (the longest wall loop; holes such as pillars are kept), one vertex at a time,
    smallest deviation first: a vertex within tol of the line through its two outline neighbours moves onto
    it, in every zone that uses it, if every such zone stays convex; zones flattened to nothing go."""
    R = lambda v: (round(v[0], 3), round(v[1], 3))
    zs = conform([list(map(R, z["poly"])) for z in zones])
    outer = max(wall_loops(sd), key=len); moved = 0
    allv = {v for z in zs for v in z}                               # (the outline too: every vertex on it)
    outer = conform([outer], extra=allv)[0]
    while True:
        n = len(outer); best = None
        for i in range(n):
            a, v, b = outer[i - 1], outer[i], outer[(i + 1) % n]
            L = math.dist(a, b)
            if L < 1e-9: continue
            dd = abs(cross(a, b, v)) / L
            if dd <= tol and (best is None or dd < best[0]): best = (dd, i)
        if best is None: break
        cand = sorted(((abs(cross(outer[i - 1], outer[(i + 1) % n], outer[i])) / max(1e-9, math.dist(outer[i - 1], outer[(i + 1) % n])), i)
                       for i in range(n)))
        done = False
        for dd, i in cand:
            if dd > tol: break
            a, v, b = outer[i - 1], outer[i], outer[(i + 1) % n]
            dx, dy = b[0] - a[0], b[1] - a[1]; t = ((v[0] - a[0]) * dx + (v[1] - a[1]) * dy) / (dx * dx + dy * dy)
            w = R((a[0] + t * dx, a[1] + t * dy))
            new = [[w if u == v else u for u in z] for z in zs]
            ok = True
            for z0, z1 in zip(zs, new):
                if z0 is z1 or v not in z0: continue
                c = clean(z1)
                if len(c) >= 3 and area(c) > 1.0 and not convex(c): ok = False; break
            if not ok: continue
            zs = new; outer = outer[:i] + outer[i + 1:] if dd > 1e-6 or True else outer; moved += 1; done = True; break
        if not done: break
    out = []
    for z, poly in zip(zones, zs):
        c = clean(poly)
        if len(c) >= 3 and area(c) > 1.0: out.append(dict(z, poly=c))
    return out, moved


# ================================================================ stage 3: walking openings at run time
def zone_bytes(sd, gid):
    """Per zone: n (8), then its side ids (16 each); no draw trees."""
    zb, offs = bytearray(), []
    for zi, ss in enumerate(sd):
        offs.append(len(zb)); zb.append(len(ss))
        for k in range(len(ss)): zb += gid[(zi, k)].to_bytes(2, "little")
    return bytes(zb), offs


def render_walk(fmt, zb, offs, z0, x, y, ang, eye, stats=None):
    """From the bytes alone: draw the camera zone's sides that face the eye inside the window (the whole
    screen at first); through each opening whose window is not empty, the zone beyond, with the window
    narrowed to the opening (per column: below its lower top, above its higher bottom). Exact: nothing is
    sampled offline. stats: counts of zones entered, sides drawn and window columns."""
    sb, verts, hts = fmt["sb"], fmt["verts"], fmt["hts"]
    img = np.zeros((H, W), bool)
    fx, fy = math.sin(ang), math.cos(ang); rx, ry = fy, -fx
    Y = lambda h, d: H / 2 + F * (eye - h) / d
    lerp = lambda a, b, u: a + u * (b - a)
    lastrun = [None] * W; span = [(0, 0)] * W; CR = []
    if stats is not None: stats.update(zones=0, sides=0, columns=0, depth=0)
    def side(g):
        b = sb[SIDE_BYTES * g:SIDE_BYTES * (g + 1)]
        return (verts[int.from_bytes(b[0:2], "little")], verts[int.from_bytes(b[2:4], "little")], b[4],
                int.from_bytes(b[5:7], "little"), [hts[i] for i in b[7:15]])
    def cols(p, q, win):
        ex, ey = q[0] - p[0], q[1] - p[1]; out = {}
        if (ex * (y - p[1]) - ey * (x - p[0])) < -1e-9: return out             # faces away
        for c in win:
            t = (c + 0.5 - W / 2) / F; dx, dy = fx + t * rx, fy + t * ry
            den = dx * ey - dy * ex
            if abs(den) < 1e-12: continue
            s = ((p[0] - x) * ey - (p[1] - y) * ex) / den; u = ((p[0] - x) * dy - (p[1] - y) * dx) / den
            if s > 1e-9 and -1e-9 <= u <= 1 + 1e-9: out[c] = (s, u)
        return out
    def walk(zi, win, depth):
        if stats is not None:
            stats["zones"] += 1; stats["columns"] += len(win); stats["depth"] = max(stats["depth"], depth)
        o = offs[zi]; n = zb[o]
        for i in range(n):
            g = int.from_bytes(zb[o + 1 + 2 * i:o + 3 + 2 * i], "little")
            p, q, far, run, h = side(g); cw = cols(p, q, win)
            if not cw: continue
            if stats is not None: stats["sides"] += 1
            nw = {}
            for c, (s, u) in cw.items():
                top, bot = win[c]
                ff, fc, bf, bc = lerp(h[0], h[4], u), lerp(h[1], h[5], u), lerp(h[2], h[6], u), lerp(h[3], h[7], u)
                if far == 0xFF:
                    a, b = max(top, Y(fc, s)), min(bot, Y(ff, s))
                    if b > a: img[int(round(a)):int(round(b)), c] = True
                    lastrun[c] = run; span[c] = (int(round(a)), int(round(b))); continue
                if bc < fc:
                    a, b = max(top, Y(fc, s)), min(bot, Y(max(bc, ff), s))
                    if b > a: img[int(round(a)):int(round(b)), c] = True
                    yl = Y(bc, s)
                    if top <= yl < bot and c % 2 == 0 and bc > ff and bc <= eye: CR.append((yl, c))   # (seen from above: white on white)
                if bf > ff:
                    a, b = max(top, Y(min(bf, fc), s)), min(bot, Y(ff, s))
                    if b > a: img[int(round(a)):int(round(b)), c] = True
                elif bf < ff:
                    yl = Y(ff, s)
                    if top <= yl < bot and c % 2 == 0: CR.append((yl + (1 if run & 4 else 0), c))   # (a ramp's: a row inside)
                if bf > ff and bf < fc and bf >= eye:                 # a step's top edge, seen from below: white on white
                    yl = Y(bf, s)
                    if top <= yl < bot and c % 2 == 0: CR.append((yl, c))
                if bc > fc:                                             # the ceiling steps up: black on black
                    yl = Y(fc, s)
                    if top <= yl < bot and c % 2 == 0: CR.append((yl, c))
                for bit, hh in ((1, ff), (2, fc)):                      # a bend, no step: black on black
                    yl = Y(hh, s)
                    if far != 0xFF and run & bit and top <= yl < bot and c % 2 == 0: CR.append((yl, c))
                tp, bt = max(top, Y(min(fc, bc), s)), min(bot, Y(max(ff, bf), s))
                if bt > tp: nw[c] = (tp, bt)
            if far != 0xFF and nw: walk(far, nw, depth + 1)
    walk(z0, {c: (0.0, float(H)) for c in range(W)}, 0)
    for yl, c in CR: img[min(H - 1, int(round(yl))), c] ^= True       # creases: flip the edge's row
    for c in range(1, W):
        if lastrun[c] not in (None, 0xFFFF) and lastrun[c - 1] not in (None, 0xFFFF) and lastrun[c] != lastrun[c - 1]:
            r0, r1 = max(span[c][0], span[c - 1][0]), min(span[c][1], span[c - 1][1])   # (only where both walls are)
            col = img[r0:r1, c] & img[r0:r1, c - 1]; img[r0:r1, c][col] = False
    return img
