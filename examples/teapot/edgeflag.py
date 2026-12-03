"""Edge-flag (XOR fill) teapot: a Python prototype of a real-time renderer for the fx-7000G.

The teapot of utah.py, turned to any orientation and drawn orthographically without a z-buffer:

- Every part is a grid of quads in its own parameters, cut along the checker boundaries, so each
  quad has one colour. The grids are built once; a frame only transforms the vertices.
- Orthographic projection is linear, so a quad faces you exactly when its projected area is
  positive: back faces are culled with a 2D cross product, no normals needed.
- Each part is convex or nearly so, so its front faces never overlap on screen. The part's picture
  is then the XOR of its front quads' outlines, filled: every edge toggles a flag in each pixel row
  it crosses, and one running XOR along each row turns the flags into solid areas. An edge shared by
  two quads of the same colour toggles twice and cancels, so only checker boundaries, silhouettes
  and the part's own open boundaries are ever drawn. A second fill with every quad weighted 1 gives
  the part's coverage mask.
- Parts are painted back to front by the depth of a reference point, through their masks.

`zbuffer()` renders the same quads with a depth buffer, as the ground truth for the painter's
order and the fill, and `utah.render()` (the ray-marched original) checks the model at its own view.
Run it to write edgeflag-views.png and print the per-frame cost counts the calculator would face.
"""
import math, os, sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import utah as U

W, H = 95, 63
C0 = np.array([U.XC, U.YC, 0.0])               # turned about this point; utah's view centre
RANK = {'body': 0, 'rim': 0, 'lid': 0, 'knob': 1, 'spout': 1, 'handle': 1}


# ---------------------------------------------------------------- model: quad grids, one colour each

def body_R(y):
    return -.9117*y*y + 1.6647*y + 1.2451 if y <= .9 else -.1476*y*y + .1357*y + 2.012


def lid_R(y):
    return 1.3 if y < 2.42 else .75 + .55*math.cos(math.radians(600*(y - 2.42)))


def splits(lo, hi, cuts, n):
    """lo..hi cut at every value in cuts, each piece split into n."""
    ks = [lo] + [c for c in cuts if lo < c < hi] + [hi]
    return [a + (b - a)*i/n for a, b in zip(ks, ks[1:]) for i in range(n)] + [hi]


def body_colour(x, y, z):
    return U.shade('body', None, x, y, z)


class Part:
    def __init__(self, name, ref):
        self.name, self.ref, self.V, self.Q = name, np.array(ref, float), [], []

    def vert(self, p):
        self.V.append(p); return len(self.V) - 1

    def grid(self, pts, colour, inside, wrap):
        """pts[i][j]: rows i, columns j (wrapping round if wrap). Quads get colour(centre) and are
        wound so their normal points away from inside(centre)."""
        idx = [[self.vert(p) for p in row] for row in pts]
        nj = len(pts[0]) if wrap else len(pts[0]) - 1
        for i in range(len(pts) - 1):
            for j in range(nj):
                j1 = (j + 1) % len(pts[0])
                q = [idx[i][j], idx[i][j1], idx[i + 1][j1], idx[i + 1][j]]
                P = [np.array(self.V[k]) for k in q]
                c = sum(P)/4
                n = np.cross(P[2] - P[0], P[3] - P[1])
                if np.linalg.norm(n) < 1e-12: continue
                if np.dot(n, c - inside(c)) < 0: q = q[::-1]
                self.Q.append((q, colour(*c), octa(n/np.linalg.norm(n)*(1 if np.dot(n, c - inside(c)) > 0 else -1))))

    def done(self):
        self.V = np.array(self.V); return self


def revolution(name, ref, ys, R, colour, th, cap_lo=False, cap_hi=False, inside=None):
    p = Part(name, ref)
    ins = inside or (lambda c: np.array([0, c[1], 0]))
    ring = lambda y, r: [(r*math.cos(t), y, r*math.sin(t)) for t in th]
    p.grid([ring(y, R(y)) for y in ys], colour, ins, True)
    for y, on, sgn in ((ys[0], cap_lo, 1), (ys[-1], cap_hi, -1)):
        if on:
            rs = [R(y)*k/3 for k in range(4)]
            p.grid([ring(y, r) for r in rs], colour, lambda c, y=y, s=sgn: np.array([0, y + s, 0]), True)
    return p.done()


def tube(name, ref, pts, radius, depth, colour, nphi=12, nseg=2, cap_end=False):
    """utah.py's tubes: centre line in the x-y plane, an elliptical section with in-plane radius r and
    z radius depth(r). Section normals are averaged at the joints so the pieces meet."""
    p = Part(name, ref)
    P = [np.array(q[:2], float) for q in pts]
    tang = []
    for k in range(len(P)):
        d = P[min(k + 1, len(P) - 1)] - P[max(k - 1, 0)]
        tang.append(d/np.linalg.norm(d))
    rows, us = [], []
    for k in range(len(P) - 1):
        for s in [i/nseg for i in range(nseg)] + ([1.0] if k == len(P) - 2 else []):
            c = P[k]*(1 - s) + P[k + 1]*s
            t = tang[k]*(1 - s) + tang[k + 1]*s; t /= np.linalg.norm(t)
            nrm = np.array([-t[1], t[0]]); r = radius(k, s)
            rows.append([(c[0] + r*math.cos(f)*nrm[0], c[1] + r*math.cos(f)*nrm[1], depth(r)*math.sin(f))
                         for f in [2*math.pi*(i + .5)/nphi for i in range(nphi)]])
            us.append(k + s)
    cl = lambda c: np.array([*min(((P[k]*(1 - s) + P[k + 1]*s) for k in range(len(P) - 1) for s in np.linspace(0, 1, 9)),
                                   key=lambda q: np.hypot(*(q - c[:2]))), 0])
    p.grid(rows, colour, cl, True)
    if cap_end:
        e = rows[-1]; m = np.mean(e, axis=0)
        p.grid([[tuple(m + (np.array(v) - m)*k/2) for v in e] for k in range(3)], colour,
               lambda c: np.array([*P[-2], 0]), True)
    return p.done()


def model(nsec=2, nband=1):
    """nsec quads per 30-degree sector, nband per 0.3 band."""
    th = [math.radians(30*i/nsec) for i in range(12*nsec)]
    th = [t + 1e-4 for t in th]                    # keep vertices off x = 0, where utah's atan flips
    bands = [.3*k for k in range(1, 9)]
    body = revolution('body', (0, 1.2, 0), splits(.15, 2.4, bands, nband), body_R, body_colour, th,
                      cap_lo=True, cap_hi=True)
    rim_t = [math.pi*i/6 for i in range(7)]       # half torus, R 1.44 +- .06, height .1
    rim = Part('rim', (0, 2.45, 0))
    rim.grid([[((1.44 + .06*math.cos(t))*math.cos(a), 2.4 + .1*math.sin(t), (1.44 + .06*math.cos(t))*math.sin(a))
               for a in th] for t in rim_t], lambda *c: 1,
             lambda c: np.array([1.44*c[0]/np.hypot(c[0], c[2]), 2.4, 1.44*c[2]/np.hypot(c[0], c[2])]), True)
    rim = rim.done()
    lid = revolution('lid', (0, 2.5, 0), [2.4, 2.42] + [2.42 + .28*i/6 for i in range(1, 7)], lid_R,
                     lambda x, y, z: U.shade('lid', None, x, y, z), th, cap_hi=True)
    kn = lambda y: .2 if y < 2.875 else .36*math.sqrt(max(0, 1 - ((y - 3)/.15)**2))
    knob = revolution('knob', (0, 2.95, 0), [2.7, 2.875] + [2.875 + .275*i/5 for i in range(1, 6)], kn,
                      lambda x, y, z: U.shade('knob', None, x, y, z), [math.radians(22.5*i) + 1e-4 for i in range(16)])
    sp = [list(q) for q in U.SPOUT]                # cut flat at SPOUT_TOP
    a, b = sp[-3], sp[-2]; s = (U.SPOUT_TOP - a[1])/(b[1] - a[1])
    sp = sp[:-2] + [[a[0] + (b[0] - a[0])*s, U.SPOUT_TOP, a[2] + (b[2] - a[2])*s]]
    spout = tube('spout', (2.3, 1.4, 0), sp, lambda k, s: sp[k][2] + (sp[k + 1][2] - sp[k][2])*s,
                 lambda r: U.SPOUT_DEPTH*r, lambda x, y, z: (spout_k(x, y) + (z > 0)) % 2, cap_end=True)
    handle = tube('handle', (-2.4, 1.5, 0), U.HANDLE, lambda k, s: U.HR, lambda r: U.HD,
                  lambda x, y, z: (handle_k(x, y) + (z > 0)) % 2, nphi=8)
    return [body, rim, lid, knob, spout, handle]


def piece(pts, x, y):
    best = min(((np.hypot(x - (pts[k][0] + (pts[k + 1][0] - pts[k][0])*s), y - (pts[k][1] + (pts[k + 1][1] - pts[k][1])*s)), k)
                for k in range(len(pts) - 1) for s in np.linspace(0, 1, 11)))
    return best[1]


spout_k = lambda x, y: piece(U.SPOUT, x, y)
handle_k = lambda x, y: piece(U.HANDLE, x, y)


# ---------------------------------------------------------------- normal codebook (octahedral map)

OCT = 16                                    # OCT x OCT normal cells


def octa(n):
    """Index of n's cell on a 16x16 octahedral map: quads cull by their cell's facing, worked out
    once per frame for 256 normals, not per quad."""
    n = n/np.abs(n).sum()
    x, y = n[0], n[2]
    if n[1] < 0: x, y = (1 - abs(y))*np.sign(x or 1), (1 - abs(x))*np.sign(y or 1)
    i = min(OCT - 1, int((x + 1)/2*OCT)); j = min(OCT - 1, int((y + 1)/2*OCT))
    return i*OCT + j


def octa_centre(k):
    x, y = ((k//OCT + .5)/OCT)*2 - 1, ((k % OCT + .5)/OCT)*2 - 1
    yy = 1 - abs(x) - abs(y)
    if yy < 0: x, y = (1 - abs(y))*np.sign(x), (1 - abs(x))*np.sign(y)
    n = np.array([x, yy, y]); return n/np.linalg.norm(n)


OCTN = np.array([octa_centre(k) for k in range(OCT*OCT)])


# ---------------------------------------------------------------- camera

def camera(yaw=0.0, elev=25.0, roll=0.0):
    """right, up, toward-viewer: utah's view is yaw 0, elevation 25 (viewer at +z, looking down)."""
    y, e, r = (math.radians(a) for a in (yaw, elev, roll))
    v = np.array([math.sin(y)*math.cos(e), math.sin(e), math.cos(y)*math.cos(e)])
    right = np.array([math.cos(y), 0, -math.sin(y)])
    up = np.cross(v, right)
    right, up = right*math.cos(r) + up*math.sin(r), up*math.cos(r) - right*math.sin(r)
    return right, up, v


def project(V, cam):
    right, up, v = cam
    d = V - C0
    x = d @ right/U.UNIT + W/2              # pixel units, pixel i covers [i, i + 1)
    y = H/2 - d @ up/U.UNIT
    return x, y, d @ v


# ---------------------------------------------------------------- the renderer under test

def edges(part, sx, sy, facing=None):
    """Front quads' outlines, XOR-cancelled. Returns ({edge: colour toggle}, {edge: mask toggle}).
    facing: per-codebook-cell front flags (cull by normal cell); None culls by projected area."""
    img, msk, front = {}, {}, 0
    for q, col, nc in part.Q:
        if facing is not None:
            if not facing[nc]: continue
        else:
            a = (sx[q[2]] - sx[q[0]])*(sy[q[3]] - sy[q[1]]) - (sy[q[2]] - sy[q[0]])*(sx[q[3]] - sx[q[1]])
            if a >= 0: continue                 # screen y points down: front quads wind negative
        front += 1
        for k in range(4):
            e = (q[k], q[(k + 1) % 4]); key = (min(e), max(e))
            msk[key] = msk.get(key, 0) ^ 1
            if col: img[key] = img.get(key, 0) ^ 1
    return {e for e, t in img.items() if t}, {e for e, t in msk.items() if t}, front


def flags(es, sx, sy, F):
    """Toggle F[row, col] where each edge crosses a row centre; returns the number of toggles."""
    n = 0
    for a, b in es:
        x0, y0, x1, y1 = sx[a], sy[a], sx[b], sy[b]
        if y0 > y1: x0, y0, x1, y1 = x1, y1, x0, y0
        for j in range(max(0, math.ceil(y0 - .5)), min(H, math.ceil(y1 - .5))):
            yc = j + .5
            x = x0 + (x1 - x0)*(yc - y0)/(y1 - y0)
            c = max(0, math.ceil(x - .5))
            if c < W: F[j, c] ^= 1
            n += 1
    return n


def fill(F):
    return np.bitwise_xor.accumulate(F, axis=1)


def outline(part_id, colour):
    """utah.py's rules: background next to the teapot is black; a small part next to another part is
    black; otherwise the colour."""
    img = np.where(colour > 0, 255, 0).astype(np.uint8)
    img[part_id == ''] = 255
    pad = np.pad(part_id, 1, constant_values='')
    nb = [pad[1 + a:1 + a + H, 1 + b:1 + b + W] for a, b in ((0, 1), (0, -1), (1, 0), (-1, 0))]
    near = np.zeros((H, W), bool); clash = np.zeros((H, W), bool)
    for q in nb:
        near |= q != ''
        clash |= (q != '') & (q != part_id)
    img[(part_id == '') & near] = 0
    small = np.isin(part_id, [p for p, r in RANK.items() if r])
    img[small & clash] = 0
    return img


def chains(es):
    """Fewest polylines covering an edge set: per connected piece, half its odd-degree vertices
    (at least one). Each polyline is one stepped curve on the calculator, set up once."""
    adj = {}
    for a, b in es: adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
    seen, n = set(), 0
    for v in adj:
        if v in seen: continue
        stack, odd = [v], 0; seen.add(v)
        while stack:
            u = stack.pop(); odd += len(adj[u]) % 2
            for w in adj[u]:
                if w not in seen: seen.add(w); stack.append(w)
        n += max(1, odd//2)
    return n


COST = dict(vertex=60, cull_cell=40, quad=15, chain=120, segment=50, toggle=50, toggle2=70, fill=25, composite=10,
            outline=20, lcd=12000)                 # guessed cycles per item, not measured


TOP = ('rim', 'lid', 'knob')                 # merged into one unit: one walk, one fill, one mask


def render(parts, cam, stats=None, codebook=True, share=True, merge=TOP, dual=True):
    """Units (a part, or the merged top) in depth order go into fill groups: a unit joins the group
    after the last one holding a unit whose screen box it overlaps, so a group's units never overlap
    and share one XOR fill. The first group needs no mask; later groups are cut in through their
    shared mask. Inside a merged unit, front quads of different parts may overlap: the XOR then
    gets those pixels wrong, which the z-buffer comparison measures.
    dual: an edge in both the colour and the mask set is walked once, toggling both buffers."""
    facing = OCTN @ cam[2] > 0 if codebook else None
    depth = lambda p: (p.ref - C0) @ cam[2]
    units = [[p] for p in parts if p.name not in merge] + ([[p for p in parts if p.name in merge]] if merge else [])
    units.sort(key=lambda u: max(depth(p) for p in u))                   # far to near
    groups, info = [], []
    for u in units:
        sub = []
        for p in sorted(u, key=depth):
            sx, sy, _ = project(p.V, cam)
            ie, me, front = edges(p, sx, sy, facing)
            vs = sorted({v for e in me | ie for v in e})
            if vs: sub.append((p, sx, sy, ie, me, vs))
        if not sub: continue
        box = (min(math.floor(min(t[1][t[5]])) for t in sub), min(math.floor(min(t[2][t[5]])) for t in sub),
               max(math.ceil(max(t[1][t[5]])) for t in sub), max(math.ceil(max(t[2][t[5]])) for t in sub))
        hit = lambda b: not (b[2] < box[0] or box[2] < b[0] or b[3] < box[1] or box[3] < b[1])
        g = max([k + 1 for k, grp in enumerate(groups) if any(hit(info[n][1]) for n in grp)] + [0]) if share else len(groups)
        if g == len(groups): groups.append([])
        groups[g].append(len(info)); info.append((sub, box))
    pid = np.full((H, W), '', dtype=object); col = np.zeros((H, W), np.uint8)
    cnt = dict(vertex=0, quad=sum(len(p.Q) for p in parts), cull_cell=OCT*OCT if codebook else 0,
               chain=0, segment=0, toggle=0, toggle2=0, fill=0, composite=0, outline=0, lcd=1)
    if not codebook: cnt['quad'] *= 10                                     # 2 multiplies a quad
    for k, grp in enumerate(groups):
        Fi = np.zeros((H, W), np.uint8); Fm = np.zeros((H, W), np.uint8); own = []
        for n in grp:
            for p, sx, sy, ie, me, vs in info[n][0]:
                cnt['vertex'] += len(vs)
                if k and dual:
                    both = ie & me
                    cnt['toggle2'] += flags(both, sx, sy, Fi)
                    flags(both, sx, sy, Fm)
                    walk = [ie - both, me - both, both]
                    cnt['toggle'] += flags(ie - both, sx, sy, Fi) + flags(me - both, sx, sy, Fm)
                else:
                    cnt['toggle'] += flags(ie, sx, sy, Fi)
                    walk = [ie]
                    if k: cnt['toggle'] += flags(me, sx, sy, Fm); walk.append(me)
                    else: flags(me, sx, sy, Fm)                            # prototype only: part ids
                for es in walk:
                    cnt['chain'] += chains(es); cnt['segment'] += len(es)
                Fo = np.zeros((H, W), np.uint8); flags(me, sx, sy, Fo)       # prototype only: part ids
                own.append((p.name, fill(Fo).astype(bool)))
        b = [min(info[n][1][i] for n in grp) for i in (0, 1)] + [max(info[n][1][i] for n in grp) for i in (2, 3)]
        cols = max(0, min(W, b[2]) - max(0, b[0])); bands = max(0, min(H - 1, b[3])//8 - max(0, b[1])//8 + 1)
        cnt['fill'] += cols*bands*(2 if k else 1)
        cnt['composite'] += cols*bands if k else 0
        cnt['outline'] += cols*bands
        img, m = fill(Fi), fill(Fm).astype(bool)
        for name, o in own: pid[m & o] = name                              # nearest last
        if k: col[m] = img[m]
        else: col = np.where(m, img, col)
    if stats is not None:
        stats.update(cnt=cnt, groups=[[",".join(t[0].name for t in info[n][0]) for n in g] for g in groups],
                     cycles={k: cnt[k]*COST[k] for k in cnt})
    return outline(pid, col)


# ---------------------------------------------------------------- reference: same quads, z-buffered

def zbuffer(parts, cam, ss=1):
    pid = np.full((H, W), '', dtype=object); col = np.zeros((H, W), np.uint8)
    Z = np.full((H, W), -1e9)
    jj, ii = np.mgrid[0:H, 0:W] + .5
    for p in parts:
        sx, sy, sz = project(p.V, cam)
        for q, c, _ in p.Q:
            for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
                X, Y, D = sx[list(t)], sy[list(t)], sz[list(t)]
                x0, x1 = max(0, int(X.min())), min(W, int(X.max()) + 2)
                y0, y1 = max(0, int(Y.min())), min(H, int(Y.max()) + 2)
                if x0 >= x1 or y0 >= y1: continue
                den = (Y[1] - Y[2])*(X[0] - X[2]) + (X[2] - X[1])*(Y[0] - Y[2])
                if abs(den) < 1e-12: continue
                px, py = ii[y0:y1, x0:x1], jj[y0:y1, x0:x1]
                l0 = ((Y[1] - Y[2])*(px - X[2]) + (X[2] - X[1])*(py - Y[2]))/den
                l1 = ((Y[2] - Y[0])*(px - X[2]) + (X[0] - X[2])*(py - Y[2]))/den
                l2 = 1 - l0 - l1
                ins = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
                d = l0*D[0] + l1*D[1] + l2*D[2]
                zz = Z[y0:y1, x0:x1]
                win = ins & (d > zz)
                zz[win] = d[win]
                pid[y0:y1, x0:x1][win] = p.name; col[y0:y1, x0:x1][win] = c
    return outline(pid, col)


VIEWS = [(0, 25, 0), (40, 25, 0), (135, 10, 0), (200, 45, 15), (300, -20, 0), (90, 70, 0),
         (250, 5, -30), (20, -60, 0)]


def main():
    parts = model()
    rows, report = [], []
    for v in VIEWS:
        cam = camera(*v); st = {}; st0 = {}
        a, b = render(parts, cam, st), zbuffer(parts, cam)
        render(parts, cam, st0, merge=(), dual=False)
        a0 = render(parts, cam, {}, merge=())
        report.append((v, int((a != b).sum()), st, st0, int((a0 != b).sum())))
        d = np.where(a != b, 0, 255).astype(np.uint8)
        rows.append(np.hstack([a, np.full((H, 2), 128, np.uint8), b, np.full((H, 2), 128, np.uint8), d]))
    sheet = np.vstack([np.vstack([r, np.full((2, r.shape[1]), 128, np.uint8)]) for r in rows])
    Image.fromarray(sheet).resize((sheet.shape[1]*3, sheet.shape[0]*3), Image.NEAREST).save(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'edgeflag-views.png'))
    print(f"model: {sum(len(p.V) for p in parts)} vertices, {sum(len(p.Q) for p in parts)} quads; "
          f"cycles are estimates from guessed unit costs: {COST}")
    keys = list(COST)
    print(f"{'view':16s} {'px off':>6s} {'(was)':>5s} {'before':>7s} {'after':>6s}  " + " ".join(f"{k[:7]:>7s}" for k in keys) + "  groups")
    for v, diff, st, st0, d0 in report:
        tot, tot0 = sum(st['cycles'].values()), sum(st0['cycles'].values())
        print(f"{str(v):16s} {diff:6d} {d0:5d} {tot0/1000:6.0f}k {tot/1000:5.0f}k  "
              + " ".join(f"{st['cycles'][k]/1000:6.0f}k" for k in keys) + "  " + " | ".join(" + ".join(g) for g in st['groups']))
    return report


if __name__ == '__main__':
    main()
