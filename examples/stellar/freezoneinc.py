#!/usr/bin/env python3
"""An incremental picture renderer (model): the plan picture kept from frame to frame, updated where the eye
crosses a visual event, and each column drawn from its stack by a vertical walk.

State: the picture, a cyclic list of intervals [vertex, stack]: the vertex whose direction starts the interval,
and the sides a ray meets there (drawn openings, then the wall). Angles are the vertices' directions from the eye
(their projections: a separate issue, taken as given).

Per frame:
  1. events: the eye's path since the last frame against the event lines of the zones it was in
     (freezonecells.exact_events: vertex pairs a, b), and the opening it crossed if it changed zone;
  2. local recompute: for each crossing, the intervals it can change (containing a's or b's direction, starting
     at a or b, or holding a side that ends at a or b) are recast: rays at the vertex directions inside them only;
  3. columns: each column's ray takes its interval's stack, meets those sides along its exact direction, and
     walks the vertical window with the renderer's face rules (a wall's face; an opening's lintel and step; the
     window narrowed; closed: done). Faces fill rows.
Checked each frame: the picture against a full recompute (freezonecells.describe), the pixels against the frustum
model with creases and corner lines off (this renderer draws neither yet).

    python3 examples/stellar/freezoneinc.py          (the 507-pose walk)
"""
import os, sys, math, json, io, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("CLIP", "frustum")
import numpy as np
import freezonenative as F, freezoneint as FI, freezone as FZ
import freezonecells as C, freezonestore as S
from freezonefacts import S_sides

W, H = 96, 64


class Inc:
    def __init__(self):
        self.vt = C.Vert(); vt = self.vt
        with contextlib.redirect_stdout(io.StringIO()): C.exact_events()
        self.events = C.EVENTS
        vid = {tuple(v): i for i, v in enumerate(vt.vx)}
        self.sv = [(vid[(float(x0), float(y0))], vid[(float(x1), float(y1))]) for x0, y0, x1, y1 in vt.seg]
        self.vsides = {}                                      # vertex -> sides ending there
        for g, (i, j) in enumerate(self.sv):
            self.vsides.setdefault(i, set()).add(g); self.vsides.setdefault(j, set()).add(g)
        self.far = [self.vt.fmt["sb"][FZ.SIDE_BYTES * g + 4] for g in range(len(vt.seg))]
        self.side_zones = {}; ends = {}
        for zi in range(len(vt.zones)):
            for g in S_sides(vt, zi):
                self.side_zones[g] = {zi} | ({self.far[g]} if self.far[g] != 0xFF else set())
                ends.setdefault(frozenset(self.sv[g]), set()).add(g)
        self.twins = {g: ends[frozenset(self.sv[g])] for g in range(len(vt.seg))}
        self.pic = None; self.eye = None; self.zone = None
        self.st = {}

    def n(self, k, v=1): self.st[k] = self.st.get(k, 0) + v

    # ---------------------------------------------------------------- the picture
    def ang(self, v, eye=None):
        ex, ey = eye if eye is not None else self.eye
        x, y = self.vt.vx[v]; return math.atan2(y - ey, x - ex)

    def stack_at(self, theta, eye):
        """The stack along direction theta (one ray: all sides tested)."""
        self.n("rays cast")
        px, py = eye; x0, y0, x1, y1 = self.vt.seg.T
        front = (x1 - x0) * (py - y0) - (y1 - y0) * (px - x0) > 0
        dx, dy = math.cos(theta), math.sin(theta)
        den = dx * (y1 - y0) - dy * (x1 - x0)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((x0 - px) * (y1 - y0) - (y0 - py) * (x1 - x0)) / den
            u = ((x0 - px) * dy - (y0 - py) * dx) / den
        hit = (t > 1e-9) & (u >= 0) & (u <= 1) & front & (self.vt.kind != 2)
        idx = np.nonzero(hit)[0]; st = []
        for g in idx[np.argsort(t[idx])]:
            st.append(int(g))
            if self.vt.kind[g] == 0: break
        return tuple(st)

    def build(self, eye, lo, hi):
        """Intervals [vertex, stack] for directions lo .. hi (lo a vertex's direction; hi may pass pi)."""
        nv = len(self.vt.vx)
        angs = sorted(((self.ang(v, eye) - lo) % (2 * math.pi), v) for v in range(nv))
        span = (hi - lo) % (2 * math.pi) or 2 * math.pi
        pts = [(d, v) for d, v in angs if d < span - 1e-12]
        out = []
        for k, (d, v) in enumerate(pts):
            d2 = pts[k + 1][0] if k + 1 < len(pts) else span
            if d2 - d < 1e-12: continue
            s = self.stack_at(lo + (d + d2) / 2, eye)
            if out and out[-1][1] == s: continue
            out.append([v, s])
        return out

    def full(self, eye):
        self.n("full builds")
        v0 = min(range(len(self.vt.vx)), key=lambda v: self.ang(v, eye))
        lo = self.ang(v0, eye); pic = self.build(eye, lo, lo + 2 * math.pi)
        return self.merge(pic)

    def merge(self, pic):
        out = []
        for v, s in pic:
            if out and out[-1][1] == s: continue
            out.append([v, s])
        if len(out) > 1 and out[0][1] == out[-1][1]: out.pop(0)            # (the run wraps: it starts at the last)
        return out

    def canon(self, pic):
        seq = [s for _, s in pic]
        if len(seq) > 1 and seq[0] == seq[-1]: seq.pop()
        k = min(range(len(seq)), key=lambda i: seq[i]); return tuple(seq[k:] + seq[:k])

    # ---------------------------------------------------------------- the per-frame update
    def zone_of(self, e):
        for zi, z in enumerate(self.vt.zones):
            if S.point_in(z["poly"], e[0], e[1]): return zi
        return self.zone

    def crossed_sides(self, p, q):
        """Sides with a far zone (openings, drawn or not) whose segment the path p -> q crosses."""
        out = set()
        for g, (x0, y0, x1, y1) in enumerate(self.vt.seg):
            if self.vt.kind[g] == 0: continue
            d1 = (q[0] - p[0]) * (y0 - p[1]) - (q[1] - p[1]) * (x0 - p[0])
            d2 = (q[0] - p[0]) * (y1 - p[1]) - (q[1] - p[1]) * (x1 - p[0])
            d3 = (x1 - x0) * (p[1] - y0) - (y1 - y0) * (p[0] - x0)
            d4 = (x1 - x0) * (q[1] - y0) - (y1 - y0) * (q[0] - x0)
            if d1 * d2 <= 0 and d3 * d4 <= 0 and (d3, d4) != (0, 0): out.add(g)    # (starting on it counts)
        return out

    def crossed(self, p, q, zones):
        out = set()
        for zi in zones:
            for a, d, s0, s1, i, j in self.events.get(zi, ()):
                nx, ny = -d[1], d[0]
                sp = nx * (p[0] - a[0]) + ny * (p[1] - a[1]); sq = nx * (q[0] - a[0]) + ny * (q[1] - a[1])
                self.n("event tests")
                if sp * sq >= 0: continue
                f = sp / (sp - sq); x = p + (q - p) * f
                t = (x[0] - a[0]) * d[0] + (x[1] - a[1]) * d[1]
                if s0 - 1e-6 <= t <= s1 + 1e-6: out.add((i, j))
        return out

    def update(self, eye, zone):
        eye = np.array(eye, float)
        if self.pic is None:
            self.eye, self.zone = eye, zone; self.pic = self.full(eye); return
        opened = self.crossed_sides(self.eye, eye)           # openings the path passes through
        zones = {self.zone_of(self.eye), self.zone_of(eye)} | {zz for g in opened for zz in self.side_zones[g]}
        self.n("zones on the path", len(zones))
        crs = self.crossed(self.eye, eye, zones)
        self.n("events crossed", len(crs)); self.n("openings crossed", len(opened))
        self.eye, self.zone = eye, zone
        if not crs and not opened: return
        A = {v for e in crs for v in e}
        sides = set().union(set(), *(self.vsides.get(v, set()) for v in A))
        arcs = []                                             # the angle a crossed opening (or its twin) covers
        for g in opened:
            sides |= self.twins[g]
            i, j = self.sv[g]; ai, aj = self.ang(i), self.ang(j)
            lo_, sp_ = (ai, (aj - ai) % (2 * math.pi)) if (aj - ai) % (2 * math.pi) <= math.pi else (aj, (ai - aj) % (2 * math.pi))
            arcs.append((lo_, sp_))
        pic = sorted(self.pic, key=lambda iv: self.ang(iv[0]))
        n = len(pic); redo = set()
        angA = [self.ang(v) for v in A]
        for k, (v, s) in enumerate(pic):
            lo = self.ang(v); hi = self.ang(pic[(k + 1) % n][0])
            span = (hi - lo) % (2 * math.pi) or 2 * math.pi
            if v in A or sides & set(s) or any((t - lo) % (2 * math.pi) < span for t in angA): redo.add(k)
            elif any((lo - a0) % (2 * math.pi) < sp or (a0 - lo) % (2 * math.pi) < span for a0, sp in arcs): redo.add(k)
        self.n("intervals recomputed", len(redo))
        out = []
        for k, (v, s) in enumerate(pic):
            if k not in redo: out.append([v, s]); continue
            lo = self.ang(v); hi = self.ang(pic[(k + 1) % n][0])
            out += self.build(eye, lo, hi if n > 1 else lo + 2 * math.pi)
        self.pic = self.merge(sorted(out, key=lambda iv: self.ang(iv[0])))

    # ---------------------------------------------------------------- the columns
    def render(self, a, E):
        """The image: per column, the stack's vertical walk (y in 1/16 pixel; faces fill rows)."""
        vt = self.vt; ex, ey = self.eye
        sn, cs = F.BSIN[a % FI.NA] / 128, F.BSIN[(a + FI.NA // 4) % FI.NA] / 128
        fl = math.hypot(sn, cs); fx, fy = sn / fl, cs / fl; rx, ry = fy, -fx
        angs = [self.ang(v) for v, _ in self.pic]; order = np.argsort(angs)
        sa = [angs[i] for i in order]; ss = [self.pic[i][1] for i in order]
        img = np.zeros((H, W), bool)
        row = lambda y: min(max(math.floor((y + 8) / 16), 0), H)
        for c in range(W):
            k = (16 * c + 8 - 768) / FI.FOC
            dx, dy = fx + k * rx, fy + k * ry
            th = math.atan2(dy, dx)
            i = int(np.searchsorted(sa, th, side="right")) - 1
            stack = ss[i % len(ss)]
            T, B = 0.0, 1024.0
            for g in stack:
                self.n("column steps")
                x0, y0, x1, y1 = vt.seg[g]
                den = dx * (y1 - y0) - dy * (x1 - x0)
                if abs(den) < 1e-12: continue
                s = ((x0 - ex) * (y1 - y0) - (y0 - ey) * (x1 - x0)) / den
                u = ((x0 - ex) * dy - (y0 - ey) * dx) / den
                if s <= 0: continue
                u = min(max(u, 0.0), 1.0)
                hh = vt.h[g, :4] * (1 - u) + vt.h[g, 4:] * u
                yf, yc, ybf, ybc = (512 + FI.FOC * (E - 16 * h) / (16 * s) for h in hh)
                if vt.kind[g] == 0:
                    t_, b_ = max(T, yc), min(B, yf)
                    if b_ > t_: img[row(t_):row(b_), c] ^= True; self.n("faces")
                    break
                if ybc > yc:
                    t_, b_ = max(T, yc), min(B, ybc, yf)
                    if b_ > t_: img[row(t_):row(b_), c] ^= True; self.n("faces")
                if ybf < yf:
                    t_, b_ = max(T, ybf, yc), min(B, yf)
                    if b_ > t_: img[row(t_):row(b_), c] ^= True; self.n("faces")
                T, B = max(T, yc, ybc), min(B, yf, ybf)
                if B <= T: self.n("closed early"); break
        return img


def structural(img, ref):
    """Pixels differing away from any edge (vertically) of either image: not rounding."""
    import scipy.ndimage as nd
    e = np.zeros_like(img)
    for a_ in (img, ref):
        d = a_[1:] != a_[:-1]; e[1:] |= d; e[:-1] |= d
    return int(((img != ref) & ~nd.binary_dilation(e)).sum())


def main():
    S.CORNERS = S.CREASES = False
    inc = Inc(); vt = inc.vt
    for zi, s in enumerate(vt.sd):
        for i, t in enumerate(s): S._WALLS[(zi, i)] = t[2] is None
    P = [[int(v) for v in p] for p in json.load(open("/tmp/claude-0/e1/poses.json"))]
    bad_pic = 0; px_diff = []; st_diff = []; skipped = 0; per = []
    for k, (px, py, a, z, E) in enumerate(P):
        inc.st = {}
        inc.update((px / 16, py / 16), z)
        if inc.canon(inc.pic) != vt.describe(px / 16, py / 16):
            bad_pic += 1
            inc.pic = inc.full(inc.eye)                       # (resynchronise, so one slip is counted once)
        img = inc.render(a, E)
        per.append(dict(inc.st))
        ref, _ = S.render(vt.fmt, vt.zb, vt.offs, z, px, py, a, E)
        if not S.point_in(vt.zones[z]["poly"], px / 16, py / 16) or not ref.any():
            skipped += 1; continue                            # (the reference walks from a zone the eye is not in)
        px_diff.append(int((img != ref).sum())); st_diff.append(structural(img, ref))
    st_diff = np.array(st_diff)
    print(f"{len(P)} walk poses: picture wrong after an update {bad_pic} times.")
    print(f"pixels against the frustum model (no creases, no corners), {len(px_diff)} poses ({skipped} skipped: eye"
          f" outside the pose's zone): mean {np.mean(px_diff):.1f}, median {np.median(px_diff):.0f}, max {max(px_diff)};"
          f" away from edges (not rounding): {(st_diff > 0).sum()} poses, max {st_diff.max()}")
    keys = ("zones on the path", "event tests", "events crossed", "openings crossed", "intervals recomputed",
            "rays cast", "column steps", "faces", "closed early")
    for key in keys:
        v = np.array([d.get(key, 0) for d in per[1:]])
        print(f"  {key:22s} per frame: mean {v.mean():7.1f}  median {np.median(v):6.0f}  max {v.max():6d}"
              f"   slowest poses 237/238/74/35: {' '.join(str(per[q].get(key, 0)) for q in (237, 238, 74, 35))}")


if __name__ == "__main__":
    main()
