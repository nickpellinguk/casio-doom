#!/usr/bin/env python3
"""Prototype: walls without casting. The map's wall faces are merged into straight segments; every
open cell gets a precomputed list of the faces visible from anywhere in it, sorted front to back.
Walls lie on grid lines and a viewer in a cell is wholly on one side of every grid line, so the
order is exact for the whole cell. A frame is then: cell = (py >> 8) * 16 + (px >> 8), walk the
list, project each face to its column range, fill the columns no nearer face has taken, stop when
all columns are taken.
Checked against the exact caster (nspan.cast) column by column; prints ROM and work estimates."""
import math, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nwalls as NW, rcast as RCS, nspan as S

GW, GH = 16, 9
_, ZM = NW.data_blobs()


def wall(cx, cy): return not (0 <= cx < GW and 0 <= cy < GH) or ZM[cy * GW + cx] == 0xFF


MERGE = os.environ.get("MERGE", "1") == "1"            # MERGE=0: one face per cell edge


def faces():
    """Merged faces: (axis, line, lo, hi, n). axis 0: on the line x = line, spanning y lo..hi;
    axis 1: y = line, spanning x. n: the side the open space is on (+1: larger coordinate)."""
    edges = {}
    for cy in range(GH):
        for cx in range(GW):
            if wall(cx, cy): continue
            if wall(cx - 1, cy): edges.setdefault((0, cx, +1), []).append(cy)
            if wall(cx + 1, cy): edges.setdefault((0, cx + 1, -1), []).append(cy)
            if wall(cx, cy - 1): edges.setdefault((1, cy, +1), []).append(cx)
            if wall(cx, cy + 1): edges.setdefault((1, cy + 1, -1), []).append(cx)
    out = []
    for (ax, line, n), ps in sorted(edges.items()):
        ps.sort(); lo = prev = ps[0]
        for p in ps[1:] + [None]:
            if p != prev + 1 or not MERGE:
                out.append((ax, line, lo, prev + 1, n))
                lo = p
            prev = p
    return out


F = faces()


def hit(f, ox, oy, dx, dy):
    """Ray (o + t d) against face f: t > 0 and the facing side, or None."""
    ax, line, lo, hi, n = f
    o, d, oo, dd = (ox, dx, oy, dy) if ax == 0 else (oy, dy, ox, dx)
    if d * n >= 0 or (o - line) * n <= 0: return None              # moving away, or behind the face
    t = (line - o) / d; p = oo + t * dd
    return t if lo <= p <= hi else None


def visible_from(cx, cy, pts=7, rays=720):
    """Dense sampling from points in the cell (a prototype's PVS): -> the faces seen first, and the
    occlusion pairs (a, b): one ray meets a and then b."""
    seen, pairs = set(), set()
    for i in range(pts):
        for j in range(pts):
            ox, oy = cx + (i + 0.5) / pts, cy + (j + 0.5) / pts
            for r in range(rays):
                a = 2 * math.pi * r / rays; dx, dy = math.cos(a), math.sin(a)
                hs = sorted((t, n) for n, f in enumerate(F) if (t := hit(f, ox, oy, dx, dy)) is not None)
                if not hs: continue
                seen.add(hs[0][1])
                for t, n in hs[1:]:
                    if t > hs[0][0] + 1e-9: pairs.add((hs[0][1], n))   # (not two faces meeting at the corner hit)
    return seen, pairs


def order(cx, cy, ids, pairs):
    """Front to back: a before b whenever some ray from the cell meets a, then b. With walls on grid
    lines this can't depend on where in the cell the viewer stands, so a cycle would be a bug."""
    ids = list(ids); succ = {a: [b for b in ids if (a, b) in pairs] for a in ids}
    indeg = {a: 0 for a in ids}
    for a in ids:
        for b in succ[a]: indeg[b] += 1
    ready = sorted(a for a in ids if indeg[a] == 0); out = []
    while ready:
        a = ready.pop(0); out.append(a)
        for b in succ[a]:
            indeg[b] -= 1
            if indeg[b] == 0: ready.append(b)
    assert len(out) == len(ids), f"cycle in cell {cx},{cy}"
    return out


def build():
    lists = {}
    for cy in range(GH):
        for cx in range(GW):
            if not wall(cx, cy): lists[cy * GW + cx] = order(cx, cy, *visible_from(cx, cy))
    return lists


def render(lists, px, py, k):
    """-> per column the face id, and the work: faces looked at, faces that drew."""
    ox, oy = px / 256, py / 256; W = len(RCS.log_tables(k))
    dirs = [RCS.ray(k, x) for x in range(W)]
    col = [None] * W; left = W; looked = drew = 0
    for i in lists[(py >> 8) * GW + (px >> 8)]:
        looked += 1; got = 0
        for x in range(W):
            if col[x] is None and hit(F[i], ox, oy, *dirs[x]) is not None: col[x] = i; got += 1
        drew += got > 0; left -= got
        if left == 0: break
    return col, looked, drew


def check(lists, px, py, k):
    """Columns whose face differs from the exact caster's."""
    col, looked, drew = render(lists, px, py, k)
    T = RCS.log_tables(k); bad = 0
    for x in range(len(T)):
        (ax, sg, D), cell, _ = S.cast(px, py, T, x, ZM)
        line = (px + sg * D) / 256 if ax == 0 else (py + sg * D) / 256
        f = F[col[x]] if col[x] is not None else None
        bad += f is None or f[0] != ax or abs(f[1] - line) > 1e-6 or f[4] != -sg
    return bad, looked, drew


# ================================================================ integer model of the projection
# A face's columns from its two endpoints: endpoint angle = octant + ATAN[log ratio] (logs: the
# game's ilog), relative to the view, then COLT[angle] = the first column at or right of it.
# Only integers and table reads; no per-column test.
import zfix as M


class Proj:
    def __init__(self, AU=4096, s=1, N=1024):
        self.AU, self.s, self.N = AU, s, N                          # angle units a turn, log >> s, ATAN size
        self.ATAN = [round(math.atan(2 ** (-((i << s) + (1 << s) / 2 - 0.5) / 256)) * AU / (2 * math.pi)) for i in range(N)]
        W = len(RCS.log_tables(0)); self.W = W
        th = [math.atan2(*RCS.ray(0, x)[::-1]) * AU / (2 * math.pi) for x in range(W)]   # (view 0: centre angle 0)
        self.F = int(max(abs(t) for t in th)) + 2
        self.COLT = [sum(t < r for t in th) for r in range(-self.F, self.F + 1)]       # 2F + 1 entries

    def angle(self, ex, ey):
        ax, ay = abs(ex), abs(ey); q = self.AU // 4
        lx, ly = NW.lgi(ax), NW.lgi(ay)
        if ax >= ay: t = self.ATAN[min((lx - ly) >> self.s, self.N - 1)]
        else: t = q - self.ATAN[min((ly - lx) >> self.s, self.N - 1)]
        if ex < 0: t = 2 * q - t
        if ey < 0: t = -t
        return t % self.AU

    def cols(self, f, px, py, k):
        """-> (first, last + 1) column ranges of face f."""
        ax, line, lo, hi, n = f
        e = [(line * 256 - px, lo * 256 - py), (line * 256 - px, hi * 256 - py)] if ax == 0 else \
            [(lo * 256 - px, line * 256 - py), (hi * 256 - px, line * 256 - py)]
        AU = self.AU; v = k * AU // 16
        r1, r2 = [(self.angle(*p) - v + AU // 2) % AU - AU // 2 for p in e]
        if (r2 - r1) % AU > AU // 2: r1, r2 = r2, r1
        sp = (r2 - r1) % AU; out = []
        for st in (r1, r1 - AU):
            a, b = max(st, -self.F), min(st + sp, self.F)
            if a < b:
                c0, c1 = self.COLT[a + self.F], self.COLT[b + self.F]
                if c0 < c1: out.append((c0, c1))
        return out


def render_int(lists, P, px, py, k):
    col = [None] * P.W; left = P.W; looked = 0
    for i in lists[(py >> 8) * GW + (px >> 8)]:
        looked += 1
        for c0, c1 in P.cols(F[i], px, py, k):
            for x in range(c0, c1):
                if col[x] is None: col[x] = i; left -= 1
        if left == 0: break
    return col, looked


def check_int(lists, P, views):
    bad = cols = 0
    for px, py, k in views:
        col, _ = render_int(lists, P, px, py, k); T = RCS.log_tables(k)
        for x in range(len(T)):
            (ax, sg, D), cell, _ = S.cast(px, py, T, x, ZM)
            line = (px + sg * D) / 256 if ax == 0 else (py + sg * D) / 256
            f = F[col[x]] if col[x] is not None else None
            bad += f is None or f[0] != ax or abs(f[1] - line) > 1e-6 or f[4] != -sg; cols += 1
    return bad, cols


if __name__ == "__main__":
    lists = build()
    nent = sum(len(v) for v in lists.values())
    print(f"{len(F)} faces ({"merged" if MERGE else "cell edges"}), {len(lists)} open cells; list entries {nent} "
          f"(mean {nent / len(lists):.1f}, max {max(len(v) for v in lists.values())})")
    views = [(549, 1096, k) for k in range(16)] + [(2176, 640, 3), (1251, 1914, 10)]
    rnd = random.Random(5); opens = list(lists)
    for _ in range(40):
        c = rnd.choice(opens); views.append(((c % GW) * 256 + rnd.randrange(20, 236), (c // GW) * 256 + rnd.randrange(20, 236), rnd.randrange(16)))
    tb = tl = td = mx = 0; cols = 0
    for px, py, k in views:
        b, l, d = check(lists, px, py, k); tb += b; tl += l; td += d; mx = max(mx, l); cols += len(RCS.log_tables(k))
    n = len(views)
    print(f"{n} views: columns differing from the exact caster {tb} of {cols}; "
          f"faces looked at per frame {tl / n:.1f} (max {mx}), faces drawn {td / n:.1f}")
    for AU, sh, NA in ((2048, 2, 512), (4096, 2, 512), (4096, 1, 768)):
        P = Proj(AU, sh, NA); b, c = check_int(lists, P, views)
        print(f"integer projection, {AU} angle units a turn, ATAN {NA} entries: columns differing {b} of {c}; "
              f"COLT {len(P.COLT)} bytes")


# ================================================================ the native layout and its exact spec
# Per frame (RAM page RT): RT[X] (X = 0..16) and RT[$40 + Y] (Y = 0..9): the offset in the LA page
# ($5600) of lg |X 256 - px| (lg |Y 256 - py|), bit 0 set when X 256 < px. A face record (6 bytes):
# FA, then its endpoints' RT offsets (X1, Y1, X2, Y2), then the RT offset of its own line (la).
# Angles: 2048 a turn, biased by 1024 so the view centre is 1024.
AU, ASH, NA = 2048, 2, 512
PJ = Proj(AU, ASH, NA)
FW = PJ.F                                                           # COLT covers biased 1024 - FW .. 1024 + FW
_LISTS = []


def lists():
    if not _LISTS: _LISTS.append(build())
    return _LISTS[0]


def face_record(f):
    ax, line, lo, hi, n = f
    fa = ax | (0x80 if n > 0 else 0)                               # (the ray's sign: -n)
    if ax == 0: x1, y1, x2, y2, sh = line, 0x40 + lo, line, 0x40 + hi, line
    else: x1, y1, x2, y2, sh = lo, 0x40 + line, hi, 0x40 + line, 0x40 + line
    return bytes([fa, x1, y1, x2, y2, sh])


def rt(px, py):
    cx, cy = px >> 8, py >> 8; t = {}
    for X in range(17): t[X] = 2 * (X - cx - 1) if X > cx else 0x30 + 2 * (cx - X) + 1
    for Y in range(10): t[0x40 + Y] = 0x60 + 2 * (Y - cy - 1) if Y > cy else 0x90 + 2 * (cy - Y) + 1
    return t


def la_page(px, py):
    """The LA page as the frame builds it: offset -> biased log (16-bit)."""
    fx, fy = px & 255, py & 255; pg = {}
    for (axn, sg), base in NW.LAP.items():
        f = fx if axn == "x" else fy
        for n in range(NW.NLA):
            v = (256 - f + 256 * n) if sg > 0 else (f + 256 * n)
            pg[(base & 0xFF) + 2 * n] = (NW.lgi(v) + NW.BIAS) & 0xFFFF
    return pg


def end_angle(lx, ly, sx, sy, k):
    """Biased angle of an endpoint from its two biased logs and signs: as the native code."""
    if lx >= ly: t = PJ.ATAN[min((lx - ly) >> ASH, NA - 1)]
    else: t = 512 - PJ.ATAN[min((ly - lx) >> ASH, NA - 1)]
    if sx: t = 1024 - t
    if sy: t = -t
    return (t + 1024 - 128 * k) & 2047


def face_cols(r1, r2):
    sp = (r2 - r1) & 2047
    if sp > 1024: r1, sp = r2, (r1 - r2) & 2047
    b = r1 + sp; out = []
    a, bb = max(r1, 1024 - FW), min(b, 1024 + FW)
    if a < bb: out.append((PJ.COLT[a - 1024 + FW], PJ.COLT[bb - 1024 + FW]))
    if b > 3072 - FW: out.append((PJ.COLT[0], PJ.COLT[b - 3072 + FW]))
    return out


def spec_faces(px, py, k):
    """-> per column (FA, la): the native fill, front to back."""
    T, pg = rt(px, py), la_page(px, py); W = PJ.W
    col = [None] * W
    for i in lists()[(py >> 8) * GW + (px >> 8)]:
        r = face_record(F[i]); fa = r[0]
        ends = []
        for xi, yi in ((r[1], r[2]), (r[3], r[4])):
            ox, oy = T[xi], T[yi]
            ends.append(end_angle(pg[ox & 0xFE], pg[oy & 0xFE], ox & 1, oy & 1, k))
        la = pg[T[r[5]] & 0xFE]
        for c0, c1 in face_cols(*ends):
            for x in range(c0, c1):
                if col[x] is None: col[x] = (fa, la, i)
    assert None not in col, (px, py, k)
    return col


def spec(px, py, k, ZM_=None):
    """CV per column (nspan.column on each column's face)."""
    T = RCS.log_tables(k); out = []
    for x, (fa, la, i) in enumerate(spec_faces(px, py, k)):
        ax, line, lo, hi, n = F[i]; p = px if ax == 0 else py
        out.append(S.column((ax, -n, abs(line * 256 - p)), px, py, T, x))
    return out


# ================================================================ native
from asm import Asm
from mac import test8, mov8
import native as N

RTP = 0x5B00                                        # RAM: the frame's RT (was the span stack)
LAPG = 0x5600
FREE = 0x3F                                         # FA of a column not yet taken
PLACE = {}


def place(free, alloc, pages, take):
    """ROM tables (each cell: its LA counts, a nibble each; its octant masks; its list): face records (one page), cell list pointers, lists, ATAN (2 pages), COLT."""
    L = lists(); blobs = []
    ft = alloc(free, 6 * len(F), page=True)
    blobs.append((ft, b"".join(face_record(f) for f in F)))
    body = bytearray(); ptr = {}
    for c, ids in L.items():
        n = la_counts(c, ids); m = oct_masks(c); ptr[c] = len(body)
        body += bytes([n[0] | n[1] << 4, n[2] | n[3] << 4]) + bytes((m[2 * q] >> 12) << 4 | m[2 * q + 1] >> 12 for q in range(4))
        body += bytes(6 * i for i in ids)                                # (no end mark: the faces always fill the screen first)
    la = alloc(free, len(body)); blobs.append((la, bytes(body)))
    ptr = {c: la + o for c, o in ptr.items()}
    c0, c1 = min(L), max(L) + 1                                          # (pointers for the open cells' span only)
    lo, hi = alloc(free, c1 - c0), alloc(free, c1 - c0)
    adr = [ptr.get(c, ptr[c0]) for c in range(c0, c1)]                     # (wall cells: any record)
    blobs += [(lo, bytes(a & 0xFF for a in adr)), (hi, bytes(a >> 8 for a in adr))]
    lo -= c0; hi -= c0                                                    # (indexed by the cell number)
    at = pages(free, 2); blobs.append((at, bytes(PJ.ATAN)))
    LO = 1024 - FW
    for f0, f1 in list(free):
        c = ((f0 - (LO & 0xFF) + 0xFF) & ~0xFF) + (LO & 0xFF)
        if c + len(PJ.COLT) <= f1: break
    else: raise AssertionError("no room for COLT")
    take(free, c, len(PJ.COLT)); blobs.append((c, bytes(PJ.COLT)))
    PLACE.update(FT=ft, LLO=lo, LHI=hi, ATAN=at, COLT=c, COLTB=c - LO)
    return blobs


MARGIN = 8                                          # (angle units: the native angles are within 2 of exact)


def face_arc(c, f):
    """The directions (2048 a turn, unbiased) from anywhere in cell c to anywhere on face f: (lo, hi)."""
    ax, line, lo, hi, n = f; cx, cy = c % GW, c // GW; U = 1024 / math.pi
    e = ((line, lo), (line, hi + 1)) if ax == 0 else ((lo, line), (hi + 1, line))
    ref = math.atan2((e[0][1] + e[1][1]) / 2 - cy - .5, (e[0][0] + e[1][0]) / 2 - cx - .5) * U
    ds = [(math.atan2(Y - cy - b, X - cx - a) * U - ref + 1024) % 2048 - 1024
          for X, Y in e for a in (0, 1) for b in (0, 1) if (X - cx - a, Y - cy - b) != (0, 0)]
    return ref + min(ds), ref + max(ds)


def oct_masks(c):
    """Per octant (views 2o, 2o + 1): bit 15 - j set if list entry j can be on screen from cell c."""
    out = []
    for o in range(8):
        lo, hi = 256 * o - FW - MARGIN, 256 * o + 128 + FW + MARGIN; m = 0
        for j, i in enumerate(lists()[c]):
            a0, a1 = face_arc(c, F[i]); s = (a0 - lo + 1024) % 2048 - 1024 + lo; a1 += s - a0
            if any(s <= h and l <= a1 for l, h in ((lo - 2048, hi - 2048), (lo, hi), (lo + 2048, hi + 2048))): m |= 0x8000 >> j
        out.append(m)
    return out


def la_counts(c, ids):
    """Entries of each LA table (x+, x-, y+, y-) the cell's faces read: the frame builds only these."""
    T = rt((c % GW) * 256, (c // GW) * 256); n = [0, 0, 0, 0]
    for i in ids:
        r = face_record(F[i])
        for o in (T[v] for v in r[1:]):
            t = (o & 0xFE) // 0x30; e = ((o & 0xFE) - 0x30 * t) // 2      # tables at $00, $30, $60, $90
            n[t] = max(n[t], e + 1)
    return n


def ld16_0(a, reg, v): a.ld0(reg, v & 0xFF); a.ld0(reg + 1, (v >> 8) & 0xFF)


def emit(a, CELL0, FA, FL, FH):
    from nspan import RUNS, RR, st_ro
    """REGIONS: the viewer cell's faces front to back -> FA, FL, FH per column."""
    P = PLACE; LO, HI = 1024 - FW, 1024 + FW
    a.label("LISTP")                                                      # I1 <- the cell's list; its LA counts -> $2A, $2B
    a.ldw(0, P["LLO"]); a.ld_ro(0x56, CELL0, 0); a.ldw(0, P["LHI"]); a.ld_ro(0x57, CELL0, 0)
    a.movrr0(0x39, 0x56); a.movrr0(0x1F, 0x57); a.movrr(0x79, 0x1F)
    a.ldm(0x2A, 0x2B, ireg=1, bank1=False); a.rtn()                      # (two counts a byte: nspan unpacks them)
    a.label("REGIONS")
    # RT: the LA offset of each grid line, bit 0: the line is below the player
    for base, src, nl, pos, neg in ((RTP, N.PX + 1, 17, 0x00, 0x31), (RTP + 0x40, N.PY + 1, 10, 0x60, 0x91)):
        l1, l2 = f"rt1_{base:x}", f"rt2_{base:x}"
        a.ldw(2, base - 1)
        a.movrr(0x56, src); a.shl(0x56, 1); a.sb(0x56, (-neg) & 0xFF)
        a.movrr(0x57, src); a.sb(0x57, 0xFF)
        a.label(l1); a.st_inc(0x56, 2); a.sb(0x56, 2); a.sb(0x57, 1); a.jmp(l1, cc="NZ")
        a.ld(0x56, pos); a.ld(0x57, nl - 1); a.subrr(0x57, src)
        a.label(l2); a.st_inc(0x56, 2); a.sb(0x56, 0xFE); a.sb(0x57, 1); a.jmp(l2, cc="NZ")
    # the octant's mask of the list (I1: past the LA counts): bit 7 of $49 = the next entry is worth visiting
    # (entries 0..3: a nibble per octant, two octants a byte; later entries are always visited)
    sk = "rg_mk"
    a.movrr0(0x10, 0x75); a.movrr(0x57, 0x10); a.shr(0x57, 2); a.movrr0(0x11, 0x57)
    a.ld_ro(0x49, 0x11, 1); a.movrr(0x57, 0x10); a.an(0x57, 2); a.jmp(sk, cc="NZ", neg=True); a.swp(0x49)
    a.label(sk); a.an(0x49, 0xF0); a.sb(0x49, 0xF1); a.ld(0x48, 0xFF); a.adw(1, 4)   # (low nibble: ones)
    # constants: V16 = 1024 - 128 k, 1025, LO, HI
    a.movrr0(0x10, 0x75); a.movrr(0x5A, 0x10); a.shl(0x5A, 7); a.movrr(0x5B, 0x10); a.shr(0x5B, 1)
    a.movrr0(0x10, 0x5A); a.movrr0(0x11, 0x5B)
    a.ld(0x58, 0); a.ld(0x59, 4); a.subm(0x58, 0x10, 2); a.an(0x59, 7)
    a.movrr0(0x0A, 0x58); a.movrr0(0x0B, 0x59)
    ld16_0(a, 0x2A, 1025); ld16_0(a, 0x2C, LO); ld16_0(a, 0x34, HI)
    # FA: all columns free
    a.ldw(2, RTP + 0x7F); a.ld(0x56, 0); a.st_inc(0x56, 2); a.ld(0x56, PJ.W); a.st_inc(0x56, 2)
    a.ld(0x56, 0xFF); a.st_inc(0x56, 2); a.ld0(0x2E, 0x80); a.ld0(RR, 0)
    # the list
    # (I1: the list, past its LA counts: set by LISTP before the LA tables)
    a.label("rg_f")
    a.ldm(0x56, 0x56, ireg=1, bank1=True)
    a.clc(); a.rou(0x48); a.rou(0x49); a.jmp("rg_f", cc="C", neg=True)      # off screen from this octant: skip
    a.movrr0(0x38, 0x56); a.ld(0x78, P["FT"] >> 8); a.ldm(0x20, 0x25, ireg=0, bank1=False)
    mov8(a, 0x00, 0x21); mov8(a, 0x01, 0x22); a.cal("ENDP"); a.movrr0(0x12, 0x52); a.movrr0(0x13, 0x53)
    mov8(a, 0x00, 0x23); mov8(a, 0x01, 0x24); a.cal("ENDP"); a.movrr0(0x1A, 0x52); a.movrr0(0x1B, 0x53)
    a.ldw(2, RTP); a.ld_ro(0x56, 0x25, 2); a.movrr0(0x04, 0x56); a.an0(0x04, 0xFE)
    a.ldw(0, LAPG); a.ldm_ro(0x44, 0x04, 2, ireg=0)                       # la
    a.movrr(0x5A, 0x20)                                                   # FA
    # the angular span: sp = R2 - R1; more than half a turn: the other way round
    a.subm(0x52, 0x12, 2); a.an(0x53, 7)
    a.tsbm(0x52, 0x2A, 2); a.jmp("rg_s", cc="C")
    mov8(a, 0x12, 0x1A); mov8(a, 0x13, 0x1B); a.cmpm(0x52, 0x53); a.an(0x53, 7)
    a.label("rg_s")
    a.addm(0x52, 0x12, 2); a.movrr0(0x1A, 0x52); a.movrr0(0x1B, 0x53)   # b = R1 + sp
    # second interval (wrapped behind): [-F, b - 2048]
    a.movrr(0x54, 0x12); a.movrr(0x55, 0x13)                               # R1
    ld16_0(a, 0x02, 3072 - FW + 1)
    a.tsbm(0x52, 0x02, 2); a.jmp("rg_1", cc="C")
    a.movrr0(0x38, 0x52); a.movrr(0x5D, 0x1B); a.sb(0x5D, (-((P["COLTB"] >> 8) - 8)) & 0xFF)
    a.movrr0(0x1F, 0x5D); a.movrr(0x78, 0x1F); a.ldm(0x57, 0x57, ireg=0, bank1=True)
    a.ld(0x56, PJ.COLT[0]); a.cal("FILL"); a.cal("ISFULL"); a.jmp("rg_x", cc="NZ", neg=True)
    a.label("rg_1")
    # first interval: [max(R1, LO), min(b, HI)]
    a.tsbm(0x54, 0x2C, 2); a.jmp("rg_a", cc="C", neg=True); a.movrr(0x54, 0x2C); a.movrr(0x55, 0x2D)
    a.label("rg_a")
    a.movrr(0x5C, 0x1A); a.movrr(0x5D, 0x1B)
    a.tsbm(0x5C, 0x34, 2); a.jmp("rg_b", cc="C"); a.movrr(0x5C, 0x34); a.movrr(0x5D, 0x35)
    a.label("rg_b")
    a.movrr0(0x14, 0x5C); a.movrr0(0x15, 0x5D)
    a.tsbm(0x54, 0x14, 2); a.jmp("rg_f", cc="C", neg=True)
    for src, dst in ((0x54, 0x56), (0x5C, 0x57)):
        a.movrr0(0x38, src); a.sb(src + 1, (-(P["COLTB"] >> 8)) & 0xFF)
        a.movrr0(0x1F, src + 1); a.movrr(0x78, 0x1F); a.ldm(dst, dst, ireg=0, bank1=True)
    a.cal("FILL"); a.cal("ISFULL"); a.jmp("rg_f", cc="NZ")
    a.label("rg_x"); a.ldw(2, RUNS); a.ld(0x56, 0xFF); st_ro(a, 0x56, RR, 2); a.rtn()
    a.label("ISFULL")                                                     # NZ: some column still free
    a.ldw(0, RTP); a.ld_ro(0x57, 0x2E, 0); a.xr(0x57, 0xFF); a.an(0x57, 0xFF); a.rtn()
    # FILL: face columns $56 .. $57 - 1 <- FA $5A, la $44/$45 where still free. The free columns are
    # a list of intervals (lo, hi) in RT (at $80 or $C0, alternately; $FF ends it): each interval is
    # cut by the face, the overlap filled (column ol written, BUP spreads it), the rest copied over.
    from nspan import st_ro, RUNS, RR
    C0, C1, RA_, WB, CUR = 0x17, 0x18, 0x26, 0x27, 0x2E
    a.label("FILL")
    a.movrr0(C0, 0x56); a.movrr0(C1, 0x57)
    mov8(a, RA_, CUR); a.movrr(0x57, CUR); a.xr(0x57, 0x40); a.movrr0(WB, 0x57)
    a.label("fl_l")
    a.ldw(0, RTP); a.ld_ro(0x58, RA_, 0); a.ad(RA_, 1); a.ld_ro(0x59, RA_, 0); a.ad(RA_, 1)
    a.movrr0(0x10, 0x58); a.movrr0(0x11, 0x59)
    a.movrr(0x57, 0x10); a.xr(0x57, 0xFF); a.an(0x57, 0xFF); a.jmp("fl_x", cc="NZ", neg=True)
    a.movrr(0x5C, 0x10); a.subrr(0x5C, C0); a.movrr(0x5C, 0x10); a.jmp("fl_1", cc="C", neg=True); a.movrr(0x5C, C0)   # ol
    a.label("fl_1")
    a.movrr(0x5D, 0x11); a.subrr(0x5D, C1); a.movrr(0x5D, 0x11); a.jmp("fl_2", cc="C"); a.movrr(0x5D, C1)     # oh
    a.label("fl_2")
    a.movrr0(0x12, 0x5C); a.movrr0(0x13, 0x5D)
    a.movrr(0x52, 0x12); a.subrr(0x52, 0x13); a.jmp("fl_o", cc="C")
    for r in (0x10, 0x11): a.ldw(2, RTP); a.movrr(0x56, r); st_ro(a, 0x56, WB, 2); a.ad(WB, 1)   # untouched
    a.jmp("fl_l")
    a.label("fl_o")                                                       # the overlap ol .. oh - 1: a run
    from nspan import RUNS, RR, st_ro
    a.ldw(2, RUNS)
    for src in (0x5C, 0x5D, 0x5A, 0x44, 0x45): st_ro(a, src, RR, 2); a.ad(RR, 1)
    a.label("fl_p")                                                       # what is left: lo .. ol, oh .. hi
    for x, y, lab in ((0x10, 0x12, "fl_3"), (0x13, 0x11, "fl_4")):
        a.movrr(0x58, x); a.subrr(0x58, y); a.jmp(lab, cc="C", neg=True)
        for r in (x, y): a.ldw(2, RTP); a.movrr(0x56, r); st_ro(a, 0x56, WB, 2); a.ad(WB, 1)
        a.label(lab)
    a.jmp("fl_l")
    a.label("fl_x")
    a.ldw(2, RTP); a.ld(0x56, 0xFF); st_ro(a, 0x56, WB, 2)
    a.movrr(0x57, CUR); a.xr(0x57, 0x40); a.movrr0(CUR, 0x57); a.rtn()
    # ENDP: RT offsets $00 (x), $01 (y) -> biased angle $52/$53
    a.label("ENDP")
    a.ldw(2, RTP); a.ld_ro(0x50, 0x00, 2); a.ld_ro(0x51, 0x01, 2)
    a.movrr0(0x02, 0x50); a.movrr0(0x03, 0x51)
    a.movrr0(0x04, 0x50); a.an0(0x04, 0xFE); a.movrr0(0x06, 0x51); a.an0(0x06, 0xFE)
    a.ldw(0, LAPG); a.ldm_ro(0x44, 0x04, 2, ireg=0); a.ldm_ro(0x46, 0x06, 2, ireg=0)
    a.movrr0(0x0C, 0x46); a.movrr0(0x0D, 0x47)
    a.ld0(0x16, 0); a.subm(0x44, 0x0C, 2); a.jmp("ep_g", cc="C", neg=True)
    a.cmpm(0x44, 0x45); a.ld0(0x16, 1)
    a.label("ep_g")
    a.movrr0(0x1F, 0x45); test8(a, 0x1F, 0xF8); a.jmp("ep_c", cc="NZ")
    a.shr16(0x44, 0x45, 2); a.jmp("ep_i")
    a.label("ep_c"); a.ld(0x44, 0xFF); a.ld(0x45, 1)
    a.label("ep_i")
    a.movrr0(0x38, 0x44); a.sb(0x45, (-(P["ATAN"] >> 8)) & 0xFF); a.movrr0(0x1F, 0x45); a.movrr(0x78, 0x1F)
    a.ldm(0x52, 0x52, ireg=0, bank1=True); a.ld(0x53, 0)
    for flag, bit, add in ((0x16, 1, 0xFE), (0x02, 1, 0xFC), (0x03, 1, None)):
        s = f"ep_{flag:x}"
        test8(a, flag, bit); a.jmp(s, cc="NZ", neg=True)
        a.cmpm(0x52, 0x53)
        if add is not None: a.sb(0x53, add)
        a.label(s)
    a.addm(0x52, 0x0A, 2); a.an(0x53, 7); a.rtn()
