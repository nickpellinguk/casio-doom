#!/usr/bin/env python3
"""Integer model of the native portal cast (mirrors portal.py step by step).

Square room 0..256. Portal A on wall z=256 centred x=128, portal B on wall
x=0 centred z=128; both half-width RA, elliptical, centred at eye height so
the window is symmetric about the horizon. A ray hitting A leaves B turned
+90 deg (angle +128 steps), and vice versa; one bounce.
Everything stays in the log domain:
  offset along the wall   = EXPL[LD + LS_a - LS_b]
  window height           = EXP[S1 + LE[u]]
  total path log (t1+t2)  = max(L1,L2) + G[|L1-L2|]     (log-add table)
  far height              = EXP[LC - Lt]
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import logcast as LC, logkernel as Kn

K = Kn.K
RA = 28                      # portal half-width (room units)
PLO = 128 - RA
RB_FRAC = 0.95               # window full height / wall height at the centre
NA, SW, MID = LC.NA, LC.SW, LC.MID


def tables():
    LS, LD, LCv, EXP = LC.tables(K)
    smin = min(EXP)
    G = [round(K*math.log2(1 + 2**(-d/K))) for d in range(256)]
    LE = []
    for u in range(2*RA):
        uc = (u + 0.5 - RA)/RA
        LE.append(max(-255, round(K*math.log2(RB_FRAC*math.sqrt(1 - uc*uc)))))
    EXPL = {L: min(255, round(2**(L/K))) for L in range(-256, 256)}
    LDX = [0] + [round(K*math.log2(d)) for d in range(1, 513)]    # distances up to 512 (second camera)
    return dict(LS=LS, LD=LD, LC=LCv, EXP=EXP, smin=smin, G=G, LE=LE, EXPL=EXPL, LDX=LDX)


LEVEL2 = True        # a portal seen through a portal shows its own view (one level deeper: plain wall)
VIRTUAL = True       # far view: True = second camera (the eye carried through the portal), False = two legs


def eye_through(which, cx, cz):
    """The eye carried through a portal: A (z=256 wall) leads out of B (x=0 wall) and vice versa.
    A point at lateral x on A appears at z = 256 - x on B, and depth in front of A becomes depth behind B."""
    return (cz - 256, 256 - cx) if which == 'A' else (256 - cz, cx + 256)


def cast_from(T, i, a, ex, ez, ox=None, oz=None, full=False):
    """The near cast from an arbitrary eye (ex, ez may lie outside the room, up to 512 from a wall):
    (h, panel side) for screen column i looking along angle a. Seam offsets are measured from the
    point (ox, oz) on the ray (default the eye): the log tables' rounding grows with the offset,
    so the second camera measures them from where the ray leaves the portal."""
    if ox is None: ox, oz = ex, ez
    LDX = T["LDX"]; ld = lambda d: LDX[max(1, d)]
    lsS, lsC, fx, fz = rec(T, a)
    lca = T["LC"][i]
    Sx = lca - lsS - (ld(ex) if fx else ld(256 - ex))
    Sz = lca - lsC - (ld(ez) if fz else ld(256 - ez))
    if Sx >= Sz:
        off = ex_(T, (ld(ox) if fx else ld(256 - ox)) + lsS - lsC); u = oz - off if fz else oz + off
    else:
        off = ex_(T, (ld(oz) if fz else ld(256 - oz)) + lsC - lsS); u = ox - off if fx else ox + off
    if full:                     # also (S, the portal this wall hit could be, u as a byte)
        wall = ('B' if fx else None) if Sx >= Sz else ('A' if not fz else None)
        return exp_at(T, max(Sx, Sz)), par(u), (max(Sx, Sz), wall, u & 0xFF)
    return exp_at(T, max(Sx, Sz)), par(u)


def ex_(T, L):
    """Offset along the wall, modulo 256 (only its low 6 bits matter for seams): unlike ex(),
    no clamp at 255, since from the second camera offsets reach about 500."""
    return round(2**(max(L, -256)/K)) & 0xFF


def rec(T, j):
    LS = T["LS"]; j %= NA
    return (LC.lsin(LS, j), LC.lsin(LS, j + NA//4),
            0 if j < NA//2 else 1, 0 if (j + NA//4) % NA < NA//2 else 1)


def exp_at(T, s):           # EXP memory read; below table = zero prefix
    s = max(s, T["smin"] - 256)
    return T["EXP"].get(s, 0)


def frame(cx, cz, yaw, T):
    """Per column: (h1, side1, portal or None) with portal = (hw, h2, side2)."""
    LD = T["LD"]; out = []
    ld = lambda d: LD[max(1, d)]
    LDx0, LDx1, LDz0, LDz1 = ld(cx), ld(256 - cx), ld(cz), ld(256 - cz)
    global EYE, I_COL; EYE = (cx, cz)
    for i in range(SW):
        I_COL = i
        a = (yaw + i - MID) % NA
        lsS, lsC, fx, fz = rec(T, a)
        lca = T["LC"][i]
        Sx = lca - lsS - (LDx0 if fx else LDx1)
        Sz = lca - lsC - (LDz0 if fz else LDz1)
        side, S1 = ('x', Sx) if Sx >= Sz else ('z', Sz)
        h1 = exp_at(T, S1); por = None
        if side == 'z' and fz == 0:          # portal A (wall z=256)
            por = leg(T, lca, S1, LDz1 + lsC - lsS, cx, fx, LDz1 + lsC, a + NA//4, 'A')
        elif side == 'x' and fx == 1:        # portal B (wall x=0)
            por = leg(T, lca, S1, LDx0 + lsS - lsC, cz, fz, LDx0 + lsS, a - NA//4, 'B')
        out.append((h1, panel(T, side, fx, fz, lsS, lsC, LDx0, LDx1, LDz0, LDz1, cx, cz), por))
    return out


def ex(T, L):                       # EXPL with the native clamp
    return 255 if L >= 256 else T["EXPL"][max(L, -256)]


def par(u):                         # 4 panels per wall; 'z' = seam column (black)
    return 'z' if ((u + 6) & 0x3F) < 12 else 'x'


def panel(T, side, fx, fz, lsS, lsC, LDx0, LDx1, LDz0, LDz1, cx, cz):
    if side == 'x':
        off = ex(T, (LDx0 if fx else LDx1) + lsS - lsC); return par(cz - off if fz else cz + off)
    off = ex(T, (LDz0 if fz else LDz1) + lsC - lsS); return par(cx - off if fx else cx + off)


def leg(T, lca, S1, L, c, f, L1, a2, which):
    off = 255 if L >= 256 else T["EXPL"][L]
    hpos = c - off if f else c + off
    u = hpos - PLO
    if hpos < 0 or hpos > 255 or not (0 <= u < 2*RA):
        return None
    hw = exp_at(T, S1 + T["LE"][u])
    if VIRTUAL:
        vx, vz = eye_through(which, *EYE)
        o = 256 - hpos                                    # where the ray leaves the other portal
        h2, side2, (S2, wall, u2) = cast_from(T, I_COL, a2, vx, vz, *((0, o) if which == 'A' else (o, 256)), full=True)
        nest = None
        if LEVEL2 and wall == which and 0 <= u2 - PLO < 2*RA:       # the same portal again, seen through itself
            hw2 = exp_at(T, S2 + T["LE"][u2 - PLO])
            o2 = (256 - u2) & 0xFF
            a3 = a2 + (NA//4 if which == 'A' else -NA//4)
            h3, side3 = cast_from(T, I_COL, a3, *eye_through(which, vx, vz), *((0, o2) if which == 'A' else (o2, 256)))
            nest = (hw2, h3, side3)
        return (hw, h2, side2, which, nest)
    lsS2, lsC2, fx2, fz2 = rec(T, a2)
    LD = T["LD"]
    if which == 'A':                          # exit B: fixed leg x (to x=256), variable z
        legx = LD[256] + lsS2
        legz = LD[hpos if fz2 == 0 else 256 - hpos] + lsC2
    else:                                     # exit A: fixed leg z, variable x
        legz = LD[256] + lsC2
        legx = LD[hpos if fx2 == 0 else 256 - hpos] + lsS2
    L2, side2 = (legx, 'x') if legz >= legx else (legz, 'z')
    o = 256 - hpos                        # exit point along the other portal's wall
    if which == 'A':
        if side2 == 'x': off = ex(T, L2 - lsC2); u = o - off if fz2 else o + off
        else: u = ex(T, L2 - lsS2)
    else:
        if side2 == 'z': off = ex(T, L2 - lsS2); u = o - off if fx2 else o + off
        else: u = 256 - ex(T, L2 - lsC2)
    side2 = par(u)
    d = abs(L1 - L2); Lt = max(L1, L2) + (T["G"][d] if d < 256 else 0)
    return (hw, exp_at(T, lca - Lt), side2, which)


def span(h, side):
    import drawkernel as D
    return D.span_rows(h, 0 if side == 'x' else 1)


# ---------------- avatar: you, seen through a portal ----------------
AV_H = 5.2                                    # figurine height (room units; wall = 8)
AV_SIZES = list(range(4, 25, 2)) + list(range(27, 49, 3))   # sprite heights (px)
KAV = round(K*math.log2(AV_H/8))              # avatar height / wall height


def size_of(h):
    h = max(AV_SIZES[0], min(AV_SIZES[-1], h))
    return max(i for i, sz in enumerate(AV_SIZES) if sz <= h)


def sprites():
    import avatar_sprite as AS
    out = []
    for hs in AV_SIZES:
        ink, mask = AS.render_sprite(hs)
        w = len(ink[0]); hwall = round(hs*8/AV_H); yb = 31 + hwall//2
        cols = []
        for t in range(w):
            colink = {}; colmask = {}
            for j in range(hs):
                y = yb - hs + 1 + j
                if 0 <= y < 64 and mask[j][t]:
                    colmask[y] = 1; colink[y] = 0 if ink[j][t] else 1   # lit -> white pixel
            cols.append((colink, colmask))
        out.append(cols)
    return out


def avatar(cx, cz, yaw, T):
    """Per frame: {portal: (sx, w)} and the sprite index (shared by both)."""
    LDt = lambda d: T["LD"][max(1, d)]
    ld9 = lambda v: LDt(v >> 1) + 32 if v >= 128 else LDt(v)
    j0 = (yaw - MID) % NA
    p, q = 256 - cx - cz, 256 + cx - cz
    Lp, Lq = ld9(abs(p)), ld9(q)
    at = lambda l: min(128, round(math.atan(2**(max(-256, min(255, l))/K))/LC.STEP))
    aA, aB = at(Lp - Lq), at(Lq - Lp)
    thA = (NA - aA) % NA if p < 0 else aA
    thB = (NA - aB) % NA if p >= 0 else NA//2 + aB
    d = abs(Lp - Lq); lt = max(Lp, Lq) + (T["G"][min(2*d, 255)] >> 1)
    h = exp_at(T, T["LC"][MID] + KAV - lt)
    size = size_of(h)
    w = WIDTHS[size]; res = {}
    for which, th in (('A', thA), ('B', thB)):
        c9 = (th - j0) % NA
        if c9 >= NA//2: c9 -= NA
        vis = -64 <= c9 <= 160
        res[which] = ((c9 - w//2) & 0xFF, w if vis else 0)
    return res, size


SPR = None
WIDTHS = None
def _init():
    global SPR, WIDTHS
    if SPR is None:
        SPR = sprites(); WIDTHS = [len(c) for c in SPR]


def image(cols, av=None):
    img = [[0]*96 for _ in range(64)]
    for x, (h1, s1, por) in enumerate(cols):
        near = span(h1, s1)
        if por is None:
            for y in near: img[y][x] = 1
            continue
        hw, h2, s2 = por[:3]
        wt, wb = 32 - (hw + 1)//2, 32 + hw//2
        far = span(h2, s2)
        nest = por[4] if len(por) > 4 else None
        if nest:                                   # the portal seen through the portal: window, rim, deeper view
            hw2, h3, s3 = nest
            w2t, w2b = 32 - (hw2 + 1)//2, 32 + hw2//2
            far3 = span(h3, s3)
            far = {y for y in range(64) if (y in far3 if w2t + 1 <= y < w2b - 1 else
                                            True if w2t <= y < w2b else y in far)}
        spr = None
        if av is not None:
            rng, size = av; sx, w = rng[por[3]]
            t = (x - sx) & 0xFF
            if t < w: spr = SPR[size][t]
        for y in range(64):
            if wt + 1 <= y < wb - 1:
                v = y in far
                if spr and y in spr[1]: v = bool(spr[0][y])
            elif wt <= y < wb: v = True            # rim
            else: v = y in near
            img[y][x] = int(v)
    return img


if __name__ == "__main__":
    from PIL import Image
    T = tables(); _init()
    poses = [(128, 64, 0), (200, 60, 470), (100, 150, 30), (60, 200, 420), (128, 128, 448), (200, 200, 400)]
    sheet = Image.new("L", (96*3*3 + 16, 64*3*2 + 8), 255)
    for n, (cx, cz, yaw) in enumerate(poses):
        img = image(frame(cx, cz, yaw, T), avatar(cx, cz, yaw, T))
        im = Image.new("L", (96, 64))
        im.putdata([40 if v else 200 for row in img for v in row])
        sheet.paste(im.resize((288, 192), Image.NEAREST), ((n % 3)*296, (n // 3)*200))
        np = sum(c[2] is not None for c in frame(cx, cz, yaw, T))
        print(f"pose {cx},{cz},{yaw}: {np} portal columns")
    sheet.save("/tmp/claude-0/portal_model.png")
    print("nested columns:", [sum(1 for c in frame(*p, T) if c[2] and c[2][4]) for p in poses])
