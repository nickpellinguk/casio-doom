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
RA = 40                      # portal half-width (room units)
PLO = 128 - RA
RB_FRAC = 0.7                # window full height / wall height at the centre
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
    return dict(LS=LS, LD=LD, LC=LCv, EXP=EXP, smin=smin, G=G, LE=LE, EXPL=EXPL)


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
    for i in range(SW):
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
        out.append((h1, side, por))
    return out


def leg(T, lca, S1, L, c, f, L1, a2, which):
    off = 255 if L >= 256 else T["EXPL"][L]
    hpos = c - off if f else c + off
    u = hpos - PLO
    if hpos < 0 or hpos > 255 or not (0 <= u < 2*RA):
        return None
    hw = exp_at(T, S1 + T["LE"][u])
    lsS2, lsC2, fx2, fz2 = rec(T, a2)
    LD = T["LD"]
    if which == 'A':                          # exit B: fixed leg x (to x=256), variable z
        legx = LD[256] + lsS2
        legz = LD[hpos if fz2 == 0 else 256 - hpos] + lsC2
    else:                                     # exit A: fixed leg z, variable x
        legz = LD[256] + lsC2
        legx = LD[hpos if fx2 == 0 else 256 - hpos] + lsS2
    L2, side2 = (legx, 'x') if legz >= legx else (legz, 'z')
    d = abs(L1 - L2); Lt = max(L1, L2) + (T["G"][d] if d < 256 else 0)
    return (hw, exp_at(T, lca - Lt), side2)


def span(h, side):
    import drawkernel as D
    return D.span_rows(h, 0 if side == 'x' else 1)


def image(cols):
    img = [[0]*96 for _ in range(64)]
    for x, (h1, s1, por) in enumerate(cols):
        near = span(h1, s1)
        if por is None:
            for y in near: img[y][x] = 1
            continue
        hw, h2, s2 = por
        wt, wb = 32 - (hw + 1)//2, 32 + hw//2
        far = span(h2, s2)
        for y in range(64):
            if wt + 1 <= y < wb - 1: v = y in far
            elif wt <= y < wb: v = True            # rim
            else: v = y in near
            img[y][x] = int(v)
    return img


if __name__ == "__main__":
    from PIL import Image
    T = tables()
    poses = [(128, 64, 0), (200, 60, 470), (100, 150, 30), (60, 200, 420), (128, 128, 448), (200, 200, 400)]
    sheet = Image.new("L", (96*3*3 + 16, 64*3*2 + 8), 255)
    for n, (cx, cz, yaw) in enumerate(poses):
        img = image(frame(cx, cz, yaw, T))
        im = Image.new("L", (96, 64))
        im.putdata([40 if v else 200 for row in img for v in row])
        sheet.paste(im.resize((288, 192), Image.NEAREST), ((n % 3)*296, (n // 3)*200))
        np = sum(c[2] is not None for c in frame(cx, cz, yaw, T))
        print(f"pose {cx},{cz},{yaw}: {np} portal columns")
    sheet.save("/tmp/claude-0/portal_model.png")
