#!/usr/bin/env python3
"""Height-direct fixed-point cast (the scheme the native loop will run).

h = C_i*|r|/dist,  C_i = HS/COSC[i] (per-column const, folds fisheye),
dist = |wall - cam| (per-FRAME, 4 walls) -> normalised reciprocal (R, e) once/frame.
Per column:  P = |r|*R (quarter-square) ; M = C_i*(P>>8) (mulc) ; h = M >> (7-e).
Nearer wall = taller one: h = max(h_x, h_z).  No division by the ray direction.
Room in units 0..256.
"""
import math, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import colray_fp as F

ROOMU = 256
HS = round(4 * F.F_PX * ROOMU / 12)                  # 6237
CI = [round(HS / c) for c in F.COSC]                  # per-column, 97..115
HMAX = 63

def recip_norm(dist):                                 # per-frame: 1/dist ~= R*2^e/32768
    dist = max(1, min(255, dist)); e = 0
    while (dist << e) < 128: e += 1
    return 32767 // (dist << e), e

def column(i, rdx, rdz, wx, wz):
    best, side = 0, 'x'
    for r, (R, e), s in ((rdx, wx[rdx > 0], 'x'), (rdz, wz[rdz > 0], 'z')):
        P = abs(r) * R                                # quarter-square (8x8)
        M = CI[i] * (P >> 8)                          # mulc by const C_i
        h = min(HMAX, M >> (7 - e))
        if h > best: best, side = h, s
    return best, side

def frame(cx, cz, yaw):                               # cx,cz in 0..256
    wx = {False: recip_norm(cx), True: recip_norm(ROOMU - cx)}   # rdx<0 -> wall 0
    wz = {False: recip_norm(cz), True: recip_norm(ROOMU - cz)}
    dS, dC = F.sinL(yaw), F.cosL(yaw); out = []
    for i in range(F.SW):
        rdx = (F.smul(dS, F.COSC[i]) + F.smul(dC, F.SINC[i])) >> 6
        rdz = (F.smul(dC, F.COSC[i]) - F.smul(dS, F.SINC[i])) >> 6
        out.append(column(i, rdx, rdz, wx, wz))
    return out

if __name__ == "__main__":
    # compare against the float model, heights clamped the same way
    sys.path.insert(0, "tools"); import colray as C
    errs = []; sides = 0; n = 0
    for (rx, rz, ryaw) in [(6, 2.5, 15), (3, 9, -40), (10, 4, 120), (6, 6, 200), (1.5, 1.5, 45)]:
        cx, cz, yaw = round(rx*ROOMU/12), round(rz*ROOMU/12), round(ryaw*256/360) % 256
        got = frame(cx, cz, yaw)
        for i in range(F.SW):
            a = math.radians(ryaw) + F.COLANG[i]
            t, side, u = C.cast(rx, rz, math.sin(a), math.cos(a))
            href = min(HMAX, 4*F.F_PX/(t*math.cos(F.COLANG[i])))
            errs.append(abs(got[i][0] - href)); n += 1
            sides += (got[i][1] == side)
    print(f"C_i range {min(CI)}..{max(CI)}  (fits 8-bit constant)")
    print(f"height error vs float over {n} columns: mean {sum(errs)/n:.2f}px  max {max(errs):.1f}px")
    print(f"wall-side agreement: {sides}/{n}")
