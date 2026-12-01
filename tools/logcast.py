#!/usr/bin/env python3
"""Angle-per-column + log/exp-table cast model (no multiplies).

Column i ray angle = yaw + (i-47) table steps; NA = 512 steps per turn
(0.703 deg/col, FOV 66.8 deg).
Height on axis x:  h = HS*|sin a| / (dist_x * cos(off_i))
  log domain:  S = LC[i] - LD[dist] - LS[|sin a|]      (all table bytes)
               h = EXP[S]  (saturates at 63)
Nearer wall = bigger S, so the axis choice happens before EXP.
"""
import math, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import colray as C, colray_fp as F

SW, MID, NA, HMAX = 95, 47, 512, 63
ROOMU = 256
STEP = 2*math.pi/NA
F_PX = (SW/2)/math.tan(STEP*SW/2)          # focal length matching this FOV
HS = 4*F_PX*ROOMU/12                        # same height scale convention

def tables(K):
    # LS: -log|sin| for one quadrant, indexed 0..NA/4  (0 -> huge)
    LS = [255 if j == 0 else min(255, round(-K*math.log2(math.sin(j*STEP)))) for j in range(NA//4+1)]
    LD = [0] + [round(K*math.log2(d)) for d in range(1, 257)]          # dist 1..256
    LC = [round(K*math.log2(HS/math.cos((i-MID)*STEP))) for i in range(SW)]
    lo = min(LC) - LD[256] - 255
    EXP = {s: min(HMAX, round(2**(s/K))) for s in range(lo, max(LC)+1)}  # floor, like native
    return LS, LD, LC, EXP

def lsin(LS, j):                      # -log|sin(j steps)| via quadrant folding
    j %= NA; j = j if j <= NA//2 else NA - j
    return LS[j if j <= NA//4 else NA//2 - j]

def frame(cx, cz, yaw, T):
    LS, LD, LC, EXP = T; out = []
    for i in range(SW):
        a = yaw + i - MID
        sx = LC[i] - lsin(LS, a)          # |sin a| -> x component
        sz = LC[i] - lsin(LS, a + NA//4)  # |cos a| -> z component
        dx = ROOMU - cx if (a % NA) < NA//2 else cx
        dz = ROOMU - cz if ((a + NA//4) % NA) < NA//2 else cz
        sx -= LD[max(1, dx)]; sz -= LD[max(1, dz)]
        out.append((EXP[sx], 'x') if sx >= sz else (EXP[sz], 'z'))
    return out

def ref(rx, rz, yaw):                 # float, same angle-column geometry
    out = []
    for i in range(SW):
        off = (i-MID)*STEP; a = yaw*STEP + off
        t, side, _ = C.cast(rx, rz, math.sin(a), math.cos(a))
        out.append((min(HMAX, 4*F_PX/(t*math.cos(off))), side))
    return out

if __name__ == "__main__":
    poses = [(6,2.5,15),(3,9,-40),(10,4,120),(6,6,200),(1.5,1.5,45),(11,11,300),(6,0.5,90),(0.3,6,250)]
    import random; random.seed(1)
    poses += [(random.uniform(.3,11.7), random.uniform(.3,11.7), random.uniform(0,360)) for _ in range(200)]
    print(f"angle cols: NA={NA}, FOV={math.degrees(STEP*SW):.1f} deg; {len(poses)} poses x 95 cols")
    for K in (16, 24, 32, 48):
        T = tables(K); LS, LD, LC, EXP = T
        errs, sides, n = [], 0, 0
        for rx, rz, ryaw in poses:
            yaw = round(ryaw*NA/360) % NA
            cx, cz = round(rx*ROOMU/12), round(rz*ROOMU/12)
            g = frame(cx, cz, yaw, T); r = ref(cx*12/ROOMU, cz*12/ROOMU, yaw)
            for (h, s), (hr, sr) in zip(g, r):
                errs.append(abs(h-hr)); n += 1
                sides += (s == sr or abs(h-hr) < 1)
        fits = max(LC) < 256 and max(LD) < 256
        print(f"K={K:2d}/octave: mean err {sum(errs)/n:.2f}px  max {max(errs):.2f}px  "
              f">1px {sum(e>1 for e in errs)/n*100:.1f}%   side ok {sides}/{n}   "
              f"bytes fit: {fits} (LC max {max(LC)}, LD max {max(LD)}), EXP size {len(EXP)}")
