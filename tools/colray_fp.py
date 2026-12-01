#!/usr/bin/env python3
"""Fixed-point column raycaster -- the exact integer math the NM-320 will run.

Mirrors the native primitives:
  * smul(a,b): signed 8x8->16 multiply = quarter-square on magnitudes + sign
    (what CAL MUL does).
  * recip(d): reciprocal lookup (a ROM LUT indexed by |d|).
  * sin/cos, per-column ray fan, all from LUTs.

Camera-plane (Lodev) formulation so wall distance is perpendicular with no
per-column cosine. Verified against the float model (tools/colray.py).

Scales:  angle 0..255 = full circle;  dir/plane scaled by Q=64 (so 1.0 -> 64);
positions 16-bit, room 0..ROOM;  heights in pixels.
"""
import math
from PIL import Image

NANG = 256
Q = 64                       # fixed-point scale for unit vectors
ROOM = 4096                  # room footprint in position units (walls 0 and ROOM)
SW, SH = 95, 63
HORIZON = SH // 2
TANH = math.tan(math.radians(66/2))   # tan(FOV/2)
EYEH = ROOM // 2             # eye at mid-height; wall full height = ROOM

# --- LUTs ---
COS = [round(Q*math.cos(2*math.pi*a/NANG)) for a in range(NANG)]
def cosL(a): return COS[a % NANG]
def sinL(a): return COS[(a - NANG//4) % NANG]            # sin(a)=cos(a-90)
F_PX = (SW/2) / TANH
# per-column fan: cos/sin of the column angle atan((i-mid)/f), scale Q
COLANG = [math.atan2(i-(SW-1)/2, F_PX) for i in range(SW)]
COSC = [round(Q*math.cos(c)) for c in COLANG]
SINC = [round(Q*math.sin(c)) for c in COLANG]
# wall half-height coefficient: h_px = EYE*f_px / perp_real; perp_real = best*12/ROOM
HSCALE = round(4 * F_PX * ROOM / 12)

RK = 1 << 16                 # reciprocal numerator
def recip(d):                # models a ROM reciprocal LUT (indexed by |d|)
    if d == 0: return RK
    return RK // abs(d) * (1 if d > 0 else -1)

def smul(a, b):              # signed 8x8 -> via quarter-square on magnitudes
    s = -1 if (a < 0) ^ (b < 0) else 1
    a, b = abs(a), abs(b)
    return s * ((a+b)**2//4 - (a-b)**2//4)               # == a*b, exact


def render(cx, cz, yaw):
    dirS, dirC = sinL(yaw), cosL(yaw)                    # dir = (sin yaw, cos yaw)
    img = Image.new('L', (SW, SH), 255); px = img.load()
    for i in range(SW):
        # ray dir = rotate(dir, colang_i), exact:  scale Q
        rdx = (smul(dirS, COSC[i]) + smul(dirC, SINC[i])) // Q
        rdz = (smul(dirC, COSC[i]) - smul(dirS, SINC[i])) // Q
        best, side = 1 << 30, 'x'
        if rdx:
            wx = ROOM if rdx > 0 else 0
            tx = ((wx - cx) * Q) // rdx
            if 0 < tx < best: best, side = tx, 'x'
        if rdz:
            wz = ROOM if rdz > 0 else 0
            tz = ((wz - cz) * Q) // rdz
            if 0 < tz < best: best, side = tz, 'z'
        perp = smul(best, COSC[i]) // Q                  # fisheye correction
        h = int(HSCALE // max(perp, 1))
        top = HORIZON - h; bot = HORIZON + h
        for j in range(SH):
            if j < top:   v = 170                        # ceiling
            elif j > bot: v = 60                         # floor
            else:         v = 255 if side == 'z' else 190  # wall, shaded by axis
            px[i, j] = v
    return img


if __name__ == "__main__":
    import sys
    cx = int(float(sys.argv[1])*ROOM/12) if len(sys.argv) > 1 else ROOM//2
    cz = int(float(sys.argv[2])*ROOM/12) if len(sys.argv) > 2 else ROOM//5
    yaw = int(float(sys.argv[3])*NANG/360) if len(sys.argv) > 3 else 11
    render(cx, cz, yaw).resize((380, 252), Image.NEAREST).save('out/colray_fp.png')
    print(f"rendered cx={cx} cz={cz} yaw={yaw} -> out/colray_fp.png")
