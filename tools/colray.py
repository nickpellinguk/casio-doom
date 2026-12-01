#!/usr/bin/env python3
"""Column raycaster model for the cube room -- the algorithm the native engine
will run (stage 3 CAST), plus camera update (stage 2).

One ray per screen column against the axis-aligned box (walls x=0/W, z=0/D).
This is the reference/spec: it is written the way the NM-320 will compute it
(a per-column ray dir from a LUT, a wall-distance reciprocal, a wall-height
reciprocal), first in float to fix the look and measure value ranges, so the
fixed-point/LUT native port has an exact target.
"""
import math
from PIL import Image

W = D = 12.0          # room footprint
H = 8.0               # wall height
EYE = 4.0             # eye height (mid-wall)
FOV = 66.0
SW, SH = 95, 63
HORIZON = SH // 2
PANEL = 3.0           # wall panel size for the seam texture


def cast(cx, cz, dx, dz):
    """Nearest box wall along ray (cx,cz)+(dx,dz); return (t, 'x'|'z', u)."""
    t, side, u = 1e9, 'x', 0.0
    if dx > 1e-9:   tx = (W - cx) / dx
    elif dx < -1e-9: tx = (0 - cx) / dx
    else: tx = 1e9
    if 1e-6 < tx < t:
        t, side = tx, 'x'; u = cz + dz*tx
    if dz > 1e-9:   tz = (D - cz) / dz
    elif dz < -1e-9: tz = (0 - cz) / dz
    else: tz = 1e9
    if 1e-6 < tz < t:
        t, side = tz, 'z'; u = cx + dx*tz
    return t, side, u


def render(cx, cz, yaw_deg):
    f = (SW/2) / math.tan(math.radians(FOV/2))
    img = Image.new('L', (SW, SH), 255); px = img.load()
    for i in range(SW):
        colang = math.atan2((i - (SW-1)/2), f)          # per-column angle
        a = math.radians(yaw_deg) + colang
        dx, dz = math.sin(a), math.cos(a)               # yaw 0 looks +z
        t, side, u = cast(cx, cz, dx, dz)
        perp = t * math.cos(colang)                     # fisheye correction
        h = (EYE * f) / perp                            # half wall-height on screen
        top = int(HORIZON - h); bot = int(HORIZON + (H - EYE) * f / perp)
        for j in range(SH):
            if j < top:                                 # ceiling
                v = 255 if (int(u/PANEL) ^ (j//4)) & 1 else 180
            elif j > bot:                               # floor
                v = 0 if ((int(u/PANEL) + j//4) & 1) else 120
            else:                                       # wall panel with seams
                wy = (bot - j) / (bot - top + 1) * H    # world height on wall
                seam = (u % PANEL) < 0.18 or (u % PANEL) > PANEL-0.18 \
                    or (wy % PANEL) < 0.18 or (wy % PANEL) > PANEL-0.18
                shade = 0 if side == 'x' else 60        # darken one wall axis
                v = 0 if seam else (255 if side == 'z' else 200)
            px[i, j] = v
    return img


# stage 2: camera update from d-pad bits (same math the native code will do)
def move(cam, dpad, step=0.5, turn=6.0):
    cx, cz, yaw = cam
    if dpad.get('L'): yaw -= turn
    if dpad.get('R'): yaw += turn
    s, c = math.sin(math.radians(yaw)), math.cos(math.radians(yaw))
    if dpad.get('U'): cx += s*step; cz += c*step
    if dpad.get('D'): cx -= s*step; cz -= c*step
    cx = min(max(cx, 0.6), W-0.6); cz = min(max(cz, 0.6), D-0.6)
    return (cx, cz, yaw)


if __name__ == "__main__":
    import sys
    cx = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
    cz = float(sys.argv[2]) if len(sys.argv) > 2 else 2.5
    yaw = float(sys.argv[3]) if len(sys.argv) > 3 else 15.0
    render(cx, cz, yaw).resize((380, 252), Image.NEAREST).save('out/colray.png')
    print(f"rendered ({cx},{cz}) yaw {yaw} -> out/colray.png")
