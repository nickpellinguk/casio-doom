#!/usr/bin/env python3
"""Native cost model for the interactive portal cube-room.

Models the COLUMN-based renderer the NM-320 would run (not the per-pixel POC):
 - 95 columns; per column one ray solved against the axis-aligned box using
   reciprocal LUTs (no runtime divide) and a few fixed-point multiplies;
 - portals handled as ellipse-clipped "windows": inside a portal's horizontal
   span the ray is teleported and re-cast once (one bounce) to get the
   see-through wall slice;
 - flat floor/ceiling (no per-pixel perspective texture);
 - the vertical span of each column is written to the LCD (draw cost).

Every primitive operation is tallied, then converted to NM-320 cycles with a
conservative per-op model, giving an fps estimate against the 3-4 fps target.
It also renders the frame so we can confirm the column model looks right.
"""
import math, sys
from PIL import Image
sys.path.insert(0, "tools")

W, H, D = 12.0, 8.0, 16.0
EYE_Y = 4.0
FOV = 70.0
WALLH = 63.0 * 4.0          # wall-height projection constant (tuned)
# portals (same as POC): A far wall z=D, B left wall x=0
PA = dict(wall='z', at=D, c=(7.0, 4.0), ra=2.2, rb=3.0)   # c=(u-center, v-center)
PB = dict(wall='x', at=0.0, c=(8.0, 4.0), ra=2.2, rb=3.0)
LINK = {'A': ('A', 'B'), 'B': ('B', 'A')}

# op tally
ops = {}
def op(name, n=1): ops[name] = ops.get(name, 0) + n

# cycle cost per primitive op, from LIVE emulator measurement:
#   reg-imm/ALU op = 10 cyc, LDM 16-bit load = 22 cyc (tools/bench.py).
#   quarter-square 8x8->16 multiply = ~270 cyc MEASURED end-to-end on hardware
#     (tools/qsquare.py; all products exact incl 255*255). Higher than the
#     190-cyc primitive estimate because of two-bank pointer construction and
#     4 byte-table loads; a 16-bit-entry table would cut it toward ~210.
#   reciprocal/height LUT ~= 40 cyc (pointer build + LDM).
CYC = dict(mul=270, recip=40, add=10, cmp=10, lut=10, draw_nib=8)

def recip(x):
    op('recip'); op('cmp')
    return 1.0/x if abs(x) > 1e-9 else 1e9

def solve_wall(cx, cz, dx, dz):
    """Nearest box wall along the ray; returns (dist, axis, hx, hz)."""
    op('add', 2)                       # (W-cx),(D-cz) style
    if dx > 0: tx = (W-cx)*recip(dx)
    elif dx < 0: tx = (0-cx)*recip(dx)
    else: tx = 1e9
    if dx != 0: op('mul')
    if dz > 0: tz = (D-cz)*recip(dz)
    elif dz < 0: tz = (0-cz)*recip(dz)
    else: tz = 1e9
    if dz != 0: op('mul')
    op('cmp')
    if tx < tz: t, axis = tx, 'x'
    else: t, axis = tz, 'z'
    op('mul', 2)                       # hit point hx,hz = c + d*t
    return t, axis, cx+dx*t, cz+dz*t

def portal_on(axis, hx, hz):
    p = PA if axis == 'z' else PB
    if axis == 'z' and abs(hz-D) > 1e-6: return None
    if axis == 'x' and abs(hx-0.0) > 1e-6: return None
    u = (hx if axis == 'z' else hz) - p['c'][0]
    op('add')
    # horizontal ellipse test at eye height: (u/ra)^2 + (v/rb)^2, v = EYE_Y-cv
    v = EYE_Y - p['c'][1]; op('add')
    e = (u/p['ra'])**2 + (v/p['rb'])**2
    op('mul', 2); op('add')
    op('cmp')
    return (p, u, v) if e < 1.0 else None

def render_and_cost(cam, yaw_deg, w=95, h=63, draw=True):
    global ops; ops = {}
    f = (w/2)/math.tan(math.radians(FOV/2))
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cx, cz = cam
    img = Image.new('L', (w, h), 255); px = img.load() if draw else None
    for i in range(w):
        op('lut', 2)                   # per-column ray dir (cos,sin) from LUT
        xs = (i - w/2)/f
        dx = xs*cy + sy; dz = cy - xs*sy
        op('add', 2)
        dist, axis, hx, hz = solve_wall(cx, cz, dx, dz)
        # fisheye correction + wall height via reciprocal LUT
        op('mul'); perp = dist*cy        # approx perp (model)
        colh = WALLH*recip(perp); op('mul')
        pr = portal_on(axis, hx, hz)
        seethru = None
        if pr:
            # teleport + one re-cast through the twin portal
            op('add', 4); op('mul', 2)   # frame transform of pos+dir
            d2, ax2, h2x, h2z = solve_wall(cx, cz, -dx, -dz)  # modelled second cast
            op('mul'); colh2 = WALLH*recip(max(d2*cy, .1)); op('mul')
            seethru = colh2
        # draw the column (vertical span) -> nibbles
        if draw:
            top = max(0, int(h/2 - colh)); bot = min(h-1, int(h/2 + colh))
            for j in range(h):
                val = 0
                if top <= j <= bot:
                    val = 255 if ((i//6 + j//6) % 2 == 0) else 0   # cheap panels
                if seethru is not None:
                    t2 = int(h/2 - seethru); b2 = int(h/2 + seethru)
                    # ellipse vertical clip (cheap): draw see-thru band darker
                    if t2 <= j <= b2 and top <= j <= bot:
                        val = 0 if ((i//4 + j//4) % 2 == 0) else 255
                px[i, j] = val
        op('draw_nib', 16)              # 16 nibbles written per column
    total = sum(ops[k]*CYC.get(k, 0) for k in ops)
    return img, dict(ops), total

if __name__ == '__main__':
    # worst-case-ish: facing into the room so both portals are near view
    img, tally, cyc = render_and_cost((6.0, 2.0), 0.0, 95, 63)
    img.resize((380, 252), Image.NEAREST).save('out/portal_colcast.png')
    khz = 910.0
    ms = 1000*cyc/ (khz*1000)
    print("op tally:", {k: tally[k] for k in sorted(tally)})
    print(f"\nestimated cycles/frame: {cyc:,}")
    print(f"at {khz:.0f} kHz: {ms:.1f} ms/frame -> {1000/ms:.2f} fps")
    for mulc in (100, 150, 250):
        CYC['mul'] = mulc
        c2 = sum(tally[k]*CYC.get(k, 0) for k in tally)
        print(f"  (if multiply = {mulc} cyc: {1000/(1000*c2/(khz*1000)):.2f} fps)")
