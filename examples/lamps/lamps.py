#!/usr/bin/env python3
"""Desk lamps and balls: a 2D vector-art short drawn in real time on the fx-7000G, from external ROM.

An original homage to the idea of a playful desk lamp. Each lamp is a rig: a base, two arm rods
and a shade, posed per frame by a few bytes (base position, base tilt, two arm angles, shade
angle). Every rig point is its parent plus r (cos, sin) of (bone angle + a fixed offset), read from
a quarter-scale-free sine table for that radius: no multiplies, straight-line lookups.

Drawing is the edge-flag fill from examples/solids: each polygon edge toggles one pixel per row in
a band buffer, and a running xor along each band (8 bytes at a time) fills it while it streams to
the LCD. Shapes therefore combine by xor: the black shade gets a white bulb mouth by drawing the
mouth polygon inside it, and overlapping rods leave small white hinge pins at the joints.

The integer model here and the native code match bit for bit.
"""
import math, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [os.path.join(ROOT, "tools"), os.path.join(ROOT, "examples", "solids")]
import extrom
from asm import Asm, CMD, DAT
import solids as S

BIT = S.BIT
FLOOR = 58                     # floor row (base bottom)
XB = 127                       # x bias: column = high byte of the 8.8 x

# ---------------------------------------------------------------- the rig
# A part's points are (u, v) in pixels in the part's frame: u along its angle, v to its left (up
# when the angle is 0). A rig point is (parent point, bone, r, alpha): parent + r dir(bone + alpha).
BASE = [(-11, 0), (11, 0), (7, 5), (-7, 5)]
SHADE = [(-5, -2), (-1, -3), (11, -8), (11, 8), (-1, 3), (-5, 2)]
MOUTH = [(8, -5), (10.5, -6.5), (10.5, 6.5), (8, 5)]
L1, L2, ROD = 18, 15, 1.0      # arm lengths, rod half-thickness


def polar(u, v):
    r = math.hypot(u, v)
    return r, round(math.atan2(v, u)*128/math.pi) & 255


class Rig:
    """Points (index, parent, bone, radius, alpha) in evaluation order; bones: 0 base tilt, 1 lower
    arm, 2 upper arm, 3 shade. Point 0 is the base origin (from the pose). Polygons index points."""
    def __init__(self, scale=1.0):
        self.pts, self.polys, self.radii = [None], [], []
        def add(parent, bone, u, v):
            r, al = polar(u*scale, v*scale)
            q = round(r*4)/4                                # radii on a quarter-pixel grid
            if q not in self.radii: self.radii.append(q)
            self.pts.append((parent, bone, q, al)); return len(self.pts) - 1
        base = [add(0, 0, u, v) for u, v in BASE]
        j0 = add(0, 0, 0, 5)
        j1 = add(j0, 1, L1, 0)
        j2 = add(j1, 2, L2, 0)
        rod = lambda a, b, bone: [add(a, bone, 0, -ROD), add(b, bone, 0, -ROD), add(b, bone, 0, ROD), add(a, bone, 0, ROD)]
        r1, r2 = rod(j0, j1, 1), rod(j1, j2, 2)
        shade = [add(j2, 3, u, v) for u, v in SHADE]
        mouth = [add(j2, 3, u, v) for u, v in MOUTH]
        self.polys = [base, r1, r2, shade, mouth]


def table(r):
    """r sin(2 pi t / 256) in 8.8 pixels, 16-bit."""
    return [round(r*256*math.sin(2*math.pi*t/256)) & 0xFFFF for t in range(256)]


def points(rig, pose, T):
    """pose = (x 8.8 incl. bias, y 8.8, tilt, arm1, arm2, shade). Screen y grows downwards."""
    x0, y0, *ang = pose
    P = [(x0 & 0xFFFF, y0 & 0xFFFF)]
    for parent, bone, r, al in rig.pts[1:]:
        t = T[r]; a = (ang[bone] + al) & 255
        x, y = P[parent]
        P.append(((x + t[(a + 64) & 255]) & 0xFFFF, (y - t[a]) & 0xFFFF))
    return P


def frame(rigs, poses):
    buf = [[0]*96 for _ in range(8)]
    for rig, pose in zip(rigs, poses):
        T = {r: table(r) for r in rig.radii}
        P = points(rig, pose, T)
        for poly in rig.polys:
            for k in range(len(poly)):
                S.edge(buf, P[poly[k]], P[poly[(k + 1) % len(poly)]], recip=True)
    img = [[0]*96 for _ in range(64)]
    for band in range(8):
        acc = 0
        for c in range(96):
            acc ^= buf[band][c]
            for r in range(8):
                if acc & BIT[r]: img[band*8 + r][c] = 1
    return img


# ---------------------------------------------------------------- animation
def hop_pose(t, x):
    """One hop cycle, t in 0..1: crouch, spring, fly, land. Angles in degrees (0 = right, 90 = up),
    facing right: lower arm up and a little back, upper arm forward, shade pointing down ahead.
    Returns (x, lift, tilt, arm1, arm2, shade) in pixels and degrees."""
    def ease(a, b, u): u = max(0.0, min(1.0, u)); return a + (b - a)*(3*u*u - 2*u*u*u)
    REST = (0, 100, 15, -60)                      # tilt, arm1, arm2, shade
    CROUCH = (6, 122, -12, -95)
    SPRING = (-8, 84, 48, -20)
    FLY = (-3, 98, 25, -50)
    LAND = (5, 118, -5, -85)
    keys = [(0.0, REST, 0), (0.22, CROUCH, 0), (0.36, SPRING, 0), (0.58, FLY, 1), (0.8, LAND, 0), (1.0, REST, 0)]
    for (t0, p0, l0), (t1, p1, l1) in zip(keys, keys[1:]):
        if t0 <= t <= t1: break
    u = (t - t0)/(t1 - t0)
    tilt, arm1, arm2, shade = (ease(a, b, u) for a, b in zip(p0, p1))
    lift = 16*math.sin(math.pi*(t - 0.36)/(0.8 - 0.36)) if 0.36 < t < 0.8 else 0.0
    return x, lift, tilt, arm1, arm2, shade


def sequence(nhops=2, per=24, x0=32, dx=14):
    """Hops to the right and back: per frames a hop; poses as bytes."""
    out = []
    xs = [x0 + dx*i for i in range(nhops + 1)]
    path = list(zip(xs, xs[1:])) + list(zip(xs[::-1], xs[::-1][1:]))
    for a, b in path:
        flip = b < a
        for k in range(per):
            t = k/per
            x = a + (b - a)*max(0.0, min(1.0, (t - 0.3)/0.55))
            _, lift, tilt, arm1, arm2, shade = hop_pose(t, x)
            if flip:                # facing left: mirror the angles
                tilt, arm1, arm2, shade = -tilt, 180 - arm1, 180 - arm2, 180 - shade
            q = lambda d: round(d*256/360) & 255
            out.append((round(x*256) + XB, round((FLOOR - lift)*256), q(tilt), q(arm1), q(arm2), q(shade)))
    return out


# ---------------------------------------------------------------- native
CODE, EDGE = 0x8000, 0xB140
TAB = 0x1000                   # per radius: r sin, lo page then hi page
ROWT = S.ROWT                  # per row: buffer page, walk entry lo, hi (the shared edge walker reads it here)
FTAB = 0x3000                  # poses: x lo, x hi, y lo, y hi, tilt, arm1, arm2, shade
BUF = S.BUF
RECIP = 0x3A00                 # reciprocal and quarter-square pages for the edge slopes
VREC = 0x4A00                  # rig points: x lo, x hi, y lo, y hi


def build_code(rigs, nf, start=0, loop=True):
    """Per frame: read each rig's pose, compute its points, walk its polygons' edges, then fill and stream.
    bank1 $6A/$6B pose pointer, $69 frames left."""
    a = Asm(CODE)
    radii = sorted({r for rig in rigs for r in rig.radii})
    page = lambda t, hi: (TAB >> 8) + 2*radii.index(t) + hi
    def tob0(d0, s1): a.movrr0(d0, s1); a.movrr0(d0 + 1, s1 + 1)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    for k in range(8): a.ld(0x70 + k, 0)
    for b in range(8):                                        # clear the edge-flag buffer
        a.ldw(2, (BUF + b)*256); a.ld(0x47, 12)
        a.label(f"clr{b}"); a.stm(0x70, 0x77, ireg=2); a.sb(0x47, 1); a.jmp(f"clr{b}", cc="NZ")
    p0 = FTAB + 8*len(rigs)*start
    a.ld(0x6A, p0 & 0xFF); a.ld(0x6B, p0 >> 8); a.ld(0x69, nf - start)
    a.label("A")
    a.ld0(0x38, 0); a.ld0(0x02, 0)                            # I0 lo for lookups; slope cache empty
    base = 0
    for rig in rigs:
        a.movrr0(0x39, 0x6A); a.movrr0(0x1E, 0x6B); a.movrr(0x79, 0x1E)
        a.ldm(0x20, 0x27, ireg=1, bank1=False)                # pose
        a.movrr(0x6A, 0x39); a.movrr0(0x1E, 0x79); a.movrr(0x6B, 0x1E)
        adr = VREC + 4*base - 1
        a.ld0(0x3A, adr & 0xFF); a.ld(0x7A, adr >> 8)
        for k in range(4): a.movrr(0x58 + k, 0x20 + k)
        a.stm(0x58, 0x5B, ireg=2)
        for parent, bone, r, al in rig.pts[1:]:
            a.ldw(1, VREC + 4*(base + parent)); a.ldm(0x58, 0x5B, ireg=1, bank1=True)
            for off, op, acc in ((64, a.addm, 0x58), (0, a.subm, 0x5A)):
                a.ld(0x40, (al + off) & 255); a.addrr(0x40, 0x24 + bone); a.movrr0(0x14, 0x40)
                a.ld(0x78, page(r, 0)); a.ld_ro(0x42, 0x14); a.ld(0x78, page(r, 1)); a.ld_ro(0x43, 0x14)
                tob0(0x10 + (acc & 7), 0x42); op(acc, 0x10 + (acc & 7))
            a.stm(0x58, 0x5B, ireg=2)
        a.label(f"pts{len(a.labels)}") if base else a.label("Pt")
        for poly in rig.polys:
            for k in range(len(poly)):
                va, vb = base + poly[k], base + poly[(k + 1) % len(poly)]
                a.ldw(1, VREC + 4*va); a.ldm(0x18, 0x1B, ireg=1, bank1=False)
                a.ldw(1, VREC + 4*vb); a.ldm(0x1C, 0x1F, ireg=1, bank1=False)
                a.cal(EDGE)
        base += len(rig.pts)
    a.label("Ed")
    for half in (0, 1):                                       # fill, stream, clear behind
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        for b in range(4*half, 4*half + 4):
            a.ldw(0, (BUF + b)*256 + 1); a.ldw(2, (BUF + b)*256); a.ld0(0x30, 0); a.ld(0x47, 12)
            a.label(f"f{b}")
            a.ldm(0x48, 0x4F, ireg=0); a.xorrr(0x48, 0x30)
            for k in range(7): a.movrr0(0x31, 0x48 + k); a.xorrr(0x49 + k, 0x31)
            a.movrr0(0x30, 0x4F)
            a.stlem(0x48, 0x4F, DAT); a.stm(0x70, 0x77, ireg=2)
            a.sb(0x47, 1); a.jmp(f"f{b}", cc="NZ")
    a.label("B")
    if not loop: a.jmp("B")
    a.sb(0x69, 1); a.jmp("A", cc="NZ")
    a.ld(0x6A, FTAB & 0xFF); a.ld(0x6B, FTAB >> 8); a.ld(0x69, nf)
    a.jmp("A")
    e = Asm(EDGE); S.emit_edge(e, recip=RECIP)
    return a, e, radii


def build(rigs, seqs, start=0, loop=True, name="rom-lamps"):
    nf = len(seqs[0])
    a, e, radii = build_code(rigs, nf, start, loop)
    code, ecode = a.assemble(), e.assemble()
    assert CODE + len(code) <= 0x9FD0 and EDGE + len(ecode) <= 0xC000, (len(code), len(ecode))
    tabs = b"".join(bytes(v & 0xFF for v in table(r)) + bytes(v >> 8 for v in table(r)) for r in radii)
    assert TAB + len(tabs) <= FTAB
    rowt = bytes(BUF + (r >> 3) for r in range(256)) + \
        bytes(e.labels[f"R{r & 7}"] & 0xFF for r in range(256)) + bytes(e.labels[f"R{r & 7}"] >> 8 for r in range(256))
    poses = b"".join(bytes([x & 0xFF, x >> 8, y & 0xFF, y >> 8, *ang]) for f in zip(*seqs) for (x, y, *ang) in f)
    assert FTAB + len(poses) <= 0x3900
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for o in range(0x8000):
        if not any(k0 <= o < k1 for k0, k1 in extrom.KEEP): rom1[o] = 0xFF
    extrom.place(rom1, [(CODE, code), (EDGE, ecode), (TAB, tabs), (ROWT, rowt), (FTAB, poses), (RECIP, S.recip_tables())])
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst, a.labels, len(code) + len(ecode)


def record_gif(rigs, seqs, path, seconds=12, ms=90):
    """Run the loop in fxbench and keep, in order, the shots that show a whole model frame."""
    from PIL import Image
    dst, labels, _ = build(rigs, seqs, name="rom-lamps-gif")
    rec = os.path.join(ROOT, "out", "lamps-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    sc = os.path.join(ROOT, "out", "lamps-rec.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nscale 3\nwait 300\nrecord {rec} 10\nwait {seconds*1000}\nrecord off\n")
    subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True,
                   env=dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}"))
    want = {bytes(v for row in frame(rigs, [sq[k] for sq in seqs]) for v in row): k for k in range(len(seqs[0]))}
    out, last = [], None
    for f in sorted(os.listdir(rec)):
        im = Image.open(os.path.join(rec, f)).convert("L")
        b = bytes(1 if im.getpixel((3*x + 1, 3*y + 1)) < 128 else 0 for y in range(64) for x in range(96))
        k = want.get(b)
        if k is not None and k != last: out.append(im.convert("P")); last = k
    out[0].save(path, save_all=True, append_images=out[1:], duration=ms, loop=0)
    return len(out)


if __name__ == "__main__":
    if "gif" in sys.argv[1:]:
        print(record_gif([Rig()], [sequence()], os.path.join(ROOT, "media", "lamp-hop.gif")), "frames"); sys.exit()
    sys.path.insert(0, os.path.join(ROOT, "examples", "teapot"))
    import teaplay as TP
    rigs, seqs = [Rig()], [sequence()]
    ok = True
    for k in (0, 5, 9, 14, 30, 61, 88):
        dst, labels, ncode = build(rigs, seqs, k, loop=False)
        cyc, img = TP.shoot(dst, labels)
        want = frame(rigs, [sq[k] for sq in seqs])
        diff = sum(int(img[y, x]) != want[y][x] for y in range(64) for x in range(96))
        ok &= diff == 0
        print(f"frame {k:3d}: {cyc:,} cycles ({910000/cyc:.1f} fps), pixels unlike the model: {diff}")
    print(f"code {ncode} B; all exact: {ok}")
