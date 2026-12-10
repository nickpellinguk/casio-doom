#!/usr/bin/env python3
"""The twisting trench, drawn live on the calculator.

Per frame the ROM streams one 2D transform per ring: a roll angle a and the ring's bend offset
(ox, oy), camera-relative. The calculator does the rest:

  1. rings: cos and sin of a from a table; six quarter-square multiplies by the depth slot's
     scales (half-width, height above the eye, depth below it) and two for the offset; then
     the four corners of the U, as 16-bit screen points, into RAM;
  2. panels: for every filled panel (walls and floor alternate, on opposite beats), its four
     edges go through the space engine's clipped edge walker (examples/space, `sw`) as
     boundaries: one toggle per row into the edge-flag frame buffer;
  3. fill: the running xor along each row as the frame goes to the LCD (flight.py's `lcdf`).

Integer arithmetic throughout, mirrored by `reference()`, so frames are checked pixel for pixel.

    python3 player.py        build out/rom-trench, check frames, time them
    python3 player.py gif    ... and record trench.gif on the emulator
"""
import math, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SPACE = os.path.join(HERE, os.pardir, "space")
sys.path[:0] = [HERE, SPACE, os.path.join(HERE, os.pardir, os.pardir, "tools")]
_argv = sys.argv; sys.argv = sys.argv[:1]               # flight.py reads its mode from argv: the ship's
import flight as FL
sys.argv = _argv
import solid as SD
import numpy as np
import extrom as XR
from asm import Asm, CMD, DAT
import trench as T

ROOT = FL.ROOT
CODE = 0x8800
NRING = 15                       # the closing ring at the camera, then 14
Z0 = 0.35                        # the closing ring's depth
NFR = 192                        # frames in the loop
PT, EPV = 0x5000, 0x5100         # RAM: ring corners (16 bytes a ring); the edge pointer and count
SIDE = 1                         # which side of each panel edge (as listed) its inside is
CORN = [(-1, 1), (-1, -1), (1, -1), (1, 1)]   # the U's corners: (x sign, top / bottom)


# ---------------------------------------------------------------- the stream and the tables

def zs(ph):
    return [Z0] + [T.DZ*(i + 1) - ph*T.SPEED for i in range(NRING - 1)]


def slot_tables():
    """Per depth slot (ph*16 + ring): scales so that px = (K * 64cos) >> 5, and KO: px = (KO * o16) >> 4."""
    KW, KT, KD, KO = (bytearray(64) for _ in range(4))
    TOP, BOT = T.U[1][1], -T.U[2][1]
    for ph in range(4):
        for i, z in enumerate(zs(ph)):
            KW[ph*16 + i] = round(T.FOCAL*T.TW/(2*z)); KT[ph*16 + i] = round(T.FOCAL*TOP/(2*z))
            KD[ph*16 + i] = round(T.FOCAL*BOT/(2*z)); KO[ph*16 + i] = round(T.FOCAL/z)
    for k in (KW, KT, KD, KO): assert max(k) <= 127        # the multiply's operands are signed bytes
    return bytes(KW), bytes(KT), bytes(KD), bytes(KO)


TRIG = bytes(round(64*math.sin(2*math.pi*t/256)) & 0xFF for t in range(256 + 64))


def sb(v): return v - 256 if v >= 128 else v


def frame_data(n):
    """(ph, parity of segment 0, [(a, ox, oy)] per ring) for frame n, from the trench's path."""
    s0 = n*T.SPEED
    ph = n % 4
    rings = []
    x0, y0, r0 = T.path(s0); h = 0.05
    x1, y1, _ = T.path(s0 + h); dx0, dy0 = (x1 - x0)/h, (y1 - y0)/h
    ar = -r0*0.8
    for z in zs(ph):
        xs, ys, rs = T.path(s0 + z)
        ox, oy = xs - x0 - dx0*z, ys - y0 - dy0*z
        ox, oy = ox*math.cos(ar) - oy*math.sin(ar), ox*math.sin(ar) + oy*math.cos(ar)
        a = round((rs - r0*0.8)/(2*math.pi)*256) & 0xFF
        rings.append((a, max(-120, min(120, round(ox*16))), max(-120, min(120, round(oy*16)))))
    par = (n//4 - 1) & 1
    return ph, par, rings


def stream():
    """Per frame: ph*16, parity, then (a, ox, oy) per ring."""
    out = []
    for n in range(NFR):
        ph, par, rings = frame_data(n)
        out.append(bytes([ph*16, par]) + b"".join(bytes([a, ox & 0xFF, oy & 0xFF]) for a, ox, oy in rings))
    return out


def edge_lists():
    """For each parity of segment 0: (offset of A, offset of B) in PT for every filled panel's edges."""
    out = []
    for p0 in (0, 1):
        el = []
        for i in range(NRING - 1):
            par = (p0 + i) & 1
            for j in ((1,) if par else (0, 2)):            # floor (corners 1-2) or the walls (0-1, 2-3)
                A0, A1, B1, B0 = 16*i + 4*j, 16*i + 4*(j + 1), 16*(i + 1) + 4*(j + 1), 16*(i + 1) + 4*j
                q = [A0, A1, B1, B0]
                el += [(q[e], q[(e + 1) % 4]) for e in range(4)]
        out.append(el)
    return out


# ---------------------------------------------------------------- the reference (the native arithmetic)

def corners(n):
    ph, par, rings = frame_data(n)
    KW, KT, KD, KO = slot_tables()
    pts = []
    for i, (a, ox, oy) in enumerate(rings):
        s, c = sb(TRIG[a]), sb(TRIG[a + 64]); k = ph*16 + i
        Ax, Ay, Tc, Ts, Dc, Ds = ((K[k]*v) >> 5 for K, v in ((KW, c), (KW, s), (KT, c), (KT, s), (KD, c), (KD, s)))
        bx, by = 48 + ((KO[k]*sb(ox & 0xFF)) >> 4), 30 - ((KO[k]*sb(oy & 0xFF)) >> 4)
        pts.append([(bx - Ax - Ts, by + Ay - Tc), (bx - Ax + Ds, by + Ay + Dc),
                    (bx + Ax + Ds, by - Ay + Dc), (bx + Ax - Ts, by - Ay - Tc)])
    return par, pts


def reference(n):
    par, pts = corners(n)
    flat = [p for r in pts for p in r]
    buf = SD.Buf()
    for oa, ob in edge_lists()[par]:
        A, B = flat[oa//4], flat[ob//4]
        if SIDE ^ (B[1] > A[1]):                            # radj: the face's right-hand edge, a column on
            A, B = (A[0] + 1, A[1]), (B[0] + 1, B[1])
        SD.boundary(buf, A, B)
    return buf.image() ^ 1


# ---------------------------------------------------------------- native

def emit(a, nfr, stop_after=None, delays=None):
    KWA, KTA, KDA, KOA, TRIGA, ELA, DLYA = ADDR["KW"], ADDR["KT"], ADDR["KD"], ADDR["KO"], ADDR["TRIG"], ADDR["EL"], ADDR["DLY"]
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ldm_fill(0x70, 0x77, 0)                                   # clear the frame buffer
    a.ldw(2, FL.FB + 7); a.ld(0x46, 8)
    a.label("t_clb"); a.ld0(0x3A, 7); a.ld(0x47, 12)
    a.label("t_clr"); a.stm(0x70, 0x73, ireg=2); a.stm(0x74, 0x77, ireg=2)
    a.sb(0x47, 1); a.jmp("t_clr", cc="NZ")
    a.sb(0x7A, -1 & 0xFF); a.sb(0x46, 1); a.jmp("t_clb", cc="NZ")
    a.ldw(2, EPV + 6); a.st_imm(2, 0, "w"); a.ldw(2, EPV + 7); a.st_imm(2, 0, "w")                     # frame number
    if stop_after is not None: a.ldw(2, EPV + 8); a.st_imm(2, stop_after & 0xFF, "w"); a.ldw(2, EPV + 9); a.st_imm(2, stop_after >> 8, "w")
    a.label("A")
    # rings: I0 = the stream
    a.ldw(1, EPV + 6); a.ldm(0x44, 0x44, ireg=1); a.movrr0(0x10, 0x44)
    a.ldw(1, ADDR["FTL"]); a.ld_ro(0x44, 0x10, ireg=1); a.ldw(1, ADDR["FTH"]); a.ld_ro(0x45, 0x10, ireg=1)
    a.movrr0(0x38, 0x44); a.movrr0(0x1E, 0x45); a.movrr(0x78, 0x1E)
    a.ldm(0x44, 0x45, ireg=0)                                   # ph*16, parity
    a.movrr0(0x30, 0x44); a.movrr0(0x32, 0x45)                  # bank 0: $30 slot, $32 parity
    a.ldw(2, PT - 1); a.ld0(0x31, NRING)
    a.label("t_ring")
    a.ldm(0x40, 0x42, ireg=0)                                   # a, ox, oy
    a.movrr0(0x14, 0x40)
    a.ldw(1, TRIGA); a.ld_ro(0x43, 0x14, ireg=1)                # sin
    a.ldw(1, TRIGA + 64); a.ld_ro(0x44, 0x14, ireg=1)           # cos
    for r, base in ((0x45, KWA), (0x46, KTA), (0x47, KDA), (0x48, KOA)):
        a.ldw(1, base); a.ld_ro(r, 0x30, ireg=1)
    # bank 0, grouped by what they add to: x terms = 0 mod 8 (dst $60), y terms = 2 mod 8 (dst $62)
    AX, AY, TC, TS, DC, DS, BX, BY = 0x00, 0x02, 0x0A, 0x08, 0x22, 0x20, 0x28, 0x2A
    for dst, ra, rb, sh in ((AX, 0x45, 0x44, 5), (AY, 0x45, 0x43, 5), (TC, 0x46, 0x44, 5), (TS, 0x46, 0x43, 5),
                            (DC, 0x47, 0x44, 5), (DS, 0x47, 0x43, 5), (BX, 0x48, 0x41, 4), (BY, 0x48, 0x42, 4)):
        FL.emit_mulr(a, ra, rb)
        for _ in range(sh):                                    # MP >>= sh, arithmetic
            a.movrr0(0x13, FL.MP + 1); a.movrr(0x58, 0x13); a.rou(0x58); a.rod(FL.MP + 1); a.rod(FL.MP)
        a.movrr0(dst, FL.MP); a.movrr0(dst + 1, FL.MP + 1)
    # bx = 48 + ox', by = 30 - oy'
    a.ld(0x60, 48); a.ld(0x61, 0); a.addm(0x60, BX, 2); a.movrr0(BX, 0x60); a.movrr0(BX + 1, 0x61)
    a.ld(0x62, 30); a.ld(0x63, 0); a.subm(0x62, BY, 2); a.movrr0(BY, 0x62); a.movrr0(BY + 1, 0x63)
    for (sx, tb) in CORN:                                       # x = bx +- Ax (- Ts | + Ds), y = by -+ Ay (- Tc | + Dc)
        for k, r in enumerate((BX, BX + 1, BY, BY + 1)): a.movrr(0x60 + k, r)
        (a.addm if sx > 0 else a.subm)(0x60, AX, 2)
        (a.subm if tb > 0 else a.addm)(0x60, TS if tb > 0 else DS, 2)
        (a.subm if sx > 0 else a.addm)(0x62, AY, 2)
        (a.subm if tb > 0 else a.addm)(0x62, TC if tb > 0 else DC, 2)
        a.stm(0x60, 0x63, ireg=2)
    a.ad(0x30, 1); a.movrr(0x57, 0x31); a.sb(0x57, 1); a.movrr0(0x31, 0x57); a.jmp("t_ring", cc="NZ")
    # the edge list for this parity
    n0, n1 = len(EL[0]), len(EL[1])
    a.movrr(0x57, 0x32); a.an(0x57, 1); a.jmp("t_ep1", cc="NZ")
    a.ld(0x44, ELA & 0xFF); a.ld(0x45, ELA >> 8); a.ld(0x46, n0); a.jmp("t_ep2")
    a.label("t_ep1"); e1 = ELA + 2*n0; a.ld(0x44, e1 & 0xFF); a.ld(0x45, e1 >> 8); a.ld(0x46, n1)
    a.label("t_ep2"); a.ldw(2, EPV - 1); a.stm(0x44, 0x46, ireg=2)
    a.label("t_edge")
    a.ldw(1, EPV); a.ldm(0x44, 0x45, ireg=1)
    a.movrr0(0x39, 0x44); a.movrr0(0x1E, 0x45); a.movrr(0x79, 0x1E)
    a.ldm(0x46, 0x47, ireg=1)                                   # offsets of A, B
    a.movrr(0x44, 0x39); a.movrr0(0x1E, 0x79); a.movrr(0x45, 0x1E); a.ldw(2, EPV - 1); a.stm(0x44, 0x45, ireg=2)
    a.movrr0(0x39, 0x46); a.ld(0x79, PT >> 8); a.ldm(0x18, 0x1B, ireg=1, bank1=False)
    a.movrr0(0x39, 0x47); a.ld(0x79, PT >> 8); a.ldm(0x1C, 0x1F, ireg=1, bank1=False)
    a.label("t_pre"); a.ld(0x59, SIDE); a.cal("radj"); a.ld(FL.MODE_, 0); a.label("t_sw"); a.cal("sw"); a.label("t_aft")
    a.ldw(1, EPV + 2); a.ldm(0x46, 0x46, ireg=1); a.sb(0x46, 1); a.ldw(2, EPV + 1); a.stm(0x46, 0x46, ireg=2)
    a.an(0x46, 0xFF); a.jmp("t_edge", cc="NZ")
    # fill and show (flight's lcdf): the running xor along each row, clearing as it goes
    a.ldm_fill(0x70, 0x77, 0)
    a.ldw(0, FL.FB + 8); a.ldw(2, FL.FB + 7)
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        a.ld(0x46, 4)
        a.label(f"t_lfx{half}"); a.ld0(0x38, 8); a.ld0(0x3A, 7); a.ld(0x47, 12); a.ld0(0x30, 0xFF)      # seeded with $FF: space is black
        a.label(f"t_lfy{half}")
        a.ldm(0x48, 0x4F, ireg=0); a.xorrr(0x48, 0x30)
        for k in range(7): a.movrr0(0x31, 0x48 + k); a.xorrr(0x49 + k, 0x31)
        a.movrr0(0x30, 0x4F); a.swpm(0x48, 0x08, 8)
        a.stlem(0x48, 0x4F, DAT); a.stm(0x70, 0x77, ireg=2)
        a.sb(0x47, 1); a.jmp(f"t_lfy{half}", cc="NZ")
        a.sb(0x78, -1 & 0xFF); a.sb(0x7A, -1 & 0xFF); a.sb(0x46, 1); a.jmp(f"t_lfx{half}", cc="NZ")
    a.label("B")
    if stop_after is not None:
        a.ldw(1, EPV + 8); a.ldm(0x44, 0x45, ireg=1)
        a.sb(0x44, 1); a.jmp("t_go", cc="C", neg=True); a.sb(0x45, 1); a.jmp("t_halt", cc="C")
        a.label("t_go"); a.ldw(2, EPV + 7); a.stm(0x44, 0x45, ireg=2)
    a.ldw(1, EPV + 6); a.ldm(0x44, 0x44, ireg=1); a.movrr0(0x10, 0x44)
    if delays is not None:
        a.ldw(1, DLYA); a.ld_ro(0x50, 0x10, ireg=1); a.an(0x50, 0xFF); a.jmp("t_nod", cc="NZ", neg=True)
        a.label("t_dl"); a.ld(0x51, 16); a.label("t_di"); a.sb(0x51, 1); a.jmp("t_di", cc="NZ")
        a.sb(0x50, 1); a.jmp("t_dl", cc="NZ")
        a.label("t_nod")
    a.ad(0x10, 1); a.movrr(0x44, 0x10); a.movrr(0x57, 0x10); a.sb(0x57, nfr); a.jmp("t_nw", cc="NZ")
    a.ld(0x44, 0)
    a.label("t_nw"); a.ldw(2, EPV + 5); a.stm(0x44, 0x44, ireg=2)
    a.jmp("A")
    a.label("t_halt"); a.jmp("t_halt")


EL = edge_lists()
ADDR = {}


def flight_blobs():
    """The space engine's routines and tables (its edge walker, divisions, multiply, row tables)."""
    sb_ = FL.subs(); sub = sb_.assemble(); clipc = sb_.clip.assemble(); solc = [b.assemble() for b in sb_.sol]
    rows = bytes((FL.FB >> 8) + (y >> 3) for y in range(64)) + bytes(y & 7 for y in range(64)) + bytes(8*(y & 7) for y in range(64))
    la = FL.line_code(); lcode = la.assemble()
    blobs = [(FL.MISC, FL.ship.misc().assemble())] + FL.mat.pages() + [(FL.SUBS, sub), (FL.CLIPC, clipc), (FL.ROWHI, rows),
             (FL.LINE, lcode), (FL.LTABS, FL.L.tables()), (FL.LENTS, FL.L.entries(la.labels))] + FL.tables() + \
            list(zip(FL.SOLC, solc)) + FL.solid_tables()
    return blobs, sb_.labels


def free_ranges(blobs, lo, hi):
    used = sorted((c, c + len(b)) for c, b in blobs)
    out, p = [], lo
    for u0, u1 in used:
        if u1 <= p or u0 >= hi: continue
        if u0 > p: out.append([p, u0])
        p = max(p, u1)
    if p < hi: out.append([p, hi])
    return out


def build(stop_after=None, name="rom-trench", delays=None):
    blobs, labs = flight_blobs()
    KW, KT, KD, KO = slot_tables()
    st = stream()
    el = bytes(x for lst in EL for e in lst for x in e)
    if delays is None: delays = pace()
    datas = dict(KW=KW, KT=KT, KD=KD, KO=KO, TRIG=TRIG, EL=el, DLY=bytes(delays), FTL=bytes(NFR), FTH=bytes(NFR))
    datas.update({f"S{n}": s for n, s in enumerate(st)})
    # code first (its size), then the data into free ROM
    for k in datas: ADDR.setdefault(k, 0)
    for _ in range(2):
        a = Asm(CODE); a.labels.update({k: v for k, v in labs.items() if k not in ("A", "B")})
        emit(a, NFR, stop_after, delays); code = a.assemble()
        keep = [(k0 + 0x4000, b"\0"*(k1 - k0)) for k0, k1 in XR.KEEP]
        free = free_ranges(blobs + keep + [(CODE, code)], CODE, 0xC000) + free_ranges(blobs, 0x0000, 0x3000)
        free += free_ranges(blobs, 0x3000, 0x3900)
        for k in sorted(datas, key=lambda k: -len(datas[k])):
            r = next(r for r in free if r[1] - r[0] >= len(datas[k]))
            ADDR[k] = r[0]; r[0] += len(datas[k])
        datas["FTL"] = bytes(ADDR[f"S{n}"] & 0xFF for n in range(NFR)); datas["FTH"] = bytes(ADDR[f"S{n}"] >> 8 for n in range(NFR))
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    XR.wipe(rom1)
    XR.place(rom1, blobs + [(CODE, code)] + [(ADDR[k], v) for k, v in datas.items()])
    rom1[FL.HOOK:FL.HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, len(code)


def bench(dst, labels, script, mark=False):
    sc = os.path.join(ROOT, "out", "trench.txt"); open(sc, "w").write(script)
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}")
    if mark: env["BENCH_M"] = f"{labels['A']:04X}"
    return subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True, env=env).stderr


FPS = 2.75                        # steady: the slowest frame fits


def marks(delays):
    labels, dst, _ = build(name="rom-trench-test", delays=delays)
    out = bench(dst, labels, f"wait 2500\npress AC\nwait {NFR*400 + 500}\n", mark=True)
    m = [int(l.split()[1]) for l in out.splitlines() if l.startswith("MARK")]
    return [b - a for a, b in zip(m, m[1:])][:NFR]


def pace():
    p = os.path.join(HERE, "delays.bin")
    if os.path.exists(p) and len(open(p, "rb").read()) == NFR: return list(open(p, "rb").read())
    d0 = marks([0]*NFR); d1 = marks([100]*NFR)
    step = (sum(d1) - sum(d0))/(100*NFR)
    Tgt = 910000/FPS
    print("unpaced cycles", min(d0), max(d0), "target", round(Tgt))
    dl = [max(0, min(255, round((Tgt - c)/step))) for c in d0]
    open(p, "wb").write(bytes(dl))
    return dl


def run(n):
    labels, dst, cs = build(stop_after=n, name="rom-trench-test")
    shot = os.path.join(ROOT, "out", "trench.pgm")
    out = bench(dst, labels, f"wait 2500\npress AC\nwait 200\nwait {1500 + n*400}\nscale 1\nshot {shot}\n")
    import drawkernel as D
    return D.read_pgm(shot), cs


def record_gif(path=os.path.join(HERE, "trench.gif"), ms=100):
    from PIL import Image
    labels, dst, _ = build()
    rec = os.path.join(ROOT, "out", "trench-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    bench(dst, labels, f"wait 2500\npress AC\nscale 3\nwait 200\nrecord {rec} 20\nwait {round(NFR*2*1000/FPS)}\nrecord off\n")
    fr = [Image.open(os.path.join(rec, f)).convert("L") for f in sorted(os.listdir(rec))]
    w0 = reference(0).astype(bool)
    k = next(i for i, f in enumerate(fr) if ((np.asarray(f)[1::3, 1::3] < 128) == w0).all())
    fr = fr[k::ms // 20][:round(NFR*1000/FPS/ms)]
    fr[0].save(path, save_all=True, append_images=fr[1:], duration=ms, loop=0)
    return len(fr)


if __name__ == "__main__":
    ok = True
    for n in (0, 1, 5, 17, 40, 77, 100, 150, 191):
        got, cs = run(n)
        want = reference(n % NFR)
        diff = int((np.array(got) != want).sum()); ok &= diff == 0
        print(f"frame {n:3d}: pixel diffs {diff}")
    print(f"code {cs} bytes; all exact: {ok}")
    build()
    if "gif" in sys.argv[1:]: print("gif frames:", record_gif())
