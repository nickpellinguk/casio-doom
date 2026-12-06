#!/usr/bin/env python3
"""The skull, natively: one 1-bit plane (lit = 1) rolled by the exact three-shear rotation every frame
and drawn straight to the LCD (white skull on black), matching skull.py's model pixel for pixel.

Stored: the skull seen from K.NDIR directions spread over the hemisphere x >= 0 (the other half are mirror
images), lit from the camera, and a quarter-turned copy of each; each band trimmed to its lit columns and
unpacked into layout L when the image changes: band b, column x at 12 + 68 b + x, 12 zero bytes between bands
(the x-shears read up to 11 columns either side). Any orientation is the nearest stored direction (frame_view),
rolled by A (256 a turn): a stored image, a residual angle u (|u| <= 32) and a flip at draw time (H: columns
reversed, also the mirror; V: rows reversed); spec() is that recipe in numpy.

Per frame (one pass each):
  x-shear 1   S -> X1. Per band, its rows' distinct offsets o_1 > o_2 > ... (n <= 4): 8 columns
              of each offset (LDM; LDM_RO for the 3rd and 4th), blended with row masks
              acc ^= (acc ^ t_k) & M_k (M_k = the rows of terms k..n: a prefix or suffix of the band).
  y-shear     X1 -> Y, a column at a time: gather its 7 band bytes (LD_IO around band 3), shift the
              56-bit column down s mod 8 bits (DIUM / ROUM), scatter to bands +s div 8 (ST_IO).
              Columns come in runs of equal s; each (s div 8, s mod 8) has its own loop.
  x-shear 2   Y -> LCD: as x-shear 1, but each 8-column result goes through a 256-byte table
              (linear rows -> LCD bit order, inverted: lit = white; the V table also reverses the
              rows) straight to the display at columns 20..75 (H: chunks and bytes reversed).
"""
import math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "doom")); sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import model as MO, skull as K
import native as N, ngame as G, zfix as Z
from asm import Asm, CMD, DAT

NA = 256                                   # roll steps a turn
UMAX = NA // 8                             # residual |u| <= 32 (45 degrees)
S = MO.S                                   # 56
STRIDE, GAP = 68, 12
IMG = GAP + STRIDE * 7                     # 488 bytes an image
X1, YB, SB = 0x5000, 0x5200, 0x5400        # RAM work images (layout L); SB: the unpacked source
SX = 20                                    # screen column of the image's left edge
NREC = 10                                  # bytes of a band record


# ------------------------------------------------------------------ the recipe (numpy)
def lit(v): return (v[1] & (1 - v[0])).astype(np.uint8)


def plan(j, A, mir=0):
    """Stored direction j rolled by A (NA a turn), then mirrored if mir -> (j, quarter copy o, residual u, (H, V))."""
    A %= NA; q = ((A + NA // 8) // (NA // 4)) % 4; u = -((A + NA // 8) % (NA // 4) - NA // 8)
    F = (1, 1) if q >= 2 else (0, 0)
    return j, q % 2, u, (F[0] ^ mir, F[1])


def offsets(u):
    t = 2 * math.pi * u / NA
    return MO.offsets_x(t), MO.offsets_y(t)


def spec(stored, j, o, u, F):
    ox, oy = offsets(u)
    R = MO.shear_x(MO.shear_y(MO.shear_x(stored[j, o], ox, 0), oy, 0), ox, 0)
    if F[0]: R = R[:, ::-1]
    if F[1]: R = R[::-1]
    return R


_ST = {}
def stored_planes():
    if _ST: return _ST
    st = {j: K.render_dir(v) for j, v in enumerate(K.directions())}
    out = {}
    for j in st:
        p = lit(st[j]); out[j, 0] = p; out[j, 1] = np.rot90(p, -1).copy()
    _ST.update(out); return out


# ------------------------------------------------------------------ tables
def image_blob(p, adr):
    """Stored trimmed: per band [dst - 1 lo hi, last source byte lo hi] then its columns from the first lit one
    to the last (an empty band: one zero byte), unpacked into SB by BUP."""
    out = bytearray()
    for b in range(7):
        col = [sum(int(p[8 * b + r, x]) << r for r in range(8)) for x in range(S)]
        nz = [x for x in range(S) if col[x]] or [0]
        lo, hi = nz[0], nz[-1]
        dst = SB + GAP + STRIDE * b + lo - 1; end = adr + len(out) + 4 + (hi - lo)
        out += bytes([dst & 0xFF, dst >> 8, end & 0xFF, end >> 8]) + bytes(col[lo:hi + 1])
    return bytes(out)


def image_bytes(p):
    out = bytearray(IMG)
    for b in range(7):
        for x in range(S):
            out[GAP + STRIDE * b + x] = sum(int(p[8 * b + r, x]) << r for r in range(8))
    return bytes(out)


MASKS = [sum(1 << r for r in range(a, 8)) for a in range(1, 8)] + [sum(1 << r for r in range(0, b + 1)) for b in range(7)]


def band_terms(ox, b):
    """Band b's terms, offset descending: [(o, mask of the rows of this term and the later ones)]."""
    rows = list(range(8 * b, 8 * b + 8))
    offs = sorted(set(ox[y] for y in rows), reverse=True)
    out = []
    for k, o in enumerate(offs):
        m = sum(1 << (y - 8 * b) for y in rows if ox[y] in offs[k:])
        out.append((o, m))
    return out


def y_runs(oy):
    runs = []
    for x in range(S):
        s = oy[x]
        if runs and runs[-1][1] == s: runs[-1][0] += 1
        else: runs.append([1, s])
    return runs


def angle_record(u, mt, var):
    """7 band records [n, d1 lo hi, d2 lo hi, O3, O4, M2, M3, M4]; the y runs: the first [count, loop lo, hi, up],
    then only counts (each run shifts one more, or one less), 0."""
    ox, oy = offsets(u)
    rec = bytearray()
    for b in range(7):
        T = band_terms(ox, b); n = len(T); assert n <= 4, (u, b, n)
        o = [t[0] for t in T] + [T[-1][0]] * (4 - n)
        d1, d2 = GAP + STRIDE * b - o[0], GAP + STRIDE * b - o[1]
        ms = [mt + 8 * MASKS.index(T[k][1]) if k < n else mt for k in (1, 2, 3)]
        rec += bytes([n, d1 & 0xFF, d1 >> 8, d2 & 0xFF, d2 >> 8, o[0] - o[2], o[0] - o[3]] + [m & 0xFF for m in ms])
    runs = y_runs(oy); s0 = runs[0][1]; up = len(runs) < 2 or runs[1][1] > s0
    assert all(b[1] - a_[1] == (1 if up else -1) for a_, b in zip(runs, runs[1:]))
    adr = var[s0 // 8, s0 % 8]
    rec += bytes([runs[0][0], adr & 0xFF, adr >> 8, 1 if up else 0] + [c for c, _ in runs[1:]])
    return bytes(rec + b"\0")


def lcd_tables():
    rev = lambda v: int(f"{v:08b}"[::-1], 2)
    return bytes(~Z.lcd_bits(v) & 0xFF for v in range(256)), bytes(~Z.lcd_bits(rev(v)) & 0xFF for v in range(256))


def frame_view(Q):
    """Skull orientation Q (skull -> world; the camera looks down -z, +y up) -> (j, A, mir): the nearest stored
    direction (of the mirrored scene when the view is from x < 0) and the roll that brings its image upright."""
    v, w = Q.T @ np.array([0, 0, 1.0]), Q.T @ np.array([0, 1.0, 0])
    mir = int(v[0] < 0)
    if mir: v, w = v * [-1, 1, 1], w * [-1, 1, 1]
    D = K.directions(); j = max(range(len(D)), key=lambda i: D[i].dot(v))
    right, up, _ = K.camera(D[j])
    rho = math.atan2(w.dot(right), w.dot(up))
    return j, round(rho * NA / (2 * math.pi)) % NA, mir


def rot(axis, a):
    c, s_ = math.cos(a), math.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]]), "y": np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]]),
            "z": np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])}[axis]


def demo_frames(n=192):
    """A tumble: turning about y twice, nodding, rolling. -> [(j, A, mir)] per frame."""
    out = []
    for i in range(n):
        t = i / n
        Q = rot("z", 0.9 * math.sin(2 * math.pi * t + 1)) @ rot("x", 1.1 * math.sin(4 * math.pi * t)) @ rot("y", 4 * math.pi * t)
        out.append(frame_view(Q))
    return out


# ------------------------------------------------------------------ code
ACC, T2, T3, T4 = 0x28, 0x50, 0x58, 0x60
O3, O4, M2, M3, M4 = 0x00, 0x08, 0x10, 0x18, 0x20
REC = 0x68                                 # bank 1 $68..$71: the band record
CNT = 0x72                                 # chunk counter
RP = 0x73                                  # $73/$74: the record pointer
ANG = 0x75                                 # $75/$76: this frame's angle record; $77: flags (H 1, V 2)
FL = 0x77
SPTR = 0x44                                # $44/$45: the script pointer
PREV = 0x43                                # the image now in SB
SRC = 0x31                                 # bank 0 $31/$32 and $33/$34: the source image (+48 for H)


def chunk_loop(a, n, mode):
    """One band's 7 chunks. mode: 'st' (to X1 through IZ), 'lcd', 'lcdH' (IZ = the LCD table)."""
    lp = f"cl_{n}_{mode}"; a.label(lp)
    if n >= 3: a.ldm_ro(T3, O3, 8, ireg=0)
    if n >= 4: a.ldm_ro(T4, O4, 8, ireg=0)
    a.ldm(ACC, ACC + 7, ireg=0, bank1=False)
    if n >= 2: a.ldm(T2, T2 + 7, ireg=1)
    for k, (t, m) in enumerate(((T2, M2), (T3, M3), (T4, M4))):
        if n >= k + 2: a.xrm(t, ACC); a.andm(t, m); a.xrm0(ACC, t)
    if mode == "st":
        a.stm(ACC, ACC + 7, ireg=2, bank1=False)
    else:
        for i in range(8): a.ld_ro((0x4F - i) if mode == "lcdH" else (0x48 + i), ACC + i, ireg=2)
        a.stlem(0x48, 0x4F, DAT)
        if mode == "lcdH":
            a.sbw(0, 16)
            if n >= 2: a.sbw(1, 16)
    a.sb(CNT, 1); a.jmp(lp, cc="NZ")
    a.rtn()


def mov_hi(a, dst1, src1):                 # bank-1 register to bank-1 register (through bank-0 $1D)
    a.movrr0(0x1D, src1); a.movrr(dst1, 0x1D)


IZV = 0x46                                 # $46/$47: the band's IZ (X1 row - 1, or the LCD table)


def band(a, b, mode, mt, iz=None, lcd=None):
    """Band b: its IZ value, the LCD cursor (lcd: (cmd, row)), then the shared setup and chunk loops."""
    a.ld(IZV, iz & 0xFF); a.ld(IZV + 1, iz >> 8)
    if lcd:
        a.ld(0x40, lcd[0]); a.ld(0x41, (2 * SX) & 0xFF); a.ld(0x42, lcd[1]); a.stlem(0x40, 0x42, CMD)
    a.cal("BANDSET"); a.cal("BAND_st" if mode == "st" else "BAND_lcd")


def emit_band_subs(a, mt):
    """BANDSET: band record -> I0, IY (term pointers), O3, O4. BAND_<mode>: masks for n terms, IZ, the chunks."""
    a.label("BANDSET")
    a.movrr0(0x38, RP); a.movrr0(0x1D, RP + 1); a.movrr(0x78, 0x1D)
    a.ldm(REC, REC + 7, ireg=0); a.ldm(REC + 8, REC + 9, ireg=0)
    a.movrr(RP, 0x38); mov_hi(a, RP + 1, 0x78)
    a.addm(REC + 1, SRC, 2); a.addm(REC + 3, SRC + 2, 2)
    a.movrr0(0x38, REC + 1); a.movrr0(0x1D, REC + 2); a.movrr(0x78, 0x1D)
    a.movrr0(0x39, REC + 3); a.movrr0(0x1D, REC + 4); a.movrr(0x79, 0x1D)
    a.movrr0(O3, REC + 5); a.movrr0(O4, REC + 6)
    a.ld(CNT, 7)
    a.rtn()
    for mode in ("st", "lcd"):
        pre = f"BAND_{mode}"; a.label(pre)
        a.movrr0(0x1D, REC); a.movrr(0x57, 0x1D)
        for n in (1, 2, 3):
            a.sb(0x57, 1); a.jmp(f"{pre}_{n}", cc="NZ", neg=True)
        for n in (4, 3, 2, 1):
            a.label(f"{pre}_{n}")
            for k in range(n - 1, 0, -1):                            # masks M(k+1) .. M2
                g = (M2, M3, M4)[k - 1]
                a.movrr0(0x3A, REC + 6 + k); a.ld(0x7A, mt >> 8); a.ldm(g, g + 7, ireg=2, bank1=False)
            a.movrr0(0x3A, IZV); a.movrr0(0x30, IZV + 1); a.movrr(0x7A, 0x30)   # ($1D: M3)
            if mode == "st":
                a.jmp(f"cl_{n}_st")                                  # (its rtn returns from here)
            else:
                a.movrr0(0x30, FL); a.movrr(0x57, 0x30); a.an(0x57, 1); a.jmp(f"cl_{n}_lcdH", cc="NZ")
                a.jmp(f"cl_{n}_lcd")


def ycol(a, q, r):
    """The loop for a run of columns shifted by s = 8q + r. I0: X1 band 3, IZ: Y band 3; count in REC."""
    lp = f"yv_{q}_{r}"; a.label(lp)
    a.ld0(0x0F, 0)
    for b in range(7): a.ld_io(0x08 + b, 0, STRIDE * abs(b - 3), minus=b < 3)
    if r >= 4: a.dium(0x08, 0x0F)
    if r % 4:
        a.clc()
        for _ in range(r % 4): a.roum(0x08, 0x0F)
    for b in range(7): a.st_io(0x08 + b - q, 2, STRIDE * abs(b - 3), minus=b < 3)
    a.adw(0, 1); a.adw(2, 1)
    a.sb(REC, 1); a.jmp(lp, cc="NZ")
    a.ldm(REC, REC, ireg=1); a.an(REC, 0xFF); a.jmp("ydone", cc="NZ", neg=True)   # next run: s one up or down
    up, dn = divmod(8 * q + r + 1, 8), divmod(8 * q + r - 1, 8)
    lab = lambda qr: f"yv_{qr[0]}_{qr[1]}" if qr[0] in QS else "ydone"
    a.bit_i(REC + 3, 1); a.jmp(lab(up), cc="NZ", neg=True); a.jmp(lab(dn))


QS = range(-3, 3)


def emit_frame(a, mt, t0, t1, stop=None):
    """One frame from the script entry at SPTR: x-shear 1, y-shear, x-shear 2 to the LCD."""
    a.label("FRAME")
    a.movrr0(0x38, SPTR); a.movrr0(0x1D, SPTR + 1); a.movrr(0x78, 0x1D)
    a.ldm(0x35, 0x37, ireg=0, bank1=False)                                # image index, angle index, flags
    a.movrr(SPTR, 0x38); mov_hi(a, SPTR + 1, 0x78)
    a.movrr(FL, 0x37); a.movrr(0x57, 0x37); a.xr(0x57, 0xFF); a.jmp("fr_go", cc="NZ")
    a.ld(SPTR, a.labels_script & 0xFF); a.ld(SPTR + 1, a.labels_script >> 8); a.jmp("FRAME")
    a.label("fr_go")
    P, P2 = a.labels_idx, a.labels_idx2                                    # lo +0, hi +128: images, angle records
    for adr, idx, dst in ((P, 0x35, 0x6C), (P + 128, 0x35, 0x6D), (P2, 0x36, ANG), (P2 + 128, 0x36, ANG + 1)):
        a.ldw(0, adr); a.ld_ro(0x57, idx); a.movrr0(0x1D, 0x57); a.movrr(dst, 0x1D)
    a.movrr0(0x1D, PREV); a.movrr(0x57, 0x35); a.xorrr(0x57, 0x1D); a.jmp("fr_same", cc="NZ", neg=True)
    a.movrr(PREV, 0x35)
    a.movrr0(0x38, 0x6C); a.movrr0(0x1D, 0x6D); a.movrr(0x78, 0x1D); a.cal("UNPACK")
    a.label("fr_same")
    for i, v in enumerate((SB & 0xFF, SB >> 8)): a.ld0(SRC + i, v); a.ld0(SRC + 2 + i, v)
    # x-shear 1: S -> X1
    a.movrr0(0x1D, ANG); a.movrr(RP, 0x1D); a.movrr0(0x1D, ANG + 1); a.movrr(RP + 1, 0x1D)
    for b in range(7): band(a, b, "st", mt, iz=X1 + GAP + STRIDE * b - 1)
    if stop == "x1": a.label("B"); a.jmp("B")
    # y-shear: X1 -> Y
    for z in (0x06, 0x07, 0x10, 0x11): a.ld0(z, 0)
    a.ldw(0, X1 + GAP + 3 * STRIDE); a.ldw(2, YB + GAP + 3 * STRIDE)
    a.movrr0(0x39, RP); a.movrr0(0x1D, RP + 1); a.movrr(0x79, 0x1D)
    a.ldm(REC, REC + 3, ireg=1)                                           # first count, its loop, direction
    a.movrr0(0x1E, REC + 1); a.ijmp(0x1E, REC + 2)
    a.label("ydone")
    if stop == "y": a.label("B"); a.jmp("B")
    # x-shear 2: Y -> LCD
    a.movrr0(0x1D, ANG); a.movrr(RP, 0x1D); a.movrr0(0x1D, ANG + 1); a.movrr(RP + 1, 0x1D)
    for i, v in enumerate(((YB) & 0xFF, YB >> 8)): a.ld0(SRC + i, v); a.ld0(SRC + 2 + i, v)
    a.movrr0(0x1D, FL); a.movrr(0x57, 0x1D); a.an(0x57, 1); a.jmp("x2_noh", cc="NZ", neg=True)
    for i, v in enumerate(((YB + 48) & 0xFF, (YB + 48) >> 8)): a.ld0(SRC + i, v); a.ld0(SRC + 2 + i, v)
    a.label("x2_noh")
    a.movrr0(0x1D, FL); a.movrr(0x57, 0x1D); a.an(0x57, 2); a.jmp("x2_v", cc="NZ")
    for b in range(7): band(a, b, "lcd", mt, iz=t0, lcd=(0x82 | (b >> 2) << 4, b & 3))
    a.jmp("fr_end")
    a.label("x2_v")
    for b in range(7): band(a, b, "lcd", mt, iz=t1, lcd=(0x82 | ((6 - b) >> 2) << 4, (6 - b) & 3))
    a.label("fr_end")


def emit_unpack(a):
    """I0: an image blob -> SB (its bands cleared, then each band's stored columns copied in by BUP)."""
    a.label("UNPACK")
    a.ldm_fill(0x48, 0x4F, 0); a.ldw(2, SB + GAP - 1); a.ld(CNT, 7)
    a.label("up_clr")
    for _ in range(7): a.stm(0x48, 0x4F, ireg=2)
    a.adw(2, STRIDE - S); a.sb(CNT, 1); a.jmp("up_clr", cc="NZ")
    for b in range(7):
        a.ldm(0x68, 0x6B, ireg=0)
        a.movrr0(0x3A, 0x68); a.movrr0(0x1D, 0x69); a.movrr(0x7A, 0x1D)
        a.movrr0(0x39, 0x6A); a.movrr0(0x1D, 0x6B); a.movrr(0x79, 0x1D)
        a.sbw(0, 1); a.bup(); a.adw(0, 1)
    a.rtn()


def emit_kernels(a, mt):
    emit_unpack(a); emit_band_subs(a, mt)
    for n in (1, 2, 3, 4):
        for mode in ("st", "lcd", "lcdH"): chunk_loop(a, n, mode)
    for q in QS:
        for r in range(8): ycol(a, q, r)


def emit_init(a):
    a.pst("IE", 0); a.pst("IF", 0x01); a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)   # display on
    for r in range(8): a.ld(0x48 + r, 0xFF)
    for b in range(8):                                                     # all black
        a.ld(0x40, 0x82 | (b >> 2) << 4); a.ld(0x41, 0); a.ld(0x42, b & 3); a.stlem(0x40, 0x42, CMD)
        for _ in range(12): a.stlem(0x48, 0x4F, DAT)
    a.ldm_fill(0x48, 0x4F, 0); a.ldw(2, X1 - 1); a.ld(CNT, 192)             # X1, Y, SB (and between): zero
    a.label("clr"); a.stm(0x48, 0x4F, ireg=2); a.sb(CNT, 1); a.jmp("clr", cc="NZ")
    a.ld(PREV, 0xFF)


def build(frames, name="rom-skull", halt=False, stop=None):
    """frames: [(k, A)]; halt: run the first frame only (A .. B)."""
    st = stored_planes()
    free = G.usable()
    def place(n, page=False): return G.alloc(free, n, page)
    t0 = G.pages(free, 1); t1 = G.pages(free, 1)
    mt = place(8 * len(MASKS), page=True)
    sizes = {key: len(image_blob(st[key], 0)) for key in st}
    imgs = {key: place(sizes[key]) for key in sorted(st)}
    assert len(imgs) <= 128
    script = place(3 * len(frames) + 3)
    idx = G.pages(free, 1); idx2 = G.pages(free, 1)
    # code, twice: the angle records need the y loops' addresses, their places need the records' sizes
    def assemble(var, recs):
        a = Asm(N.CODE); a.labels_script = script; a.labels_idx = idx; a.labels_idx2 = idx2
        a.label("START"); emit_init(a)
        a.ld(SPTR, script & 0xFF); a.ld(SPTR + 1, script >> 8)
        a.label("A")
        emit_frame(a, mt, t0, t1, stop)
        if stop: pass
        elif halt: a.label("B"); a.jmp("B")
        else: a.jmp("FRAME"); a.label("B"); a.jmp("B")
        emit_kernels(a, mt)
        return a, a.assemble()
    a, code = assemble({(q, r): 0 for q in QS for r in range(8)}, None)
    var = {(q, r): a.labels[f"yv_{q}_{r}"] for q in QS for r in range(8)}
    recs = {u: angle_record(u, mt, var) for u in range(-UMAX, UMAX + 1)}
    free2 = [list(f) for f in free] + [[N.CODE + len(code), 0x4000]]
    radr = {}
    for u in sorted(recs):
        radr[u] = G.alloc(free2, len(recs[u]))
    a2, code2 = assemble(var, recs); assert code2 == code
    keys = sorted(imgs); sb = bytearray()
    for j, A, mir in frames:
        j, o, u, F = plan(j, A, mir)
        sb += bytes([keys.index((j, o)), u + UMAX, F[0] | 2 * F[1]])
    sb += bytes([0, 0, 0xFF])
    it = bytearray(256)
    for i, key in enumerate(keys): it[i], it[128 + i] = imgs[key] & 0xFF, imgs[key] >> 8
    at = bytearray(256)
    for u in recs: at[u + UMAX], at[128 + u + UMAX] = radr[u] & 0xFF, radr[u] >> 8
    T0, T1 = lcd_tables()
    blobs = [(N.CODE, code), (t0, T0), (t1, T1), (mt, bytes(m for m in MASKS for _ in range(8))), (script, bytes(sb)), (idx, bytes(it)), (idx2, bytes(at))]
    blobs += [(imgs[key], image_blob(st[key], imgs[key])) for key in imgs] + [(radr[u], recs[u]) for u in recs]
    dst = N.make_rom(blobs, name)
    left = sum(hi - lo for lo, hi in free2)
    return dst, a.labels, len(code), left, st


def expected(stored, j, A, mir):
    """The 96 x 64 screen (1 = dark): black, the lit plane white at columns SX.., rows 0..55."""
    scr = np.ones((64, 96), np.uint8)
    R = spec(stored, *plan(j, A, mir))
    scr[:S, SX:SX + S] = 1 - R
    return scr


def test(cases):
    import drawkernel as D
    ok = True; cy = []
    for j, A, mir in cases:
        dst, lab, n, left, st = build([(j, A, mir)], "rom-skull1", halt=True)
        shot = "/tmp/claude-0/skull1.pgm"
        cyc, _ = N.run(dst, lab, shot=shot); cy.append(cyc)
        got = np.array(D.read_pgm(shot), np.uint8)
        want = expected(st, j, A, mir)[:got.shape[0], :got.shape[1]]
        bad = int((got[:, :95] != want[:, :95]).sum())
        print(f"direction {j:2d}{' mirrored' if mir else ''} roll {A * 360 / NA:6.1f}: {cyc} cycles ({910000 / cyc:.1f} fps), {bad} pixels differ")
        ok &= bad == 0
    print(f"code {n} bytes, ROM left {left}; all exact: {ok}; mean {sum(cy) / len(cy):.0f} cycles")
    return ok




def record(out=os.path.join(HERE, "skull-native.gif"), seconds=18):
    """The demo on the emulated calculator at its real speed: one GIF frame per 100 ms."""
    import subprocess
    from PIL import Image
    dst, lab, n, left, _ = build(demo_frames())
    rec = os.path.join(N.ROOT, "out", "skull-frames"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    sc = os.path.join(N.ROOT, "out", "skull.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait 300\nrecord {rec} 100\nwait {seconds * 1000}\nrecord off\n")
    subprocess.run([os.path.join(N.ROOT, "build", "fxrun"), "-d", dst, sc], check=True, capture_output=True)
    files = sorted(f for f in os.listdir(rec) if f.endswith(".pgm"))
    frames = [Image.open(os.path.join(rec, f)).convert("L").resize((96 * 3, 64 * 3), Image.NEAREST).convert("P") for f in files]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=True)
    print(f"{len(frames)} frames -> {out}; code {n} bytes, ROM left {left}")


if __name__ == "__main__":
    if "record" in sys.argv[1:]: record()
    else: test([(3, 0, 0), (3, 10, 1), (5, 250, 0), (14, 20, 1), (20, 100, 0), (7, 160, 1), (16, 200, 0), (30, 32, 1), (40, 224, 0)])
