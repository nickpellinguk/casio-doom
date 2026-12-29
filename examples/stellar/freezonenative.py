#!/usr/bin/env python3
"""Native (NM-320) free-vertex zone renderer: freezoneint.py's model, run on the fx-7000G.

Reuses zonenative.py's LOG/EXP/MUL and frame primitives; doom/native.py's assembler.

ROM layout:
  SINT $0400 (1024 signed bytes), HTS $0300 (heights, 2 bytes each),
  VERTS $0600 (vertices, 4 bytes: x lo, x hi, y lo, y hi),
  SREC $8C00 (side records, 15 bytes each), ZB $8800 (zone-side lists),
  ZOFFS $8A00 (per zone: 2-byte offset into ZB), OUTSIDE $8B00 (1 bit per zone),
  POSE $8000 (px, py, a, eye: 2 bytes each, per frame).

RAM layout:
  VCACHE $4800 (81 entries × 4 bytes: c lo, c hi, z lo, z hi; $FF at byte 0 = not cached),
  WIN $5000 (96 × 4 bytes: top lo, top hi, bot lo, bot hi — the current window, 1/16 pixel),
  WSTK $5200 (window stack for recursion, limited depth),
  BM $4400 (bitmap: 4 pages of 256 bytes = rows 0..31 at $44xx..47xx),
      then $4800 is vcache (rows 32..63 not stored in bitmap — written to LCD directly? or use $48+),
  LASTRUN $5300 (96 × 2: the last wall's run id per column),
  SPAN $5400 (96 × 2: top row, bottom row of the last wall),
  CR $5500 (crease list: pairs of (y_lo, y_hi, col), up to 128 entries).

    python3 examples/stellar/freezonenative.py setup    # milestone checks
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "frak"))
sys.path.insert(0, os.path.join(ROOT, "doom"))
import math, pickle, json, numpy as np
import native as N
from asm import Asm, CMD, DAT
from mac import ld16, mov16, add16, sub16, mov8, test8, neg8, L, S
import extrom
import freezone as FZ
import freezoneint as FI

# ================================================================ addresses
CODE, CODE2, CODE3, CODE4 = 0x1800, 0xA0A0, 0xB140, 0x9700   # main code ($1800-$3FFF); more in the freed
                                        # $A0A0-$B11F, $B140-$B9FF, $9700-$9FCF (below $1800 is data only)
SINT = 0x0400                           # 1024 signed bytes (SIN[k] >> 7)
HTS = 0x0300                            # heights, 2 bytes each (signed)
VERTS = 0x0800                          # vertices, 4 bytes each (x16 lo, hi, y16 lo, hi)
POSE = 0x8000                           # per frame: px, py, a, eye (2 bytes each)
ZB = 0x8800                             # zone-side lists (n, then n side-id pairs)
ZOFFS = 0x8A00                          # per zone: 2-byte offset into ZB
OUTSIDE = 0x8B00                        # 1 bit per zone (byte i bit j = zone 8i+j)
SFACE = 0x0F00                          # per side, 8 bytes: facing type, flags, d (2 bytes) (page-aligned; data)
F_LINTEL, F_STEP, F_CREASE, F_SAME = 1, 2, 4, 8         # flags: what the side can draw; far lines = own
SREC = 0x8C00                           # side records, 15 bytes each

# ROM tables
TPG = 0x0C00                            # 256 bytes: byte y → row (y+2)>>2, clamped to 64
TBT = 0x0D00                            # 65 bytes: row r → suffix bits; + $80: row r → page
ROWPG = 0x0E00                          # 65 bytes: row → page (BM + r>>3)
ROWBIT = 0x0E80                         # 65 bytes: row → bit mask

# RAM
BM = 0x48                              # bitmap pages $48..$4F (8 bands × 96 bytes = 768)
EB = 0x4000                             # edge buffer: 96 × 4 bytes (top_lo, top_hi, bot_lo, bot_hi)
VCACHE = 0x5E40                         # up to NVC × 4 bytes (past LH; $5FF0 on: the stack)
NVC = 96
ARENA = 0x4180                          # windows (spans, then any lines of their own)
# a window: its spans' count n, then per span lo, hi (columns), its top and bottom lines' data pointers
# (column c's value at pointer + 4 c); then any lines of its own (copied: the opening's)
RCONST = 0xBD10                         # ROM: 96 × (0, 0, 255, 0): the root window's data (to $BE90)
ARENA_END = 0x4800                      # end of window area (1280 bytes for ~5 depth levels)
CW = 0x5A00                             # 2 bytes: current window pointer
NW = 0x5A02                             # 2 bytes: next (child) window pointer
WPT = 0x5A04                            # per depth: 2-byte window address (max 8 depths = 16 bytes)
WDEP = 0x5A20                           # current walk depth (1 byte)
CURZI = 0x5A21                          # current zone index (1 byte)
ZCAM = 0x5A22                           # camera's zone (1 byte)
AWPT = 0x5588                           # arena write pointer (2 bytes) — next free in arena
WVIS = 0x558A                           # visited zone array (1 byte per zone, 0/1, max 40 zones)
WSTK = 0x5A40                           # walk stack: 5 bytes per level (IR0 lo,hi; count; CW lo,hi), MAXDEP levels
MAXDEP = 8                              # openings deeper than this are not entered (WSTK: 40 bytes, to $5A67)
CAB = 0x5A24                            # side's column info: CAB[0]=type, [1:3]=dc, [3:5]=2dc, [5:7]=k0, [7]=n, [8]=start
SP_K0 = 0x5A9C                          # 1 byte: the side's k0 (SP_K1: k1)
SP_CL = 0x5A9D                          # 2 bytes: per end, clipped (near or guard): not the vertex's own X, z
SP_HP = 0x5A9F                          # 1 byte: HPREP done for this side
VX = 0x5C00                             # per vertex, 4 bytes: X (2), log2 z (2; hi $80: not yet this frame)
LH = 0x5E00                             # per height, 4 bytes: log2|E - 16 h| (2), E - 16 h < 0, - (page-aligned)
HTSN = 0x02FF                           # ROM: the number of heights
SP_FF = 0x5A9B                          # 1 byte: the side's flags (SFACE byte 1)
SP_FT = 0x5A9A                          # 1 byte: the side's facing type (4: tested in view space)
WCNT = 0x5A36                           # 1 byte: the side count ($75) across DRAWSIDE/DRAWPORTAL
VXY = 0x0A00                            # ROM (data): per vertex, its x's and y's index among the distinct values
XV, YV = 0x0B00, 0x0B80                 # ROM (data): the distinct vertex x, y (2 bytes each)
XT, YT = 0x53C0, 0x5B00                 # RAM: per distinct x: dx cs, dx sn (3 bytes each), valid ($80: not this frame), -;
                                        # per distinct y: dy sn, dy cs, valid, - (8 bytes an entry)
NXT, NYT = (0x5560 - 0x53C0) // 8, 0x100 // 8   # (room for 52, 32 entries)
SP_KC = 0x5AA4                          # 2 bytes: the side's on-screen columns k_lo, k_hi (SIDE)
ENDI = 0x5AA6                           # 1 byte: ENDS's line (2 i)
SEDC = 0x5AA0                           # 2 bytes: the side's whole column span dc = B - A + 1 (EDGE)
SEM = 0x5AA2                            # 1 byte (follows SEDC): 1 = drawn from the right end backwards
ENDN = 0x5A37                           # 1 byte: lines ENDS corrects (2: a wall's, 4: an opening's)
LDX = 0x5A38                            # 2 bytes: log2(X1 - X0)
LTA = 0x5A3A                            # 2 bytes: log2|16 col0 - X0| - log2(X1 - X0) ($8000: zero)
LTB = 0x5A3C                            # 2 bytes: log2(16 col1 + 16 - X0) - log2(X1 - X0)
SGNA = 0x5A3E                           # 1 byte: 16 col0 - X0 < 0
SP_H = 0x5A80                           # 8 × 2 bytes: 16 h per end (h0[0..3], h1[0..3]; near-clipped in place)
LTF = 0x5A90                            # 2 bytes: LRP's factor, log2 (8.8; $8000: zero)
GU = 0x5A94                             # 4 bytes: per end, c/8 -+ z (GUARD)
GO = 0x5A98                             # 2 bytes: per end, beyond the guard plane
LTS = 0x5A92                            # 1 byte: LRP's factor < 0
SP_YA = 0x5A70                          # 4 × 2 bytes: each line's y at x = 16 col0 (the first column's left edge)
SP_YB = 0x5A78                          # 4 × 2 bytes: each line's y at x = 16 col1 + 16 (the last column's right edge)
LRUN = 0x5200                           # 96 × 2 bytes: the last wall's run id per column ($FFFF: none) (page-aligned)
LSPAN = 0x5300                          # 96 × 2 bytes: that wall's rows (first, end) per column (page-aligned)
EB2 = 0x5000                            # second edge buffer: 96 × 4 bytes (far ceiling, far floor; then L/S)
SVSC = 0x5A30                           # 2 bytes: SN_REG, CS_REG saved across EDGE (which uses $60..$63)
VARS = 0x5280
# Side projection scratch in RAM
SP_K1 = 0x5560                           # k1 vertex index (1 byte)
SP_FAR = 0x5561                          # far zone (1 byte)
SP_RUN = 0x5562                          # run ID (2 bytes)
SP_HTS = 0x5564                          # height indices (8 bytes)
SP_CZ = 0x556C                           # c0(2), z0(2), c1(2), z1(2) = 8 bytes
SP_X0 = 0x5574                           # X0 (2 bytes, signed 16-bit in 1/16 pixel)
SP_X1 = 0x5576                           # X1
SP_Y0 = 0x5578                           # Y0[0..3] (8 bytes: 4 × 2-byte signed)
SP_Y1 = 0x5580                           # Y1[0..3] (8 bytes)

# bank-0 registers
PX, PY, ANG, EYH = 0x30, 0x32, 0x34, 0x36
CA, ZA, CB, ZB_R = 0x08, 0x0A, 0x0C, 0x0E
DX, DY = 0x08, 0x0A                                  # aliases for CA, ZA during VERT
ABDX_B0, ABDY_B0 = 0x0C, 0x0E                        # |dx|, |dy| in bank-0 during VERT
NUM, DEN, TMP, TMP2 = 0x20, 0x22, 0x26, 0x28
T1 = N.T1
KP = N.KP                                            # $16

# bank-1 registers
SN_REG, CS_REG = 0x60, 0x61
DXNEG, DYNEG = 0x62, 0x63
TERM = 0x68          # 3-byte scratch ($68,$69,$6A)
VIDX = 0x6B
CRES, ZRES = 0x6C, 0x6E
SIDX = 0x70          # current side index (bank-1) for SIDE routine
# SIDE projection uses $02,$03 for LOG result, $00,$01 for EXP result


# ================================================================ data
def load_level(pkl_path="/tmp/claude-0/e1/free.pkl"):
    _pkl = pickle.load(open(pkl_path, "rb"))
    zones, sd, rn = _pkl[:3]
    outside = _pkl[3] if len(_pkl) > 3 else frozenset()
    fmt = FZ.build_format(zones, sd, rn, [{(): set()} for _ in zones])
    zb, offs = FZ.zone_bytes(sd, fmt["gid"])
    return zones, sd, rn, outside, fmt, zb, offs


def build_data(pkl_path="/tmp/claude-0/e1/free.pkl"):
    zones, sd, rn, outside, fmt, zb, offs = load_level(pkl_path)
    assert len(fmt["verts"]) <= NVC, "too many vertices for VCACHE"
    assert LH + 4 * len(fmt["hts"]) <= VCACHE, "too many heights for LH"
    chunks = []
    # SIN table: 1024 entries, each SIN[k] >> 7 (signed byte, ±128)
    sint = bytearray(v & 0xFF for v in byte_sin())       # (rounded: freezoneacc.py, 85 -> 65 pixels off the exact model)
    chunks.append((SINT, bytes(sint)))
    # Heights: 14 entries, 2 bytes each (signed 16-bit, in level units)
    hts_data = bytearray()
    for h in fmt["hts"]:
        v = int(h) & 0xFFFF
        hts_data += v.to_bytes(2, "little")
    chunks.append((HTS, bytes(hts_data)))
    assert len(fmt["hts"]) <= 64; chunks.append((HTSN, bytes([len(fmt["hts"])])))
    # Vertices: 4 bytes each (x lo, x hi, y lo, y hi — in level units, signed 16-bit)
    verts_data = bytearray()
    for vx, vy in fmt["verts"]:
        verts_data += (int(vx) & 0xFFFF).to_bytes(2, "little")
        verts_data += (int(vy) & 0xFFFF).to_bytes(2, "little")
    chunks.append((VERTS, bytes(verts_data)))
    # Side records: 15 bytes each, as-is from fmt["sb"]
    chunks.append((SREC, bytes(fmt["sb"])))
    # Zone-side lists
    chunks.append((ZB, bytes(zb)))
    # Zone offsets: 2 bytes each
    zoffs_data = bytearray()
    for o in offs:
        zoffs_data += o.to_bytes(2, "little")
    chunks.append((ZOFFS, bytes(zoffs_data)))
    # Outside bitmap: 1 bit per zone
    nbytes = (len(zones) + 7) // 8
    obits = bytearray(nbytes)
    for zi in outside:
        obits[zi >> 3] |= 1 << (zi & 7)
    chunks.append((OUTSIDE, bytes(obits)))
    chunks.append((SFACE, face_bytes(fmt)))
    xs = sorted({int(x) for x, y in fmt["verts"]}); ys = sorted({int(y) for x, y in fmt["verts"]})
    assert len(xs) <= min(NXT, 64) and len(ys) <= min(NYT, 64), "too many distinct vertex coordinates"
    chunks.append((VXY, bytes(b for x, y in fmt["verts"] for b in (xs.index(int(x)), ys.index(int(y))))))
    chunks.append((XV, b"".join((v & 0xFFFF).to_bytes(2, "little") for v in xs)))
    chunks.append((YV, b"".join((v & 0xFFFF).to_bytes(2, "little") for v in ys)))
    return chunks, fmt, zb, offs, outside


def face_bytes(fmt):
    """Per side, 8 bytes: the facing type and d (1/16 unit). A side faces the eye when the eye is on its inner
    (left) side; for a side along an axis that is one compare (freezoneint.py's test, exactly):
    0: along +x, py >= d; 1: along -x, py <= d; 2: along +y, px <= d; 3: along -y, px >= d (d = 16 y0 or 16 x0).
    4: any other direction (tested in view space after VERT).
    Flags: F_LINTEL / F_STEP: an opening's far ceiling lower / far floor higher at an end; F_CREASE: a far floor
    lower, far ceiling higher or a fold bit (a crease without a face); F_SAME: the far lines are the own lines
    (every wall; an opening between equal heights): Y[2], Y[3] = Y[0], Y[1], and no far edges."""
    out = bytearray()
    for g in range(len(fmt["sb"]) // FZ.SIDE_BYTES):
        b = fmt["sb"][FZ.SIDE_BYTES * g:FZ.SIDE_BYTES * (g + 1)]
        (x0, y0), (x1, y1) = fmt["verts"][b[0] | b[1] << 8], fmt["verts"][b[2] | b[3] << 8]
        dx, dy = x1 - x0, y1 - y0
        t, d = (0, 16 * y0) if dy == 0 and dx > 0 else (1, 16 * y0) if dy == 0 and dx < 0 else \
               (2, 16 * x0) if dx == 0 and dy > 0 else (3, 16 * x0) if dx == 0 and dy < 0 else (4, 0)
        h = [fmt["hts"][i] for i in b[7:15]]; run = b[5] | b[6] << 8; f = 0
        if b[4] != 0xFF:
            if h[3] < h[1] or h[7] < h[5]: f |= F_LINTEL
            if h[2] > h[0] or h[6] > h[4]: f |= F_STEP
            if h[2] < h[0] or h[6] < h[4] or h[3] > h[1] or h[7] > h[5] or run & 3: f |= F_CREASE
        if h[2] == h[0] and h[3] == h[1] and h[6] == h[4] and h[7] == h[5] and not f: f |= F_SAME
        out += bytes([t, f]) + (int(d) & 0xFFFF).to_bytes(2, "little") + bytes(4)
    assert SFACE + len(out) <= 0x1800
    return bytes(out)


def tog_tables():
    """Row toggle tables: TPG (byte y → row), TBT (row → suffix bits and page), ROWPG/ROWBIT."""
    rows = bytes(min((v + 2) >> 2, 64) for v in range(256))
    lcd = [(0x8 >> (w % 4)) << (4 * (w // 4)) for w in range(8)]
    suf = bytes(sum(lcd[w] for w in range(r & 7, 8)) if r < 64 else 0 for r in range(65))
    pgr = bytes(BM + (r >> 3) for r in range(65))
    rowpg = bytes(BM + (r >> 3) for r in range(65))
    rowbit = bytes(lcd[r & 7] if r < 64 else 0 for r in range(65))
    return [(TPG, rows), (TBT, suf), (TBT + 0x80, pgr), (ROWPG, rowpg), (ROWBIT, rowbit),
            (RCONST, bytes([0, 0, 255, 0]) * FI.W)]


# ================================================================ assembly
# Bank-0 register plan:
#   $04,$05  T1  (MUL input, unsigned 16-bit)
#   $08,$09  DX  (scratch: dx = 16*vx - px, signed 16-bit)
#   $0A,$0B  DY  (scratch: dy = 16*vy - py, signed 16-bit)
#   $16      KP  (MUL input, signed byte)
#   $20,$21  NUM (general scratch for divides)
#   $22,$23  DEN
#   $30,$31  PX  (player x, 1/16 unit, signed 16-bit)
#   $32,$33  PY  (player y, 1/16 unit, signed 16-bit)
#   $34,$35  ANG (angle, 0..1023)
#   $36,$37  EYH (eye height, 1/16 unit, signed 16-bit)
# Bank-1 register plan:
#   $50-$52  MUL result (24-bit signed, -(T1*KP))
#   $60      SN  (sn_byte, signed)
#   $61      CS  (cs_byte, signed)
#   $62      DXNEG (1 if dx < 0)
#   $63      DYNEG (1 if dy < 0)
#   $64,$65  (unused — |dx|, |dy| now in bank-0 $0C,$0E)
#   $66,$67  (unused)
#   $68-$6A  term scratch (24-bit)
#   $6B      vertex index for VERT
#   $6C,$6D  c result
#   $6E,$6F  z result

def emit_frame(a):
    """FRAME: set SN_REG and CS_REG from ANG (bank-0 $34,$35)."""
    a.label("FRAME")
    # sn = SINT[ang & 0x3FF]
    mov8(a, 0x38, ANG)                                     # IR0 lo = ANG lo
    a.ld(0x78, SINT >> 8); a.addrr(0x78, ANG + 1)         # IR0 hi = SINT_page + ANG_hi
    a.ldm(SN_REG, SN_REG, ireg=0, bank1=True)
    # cs = SINT[(ang+256) & 0x3FF]: same lo, page += ((ANG_hi+1)&3)
    mov8(a, 0x1E, ANG + 1); a.ad(0x1E, 1); a.an0(0x1E, 3); a.ad(0x1E, SINT >> 8)
    a.movrr(0x78, 0x1E)                                   # bank-1 IR0 hi = bank-0 $1E
    mov8(a, 0x38, ANG)                                     # IR0 lo again (the ldm above post-incremented it)
    a.ldm(CS_REG, CS_REG, ireg=0, bank1=True)
    a.rtn()


def _idx_times_4_b0(a, idx_b1, dst_lo, dst_hi):
    """Compute idx*4 → bank-0 dst_lo:dst_hi. idx_b1 is a bank-1 register."""
    a.movrr0(dst_lo, idx_b1); a.ld0(dst_hi, 0)
    # Shift left 2 via bank-1 bounce (biu/rou are bank-1)
    a.movrr(0x57, dst_lo); a.ld(0x58, 0)
    a.shl16(0x57, 0x58, 2)
    a.movrr0(dst_lo, 0x57); a.movrr0(dst_hi, 0x58)
    a.movrr0(dst_lo, 0x57); a.movrr0(dst_hi, 0x58)


def _shift_left_4_b0(a, lo, hi):
    """Shift bank-0 lo:hi left by 4 (multiply by 16) via bank-1 bounce."""
    a.movrr(0x56, lo); a.movrr(0x57, hi)
    a.shl16(0x56, 0x57, 4)
    a.movrr0(lo, 0x56); a.movrr0(hi, 0x57)


def _mul_dx_trig(a, abs_b0, sign_b1, trig_b1):
    """Compute signed_val * trig_byte via MUL. Result in bank-1 $50,$51,$52.
    abs_b0: bank-0 pair with |val|.
    sign_b1: bank-1 register (1 if val was negative, 0 if positive).
    trig_b1: bank-1 register with signed trig byte."""
    mov16(a, T1, abs_b0)                                   # T1 = |val|
    a.movrr0(KP, trig_b1)                                 # KP = trig byte
    a.cal("MUL")
    # MUL returns -(|val| * trig). Negate if val >= 0 (sign == 0).
    sk = L("ms"); a.an(sign_b1, 0xFF); a.jmp(sk, cc="NZ")
    _neg24(a)
    a.label(sk)


def _set_ir0(a, lo_b0, hi_b0):
    """Set IR0 from bank-0 pair lo_b0:hi_b0."""
    mov8(a, 0x38, lo_b0); a.movrr(0x78, hi_b0)


def emit_vert(a):
    """VERT: project vertex VIDX → CRES, ZRES. Uses VCACHE."""
    a.label("VERT")

    # --- Check cache: VCACHE + 4*VIDX, sentinel at offset 3 ---
    _idx_times_4_b0(a, VIDX, 0x1E, 0x1F)                  # bank-0 $1E:$1F = idx*4
    a.ad(0x1E, VCACHE & 0xFF)                              # add VCACHE lo
    sk_vc = L("vcc"); a.jmp(sk_vc, cc="C", neg=True); a.ad(0x1F, 1); a.label(sk_vc)
    a.ad(0x1F, VCACHE >> 8)                                # add VCACHE hi → $1E:$1F = VCACHE + idx*4
    # Save base to $2C:$2D (safe from MUL which clobbers $28-$2B)
    mov16(a, 0x2C, 0x1E)                                   # $2C:$2D = cache base
    # Read z_hi at base + 3: ldm post-inc reads from IR0, so IR0 = base+3
    a.ld0(0x28, 3); a.ld0(0x29, 0); add16(a, 0x28, 0x1E)  # $28:$29 = base + 3
    _set_ir0(a, 0x28, 0x29)
    a.ldm(0x48, 0x48, ireg=0, bank1=True)                 # pre-inc → reads base+3
    miss = L("vc_miss")
    a.sb(0x48, 0x80); a.jmp(miss, cc="NZ", neg=True)      # $80 = sentinel → miss

    # Cache hit: load 4 bytes from base; ldm post-inc reads from IR0
    _set_ir0(a, 0x2C, 0x2D)                                # IR0 = base
    a.ldm(CRES, ZRES + 1, ireg=0, bank1=True)
    a.rtn()

    a.label(miss)
    # --- c = dx cs - dy sn, z = dx sn + dy cs (>> 7): each product from its coordinate's entry (XTERM, YTERM:
    #     two MULs the first time a distinct x or y is used in the frame) ---
    b1(a, 0x56, VIDX); a.shl(0x56, 1); a.movrr0(0x1E, 0x56); a.ld0(0x1F, VXY >> 8)
    _set_ir0(a, 0x1E, 0x1F); a.ldm(0x4C, 0x4D, ireg=0, bank1=True)        # xi, yi
    b1(a, 0x6A, 0x4D)
    b1(a, 0x4E, 0x4C); a.cal("XTERM"); mov16(a, 0x2E, 0x2C)                 # (its entry: $2C:$2D)
    b1(a, 0x4E, 0x6A); a.cal("YTERM")
    _set_ir0(a, 0x2E, 0x2F); a.ldm(0x50, 0x55, ireg=0, bank1=True)          # dx cs, dx sn
    _set_ir0(a, 0x2C, 0x2D); a.ldm(0x00, 0x05, ireg=0, bank1=False)         # dy sn, dy cs
    a.subm(0x50, 0x00, 3)                                                   # c (24-bit)
    a.addm(0x53, 0x03, 3)                                                   # z
    a.biu(0x50); a.rou(0x51); a.rou(0x52)                                   # >> 7: shift left 1, bytes 1, 2
    a.biu(0x53); a.rou(0x54); a.rou(0x55)
    a.movrr0(0x00, 0x51); a.movrr0(0x01, 0x52); a.movrr0(0x02, 0x54); a.movrr0(0x03, 0x55)
    a.movrr(CRES, 0x00); a.movrr(CRES + 1, 0x01); a.movrr(ZRES, 0x02); a.movrr(ZRES + 1, 0x03)
    # (the cache base again: XTERM / YTERM used $2C)
    _idx_times_4_b0(a, VIDX, 0x1E, 0x1F)
    a.ad(0x1E, VCACHE & 0xFF)
    sk_vc = L("vcd"); a.jmp(sk_vc, cc="C", neg=True); a.ad(0x1F, 1); a.label(sk_vc)
    a.ad(0x1F, VCACHE >> 8); mov16(a, 0x2C, 0x1E)

    # --- Store to cache via IR0 (stm pre-increments) ---
    # IR0 = cache_base - 1; cache_base saved in bank-0 $2C:$2D
    mov16(a, 0x28, 0x2C)                                   # $28:$29 = base (from saved)
    a.ld0(0x1E, 1); a.ld0(0x1F, 0); sub16(a, 0x28, 0x1E)  # $28:$29 = base - 1
    _set_ir0(a, 0x28, 0x29)                                # IR0 = base - 1
    a.stm(CRES, ZRES + 1, ireg=0, bank1=True)              # write 4 bytes via IR0
    a.rtn()


def emit_cterm(a):
    """XTERM / YTERM: bank-1 $4E = a distinct x (y) index → its entry in XT (YT), at bank-0 $2C:$2D: d = 16 v - px (py),
    then d cs, d sn (x) or d sn, d cs (y), 24-bit, by two MULs the first time in the frame."""
    for name, ram, rom, preg, t1, t2 in (("XTERM", XT, XV, PX, CS_REG, SN_REG), ("YTERM", YT, YV, PY, SN_REG, CS_REG)):
        a.label(name)
        b1(a, 0x56, 0x4E); a.ld(0x57, 0); a.shl16(0x56, 0x57, 3)
        a.movrr0(0x2C, 0x56); a.movrr0(0x2D, 0x57); ld16(a, 0x1C, ram); add16(a, 0x2C, 0x1C)
        mov16(a, 0x1E, 0x2C); ld16(a, 0x1C, 6); add16(a, 0x1E, 0x1C)
        _set_ir0(a, 0x1E, 0x1F); a.ldm(0x48, 0x48, ireg=0, bank1=True)
        go = L("ctg"); a.xr(0x48, 0x80); a.jmp(go, cc="NZ", neg=True); a.rtn()   # valid this frame
        a.label(go)
        assert (rom & 0xFF) + 2 * 63 < 0x100
        b1(a, 0x56, 0x4E); a.shl(0x56, 1); a.movrr0(0x1E, 0x56); a.ad(0x1E, rom & 0xFF); a.ld0(0x1F, rom >> 8)
        _set_ir0(a, 0x1E, 0x1F); a.ldm(0x48, 0x49, ireg=0, bank1=True)           # v
        a.movrr0(DX, 0x48); a.movrr0(DX + 1, 0x49); _shift_left_4_b0(a, DX, DX + 1); sub16(a, DX, preg)
        a.ld(DXNEG, 0); mov16(a, ABDX_B0, DX)
        pn = L("ctp"); N.isneg(a, DX); a.jmp(pn, cc="NZ", neg=True); a.ld(DXNEG, 1); N.neg16(a, ABDX_B0)
        a.label(pn)
        _mul_dx_trig(a, ABDX_B0, DXNEG, t1)
        for r in range(3): a.movrr0(0x18 + r, 0x50 + r)
        _mul_dx_trig(a, ABDX_B0, DXNEG, t2)
        for r in range(3): a.movrr(0x48 + r, 0x18 + r)
        for r in range(3): b1(a, 0x4B + r, 0x50 + r)
        a.ld(0x4E, 0); a.ld(0x4F, 0)                                             # valid
        mov16(a, 0x1E, 0x2C); ld16(a, 0x1C, 1); sub16(a, 0x1E, 0x1C)
        _set_ir0(a, 0x1E, 0x1F); a.stm(0x48, 0x4F, ireg=0, bank1=True)
        a.rtn()


def _neg24(a):
    """Negate bank-1 $50,$51,$52 (24-bit 2's complement)."""
    for r in range(3): a.movrr0(r, 0x50 + r)
    a.ld(0x50, 0); a.ld(0x51, 0); a.ld(0x52, 0)
    a.subm(0x50, 0x00, 3)


def emit_clear_vcache(a):
    """Clear vertex cache: set z_hi byte to $80 sentinel for every entry that fits before ARENA."""
    a.label("CLR_VC")
    a.ld(0x57, NVC)                    # counter (bank-1): 96 entries
    a.ldw(2, VCACHE + 3 - 1)                             # IY = first z_hi - 1 (st_inc pre-increments)
    lp = L("cvc")
    a.label(lp)
    a.ld(0x50, 0x80); a.st_inc(0x50, 2)                 # IZ++; [IZ] = $80
    # Now IZ points at z_hi. Next z_hi is 4 bytes ahead, so add 3 (st_inc will add 1).
    # IZ lo = $3A (bank-0), IZ hi = $7A (bank-1).
    a.ad(0x3A, 3)
    nb = L("cv2"); a.jmp(nb, cc="C", neg=True)
    a.movrr0(0x1E, 0x7A); a.ad(0x1E, 1); a.movrr(0x7A, 0x1E)  # carry into IZ hi
    a.label(nb)
    a.sb(0x57, 1); a.jmp(lp, cc="NZ")
    for base, n in ((XT, NXT), (YT, NYT)):                                       # XT, YT: valid = $80
        a.ld(0x50, 0x80); a.ldw(2, base + 6 - 1); a.ld(0x57, n)
        lp = L("cvt"); a.label(lp); a.st_inc(0x50, 2); a.adw(2, 7); a.sb(0x57, 1); a.jmp(lp, cc="NZ")
    a.ld(0x50, 0x80); a.ldw(2, VX + 3 - 1); a.ld(0x57, NVC)   # VX: log z hi = $80
    lp = L("cvx"); a.label(lp)
    a.st_inc(0x50, 2); a.adw(2, 3)
    a.sb(0x57, 1); a.jmp(lp, cc="NZ")
    # LH: log2|E - 16 h| and its sign, per height, for this frame's eye
    a.ldw(0, HTSN); a.ldm(0x4E, 0x4E, ireg=0, bank1=True)
    a.ldw(1, HTS); a.ldw(2, LH - 1)
    lp = L("clh"); a.label(lp)
    a.ldm(0x4C, 0x4D, ireg=1, bank1=True); a.shl16(0x4C, 0x4D, 4)
    a.movrr0(0x1C, 0x4C); a.movrr0(0x1D, 0x4D); mov16(a, 0x00, EYH); sub16(a, 0x00, 0x1C)
    a.cal("LOGPOS")
    a.movrr(0x48, 0x02); a.movrr(0x49, 0x03); b1(a, 0x4A, 0x5F); a.ld(0x4B, 0)
    a.stm(0x48, 0x4B, ireg=2, bank1=True)
    a.sb(0x4E, 1); a.jmp(lp, cc="NZ")
    a.rtn()


def _store16_iz(a, lo_b0, hi_b0):
    """Store a bank-0 pair to RAM via IZ (pre-increment)."""
    a.movrr(0x50, lo_b0); a.st_inc(0x50, 2)
    a.movrr(0x50, hi_b0); a.st_inc(0x50, 2)


def _load16_ir0(a, dst_lo, dst_hi):
    """Load 2 bytes from IR0 (post-increment) into bank-0 pair."""
    a.ldm(0x48, 0x49, ireg=0, bank1=True)
    a.movrr0(dst_lo, 0x48); a.movrr0(dst_hi, 0x49)


def _mul15_b0(a, dst, src):
    """Compute bank-0 dst:dst+1 = src (byte, in bank-0 dst) * 15 = 16*src - src."""
    # dst already has the byte; shift a copy left 4
    a.movrr(0x57, dst); a.movrr(0x58, dst + 1)
    for _ in range(4): a.biu(0x57); a.rou(0x58)
    a.movrr0(dst, 0x57); a.movrr0(dst + 1, 0x58)
    # dst -= original (saved in src pair at $1E)
    sub16(a, dst, src)


def emit_side(a):
    """SIDE: project side SIDX → SP_* scratch in RAM.
    On return: carry SET if visible (SP_X0..SP_Y1 filled), CLEAR if rejected.
    Preserves: PX,PY,ANG,EYH ($30-$37), SN_REG,CS_REG ($60,$61), SIDX ($70)."""
    a.label("SIDE")
    fail = L("sf")

    a.label("SD_REC")                                      # (profiling)
    # --- 1. Read 15-byte side record from SREC + 15 * SIDX ---
    a.movrr0(0x1E, SIDX); a.ld0(0x1F, 0)
    mov16(a, 0x28, 0x1E)
    _mul15_b0(a, 0x28, 0x1E)                               # $28:$29 = 15*SIDX
    a.ad(0x29, SREC >> 8)
    _set_ir0(a, 0x28, 0x29)
    a.ldm(0x48, 0x4F, ireg=0, bank1=True)                 # k0lo,k0hi,k1lo,k1hi,far,runlo,runhi,h[0]
    a.ldm(0x50, 0x56, ireg=0, bank1=True)                 # h[1..7]
    # Save k1 to SP_K1 (survives face test + VERT(k0))
    a.ldw(2, SP_K1 - 1)
    a.st_inc(0x4A, 2)                                      # k1 lo (vertex indices < 256, hi ignored)
    # Save far, run, h[8]
    a.st_inc(0x4C, 2)                                      # far
    a.st_inc(0x4D, 2); a.st_inc(0x4E, 2)                  # run lo, hi
    for r in [0x4F, 0x50, 0x51, 0x52, 0x53, 0x54, 0x55, 0x56]:
        a.st_inc(r, 2)                                     # h[0..7]
    # k0 in $48 (lo); save to bank-0 $0C for the face test
    a.movrr0(0x0C, 0x48); st8(a, 0x48, SP_K0)

    a.label("SD_FACE")                                      # (profiling)
    # --- 1b. Facing, by the side's line (SFACE): an axis side is one compare, before any vertex work ---
    b1(a, 0x56, SIDX); a.ld(0x57, 0); a.shl16(0x56, 0x57, 3)              # 8 SIDX
    a.movrr0(0x1E, 0x56); a.movrr0(0x1F, 0x57); a.ad(0x1F, SFACE >> 8)
    _set_ir0(a, 0x1E, 0x1F); a.ldm(0x48, 0x4B, ireg=0, bank1=True)       # type, -, d
    st8(a, 0x48, SP_FT); st8(a, 0x49, SP_FF)
    fdone = L("fd")
    for t, (v, sense) in enumerate([(PY, +1), (PY, -1), (PX, -1), (PX, +1)]):
        nt = L("ft")
        b1(a, 0x56, 0x48); a.xr(0x56, t); a.jmp(nt, cc="NZ")
        if sense > 0:                                                     # v - d >= 0
            mov16(a, 0x00, v); a.movrr0(0x1C, 0x4A); a.movrr0(0x1D, 0x4B)
        else:                                                             # d - v >= 0
            a.movrr0(0x00, 0x4A); a.movrr0(0x01, 0x4B); mov16(a, 0x1C, v)
        sub16(a, 0x00, 0x1C); N.isneg(a, 0x00); a.jmp(fail, cc="NZ"); a.jmp(fdone)
        a.label(nt)
    a.label(fdone)
    a.ld(0x48, 0); a.ld(0x49, 0); st_ptr(a, 0x48, SP_CL); st8(a, 0x48, SP_HP)   # unclipped; SP_H not built

    a.label("SD_VERT")                                      # (profiling)
    # --- 2. Project endpoints via VERT ---
    a.movrr(VIDX, 0x0C)                                   # VIDX = k0
    a.cal("VERT")
    a.ldw(2, SP_CZ - 1)
    a.st_inc(CRES, 2); a.st_inc(CRES + 1, 2)              # c0
    a.st_inc(ZRES, 2); a.st_inc(ZRES + 1, 2)              # z0

    a.ldw(0, SP_K1); a.ldm(0x48, 0x48, ireg=0, bank1=True)
    a.movrr0(0x1E, 0x48); a.movrr(VIDX, 0x1E)             # VIDX = k1
    a.cal("VERT")
    a.st_inc(CRES, 2); a.st_inc(CRES + 1, 2)              # c1
    a.st_inc(ZRES, 2); a.st_inc(ZRES + 1, 2)              # z1

    a.label("SD_FV")                                      # (profiling)
    # --- 3. Face test in view space: c0*z1 - c1*z0 >= 0 (only sides off the axes: SP_FT = 4) ---
    # Use c_hi (signed byte) × z (unsigned 16) via MUL for each term.
    ftk = L("fk"); ld8(a, 0x56, SP_FT); a.xr(0x56, 4); a.jmp(ftk, cc="NZ")
    a.ldw(0, SP_CZ)
    _load16_ir0(a, 0x08, 0x09)                             # c0
    _load16_ir0(a, 0x0A, 0x0B)                             # z0
    _load16_ir0(a, 0x0C, 0x0D)                             # c1
    _load16_ir0(a, 0x0E, 0x0F)                             # z1

    # term1 = c0_hi * z1: T1 = |z1|, KP = c0_hi
    a.ld(0x62, 0); mov16(a, T1, 0x0E)
    sk1 = L("ft1"); N.isneg(a, T1); a.jmp(sk1, cc="NZ", neg=True)
    a.ld(0x62, 1); N.neg16(a, T1)
    a.label(sk1)
    mov8(a, KP, 0x09)                                      # c0_hi (signed byte)
    a.cal("MUL")
    sk2 = L("ft2"); a.an(0x62, 0xFF); a.jmp(sk2, cc="NZ")
    _neg24(a)
    a.label(sk2)
    for r in range(3): a.movrr0(0x18 + r, 0x50 + r)       # save term1

    # term2 = c1_hi * z0: T1 = |z0|, KP = c1_hi
    a.ld(0x62, 0); mov16(a, T1, 0x0A)
    sk3 = L("ft3"); N.isneg(a, T1); a.jmp(sk3, cc="NZ", neg=True)
    a.ld(0x62, 1); N.neg16(a, T1)
    a.label(sk3)
    mov8(a, KP, 0x0D)                                      # c1_hi (signed byte)
    a.cal("MUL")
    sk4 = L("ft4"); a.an(0x62, 0xFF); a.jmp(sk4, cc="NZ")
    _neg24(a)
    a.label(sk4)

    # face = term1 - term2 >= 0
    for r in range(3): a.movrr0(r, 0x50 + r)
    for r in range(3): a.movrr(0x50 + r, 0x18 + r)
    a.subm(0x50, 0x00, 3)
    a.movrr0(0x00, 0x52); test8(a, 0x00, 0x80); a.jmp(fail, cc="NZ")
    a.label(ftk)

    a.label("SD_NEAR")                                      # (profiling)
    # --- 4. Near test ---
    # SP_CZ layout: c0(2), z0(2), c1(2), z1(2)
    a.ldw(0, SP_CZ + 2)
    _load16_ir0(a, 0x08, 0x09)                             # z0
    a.ldw(0, SP_CZ + 6)
    _load16_ir0(a, 0x0A, 0x0B)                             # z1
    near_ok, n0, c1 = L("nok"), L("n0"), L("c1")
    def lt_near(lo, hi, yes):                              # z (signed) < NEAR → yes
        no = L("nn")
        test8(a, hi, 0x80); a.jmp(yes, cc="NZ"); test8(a, hi); a.jmp(no, cc="NZ")
        a.movrr(0x57, lo); a.sb(0x57, FI.NEAR); a.jmp(yes, cc="C"); a.label(no)
    lt_near(0x08, 0x09, n0)
    lt_near(0x0A, 0x0B, c1); a.jmp(near_ok)                # both in front
    a.label(n0); lt_near(0x0A, 0x0B, fail)                 # both nearer than NEAR → reject
    a.cal("NCL0"); a.jmp(near_ok)                          # end 0 moves to z = NEAR along the side
    a.label(c1); a.cal("NCL1")                             # end 1
    a.label(near_ok)
    a.label("SD_GUARD"); a.cal("GUARD"); a.jmp(fail, cc="C")                    # keep X within 16 bits; wholly beyond → off screen

    # --- 5, 6. Each end: X and Y[4]. An unclipped end is its vertex: X and log z from VX (computed once a
    #     frame), each Y one EXP from LH. A clipped end (near or guard): LOG z, PROJX, PROJY of SP_H. ---
    for e in (0, 1):
        slow, done, ys = L("ps"), L("pd"), L("py")
        a.label(f"SD_X{e}")                                # (profiling: end e's X, from VX or computed)
        ld8(a, 0x56, SP_CL + e); a.an(0x56, 0xFF); a.jmp(slow, cc="NZ")
        ld8(a, 0x48, SP_K1 if e else SP_K0)
        _idx_times_4_b0(a, 0x48, 0x1E, 0x1F); a.ad(0x1F, VX >> 8); mov16(a, 0x2C, 0x1E)
        _set_ir0(a, 0x1E, 0x1F); a.ldm(0x48, 0x4B, ireg=0, bank1=True)   # X, log z
        miss = L("pm"); b1(a, 0x56, 0x4B); a.xr(0x56, 0x80); a.jmp(miss, cc="NZ", neg=True)
        a.ld(0x42, LFOC & 0xFF); a.ld(0x43, LFOC >> 8); a.movrr0(0x02, 0x4A); a.movrr0(0x03, 0x4B)
        a.subm(0x42, 0x02, 2)                              # $42,$43 = LFOC - lz
        a.movrr0(0x00, 0x48); a.movrr0(0x01, 0x49); a.jmp(ys)
        a.label(miss)
        a.ldw(0, SP_CZ + 4 * e + 2); _load16_ir0(a, 0x00, 0x01); a.cal("LOG")
        a.movrr(0x4C, 0x02); a.movrr(0x4D, 0x03)
        a.ld(0x42, LFOC & 0xFF); a.ld(0x43, LFOC >> 8); a.subm(0x42, 0x02, 2)
        a.ldw(0, SP_CZ + 4 * e); _load16_ir0(a, 0x00, 0x01); a.cal("PROJX")
        _set_ir0(a, 0x2C, 0x2D); a.sbw(0, 1)
        a.movrr(0x48, 0x00); a.movrr(0x49, 0x01); b1(a, 0x4A, 0x4C); b1(a, 0x4B, 0x4D)
        a.stm(0x48, 0x4B, ireg=0, bank1=True)              # VX: X, log z
        a.label(ys); a.label(f"SD_Y{e}")                   # (profiling: end e's Ys from LH)
        a.ldw(2, (SP_X0 if e else SP_X1) - 1); _store16_iz(a, 0x00, 0x01)   # (end e → slot 1 - e)
        a.ldw(1, SP_HTS + 4 * e); a.ldw(2, SP_Y0 + 8 * (1 - e) - 1)
        ydone = L("yd")
        for i in range(4):
            if i == 2:                                     # F_SAME: the far lines are the own lines
                yf = L("yf"); ld8(a, 0x56, SP_FF); a.an(0x56, F_SAME); a.jmp(yf, cc="NZ", neg=True)
                for r in (0x6C, 0x6D, 0x6E, 0x6F): a.st_inc(r, 2)
                a.jmp(ydone); a.label(yf)
            a.ldm(0x4E, 0x4E, ireg=1, bank1=True)          # height index
            _idx_times_4_b0(a, 0x4E, 0x1E, 0x1F); a.ad(0x1F, LH >> 8); _set_ir0(a, 0x1E, 0x1F)
            a.ldm(0x48, 0x4A, ireg=0, bank1=True)          # log|E - 16 h|, sign
            a.movrr0(0x02, 0x48); a.movrr0(0x03, 0x49); a.addm0(0x02, 0x42, 2); b1(a, 0x5F, 0x4A)
            a.cal("PROJYE")
            _store16_iz(a, 0x00, 0x01)
            if i < 2: a.movrr(0x6C + 2 * i, 0x00); a.movrr(0x6D + 2 * i, 0x01)
        a.label(ydone); a.jmp(done)

        a.label(slow); a.label(f"SD_C{e}")                 # (profiling: end e clipped)
        a.ldw(0, SP_CZ + 4 * e + 2); _load16_ir0(a, 0x00, 0x01); a.cal("LOG")
        a.ld(0x42, LFOC & 0xFF); a.ld(0x43, LFOC >> 8); a.subm(0x42, 0x02, 2)   # $42,$43 = LFOC - lz
        a.ldw(0, SP_CZ + 4 * e); _load16_ir0(a, 0x00, 0x01); a.cal("PROJX")
        a.ldw(2, (SP_X0 if e else SP_X1) - 1); _store16_iz(a, 0x00, 0x01)
        a.ldw(1, SP_H + 8 * e)                             # 16 h (HPREP; clipped)
        a.ldw(2, SP_Y0 + 8 * (1 - e) - 1)
        ydone = L("yd")
        for i in range(4):
            if i == 2:
                yf = L("yf"); ld8(a, 0x56, SP_FF); a.an(0x56, F_SAME); a.jmp(yf, cc="NZ", neg=True)
                for r in (0x6C, 0x6D, 0x6E, 0x6F): a.st_inc(r, 2)
                a.jmp(ydone); a.label(yf)
            a.ldm(0x4C, 0x4D, ireg=1, bank1=True)
            a.movrr0(0x00, 0x4C); a.movrr0(0x01, 0x4D)
            mov16(a, 0x26, EYH); sub16(a, 0x26, 0x00)
            mov16(a, 0x00, 0x26)
            a.cal("PROJY")
            _store16_iz(a, 0x00, 0x01)
            if i < 2: a.movrr(0x6C + 2 * i, 0x00); a.movrr(0x6D + 2 * i, 0x01)
        a.label(ydone)
        a.label(done)

    # --- 7. (No swap: a side facing the eye projects right to left, so end 0 went to slot 1 and end 1 to slot 0;
    #     the rare reversed one, edge-on, has no columns: the column test below rejects it.) ---
    a.label("SD_COLS")                                      # (profiling)
    # --- 8. Columns: those whose centre 16k+8 lies in [X0, X1), on screen; none → reject ---
    a.ldw(0, SP_X0)
    _load16_ir0(a, 0x08, 0x09)                             # X0
    _load16_ir0(a, 0x0A, 0x0B)                             # X1
    mov16(a, 0x26, 0x08); ld16(a, 0x1E, 16 * FI.W - 7); sub16(a, 0x26, 0x1E)
    N.isneg(a, 0x26); a.jmp(fail, cc="NZ", neg=True)       # X0 >= 1529 → first centre right of the screen
    mov16(a, 0x26, 0x0A); ld16(a, 0x1E, 9); sub16(a, 0x26, 0x1E)
    N.isneg(a, 0x26); a.jmp(fail, cc="NZ")                 # X1 < 9 → last centre left of the screen
    _x_to_col(a, 0x08, 0x09, 7, 0x08)                      # k_lo
    _x_to_col(a, 0x0A, 0x0B, -9, 0x0A)                     # k_hi
    a.movrr(0x57, 0x0A); a.subrr(0x57, 0x08); a.jmp(fail, cc="C")   # k_hi < k_lo → between centres
    a.movrr(0x48, 0x08); a.movrr(0x49, 0x0A); st_ptr(a, 0x48, SP_KC)   # (for DRAWSIDE, DRAWPORTAL, WALK)

    # Visible — set carry
    a.stc()
    a.rtn()

    # Reject
    a.label(fail); a.label("SD_FAIL")
    a.clc()
    a.rtn()


def emit_nclip(a):
    """HPREP: SP_H[j] = 16 HTS[SP_HTS[j]], j = 0..7.
    LRP: bank-0 $10:$11 += ($12:$13 - $10:$11) f, f from LTF (log2, 8.8) and LTS (its sign), by LOG/EXP.
    NCL0 / NCL1: the end nearer than NEAR moves to z = NEAR along the side: c and its four 16 h by
    (NEAR - z_e) / (z_o - z_e), as freezoneint.py's project()."""
    a.label("HPREP")
    hgo = L("hg"); ld8(a, 0x56, SP_HP); a.an(0x56, 0xFF); a.jmp(hgo, cc="NZ", neg=True); a.rtn()
    a.label(hgo); a.ld(0x56, 1); st8(a, 0x56, SP_HP)
    a.ldw(1, SP_HTS); a.ldw(2, SP_H - 1); a.ld(0x4E, 8)
    lp = L("hp"); a.label(lp)
    a.ldm(0x48, 0x48, ireg=1, bank1=True)
    a.movrr0(0x1E, 0x48); a.ld0(0x1F, 0)
    a.movrr(0x57, 0x1E); a.biu(0x57); a.movrr0(0x1E, 0x57)
    a.ad(0x1F, HTS >> 8)
    _set_ir0(a, 0x1E, 0x1F)
    a.ldm(0x4C, 0x4D, ireg=0, bank1=True)
    a.shl16(0x4C, 0x4D, 4)
    a.stm(0x4C, 0x4D, ireg=2, bank1=True)
    a.sb(0x4E, 1); a.jmp(lp, cc="NZ")
    a.rtn()

    a.label("LRP")
    mov16(a, 0x00, 0x12); sub16(a, 0x00, 0x10)            # o - b
    nz = L("lz"); test8(a, 0x00); a.jmp(nz, cc="NZ"); test8(a, 0x01); a.jmp(nz, cc="NZ"); a.rtn()
    a.label(nz)
    a.cal("LOGPOS")                                        # log|o - b|, sign → $5F
    ld_ptr(a, 0x4A, LTF); a.addm0(0x02, 0x4A, 2)
    a.cal("EXP")
    ld8(a, 0x48, LTS); a.movrr0(0x1C, 0x48); b1(a, 0x4F, 0x5F); a.xorrr(0x4F, 0x1C)
    sk = L("ls"); a.an(0x4F, 0xFF); a.jmp(sk, cc="NZ", neg=True); N.neg16(a, 0x00); a.label(sk)
    add16(a, 0x10, 0x00)
    a.rtn()

    for e in (0, 1):
        o = 1 - e; ze, zo = SP_CZ + 4 * e + 2, SP_CZ + 4 * o + 2
        a.label("NCL%d" % e)
        a.ldw(0, ze); a.ldm(0x48, 0x49, ireg=0, bank1=True)
        a.movrr0(0x1C, 0x48); a.movrr0(0x1D, 0x49)
        ld16(a, 0x00, FI.NEAR); sub16(a, 0x00, 0x1C)       # n = NEAR - z_e > 0
        a.cal("LOG"); a.movrr(0x4C, 0x02); a.movrr(0x4D, 0x03)
        a.ldw(0, zo); a.ldm(0x48, 0x49, ireg=0, bank1=True)
        a.movrr0(0x00, 0x48); a.movrr0(0x01, 0x49)
        a.ldw(0, ze); a.ldm(0x48, 0x49, ireg=0, bank1=True)
        a.movrr0(0x1C, 0x48); a.movrr0(0x1D, 0x49)
        sub16(a, 0x00, 0x1C)                               # d = z_o - z_e > 0
        a.cal("LOG")
        b1(a, 0x4A, 0x4C); b1(a, 0x4B, 0x4D); a.subm(0x4A, 0x02, 2)   # log n - log d
        st_ptr(a, 0x4A, LTF); a.ld(0x48, 0); st8(a, 0x48, LTS)
        a.cal("GCL%d" % e)                                 # c, z and the four 16 h
        a.ld(0x48, FI.NEAR); a.ld(0x49, 0); st_ptr(a, 0x48, ze)
        a.rtn()


def emit_guard(a):
    """GUARD: clip the side (SP_CZ, SP_H) to c <= 8 z and c >= -8 z (X within about 768 -+ 7680, far off
    the screen), moving the end beyond along the side as NCLx does; X then fits 16 bits. Perspective keeps
    the projected line, so nothing on screen changes. Carry set: the whole side is beyond one plane (off
    screen). GCL0 / GCL1: move end e by LTF toward the other end."""
    tabs = []
    for e in (0, 1):                                       # per value: its address, the other end's, address - 1
        o = 1 - e; tabs.append(a._here())
        for b_, o_ in [(SP_CZ + 4 * e + k, SP_CZ + 4 * o + k) for k in (0, 2)] + \
                      [(SP_H + 8 * e + 2 * i, SP_H + 8 * o + 2 * i) for i in range(4)]:
            for v in (b_, o_, b_ - 1): a.raw(v & 0xFF, v >> 8)
    for e in (0, 1):
        a.label("GCL%d" % e)
        a.cal("HPREP"); a.ld(0x56, 1); st8(a, 0x56, SP_CL + e)   # SP_H built; this end is not its vertex now
        a.ldw(1, tabs[e]); a.ld(0x6E, 6)                   # $6E: count (LRP leaves $6C..$6F alone)
        lp = L("gl"); a.label(lp)
        a.ldm(0x48, 0x4D, ireg=1, bank1=True)              # b, o, b - 1
        b1(a, 0x6C, 0x4C); b1(a, 0x6D, 0x4D)
        set_ireg(a, 0, 0x4A, 0x4B); a.ldm(0x4A, 0x4B, ireg=0, bank1=True)
        a.movrr0(0x12, 0x4A); a.movrr0(0x13, 0x4B)
        set_ireg(a, 0, 0x48, 0x49); a.ldm(0x48, 0x49, ireg=0, bank1=True)
        a.movrr0(0x10, 0x48); a.movrr0(0x11, 0x49)
        a.cal("LRP")
        set_ireg(a, 0, 0x6C, 0x6D); a.movrr(0x48, 0x10); a.movrr(0x49, 0x11)
        a.stm(0x48, 0x49, ireg=0, bank1=True)
        a.sb(0x6E, 1); a.jmp(lp, cc="NZ")
        a.rtn()

    a.label("GUARD")
    # Fast: no end clipped and both ends well inside (|c| >> 3 < z: then c/8 - z <= 0 and c/8 + z >= 0) → nothing
    full = L("gfu")
    ld_ptr(a, 0x48, SP_CL); b1(a, 0x56, 0x48); a.movrr0(0x1C, 0x49); a.orrr(0x56, 0x1C); a.an(0x56, 0xFF)
    a.jmp(full, cc="NZ")
    for e in (0, 1):
        a.ldw(0, SP_CZ + 4 * e); a.ldm(0x48, 0x4B, ireg=0, bank1=True)             # c, z
        a.movrr0(0x00, 0x48); a.movrr0(0x01, 0x49); a.movrr0(0x18, 0x4A); a.movrr0(0x19, 0x4B)
        ps = L("gps"); N.isneg(a, 0x00); a.jmp(ps, cc="NZ", neg=True); N.neg16(a, 0x00); a.label(ps)
        a.movrr(0x48, 0x00); a.movrr(0x49, 0x01)
        for _ in range(3): a.clc(); a.rod(0x49); a.rod(0x48)                        # |c| >> 3
        a.tsbm(0x48, 0x18, 2); a.jmp(full, cc="C", neg=True)                        # |c| >> 3 >= z → the full clip
    a.clc(); a.rtn()
    a.label(full)
    for right in (True, False):
        for e in (0, 1):                                   # u = c/8 - z (right), c/8 + z (left)
            a.ldw(0, SP_CZ + 4 * e); a.ldm(0x48, 0x49, ireg=0, bank1=True)
            for _ in range(3):
                b1(a, 0x4A, 0x49); a.biu(0x4A); a.rod(0x49); a.rod(0x48)   # arithmetic >> 1
            a.movrr0(0x00, 0x48); a.movrr0(0x01, 0x49)
            a.ldw(0, SP_CZ + 4 * e + 2); a.ldm(0x48, 0x49, ireg=0, bank1=True)
            a.movrr0(0x1C, 0x48); a.movrr0(0x1D, 0x49)
            (sub16 if right else add16)(a, 0x00, 0x1C)
            a.movrr(0x48, 0x00); a.movrr(0x49, 0x01); st_ptr(a, 0x48, GU + 2 * e)
            out, no = L("go"), L("gn")                     # beyond: u > 0 (right), u < 0 (left)
            a.ld(0x56, 0)
            if right:
                test8(a, 0x01, 0x80); a.jmp(no, cc="NZ")
                test8(a, 0x01); a.jmp(out, cc="NZ"); test8(a, 0x00); a.jmp(no, cc="NZ", neg=True)
            else:
                test8(a, 0x01, 0x80); a.jmp(no, cc="NZ", neg=True)
            a.label(out); a.ld(0x56, 1)
            a.label(no); st8(a, 0x56, GO + e)
        ld_ptr(a, 0x4C, GO)                                # $4C, $4D: ends beyond
        nb, e1, dn = L("gb"), L("g1"), L("gd")
        b1(a, 0x4E, 0x4C); a.movrr0(0x1C, 0x4D); a.andrr(0x4E, 0x1C)
        a.an(0x4E, 0xFF); a.jmp(nb, cc="NZ", neg=True); a.stc(); a.rtn()   # both beyond → off screen
        a.label(nb)
        a.an(0x4C, 0xFF); a.jmp(e1, cc="NZ", neg=True)
        for e in (0, 1):
            if e == 1:
                a.label(e1); a.an(0x4D, 0xFF); a.jmp(dn, cc="NZ", neg=True)
            o = 1 - e                                      # f = u_e / (u_e - u_o), in (0, 1)
            ld_ptr(a, 0x48, GU + 2 * e); a.movrr0(0x00, 0x48); a.movrr0(0x01, 0x49)
            ld_ptr(a, 0x48, GU + 2 * o); a.movrr0(0x1C, 0x48); a.movrr0(0x1D, 0x49)
            sub16(a, 0x00, 0x1C); a.cal("LOGPOS")
            a.movrr(0x4C, 0x02); a.movrr(0x4D, 0x03)
            ld_ptr(a, 0x48, GU + 2 * e); a.movrr0(0x00, 0x48); a.movrr0(0x01, 0x49)
            a.cal("LOGPOS")
            b1(a, 0x4A, 0x4C); b1(a, 0x4B, 0x4D); a.subm0(0x02, 0x4A, 2)   # LTF = log|u_e| - log|u_e - u_o|
            a.movrr(0x48, 0x02); a.movrr(0x49, 0x03); st_ptr(a, 0x48, LTF)
            a.ld(0x48, 0); st8(a, 0x48, LTS)
            a.cal("GCL%d" % e)
            if e == 0: a.jmp(dn)
        a.label(dn)
    a.clc(); a.rtn()


def emit_logpos(a):
    """LOGPOS: LOG of unsigned 16-bit in bank-0 $00,$01 → $02 (frac), $03 (int).
    Wrapper: sets sign flag in bank-1 FA ($5F) and takes abs before calling LOG."""
    a.label("LOGPOS")
    a.ld(0x5F, 0)
    sk = L("lp"); N.isneg(a, 0x00); a.jmp(sk, cc="NZ", neg=True)
    a.ld(0x5F, 1); N.neg16(a, 0x00)
    a.label(sk)
    a.cal("LOG")
    a.rtn()


def emit_proj_x(a):
    """PROJX: bank-0 $00,$01 = c (signed), $02,$03 = LFOC - lz.
    Result: bank-0 $00,$01 = 768 + FOC*c/z (signed 16-bit screen X in 1/16 pixel)."""
    a.label("PROJX")
    a.cal("LOGPOS")                                        # LOG(|c|) → $02,$03; sign in $5F
    # $02,$03 += saved (LFOC - lz) from bank-1 $42,$43
    a.addm0(0x02, 0x42, 2)
    a.cal("EXP")                                           # → $00,$01
    # apply sign: 768 ± result
    ld16(a, 0x26, 768)                                     # $26,$27 = 768
    sk = L("px"); a.an(0x5F, 0xFF); a.jmp(sk, cc="NZ")
    add16(a, 0x26, 0x00); mov16(a, 0x00, 0x26); a.rtn()
    a.label(sk)
    sub16(a, 0x26, 0x00); mov16(a, 0x00, 0x26); a.rtn()


def emit_proj_y(a):
    """PROJY: bank-0 $00,$01 = E - 16*h (signed), bank-1 $42,$43 = LFOC - lz.
    Result: bank-0 $00,$01 = 128 + FOC*(E-16h)/z / 4.
    Byte-scale Y: 0-255 for 64 rows at 4 subpixels each, center 128."""
    a.label("PROJY")
    a.cal("LOGPOS")
    a.addm0(0x02, 0x42, 2)
    a.label("PROJYE")                                      # (from a cached log: $02,$03 = log total, $5F = sign)
    a.cal("EXP")
    # Shift EXP result right by 2: $00:$01 >>= 2 (unsigned)
    a.movrr(0x56, 0x00); a.movrr(0x57, 0x01)
    for _ in range(2):
        a.clc(); a.rod(0x57); a.rod(0x56)                  # (rod: rotate right through carry, hi first)
    a.movrr0(0x00, 0x56); a.movrr0(0x01, 0x57)
    ld16(a, 0x26, 128)
    sk = L("py"); a.an(0x5F, 0xFF); a.jmp(sk, cc="NZ")
    add16(a, 0x26, 0x00); mov16(a, 0x00, 0x26); a.rtn()
    a.label(sk)
    sub16(a, 0x26, 0x00); mov16(a, 0x00, 0x26); a.rtn()


N.QSQ = 0x5600       # quarter-square tables (4 pages = 1024 bytes) in RAM
RAMBUF = 0x7000      # scratch output for tests


def rom_tables(labels):
    # LOGM, EXPM from N.tables() (skip N.SINT — we have our own 1024-byte SIN table)
    blobs = [(a, b) for a, b in N.tables() if a != N.SINT]
    blobs += N.log_tables(labels) + N.exp_tables(labels)
    return blobs


def pose_bytes(poses):
    data = bytearray()
    for px, py, a, E in poses:
        for v in (px, py, a, E):
            data += (int(v) & 0xFFFF).to_bytes(2, "little")
    return bytes(data)


# ================================================================ rendering assembly
# Adapted from zonewalknative.py (commit 2936a43): RT/RTR, BT, FACE, OPEN, finish.
# The band-XOR fill writes straight to LCD with no prefix table.

def b1(a, dst_b1, src_b1):
    """Copy bank-1 → bank-1 via bank-0 bounce."""
    a.movrr0(0x1D, src_b1); a.movrr(dst_b1, 0x1D)


def set_ireg(a, ireg, lo_b1, hi_b1):
    """Set an index register (0=I0, 1=IY, 2=IZ) from bank-1 pair."""
    base_lo = [0x38, 0x39, 0x3A][ireg]
    base_hi = [0x78, 0x79, 0x7A][ireg]
    a.movrr0(base_lo, lo_b1); b1(a, base_hi, hi_b1)


def ld_ptr(a, dst_b1_lo, adr):
    """Load a 2-byte RAM pointer into bank-1 pair dst:dst+1."""
    a.ldw(0, adr); a.ldm(dst_b1_lo, dst_b1_lo + 1, ireg=0, bank1=True)


def st_ptr(a, src_b1_lo, adr):
    """Store bank-1 pair to a 2-byte RAM address."""
    a.ldw(0, adr - 1); a.stm(src_b1_lo, src_b1_lo + 1, ireg=0, bank1=True)


def ld8(a, r, adr):
    """Load 1 bank-1 byte from RAM."""
    a.ldw(0, adr); a.ldm(r, r, ireg=0, bank1=True)


def st8(a, r, adr):
    """Store 1 bank-1 byte to RAM."""
    a.ldw(0, adr - 1); a.stm(r, r, ireg=0, bank1=True)


def emit_rt(a):
    """RT: toggle rows row(y $58) .. row(y $59) at column $74. BT: toggle row $58 at $74.
    Uses I0, bank-0 $06,$07,$1C, bank-1 $57,$5A..$5F."""
    a.label("RT")
    a.ldw(0, TPG); a.movrr0(0x06, 0x58); a.ld_ro(0x5A, 0x06, ireg=0)
    a.movrr0(0x06, 0x59); a.ld_ro(0x5B, 0x06, ireg=0)
    a.label("RTR")
    ok, df, lp, ls = L("ro"), L("rd"), L("rl"), L("rs")
    a.movrr0(0x1C, 0x5B); b1(a, 0x57, 0x5A); a.subrr(0x57, 0x1C)
    a.jmp("RT_x", cc="NZ", neg=True); a.jmp(ok, cc="C")
    b1(a, 0x57, 0x5A); b1(a, 0x5A, 0x5B); b1(a, 0x5B, 0x57)
    a.label(ok)
    a.ldw(0, TBT); a.movrr0(0x06, 0x5A); a.ld_ro(0x5C, 0x06, ireg=0)
    a.movrr0(0x07, 0x5B); a.ld_ro(0x5D, 0x07, ireg=0)
    a.ldw(0, TBT + 0x80); a.ld_ro(0x5E, 0x06, ireg=0); a.ld_ro(0x5F, 0x07, ireg=0)
    a.movrr0(0x38, 0x74); b1(a, 0x78, 0x5E)
    def xm(m):
        a.movrr0(0x1C, m); a.ld_dec(0x57, 0); a.xorrr(0x57, 0x1C); a.st_inc(0x57, 0)
    a.movrr0(0x1C, 0x5F); b1(a, 0x57, 0x5E); a.subrr(0x57, 0x1C); a.jmp(df, cc="NZ")
    a.movrr0(0x1C, 0x5D); a.xorrr(0x5C, 0x1C); xm(0x5C); a.rtn()
    a.label(df); xm(0x5C)
    a.label(lp); a.sb(0x78, 0xFF)
    a.movrr0(0x1C, 0x5F); b1(a, 0x57, 0x78); a.subrr(0x57, 0x1C); a.jmp(ls, cc="NZ", neg=True)
    a.ld_dec(0x57, 0); a.xr(0x57, 0xFF); a.st_inc(0x57, 0); a.jmp(lp)
    a.label(ls); b1(a, 0x57, 0x5F); a.xr(0x57, BM + 8); a.jmp("RT_x", cc="NZ", neg=True)
    a.xr(0x5D, 0xFF); xm(0x5D)
    a.label("RT_x"); a.rtn()

    a.label("BT")
    a.movrr0(0x06, 0x58)
    a.ldw(0, ROWPG); a.ld_ro(0x5A, 0x06, ireg=0)
    a.ldw(0, ROWBIT); a.ld_ro(0x5B, 0x06, ireg=0)
    b1(a, 0x78, 0x5A); a.movrr0(0x38, 0x74)
    a.ld_io(0x07, 0, 0); a.xorrr(0x5B, 0x07); a.movrr0(0x07, 0x5B); a.st_io(0x07, 0, 0)
    a.rtn()


def _x_to_col(a, x_lo, x_hi, offset, dst_b0):
    """Convert 16-bit X (bank-0 x_lo:x_hi) to column index with offset, result in bank-0 dst_b0.
    col = (X + offset) >> 4, clamped to 0..95."""
    mov16(a, 0x26, x_lo)
    if offset > 0: a.ad(0x26, offset); sk = L("xc"); a.jmp(sk, cc="C", neg=True); a.ad(0x27, 1); a.label(sk)
    elif offset < 0: a.ld0(0x1E, (-offset) & 0xFF); a.ld0(0x1F, 0); sub16(a, 0x26, 0x1E)
    # >>4 (rodm is rotate-through-carry, so mask hi byte afterwards)
    a.movrr(0x56, 0x26); a.movrr(0x57, 0x27)
    for _ in range(4): a.rodm(0x57, 0x56)
    a.an(0x57, 0x0F)                                            # clear wrapped bits
    a.movrr0(dst_b0, 0x56); a.movrr0(dst_b0 + 1, 0x57)
    # Clamp: if negative (bit 7 of original hi was set → after >>4, bit 3 of $57)
    # check sign of original value via $27 (preserved, not shifted)
    sk = L("xd"); a.movrr(0x5E, 0x27); a.an(0x5E, 0x80)
    a.jmp(sk + "n", cc="NZ", neg=True)                         # bit 7 clear → non-negative
    a.ld0(dst_b0, 0); a.ld0(dst_b0 + 1, 0); a.jmp(sk)         # negative → 0
    a.label(sk + "n"); a.an(0x57, 0xFF)
    a.jmp(sk + "c", cc="NZ", neg=True)                           # hi == 0 → check lo
    a.ld0(dst_b0, 95); a.jmp(sk)                                # hi != 0 → cap 95
    a.label(sk + "c")
    b1(a, 0x5E, 0x56); a.sb(0x5E, 96)                           # lo - 96 (sb: carry SET = borrow)
    a.jmp(sk, cc="C")                                            # carry set → lo < 96 → ok
    a.ld0(dst_b0, 95)                                            # carry clear → lo >= 96 → cap 95
    a.label(sk)


def emit_div16(a):
    """EDIV: unsigned 16-bit / 8-bit floor divide.
    Input: bank-1 $4A:$4B = dividend (unsigned 16-bit), bank-0 $08 = divisor (> 0).
    Output: bank-0 $10:$11 = quotient, $12 = remainder.
    Uses: bank-1 $4C, $4D, $57."""
    a.label("EDIV")
    # Shift-and-subtract: 16 iterations, or 8 when the dividend's high byte is below the divisor (q < 256):
    # then the high byte is the remainder to start from and only the low byte's bits are shifted in.
    # Remainder in $4C (single byte since divisor < 128), quotient builds in $4A:$4B
    a.ld(0x4C, 0); a.ld(0x57, 16)
    full = L("dvf")
    b1(a, 0x56, 0x4B); a.subrr(0x56, 0x08); a.jmp(full, cc="C", neg=True)   # hi >= divisor
    b1(a, 0x4C, 0x4B); b1(a, 0x4B, 0x4A); a.ld(0x4A, 0); a.ld(0x57, 8)
    a.label(full)
    a.label("ED_dv")
    # Shift dividend left, MSB into remainder
    a.clc(); a.biu(0x4A); a.rou(0x4B); a.rou(0x4C)
    # remainder >= divisor?
    b1(a, 0x4D, 0x4C); a.subrr(0x4D, 0x08)                     # remainder_copy -= divisor
    sk = L("dvs"); a.jmp(sk, cc="C")                          # carry = borrow → remainder < divisor → skip
    b1(a, 0x4C, 0x4D); a.xr(0x4A, 1)                        # remainder -= divisor, set bit
    a.label(sk); a.sb(0x57, 1); a.jmp("ED_dv", cc="NZ")
    a.movrr0(0x10, 0x4A); a.movrr0(0x11, 0x4B); a.movrr0(0x12, 0x4C)
    a.rtn()


NCELL = 4                                 # EDGE's column cells per block (Duff)


def _duff(a, nxt, d, m=0):
    """EDGE's column cells (zonestepnative.py's emit_cells): 2 dc < 256 and the first column on the screen, so y,
    D and 2 r are bytes; no count or compare per column. D = 2 dc - 1 - f (bank-1 $60). A G cell adds q to y,
    stores it, takes 2 r from D: a borrow (f + 2 r >= 2 dc) goes to the H chain, whose cell adds q + 1 and
    stores, then adds 2 dc - 2 r to D: a carry (no step) goes back to G. The first block is entered
    NCELL - (n mod NCELL) in, after that cell's add (Duff); each chain's end counts blocks (bank-1 $6C).
    m = 0: both ends on the screen. Clamped (y is monotone, so it leaves the screen once): m = 1, 0 <= q < 255,
    the add's carry (past 255); m = 2, -256 < q < 0, the chains take |q| and |q| - 1, a borrow (above 0);
    from there every column is the clamp ($0A:$0B)."""
    if m == 2:                                                                          # |q|, |q| - 1
        a.ld(0x58, 0); a.subrr(0x58, 0x02); a.movrr0(0x02, 0x58); a.sb(0x58, 1); a.movrr0(0x04, 0x58)
    else:
        a.movrr(0x58, 0x02); a.sb(0x58, 0xFF); a.movrr0(0x04, 0x58)                   # q + 1
    a.movrr(0x57, 0x08); a.sb(0x57, 1); a.movrr0(0x1C, 0x60); a.subrr(0x57, 0x1C); b1(a, 0x60, 0x57)   # D
    a.movrr(0x58, 0x08); a.subrr(0x58, 0x00); a.movrr0(0x05, 0x58)                     # 2 dc - 2 r
    a.ld(0x57, 0); a.movrr0(0x1C, 0x6C); a.subrr(0x57, 0x1C); a.an(0x57, NCELL - 1)     # s: the entry cell
    a.sb(0x6C, (-(NCELL - 1)) & 0xFF); a.shr(0x6C, NCELL.bit_length() - 1)             # blocks
    G, H, E, X = (lambda k: f"DG{m}{d}_{k}"), (lambda k: f"DH{m}{d}_{k}"), (lambda k: f"DE{m}{d}_{k}"), (lambda k: f"DX{m}{d}_{k}")
    for k in range(1, NCELL):                                                           # dispatch on s
        b1(a, 0x58, 0x57); a.xr(0x58, k); a.jmp(E(k), cc="NZ", neg=True)
    a.jmp(E(0))
    op = a.subrr if m == 2 else a.addrr
    for k in range(NCELL):
        a.label(G(k)); op(0x62, 0x02)
        if m: a.jmp(X(k), cc="C")
        a.label(E(k)); a.stm(0x62, 0x63, ireg=2, bank1=True); nxt(); a.subrr(0x60, 0x00); a.jmp(H(k + 1), cc="C")
    a.label(G(NCELL)); a.sb(0x6C, 1); a.jmp(G(0), cc="NZ"); a.jmp("EDGE_z")
    for k in range(NCELL):
        a.label(H(k)); op(0x62, 0x04)
        if m: a.jmp(X(k), cc="C")
        a.stm(0x62, 0x63, ireg=2, bank1=True); nxt(); a.addrr(0x60, 0x05); a.jmp(G(k + 1), cc="C")
    a.label(H(NCELL)); a.sb(0x6C, 1); a.jmp(H(0), cc="NZ"); a.jmp("EDGE_z")
    if m:                                       # off the screen at cell k: NCELL - k + NCELL (blocks - 1) columns
        xf = f"DXF{m}{d}"
        for k in range(NCELL): a.label(X(k)); a.ld(0x57, NCELL - k); a.jmp(xf)
        a.label(xf); b1(a, 0x58, 0x6C); a.sb(0x58, 1); a.shl(0x58, NCELL.bit_length() - 1)
        a.movrr0(0x1C, 0x57); a.addrr(0x58, 0x1C)
        a.label(xf + "l"); a.stm(0x0A, 0x0B, ireg=2, bank1=False); nxt(); a.sb(0x58, 1); a.jmp(xf + "l", cc="NZ")
        a.jmp("EDGE_z")


def emit_edge(a):
    """EDGE: a line's y at each of the side's on-screen columns, by Bresenham over the side's whole column span
    (zonestepnative.py's EDGE, its ends snapped to column edges): y at column A + k is ya + floor((2k + 1) dy / 2 dc),
    A..B the side's columns unclamped (ECOLS: dc = B - A + 1, SEDC; SEM = 1: starts left of the screen and ends
    on it, drawn from the right end backwards, dy negated: no divide or correction for the cut-off end).
    Input: bank-0 $22:$23 = ya, $26:$27 = yb (16-bit signed, quarter pixels); I2 = the first column's slot - 1
    (column $74, or $75 drawn backwards); columns $74..$75. Writes 2 bytes per column, 4-byte stride.
    - both ends off the same side of the screen → constant fill
    - shallow (|dy| < dc) → q = 0 or -1, no divide; steep → q by subtraction when small, else EDIV
    - both ends on the screen → the column cells (2 dc < 256: _duff) or the 8-bit loop, else the clamped loop
    Loop regs: bank-0 $00:$01 = 2r, $02:$03 = q (signed), $08:$09 = 2dc; bank-1 $62:$63 y, $60:$61 frac, $6C count."""
    a.label("EDGE")                                           # (the side's dc $18:$19, n $6D, mode $6E: ECOLS)
    off = L("eOff"); fill = L("eFill")
    a.label("EG_BK")                                    # (profiling)
    # backwards: start at yb, dy negated
    fw = L("efw"); a.an(0x6E, 0xFF); a.jmp(fw, cc="NZ", neg=True)
    mov16(a, 0x1C, 0x22); mov16(a, 0x22, 0x26); mov16(a, 0x26, 0x1C)
    a.label(fw)

    a.label("EG_ON")                                    # (profiling)
    # Both ends on screen? ($1B: 0 = need clamps, 1 = both on screen)
    a.ld0(0x1B, 0)
    test8(a, 0x23); sk = L("ec"); a.jmp(sk, cc="NZ")        # ya hi != 0 → off screen
    test8(a, 0x27); a.jmp(sk, cc="NZ")                       # yb hi != 0 → off screen
    a.ld0(0x1B, 1)
    a.jmp(off)                                                # both on the screen: not both off one side
    a.label(sk)

    a.label("EG_OFF")                                    # (profiling)
    # Both above (ya < 0 and yb < 0) or both below (ya > 255 and yb > 255)?

    test8(a, 0x23, 0x80); a.jmp(off + "b", cc="NZ", neg=True)
    test8(a, 0x27, 0x80); a.jmp(off, cc="NZ", neg=True)
    a.ld0(0x0A, 0); a.ld0(0x0B, 0xFF); a.jmp(fill)          # above: (0, $FF)
    a.label(off + "b")
    test8(a, 0x23); a.jmp(off, cc="NZ", neg=True)
    test8(a, 0x27, 0x80); a.jmp(off, cc="NZ")
    test8(a, 0x27); a.jmp(off, cc="NZ", neg=True)
    a.ld0(0x0A, 0xFF); a.ld0(0x0B, 1)                       # below: ($FF, 1)
    a.label(fill)
    b1(a, 0x6C, 0x6D)                                         # count = n
    bf = L("efb"); a.an(0x6E, 0xFF); a.jmp(bf, cc="NZ")
    a.label(fill + "l")
    a.stm(0x0A, 0x0B, ireg=2, bank1=False); a.adw(2, 2)
    a.sb(0x6C, 1); a.jmp(fill + "l", cc="NZ"); a.jmp("EDGE_z")
    a.label(bf)
    a.stm(0x0A, 0x0B, ireg=2, bank1=False); a.sbw(2, 6)
    a.sb(0x6C, 1); a.jmp(bf, cc="NZ"); a.jmp("EDGE_z")
    a.label(off)

    a.label("EG_DY")                                    # (profiling)
    # dy = yb - ya
    a.movrr(0x42, 0x26); a.movrr(0x43, 0x27)
    a.subm(0x42, 0x22, 2)                                   # dy lo:hi → b1 $42:$43

    # |dy| and sign → bank-1 $40:$41 = |dy|, bank-0 $16 = sign (0=pos, FF=neg)
    b1(a, 0x40, 0x42); b1(a, 0x41, 0x43)
    a.ld0(0x16, 0)
    a.bit_i(0x41, 0x80); sk = L("sg"); a.jmp(sk, cc="NZ")
    a.ld0(0x16, 0xFF); a.inv(0x40); a.inv(0x41)
    a.sb(0x40, 0xFF); a.jmp(sk, cc="C"); a.sb(0x41, 0xFF)   # +1 to complete negate
    a.label(sk)

    a.label("EG_SH")                                    # (profiling)
    # Shallow edge? |dy| < dc → q = 0, r = |dy| (positive dy) or q = -1, r = dc - |dy| (negative dy)
    a.tsbm(0x40, 0x18, 2)                                   # |dy| >= dc?
    dv = L("eDiv"); a.jmp(dv, cc="C", neg=True)              # yes → steep
    sh = L("eSh")
    a.an0(0x16, 0xFF); sk = L("sn"); a.jmp(sk, cc="NZ", neg=True)
    # Negative shallow: q = -1, r = dc - |dy| (16-bit: dc can pass 255)
    a.ld0(0x02, 0xFF); a.ld0(0x03, 0xFF)
    a.movrr(0x44, 0x18); a.movrr(0x45, 0x19); a.movrr0(0x1C, 0x40); a.movrr0(0x1D, 0x41); a.subm(0x44, 0x1C, 2)
    a.movrr0(0x00, 0x44); a.movrr0(0x01, 0x45)
    a.jmp(sh)
    a.label(sk)
    a.ld0(0x02, 0); a.ld0(0x03, 0)                          # positive shallow: q = 0, r = |dy|
    a.movrr0(0x00, 0x40); a.movrr0(0x01, 0x41)
    a.jmp(sh)

    a.label("EG_ST")                                    # (profiling)
    # Steep: q, r = divmod(|dy|, dc) (unsigned) → bank-1 q $4A:$4B, r $40:$41. By subtraction when q is small
    # (|dy| < 256 with dc >= 8: q < 32), or dc >= 128 (EDIV's remainder is a byte: divisor < 128); else EDIV.
    a.label(dv)
    sub, qd = L("eSb"), L("eQd")
    test8(a, 0x19); a.jmp(sub, cc="NZ")                      # dc > 255
    test8(a, 0x18, 0x80); a.jmp(sub, cc="NZ")                # dc >= 128
    b1(a, 0x56, 0x41); a.an(0x56, 0xFF); a.jmp(sub + "d", cc="NZ")   # |dy| > 255 → EDIV
    a.movrr(0x56, 0x18); a.sb(0x56, 8); a.jmp(sub, cc="C", neg=True) # dc >= 8 → subtraction
    a.label(sub + "d")
    b1(a, 0x4A, 0x40); b1(a, 0x4B, 0x41)                    # dividend
    a.movrr(0x56, 0x18); a.movrr0(0x08, 0x56)                # divisor = dc (EDIV's $08)
    a.cal("EDIV")                                             # q → $10:$11, r → $12
    a.movrr(0x4A, 0x10); a.movrr(0x4B, 0x11); a.movrr(0x40, 0x12); a.ld(0x41, 0)
    a.movrr(0x56, 0x18); a.movrr(0x57, 0x19); a.clc(); a.biu(0x56); a.rou(0x57)   # 2 dc again (EDIV took $08)
    a.movrr0(0x08, 0x56); a.movrr0(0x09, 0x57); a.jmp(qd)
    a.label(sub)
    a.ld(0x4A, 0); a.ld(0x4B, 0)
    sl = L("esl"); a.label(sl)
    a.subm(0x40, 0x18, 2); a.sb(0x4A, 0xFF); a.jmp(sl + "c", cc="C"); a.sb(0x4B, 0xFF)
    a.label(sl + "c"); a.tsbm(0x40, 0x18, 2); a.jmp(sl, cc="C", neg=True)   # while r >= dc
    a.label(qd)
    # negative dy: floor: r > 0 → q + 1, r = dc - r; then q = -q
    ps = L("eps"); a.an0(0x16, 0xFF); a.jmp(ps, cc="NZ", neg=True)
    rz = L("erz"); b1(a, 0x56, 0x40); a.movrr0(0x1C, 0x41); a.orrr(0x56, 0x1C); a.an(0x56, 0xFF); a.jmp(rz, cc="NZ", neg=True)
    a.sb(0x4A, 0xFF); a.jmp(rz + "c", cc="C"); a.sb(0x4B, 0xFF)
    a.label(rz + "c")
    a.movrr(0x44, 0x18); a.movrr(0x45, 0x19); a.movrr0(0x1C, 0x40); a.movrr0(0x1D, 0x41); a.subm(0x44, 0x1C, 2)
    b1(a, 0x40, 0x44); b1(a, 0x41, 0x45)
    a.label(rz)
    a.ld(0x46, 0); a.ld(0x47, 0); a.movrr0(0x1E, 0x4A); a.movrr0(0x1F, 0x4B); a.subm(0x46, 0x1E, 2)
    b1(a, 0x4A, 0x46); b1(a, 0x4B, 0x47)
    a.label(ps)
    a.movrr0(0x02, 0x4A); a.movrr0(0x03, 0x4B); a.movrr0(0x00, 0x40); a.movrr0(0x01, 0x41)

    a.label("EG_Y0")                                    # (profiling)
    a.label(sh)
    # First column: y0 = ya + (q >> 1), f0 = r (+ dc if q is odd)
    a.movrr(0x60, 0x00); a.movrr(0x61, 0x01)                # f = r
    test8(a, 0x02, 1); sk = L("qo"); a.jmp(sk, cc="NZ", neg=True)
    a.addm(0x60, 0x18, 2)
    a.label(sk)
    a.movrr(0x62, 0x02); a.movrr(0x63, 0x03)
    a.movrr(0x42, 0x03); a.biu(0x42)                        # sign bit into carry
    a.rod(0x63); a.rod(0x62)                                  # q >> 1 (arithmetic)
    a.addm(0x62, 0x22, 2)                                    # y0 = ya + q/2
    a.label("EG_2R")                                    # (profiling)
    # 2r, 2dc
    a.movrr(0x56, 0x00); a.movrr(0x57, 0x01)
    a.clc(); a.biu(0x56); a.rou(0x57)
    a.movrr0(0x00, 0x56); a.movrr0(0x01, 0x57)
    # (2 dc: bank-0 $08:$09, from ECOLS)
    b1(a, 0x6C, 0x6D)                                        # count = n
    bk = L("ebk"); a.an(0x6E, 0xFF); a.jmp(bk, cc="NZ")
    for d in (0, 1):
        if d: a.label(bk)
        nxt = (lambda: a.adw(2, 2)) if d == 0 else (lambda: a.sbw(2, 6))
        fl, cl, s_ = L("efl"), L("ecl"), L("es")
        test8(a, 0x1B, 1); a.jmp(s_, cc="NZ", neg=True)
        test8(a, 0x09); a.jmp(fl, cc="NZ")                    # 2 dc > 255: the counted loop
        _duff(a, nxt, d)
        # on screen: y a byte in $62, $63 = 0
        a.label(fl)
        a.stm(0x62, 0x63, ireg=2, bank1=True); nxt()
        a.addrr(0x62, 0x02)                                   # y += q (8-bit)
        a.addm(0x60, 0x00, 2)
        a.tsbm(0x60, 0x08, 2); sk = L("fn"); a.jmp(sk, cc="C")
        a.subm(0x60, 0x08, 2); a.sb(0x62, 0xFF)
        a.label(sk); a.sb(0x6C, 1); a.jmp(fl, cc="NZ"); a.jmp("EDGE_z")
        # clamped: y 16-bit in $62:$63
        a.label(s_)
        # the clamped cells: 2 dc < 256, the first column on the screen, |q| < 255 (q + 1 or |q| fits a byte)
        old, ng = L("eol"), L("eng")
        test8(a, 0x09); a.jmp(old, cc="NZ"); b1(a, 0x56, 0x63); a.an(0x56, 0xFF); a.jmp(old, cc="NZ")
        test8(a, 0x03, 0x80); a.jmp(ng, cc="NZ")
        test8(a, 0x03); a.jmp(old, cc="NZ"); a.movrr(0x56, 0x02); a.xr(0x56, 0xFF); a.jmp(old, cc="NZ", neg=True)
        a.ld0(0x0A, 0xFF); a.ld0(0x0B, 1); _duff(a, nxt, d, 1)                         # q >= 0: below
        a.label(ng)
        a.movrr(0x56, 0x03); a.xr(0x56, 0xFF); a.jmp(old, cc="NZ"); test8(a, 0x02); a.jmp(old, cc="NZ", neg=True)
        a.ld0(0x0A, 0); a.ld0(0x0B, 0xFF); _duff(a, nxt, d, 2)                         # q < 0: above
        a.label(old)
        a.ld0(0x0A, 0); a.ld0(0x0B, 0xFF)                   # above = (0, $FF)
        a.ld0(0x14, 0xFF); a.ld0(0x15, 1)                    # below = ($FF, 1)
        a.label(cl)
        lo = L("elo"); hi = L("ehi")
        a.an(0x63, 0xFF); a.jmp(hi + "t", cc="NZ")
        a.stm(0x62, 0x63, ireg=2, bank1=True); a.jmp(lo)
        a.label(hi + "t"); a.bit_i(0x63, 0x80); a.jmp(hi, cc="NZ")
        a.stm(0x0A, 0x0B, ireg=2, bank1=False); a.jmp(lo)
        a.label(hi); a.stm(0x14, 0x15, ireg=2, bank1=False)
        a.label(lo); nxt()
        a.addm(0x62, 0x02, 2)
        a.addm(0x60, 0x00, 2)
        a.tsbm(0x60, 0x08, 2); sk = L("cn"); a.jmp(sk, cc="C")
        a.subm(0x60, 0x08, 2)
        a.sb(0x62, 0xFF); a.jmp(sk, cc="C"); a.sb(0x63, 0xFF)
        a.label(sk); a.sb(0x6C, 1); a.jmp(cl, cc="NZ"); a.jmp("EDGE_z")

    a.label("EDGE_z"); a.rtn()


def emit_frame_start(a):
    """Clear bitmap and set up arena window."""
    a.label("FSTART")
    # Clear bitmap: 8 bands × 96 bytes = 768 bytes of zeros
    a.ldm_fill(0x48, 0x4F, 0)
    for b in range(8):
        a.ldw(2, ((BM + b) << 8) - 1); a.cal("ST96")
    # The root window: the whole screen, its lines the constants 0 and 255 (RCONST)
    a.ldw(2, ARENA - 1)
    a.ld(0x48, 1); a.ld(0x49, 0); a.ld(0x4A, FI.W - 1)
    a.ld(0x4B, RCONST & 0xFF); a.ld(0x4C, RCONST >> 8); a.ld(0x4D, (RCONST + 2) & 0xFF); a.ld(0x4E, (RCONST + 2) >> 8)
    a.stm(0x48, 0x4E, ireg=2, bank1=True)
    # LRUN: $FFFF (no wall) in every column
    a.ld(0x48, 0xFF)
    for k in range(1, 8): b1(a, 0x48 + k, 0x48)
    a.ldw(2, LRUN - 1); a.cal("ST96"); a.cal("ST96")
    # CW = the root window, depth 0; AWPT just past it
    a.ld(0x40, ARENA & 0xFF); a.ld(0x41, ARENA >> 8); st_ptr(a, 0x40, CW)
    awpt_init = ARENA + 7
    a.ld(0x40, awpt_init & 0xFF); a.ld(0x41, awpt_init >> 8); st_ptr(a, 0x40, AWPT)
    a.rtn()
    a.label("ST96")                                         # 96 bytes of $48..$4F from IZ + 1
    for _ in range(12): a.stm(0x48, 0x4F, ireg=2, bank1=True)
    a.rtn()


def emit_finish(a):
    """Band-XOR fill straight to LCD (no prefix table). From zonewalknative.py."""
    import drawkernel as DK
    a.label("FINISH")
    a.ld(0x5E, BM)                              # each band (page $5E): XOR along the row (differences → pixels)
    bl = L("lb"); a.label(bl)
    a.ld0(0x39, 0); b1(a, 0x79, 0x5E)           # IY = read
    a.ld0(0x38, 0xFF); b1(a, 0x56, 0x5E); a.sb(0x56, 1); b1(a, 0x78, 0x56)   # IX = write - 1 (stm pre-inc)
    a.ld(0x47, 12); a.ld0(0x1D, 0x00)
    g = L("lc"); a.label(g)
    a.ldm(0x48, 0x4F, ireg=1, bank1=True); a.xorrr(0x48, 0x1D)
    for k in range(1, 8): a.movrr0(0x1D, 0x47 + k); a.xorrr(0x48 + k, 0x1D)
    a.movrr0(0x1D, 0x4F)
    a.stm(0x48, 0x4F, ireg=0, bank1=True)       # write back to bitmap RAM
    a.sb(0x47, 1); a.jmp(g, cc="NZ")
    a.sb(0x5E, 0xFF); b1(a, 0x56, 0x5E); a.xr(0x56, BM + 8); a.jmp(bl, cc="NZ")
    a.cal("CORNER")                             # corner lines, on the pixels
    for h in range(2):
        DK.gfx_cmd(a, h); a.ld(0x5E, BM + 4 * h)
        bl = L("lp"); a.label(bl)
        a.ld0(0x39, 0); b1(a, 0x79, 0x5E); a.ld(0x47, 12)
        g = L("lo"); a.label(g)
        a.ldm(0x48, 0x4F, ireg=1, bank1=True)
        a.stlem(0x48, 0x4F, DAT)                 # write to LCD
        a.sb(0x47, 1); a.jmp(g, cc="NZ")
        a.sb(0x5E, 0xFF); b1(a, 0x56, 0x5E); a.xr(0x56, BM + 4 * h + 4); a.jmp(bl, cc="NZ")
    a.rtn()


def emit_corner(a):
    """CORNER (on the finished pixels): where the last wall's run id changes between columns k - 1 and k
    (neither none), the rows both walls cover (LSPAN) go black in column k where both columns are white
    (freezoneint.py's corner lines).
    CREASE (from DRAWPORTAL, before EB2 becomes L/S): per even column of the opening in the window, flip the
    pixel of each crease row (two BT toggles: the bitmap holds differences until FINISH):
    freezoneint.py's six conditions, a line counting as in the window when top <= y < bot (and not above
    the screen). FLIP: the pixel of y (bank-1 $50) in column $4D."""
    a.label("CORNER")
    a.ld(0x4D, 1); a.ld(0x4F, 0)                           # k, k - 1
    a.ldw(0, LRUN); a.ldm(0x40, 0x41, ireg=0, bank1=True)  # run(0); I0 streams LRUN
    lp, nx, ch = L("cl"), L("cn"), L("cc")
    a.label(lp)
    a.ldm(0x42, 0x43, ireg=0, bank1=True)                  # run(k)
    b1(a, 0x56, 0x40); a.movrr0(0x1C, 0x42); a.xorrr(0x56, 0x1C); a.jmp(ch, cc="NZ")
    b1(a, 0x56, 0x41); a.movrr0(0x1C, 0x43); a.xorrr(0x56, 0x1C); a.jmp(nx, cc="NZ", neg=True)   # same run
    a.label(ch)
    for r in (0x40, 0x42):                                 # none ($FFFF) → no line
        b1(a, 0x56, r); a.movrr0(0x1C, r + 1); a.andrr(0x56, 0x1C); a.xr(0x56, 0xFF)
        a.jmp(nx, cc="NZ", neg=True)
    a.movrr(0x6C, 0x38); b1(a, 0x6D, 0x78)                 # keep the stream
    b1(a, 0x56, 0x4F); a.shl(0x56, 1); a.movrr0(0x38, 0x56)
    a.ld(0x78, LSPAN >> 8); a.ldm(0x44, 0x47, ireg=0, bank1=True)   # spans of k - 1, k
    _umax(a, 0x44, 0x46); _umin(a, 0x45, 0x47)            # rows [r0, r1)
    rl, rn, rd = L("cr"), L("cx"), L("ce")
    a.label(rl)
    a.movrr0(0x1C, 0x45); b1(a, 0x56, 0x44); a.subrr(0x56, 0x1C); a.jmp(rd, cc="C", neg=True)   # r0 >= r1 → done
    a.movrr0(0x06, 0x44)
    a.ldw(0, ROWPG); a.ld_ro(0x5A, 0x06, ireg=0)
    a.ldw(0, ROWBIT); a.ld_ro(0x5B, 0x06, ireg=0)
    b1(a, 0x78, 0x5A); a.movrr0(0x38, 0x4F)
    a.ldm(0x48, 0x49, ireg=0, bank1=True)                 # pixels of k - 1, k
    b1(a, 0x4A, 0x48); a.movrr0(0x1C, 0x49); a.andrr(0x4A, 0x1C); a.movrr0(0x1C, 0x5B); a.andrr(0x4A, 0x1C)
    a.an(0x4A, 0xFF); a.jmp(rn, cc="NZ", neg=True)        # not both white
    a.xorrr(0x49, 0x1C)                                    # black in column k
    b1(a, 0x78, 0x5A); a.movrr0(0x38, 0x4F); a.stm(0x49, 0x49, ireg=0, bank1=True)   # (pre-increment: column k)
    a.label(rn); a.sb(0x44, 0xFF); a.jmp(rl)
    a.label(rd)
    a.movrr0(0x38, 0x6C); b1(a, 0x78, 0x6D)                # the stream again
    a.label(nx)
    b1(a, 0x40, 0x42); b1(a, 0x41, 0x43)
    a.sb(0x4F, 0xFF); a.sb(0x4D, 0xFF)
    b1(a, 0x56, 0x4D); a.sb(0x56, FI.W); a.jmp(lp, cc="C")
    a.rtn()

    a.label("FLIP")
    a.movrr0(0x06, 0x50); a.ldw(0, TPG); a.ld_ro(0x58, 0x06, ireg=0)
    ok = L("fo"); b1(a, 0x56, 0x58); a.sb(0x56, 64); a.jmp(ok, cc="C"); a.ld(0x58, 63); a.label(ok)
    b1(a, 0x74, 0x4D); a.cal("BT"); a.sb(0x74, 0xFF); a.cal("BT")
    a.rtn()

    a.label("CREASE")                                      # columns $74 .. $75; the window's top, bottom at $74:
    b1(a, 0x4D, 0x74)                                      # bank-1 $64:$65, $66:$67 (data pointers, stride 4)
    ev, go = L("kev"), L("kgo")                            # the even columns only
    b1(a, 0x56, 0x74); a.an(0x56, 1); a.jmp(ev, cc="NZ", neg=True)
    a.sb(0x4D, 0xFF)
    for r in (0x64, 0x66):
        sk = L("kp"); a.sb(r, 0xFC); a.jmp(sk, cc="C"); a.sb(r + 1, 0xFF); a.label(sk)
    a.label(ev)
    b1(a, 0x4C, 0x75); a.movrr0(0x1C, 0x4D); a.subrr(0x4C, 0x1C); a.jmp(go, cc="C", neg=True); a.rtn()
    a.label(go); a.shr(0x4C, 1); a.sb(0x4C, 0xFF)          # count
    b1(a, 0x74, 0x4D)
    _col_ptr(a, EB, 0x48); set_ireg(a, 1, 0x48, 0x49)
    _col_ptr(a, EB2, 0x48); set_ireg(a, 2, 0x48, 0x49)
    ld8(a, 0x4E, SP_RUN)                                   # an opening's fold bits
    lp, nx = L("kl"), L("kn")
    a.label(lp)
    a.ldm(0x40, 0x47, ireg=1, bank1=True)                  # yc, hi, yf, hi (and the next column's)
    a.ldm(0x48, 0x4B, ireg=2, bank1=True); a.adw(2, 4)     # ybc, hi, ybf, hi
    set_ireg(a, 0, 0x64, 0x65); a.ldm(0x58, 0x5F, ireg=0, bank1=True); a.movrr(0x64, 0x38); b1(a, 0x65, 0x78)   # top
    b1(a, 0x46, 0x58)
    set_ireg(a, 0, 0x66, 0x67); a.ldm(0x58, 0x5F, ireg=0, bank1=True); a.movrr(0x66, 0x38); b1(a, 0x67, 0x78)   # bot
    b1(a, 0x47, 0x58)
    YC, YF, YBC, YBF = 0x40, 0x42, 0x48, 0x4A
    def gt(x, y, no):                                      # x > y else → no
        a.movrr0(0x1C, x); b1(a, 0x56, y); a.subrr(0x56, 0x1C); a.jmp(no, cc="C", neg=True)
    def inw(y, no):                                        # top <= y < bot, not above the screen
        b1(a, 0x56, y + 1); a.xr(0x56, 0xFF); a.jmp(no, cc="NZ", neg=True)
        a.movrr0(0x1C, 0x46); b1(a, 0x56, y); a.subrr(0x56, 0x1C); a.jmp(no, cc="C")
        a.movrr0(0x1C, 0x47); b1(a, 0x56, y); a.subrr(0x56, 0x1C); a.jmp(no, cc="C", neg=True)
    def flip(y): b1(a, 0x50, y); a.cal("FLIP")
    n = L("k1"); gt(YBC, YC, n); gt(YF, YBC, n)            # a lintel's edge, seen from above
    b1(a, 0x56, YBC); a.sb(0x56, 128); a.jmp(n, cc="C"); inw(YBC, n); flip(YBC); a.label(n)
    n = L("k2"); gt(YBF, YF, n); inw(YF, n); flip(YF); a.label(n)          # a step down
    n = L("k3"); gt(YF, YBF, n); gt(YBF, YC, n)            # a step's top edge, seen from below
    b1(a, 0x56, YBF); a.sb(0x56, 129); a.jmp(n, cc="C", neg=True); inw(YBF, n); flip(YBF); a.label(n)
    n = L("k4"); gt(YC, YBC, n); inw(YC, n); flip(YC); a.label(n)          # the ceiling steps up
    for bit, y in ((1, YF), (2, YC)):                      # fold bits
        n = L("k5"); b1(a, 0x56, 0x4E); a.an(0x56, bit); a.jmp(n, cc="NZ", neg=True)
        inw(y, n); flip(y); a.label(n)
    a.label(nx)
    a.sb(0x4D, 0xFE); a.sb(0x4C, 1); a.jmp(lp, cc="NZ")
    a.rtn()


def _umax(a, d, s_):
    """Bank-1 d = max(d, s_) (unsigned bytes, s_ bank-1). Uses $1C, $56."""
    a.movrr0(0x1C, s_); b1(a, 0x56, d); a.subrr(0x56, 0x1C)
    sk = L("ux"); a.jmp(sk, cc="C", neg=True); b1(a, d, s_); a.label(sk)


def _umin(a, d, s_):
    """Bank-1 d = min(d, s_) (unsigned bytes, s_ bank-1). Uses $1C, $56."""
    a.movrr0(0x1C, s_); b1(a, 0x56, d); a.subrr(0x56, 0x1C)
    sk = L("un"); a.jmp(sk, cc="C"); b1(a, d, s_); a.label(sk)


def _side_cols(a, skip):
    """Columns of the projected side → bank-1 $74 (k_lo), $75 (k_hi), screen-clamped: SIDE's (SP_KC; never empty)."""
    ld_ptr(a, 0x74, SP_KC)


def _col_ptr(a, base, dst_b1):
    """Bank-1 dst:dst+1 = base + 4*col0 ($74); uses $56,$57, b0 $28,$29."""
    b1(a, 0x56, 0x74); a.ld(0x57, 0)
    a.shl16(0x56, 0x57, 2)                                    # col0 * 4
    a.movrr0(0x28, 0x56); a.movrr0(0x29, 0x57)
    a.ld(dst_b1, base & 0xFF); a.ld(dst_b1 + 1, base >> 8)
    a.addm(dst_b1, 0x28, 2)


def emit_ends(a):
    """ENDS2 / ENDS4: lines 0..1 / 0..3 of the side, from (X0, Y0[i]) - (X1, Y1[i]) to their y at the edges of
    the side's on-screen columns $74..$75 (EDGE samples column centres between those edges):
    SP_YA[i] = Y0 + dY (16 col0 - X0) / dX, SP_YB[i] = Y0 + dY (16 col1 + 16 - X0) / dX, by LOG/EXP."""
    for n in (2, 4):
        a.label("ENDS%d" % n); a.ld(0x56, n); st8(a, 0x56, ENDN)
        if n == 2: a.jmp("EN_c")
    a.label("EN_c")
    a.ldw(0, SP_X0)
    _load16_ir0(a, 0x08, 0x09)                             # X0
    _load16_ir0(a, 0x0A, 0x0B)                             # X1
    mov16(a, 0x00, 0x0A); sub16(a, 0x00, 0x08); a.cal("LOG")   # log dX (dX > 0)
    a.movrr(0x48, 0x02); a.movrr(0x49, 0x03); st_ptr(a, 0x48, LDX)
    # tA = 16 col0 - X0
    a.movrr0(0x00, 0x74); a.ld0(0x01, 0); _shift_left_4_b0(a, 0x00, 0x01); sub16(a, 0x00, 0x08)
    nz, dn = L("ea"), L("eb")
    test8(a, 0x00); a.jmp(nz, cc="NZ"); test8(a, 0x01); a.jmp(nz, cc="NZ")
    a.ld(0x48, 0); a.ld(0x49, 0x80); st_ptr(a, 0x48, LTA)  # tA = 0: y = Y0 (EXP of a negative: 0)
    a.ld(0x5F, 0); a.jmp(dn)
    a.label(nz)
    a.cal("LOGPOS")                                        # log|tA|, sign → $5F
    ld_ptr(a, 0x4A, LDX); a.subm0(0x02, 0x4A, 2)
    a.movrr(0x48, 0x02); a.movrr(0x49, 0x03); st_ptr(a, 0x48, LTA)
    a.label(dn); st8(a, 0x5F, SGNA)
    # tB = 16 col1 + 16 - X0 (> 0)
    a.movrr0(0x00, 0x75); a.ld0(0x01, 0); _shift_left_4_b0(a, 0x00, 0x01)
    ld16(a, 0x1E, 16); add16(a, 0x00, 0x1E); sub16(a, 0x00, 0x08)
    a.cal("LOG")
    ld_ptr(a, 0x4A, LDX); a.subm0(0x02, 0x4A, 2)
    a.movrr(0x48, 0x02); a.movrr(0x49, 0x03); st_ptr(a, 0x48, LTB)
    a.ld(0x56, 0); st8(a, 0x56, ENDI)
    lp = L("enl"); a.label(lp)                             # line i: 2 i in ENDI
    ld8(a, 0x56, ENDI); a.movrr0(0x06, 0x56); a.movrr0(0x07, 0x56); a.ad(0x07, 1)
    a.ldw(0, SP_Y0); a.ld_ro(0x68, 0x06, ireg=0); a.ld_ro(0x69, 0x07, ireg=0)   # Y0 (bank-1 $68,$69: mac's 16-bit ops use $40..$47)
    a.ldw(0, SP_Y1); a.ld_ro(0x48, 0x06, ireg=0); a.ld_ro(0x49, 0x07, ireg=0)
    a.movrr0(0x00, 0x48); a.movrr0(0x01, 0x49)
    a.movrr0(0x1C, 0x68); a.movrr0(0x1D, 0x69); sub16(a, 0x00, 0x1C)  # dY
    def out(adr):                                          # SP_YA / SP_YB [i] = bank-1 $48:$49
        ld8(a, 0x57, ENDI); a.ld(0x56, (adr - 1) & 0xFF); a.movrr0(0x1C, 0x57); a.addrr(0x56, 0x1C)
        a.movrr0(0x38, 0x56); a.ld(0x78, adr >> 8); a.stm(0x48, 0x49, ireg=0, bank1=True)
    z, nx = L("ez"), L("ex")
    test8(a, 0x00); a.jmp(z + "n", cc="NZ"); test8(a, 0x01); a.jmp(z + "n", cc="NZ")
    b1(a, 0x48, 0x68); b1(a, 0x49, 0x69)                   # dY = 0: both ends Y0
    out(SP_YA); b1(a, 0x48, 0x68); b1(a, 0x49, 0x69); out(SP_YB)
    a.jmp(nx)
    a.label(z + "n")
    a.cal("LOGPOS")                                        # log|dY|, sign → $5F
    a.movrr(0x4C, 0x02); a.movrr(0x4D, 0x03); b1(a, 0x4E, 0x5F)
    for end, lt, o in ((0, LTA, SP_YA), (1, LTB, SP_YB)):
        a.movrr0(0x02, 0x4C); a.movrr0(0x03, 0x4D)
        ld_ptr(a, 0x4A, lt); a.addm0(0x02, 0x4A, 2)
        a.cal("EXP")                                       # |dY| t / dX
        b1(a, 0x4F, 0x4E)
        if end == 0: ld8(a, 0x48, SGNA); a.movrr0(0x1C, 0x48); a.xorrr(0x4F, 0x1C)
        sk = L("es"); a.an(0x4F, 0xFF); a.jmp(sk, cc="NZ", neg=True); N.neg16(a, 0x00); a.label(sk)
        b1(a, 0x48, 0x68); b1(a, 0x49, 0x69); a.addm(0x48, 0x00, 2)
        out(o)
    a.label(nx)
    ld8(a, 0x56, ENDI); a.sb(0x56, 0xFE); st8(a, 0x56, ENDI)   # i + 1
    ld8(a, 0x57, ENDN); a.shl(0x57, 1); a.movrr0(0x1C, 0x57); a.subrr(0x56, 0x1C); a.jmp(lp, cc="NZ")
    a.rtn()


def emit_ecols(a):
    """ECOLS2 / ECOLS4: the side's whole column span A..B (unclamped: A = (X0 + 7) >> 4, B = (X1 - 9) >> 4) for
    EDGE: SEDC = B - A + 1, SEM = 1 when it starts left of the screen and ends on it (drawn backwards).
    Off both sides: ENDS (lines 0..1 / 0..3) moves the ends to the screen's edges, in place, and the span is
    the screen's."""
    for n in (2, 4):
        a.label("ECOLS%d" % n); a.ld(0x56, n); st8(a, 0x56, ENDN)
        if n == 2: a.jmp("EC_c")
    a.label("EC_c")
    def asr4(lo, hi, add):                                 # bank-1 lo:hi = (X + add) >> 4 (arithmetic)
        mov16(a, 0x00, lo); ld16(a, 0x1E, add & 0xFFFF); add16(a, 0x00, 0x1E)
        return
    a.ldw(0, SP_X0); a.ldm(0x48, 0x4B, ireg=0, bank1=True)
    for src, add, dst in ((0x48, 7, 0x4C), (0x4A, -9, 0x4E)):
        a.movrr0(0x00, src); a.movrr0(0x01, src + 1); ld16(a, 0x1E, add & 0xFFFF); add16(a, 0x00, 0x1E)
        a.movrr(dst, 0x00); a.movrr(dst + 1, 0x01)
        for _ in range(4): b1(a, 0x56, dst + 1); a.biu(0x56); a.rod(dst + 1); a.rod(dst)
    # dc = B - A + 1
    a.movrr0(0x00, 0x4E); a.movrr0(0x01, 0x4F); a.movrr0(0x1C, 0x4C); a.movrr0(0x1D, 0x4D)
    sub16(a, 0x00, 0x1C); ld16(a, 0x1E, 1); add16(a, 0x00, 0x1E)
    a.movrr(0x48, 0x00); a.movrr(0x49, 0x01); a.ld(0x4A, 0)
    fwd, both = L("ecf"), L("ecb")
    a.bit_i(0x4D, 0x80); a.jmp(fwd, cc="NZ")               # A >= 0: from the left end
    b1(a, 0x56, 0x4F); a.an(0x56, 0xFF); a.jmp(both, cc="NZ")   # B > 255
    b1(a, 0x56, 0x4E); a.sb(0x56, FI.W); a.jmp(both, cc="C", neg=True)   # B >= 96: off both sides
    a.ld(0x4A, 1)                                          # starts left of the screen, ends on it: backwards
    a.label(fwd)
    a.ldw(0, SEDC - 1); a.stm(0x48, 0x4A, ireg=0, bank1=True); a.jmp("EC_t")
    a.label(both)
    ld8(a, 0x56, ENDN); a.sb(0x56, 2); e4 = L("ec4"); a.jmp(e4, cc="NZ")
    a.cal("ENDS2"); a.jmp(e4 + "d")
    a.label(e4); a.cal("ENDS4")
    a.label(e4 + "d")
    for k in (0, 8):                                       # SP_YA, SP_YB → SP_Y0, SP_Y1
        a.ldw(0, SP_YA + k); a.ldm(0x48, 0x4F, ireg=0, bank1=True)
        a.ldw(0, SP_Y0 + k - 1); a.stm(0x48, 0x4F, ireg=0, bank1=True)
    b1(a, 0x48, 0x75); a.movrr0(0x1D, 0x74); a.subrr(0x48, 0x1D)   # dc = the screen's columns
    a.movrr0(0x1C, 0x48); a.ad(0x1C, 1); a.movrr(0x48, 0x1C); a.ld(0x49, 0); a.ld(0x4A, 0)
    a.ldw(0, SEDC - 1); a.stm(0x48, 0x4A, ireg=0, bank1=True)
    # EDGE's constants for this side, in registers it and EDGEY leave alone: dc bank-0 $18:$19, mode bank-1 $6E,
    # n bank-1 $6D, the first column's slot offset 4 × ($74, or $75 drawn backwards) bank-0 $28:$29
    a.label("EC_t")
    a.ldw(0, SEDC); a.ldm(0x48, 0x4A, ireg=0, bank1=True)
    a.movrr0(0x18, 0x48); a.movrr0(0x19, 0x49); b1(a, 0x6E, 0x4A)
    a.clc(); a.biu(0x48); a.rou(0x49); a.movrr0(0x08, 0x48); a.movrr0(0x09, 0x49)   # 2 dc: bank-0 $08:$09
    b1(a, 0x56, 0x75); a.movrr0(0x1D, 0x74); a.subrr(0x56, 0x1D)
    a.movrr0(0x1C, 0x56); a.ad(0x1C, 1); a.movrr(0x6D, 0x1C)
    col = L("ect"); b1(a, 0x56, 0x74); a.an(0x6E, 0xFF); a.jmp(col, cc="NZ", neg=True); b1(a, 0x56, 0x75)
    a.label(col)
    a.ld(0x57, 0); a.shl16(0x56, 0x57, 2); a.movrr0(0x28, 0x56); a.movrr0(0x29, 0x57)
    a.rtn()


def _edge(a, yi, buf):
    """EDGE of line yi (SP_Y0[yi] → SP_Y1[yi]) into buf (EDGEY)."""
    a.ld(0x6A, 2 * yi); a.ld(0x68, (buf - 1) & 0xFF); a.ld(0x69, (buf - 1) >> 8); a.cal("EDGEY")


def emit_edgey(a):
    """EDGEY: EDGE of line bank-1 $6A / 2 (SP_Y0 → SP_Y1) into the buffer at bank-1 $68:$69 + 1, from the side's
    first column's slot (bank-0 $28:$29 = 4 × that column: ECOLS)."""
    assert (SP_Y0 & 0xFF) + 6 < 0x100 and SP_Y1 - SP_Y0 == 8 and SP_Y0 >> 8 == SP_Y1 >> 8
    a.label("EDGEY")
    a.movrr0(0x38, 0x6A); a.ad(0x38, SP_Y0 & 0xFF); a.ld(0x78, SP_Y0 >> 8)
    a.ldm(0x48, 0x49, ireg=0, bank1=True); a.movrr0(0x22, 0x48); a.movrr0(0x23, 0x49)   # ya
    a.ad(0x38, SP_Y1 - SP_Y0 - 2)
    a.ldm(0x48, 0x49, ireg=0, bank1=True); a.movrr0(0x26, 0x48); a.movrr0(0x27, 0x49)   # yb
    b1(a, 0x48, 0x68); b1(a, 0x49, 0x69); a.addm(0x48, 0x28, 2)
    set_ireg(a, 2, 0x48, 0x49)
    a.jmp("EDGE")


def _lines(a, far):
    """LP[2..5] = yf, yc (EB), ybf, ybc (far: EB2, else EB: the own lines)."""
    fb = EB2 if far else EB
    for k, adr in enumerate((EB + 2, EB, fb + 2, fb)):
        a.ld(0x48 + 2 * k, adr & 0xFF); a.ld(0x49 + 2 * k, adr >> 8)
    a.ldw(0, LP + 4 - 1); a.stm(0x48, 0x4F, ireg=0, bank1=True)


def emit_draw_side(a):
    """DRAWSIDE: given SIDE has filled SP_*, the wall: its lines yc (EB) and yf (EB + 2), drawn within the
    window's spans (SPANS). DRAWPORTAL: an opening's lines (yc, yf; ybc, ybf in EB2 unless F_SAME), its lintel
    and step faces drawn and its creases flipped within the window's spans, the child window's spans found
    (SPANS: CHN, CHS)."""
    a.label("DRAWSIDE")
    ds_skip = L("dsk")
    _side_cols(a, ds_skip)
    st_ptr(a, SN_REG, SVSC)                                   # EDGE uses $60..$63: keep SN, CS
    a.cal("ECOLS2")
    _edge(a, 1, EB)                                           # top: own ceiling
    _edge(a, 0, EB + 2)                                       # bottom: own floor
    ld_ptr(a, SN_REG, SVSC)                                   # SN, CS back
    _lines(a, False); a.ld(0x48, 0); st8(a, 0x48, SMODE)
    ld_ptr(a, 0x48, SP_RUN); a.movrr0(0x04, 0x48); a.movrr0(0x05, 0x49)
    a.cal("SPANS")
    a.label(ds_skip); a.rtn()

    a.label("DRAWPORTAL")
    dp_skip = L("dpk")
    _side_cols(a, dp_skip)
    st_ptr(a, SN_REG, SVSC)
    same, e4 = L("dsm"), L("de4")
    ld8(a, 0x56, SP_FF); a.an(0x56, F_SAME); a.jmp(e4, cc="NZ", neg=True)
    a.cal("ECOLS2"); _edge(a, 1, EB); _edge(a, 0, EB + 2)   # equal heights: own lines only
    ld_ptr(a, SN_REG, SVSC)
    _lines(a, False); a.ld(0x48, 2); st8(a, 0x48, SMODE); a.jmp("SPANS")
    a.label(e4)
    a.cal("ECOLS4")
    _edge(a, 1, EB)                                           # yc
    _edge(a, 0, EB + 2)                                       # yf
    _edge(a, 3, EB2)                                          # ybc
    _edge(a, 2, EB2 + 2)                                      # ybf
    ld_ptr(a, SN_REG, SVSC)
    _lines(a, True); a.ld(0x48, 1); st8(a, 0x48, SMODE); a.jmp("SPANS")
    a.label(dp_skip)
    a.ld(0x48, 0); st8(a, 0x48, CHN); a.rtn()


# ================================================================ spans
# A window is a list of spans: n, then per span lo, hi (its columns, inclusive), the data pointers of its top
# line and its bottom line (column c's value at pointer + 4 c: a line as EDGE writes it, or RCONST's
# constants); then any lines of its own. A side is drawn within each window span over a stretch of columns,
# cut into intervals over which each face's top and bottom are one line and whether it is drawn (the child:
# open) holds throughout. Each choice (the largest of the candidate tops, the smallest of the bottoms, at the
# interval's first column) is checked against the others by the interval's ends alone: lines are monotone
# (floors of straight lines, clamped), so one line >= another throughout when it is >= at both ends and
# either is constant there, or when it is >= the other + 1 at both ends (+ 2 for >). A check the ends leave
# open scans that pair column by column (SCAN) and the interval is cut where the comparison changes: each
# part is then looked at afresh. The faces of a settled interval are drawn by stepping their two lines
# (DRAWF); the child window is its open intervals, merged where they share their lines.
LP = 0x4860                             # 6 × 2 bytes: line pointers T, B (the span's), yf, yc, ybf, ybc
VA, VB = 0x486C, 0x4872                 # 6 bytes each: the lines' values at the interval's first, last column
SR = 0x4878                             # 6 bytes: the choices (lines): lintel top, bottom, step's, the child's
WSP = 0x487E                            # 1 byte: intervals on the work stack (WST: first, last column each)
SMODE = 0x487F                          # 1 byte: 0 a wall, 1 an opening, 2 an opening whose far lines are its own
SLO, SHI = 0x4880, 0x4881               # the stretch: a window span's columns within the side's
SPCUR = 0x4882                          # 2 bytes: the next window span
SPCNT = 0x4884                          # 1 byte: window spans left
IA, IB = 0x4885, 0x4886                 # the interval's columns
SLP = 0x4887                            # 2 bytes: SELC's list
SPLN = 0x4889                           # 1 byte: the cuts SCAN found (SPL)
CHW = 0x488A                            # 2 bytes: the child window (MKWIN)
ISV = 0x488C                            # 2 bytes: I1, kept across SCAN
SFL = 0x48E4                            # 3 bytes: lintel drawn, step drawn, the child open (a wall: drawn)
WST = 0x4890                            # the work stack (2 bytes an interval)
WSMAX = 24
SPL = 0x48C0                            # SCAN's cuts (columns where a part starts), left to right
SPMAX = 32
CHN = 0x4960                            # the child's spans: count, then 7 bytes each: lo, hi, top, bottom
CHS = 0x4961                            # pointers, own (bit 0 top, bit 1 bottom: the opening's own line)
CHMAX = 22
DBG = False                             # (debugging: overflow flags at $48F0..)
assert ISV + 2 <= WST and (WST & 0xFF) + 2 * WSMAX <= SPL & 0xFF and (SPL & 0xFF) + SPMAX <= SFL & 0xFF and (CHS & 0xFF) + 7 * CHMAX <= 0x100
def _x4(a, col_b1):
    """Bank-0 $28:$29 = 4 × bank-1 col. Uses $56, $57."""
    b1(a, 0x56, col_b1); a.ld(0x57, 0); a.shl16(0x56, 0x57, 2); a.movrr0(0x28, 0x56); a.movrr0(0x29, 0x57)


def _pred(a, x, y, dst):
    """Bank-1 dst = 1 if x >= y + m (b0 $1E), else 0; x, y bank-1."""
    f, d = L("pf"), L("pd")
    b1(a, 0x56, x); a.movrr0(0x1C, y); a.subrr(0x56, 0x1C); a.jmp(f, cc="C"); a.subrr(0x56, 0x1E); a.jmp(f, cc="C")
    a.ld(dst, 1); a.jmp(d)
    a.label(f); a.ld(dst, 0)
    a.label(d)


def emit_drawf(a, name, draw, wall):
    """A face over columns $74 .. $74 + $4C - 1 between two lines (data pointers: top bank-1 $64:$65, bottom
    $66:$67), as the bitmap holds it: its rows at the first column; then wherever a line's row changes, the rows
    between; past the last, its rows again. wall: the columns' last wall is this one (run b0 $04:$05, LRUN,
    LSPAN); draw = False: that only (the face is empty)."""
    a.label(name)
    _x4(a, 0x74)
    b1(a, 0x48, 0x64); b1(a, 0x49, 0x65); a.addm(0x48, 0x28, 2); set_ireg(a, 1, 0x48, 0x49)
    b1(a, 0x48, 0x66); b1(a, 0x49, 0x67); a.addm(0x48, 0x28, 2); set_ireg(a, 2, 0x48, 0x49)
    def rows(t, b):
        a.ldm(0x40, 0x43, ireg=1, bank1=True); a.ldm(0x44, 0x47, ireg=2, bank1=True)
        a.ldw(0, TPG); a.movrr0(0x06, 0x40); a.ld_ro(t, 0x06, ireg=0); a.movrr0(0x06, 0x44); a.ld_ro(b, 0x06, ireg=0)
    def lw():
        if not wall: return
        b1(a, 0x56, 0x74); a.shl(0x56, 1); a.movrr0(0x38, 0x56)
        a.ld(0x78, LRUN >> 8); a.st_io(0x04, 0, 0); a.st_io(0x05, 0, 1)
        a.ld(0x78, LSPAN >> 8); a.movrr0(0x06, 0x4D); a.st_io(0x06, 0, 0); a.movrr0(0x06, 0x4E); a.st_io(0x06, 0, 1)
    rows(0x4D, 0x4E)                                           # rt $4D, rb $4E
    if draw: b1(a, 0x5A, 0x4D); b1(a, 0x5B, 0x4E); a.cal("RTR")
    lw()
    lp, end = L("dfl"), L("dfe")
    a.label(lp)
    a.sb(0x4C, 1); a.jmp(end, cc="NZ", neg=True)
    a.sb(0x74, 0xFF)
    rows(0x4F, 0x4B)
    if draw:
        for old, new in ((0x4D, 0x4F), (0x4E, 0x4B)):
            sk = L("dfs")
            a.movrr0(0x1C, new); b1(a, 0x56, old); a.subrr(0x56, 0x1C); a.jmp(sk, cc="NZ", neg=True)
            b1(a, 0x5A, old); b1(a, 0x5B, new); a.cal("RTR")
            a.label(sk)
    b1(a, 0x4D, 0x4F); b1(a, 0x4E, 0x4B)
    lw()
    a.jmp(lp)
    a.label(end)
    if draw:
        a.sb(0x74, 0xFF); b1(a, 0x56, 0x74); a.sb(0x56, FI.W); a.jmp("RT_x", cc="C", neg=True)   # (past the screen)
        b1(a, 0x5A, 0x4D); b1(a, 0x5B, 0x4E); a.jmp("RTR")
    a.rtn()


def _ge(a, pa, pb, qa, qb, fail):
    """Line p (values pa at IA, pb at IB; bank-1) >= line q + m (b0 $1E) throughout IA..IB, by the ends (else
    → fail): >= q + m at both, + 1 unless either is constant there."""
    c, n = L("gc"), L("gn")
    a.movrr(0x57, 0x1E); a.sb(0x57, 0xFF)
    b1(a, 0x56, pa); a.movrr0(0x1C, pb); a.subrr(0x56, 0x1C); a.jmp(c, cc="NZ", neg=True)
    b1(a, 0x56, qa); a.movrr0(0x1C, qb); a.subrr(0x56, 0x1C); a.jmp(n, cc="NZ")
    a.label(c); a.movrr(0x57, 0x1E)
    a.label(n); a.movrr0(0x1F, 0x57)
    for x, y in ((pa, qa), (pb, qb)):
        b1(a, 0x56, x); a.movrr0(0x1C, y); a.subrr(0x56, 0x1C); a.jmp(fail, cc="C"); a.subrr(0x56, 0x1F); a.jmp(fail, cc="C")


def emit_ivw(a, b):
    """The checks of an interval (VALS2: the values in registers, VA, VB), in two segments a, b:
    CHT: top = max(T, line X (bank-1 $5E)) → $5C; CHB: bottom = min(B, X) → $5D: the choice at IA checked by
    the ends; carry set: cut (the parts pushed). CONDV: bottom $5D >= top $5C + m ($1E) throughout → $5F = 1,
    top >= bottom → 0; carry set: cut. GEX: bank-1 ($52, $53) >= ($50, $51) + m throughout; GEXR the other
    way; carry set: unsettled. FBK: SCAN line $06 >= line $07 + m: cut → the parts pushed, carry set; else the
    values again (VALS2) and $5F = it at IA.
    IVW: a wall or an opening with its own lines as its far ones: top max(T, yc), bottom min(B, yf); a wall is
    drawn where bottom >= top (SP_W), the child gets it where bottom > top (SP_C).
    IVO: an opening: the lintel (top max(T, yc), bottom min(B, ybc, yf)), the step (max(T, ybf, yc), min(B,
    yf)), the child (max(T, yc, ybc), min(B, yf, ybf)); CH3T, CH3B: of three (the checks by TESTGE).
    Then as for a wall (SP_O)."""
    for nm, p_, q_ in (("GEX", (0x52, 0x53), (0x50, 0x51)), ("GEXR", (0x50, 0x51), (0x52, 0x53))):
        a.label(nm); f = L("gxf")
        _ge(a, p_[0], p_[1], q_[0], q_[1], f); a.clc(); a.rtn()
        a.label(f); a.stc(); a.rtn()
    a.label("FBK")
    a.cal("SCAN"); ld8(a, 0x56, SPLN); a.an(0x56, 0xFF); cut = L("fbc"); a.jmp(cut, cc="NZ")
    b1(a, 0x5F, 0x4A); ld8(a, 0x4E, IA); ld8(a, 0x4F, IB); a.cal("VALS2"); a.clc(); a.rtn()
    a.label(cut); a.cal("PUSHSPL"); a.stc(); a.rtn()
    for nm, wa, wb, wi, out, mx in (("CHT", 0x40, 0x48, 0, 0x5C, True), ("CHB", 0x41, 0x49, 1, 0x5D, False)):
        a.label(nm)
        a.movrr0(0x06, 0x5E); a.ldw(0, VA); a.ld_ro(0x54, 0x06, ireg=0); a.ldw(0, VB); a.ld_ro(0x55, 0x06, ireg=0)
        a.ld0(0x1E, 0)
        sec = L("chs")
        if mx: a.movrr0(0x1C, wa); b1(a, 0x56, 0x54)          # X >= T → X
        else: a.movrr0(0x1C, 0x54); b1(a, 0x56, wa)           # X <= B → X
        a.subrr(0x56, 0x1C); a.jmp(sec, cc="C", neg=True)
        for first in (True, False):                            # T (B) or X; then the check: the choice >= (<=) the other
            if not first: a.label(sec)
            f = L("chf")
            if first: a.ld(out, wi)
            else: b1(a, out, 0x5E)
            w, o = ((wa, wb), (0x54, 0x55)) if first else ((0x54, 0x55), (wa, wb))
            if mx: _ge(a, w[0], w[1], o[0], o[1], f)
            else: _ge(a, o[0], o[1], w[0], w[1], f)
            a.clc(); a.rtn()
            a.label(f)
            iw, io = ((wi, None) if first else (None, wi))
            p, q = (iw, io) if mx else (io, iw)                # p >= q + 0: None is X
            for r, v in ((0x06, p), (0x07, q)):
                if v is None: a.movrr0(r, 0x5E)
                else: a.ld0(r, v)
            a.jmp("FBK")
    for nm, w0, mx in (("CH3T", 0, True), ("CH3B", 1, False)):   # of T (B), lines $6C, $6D: max (min) → $5C
        a.label(nm)
        a.ld(0x5C, w0); b1(a, 0x5D, 0x40 + w0); a.ldw(0, VA)
        for x in (0x6C, 0x6D):
            sk = L("c3s"); a.movrr0(0x06, x); a.ld_ro(0x5E, 0x06, ireg=0)
            if mx: a.movrr0(0x1C, 0x5E); b1(a, 0x56, 0x5D)     # best < new → new
            else: a.movrr0(0x1C, 0x5D); b1(a, 0x56, 0x5E)      # new < best → new
            a.subrr(0x56, 0x1C); a.jmp(sk, cc="C", neg=True)
            b1(a, 0x5C, x); b1(a, 0x5D, 0x5E)
            a.label(sk)
        for c in (None, 0x6C, 0x6D):                           # the choice against each other one
            nx, ok = L("c3n"), L("c3k")
            if c is None: a.ld(0x56, w0)
            else: b1(a, 0x56, c)
            a.movrr0(0x1C, 0x5C); a.subrr(0x56, 0x1C); a.jmp(nx, cc="NZ", neg=True)   # itself
            if c is None: a.ld0(0x07 if mx else 0x06, w0)
            else: a.movrr0(0x07 if mx else 0x06, c)
            a.movrr0(0x06 if mx else 0x07, 0x5C); a.ld0(0x1E, 0)
            a.cal("TESTGE"); a.jmp(nx, cc="C", neg=True)
            a.cal("FBK"); a.jmp(nx, cc="C", neg=True); a.rtn()
            a.label(nx)
        a.clc(); a.rtn()
    a.label("CONDV")
    a.movrr(0x5E, 0x1E)
    a.movrr0(0x06, 0x5C); a.movrr0(0x07, 0x5D)
    a.ldw(0, VA); a.ld_ro(0x50, 0x06, ireg=0); a.ld_ro(0x52, 0x07, ireg=0)
    a.ldw(0, VB); a.ld_ro(0x51, 0x06, ireg=0); a.ld_ro(0x53, 0x07, ireg=0)
    no, un = L("cvn"), L("cvu")
    a.cal("GEX"); a.jmp(no, cc="C"); a.ld(0x5F, 1); a.clc(); a.rtn()
    a.label(no); a.ld0(0x1E, 0); a.cal("GEXR"); a.jmp(un, cc="C"); a.ld(0x5F, 0); a.clc(); a.rtn()
    a.label(un)
    a.movrr0(0x06, 0x5D); a.movrr0(0x07, 0x5C); a.movrr0(0x1E, 0x5E); a.jmp("FBK")

    a = b
    def ch(t, x, slot):                                        # SR[slot] = CHT / CHB of line x (a register: b1)
        if isinstance(x, int): a.ld(0x5E, x)
        else: b1(a, 0x5E, x[0])
        a.cal("CHT" if t else "CHB"); a.jmp("SP_I", cc="C")
        st8(a, 0x5C if t else 0x5D, SR + slot)
    def cv(ts, bs, m, f):                                      # SFL[f] = CONDV of SR[ts], SR[bs]
        ld8(a, 0x5C, SR + ts); ld8(a, 0x5D, SR + bs); a.ld0(0x1E, m)
        a.cal("CONDV"); a.jmp("SP_I", cc="C"); st8(a, 0x5F, SFL + f)
    def ch3(t, x1, x2, slot):                                  # SR[slot] = CH3T / CH3B of T (B), x1, x2
        a.ld(0x6C, x1); a.ld(0x6D, x2); a.cal("CH3T" if t else "CH3B"); a.jmp("SP_I", cc="C"); st8(a, 0x5C, SR + slot)
    a.label("IVW")
    ch(True, 3, 4); ch(False, 2, 5)
    ld8(a, 0x56, SMODE); a.shr(0x56, 1); a.movrr0(0x1E, 0x56)                       # m: 1 for the child (open)
    ld8(a, 0x5C, SR + 4); ld8(a, 0x5D, SR + 5); a.cal("CONDV"); a.jmp("SP_I", cc="C")
    ld8(a, 0x56, SMODE); a.an(0x56, 0xFF); a.jmp("SP_W", cc="NZ", neg=True)
    a.an(0x5F, 0xFF); a.jmp("SP_I", cc="NZ", neg=True); a.jmp("SP_C")
    a.label("IVO")
    a.ld(0x56, 0); st8(a, 0x56, SFL); st8(a, 0x56, SFL + 1)       # (not $48, $49: T, B at IB)
    for flag_, s0, f in ((F_LINTEL, 0, 0), (F_STEP, 2, 1)):
        no = L("ivf")
        ld8(a, 0x56, SP_FF); a.an(0x56, flag_); a.jmp(no, cc="NZ", neg=True)
        if f == 0: ch(True, 3, s0); ch3(False, 5, 2, s0 + 1)     # the lintel: max(T, yc), min(B, ybc, yf)
        else: ch3(True, 4, 3, s0); ch(False, 2, s0 + 1)        # the step: max(T, ybf, yc), min(B, yf)
        cv(s0, s0 + 1, 0, f)
        a.label(no)
    ch3(True, 3, 5, 4); ch3(False, 2, 4, 5)                    # the child: max(T, yc, ybc), min(B, yf, ybf)
    cv(4, 5, 1, 2)
    a.jmp("SP_O")


def emit_spans(a, hi, seg_draw, seg_piece, seg5, seg6):
    """VALS2, TESTGE, SCAN, PUSHSPL, LPTR, the DRAWF loops, SPANS (IVW, IVO: emit_ivw), CHADD, MKWIN, COPYL."""
    amain = a
    # --- VALS2: the lines' values at IA (bank-1 $4E) → VA, bank-1 $40..$45; at IB ($4F) → VB, $48..$4D
    #     (ybf, ybc: an opening's only)
    a0 = a; a = seg_piece
    a.label("VALS2")
    a.ld(0x4C, 4); ld8(a, 0x56, SMODE); a.xr(0x56, 1); sk = L("v6"); a.jmp(sk, cc="NZ"); a.ld(0x4C, 6); a.label(sk)
    a.ldw(1, LP); a.ldw(2, VA - 1)
    slow, lp = L("v2w"), L("v2f")                              # IB - IA in 1..63: IB's value at IA's + 4 (IB - IA)
    b1(a, 0x56, 0x4F); a.movrr0(0x1C, 0x4E); a.subrr(0x56, 0x1C); a.jmp(slow, cc="NZ", neg=True)
    b1(a, 0x57, 0x56); a.sb(0x57, 64); a.jmp(slow, cc="C", neg=True)
    a.shl(0x56, 2); a.sb(0x56, 1); a.movrr0(0x07, 0x56)       # (less the 1 the load of IA's moved on)
    _x4(a, 0x4E)
    a.label(lp)
    a.ldm(0x58, 0x59, ireg=1, bank1=True); a.addm(0x58, 0x28, 2); set_ireg(a, 0, 0x58, 0x59)
    a.ldm(0x4D, 0x4D, ireg=0, bank1=True); a.ld_ro(0x4E, 0x07, ireg=0)
    a.stm(0x4D, 0x4D, ireg=2, bank1=True); a.movrr0(0x1C, 0x4E); a.st_io(0x1C, 2, VB - VA)
    a.sb(0x4C, 1); a.jmp(lp, cc="NZ"); a.jmp("V2_x")
    a.label(slow)
    _x4(a, 0x4F); a.movrr(0x56, 0x28); a.movrr(0x57, 0x29); a.movrr0(0x2A, 0x56); a.movrr0(0x2B, 0x57)
    _x4(a, 0x4E); b1(a, 0x4E, 0x4C)
    lp = L("v2l"); a.label(lp)
    a.ldm(0x58, 0x59, ireg=1, bank1=True); b1(a, 0x5A, 0x58); b1(a, 0x5B, 0x59)
    a.addm(0x58, 0x28, 2); a.addm(0x5A, 0x2A, 2)
    set_ireg(a, 0, 0x58, 0x59); a.ldm(0x4C, 0x4C, ireg=0, bank1=True)
    set_ireg(a, 0, 0x5A, 0x5B); a.ldm(0x4D, 0x4D, ireg=0, bank1=True)
    a.stm(0x4C, 0x4C, ireg=2, bank1=True); a.movrr0(0x1C, 0x4D); a.st_io(0x1C, 2, VB - VA)
    a.sb(0x4E, 1); a.jmp(lp, cc="NZ")
    a.label("V2_x")
    a.ldw(0, VA); a.ldm(0x40, 0x45, ireg=0, bank1=True); a.ldm(0x48, 0x4D, ireg=0, bank1=True)
    a.rtn()
    a = a0

    # --- TESTGE: line b0 $06 >= line $07 + m (b0 $1E) throughout IA..IB, by its ends? carry clear: yes
    #     (VA, VB; bank-1 $50..$53: the registers' values at IA, IB stay)
    a.label("TESTGE")
    a.ldw(0, VA); a.ld_ro(0x50, 0x06, ireg=0); a.ld_ro(0x51, 0x07, ireg=0)
    a.ldw(0, VB); a.ld_ro(0x52, 0x06, ireg=0); a.ld_ro(0x53, 0x07, ireg=0)
    kc, fail = L("tgk"), L("tgf")
    a.movrr(0x57, 0x1E)
    for x, y in ((0x50, 0x52), (0x51, 0x53)):                  # either constant: m, else m + 1
        b1(a, 0x56, x); a.movrr0(0x1C, y); a.subrr(0x56, 0x1C); a.jmp(kc, cc="NZ", neg=True)
    a.sb(0x57, 0xFF)
    a.label(kc); a.movrr0(0x1F, 0x57)
    for x, y in ((0x50, 0x51), (0x52, 0x53)):
        b1(a, 0x56, x); a.movrr0(0x1C, y); a.subrr(0x56, 0x1C); a.jmp(fail, cc="C"); a.subrr(0x56, 0x1F); a.jmp(fail, cc="C")
    a.clc(); a.rtn()
    a.label(fail); a.stc(); a.rtn()

    # --- SCAN: line $06 >= line $07 + m ($1E) column by column over IA..IB: SPL, SPLN = the columns where
    #     it changes; bank-1 $4A = it at IA. Keeps I1.
    a.label("SCAN")
    a.movrr(0x48, 0x39); b1(a, 0x49, 0x79); st_ptr(a, 0x48, ISV)
    for r, dst in ((0x06, 0x48), (0x07, 0x50)):
        a.movrr(0x56, r); a.shl(0x56, 1); a.movrr0(0x1C, 0x56); a.movrr0(0x1D, 0x56); a.ad(0x1D, 1)
        a.ldw(0, LP); a.ld_ro(dst, 0x1C, ireg=0); a.ld_ro(dst + 1, 0x1D, ireg=0)
    ld8(a, 0x4D, IA); ld8(a, 0x4C, IB)
    _x4(a, 0x4D); a.addm(0x48, 0x28, 2); a.addm(0x50, 0x28, 2)
    set_ireg(a, 1, 0x48, 0x49); set_ireg(a, 2, 0x50, 0x51)
    a.movrr0(0x1C, 0x4D); a.subrr(0x4C, 0x1C)                  # columns after the first
    a.ldm(0x40, 0x43, ireg=1, bank1=True); a.ldm(0x44, 0x47, ireg=2, bank1=True)
    _pred(a, 0x40, 0x44, 0x4E); b1(a, 0x4A, 0x4E)
    a.ld(0x4B, 0); a.ldw(0, SPL - 1)                           # cuts: I0 appends
    lp, dn = L("scl"), L("scd")
    a.label(lp)
    a.an(0x4C, 0xFF); a.jmp(dn, cc="NZ", neg=True)
    a.sb(0x4C, 1); a.sb(0x4D, 0xFF)
    a.ldm(0x40, 0x43, ireg=1, bank1=True); a.ldm(0x44, 0x47, ireg=2, bank1=True)
    _pred(a, 0x40, 0x44, 0x4F)
    a.movrr0(0x1C, 0x4F); b1(a, 0x56, 0x4E); a.subrr(0x56, 0x1C); a.jmp(lp, cc="NZ", neg=True)
    b1(a, 0x4E, 0x4F)
    b1(a, 0x56, 0x4B); a.sb(0x56, SPMAX); fl = L("scf"); a.jmp(fl, cc="C")
    if DBG: a.ld(0x56, 1); a.movrr(0x48, 0x38); b1(a, 0x49, 0x78); st8(a, 0x56, 0x48F2); set_ireg(a, 0, 0x48, 0x49)
    a.jmp(lp)
    a.label(fl); a.st_inc(0x4D, 0); a.sb(0x4B, 0xFF); a.jmp(lp)
    a.label(dn)
    st8(a, 0x4B, SPLN)
    ld_ptr(a, 0x48, ISV); set_ireg(a, 1, 0x48, 0x49); a.rtn()

    a = seg_piece
    # --- PUSHSPL: IA..IB's parts (cut at SPL) onto the work stack, the leftmost on top
    a.label("PUSHSPL")
    ld8(a, 0x4C, IB); ld8(a, 0x4D, SPLN)
    lp, last = L("psl"), L("psx")
    def push(x, y):                                            # (x, y bank-1) → WST[WSP++]
        ld8(a, 0x58, WSP); b1(a, 0x59, 0x58); a.shl(0x59, 1)
        a.ld(0x5A, (WST - 1) & 0xFF); a.movrr0(0x1C, 0x59); a.addrr(0x5A, 0x1C)
        a.movrr0(0x38, 0x5A); a.ld(0x78, WST >> 8); b1(a, 0x5A, x); b1(a, 0x5B, y); a.stm(0x5A, 0x5B, ireg=0, bank1=True)
        a.sb(0x58, 0xFF); st8(a, 0x58, WSP)
    a.label(lp)
    a.an(0x4D, 0xFF); a.jmp(last, cc="NZ", neg=True)
    a.sb(0x4D, 1); a.movrr0(0x06, 0x4D); a.ldw(0, SPL); a.ld_ro(0x4E, 0x06, ireg=0)   # the cut
    push(0x4E, 0x4C); b1(a, 0x4C, 0x4E); a.sb(0x4C, 1)
    a.jmp(lp)
    a.label(last); ld8(a, 0x4E, IA); push(0x4E, 0x4C); a.rtn()

    a = amain
    # --- LPTR: bank-1 $48:$49 = line $5C's pointer
    a.label("LPTR")
    b1(a, 0x56, 0x5C); a.shl(0x56, 1); a.movrr0(0x06, 0x56); a.movrr0(0x07, 0x56); a.ad(0x07, 1)
    a.ldw(0, LP); a.ld_ro(0x48, 0x06, ireg=0); a.ld_ro(0x49, 0x07, ireg=0); a.rtn()

    d = seg_draw or a
    emit_drawf(a, "DRAWFW", True, True); emit_drawf(seg6, "DRAWFE", False, True); emit_drawf(d, "DRAWF", True, False)
    a = seg_piece or a

    # --- SPANS: the side (lines LP[2..5], mode SMODE, columns SP_KC) within every span of the window CW
    a.label("SPANS")
    a.ld(0x48, 0); st8(a, 0x48, CHN)
    ld_ptr(a, 0x48, CW); set_ireg(a, 0, 0x48, 0x49); a.ldm(0x4A, 0x4A, ireg=0, bank1=True)
    a.movrr(0x48, 0x38); b1(a, 0x49, 0x78); st_ptr(a, 0x48, SPCUR); st8(a, 0x4A, SPCNT)
    sl, dn = L("spl"), L("spd")
    a.label(sl)
    ld8(a, 0x56, SPCNT); a.an(0x56, 0xFF); a.jmp(dn, cc="NZ", neg=True); a.sb(0x56, 1); st8(a, 0x56, SPCNT)
    ld_ptr(a, 0x48, SPCUR); set_ireg(a, 0, 0x48, 0x49); a.ldm(0x40, 0x45, ireg=0, bank1=True)
    a.movrr(0x48, 0x38); b1(a, 0x49, 0x78); st_ptr(a, 0x48, SPCUR)
    ld_ptr(a, 0x74, SP_KC); _umax(a, 0x40, 0x74); _umin(a, 0x41, 0x75)
    a.movrr0(0x1C, 0x40); b1(a, 0x56, 0x41); a.subrr(0x56, 0x1C); a.jmp(sl, cc="C")   # hi < lo: none
    st8(a, 0x40, SLO); st8(a, 0x41, SHI)
    a.ldw(0, LP - 1); a.stm(0x42, 0x45, ireg=0, bank1=True)    # T, B
    nc = L("spc")                                              # an opening's creases, in this span
    ld8(a, 0x56, SMODE); a.an(0x56, 0xFF); a.jmp(nc, cc="NZ", neg=True)
    ld8(a, 0x56, SP_FF); a.an(0x56, F_LINTEL | F_STEP | F_CREASE); a.jmp(nc, cc="NZ", neg=True)
    ld8(a, 0x40, SLO); _x4(a, 0x40)
    for p, r in ((LP, 0x64), (LP + 2, 0x66)):
        ld_ptr(a, 0x48, p); a.addm(0x48, 0x28, 2); b1(a, r, 0x48); b1(a, r + 1, 0x49)
    ld8(a, 0x74, SLO); ld8(a, 0x75, SHI); a.cal("CREASE")
    a.label(nc)
    ld_ptr(a, 0x48, SLO); a.ldw(0, WST - 1); a.stm(0x48, 0x49, ireg=0, bank1=True)   # the stretch: the first interval
    a.ld(0x48, 1); st8(a, 0x48, WSP)
    il = "SP_I"
    a.label(il)                                                # the next interval
    ld8(a, 0x58, WSP); a.an(0x58, 0xFF); a.jmp(sl, cc="NZ", neg=True)
    a.sb(0x58, 1); st8(a, 0x58, WSP); b1(a, 0x59, 0x58); a.shl(0x59, 1); a.movrr0(0x06, 0x59)
    a.ldw(0, WST); a.ld_ro(0x4E, 0x06, ireg=0); a.ad(0x06, 1); a.ld_ro(0x4F, 0x06, ireg=0)
    a.ldw(0, IA - 1); a.stm(0x4E, 0x4F, ireg=0, bank1=True)
    a.cal("VALS2")
    ld8(a, 0x56, SMODE); a.xr(0x56, 1); a.jmp("IVW", cc="NZ")   # a wall, or an opening with its own lines
    a.jmp("IVO")                                               # an opening
    def lines(ts, bs):                                         # $64:$65, $66:$67 = their pointers; $74, $4C: columns
        ld8(a, 0x5C, SR + ts); a.cal("LPTR"); b1(a, 0x64, 0x48); b1(a, 0x65, 0x49)
        ld8(a, 0x5C, SR + bs); a.cal("LPTR"); b1(a, 0x66, 0x48); b1(a, 0x67, 0x49)
        ld8(a, 0x74, IA); ld8(a, 0x4C, IB); a.movrr0(0x1C, 0x74); a.subrr(0x4C, 0x1C); a.sb(0x4C, 0xFF)
    a.label("SP_O")                                            # an opening's interval (IVO: SR, SFL)
    for f, s0 in ((0, 0), (1, 2)):                             # the lintel, the step
        no = L("spn"); ld8(a, 0x56, SFL + f); a.an(0x56, 0xFF); a.jmp(no, cc="NZ", neg=True)
        lines(s0, s0 + 1); a.cal("DRAWF")
        a.label(no)
    ld8(a, 0x56, SFL + 2); a.an(0x56, 0xFF); a.jmp(il, cc="NZ", neg=True)
    a.jmp("SP_C")
    a.label("SP_W")                                            # a wall (IVW: SR 4, 5; $5F: drawn)
    lines(4, 5); ew = L("spw")
    a.an(0x5F, 0xFF); a.jmp(ew, cc="NZ"); a.cal("DRAWFE"); a.jmp(il)
    a.label(ew); a.cal("DRAWFW"); a.jmp(il)
    a.label("SP_C")                                            # the child (SR 4, 5) gets the interval
    lines(4, 5); a.cal("CHADD"); a.jmp(il)
    a.label(dn); a.rtn()

    emit_ivw(amain, hi)
    a = seg5
    # --- CHADD: the child gets columns IA .. IB, top $64:$65 (line SR[4]), bottom $66:$67 (line SR[5])
    a.label("CHADD")
    a.ld(0x4A, 0)                                              # own: line >= 2
    for bit, slot in ((1, 4), (2, 5)):
        sk = L("cho"); ld8(a, 0x56, SR + slot); a.sb(0x56, 2); a.jmp(sk, cc="C"); a.ld(0x56, bit); a.movrr0(0x1C, 0x56); a.orrr(0x4A, 0x1C); a.label(sk)
    ld8(a, 0x4F, CHN); ld8(a, 0x40, IA); ld8(a, 0x41, IB)
    new = L("chn")
    a.an(0x4F, 0xFF); a.jmp(new, cc="NZ", neg=True)
    b1(a, 0x4E, 0x4F); a.shl(0x4E, 3); a.movrr0(0x1C, 0x4F); a.subrr(0x4E, 0x1C)   # 7 n
    a.movrr0(0x1C, 0x4E); a.ld(0x58, (CHS - 7) & 0xFF); a.addrr(0x58, 0x1C)       # the last span
    a.movrr0(0x38, 0x58); a.ld(0x78, CHS >> 8); a.ldm(0x50, 0x55, ireg=0, bank1=True)
    b1(a, 0x56, 0x51); a.sb(0x56, 0xFF); a.movrr0(0x1C, 0x40); a.subrr(0x56, 0x1C); a.jmp(new, cc="NZ")   # hi + 1 = IA
    for x, y in ((0x52, 0x64), (0x53, 0x65), (0x54, 0x66), (0x55, 0x67)):
        a.movrr0(0x1C, y); b1(a, 0x56, x); a.subrr(0x56, 0x1C); a.jmp(new, cc="NZ")
    a.movrr0(0x38, 0x58); a.ld(0x78, CHS >> 8); a.movrr0(0x06, 0x41); a.st_io(0x06, 0, 1)   # merged: hi = IB
    a.rtn()
    a.label(new)
    fl = L("chf"); b1(a, 0x56, 0x4F); a.sb(0x56, CHMAX); a.jmp(fl, cc="C")
    if DBG: a.ld(0x56, 1); st8(a, 0x56, 0x48F1)
    a.rtn(); a.label(fl)
    b1(a, 0x4E, 0x4F); a.shl(0x4E, 3); a.movrr0(0x1C, 0x4F); a.subrr(0x4E, 0x1C)
    a.movrr0(0x1C, 0x4E); a.ld(0x58, (CHS - 1) & 0xFF); a.addrr(0x58, 0x1C)
    a.movrr0(0x38, 0x58); a.ld(0x78, CHS >> 8)
    b1(a, 0x42, 0x64); b1(a, 0x43, 0x65); b1(a, 0x44, 0x66); b1(a, 0x45, 0x67); b1(a, 0x46, 0x4A)
    a.stm(0x40, 0x46, ireg=0, bank1=True)
    a.sb(0x4F, 0xFF); st8(a, 0x4F, CHN)
    a.rtn()

    # --- MKWIN (in hi): the child window at AWPT from the child's spans (CHN > 0): carry set = no room.
    #     Its lines of its own copied after its spans; AWPT moves past it. Bank-1 $4E:$4F = the window.
    h = hi
    h.label("MKWIN")
    ld8(h, 0x64, CHN)
    h.ldw(0, CHS); h.ldm(0x40, 0x40, ireg=0, bank1=True)                            # x0
    b1(h, 0x4E, 0x64); h.shl(0x4E, 3); h.movrr0(0x1C, 0x64); h.subrr(0x4E, 0x1C)   # 7 n
    h.movrr0(0x1C, 0x4E); h.ld(0x58, (CHS - 6) & 0xFF); h.addrr(0x58, 0x1C)
    h.movrr0(0x38, 0x58); h.ld(0x78, CHS >> 8); h.ldm(0x41, 0x41, ireg=0, bank1=True)   # x1 (the last span's hi)
    # size = 1 + 6 n + 4 (x1 - x0 + 1)
    b1(h, 0x56, 0x41); h.movrr0(0x1C, 0x40); h.subrr(0x56, 0x1C); h.sb(0x56, 0xFF); h.ld(0x57, 0)
    h.shl16(0x56, 0x57, 2); h.movrr0(0x2A, 0x56); h.movrr0(0x2B, 0x57)               # 4 w
    b1(h, 0x56, 0x64); h.shl(0x56, 1); b1(h, 0x57, 0x56); h.shl(0x57, 1); h.movrr0(0x1C, 0x56); h.addrr(0x57, 0x1C)   # 6 n
    h.sb(0x57, 0xFF); h.movrr0(0x2C, 0x57); h.ld0(0x2D, 0)                           # 1 + 6 n
    ld_ptr(h, 0x4E, AWPT); st_ptr(h, 0x4E, CHW)
    h.movrr0(0x1C, 0x4E); h.movrr0(0x1D, 0x4F); add16(h, 0x1C, 0x2C)                 # block = W + 1 + 6 n
    h.movrr(0x66, 0x1C); h.movrr(0x67, 0x1D)
    add16(h, 0x1C, 0x2A); h.movrr(0x68, 0x1C); h.movrr(0x69, 0x1D)                   # end
    ld16(h, 0x1E, ARENA_END); sub16(h, 0x1E, 0x1C)
    room = L("mkr"); N.isneg(h, 0x1E); h.jmp(room, cc="NZ", neg=True)
    if DBG: h.ld(0x56, 1); st8(h, 0x56, 0x48F0)
    h.stc(); h.rtn()
    h.label(room)
    _x4(h, 0x40); b1(h, 0x48, 0x66); b1(h, 0x49, 0x67); h.subm(0x48, 0x28, 2)
    b1(h, 0x66, 0x48); b1(h, 0x67, 0x49)                                             # base = block - 4 x0
    # header: n; then each span, its own lines copied
    b1(h, 0x48, 0x4E); b1(h, 0x49, 0x4F); set_ireg(h, 0, 0x48, 0x49)
    h.sbw(0, 1); h.stm(0x64, 0x64, ireg=0, bank1=True)
    h.movrr(0x58, 0x38); b1(h, 0x59, 0x78)                                           # out - 1
    h.ld(0x5A, CHS & 0xFF); h.ld(0x5B, CHS >> 8)                                     # in
    lp = L("mkl"); h.label(lp)
    set_ireg(h, 0, 0x5A, 0x5B); h.ldm(0x40, 0x46, ireg=0, bank1=True); h.movrr(0x5A, 0x38); b1(h, 0x5B, 0x78)
    b1(h, 0x6C, 0x40); b1(h, 0x6D, 0x41); b1(h, 0x62, 0x42); b1(h, 0x63, 0x43); b1(h, 0x76, 0x44); b1(h, 0x77, 0x45)
    b1(h, 0x6E, 0x46)
    for bit, src, off in ((1, 0x62, 0), (2, 0x76, 2)):
        sk = L("mko")
        b1(h, 0x56, 0x6E); h.an(0x56, bit); h.jmp(sk, cc="NZ", neg=True)
        b1(h, 0x48, src); b1(h, 0x49, src + 1)                                       # from the opening's line
        b1(h, 0x50, 0x66); b1(h, 0x51, 0x67)
        if off:
            k = L("mkc"); h.sb(0x50, 0xFE); h.jmp(k, cc="C"); h.sb(0x51, 0xFF); h.label(k)
        b1(h, src, 0x50); b1(h, src + 1, 0x51)                                       # → base (+ 2)
        b1(h, 0x4C, 0x6C); b1(h, 0x4D, 0x6D); h.cal("COPYL")
        h.label(sk)
    b1(h, 0x40, 0x6C); b1(h, 0x41, 0x6D); b1(h, 0x42, 0x62); b1(h, 0x43, 0x63); b1(h, 0x44, 0x76); b1(h, 0x45, 0x77)
    set_ireg(h, 0, 0x58, 0x59); h.stm(0x40, 0x45, ireg=0, bank1=True); h.movrr(0x58, 0x38); b1(h, 0x59, 0x78)
    h.sb(0x64, 1); h.jmp(lp, cc="NZ")
    b1(h, 0x40, 0x68); b1(h, 0x41, 0x69); st_ptr(h, 0x40, AWPT)
    ld_ptr(h, 0x4E, CHW)
    h.clc(); h.rtn()
    # --- COPYL: line pointer $48:$49 → $50:$51, columns $4C .. $4D
    h.label("COPYL")
    _x4(h, 0x4C); h.addm(0x48, 0x28, 2); h.addm(0x50, 0x28, 2)
    sk = L("cpd"); h.sb(0x50, 1); h.jmp(sk, cc="C", neg=True); h.sb(0x51, 1); h.label(sk)
    set_ireg(h, 1, 0x48, 0x49); set_ireg(h, 2, 0x50, 0x51)
    b1(h, 0x4E, 0x4D); h.movrr0(0x1C, 0x4C); h.subrr(0x4E, 0x1C); h.sb(0x4E, 0xFF)
    lp = L("cpl"); h.label(lp)
    h.ldm(0x40, 0x43, ireg=1, bank1=True); h.stm(0x40, 0x40, ireg=2, bank1=True); h.adw(2, 3)
    h.sb(0x4E, 1); h.jmp(lp, cc="NZ")
    h.rtn()


def emit_walk(a):
    """WALK: traverse zones with portal recursion via explicit stack.
    Stack frame at WSTK + 5*depth: IR0 lo,hi (2), count (1), CW lo,hi (2).
    Push saves state AFTER reading the portal side (IR0 advanced, count not yet decremented)."""

    def _enter_zone(a, zone_b1):
        """Set up IR0 → zone's side list in ZB, count in $75."""
        b1(a, 0x41, zone_b1); a.shl(0x41, 1); a.ld(0x42, ZOFFS >> 8)
        set_ireg(a, 0, 0x41, 0x42)
        a.ldm(0x48, 0x49, ireg=0, bank1=True)
        a.ld0(0x00, ZB & 0xFF); a.ld0(0x01, ZB >> 8)
        a.movrr0(0x02, 0x48); a.movrr0(0x03, 0x49)
        add16(a, 0x00, 0x02)
        _set_ir0(a, 0x00, 0x01)
        a.ldm(0x48, 0x48, ireg=0, bank1=True)
        b1(a, 0x75, 0x48)

    def _stk_addr(a):
        """Compute WSTK + 5*WDEP into bank-1 $4A:$4B."""
        ld8(a, 0x48, WDEP)
        b1(a, 0x49, 0x48); a.shl(0x49, 2)                     # 4*dep
        a.movrr0(0x1C, 0x48); a.addrr(0x49, 0x1C)             # 5*dep in b1 $49
        # WSTK + offset: use aligned $48:$49 for addm
        a.ld(0x48, WSTK & 0xFF)
        a.movrr0(0x00, 0x49); a.ld0(0x01, 0)
        a.ld(0x49, WSTK >> 8)
        a.addm(0x48, 0x00, 2)                                  # $48:$49 = WSTK + 5*dep
        b1(a, 0x4A, 0x48); b1(a, 0x4B, 0x49)

    def _push_state(a):
        """Push IR0 (from its copy in $72/$73), count($75), CW onto stack. I0, I2 clobbered."""
        _stk_addr(a)
        # stm pre-increments, so set IZ = stk_addr - 1
        a.movrr0(0x1C, 0x4A); a.movrr0(0x1D, 0x4B)  # 16-bit addr to bank-0
        a.ld0(0x1E, 1); a.ld0(0x1F, 0)
        sub16(a, 0x1C, 0x1E)                          # addr - 1
        a.movrr(0x4A, 0x1C); a.movrr(0x4B, 0x1D)
        set_ireg(a, 2, 0x4A, 0x4B)
        b1(a, 0x48, 0x72); b1(a, 0x49, 0x73)          # IR0 as saved at WK_l ($38/$78 itself: clobbered by ld8)
        b1(a, 0x4A, 0x75)
        ld_ptr(a, 0x4B, CW)
        a.stm(0x48, 0x4C, ireg=2, bank1=True)

    def _pop_state(a):
        """Pop IR0, count($75), CW from stack."""
        _stk_addr(a)
        set_ireg(a, 0, 0x4A, 0x4B)
        a.ldm(0x48, 0x4C, ireg=0, bank1=True)
        st_ptr(a, 0x4B, CW)                           # (st_ptr uses I0: before IR0 is restored)
        a.movrr0(0x38, 0x48); b1(a, 0x78, 0x49)
        b1(a, 0x75, 0x4A)

    def _set_vis(a, zone_b1, val):
        """Set WVIS[zone] = val (0 or 1). zone_b1 is a bank-1 register."""
        a.movrr0(0x38, zone_b1)
        a.ad(0x38, WVIS & 0xFF); a.ld(0x78, WVIS >> 8)
        a.ld0(0x1C, val); a.st_io(0x1C, 0, 0)

    def _check_vis(a, zone_b1, skip_label):
        """If WVIS[zone] != 0, jump to skip_label."""
        a.movrr0(0x38, zone_b1)
        a.ad(0x38, WVIS & 0xFF); a.ld(0x78, WVIS >> 8)
        a.ld_io(0x1C, 0, 0); a.movrr(0x48, 0x1C); a.an(0x48, 0xFF)
        a.jmp(skip_label, cc="NZ")                                # visited (non-zero) → skip

    a.label("WALK")
    # Init depth
    a.ld(0x48, 0); st8(a, 0x48, WDEP)
    ld8(a, 0x40, ZCAM)
    _enter_zone(a, 0x40)
    a.an(0x75, 0xFF); a.jmp("WK_x", cc="NZ", neg=True)

    # --- Side loop ---
    a.label("WK_l")
    a.ldm(0x48, 0x49, ireg=0, bank1=True)                     # read side index (advances IR0)
    a.movrr(0x72, 0x38); b1(a, 0x73, 0x78)                    # save IR0

    b1(a, SIDX, 0x48)
    a.cal("SIDE")
    a.jmp("WK_n", cc="C", neg=True)                            # not visible → next side

    a.ldw(0, SP_FAR); a.ldm(0x48, 0x48, ireg=0, bank1=True)
    a.xr(0x48, 0xFF); a.jmp("WK_p", cc="NZ")                   # far != 0xFF → portal (NZ = non-zero after XOR)
    st8(a, 0x75, WCNT)                                         # save side count ($75 clobbered by DRAWSIDE)
    a.cal("DRAWSIDE")
    ld8(a, 0x75, WCNT)                                         # restore side count
    a.jmp("WK_n")

    # --- Portal handling ---
    a.label("WK_p")
    st8(a, 0x75, WCNT)
    a.cal("DRAWPORTAL")                                        # lintel, step, creases; the child's spans
    ld8(a, 0x75, WCNT)
    ld8(a, 0x56, WDEP); a.sb(0x56, MAXDEP)
    a.jmp("WK_n", cc="NZ", neg=True)                           # depth >= 6 → skip

    # The child window: the opening's open pieces (SPANS: CHN of them, CHS); none, or no room → no child
    ld8(a, 0x56, CHN); a.an(0x56, 0xFF); a.jmp("WK_n", cc="NZ", neg=True)
    a.cal("MKWIN"); a.jmp("WK_n", cc="C")                      # $4E:$4F = the child window
    _push_state(a)
    st_ptr(a, 0x4E, CW)                                        # the child's window is current

    # Increment depth
    ld8(a, 0x48, WDEP); a.movrr0(0x1C, 0x48); a.ad(0x1C, 1)
    a.movrr(0x48, 0x1C); st8(a, 0x48, WDEP)

    # Enter child zone
    a.ldw(0, SP_FAR); a.ldm(0x40, 0x40, ireg=0, bank1=True)
    _enter_zone(a, 0x40)
    a.an(0x75, 0xFF); a.jmp("WK_up", cc="NZ", neg=True)
    a.jmp("WK_l")

    # --- Next side in current zone ---
    a.label("WK_n")
    a.movrr0(0x38, 0x72); b1(a, 0x78, 0x73)                   # restore IR0
    a.sb(0x75, 1); a.jmp("WK_l", cc="NZ")
    # Zone finished → pop up

    # --- Pop to parent zone ---
    a.label("WK_up")
    ld8(a, 0x48, WDEP); a.an(0x48, 0xFF)
    a.jmp("WK_x", cc="NZ", neg=True)                           # depth 0 → done
    a.movrr0(0x1C, 0x48); a.ad(0x1C, 0xFF)                    # depth - 1
    a.movrr(0x48, 0x1C); st8(a, 0x48, WDEP)
    ld_ptr(a, 0x48, CW); st_ptr(a, 0x48, AWPT)                 # free the child's window
    _pop_state(a)
    # After pop: IR0, $75, CW restored. Decrement count and continue.
    a.sb(0x75, 1); a.jmp("WK_l", cc="NZ")
    a.jmp("WK_up")                                             # parent zone also done

    a.label("WK_x"); a.rtn()


CODE5, CODE6 = 0xBEA0, 0xBB00
SEGS = [(CODE, 0x4000), (CODE2, 0xB120), (CODE3, 0xBA00), (CODE4, 0x9FD0), (CODE5, 0xC000), (CODE6, 0xBC00)]   # code segments: origin, end


def code_blobs(a):
    """Every code segment, labels resolved across them: [(origin, bytes)]."""
    segs = [a] + a.more
    for x in segs:
        for y in segs: x.labels.update(y.labels)
    out = []
    for x, (org, end) in zip(segs, SEGS):
        b = x.assemble(); out.append((org, b))
        assert org + len(b) <= end, f"code segment ${org:04X}: {len(b)} bytes, past ${end - 1:04X}"
    return out


def emit_subs(a):
    """Emit all subroutines: most at a's origin, the rest in a second segment a.hi at CODE2
    (assemble both with code_blobs(a))."""
    hi, hi3, lo4, hi5, hi6 = Asm(CODE2), Asm(CODE3), Asm(CODE4), Asm(CODE5), Asm(CODE6); a.more = [hi, hi3, lo4, hi5, hi6]
    N.emit_log(a); N.emit_exp(a); N.emit_mul(a)
    emit_frame(a)
    emit_vert(a)
    emit_cterm(hi)
    emit_clear_vcache(a)
    emit_logpos(a)
    emit_proj_x(a)
    emit_proj_y(a)
    emit_side(a)
    emit_rt(a)
    emit_div16(a)
    emit_edge(a)
    emit_draw_side(hi)
    emit_ends(hi)
    emit_ecols(lo4)
    emit_edgey(hi3)
    emit_nclip(hi3)
    emit_guard(hi3)
    emit_finish(a)
    emit_corner(hi)
    emit_frame_start(a)
    emit_walk(lo4)
    emit_spans(a, hi, hi3, lo4, hi5, hi6)


def test_vert():
    """Test vertex projection on the emulator against byte_vert()."""
    chunks, fmt, zb, offs, outside = build_data()
    poses = json.load(open("/tmp/claude-0/e1/poses.json"))
    nv = len(fmt["verts"])

    errors = 0
    for idx in range(0, min(50, len(poses)), 10):
        px_v, py_v, a_v, z_v, E_v = [int(v) for v in poses[idx]]
        sn = BSIN[a_v % FI.NA]
        cs = BSIN[(a_v + FI.NA // 4) % FI.NA]

        a = Asm(CODE); a.pst("IE", 0)
        a.label("A")
        # QSQ init
        N.emit_qsq_init(a)
        # Load pose
        a.ldw(2, POSE); a.ldm(PX, 0x37, ireg=2, bank1=False)
        a.cal("FRAME")
        a.cal("CLR_VC")
        # Project all vertices, store c,z to RAMBUF
        a.ld(VIDX, 0); a.ldw(1, RAMBUF - 1)
        lp = L("tv")
        a.label(lp)
        a.cal("VERT")
        a.st_inc(CRES, 1); a.st_inc(CRES + 1, 1)
        a.st_inc(ZRES, 1); a.st_inc(ZRES + 1, 1)
        # Increment VIDX (bank-0 for ad, bank-1 for sb)
        a.movrr0(0x1E, VIDX); a.ad(0x1E, 1); a.movrr(VIDX, 0x1E)
        a.movrr0(0x1D, VIDX); a.movrr(0x57, 0x1D); a.sb(0x57, nv); a.jmp(lp, cc="NZ")
        a.label("B"); a.jmp("B")
        emit_subs(a)
        blobs = code_blobs(a)

        pose_data = pose_bytes([(px_v, py_v, a_v, E_v)])
        dst = N.make_rom(blobs + [(POSE, pose_data)] + chunks + rom_tables(a.labels), "rom-freevert")
        cyc, ram = N.run(dst, a.labels, ram=(RAMBUF, 4 * nv))

        frame_errors = 0
        for k in range(nv):
            c_emu = ram[4 * k] | (ram[4 * k + 1] << 8)
            z_emu = ram[4 * k + 2] | (ram[4 * k + 3] << 8)
            if c_emu >= 0x8000: c_emu -= 0x10000
            if z_emu >= 0x8000: z_emu -= 0x10000

            vx, vy = fmt["verts"][k]
            c_ref, z_ref = byte_vert(int(vx), int(vy), px_v, py_v, sn, cs)
            if c_emu != c_ref or z_emu != z_ref:
                frame_errors += 1
                if frame_errors <= 3:
                    print(f"  frame {idx} vert {k}: emu ({c_emu},{z_emu}) vs ref ({c_ref},{z_ref})")
        errors += frame_errors
        if frame_errors == 0:
            print(f"  frame {idx}: {nv} vertices OK, {cyc} cycles")
        else:
            print(f"  frame {idx}: {frame_errors}/{nv} errors, {cyc} cycles")

    print(f"Total vertex errors: {errors}")
    return errors


def build_poses(walk_path="/tmp/claude-0/e1/poses.json"):
    """Build POSE data from the walk's poses."""
    poses = json.load(open(walk_path))
    data = bytearray()
    for px, py, a, z, E in poses:
        for v in (px, py, a, E):
            data += (int(v) & 0xFFFF).to_bytes(2, "little")
    return bytes(data)


# ================================================================ byte-level model (what native code must match)
# This matches freezoneint.py's arithmetic exactly, using the byte SIN table (SIN[k] >> 7)
# and LOG/EXP for divides, as the existing zonenative.py does.

LOGM = [min(255, round(256 * math.log2(1 + m / 256))) for m in range(256)]
EXPM = [round(256 * 2 ** (f / 256)) for f in range(256)]  # 256..511

LFOC = 0x09E8      # log2(960) in 8.8 = round(256 * log2(960))


def log88(x):
    """8.8 fixed-point log2 of unsigned 16-bit x (0 → 0)."""
    if x <= 0: return 0
    hi = (x >> 8) & 0xFF
    if hi:
        lz = 7 - hi.bit_length() + 1
        shifted = ((x << (lz + 1)) >> 8) & 0xFF
        return ((15 - lz) << 8) | LOGM[shifted]
    else:
        lo = x & 0xFF
        if lo == 0: return 0
        lz = 7 - lo.bit_length() + 1
        shifted = (lo << (lz + 1)) & 0xFF
        return ((7 - lz) << 8) | LOGM[shifted]


def exp88(v):
    """2^(v/256) for 8.8 fixed-point v → unsigned 16-bit."""
    if v < 0: return 0
    i, f = (v >> 8) & 0xFF, v & 0xFF
    m = EXPM[f]
    if i == 0: return 1
    elif i < 8: return m >> (8 - i)
    elif i == 8: return m
    elif i < 16: return min(0xFFFF, m << (i - 8))
    else: return 0xFFFF


def logdiv(num, den):
    """Compute num / den via LOG/EXP (unsigned, as the native code does)."""
    if num == 0 or den == 0: return 0
    return exp88(log88(num) - log88(den))


def foc_div(val, z):
    """Compute FOC * val / z via LOG/EXP (signed val, unsigned z > 0)."""
    if val == 0 or z == 0: return 0
    mag = exp88(log88(abs(val)) + LFOC - log88(z))
    return mag if val >= 0 else -mag

def byte_sin():
    """The byte SIN table: SIN[k] / 128, rounded, clamped to -128..127."""
    return [max(-128, min(127, (FI.SIN[k] + 64) >> 7)) for k in range(FI.NA)]

BSIN = byte_sin()


def byte_vert(vx, vy, px, py, sn, cs):
    """Project a vertex using the byte SIN table values (sn, cs: signed bytes).
    Returns (c, z) in the same units as freezoneint.py's vert() but using 16×8 multiplies."""
    dx, dy = 16 * vx - px, 16 * vy - py
    # 16-bit × 8-bit multiply, keeping the result >> 7 to match the 14-bit SIN scaling
    # freezoneint: c = (dx * SIN14[cs_idx] - dy * SIN14[sn_idx]) >> 14
    # with byte SIN: c = (dx * cs_byte - dy * sn_byte) >> 7
    c = (dx * cs - dy * sn) >> 7
    z = (dx * sn + dy * cs) >> 7
    return c, z


def byte_render(fmt, zb, offs, z0, px, py, a, E, outside=frozenset()):
    """Render using the byte SIN table (what the native code will produce).
    Lower precision than freezoneint.py due to the 7-bit SIN."""
    sb, verts, hts = fmt["sb"], fmt["verts"], fmt["hts"]
    sn, cs = BSIN[a % FI.NA], BSIN[(a + FI.NA // 4) % FI.NA]
    img = np.zeros((FI.H, FI.W), bool); lastrun = [None] * FI.W; span = [(0, 0)] * FI.W; CR = []
    vcache = {}

    def vert(k):
        if k not in vcache:
            vx, vy = verts[k]
            vcache[k] = byte_vert(vx, vy, px, py, sn, cs)
        return vcache[k]

    def side(g):
        b = sb[FZ.SIDE_BYTES * g:FZ.SIDE_BYTES * (g + 1)]
        return (int.from_bytes(b[0:2], "little"), int.from_bytes(b[2:4], "little"), b[4],
                int.from_bytes(b[5:7], "little"), [hts[i] for i in b[7:15]])

    def project(g):
        k0, k1, far, run, h = side(g)
        (vx0, vy0), (vx1, vy1) = verts[k0], verts[k1]
        if (16 * (vx1 - vx0)) * (py - 16 * vy0) - (16 * (vy1 - vy0)) * (px - 16 * vx0) < 0: return None
        (c0, z0_), (c1, z1) = vert(k0), vert(k1)
        h0, h1 = h[0:4], h[4:8]
        if z0_ < FI.NEAR and z1 < FI.NEAR: return None
        if z0_ < FI.NEAR or z1 < FI.NEAR:
            if z0_ < FI.NEAR:
                n, d = FI.NEAR - z0_, z1 - z0_
                c0 = c0 + (c1 - c0) * n // d; h0 = [16 * u + (16 * v - 16 * u) * n // d for u, v in zip(h0, h1)]; z0_ = FI.NEAR
                h1 = [16 * v for v in h1]
            else:
                n, d = FI.NEAR - z1, z0_ - z1
                c1 = c1 + (c0 - c1) * n // d; h1 = [16 * v + (16 * u - 16 * v) * n // d for u, v in zip(h0, h1)]; z1 = FI.NEAR
                h0 = [16 * u for u in h0]
        else:
            h0 = [16 * u for u in h0]; h1 = [16 * v for v in h1]
        X0 = 768 + foc_div(c0, z0_)
        X1 = 768 + foc_div(c1, z1)
        Y0 = [512 + foc_div(E - u, z0_) for u in h0]
        Y1 = [512 + foc_div(E - v, z1) for v in h1]
        if X0 > X1: X0, X1, Y0, Y1 = X1, X0, Y1, Y0
        k_lo = max(0, (X0 - 8 + 15) // 16); k_hi = min(FI.W - 1, (X1 - 8 - 1) // 16)
        if X1 <= X0 or k_hi < k_lo: return None
        dX = X1 - X0
        cols = {}
        for k in range(k_lo, k_hi + 1):
            t = 16 * k + 8 - X0
            cols[k] = [Y0[i] + ((Y1[i] - Y0[i]) * t + (dX >> 1)) // dX for i in range(4)]
        return far, run, cols

    def walk(zi, win):
        inv = zi in outside
        o = offs[zi]; n = zb[o]
        for i in range(n):
            g = int.from_bytes(zb[o + 1 + 2 * i:o + 3 + 2 * i], "little")
            pr = project(g)
            if pr is None: continue
            far, run, cols = pr
            cw = [k for k in cols if k in win]
            if not cw: continue
            nw = {}
            for k in cw:
                top, bot = win[k]; yf, yc, ybf, ybc = cols[k]
                if inv:
                    a_, b_ = top, min(bot, yc)
                    if b_ > a_: img[(a_ + 8) >> 4:(b_ + 8) >> 4, k] = True
                    a_, b_ = max(top, yf), bot
                    if b_ > a_: img[(a_ + 8) >> 4:(b_ + 8) >> 4, k] = True
                    if far == 0xFF:
                        lastrun[k] = run; span[k] = ((max(top, yc) + 8) >> 4, (min(bot, yf) + 8) >> 4); continue
                    tp, bt = max(top, max(yc, ybc)), min(bot, min(yf, ybf))
                    if bt > tp: nw[k] = (tp, bt)
                    continue
                if far == 0xFF:
                    a_, b_ = max(top, yc), min(bot, yf)
                    if b_ > a_: img[(a_ + 8) >> 4:(b_ + 8) >> 4, k] = True
                    lastrun[k] = run; span[k] = ((a_ + 8) >> 4, (b_ + 8) >> 4); continue
                if ybc > yc:
                    a_, b_ = max(top, yc), min(bot, min(ybc, yf))
                    if b_ > a_: img[(a_ + 8) >> 4:(b_ + 8) >> 4, k] = True
                    if top <= ybc < bot and k % 2 == 0 and ybc < yf and ybc >= 512: CR.append((ybc, k))
                if ybf < yf:
                    a_, b_ = max(top, max(ybf, yc)), min(bot, yf)
                    if b_ > a_: img[(a_ + 8) >> 4:(b_ + 8) >> 4, k] = True
                elif ybf > yf:
                    if top <= yf < bot and k % 2 == 0: CR.append((yf, k))
                if ybf < yf and ybf > yc and ybf <= 512:
                    if top <= ybf < bot and k % 2 == 0: CR.append((ybf, k))
                if ybc < yc:
                    if top <= yc < bot and k % 2 == 0: CR.append((yc, k))
                for bit, y_ in ((1, yf), (2, yc)):
                    if run & bit and top <= y_ < bot and k % 2 == 0: CR.append((y_, k))
                tp, bt = max(top, max(yc, ybc)), min(bot, min(yf, ybf))
                if bt > tp: nw[k] = (tp, bt)
            if far != 0xFF and nw: walk(far, nw)

    walk(z0, {k: (0, 16 * FI.H) for k in range(FI.W)})
    for y_, k in CR: img[min(FI.H - 1, (y_ + 8) >> 4), k] ^= True
    for k in range(1, FI.W):
        if lastrun[k] not in (None, 0xFFFF) and lastrun[k - 1] not in (None, 0xFFFF) and lastrun[k] != lastrun[k - 1]:
            r0, r1 = max(span[k][0], span[k - 1][0]), min(span[k][1], span[k - 1][1])
            col = img[r0:r1, k] & img[r0:r1, k - 1]; img[r0:r1, k][col] = False
    return img


# ================================================================ tests
def test_data():
    """Verify data packing round-trips correctly."""
    chunks, fmt, zb, offs, outside = build_data()
    chunk_map = {addr: data for addr, data in chunks}
    sint = chunk_map[SINT]
    for k in range(FI.NA):
        expected = BSIN[k]
        got = sint[k] if sint[k] < 128 else sint[k] - 256
        assert got == expected, f"SIN[{k}]: expected {expected}, got {got}"
    vdata = chunk_map[VERTS]
    for i, (vx, vy) in enumerate(fmt["verts"]):
        x = int.from_bytes(vdata[4*i:4*i+2], "little", signed=True)
        y = int.from_bytes(vdata[4*i+2:4*i+4], "little", signed=True)
        assert x == int(vx) and y == int(vy), f"vert {i}: expected ({vx},{vy}), got ({x},{y})"
    odata = chunk_map[OUTSIDE]
    for zi in range(33):
        bit = (odata[zi >> 3] >> (zi & 7)) & 1
        assert (bit == 1) == (zi in outside), f"zone {zi}: outside bit {bit}, expected {zi in outside}"
    print(f"Data OK: {len(fmt['verts'])} verts, {len(fmt['hts'])} hts, "
          f"{len(fmt['sb'])//15} sides, {len(offs)} zones, outside={outside}")
    total = sum(len(d) for _, d in chunks)
    print(f"Total ROM data: {total} bytes")


def test_byte_vs_int():
    """Compare byte_render (what native will produce) against freezoneint.py's exact model."""
    zones, sd, rn, outside, fmt, zb, offs = load_level()
    poses = json.load(open("/tmp/claude-0/e1/poses.json"))
    diffs = []
    for idx in range(0, len(poses), 50):
        px, py, a, z, E = [int(v) for v in poses[idx]]
        img_int = FI.render(fmt, zb, offs, z, px, py, a, E, outside=outside)
        img_byte = byte_render(fmt, zb, offs, z, px, py, a, E, outside=outside)
        d = int(np.sum(img_int != img_byte))
        diffs.append(d)
    print(f"Byte vs int model: {len(diffs)} frames, "
          f"min={min(diffs)}, max={max(diffs)}, avg={sum(diffs)/len(diffs):.1f} differing pixels")


def test_side():
    """Test SIDE projection on emulator against byte model's project()."""
    chunks, fmt, zb, offs, outside = build_data()
    poses = json.load(open("/tmp/claude-0/e1/poses.json"))
    sb = fmt["sb"]; verts = fmt["verts"]; hts = fmt["hts"]

    errors = 0
    for idx in [0]:
        px_v, py_v, a_v, z_v, E_v = [int(v) for v in poses[idx]]
        sn = BSIN[a_v % FI.NA]; cs = BSIN[(a_v + FI.NA // 4) % FI.NA]

        # Pick sides from zone 0
        o = offs[0]; nsides = zb[o]
        side_indices = [int.from_bytes(zb[o + 1 + 2 * i:o + 3 + 2 * i], "little") for i in range(nsides)]

        for g in side_indices[:10]:
            # --- Python reference ---
            b = sb[FZ.SIDE_BYTES * g:FZ.SIDE_BYTES * (g + 1)]
            k0 = int.from_bytes(b[0:2], "little"); k1 = int.from_bytes(b[2:4], "little")
            far = b[4]; run = int.from_bytes(b[5:7], "little"); h_idx = list(b[7:15])
            h = [hts[i] for i in h_idx]
            (vx0, vy0), (vx1, vy1) = verts[k0], verts[k1]
            (c0, z0_), (c1, z1) = byte_vert(int(vx0), int(vy0), px_v, py_v, sn, cs), byte_vert(int(vx1), int(vy1), px_v, py_v, sn, cs)
            # View-space face test: c0_hi * z1 - c1_hi * z0 >= 0
            c0_hi = ((c0 & 0xFFFF) >> 8); c0_hi = c0_hi - 256 if c0_hi >= 128 else c0_hi
            c1_hi = ((c1 & 0xFFFF) >> 8); c1_hi = c1_hi - 256 if c1_hi >= 128 else c1_hi
            face_ok = c0_hi * z1 - c1_hi * z0_ >= 0
            if not face_ok:
                py_visible = False; py_x0 = py_x1 = 0; py_y0 = py_y1 = [0]*4, [0]*4
            elif z0_ < FI.NEAR and z1 < FI.NEAR:
                py_visible = False; py_x0 = py_x1 = 0; py_y0 = py_y1 = [0]*4, [0]*4
            else:
                py_visible = True
                h0, h1 = h[0:4], h[4:8]
                if z0_ < FI.NEAR or z1 < FI.NEAR:
                    pass  # TODO: near clip test
                else:
                    h0 = [16 * u for u in h0]; h1 = [16 * v for v in h1]
                py_x0 = 768 + foc_div(c0, z0_)
                py_x1 = 768 + foc_div(c1, z1)
                py_y0 = [512 + foc_div(E_v - u, z0_) for u in h0]
                py_y1 = [512 + foc_div(E_v - v, z1) for v in h1]

            # --- Emulator ---
            a = Asm(CODE); a.pst("IE", 0)
            a.label("A")
            N.emit_qsq_init(a)
            a.ldw(2, POSE); a.ldm(PX, 0x37, ireg=2, bank1=False)
            a.cal("FRAME"); a.cal("CLR_VC")
            # Set SIDX and call SIDE
            a.ld(SIDX, g & 0xFF)
            a.cal("SIDE")
            # Save carry (visible) to RAMBUF[0]: 1 if carry set, 0 if clear
            a.ld(0x50, 0)
            sk = L("sc"); a.jmp(sk, cc="C", neg=True)
            a.ld(0x50, 1)
            a.label(sk)
            a.ldw(2, RAMBUF - 1); a.st_inc(0x50, 2)
            # Dump SP_CZ (8 bytes: c0,z0,c1,z1) to RAMBUF+1
            a.ldw(0, SP_CZ); a.ldw(2, RAMBUF)
            for _ in range(8):
                a.ldm(0x48, 0x48, ireg=0, bank1=True)
                a.st_inc(0x48, 2)
            # Dump SP_X0..SP_Y1 (20 bytes) to RAMBUF+9
            a.ldw(0, SP_X0)
            for _ in range(20):
                a.ldm(0x48, 0x48, ireg=0, bank1=True)
                a.st_inc(0x48, 2)
            a.label("B"); a.jmp("B")
            emit_subs(a)
            blobs = code_blobs(a)

            pose_data = pose_bytes([(px_v, py_v, a_v, E_v)])
            dst = N.make_rom(blobs + [(POSE, pose_data)] + chunks + rom_tables(a.labels), "rom-freeside")
            cyc, ram = N.run(dst, a.labels, ram=(RAMBUF, 29))

            emu_visible = ram[0] == 1
            if py_visible != emu_visible:
                print(f"  side {g}: visibility mismatch: py={py_visible}, emu={emu_visible}")
                errors += 1; continue
            if not py_visible:
                print(f"  side {g}: both reject, {cyc} cycles"); continue

            # SP_CZ: c0(2), z0(2), c1(2), z1(2)
            emu_c0 = int.from_bytes(ram[1:3], "little", signed=True)
            emu_z0 = int.from_bytes(ram[3:5], "little", signed=True)
            emu_c1 = int.from_bytes(ram[5:7], "little", signed=True)
            emu_z1 = int.from_bytes(ram[7:9], "little", signed=True)

            emu_x0 = int.from_bytes(ram[9:11], "little", signed=True)
            emu_x1 = int.from_bytes(ram[11:13], "little", signed=True)
            emu_y0 = [int.from_bytes(ram[13+2*i:15+2*i], "little", signed=True) for i in range(4)]
            emu_y1 = [int.from_bytes(ram[21+2*i:23+2*i], "little", signed=True) for i in range(4)]

            x_ok = emu_x0 == py_x0 and emu_x1 == py_x1
            y0_ok = all(a == b for a, b in zip(emu_y0, py_y0))
            y1_ok = all(a == b for a, b in zip(emu_y1, py_y1))
            # Compare c,z with byte model
            (c0_ref, z0_ref) = byte_vert(int(verts[k0][0]), int(verts[k0][1]), px_v, py_v, sn, cs)
            (c1_ref, z1_ref) = byte_vert(int(verts[k1][0]), int(verts[k1][1]), px_v, py_v, sn, cs)
            cz_ok = emu_c0 == c0_ref and emu_z0 == z0_ref and emu_c1 == c1_ref and emu_z1 == z1_ref

            if x_ok and y0_ok and y1_ok:
                print(f"  side {g}: OK, X=[{emu_x0},{emu_x1}], {cyc} cycles")
            else:
                errors += 1
                print(f"  side {g}: MISMATCH, {cyc} cycles")
                if not cz_ok:
                    print(f"    CZ: emu=({emu_c0},{emu_z0},{emu_c1},{emu_z1}) py=({c0_ref},{z0_ref},{c1_ref},{z1_ref})")
                if not x_ok: print(f"    X: emu=({emu_x0},{emu_x1}) py=({py_x0},{py_x1})")
                if not y0_ok: print(f"    Y0: emu={emu_y0} py={py_y0}")
                if not y1_ok: print(f"    Y1: emu={emu_y1} py={py_y1}")

    print(f"Total side errors: {errors}")
    return errors


def build_frame(pose, z0, name="rom-freezone"):
    """Build a ROM that renders one frame at the given pose, with LCD output."""
    chunks, fmt, zb, offs, outside = build_data()
    px, py, ang, E = pose

    a = Asm(CODE); a.pst("IE", 0)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    N.emit_qsq_init(a)                                     # once, at start-up (not part of a frame)
    a.label("A")
    a.ldw(2, POSE); a.ldm(PX, 0x37, ireg=2, bank1=False)
    a.cal("FRAME")
    a.cal("CLR_VC")
    a.cal("FSTART")
    # Set camera zone
    a.ld(0x40, z0 & 0xFF); st8(a, 0x40, ZCAM)
    a.cal("WALK")
    a.cal("FINISH")
    a.label("B"); a.jmp("B")
    emit_subs(a)
    blobs = code_blobs(a); code = blobs[0][1]

    pose_data = pose_bytes([(px, py, ang, E)])
    dst = N.make_rom(blobs + [(POSE, pose_data)] + chunks
                     + rom_tables(a.labels) + tog_tables(), name)
    return dst, a.labels, len(code)


def test_frame():
    """Render frame 0 on the emulator and compare with byte_render."""
    from PIL import Image
    poses = json.load(open("/tmp/claude-0/e1/poses.json"))
    _, fmt, zb, offs, outside = build_data()

    idx = 0
    px, py, ang, z0, E = [int(v) for v in poses[idx]]
    dst, labels, csize = build_frame((px, py, ang, E), z0)

    shot = "/tmp/claude-0/fz_frame.pgm"
    cyc, _ = N.run(dst, labels, shot=shot, script="wait 2500\npress AC\nwait 5000000\n")
    img = np.array(Image.open(shot).convert("L"))
    if img.shape != (64, 96): img = np.array(Image.fromarray(img).resize((96, 64), Image.NEAREST))
    got = img < 128

    want = byte_render(fmt, zb, offs, z0, px, py, ang, E, outside=outside)
    d = int((got != want).sum())
    print(f"frame {idx}: {cyc} cycles, code {csize} bytes, {d} pixels differ")

    out = "/tmp/claude-0/fz_compare.png"
    Image.fromarray(np.hstack([
        np.where(got, 30, 215), np.full((64, 2), 255, dtype=np.uint8),
        np.where(want, 30, 215)
    ]).astype(np.uint8)).resize((194 * 4, 256), Image.NEAREST).save(out)
    print(f"Comparison: {out}")
    return d


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "setup"
    if cmd == "setup":
        test_data()
        test_byte_vs_int()
    elif cmd == "vert":
        test_vert()
    elif cmd == "side":
        test_side()
    elif cmd == "frame":
        test_frame()
