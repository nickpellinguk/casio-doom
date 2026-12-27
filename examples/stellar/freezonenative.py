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
CODE, CODE2 = 0x1800, 0xA0A0
SINT = 0x0400                           # 1024 signed bytes (SIN[k] >> 7)
HTS = 0x0300                            # heights, 2 bytes each (signed)
VERTS = 0x0800                          # vertices, 4 bytes each (x16 lo, hi, y16 lo, hi)
POSE = 0x8000                           # per frame: px, py, a, eye (2 bytes each)
ZB = 0x8800                             # zone-side lists (n, then n side-id pairs)
ZOFFS = 0x8A00                          # per zone: 2-byte offset into ZB
OUTSIDE = 0x8B00                        # 1 bit per zone (byte i bit j = zone 8i+j)
SREC = 0x8C00                           # side records, 15 bytes each

# RAM
BM = 0x48                              # bitmap pages $48..$4F
VCACHE = 0x4000                         # 81 × 4 bytes
WIN = 0x5000                            # 96 × 4 bytes: current window (top, bot in 1/16 pixel, 16-bit)
WSTK = 0x5180                           # window stack base (grows up; each entry = 96 × 4 = 384 bytes)
LASTRUN = 0x5300                        # 96 × 2 bytes
SPAN = 0x5440                           # 96 × 2 bytes
CR = 0x5500                             # crease list: (y_lo, y_hi, col) triples
VARS = 0x5280
NCRE = VARS                             # number of creases (1 byte)
WDEP = VARS + 1                         # current walk depth (1 byte)
CURZI = VARS + 2                        # current zone index (1 byte)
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
    chunks = []
    # SIN table: 1024 entries, each SIN[k] >> 7 (signed byte, ±128)
    sint = bytearray(min(127, FI.SIN[k] >> 7) if FI.SIN[k] >= 0 else ((FI.SIN[k] >> 7) & 0xFF) for k in range(FI.NA))
    chunks.append((SINT, bytes(sint)))
    # Heights: 14 entries, 2 bytes each (signed 16-bit, in level units)
    hts_data = bytearray()
    for h in fmt["hts"]:
        v = int(h) & 0xFFFF
        hts_data += v.to_bytes(2, "little")
    chunks.append((HTS, bytes(hts_data)))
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
    return chunks, fmt, zb, offs, outside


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
    a.ldm(CS_REG, CS_REG, ireg=0, bank1=True)
    a.rtn()


def _idx_times_4_b0(a, idx_b1, dst_lo, dst_hi):
    """Compute idx*4 → bank-0 dst_lo:dst_hi. idx_b1 is a bank-1 register."""
    a.movrr0(dst_lo, idx_b1); a.ld0(dst_hi, 0)
    # Shift left 2 via bank-1 bounce (biu/rou are bank-1)
    a.movrr(0x57, dst_lo); a.movrr(0x58, dst_hi)
    a.biu(0x57); a.rou(0x58); a.biu(0x57); a.rou(0x58)
    a.movrr0(dst_lo, 0x57); a.movrr0(dst_hi, 0x58)


def _shift_left_4_b0(a, lo, hi):
    """Shift bank-0 lo:hi left by 4 (multiply by 16) via bank-1 bounce."""
    a.movrr(0x57, lo); a.movrr(0x58, hi)
    for _ in range(4): a.biu(0x57); a.rou(0x58)
    a.movrr0(lo, 0x57); a.movrr0(hi, 0x58)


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
    a.ad(0x1F, VCACHE >> 8)                                # $1E:$1F = VCACHE base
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
    # --- Load vertex: VERTS + 4*VIDX ---
    _idx_times_4_b0(a, VIDX, 0x1E, 0x1F)
    a.ad(0x1F, VERTS >> 8)
    _set_ir0(a, 0x1E, 0x1F)
    a.ldm(0x48, 0x4B, ireg=0, bank1=True)                 # vx_lo, vx_hi, vy_lo, vy_hi

    # dx = 16 * vx - px
    a.movrr0(DX, 0x48); a.movrr0(DX + 1, 0x49)
    _shift_left_4_b0(a, DX, DX + 1)
    sub16(a, DX, PX)

    # dy = 16 * vy - py
    a.movrr0(DY, 0x4A); a.movrr0(DY + 1, 0x4B)
    _shift_left_4_b0(a, DY, DY + 1)
    sub16(a, DY, PY)

    # |dx| and sign
    a.ld(DXNEG, 0); mov16(a, ABDX_B0, DX)
    pn = L("dxp"); N.isneg(a, DX); a.jmp(pn, cc="NZ", neg=True)
    a.ld(DXNEG, 1); N.neg16(a, ABDX_B0)
    a.label(pn)

    # |dy| and sign
    a.ld(DYNEG, 0); mov16(a, ABDY_B0, DY)
    pn2 = L("dyp"); N.isneg(a, DY); a.jmp(pn2, cc="NZ", neg=True)
    a.ld(DYNEG, 1); N.neg16(a, ABDY_B0)
    a.label(pn2)

    # --- c = (dx*cs - dy*sn) >> 7 ---
    _mul_dx_trig(a, ABDX_B0, DXNEG, CS_REG)                # bank-1 $50 = dx*cs
    # Save term1 to bank-0 $18,$19,$1A
    for r in range(3): a.movrr0(0x18 + r, 0x50 + r)

    _mul_dx_trig(a, ABDY_B0, DYNEG, SN_REG)                # bank-1 $50 = dy*sn
    # c_24 = term1 - term2: move term2 ($50) to bank-0, term1 to $50, subtract
    for r in range(3): a.movrr0(r, 0x50 + r)                # bank-0 $00..$02 = term2
    for r in range(3): a.movrr(0x50 + r, 0x18 + r)          # bank-1 $50 = term1 (from bank-0 $18)
    a.subm(0x50, 0x00, 3)                                   # $50 = term1 - term2

    # >>7: shift left 1 then take bytes 1,2
    a.biu(0x50); a.rou(0x51); a.rou(0x52)
    # CRES is bank-1 $6C,$6D — copy from bank-1 $51,$52 via bank-0 bounce
    a.movrr0(0x00, 0x51); a.movrr0(0x01, 0x52)
    a.movrr(CRES, 0x00); a.movrr(CRES + 1, 0x01)

    # --- z = (dx*sn + dy*cs) >> 7 ---
    _mul_dx_trig(a, ABDX_B0, DXNEG, SN_REG)                # bank-1 $50 = dx*sn
    for r in range(3): a.movrr0(0x18 + r, 0x50 + r)         # save term1

    _mul_dx_trig(a, ABDY_B0, DYNEG, CS_REG)                # bank-1 $50 = dy*cs
    for r in range(3): a.movrr0(r, 0x50 + r)                # bank-0 = term2
    for r in range(3): a.movrr(0x50 + r, 0x18 + r)          # bank-1 $50 = term1
    a.addm(0x50, 0x00, 3)                                   # $50 = term1 + term2

    a.biu(0x50); a.rou(0x51); a.rou(0x52)
    a.movrr0(0x00, 0x51); a.movrr0(0x01, 0x52)
    a.movrr(ZRES, 0x00); a.movrr(ZRES + 1, 0x01)

    # --- Store to cache via IR0 (stm pre-increments) ---
    # IR0 = cache_base - 1; cache_base saved in bank-0 $2C:$2D
    mov16(a, 0x28, 0x2C)                                   # $28:$29 = base (from saved)
    a.ld0(0x1E, 1); a.ld0(0x1F, 0); sub16(a, 0x28, 0x1E)  # $28:$29 = base - 1
    _set_ir0(a, 0x28, 0x29)                                # IR0 = base - 1
    a.stm(CRES, ZRES + 1, ireg=0, bank1=True)              # write 4 bytes via IR0
    a.rtn()


def _neg24(a):
    """Negate bank-1 $50,$51,$52 (24-bit 2's complement)."""
    for r in range(3): a.movrr0(r, 0x50 + r)
    a.ld(0x50, 0); a.ld(0x51, 0); a.ld(0x52, 0)
    a.subm(0x50, 0x00, 3)


def emit_clear_vcache(a):
    """Clear vertex cache: set z_hi byte to $80 sentinel for all 81 entries."""
    a.label("CLR_VC")
    a.ld(0x57, 81)                                       # counter (bank-1)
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
    a.movrr0(0x0C, 0x48)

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

    # --- 3. Face test in view space: c0*z1 - c1*z0 >= 0 ---
    # Use c_hi (signed byte) × z (unsigned 16) via MUL for each term.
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

    # --- 4. Near test ---
    # SP_CZ layout: c0(2), z0(2), c1(2), z1(2)
    a.ldw(0, SP_CZ + 2)
    _load16_ir0(a, 0x08, 0x09)                             # z0
    a.ldw(0, SP_CZ + 6)
    _load16_ir0(a, 0x0A, 0x0B)                             # z1
    near_ok = L("nok")
    # z0 >= NEAR?
    test8(a, 0x09); a.jmp(near_ok, cc="NZ")               # z0_hi != 0 → z0 >= 256
    a.movrr(0x57, 0x08); a.sb(0x57, FI.NEAR); a.jmp(near_ok, cc="C", neg=True)
    # z0 < NEAR — check z1
    test8(a, 0x0B); a.jmp(near_ok, cc="NZ")
    a.movrr(0x57, 0x0A); a.sb(0x57, FI.NEAR); a.jmp(fail, cc="C")  # both behind
    a.label(near_ok)
    # TODO: one-sided near clip (z0<NEAR, z1>=NEAR or vice versa)

    # --- 5. End 0: LOG(z0), X0, Y0[4] ---
    mov16(a, 0x00, 0x08); a.cal("LOG")                    # $02,$03 = log2(z0) in 8.8
    a.ld(0x42, LFOC & 0xFF); a.ld(0x43, LFOC >> 8)
    a.subm(0x42, 0x02, 2)                                 # $42,$43 = LFOC - lz0

    # X0
    a.ldw(0, SP_CZ); _load16_ir0(a, 0x00, 0x01)
    a.cal("PROJX")
    a.ldw(2, SP_X0 - 1); _store16_iz(a, 0x00, 0x01)

    # Y0[4]: height indices at SP_HTS
    a.ldw(0, SP_HTS); a.ldm(0x48, 0x4B, ireg=0, bank1=True)
    a.ldw(2, SP_Y0 - 1)
    for i in range(4):
        a.movrr0(0x1E, 0x48 + i); a.ld0(0x1F, 0)
        a.movrr(0x57, 0x1E); a.biu(0x57); a.movrr0(0x1E, 0x57)
        a.ad(0x1F, HTS >> 8)
        _set_ir0(a, 0x1E, 0x1F)
        a.ldm(0x4C, 0x4D, ireg=0, bank1=True)
        a.movrr0(0x00, 0x4C); a.movrr0(0x01, 0x4D)
        _shift_left_4_b0(a, 0x00, 0x01)
        mov16(a, 0x26, EYH); sub16(a, 0x26, 0x00)
        mov16(a, 0x00, 0x26)
        a.cal("PROJY")
        _store16_iz(a, 0x00, 0x01)

    # --- 6. End 1: LOG(z1), X1, Y1[4] ---
    a.ldw(0, SP_CZ + 6); _load16_ir0(a, 0x00, 0x01)      # reload z1 from RAM
    a.cal("LOG")
    a.ld(0x42, LFOC & 0xFF); a.ld(0x43, LFOC >> 8)
    a.subm(0x42, 0x02, 2)                                 # $42,$43 = LFOC - lz1

    # X1
    a.ldw(0, SP_CZ + 4); _load16_ir0(a, 0x00, 0x01)
    a.cal("PROJX")
    a.ldw(2, SP_X1 - 1); _store16_iz(a, 0x00, 0x01)

    # Y1[4]
    a.ldw(0, SP_HTS + 4); a.ldm(0x48, 0x4B, ireg=0, bank1=True)
    a.ldw(2, SP_Y1 - 1)
    for i in range(4):
        a.movrr0(0x1E, 0x48 + i); a.ld0(0x1F, 0)
        a.movrr(0x57, 0x1E); a.biu(0x57); a.movrr0(0x1E, 0x57)
        a.ad(0x1F, HTS >> 8)
        _set_ir0(a, 0x1E, 0x1F)
        a.ldm(0x4C, 0x4D, ireg=0, bank1=True)
        a.movrr0(0x00, 0x4C); a.movrr0(0x01, 0x4D)
        _shift_left_4_b0(a, 0x00, 0x01)
        mov16(a, 0x26, EYH); sub16(a, 0x26, 0x00)
        mov16(a, 0x00, 0x26)
        a.cal("PROJY")
        _store16_iz(a, 0x00, 0x01)

    # Visible — set carry
    a.stc()
    a.rtn()

    # Reject
    a.label(fail)
    a.clc()
    a.rtn()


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
    Result: bank-0 $00,$01 = 512 + FOC*(E-16h)/z."""
    a.label("PROJY")
    a.cal("LOGPOS")
    a.addm0(0x02, 0x42, 2)
    a.cal("EXP")
    ld16(a, 0x26, 512)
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


def emit_subs(a):
    """Emit all subroutines."""
    N.emit_log(a); N.emit_exp(a); N.emit_mul(a)
    emit_frame(a)
    emit_vert(a)
    emit_clear_vcache(a)
    emit_logpos(a)
    emit_proj_x(a)
    emit_proj_y(a)
    emit_side(a)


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
        code = a.assemble()

        pose_data = pose_bytes([(px_v, py_v, a_v, E_v)])
        dst = N.make_rom([(CODE, code), (POSE, pose_data)] + chunks + rom_tables(a.labels), "rom-freevert")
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
    """The byte SIN table (SIN[k] >> 7, clamped to ±127)."""
    return [min(127, FI.SIN[k] >> 7) if FI.SIN[k] >= 0 else max(-128, FI.SIN[k] >> 7) for k in range(FI.NA)]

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
        expected = min(127, FI.SIN[k] >> 7) if FI.SIN[k] >= 0 else max(-128, FI.SIN[k] >> 7)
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
            code = a.assemble()

            pose_data = pose_bytes([(px_v, py_v, a_v, E_v)])
            dst = N.make_rom([(CODE, code), (POSE, pose_data)] + chunks + rom_tables(a.labels), "rom-freeside")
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


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "setup"
    if cmd == "setup":
        test_data()
        test_byte_vs_int()
    elif cmd == "vert":
        test_vert()
    elif cmd == "side":
        test_side()
