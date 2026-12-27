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
VERTS = 0x0600                          # vertices, 4 bytes each (x16 lo, hi, y16 lo, hi)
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

# bank-0 registers
PX, PZ, ANG, EYH = 0x30, 0x32, 0x34, 0x36
CA, ZA, CB, ZB_R = 0x08, 0x0A, 0x0C, 0x0E
NUM, DEN, TMP, TMP2 = 0x20, 0x22, 0x26, 0x28
T1 = N.T1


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

LOGM = [0] * 256   # LOG table: will be filled from native.py
EXPM = [0] * 256   # EXP table

LM = 0x03B4        # log(960) in the LOG/EXP domain (from zonenative.py / zoneint.py)
LX = 0x0356        # log(768) ... actually need to check these constants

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
        X0 = 768 + (FI.FOC * c0 + (z0_ >> 1)) // z0_
        X1 = 768 + (FI.FOC * c1 + (z1 >> 1)) // z1
        Y0 = [512 + (FI.FOC * (E - u) + (z0_ >> 1)) // z0_ for u in h0]
        Y1 = [512 + (FI.FOC * (E - v) + (z1 >> 1)) // z1 for v in h1]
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


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "setup"
    if cmd == "setup":
        test_data()
        test_byte_vs_int()
